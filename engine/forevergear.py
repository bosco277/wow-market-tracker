"""Forever regular auctions (gear and other single items), one listing at a time (v0.7.80). Reads the packed days (engine/foreverpack.py), where every listing is one or a few runs.

A regular auction keeps its id from the hour it is posted to the hour it is gone, so unlike a commodity stack each listing can be followed:
  up       still listed in the newest snapshot
  ran out  gone when its time could have been up (time left under about two hours when last seen)
  left     gone with more than two hours to go: bought, or taken down by its owner. Blizzard does not say which.
  relisted left, and the same item in the same version and quantity was posted within about an hour: most likely taken down and posted again
What is left after taking out `relisted` is called LIKELY SOLD: a low count. exits() showed (Jan 1 2027, analysis/2027-01-01-gear-auctions) that both `left` and `relisted` listings disappear almost only from
the cheapest price, as buying does, so part of `relisted` is sales too. Whatever was posted and sold between two snapshots is in neither.

Version = variant_key: the item id plus a fingerprint of everything else Blizzard says about it (bonus lists, modifiers, context). Two listings with the same key are the same thing.
"""
from __future__ import annotations

import io
import json
import os
import re
from collections import deque
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

GOLD = 10_000.0
LONG = ("LONG", "VERY_LONG")           # Blizzard's buckets: SHORT under 30 minutes, MEDIUM to 2 hours, LONG to 12, VERY_LONG above
MAX_GAP = pd.Timedelta(hours=1.75)     # a longer hole between two snapshots can hide an expiry, so nothing is concluded from it
RUN_COLUMNS = ["id", "item_id", "variant", "first", "last", "quantity", "price", "left"]


def read_pack(data: bytes) -> Tuple[pd.DataFrame, dict]:
    """foreverpack.parquet_reader, but the raw `item` is only unpacked once per version: a big house repeats the same few thousand items over more than a million runs."""
    import base64
    import pyarrow.parquet as pq
    t = pq.read_table(io.BytesIO(data))
    m = json.loads(t.schema.metadata[b"forever_pack"].decode("utf-8"))
    m["files"] = pd.read_parquet(io.BytesIO(base64.b64decode(m.pop("files_parquet_b64"))))
    if not {"item", "variant_key"} <= set(t.column_names):
        return t.to_pandas(), m
    runs = t.drop(["item"]).to_pandas().reset_index(drop=True)
    first = np.flatnonzero(~runs["variant_key"].duplicated().to_numpy())
    item = np.full(len(runs), None, dtype=object)
    item[first] = np.fromiter(t["item"].take(first).to_pylist(), dtype=object, count=len(first))
    runs["item"] = item
    return runs, m


def file_times(meta: dict) -> np.ndarray:
    f = meta["files"]
    t = pd.to_datetime(f["snapshot_ts"]) if "snapshot_ts" in f.columns else pd.Series(pd.NaT, index=f.index)
    return (t.fillna(pd.to_datetime(f["scan_timestamp"])) if "scan_timestamp" in f.columns else t).to_numpy("datetime64[ns]")


def read_runs(runs: pd.DataFrame, meta: dict) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """(runs in RUN_COLUMNS with real times and the price per unit in gold, one example item per version, the snapshot times) of one packed day. No buyout (bid only) = no price."""
    t = file_times(meta)
    r = runs[runs["_dup"] == 0].copy() if "_dup" in runs.columns else runs.copy()
    for c in ("item_id", "variant_key", "item", "buyout", "quantity", "time_left"):        # a value shared by every listing of each hour is kept once per hour (quantity 1, for example)
        if c not in r.columns:
            f = meta["files"]
            r[c] = f[c].to_numpy()[r["k_last"].to_numpy()] if c in f.columns else None
    buyout = pd.to_numeric(r["buyout"], errors="coerce")
    qty, left = pd.to_numeric(r["quantity"], errors="coerce").fillna(1).clip(lower=1), r["time_left"]
    out = pd.DataFrame({"id": r["id"].astype("int64"), "item_id": r["item_id"].astype("int64"), "variant": r["variant_key"].astype(str), "first": t[r["k_first"].to_numpy()],
                        "last": t[r["k_last"].to_numpy()], "quantity": qty.astype("int64"), "price": (buyout / qty / GOLD).where(buyout > 0), "left": left.astype(str)})
    ex = r.loc[r["item"].notna()].assign(variant=lambda d: d["variant_key"].astype(str)).drop_duplicates("variant")[["variant", "item_id", "item"]]
    return out.reset_index(drop=True), ex.reset_index(drop=True), t[~np.isnat(t)]


def listings(runs: pd.DataFrame, times: Sequence) -> pd.DataFrame:
    """One row per listing over all the days read: first, last, quantity and price when last seen, and its fate. Listings already up in the first snapshot have known_start = False."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    if not len(runs) or not len(times):
        return pd.DataFrame(columns=["id", "item_id", "variant", "first", "last", "quantity", "price", "left", "known_start", "fate"])
    r = runs.sort_values(["id", "last"], kind="mergesort")
    g = r.groupby("id", sort=True)
    out = g.agg(item_id=("item_id", "last"), variant=("variant", "last"), first=("first", "min"), last=("last", "max"), quantity=("quantity", "last"), price=("price", "last"), left=("left", "last")).reset_index()
    out["known_start"] = out["first"] > times[0]
    i = np.searchsorted(times, out["last"].to_numpy("datetime64[ns]"))
    up = i >= len(times) - 1
    nxt = times[np.minimum(i + 1, len(times) - 1)]
    unclear = (nxt - out["last"].to_numpy("datetime64[ns]")) > MAX_GAP.to_timedelta64()
    fate = np.where(up, "up", np.where(unclear, "unclear", np.where(out["left"].isin(LONG), "left", "ran out"))).astype(object)
    # the same version and quantity posted in the snapshot where this one is gone, or the one after: one new listing explains one old one
    after = times[np.minimum(i + 2, len(times) - 1)]
    new = out.loc[out["known_start"], ["variant", "quantity", "first"]].sort_values("first")
    pool: Dict[tuple, deque] = {}
    for k, f in zip(zip(new["variant"], new["quantity"]), new["first"].to_numpy("datetime64[ns]").astype("int64")):
        pool.setdefault(k, deque()).append(f)
    variant, quantity, lo, hi = out["variant"].to_numpy(), out["quantity"].to_numpy(), nxt.astype("int64"), after.astype("int64")
    for j in np.flatnonzero(fate == "left")[np.argsort(out["last"].to_numpy()[fate == "left"], kind="stable")]:
        p = pool.get((variant[j], quantity[j]))
        while p and p[0] < lo[j]:                                 # the old listings come in time order, so a new one posted before this one was gone is of no use to any later one either
            p.popleft()
        if p and p[0] <= hi[j]:
            fate[j] = "relisted"
            p.popleft()
    out["fate"] = fate
    return out


def hourly_lowest(runs: pd.DataFrame, times: Sequence, ids: Iterable[int]) -> pd.DataFrame:
    """item_id, ts, n (listings with a price), low and low2 (the cheapest and second cheapest price per unit, gold) for the chosen items, one row per snapshot they were listed in."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    r = runs[runs["item_id"].isin(set(ids)) & runs["price"].notna()]
    if not len(r):
        return pd.DataFrame(columns=["item_id", "ts", "n", "low", "low2"])
    a, b = np.searchsorted(times, r["first"].to_numpy("datetime64[ns]")), np.searchsorted(times, r["last"].to_numpy("datetime64[ns]"))
    n = b - a + 1
    k = np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    e = pd.DataFrame({"item_id": np.repeat(r["item_id"].to_numpy(), n), "ts": times[k], "price": np.repeat(r["price"].to_numpy(), n)}).sort_values(["item_id", "ts", "price"], kind="mergesort")
    g = e.groupby(["item_id", "ts"])
    out = g["price"].agg(n="size", low="first").reset_index()
    second = e[g.cumcount() == 1].set_index(["item_id", "ts"])["price"]
    out["low2"] = second.reindex(pd.MultiIndex.from_frame(out[["item_id", "ts"]])).to_numpy()
    return out


def describe(item) -> Tuple[tuple, tuple, tuple]:
    """(bonus lists, modifiers as (type, value), other fields) of one raw item."""
    if not isinstance(item, dict):
        return (), (), ()
    as_list = lambda v: list(v) if isinstance(v, (list, tuple, np.ndarray)) else []
    mods = tuple(sorted((int(m.get("type", -1)), int(m.get("value", -1))) for m in as_list(item.get("modifiers")) if isinstance(m, dict)))
    other = tuple(sorted(k for k, v in item.items() if k not in ("id", "bonus_lists", "modifiers") and v is not None))
    return tuple(sorted(int(b) for b in as_list(item.get("bonus_lists")))), mods, other


def versions(examples: pd.DataFrame) -> pd.DataFrame:
    """variant, item_id, bonus, mods, other: what sets each version of an item apart."""
    ex = examples.drop_duplicates("variant")
    d = [describe(x) for x in ex["item"]]
    return pd.DataFrame({"variant": ex["variant"].to_numpy(), "item_id": ex["item_id"].to_numpy(), "bonus": [x[0] for x in d], "mods": [x[1] for x in d], "other": [x[2] for x in d]})


SUFFIX_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "forever_suffixes.csv")


def suffix_names(path: str = SUFFIX_FILE) -> Dict[int, str]:
    """{bonus number: suffix} ("of the Bear"), from Forever's own client tables (ItemBonus type 5 -> ItemNameDescription, wago.tools)."""
    d = pd.read_csv(path)
    return dict(zip(d["bonus_id"].astype(int), d["suffix"].astype(str)))


def keys(examples: pd.DataFrame, names: Dict[int, str]) -> pd.Series:
    """{version: "item id|suffix"}: what a buyer sees as the same thing. Modifier 28 (a content tuning id: where the item dropped) and the context are left out: they split one item into dozens of
    versions without changing it. Bonus numbers that are not a suffix stay in the key."""
    v = versions(examples)
    k = [f"{i}|{'+'.join(names.get(b, str(b)) for b in bonus)}" for i, bonus in zip(v["item_id"], v["bonus"])]
    return pd.Series(k, index=v["variant"].to_numpy(), dtype=object)


def exits(runs: pd.DataFrame, lst: pd.DataFrame, times: Sequence, key: pd.Series) -> pd.DataFrame:
    """Who leaves? One row per (time left, place, gone): listing-hours counted over every pair of snapshots an hour or so apart.
      place  cheapest: priced at or under the cheapest listing of the same thing that is still there in the next snapshot; dearer: above it; alone: nothing of the kind stays
      gone   stays / reposted / gone
    A buyer takes the cheapest; someone who takes a listing down can do it at any price. So the extra rate at which the cheapest disappear, over the dearer ones, is buying."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    r = runs[runs["price"].notna()]
    a, b = np.searchsorted(times, r["first"].to_numpy("datetime64[ns]")), np.searchsorted(times, r["last"].to_numpy("datetime64[ns]"))
    n = b - a + 1
    k = (np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))).astype("int32")
    code = pd.factorize(r["variant"].map(key))[0]
    at = np.searchsorted(lst["id"].to_numpy(), r["id"].to_numpy())                     # lst comes sorted by id
    end = np.searchsorted(times, lst["last"].to_numpy("datetime64[ns]"))[at]
    e = pd.DataFrame({"g": np.repeat(code, n).astype("int64") * len(times) + k, "k": k, "price": np.repeat(r["price"].to_numpy(), n), "left": np.repeat(pd.Categorical(r["left"]).codes, n),
                      "end": np.repeat(end, n), "re": np.repeat((lst["fate"].to_numpy() == "relisted")[at], n)})
    ok = np.append(np.diff(times) <= MAX_GAP.to_timedelta64(), False)
    e = e[ok[e["k"].to_numpy()]]
    stay = e["end"] > e["k"]
    low = e[stay].groupby("g")["price"].min()
    ref = low.reindex(e["g"]).to_numpy()
    e["place"] = np.where(np.isnan(ref), "alone", np.where(e["price"].to_numpy() <= ref, "cheapest", "dearer"))
    e["gone"] = np.where(stay, "stays", np.where(e["re"], "reposted", "gone"))
    e["left"] = np.asarray(pd.Categorical(r["left"]).categories)[e["left"].to_numpy()]
    return e.groupby(["left", "place", "gone"]).size().rename("hours").reset_index()


def product_table(low: pd.DataFrame, lst: pd.DataFrame, times: Sequence, products: Iterable[int], tz: str = "America/New_York") -> pd.DataFrame:
    """One row per product: share of snapshots with a listing, typical number up, listed now, typical lowest price, typical gap to the second cheapest, day-to-day move of the day's middle lowest
    price, likely sales a day."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    days = max((times[-1] - times[0]) / np.timedelta64(1, "D"), 1 / 24) if len(times) else 1.0
    out = pd.DataFrame(index=pd.Index(sorted({int(x) for x in products}), name="item_id"))
    g = low.groupby("item_id")
    out["seen"] = (g.size() / max(len(times), 1)).reindex(out.index).fillna(0.0)
    out["up"] = g["n"].median().reindex(out.index)
    out["now"] = low[low["ts"] == times[-1]].set_index("item_id")["n"].reindex(out.index).fillna(0).astype(int) if len(times) else 0
    out["price"] = g["low"].median().reindex(out.index)
    out["gap2"] = (low["low2"] / low["low"] - 1).groupby(low["item_id"]).median().reindex(out.index)
    if len(low):
        d = low.assign(day=pd.to_datetime(low["ts"]).dt.tz_localize("UTC").dt.tz_convert(tz).dt.normalize()).groupby(["item_id", "day"])["low"].median().reset_index()
        d["prev"], d["gap"] = d.groupby("item_id")["low"].shift(), d.groupby("item_id")["day"].diff().dt.total_seconds() / 86400
        d = d[d["gap"].between(0.9, 1.1)]
        out["move"] = np.expm1(np.abs(np.log(d["low"] / d["prev"])).groupby(d["item_id"]).median()).reindex(out.index)
    else:
        out["move"] = np.nan
    s = lst[(lst["fate"] == "left") & lst["price"].notna()]
    out["sold_day"] = (s.groupby("item_id")["quantity"].sum() / days).reindex(out.index).fillna(0.0)
    return out.reset_index()


# ---------------------------------------------------------------------------------------------------------------- the two tables the Crafting tab reads (v0.7.81)
#   engine/h<house>/gear_daily.parquet   one row per item and US Eastern day: hours listed, price_day (the day's middle lowest price), units_day, sold_low_day, sold_high_day
#   engine/h<house>/gear_now.parquet     the newest listings by price level, same columns as book_now
# Only items that recipes make or use, and only their plain version: a listing with a random suffix ("of the Bear") is another thing at another price.
TZ = "America/New_York"
DAILY_COLUMNS = ["item_id", "day", "hours", "price_day", "units_day", "sold_low_day", "sold_high_day"]
NOW_COLUMNS = ["item_id", "price_gold", "quantity", "listings", "ts"]
HOURLY_COLUMNS = ["id", "item_id", "item", "variant_key", "buyout", "quantity", "time_left", "snapshot_ts", "scan_timestamp"]


def craft_ids(recipes: pd.DataFrame, reagents: pd.DataFrame) -> set:
    """Every item a recipe makes or uses."""
    out = set()
    for t, c in ((recipes, "crafted_item_id"), (reagents, "reagent_item_id")):
        if t is not None and len(t) and c in t.columns:
            out |= set(pd.to_numeric(t[c], errors="coerce").dropna().astype(int))
    return out


def read_hour(data: bytes, ids: Iterable[int], columns: Sequence[str] = HOURLY_COLUMNS) -> pd.DataFrame:
    """The listings of the chosen items in one hourly file, as the fetcher wrote them (only the columns needed)."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import pyarrow as pa
    f = pq.ParquetFile(io.BytesIO(data))
    t = f.read(columns=[c for c in columns if c in f.schema_arrow.names])
    return t.filter(pc.is_in(pc.cast(t["item_id"], pa.int64()), value_set=pa.array(sorted(ids), pa.int64()))).to_pandas()


def hour_runs(df: pd.DataFrame, ts) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(runs, one example item per version) of one hourly file: every listing is a run of one snapshot."""
    d = df.drop_duplicates("id")
    buyout = pd.to_numeric(d["buyout"], errors="coerce") if "buyout" in d.columns else pd.Series(np.nan, index=d.index)
    qty = pd.to_numeric(d["quantity"], errors="coerce").fillna(1).clip(lower=1)
    ts = np.datetime64(pd.Timestamp(ts), "ns")
    out = pd.DataFrame({"id": d["id"].astype("int64"), "item_id": d["item_id"].astype("int64"), "variant": d["variant_key"].astype(str), "first": ts, "last": ts, "quantity": qty.astype("int64"),
                        "price": (buyout / qty / GOLD).where(buyout > 0), "left": d["time_left"].astype(str)})
    ex = d.assign(variant=d["variant_key"].astype(str)).drop_duplicates("variant")[["variant", "item_id", "item"]]
    return out.reset_index(drop=True), ex.reset_index(drop=True)


def plain_versions(examples: pd.DataFrame, names: Dict[int, str]) -> set:
    """The versions without a random suffix."""
    v = versions(examples)
    return {k for k, bonus in zip(v["variant"], v["bonus"]) if not any(b in names for b in bonus)}


def sales(lst: pd.DataFrame, times: Sequence) -> pd.DataFrame:
    """The listings that left early, with `low` and `high`: how many of their units count as sold in the low and the high count.
      low   gone while no cheaper listing of the item stayed behind, others did, and no identical listing followed
      high  the same, plus those followed by an identical listing (another seller's, or the same one posting again) and last copies (nothing stayed to compare with)
    A listing that left although a cheaper one stayed was taken down. Sales in a listing's last two hours are in neither count."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    gone = lst[lst["fate"].isin(["left", "relisted"]) & lst["price"].notna()]
    if not len(gone):
        return gone.assign(low=pd.Series(dtype="float64"), high=pd.Series(dtype="float64"))
    p = lst[lst["price"].notna()]
    a, b = np.searchsorted(times, p["first"].to_numpy("datetime64[ns]")), np.searchsorted(times, p["last"].to_numpy("datetime64[ns]"))
    n = b - a                                                                         # the snapshots after which it was still there
    k = np.repeat(a, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    stay = pd.Series(np.repeat(p["price"].to_numpy(), n)).groupby(np.repeat(p["item_id"].to_numpy("int64"), n) * len(times) + k).min()
    ref = stay.reindex(gone["item_id"].to_numpy("int64") * len(times) + np.searchsorted(times, gone["last"].to_numpy("datetime64[ns]"))).to_numpy()
    alone, cheapest, fresh = np.isnan(ref), gone["price"].to_numpy() <= ref, (gone["fate"] == "left").to_numpy()
    q = gone["quantity"].to_numpy(dtype="float64")
    return gone.assign(low=np.where(cheapest & fresh, q, 0.0), high=np.where(cheapest | alone, q, 0.0))


def daily(runs: pd.DataFrame, times: Sequence, today: str) -> pd.DataFrame:
    """DAILY_COLUMNS for every item and every whole US Eastern day before `today` ("YYYY-MM-DD"). The first day read is left out: it started before the files did."""
    times = np.unique(np.asarray(times, dtype="datetime64[ns]"))
    if not len(runs) or not len(times):
        return pd.DataFrame(columns=DAILY_COLUMNS)

    def day(t):
        return pd.Series(pd.to_datetime(np.asarray(t, dtype="datetime64[ns]"))).dt.tz_localize("UTC").dt.tz_convert(TZ).dt.strftime("%Y-%m-%d").to_numpy()
    first = day(times[:1])[0]
    low = hourly_lowest(runs, times, runs["item_id"].unique())
    low["day"] = low["ts"].map(dict(zip(pd.to_datetime(times), day(times))))
    out = low.groupby(["item_id", "day"]).agg(hours=("ts", "size"), price_day=("low", "median"), units_day=("n", "median")).reset_index()
    s = sales(listings(runs, times), times)
    s = s.assign(day=day(s["last"])).groupby(["item_id", "day"])[["low", "high"]].sum().rename(columns={"low": "sold_low_day", "high": "sold_high_day"}).reset_index()
    out = out.merge(s, on=["item_id", "day"], how="left").fillna({"sold_low_day": 0.0, "sold_high_day": 0.0})
    out = out[(out["day"] > first) & (out["day"] < today)]
    return out.astype({"item_id": "int64", "hours": "int64"})[DAILY_COLUMNS].sort_values(["item_id", "day"]).reset_index(drop=True)


def merge_daily(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """The stored days plus the newly built ones; a day built again replaces the stored one, older days stay."""
    if old is None or not len(old) or list(old.columns) != DAILY_COLUMNS:
        return new
    return pd.concat([old[~old["day"].isin(set(new["day"]))], new], ignore_index=True).sort_values(["item_id", "day"]).reset_index(drop=True)


def now_table(df: pd.DataFrame, ts, names: Dict[int, str]) -> pd.DataFrame:
    """NOW_COLUMNS from one hourly file's listings (read_hour): plain versions with a buyout, by price level."""
    runs, ex = hour_runs(df, ts)
    r = runs[runs["price"].notna() & runs["variant"].isin(plain_versions(ex, names))]
    g = r.assign(price_gold=(r["price"] * GOLD).round() / GOLD).groupby(["item_id", "price_gold"]).agg(quantity=("quantity", "sum"), listings=("quantity", "size")).reset_index()
    return g.assign(ts=pd.Timestamp(ts))[NOW_COLUMNS].sort_values(["item_id", "price_gold"]).reset_index(drop=True)


def hour_files(store, source: str, day) -> list:
    """[(time in the file's name, object)] of one UTC day's hourly files, oldest first."""
    d = pd.Timestamp(day)
    out = []
    for o in store.list(f"{source}/year={d.year:04d}/month={d.month:02d}/day={d.day:02d}/"):
        m = re.search(r"hour_(\d{2})_(\d{2})\.parquet$", o.key)
        if m:
            out.append((d.normalize() + pd.Timedelta(hours=int(m[1]), minutes=int(m[2])), o))
    return sorted(out, key=lambda x: x[0])


def hour_time(df: pd.DataFrame, fallback) -> pd.Timestamp:
    for c in ("snapshot_ts", "scan_timestamp"):
        if c in df.columns and df[c].notna().any():
            return pd.Timestamp(df[c].dropna().iloc[0])
    return pd.Timestamp(fallback)


def newest_file(store, source: str, now) -> Optional[Tuple[bytes, pd.Timestamp]]:
    """(content, time in its name) of the newest hourly file of today or yesterday (UTC); None when there is none."""
    day = pd.Timestamp(now).tz_localize(None).normalize() if pd.Timestamp(now).tzinfo is None else pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize()
    for d in (day, day - pd.Timedelta(days=1)):
        files = hour_files(store, source, d)
        if files:
            name_ts, o = files[-1]
            return store.read_range(o.key, 0, o.size), name_ts
    return None


def newest(store, source: str, now, ids: Iterable[int], names: Dict[int, str]) -> pd.DataFrame:
    """gear_now from the newest hourly file; empty when there is none."""
    f = newest_file(store, source, now)
    return pd.DataFrame(columns=NOW_COLUMNS) if f is None else now_of(f, ids, names)


def now_of(f: Tuple[bytes, pd.Timestamp], ids: Iterable[int], names: Dict[int, str]) -> pd.DataFrame:
    df = read_hour(f[0], ids)
    return now_table(df, hour_time(df, f[1]), names)


def window(store, source: str, now, days: int, ids: Iterable[int], names: Dict[int, str]) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    """(runs of the chosen items' plain versions, snapshot times, what was read) for the last `days` UTC days, up to 3 hours into today's US Eastern day (so yesterday's last listings have a
    next snapshot). A day is read from its pack when there is one, else from its hourly files."""
    from engine import foreverpack as FP
    now = pd.Timestamp(now).tz_localize("UTC") if pd.Timestamp(now).tzinfo is None else pd.Timestamp(now).tz_convert("UTC")
    until = (now.tz_convert(TZ).normalize() + pd.Timedelta(hours=3)).tz_convert("UTC").tz_localize(None)
    ids = set(ids)
    runs, ex, times, info = [], [], [], dict(packs=0, files=0, mb=0.0)
    packs = {o.key: o for o in store.list(f"{FP.PACK_PREFIX}/{source}")}
    for d in pd.date_range(now.tz_localize(None).normalize() - pd.Timedelta(days=days), now.tz_localize(None).normalize()):
        o = packs.get(FP.pack_key(source, d))
        if o is not None:
            r, e, t = read_runs(*read_pack(store.read_range(o.key, 0, o.size)))
            keep = t <= until.to_datetime64()
            runs.append(r[r["item_id"].isin(ids) & (r["first"] <= until)]); ex.append(e[e["item_id"].isin(ids)]); times.append(t[keep])
            info["packs"] += 1; info["mb"] += o.size / 1e6
            continue
        for name_ts, o in hour_files(store, source, d):
            if name_ts <= until:
                df = read_hour(store.read_range(o.key, 0, o.size), ids)
                ts = hour_time(df, name_ts)
                r, e = hour_runs(df, ts)
                runs.append(r); ex.append(e); times.append(np.array([ts.to_datetime64()], dtype="datetime64[ns]"))
                info["files"] += 1; info["mb"] += o.size / 1e6
    if not runs:
        return pd.DataFrame(columns=RUN_COLUMNS), np.array([], dtype="datetime64[ns]"), info
    r, e = pd.concat(runs, ignore_index=True), pd.concat(ex, ignore_index=True).drop_duplicates("variant")
    plain = plain_versions(e, names)
    info["suffix_only"] = len(set(r["item_id"]) - set(e.loc[e["variant"].isin(plain), "item_id"]))
    t = np.unique(np.concatenate(times))
    r["last"] = r["last"].clip(upper=pd.Timestamp(t[-1]))
    return r[r["variant"].isin(plain)].reset_index(drop=True), t, info
