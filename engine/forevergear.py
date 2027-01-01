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
from collections import deque
from typing import Dict, Iterable, Sequence, Tuple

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
