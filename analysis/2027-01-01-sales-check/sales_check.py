"""How much of what really sold does the app see? Real purchases and sales, logged by the owner's add-on (Blackthornes Tradeskills), against our own sales estimates. Runs on the owner's PC only.

    python sales_check.py "<...>/SavedVariables/Blackthornes_TS.lua" [--house 110] [--cache <folder>] [--reuse]

READS ONLY: the add-on's file is read as text, the dataset through a class that has no way to write. Prints totals; no account, character, seller or single purchase.

Gear (single auctions)   every unit bought is looked up among the listings we followed: same item, same price, gone around that time. What did we call it: sold (low count), maybe sold (high count only),
                         ran out, still up, or never seen in any hourly snapshot?
Commodities              many sellers share one item, so a purchase cannot be tied to one listing. For every hour with a real trade: how far our estimate for that hour rises above the item's usual hour,
                         at most the units really traded, divided by those units; next to the same at other times. The owner's returned listings should show no rise.
"""
import argparse
import os
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis", "2027-01-01-disenchant-odds")]
from count_disenchants import table  # noqa: E402

HOUR = pd.Timedelta(hours=1)
EVENT_COLUMNS = ["kind", "ts", "item_id", "units", "price", "single"]
WAYS = ("sold_low", "sold_est", "sold_high")


def first_realm(t):
    return next(iter(t.values()), {}) if t else {}


def events(buys, ledger, commodity):
    """EVENT_COLUMNS: kind (buy, sale, expired, removed), UTC time, item, units, price per unit in copper before the cut (NaN when not logged), single = gear-like (sold one auction at a time)."""
    rows = [("buy", b.get("at"), b.get("id"), b.get("n") or 1, b.get("paid")) for b in buys]
    for e in ledger:
        if e.get("kind") == "sold":                                   # the moment the game said it sold; the mail is read hours later
            rows.append(("sale", e.get("heardAt"), e.get("itemID"), e.get("quantity"), e.get("gross")))
        elif e.get("kind") in ("expired", "removed"):
            rows.append((e["kind"], e.get("sent"), e.get("itemID"), e.get("quantity"), None))
    d = pd.DataFrame(rows, columns=["kind", "ts", "item_id", "units", "total"])
    d["single"] = d["item_id"].map({int(k): v in (False, "false") for k, v in commodity.items()})
    d.loc[(d["kind"] == "sale") & d["units"].isna() & (d["single"] == True), "units"] = 1     # noqa: E712  a single auction without a quantity is one piece
    d = d.dropna(subset=["ts", "item_id", "units", "single"])
    d = d.assign(ts=pd.to_datetime(d["ts"].astype("int64"), unit="s").astype("datetime64[ns]"), item_id=d["item_id"].astype("int64"), units=d["units"].astype("int64"), single=d["single"].astype(bool))
    d["price"] = pd.to_numeric(d["total"], errors="coerce") / d["units"]
    return d[EVENT_COLUMNS].sort_values("ts").reset_index(drop=True)


def best_house(trend, daily):
    """Mean size of the price difference (log) per house between the add-on's own daily prices {(item, day): copper} and ours; the smallest is the owner's house."""
    d = daily[daily["price_day"] > 0]
    mine = d.set_index(["item_id", "day"]).index.map(trend).to_numpy(dtype="float64")
    d = d.assign(diff=np.abs(np.log(d["price_day"].to_numpy() * 10_000 / mine)))
    return d.dropna(subset=["diff"]).groupby("house")["diff"].agg(["median", "size"]).sort_values("median")


def mark(ev, ledger, near=pd.Timedelta(minutes=2)):
    """ev with `marked`: the gear purchases that are in the add-on's own list of things bought to disenchant (same item, at most two minutes apart; each entry covers its number of pieces)."""
    left = {}
    for b in ledger:
        left.setdefault(int(b["id"]), []).append([pd.Timestamp(int(b["at"]), unit="s"), float(b.get("n") or 1)])
    out = np.zeros(len(ev), bool)
    for k, e in enumerate(ev.itertuples()):
        c = [x for x in left.get(e.item_id, ()) if x[1] > 0 and abs(x[0] - e.ts) <= near] if e.kind == "buy" and e.single else []
        if c:
            x = min(c, key=lambda x: abs(x[0] - e.ts))
            x[1] -= e.units
            out[k] = True
    return ev.assign(marked=out)


def price_book(text):
    """The add-on's price table of the realm: several tables in the file are called "prices"; the real one has items with a 'trend'."""
    for m in re.finditer(r'\["prices"\]\s*=\s*\{', text):
        t = table(text[m.start():], "prices")
        for book in t.values():
            if isinstance(book, dict) and sum(isinstance(v, dict) and "trend" in v for v in book.values()) > 20:
                return book
    return {}


def unpack_trend(prices):
    """{(item, "YYYY-MM-DD"): copper} from the add-on's 'trend' strings: day number and price, then steps in days and prices."""
    out = {}
    for i, p in prices.items():
        day = 0
        for part in str(p.get("trend") or "").split(";") if isinstance(p, dict) else ():
            a, _, b = part.partition(",")
            if a and b:
                day += int(a)
                out[(int(i), str(pd.Timestamp("1970-01-01") + pd.Timedelta(days=day))[:10])] = float(b)
    return out


def match_gear(ev, lst, before=pd.Timedelta(hours=1.75), after=pd.Timedelta(hours=0.5), tol=0.005):
    """One row per unit really traded: fate of the listing it was. lst: item_id, price (gold), first, last, fate, low, high. Each listing explains one unit."""
    by = {i: g for i, g in lst.groupby("item_id")}
    used, out = set(), []
    for e in ev.sort_values("ts").itertuples():
        g = by.get(e.item_id)
        for _ in range(int(e.units)):
            row = dict(kind=e.kind, ts=e.ts, item_id=e.item_id, price=e.price, fate="never seen", low=0.0, high=0.0, seen_h=np.nan)
            if g is not None and np.isfinite(e.price):
                c = g[(np.abs(g["price"] * 10_000 / e.price - 1) <= tol) & (g["first"] <= e.ts + after) & (g["last"] >= e.ts - before)]
                c = c[~c.index.isin(used)]
                gone = c[c["last"] <= e.ts + after]
                if len(gone):
                    j = (gone["last"] - e.ts).abs().idxmin()
                    used.add(j)
                    q = max(float(gone.at[j, "quantity"]), 1.0)
                    row.update(fate=gone.at[j, "fate"], low=gone.at[j, "low"] / q, high=gone.at[j, "high"] / q, seen_h=(gone.at[j, "last"] - gone.at[j, "first"]) / HOUR + 1)
                elif len(c):
                    row["fate"] = "still up"                          # one at this price stays listed: another copy, so the bought one was not seen either
            out.append(row)
    return pd.DataFrame(out)


def followed(store, source, start, end, ids):
    """All listings of the items over the days, every suffix of an item as its own thing, with the app's low and high sales count."""
    from engine import forevergear as G
    runs, ex, times = [], [], []
    for d in pd.date_range(start, end):
        o = pack_of(store, source, d)
        if o is not None:
            r, e, t = G.read_runs(*G.read_pack(store.read_range(o.key, 0, o.size)))
            runs.append(r[r["item_id"].isin(ids)]); ex.append(e[e["item_id"].isin(ids)]); times.append(t)
            continue
        for name_ts, o in G.hour_files(store, source, d):
            df = G.read_hour(store.read_range(o.key, 0, o.size), ids)
            ts = G.hour_time(df, name_ts)
            r, e = G.hour_runs(df, ts)
            runs.append(r); ex.append(e); times.append(np.array([ts.to_datetime64()], dtype="datetime64[ns]"))
    r, e, t = pd.concat(runs, ignore_index=True), pd.concat(ex, ignore_index=True).drop_duplicates("variant"), np.unique(np.concatenate(times))
    lst = G.listings(r, t)
    code, _ = pd.factorize(lst["variant"].map(G.keys(e, G.suffix_names())))
    real = lst["item_id"].to_numpy()
    s = G.sales(lst.assign(item_id=code.astype("int64")), t)
    return lst.assign(item_id=real, low=s["low"].reindex(lst.index).fillna(0.0), high=s["high"].reindex(lst.index).fillna(0.0)), t


def only_items(data, ids):
    """A packed day cut down to some items: still a packed day, a fraction of the size in memory."""
    import io
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t = pq.read_table(io.BytesIO(data))
    if "item_id" not in t.column_names:                                  # one item all day: kept once per hour
        return data
    t = t.filter(pc.is_in(pc.cast(t["item_id"], pa.int64()), value_set=pa.array(sorted(ids), pa.int64())))
    b = io.BytesIO()
    pq.write_table(t, b)
    return b.getvalue()


class Cached:
    """Keeps what was read in a folder on this PC, so a second run does not download again. Packed days are cut to `ids` first."""

    def __init__(self, store, folder, ids=()):
        self.store, self.folder, self.name, self.ids = store, folder, store.name, {int(i) for i in ids}
        self.tag = zlib.crc32(repr(sorted(self.ids)).encode())
        os.makedirs(folder, exist_ok=True)

    def list(self, prefix):
        return self.store.list(prefix)

    def read_range(self, key, start, end):
        cut = self.ids and key.startswith("packed/")
        p = os.path.join(self.folder, key.replace("/", "__") + (f".{self.tag}" if cut else f".{start}-{end}"))
        if not os.path.exists(p):
            data = self.store.read_range(key, start, end)
            with open(p + ".part", "wb") as f:
                f.write(only_items(data, self.ids) if cut else data)
            os.replace(p + ".part", p)
        with open(p, "rb") as f:
            return f.read()


def pack_of(store, source, day):
    """The packed file of one day, or None. The folder is listed, as the dataset answers "not found" for the path of a file."""
    from engine import foreverpack as FP
    key = FP.pack_key(source, day)
    return next((o for o in store.list(key.rsplit("/", 1)[0] + "/") if o.key == key), None)


def warm(store, source, start, end):
    """Downloads the days side by side, so that reading them one by one afterwards is quick."""
    from engine import forevergear as G

    def one(d):
        o = pack_of(store, source, d)
        for o in [o] if o is not None else [f for _, f in G.hour_files(store, source, d)]:
            store.read_range(o.key, 0, o.size)
        return o is not None
    with ThreadPoolExecutor(5) as pool:
        print(f"read {sum(pool.map(one, pd.date_range(start, end)))} days of {'commodities' if source.endswith('commodities') else 'gear'}", flush=True)


SHIFTS = (-50, -26, -3, -2, 2, 3, 26, 50)


def spread(day, fn, n=300):
    """5% and 95% points of fn(which rows) when whole days are drawn again and again: trades of one day are not independent."""
    rng, at = np.random.default_rng(0), pd.Series(np.arange(len(day))).groupby(pd.Series(day).to_numpy()).apply(np.array)
    x = [fn(np.concatenate([at.iloc[i] for i in rng.integers(0, len(at), len(at))])) for _ in range(n)]
    return np.nanquantile(x, [0.05, 0.95])


def gear_report(ev, lst, what=""):
    """Prints what the app called every gear purchase and sale that really happened, next to the same look-up at times when the owner did not trade (luck).
    Only pieces traded one at a time: for several at once the add-on keeps one price for all, which fits no single listing."""
    for kind in ("buy", "sale"):
        e = ev[ev["single"] & (ev["kind"] == kind)]
        one = e[e["units"] == 1]
        if not len(one):
            continue
        m = match_gear(one, lst)
        luck = pd.concat([match_gear(one.assign(ts=one["ts"] + s * HOUR), lst) for s in SHIFTS])
        day = m["ts"].dt.floor("D").to_numpy()
        print(f"\n### gear, real {kind}s{what} one at a time: {len(m):,} pieces, {one['item_id'].nunique()} items, {len(set(day))} days ({len(e) - len(one)} trades of several pieces left out)")
        print("  what we called them: " + ", ".join(f"{k} {v:.0%}" for k, v in m["fate"].value_counts(normalize=True).items()))
        for w in ("low", "high"):
            lo, hi = spread(day, lambda i: m[w].to_numpy()[i].mean())
            print(f"  in the {w} count: {m[w].mean():.0%} (90% range {lo:.0%} to {hi:.0%}); the same at other times, by luck: {luck[w].mean():.0%}")
        print(f"  hours the matched ones had been seen listed: middle {m['seen_h'].median():.0f}")
    e = ev[ev["single"] & ev["kind"].isin(["expired", "removed"])]
    for kind, g in e.groupby("kind"):
        rows = [lst[(lst["item_id"] == r.item_id) & (lst["last"] <= r.ts + 0.5 * HOUR) & (lst["last"] >= r.ts - 1.75 * HOUR)] for r in g.itertuples()]
        only = [r.iloc[0] for r in rows if len(r) == 1]               # exactly one listing of the item ended then: it was the owner's
        if only:
            print(f"\n### gear listings that came back ({kind}): {len(g)}, {len(only)} of them the only one of their item to end at that time")
            print(f"  wrongly counted as sold: low count {np.mean([x['low'] > 0 for x in only]):.0%}, high count {np.mean([x['high'] > 0 for x in only]):.0%}")


def all_gear(ev, lst):
    """Everything, then the purchases alone: bought to disenchant, and the rest."""
    gear_report(ev, lst)
    b = ev[ev["kind"] == "buy"]
    gear_report(b[b["marked"]], lst, " to disenchant")
    gear_report(b[~b["marked"]], lst, " for anything else")


def stock_report(ev, iv):
    """Commodities: how much our count rises above the item's usual hour when the owner traded, per unit traded, against the same at other times. The returned listings should show no rise."""
    iv = iv[~iv["flag_wipe"].astype(bool) & ~iv["flag_long_gap"].astype(bool)].sort_values("t1")
    usual = iv.groupby("item_id")[list(WAYS)].median()
    for kind in ("buy", "sale", "expired", "removed"):
        e = ev[~ev["single"] & (ev["kind"] == kind)].sort_values("ts")
        if not len(e):
            continue

        def seen(shift):
            x = pd.merge_asof(e.assign(ts=e["ts"] + shift * HOUR, day=e["ts"].dt.floor("D")), iv[["item_id", "t0", "t1", *WAYS]], left_on="ts", right_on="t1", by="item_id", direction="forward", tolerance=2 * HOUR)
            u = x[x["t0"] < x["ts"]].groupby(["item_id", "t1"]).agg(units=("units", "sum"), day=("day", "first"), **{w: (w, "first") for w in WAYS}).reset_index()
            return u.assign(**{w: np.minimum((u[w] - u["item_id"].map(usual[w])).clip(lower=0), u["units"]) for w in WAYS})
        now, other = seen(0), pd.concat([seen(s) for s in SHIFTS])
        print(f"\n### commodities, real {kind}s: {len(e):,} in {len(now):,} item-hours; the owner's units are {now['units'].sum() / max(iv[iv['item_id'].isin(now['item_id'])]['sold_high'].sum(), 1):.2%} of all sales we count for these items")
        for w in WAYS:
            luck = other[w].sum() / other["units"].sum()
            lo, hi = spread(now["day"].to_numpy(), lambda i: now[w].to_numpy()[i].sum() / now["units"].to_numpy()[i].sum())
            print(f"  {w:<9} rises by {now[w].sum() / now['units'].sum():.0%} of the units (90% range {lo:.0%} to {hi:.0%}); at other times {luck:.0%}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("addon_file")
    ap.add_argument("--house", type=int)
    ap.add_argument("--cache", default="sales_check_cache")
    ap.add_argument("--reuse", action="store_true", help="only the sums, from the tables the last run kept in the cache folder")
    a = ap.parse_args(argv)
    from engine import forever as FV
    from engine import foreverdaily as FD
    from engine.classifier import classify_series
    from engine.loader import HFStore
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("No key: set HF_TOKEN for this run.")
        return 1
    with open(a.addon_file, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ev = events(list(first_realm(table(text, "buyLog")).get("buys", {}).values()), list(first_realm(table(text, "mailLedger")).get("entries", {}).values()), table(text, "commodity"))
    ev = mark(ev, first_realm(table(text, "deLedger")).get("buys", {}).values())
    print(ev.groupby(["kind", "single"]).agg(events=("units", "size"), units=("units", "sum"), first=("ts", "min"), last=("ts", "max")).to_string())
    try:
        store = Cached(FV.RetryStore(HFStore(FV.hf_repo(), token)), a.cache, ev["item_id"])
        house = a.house
        if house is None:
            files = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)[-8:]
            fit = best_house(unpack_trend(price_book(text)), pd.concat([FD.from_csv_gz(store.read_range(o.key, 0, o.size)) for o in files], ignore_index=True))
            house = int(fit.index[0])
            print(f"\nhouse found by price: typical difference {fit['median'].iloc[0]:.1%} over {fit['size'].iloc[0]:,} item-days; the next best house differs by {fit['median'].iloc[1]:.1%}")
        kept = os.path.join(a.cache, "{}.pkl")
        if a.reuse:
            all_gear(ev, pd.read_pickle(kept.format("listings")))
            stock_report(ev, pd.read_pickle(kept.format("intervals")))
            return 0
        start, end = (ev["ts"].min() - 3 * 24 * HOUR).normalize(), (ev["ts"].max() + 24 * HOUR).normalize()
        for commodity in (False, True):
            warm(store, FV.source_name(house, commodity), start, end)
        lst, _ = followed(store, FV.source_name(house, False), start, end, set(ev.loc[ev["single"], "item_id"]))
        all_gear(ev, lst)
        load = FV.load_source(store, house, True, start.date(), end.date(), item_ids=set(ev.loc[~ev["single"], "item_id"]))
        iv = classify_series(load.snapshots)
        iv = iv.assign(t0=iv["t0"].astype("datetime64[ns]"), t1=iv["t1"].astype("datetime64[ns]"), item_id=iv["item_id"].astype("int64"))
        for name, x in (("intervals", iv), ("listings", lst), ("events", ev)):
            x.to_pickle(kept.format(name))
        stock_report(ev, iv)
    except Exception as e:
        print("Stopped:", type(e).__name__, FV.scrub(e)[:300])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
