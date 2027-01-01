"""How much of what really sold does the app see? Real purchases and sales, logged by the owner's add-on (Blackthornes Tradeskills), against our own sales estimates. Runs on the owner's PC only.

    python sales_check.py "<...>/SavedVariables/Blackthornes_TS.lua" [--house 110] [--cache <folder>]

READS ONLY: the add-on's file is read as text, the dataset through a class that has no way to write. Prints totals; no account, character, seller or single purchase.

Gear (single auctions)   every unit bought is looked up among the listings we followed: same item, same price, gone around that time. What did we call it: sold (low count), maybe sold (high count only),
                         ran out, still up, or never seen in any hourly snapshot?
Commodities              many sellers share one item, so a purchase cannot be tied to one listing. For every hour with a real trade: our estimate for that hour, less the item's usual hour, divided by
                         the units really traded. 1 = we see all of it. The same sum for the owner's expired and cancelled listings should be near 0.
"""
import argparse
import os
import sys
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


def capture(ev, iv):
    """Commodities. iv: item_id, t0, t1, sold_low, sold_est, sold_high per hour. Per hour with an event: units really traded and, for each estimate, the estimate less the item's usual hour (the middle of its
    hours without an event of the owner's). `share` = sum of the differences / sum of the units; `hit` = share of units in hours where the whole estimate covers them."""
    d = iv.sort_values("t1")
    e = pd.merge_asof(ev.sort_values("ts"), d[["item_id", "t0", "t1"]], left_on="ts", right_on="t1", by="item_id", direction="forward", tolerance=pd.Timedelta(hours=2))
    e = e[e["t0"] < e["ts"]]
    u = e.groupby(["item_id", "t1"])["units"].sum()
    d = d.set_index(["item_id", "t1"])
    busy = d.index.isin(u.index)
    out = {"events": len(e), "hours": len(u), "units": int(u.sum())}
    for w in WAYS:
        usual = d.loc[~busy, w].groupby(level=0).median()
        x = d.loc[u.index, w]
        extra = (x - x.index.get_level_values(0).map(usual).fillna(0.0)).clip(lower=0.0)
        out[w] = dict(share=float(np.minimum(extra, u).sum() / max(u.sum(), 1)), hit=float(u[x >= u].sum() / max(u.sum(), 1)), missed=float(u[x <= 0].sum() / max(u.sum(), 1)))
    return out


def chance(ev, iv, shifts=(-50, -26, 26, 50)):
    """The same shares for hours the owner did NOT trade: every event moved by a day or two (and two hours). What capture() gives by luck, because other people trade as well."""
    r = [capture(ev.assign(ts=ev["ts"] + s * HOUR), iv) for s in shifts]
    return {w: {k: float(np.mean([x[w][k] for x in r])) for k in ("share", "hit", "missed")} for w in WAYS}


def followed(store, source, start, end, ids):
    """All listings of the items over the days, every suffix of an item as its own thing, with the app's low and high sales count."""
    from engine import forevergear as G
    from engine import foreverpack as FP
    runs, ex, times = [], [], []
    for d in pd.date_range(start, end):
        key = FP.pack_key(source, d)
        o = next((x for x in store.list(key)), None)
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


class Cached:
    """Keeps what was read in a folder on this PC, so a second run does not download again."""

    def __init__(self, store, folder):
        self.store, self.folder, self.name = store, folder, store.name
        os.makedirs(folder, exist_ok=True)

    def list(self, prefix):
        return self.store.list(prefix)

    def read_range(self, key, start, end):
        p = os.path.join(self.folder, key.replace("/", "__") + f".{start}-{end}")
        if not os.path.exists(p):
            data = self.store.read_range(key, start, end)
            with open(p, "wb") as f:
                f.write(data)
        with open(p, "rb") as f:
            return f.read()


def warm(store, source, start, end):
    """Downloads the packed days side by side, so that reading them one by one afterwards is quick."""
    from engine import foreverpack as FP

    def one(d):
        for o in store.list(FP.pack_key(source, d)):
            store.read_range(o.key, 0, o.size)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, pd.date_range(start, end)))


def gear_report(ev, lst):
    """Prints what the app called every gear purchase and sale that really happened, next to the same look-up at times when the owner did not trade (luck)."""
    for kind in ("buy", "sale"):
        e = ev[ev["single"] & (ev["kind"] == kind)]
        if not len(e):
            continue
        m = match_gear(e, lst)
        luck = pd.concat([match_gear(e.assign(ts=e["ts"] + s * HOUR), lst) for s in (-50, -26, 26, 50)])
        gone = lambda x: x["fate"].isin(["left", "relisted", "ran out", "unclear", "up"]).mean()
        print(f"\n### gear, real {kind}s: {len(m):,} units")
        print("  what we called them: " + ", ".join(f"{k} {v:.0%}" for k, v in m["fate"].value_counts(normalize=True).items()))
        print(f"  in the low count {m['low'].mean():.0%}, in the high count {m['high'].mean():.0%}; matched by luck at other times: {gone(luck):.0%}, low {luck['low'].mean():.0%}, high {luck['high'].mean():.0%}")
        print(f"  hours the matched ones had been seen listed: middle {m['seen_h'].median():.0f}")


def stock_report(ev, iv):
    """The same for commodities, with the owner's returned listings as a check that should find nothing."""
    for kind in ("buy", "sale", "expired", "removed"):
        e = ev[~ev["single"] & (ev["kind"] == kind)]
        if not len(e):
            continue
        c, luck = capture(e, iv), chance(e, iv)
        print(f"\n### commodities, real {kind}s: {c['events']:,} in {c['hours']:,} item-hours, {c['units']:,} units")
        for w in WAYS:
            print(f"  {w:<9} sees {c[w]['share']:.0%} of the units above the item's usual hour (luck {luck[w]['share']:.0%}); covers them {c[w]['hit']:.0%} (luck {luck[w]['hit']:.0%}); "
                  f"shows nothing {c[w]['missed']:.0%} (luck {luck[w]['missed']:.0%})")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("addon_file")
    ap.add_argument("--house", type=int)
    ap.add_argument("--cache", default="sales_check_cache")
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
    print(ev.groupby(["kind", "single"]).agg(events=("units", "size"), units=("units", "sum"), first=("ts", "min"), last=("ts", "max")).to_string())
    try:
        store = Cached(FV.RetryStore(HFStore(FV.hf_repo(), token)), a.cache)
        house = a.house
        if house is None:
            files = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)[-8:]
            fit = best_house(unpack_trend(first_realm(table(text, "prices"))), pd.concat([FD.from_csv_gz(store.read_range(o.key, 0, o.size)) for o in files], ignore_index=True))
            house = int(fit.index[0])
            print(f"\nhouse found by price: typical difference {fit['median'].iloc[0]:.1%} over {fit['size'].iloc[0]:,} item-days; the next best house differs by {fit['median'].iloc[1]:.1%}")
        start, end = (ev["ts"].min() - 3 * 24 * HOUR).normalize(), (ev["ts"].max() + 24 * HOUR).normalize()
        for commodity in (False, True):
            warm(store, FV.source_name(house, commodity), start, end)
        lst, _ = followed(store, FV.source_name(house, False), start, end, set(ev.loc[ev["single"], "item_id"]))
        gear_report(ev, lst)
        load = FV.load_source(store, house, True, start.date(), end.date(), item_ids=set(ev.loc[~ev["single"], "item_id"]))
        iv = classify_series(load.snapshots)
        iv = iv.assign(t0=iv["t0"].astype("datetime64[ns]"), t1=iv["t1"].astype("datetime64[ns]"), item_id=iv["item_id"].astype("int64"))
        stock_report(ev, iv)
    except Exception as e:
        print("Stopped:", type(e).__name__, FV.scrub(e)[:300])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
