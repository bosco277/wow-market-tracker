"""What Forever's regular auctions (gear and other single items) hold, before anything is built on them (v0.7.80). REPORT ONLY: this job has no way to store anything.

    python tools/forever_gear_report.py                      # every house, the newest 7 packed days
    python tools/forever_gear_report.py --houses 110 --days 3

Answers: how big the gear market is, whether random suffixes ("of the Bear") and other versions are in the data, how many recipes without a price would get one, how steady those prices are,
and whether sales can be seen. Logic: engine/forevergear.py. Started from the workflow "Forever health check" with report = gear. Needs HF_TOKEN (read access is enough).
"""
import argparse
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevergear as G  # noqa: E402
from engine import foreverpack as FP  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402

GEAR = ("Weapon", "Armor")


def pct(x):
    return "-" if x is None or not np.isfinite(x) else f"{x:.0%}"


def num(x, f=",.2f"):
    return "-" if x is None or not np.isfinite(x) else format(x, f)


def read_days(store, house, days):
    """(runs, example items, snapshot times, MB read) of the house's newest packed days of regular auctions."""
    objs = sorted((o for o in store.list(f"{FP.PACK_PREFIX}/{FV.source_name(house, False)}") if o.key.endswith("/ledger.parquet")), key=lambda o: o.key)[-days:]
    runs, ex, times = [], [], []
    for o in objs:
        r, e, t = G.read_runs(*G.read_pack(store.read_range(o.key, 0, o.size)))
        runs.append(r); ex.append(e); times.append(t)
    if not runs:
        return None
    return pd.concat(runs, ignore_index=True), pd.concat(ex, ignore_index=True).drop_duplicates("variant"), np.unique(np.concatenate(times)), sum(o.size for o in objs) / 1e6


def table(store, key, kind):
    size = {o.key: o.size for o in store.list("tables")}
    return T.from_csv_gz(store.read_range(key, 0, size[key]) if key in size else None, kind)


def commodity_ids(store, days):
    """Every item that was sold as a commodity in the newest stored days: these have prices already."""
    objs = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)[-days:]
    out = set()
    for o in objs:
        out |= set(FD.from_csv_gz(store.read_range(o.key, 0, o.size))["item_id"].dropna().astype(int))
    return out


def run(args, store, now=None):
    now, t0, lines = now or datetime.now(timezone.utc), time.time(), []

    def out(x=""):
        lines.append(x)
        print(x, flush=True)
    avail = [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(getattr(args, "houses", "all"), avail) if h in avail] if avail else []
    out("### forever gear report")
    out(f"run at {now:%Y-%m-%d %H:%M} UTC; houses {', '.join(map(str, houses)) or 'none'}; the newest {args.days} packed days; REPORT ONLY (this job cannot store anything)")
    items, recipes = table(store, T.KEYS["items"], "items"), table(store, T.KEYS["recipes"], "recipes")
    it = items.dropna(subset=["item_id"]).drop_duplicates("item_id").set_index("item_id")
    name, cls = it["name"].to_dict(), it["item_class"].to_dict()
    priced = commodity_ids(store, int(args.days))
    rec = recipes.dropna(subset=["crafted_item_id"])
    open_rec = rec[~rec["crafted_item_id"].astype(int).isin(priced)]
    products = set(open_rec["crafted_item_id"].astype(int))
    gear_products = {p for p in products if cls.get(p) in GEAR}
    out(f"{len(rec):,} recipes name what they make; {len(rec) - len(open_rec):,} make something that was traded as a commodity these days; {len(open_rec):,} do not "
        f"({len(products):,} different products, {len(gear_products):,} of them weapons or armor)")
    vendor = (pd.to_numeric(it["sell_price_copper"], errors="coerce") / G.GOLD).to_dict()
    sfx = G.suffix_names()
    suffixed, ex_rows, under = [], [], []
    parts, seen_any, mods, bonus, left, other = [], set(), Counter(), Counter(), Counter(), Counter()
    multi, fates, mb = [], [], 0.0
    out()
    out("### 1 the market, newest snapshot read")
    out(f"  {'house':>5} {'snapshots':>9} {'last (ET)':<11} {'listings':>8} {'items':>6} {'weapon/armor':>12} {'bid only':>8} {'stacks':>6} {'versions/item':>13} {'2+ versions':>11}")
    for h in houses:
        t1 = time.time()
        got = read_days(store, h, int(args.days))
        if got is None:
            out(f"  {h:>5}  no packed day of regular auctions")
            continue
        runs, ex, times, size = got
        mb += size
        lst = G.listings(runs, times)
        up = lst[lst["fate"] == "up"]
        v = G.versions(ex)
        per = up.groupby("item_id")["variant"].nunique()
        last = pd.Timestamp(times[-1]).tz_localize("UTC").tz_convert("America/New_York")
        out(f"  {h:>5} {len(times):>9} {last:%m-%d %H:%M} {len(up):>8,} {up['item_id'].nunique():>6,} {pct(up['item_id'].map(cls).isin(GEAR).mean()):>12} {pct(up['price'].isna().mean()):>8} "
            f"{pct((up['quantity'] > 1).mean()):>6} {num(per.mean()):>13} {pct((per > 1).mean()):>11}   ({len(runs):,} runs, {len(lst):,} listings, {time.time() - t1:.0f} s)")
        for x in v["mods"]:
            mods.update({m[0] for m in x})
        for x in v["bonus"]:
            bonus.update(x)
        for x in v["other"]:
            other.update(x)
        left.update(lst["left"])
        fates.append(lst[lst["known_start"]].assign(house=h, gear=lambda d: d["item_id"].map(cls).isin(GEAR), product=lambda d: d["item_id"].isin(products))[["house", "fate", "gear", "product", "price"]])
        # the price of each version of an item against the item's cheapest version, now
        b = up[up["price"].notna()].groupby(["item_id", "variant"])["price"].min().reset_index()
        b["n"] = b.groupby("item_id")["variant"].transform("size")
        multi.append(b[b["n"] > 1].assign(house=h).merge(v[["variant", "bonus", "mods"]], on="variant", how="left"))
        key = G.keys(ex, sfx)
        u = up[up["price"].notna()].assign(key=lambda d: d["variant"].map(key))
        u["suffix"] = u["key"].str.partition("|")[2]
        s = u[u["suffix"].isin(set(sfx.values()))].groupby(["item_id", "suffix"])["price"].agg(["min", "size"]).reset_index()
        suffixed.append(s.assign(house=h, listings=len(u)))
        u["vendor"] = pd.to_numeric(u["item_id"].map(vendor), errors="coerce").astype("float64")
        w = u[u["price"] < u["vendor"]]
        under.append(dict(house=h, n=len(w), gain=(w["vendor"] - w["price"]).sum(), spend=w["price"].sum(), prod=int(w["item_id"].isin(products).sum())))
        for label, ids in (("crafted, no price today", products), ("gear with a suffix", set(s["item_id"]) - products)):
            m = runs["item_id"].isin(ids)
            if m.any():
                ex_rows.append(G.exits(runs[m], lst, times, key).assign(house=h, what=label))
        low = G.hourly_lowest(runs, times, products)
        parts.append(G.product_table(low, lst, times, products).assign(house=h))
        seen_any |= set(low["item_id"])
        del runs, lst, low
    if not parts:
        out("Nothing to report: no packed days.")
        return dict(text="\n".join(lines), code=1)
    P = pd.concat(parts, ignore_index=True)
    M = pd.concat(multi, ignore_index=True)
    F = pd.concat(fates, ignore_index=True)
    out(f"  ({mb:,.0f} MB read)")
    out()
    out("### 2 versions: are random suffixes and the like in the data?")
    out(f"  other fields seen on an item: {', '.join(f'{k} ({n:,} versions)' for k, n in other.most_common(8)) or 'none'}")
    out(f"  modifier types seen: {', '.join(f'{k} ({n:,})' for k, n in mods.most_common(15)) or 'none'}")
    out(f"  {len(bonus):,} different bonus numbers seen; most used: {', '.join(f'{k} ({n:,})' for k, n in bonus.most_common(25)) or 'none'}")
    if len(M):
        spread = M.groupby(["house", "item_id"])["price"].agg(["min", "max", "size"])
        out(f"  {len(spread):,} house-items have 2+ versions listed with a price: the dearest version typically costs {num((spread['max'] / spread['min']).median(), '.1f')}x the cheapest")
        out(f"  of these, {pct(M.groupby(['house', 'item_id'])['bonus'].nunique().gt(1).mean())} differ in their bonus numbers, {pct(M.groupby(['house', 'item_id'])['mods'].nunique().gt(1).mean())} in their modifiers")
        out("  items with the most versions in one house (bonus numbers / modifiers, lowest price):")
        top = spread.sort_values("size", ascending=False).reset_index().drop_duplicates("item_id").head(8)
        for r in top.itertuples():
            out(f"    {name.get(r.item_id, r.item_id)} (item {r.item_id}, {cls.get(r.item_id, '?')}, house {r.house}): {r.size} versions")
            for x in M[(M["house"] == r.house) & (M["item_id"] == r.item_id)].sort_values("price").head(6).itertuples():
                out(f"      {num(x.price):>10}g  bonus {list(x.bonus)}  modifiers {[list(m) for m in x.mods]}")
    pm = M[M["item_id"].isin(products)]
    out(f"  crafted products with 2+ versions listed: {pm['item_id'].nunique():,}" + (": " + ", ".join(str(name.get(i, i)) for i in pm["item_id"].drop_duplicates().head(12)) if len(pm) else ""))
    S = pd.concat(suffixed, ignore_index=True)
    if len(S):
        g = S.groupby(["house", "item_id"])
        many = g["suffix"].size() > 1
        ratio = (g["min"].max() / g["min"].min())[many]
        out(f"  SUFFIXES by name: {S['item_id'].nunique():,} items carry one; {S['suffix'].nunique()} different suffixes; {S['size'].sum() / S.groupby('house')['listings'].first().sum():.0%} of all listings; "
            f"{pct(S['item_id'].isin(products).mean())} of them on crafted products")
        out(f"  an item listed with 2+ suffixes: the dearest suffix typically costs {num(ratio.median(), '.1f')}x the cheapest (a tenth of items {num(ratio.quantile(0.9), '.0f')}x or more)")
        rel = S.assign(rel=S["min"] / g["min"].transform("median"))[g["suffix"].transform("size") >= 5].groupby("suffix")["rel"].agg(["median", "size"])
        rel = rel[rel["size"] >= 30].sort_values("median", ascending=False)
        out("  cheapest price against the same item's middle suffix: " + ", ".join(f"{k} {v:.1f}x" for k, v in rel["median"].head(8).items()) + " ... " + ", ".join(f"{k} {v:.1f}x" for k, v in rel["median"].tail(5).items()))
    out()
    out("### 2b listed under what a vendor pays, newest snapshot")
    for r in under:
        out(f"  {r['house']:>5} {r['n']:>6,} listings ({r['prod']:,} of them crafted products): buy all for {num(r['spend'])}g, a vendor pays {num(r['gain'])}g more")
    out()
    out("### 3 recipes that would get a price")
    out(f"  {len(seen_any):,} of the {len(products):,} unpriced products were listed in at least one house; {len(seen_any & gear_products):,} of the {len(gear_products):,} weapons and armor")
    out(f"  {'house':>5} {'listed now':>10} {'listed at all':>13} {'up half the time':>16} {'typical n up':>12} {'2nd cheapest':>12} {'daily move':>10} {'likely sold 1+/day':>18} {'1+/week':>8}")
    for h, p in P.groupby("house"):
        s = p[p["seen"] > 0]
        out(f"  {h:>5} {int((p['now'] > 0).sum()):>10,} {len(s):>13,} {int((p['seen'] >= 0.5).sum()):>16,} {num(s['up'].median(), '.0f'):>12} {'+' + pct(s['gap2'].median()):>12} {pct(s['move'].median()):>10} "
            f"{int((p['sold_day'] >= 1).sum()):>18,} {int((p['sold_day'] >= 1 / 7).sum()):>8,}")
    out("  '2nd cheapest' = how far the second cheapest listing typically sits above the cheapest; 'daily move' = typical change of the day's middle lowest price")
    best = P[P["sold_day"] > 0].groupby("item_id").agg(sold=("sold_day", "sum"), price=("price", "median"), houses=("house", "nunique")).sort_values("sold", ascending=False).head(25)
    out("  crafted products that likely sell most, all houses together (likely sales a day, typical lowest price, houses):")
    for i, r in best.iterrows():
        out(f"    {str(name.get(i, i))[:40]:<40} {r['sold']:>7.1f}/day {num(r['price']):>10}g  {int(r['houses'])} houses")
    never = sorted(products - seen_any)
    kinds = Counter(cls.get(i) or "unknown" for i in never)
    out(f"  never listed: {len(never):,} products ({', '.join(f'{k} {n}' for k, n in kinds.most_common(8))})")
    out()
    out("### 4 what becomes of a listing (only listings seen from their start)")
    out(f"  time left, as Blizzard writes it: {', '.join(f'{k or chr(45)} ({n:,})' for k, n in left.most_common(8))}")
    for label, m in (("everything", F["fate"].notna()), ("weapons and armor", F["gear"]), ("unpriced crafted products", F["product"])):
        d = F[m & (F["fate"] != "up")]
        if len(d):
            c = d["fate"].value_counts(normalize=True)
            out(f"  {label:<27} {len(d):>9,} ended: left early and not reposted (likely sold) {pct(c.get('left', 0.0))}, reposted {pct(c.get('relisted', 0.0))}, ran out {pct(c.get('ran out', 0.0))}, unclear {pct(c.get('unclear', 0.0))}")
    out("  'likely sold' is a low count: part of 'reposted' can be a sale with another seller's listing following (see 5), sales in the last two hours count as 'ran out', and what was posted and sold "
        "between two snapshots is in no snapshot.")
    X = pd.concat(ex_rows, ignore_index=True)
    out()
    out("### 5 is it buying? share of listings gone by the next snapshot (about an hour), by price")
    out(f"  {'what':<24} {'time left':<10} {'place':<9} {'listing-hours':>13} {'gone':>7} {'reposted':>9}")
    for (what, left_, place), d in X.groupby(["what", "left", "place"]):
        c = d.groupby("gone")["hours"].sum()
        tot = c.sum()
        out(f"  {what:<24} {left_:<10} {place:<9} {tot:>13,} {c.get('gone', 0) / tot:>7.1%} {c.get('reposted', 0) / tot:>9.1%}")
    out("  if the cheapest go much faster than the dearer ones, the difference is buyers; the dearer ones' rate is the background of listings taken down (or, with MEDIUM and SHORT left, run out)")
    out(f"{time.time() - t0:.0f} s in all.")
    return dict(text="\n".join(lines), code=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all")
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_gear_report needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        import traceback
        where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)))
        print(f"forever_gear_report failed: {FV.scrub(e)}\n  at {FV.scrub(where)}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_health.txt"), "w", encoding="utf-8") as f:          # the health workflow's report file
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
