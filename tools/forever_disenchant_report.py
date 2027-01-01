"""Would disenchanting pay on WoW Forever? (v0.7.83) REPORT ONLY: this job has no way to store anything.

    python tools/forever_disenchant_report.py --houses 110,119

Two ways to earn: buy listed gear under its disenchant value, and craft gear to disenchant it. Values: engine/disenchant.py (published odds, an estimate). Started from the workflow
"Forever health check" with report = disenchant. Needs HF_TOKEN (read access is enough).
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import craft as CR  # noqa: E402
from engine import disenchant as DE  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import forevergear as G  # noqa: E402
from engine import foreverpack as FP  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402
from forever_derive import AH_CUTS, from_bytes, house_labels, key_for  # noqa: E402
from forever_gear import daily_files, money  # noqa: E402
import forever_tables as FT  # noqa: E402

BONUSES = (0.0, 0.1, 0.25)


def run(args, store, now=None):
    now, lines = now or datetime.now(timezone.utc), []

    def out(x=""):
        lines.append(x)
        print(x, flush=True)
    avail = [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(args.houses, avail) if h in avail]
    items = CR.read_table(FT.read_key(store, T.KEYS["items"]))
    it = items.dropna(subset=["item_id"]).drop_duplicates("item_id").set_index("item_id")
    it.index = it.index.astype(int)
    gear = it[it["item_class"].isin(["Weapon", "Armor"])]
    ids = {n: int(i) for i, n in zip(it.index, it["name"]) if n in DE.MATERIALS}
    book, regs = CR.recipe_book(*(CR.read_table(FT.read_key(store, T.KEYS[k])) for k in ("recipes", "reagents")))
    dailies, vend, labels = daily_files(store, CR.DAYS + 3), CR.vendor_items(items), house_labels(houses)
    out("### forever disenchant report")
    out(f"run at {pd.Timestamp(now).tz_convert(G.TZ):%Y-%m-%d %H:%M} ET; houses {', '.join(map(str, houses))}; REPORT ONLY (this job cannot store anything)")
    out(f"materials not found by name: {', '.join(sorted(set(DE.MATERIALS) - set(ids))) or 'none'}; gear in the item table: {len(gear):,} ({gear['quality'].astype(str).str.capitalize().value_counts().to_dict()})")
    for h in houses:
        t0, cut = time.time(), AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), AH_CUTS["alliance"])
        bn = from_bytes(FT.read_key(store, key_for(h, "book_now")))
        low = CR.now_prices(bn)
        hist, days = CR.history(dailies, h)
        typ = hist.groupby("item_id")["price_day"].median()
        sold = hist.groupby("item_id")["sold_low_day"].median()
        p_now = {n: float(low.get(i, np.nan)) for n, i in ids.items()}
        p_typ = {n: float(typ.get(i, np.nan)) for n, i in ids.items()}
        prices = {n: np.nanmin([p_now[n], p_typ[n]]) if np.isfinite([p_now[n], p_typ[n]]).any() else np.nan for n in ids}       # the lower of now and typical: selling takes a while
        val = {int(i): DE.value(q, c, l, prices, cut) for i, q, c, l in zip(gear.index, gear["quality"], gear["item_class"], pd.to_numeric(gear["item_level"], errors="coerce"))}
        val = {i: v for i, v in val.items() if v}
        out()
        out(f"### house {h}: cut {cut:.0%}; {len(val):,} items with a disenchant value")
        out("  materials (now / typical gold, seen sold a day): " + "; ".join(f"{n} {money(p_now[n])} / {money(p_typ[n])}, {sold.get(ids[n], np.nan):,.0f}" for n in DE.MATERIALS if n in ids))
        source = FV.source_name(h, False)
        files = [f for d in (pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize() - pd.Timedelta(days=k) for k in (1, 0)) for f in G.hour_files(store, source, d)]
        if not files:
            out("  no listings read")
            continue
        ts, o = files[-1]
        r, _ = G.hour_runs(G.read_hour(store.read_range(o.key, 0, o.size), set(val)), ts)
        r = r[r["price"].notna()].assign(v=lambda d: d["item_id"].map(val), q=lambda d: d["item_id"].map(gear["quality"]).astype(str).str.capitalize())
        out(f"  listed now ({pd.Timestamp(ts).tz_localize('UTC').tz_convert(G.TZ):%m-%d %H:%M} ET): {len(r):,} that can be disenchanted")
        for b in BONUSES:
            w = r[r["price"] < r["v"] * (1 + b)]
            g = w[w["price"] < w["v"] * (1 + b) / 1.15]
            out(f"    with {b:.0%} bonus: {len(w):,} under their value, buy for {money(w['price'].sum())}g, worth {money((w['v'] * (1 + b) - w['price']).sum())}g more; {len(g):,} of them by 15%+, {money((g['v'] * (1 + b) - g['price']).sum())}g; "
                f"by quality {w['q'].value_counts().to_dict()}")
        w = r.assign(p=r["v"] - r["price"]).nlargest(8, "p")
        out("    best now: " + "; ".join(f"{gear['name'][i]} (level {gear['item_level'][i]}) {money(a)}g, worth {money(v)}g" for i, a, v in zip(w["item_id"], w["price"], w["v"])))
        # how many came up in the newest packed day, and how long they stayed
        packs = sorted((x for x in store.list(f"{FP.PACK_PREFIX}/{source}") if x.key.endswith("/ledger.parquet")), key=lambda x: x.key)
        if packs:
            runs, _, t = G.read_runs(*G.read_pack(store.read_range(packs[-1].key, 0, packs[-1].size)))
            runs = runs[runs["item_id"].isin(val)]
            l = G.listings(runs, t)
            l = l[l["known_start"] & l["price"].notna()].assign(v=lambda d: d["item_id"].map(val))
            l = l[l["price"] < l["v"] / 1.15]
            up = (l["last"] - l["first"]).dt.total_seconds() / 3600 + 1
            out(f"    newest packed day ({packs[-1].key.split('year=')[1][:22]}): {len(l):,} came up 15%+ under value, {money((l['v'] - l['price']).sum())}g in all; {(up <= 1).mean() if len(l) else 0:.0%} were gone by the next snapshot; "
                f"left early {(l['fate'].isin(['left', 'relisted'])).mean() if len(l) else 0:.0%}, ran out {(l['fate'] == 'ran out').mean() if len(l) else 0:.0%}")
        # craft to disenchant, at typical prices
        gd = from_bytes(FT.read_key(store, key_for(h, "gear_daily")))
        ct = CR.craft_table(book, regs, items, CR.with_gear(hist, days, gd), days, bn, cut, vend)
        c = ct.assign(de=ct["crafted_item_id"].map(val) * ct["qty"])
        c = c[c["de"].notna() & c["cost_typ"].notna()]
        for b in BONUSES:
            x = c[c["de"] * (1 + b) > c["cost_typ"]]
            y = x[x["de"] * (1 + b) > x["sells_typ"].fillna(0)]
            out(f"    craft to disenchant, {b:.0%} bonus: {len(x):,} of {len(c):,} recipes pay; for {len(y):,} it beats selling the item")
        x = c.assign(p=c["de"] - c["cost_typ"]).nlargest(10, "p")
        for z in x.itertuples():
            out(f"      {str(z.label)[:38]:<38} cost {money(z.cost_typ):>8} disenchanted {money(z.de):>8} profit {money(z.p):>8} | sold as it is {money(z.sells_typ):>8} ({z.best}), sold/day {money(z.sold_day)}")
        out(f"    {time.time() - t0:.0f} s")
    return dict(text="\n".join(lines), code=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_disenchant_report needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        import traceback
        where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)))
        print(f"forever_disenchant_report failed: {FV.scrub(e)}\n  at {FV.scrub(where)}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_health.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
