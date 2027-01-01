"""Daily gear prices and estimated sales for the Crafting tab (v0.7.81), from Forever's regular auctions. WoW Forever only.

    python tools/forever_gear.py                 # report only: every house
    python tools/forever_gear.py --save          # store engine/h<house>/gear_daily.parquet

Covers the items recipes make or use that sell as single auctions, without a random suffix. Logic: engine/forevergear.py. Each run rebuilds the last whole US Eastern days (8 by default) and keeps
older stored days; nothing is deleted. The newest listings (gear_now) are stored by the half-hourly derive, not here.
The report also runs the Crafting tab's own calculation with and without the gear prices, to show what changes. Needs HF_TOKEN (write access to save). The dataset's name is blanked out.
"""
import argparse
import io
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import craft as CR  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevergear as G  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402
from forever_derive import AH_CUTS, from_bytes, house_labels, key_for, to_bytes  # noqa: E402
import forever_tables as FT  # noqa: E402


def daily_files(store, n):
    objs = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)[-n:]
    parts = [FD.from_csv_gz(store.read_range(o.key, 0, o.size)) for o in objs]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def money(x):
    return f"{x:,.2f}" if x is not None and np.isfinite(x) else "-"


def run(args, store, now=None, commit=FT.hf_commit):
    now, save = now or datetime.now(timezone.utc), bool(getattr(args, "save", False))
    lines, files, failed = [], {}, []

    def out(x=""):
        lines.append(x)
        print(x, flush=True)
    avail = [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(args.houses, avail) if h in avail] if avail else []
    today = pd.Timestamp(now).tz_convert(G.TZ).strftime("%Y-%m-%d")
    out("### forever gear")
    out(f"run at {pd.Timestamp(now).tz_convert(G.TZ):%Y-%m-%d %H:%M} ET; houses {', '.join(map(str, houses)) or 'none'}; {args.days} days; " + ("SAVE" if save else "REPORT ONLY (save = no)"))
    tab = {k: FT.read_key(store, T.KEYS[k]) for k in ("recipes", "reagents", "items")}
    recipes, reagents = (T.from_csv_gz(tab[k], k) for k in ("recipes", "reagents"))
    ids, names = G.craft_ids(recipes, reagents), G.suffix_names()
    if not houses or not ids:
        out("Nothing to do: no house, or the recipe tables are not stored (run Forever tables).")
        return dict(text="\n".join(lines), code=1, files={})
    items = CR.read_table(tab["items"])
    book, regs = CR.recipe_book(CR.read_table(tab["recipes"]), CR.read_table(tab["reagents"]))
    times_t = CR.read_table(FT.read_key(store, CR.TIMES_KEY))
    dailies, vend, labels = daily_files(store, CR.DAYS + 3), CR.vendor_items(items), house_labels(houses)
    out()
    out(f"  {'house':>5} {'packs':>5} {'files':>5} {'MB':>5} {'items':>6} {'days':>4} {'rows':>7} {'suffix only':>11} | {'priced before':>13} {'now':>6} {'sold on the AH':>14} {'profitable before':>17} {'now':>6} {'s':>4}")
    tops = []
    for h in houses:
        t0 = time.time()
        try:
            source = FV.source_name(h, False)
            runs, t, info = G.window(store, source, now, int(args.days), ids, names)
            d = G.daily(runs, t, today)
            if not len(d):
                out(f"  {h:>5} no gear of the recipes' in the files read")
                continue
            full = G.merge_daily(from_bytes(FT.read_key(store, key_for(h, "gear_daily"))), d)
            files[key_for(h, "gear_daily")] = to_bytes(full)
            hist, days = CR.history(dailies, h)
            cut = AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), AH_CUTS["alliance"])
            bn, gn = from_bytes(FT.read_key(store, key_for(h, "book_now"))), G.newest(store, source, now, ids, names)
            old = CR.craft_table(book, regs, items, hist, days, bn, cut, vend, times_t)
            new = CR.craft_table(book, regs, items, CR.with_gear(hist, days, full), days, CR.book_with_gear(bn, gn), cut, vend, times_t)
            g = new[new["sold_high"].notna() & (new["best"] == CR.AH)]
            out(f"  {h:>5} {info['packs']:>5} {info['files']:>5} {info['mb']:>5.0f} {d['item_id'].nunique():>6,} {d['day'].nunique():>4} {len(full):>7,} {info.get('suffix_only', 0):>11} | "
                f"{int(old['profit_typ'].notna().sum()):>13,} {int(new['profit_typ'].notna().sum()):>6,} {len(g):>14,} {int((old['profit_typ'] > 0).sum()):>17,} {int((new['profit_typ'] > 0).sum()):>6,} {time.time() - t0:>4.0f}")
            tops.append((h, new, g))
        except Exception as e:                       # one house failing must not stop the others
            failed.append(h)
            out(f"  {h:>5} FAILED: {FV.scrub(e)}")
    out("  'suffix only' = items of recipes that were only seen with a random suffix (left out); 'sold on the AH' = gear recipes whose auction price now beats the vendor")
    for h, new, g in tops:
        p = g[g["profit_typ"] > 0]
        out()
        out(f"### house {h}: {len(p)} gear recipes with a typical profit; {int((p['sold_day'] >= 1).sum())} of them sell 1+ a day at the low count; "
            f"{int((p['sold_high'] == 0).sum())} without any sale seen; {int((p['profit_now'] > 0).sum())} profitable now")
        out(f"  {'item':<38} {'sells for':>10} {'cost':>9} {'profit':>9} {'now':>9} {'sold low':>8} {'high':>7} {'up':>4} {'batch':>5}")
        for label, q in (("most profit per craft", p.head(int(args.top))), ("most profit a day at the low sales count", p.assign(x=p["profit_typ"] * p["sold_day"] / p["qty"]).nlargest(int(args.top), "x"))):
            out(f"  -- {label}")
            for r in q.itertuples():
                out(f"  {str(r.label)[:38]:<38} {money(r.sells_typ):>10} {money(r.cost_typ):>9} {money(r.profit_typ):>9} {money(r.profit_now):>9} {r.sold_day:>8.1f} {r.sold_high:>7.1f} {r.units_day:>4.0f} {int(r.batch):>5}")
    code = 1 if failed or not files else 0
    out()
    out(f"{len(files)} file(s), {FT.kb(sum(len(v) for v in files.values()))} in all" + (f"; FAILED: {', '.join(map(str, failed))}" if failed else ""))
    if save and files:
        try:
            commit(files, f"forever gear: {len(files)} house(s), to {today}")
            out("Saved in one commit.")
        except Exception as e:
            code = 1
            out(f"UPLOAD FAILED, the stored tables stay as they were: {FV.scrub(e)}")
    elif files:
        out("Report only: nothing stored.")
    return dict(text="\n".join(lines), code=code, files=files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all")
    ap.add_argument("--days", type=int, default=9, help="UTC days read before today (9 = 8 whole US Eastern days)")
    ap.add_argument("--top", type=int, default=12, help="gear recipes listed per house in the report")
    ap.add_argument("--save", action="store_true", help="store the tables (default: report only)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_gear needs HF_TOKEN (write access to save).")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        print(f"forever_gear failed: {FV.scrub(e)}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_gear.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
