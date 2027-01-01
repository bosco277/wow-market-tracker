"""Forever forecast lab: tests, on Forever's own history, whether prices can be forecast and whether acting on it would have made gold. REPORT ONLY: this job has no way to store anything.

    python tools/forever_forecast_lab.py                        # every house, the last 60 stored days, 1 / 3 / 7 days ahead
    python tools/forever_forecast_lab.py --houses 110,113,116   # fewer houses (the other houses are also a signal, so 'all' is the real test)
    python tools/forever_forecast_lab.py --market retail        # the same test on the stored retail history (v0.7.79): one region-wide market, so no other houses to compare with

Reads hourly/h<house>/ (price, stock and depth per hour) and daily/ (sales, cost of 20 units), both written by the "Forever daily tables" job, and the item table for groups.
What it does and its honesty rules: engine/forecastlab.py. Needs HF_TOKEN (read access is enough) and scikit-learn.
"""
import argparse
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from engine import forecastlab as L  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402
import forever_buy as FB  # noqa: E402
import forever_derive as FDV  # noqa: E402

NEEDED = ["item_id", "ts", "floor_gold", "units_listed", "u5", "u10", "p15", "p30", "flag_wipe", "flag_long_gap"]


def read_hourly(store, house, days):
    """The house's last `days` stored days, read a few files at a time."""
    from concurrent.futures import ThreadPoolExecutor
    keys = FB.history_keys(store, house)[-days:]
    with ThreadPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(lambda k: FD.hourly_from_bytes(store.read_range(k[1], 0, k[2])), keys))
    parts = [p[[c for c in NEEDED if c in p.columns]] for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=NEEDED)


def read_daily(store, days):
    from concurrent.futures import ThreadPoolExecutor
    objs = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)[-days:]
    with ThreadPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(lambda o: FD.from_csv_gz(store.read_range(o.key, 0, o.size)), objs))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


RETAIL = 0           # the house number the retail market gets in the lab


def retail_repo():
    from buy_windows import HF_REPO
    return HF_REPO


def read_retail(store, days):
    """(hourly, daily, groups) of the retail history in the shape the lab reads. Retail has one sales estimate (sold_day), used where Forever has its lower bound; the cost of 20 units and the
    share of hours with sales were never stored, so those signals stay blank."""
    import io
    from concurrent.futures import ThreadPoolExecutor
    from buy_windows import DAY_FILE
    objs = sorted((o for o in store.list("engine") if DAY_FILE.match(o.key) or o.key in ("engine/item_daily.parquet", "engine/item_groups.parquet")), key=lambda o: o.key)
    size = {o.key: o.size for o in objs}
    read = lambda key: pd.read_parquet(io.BytesIO(store.read_range(key, 0, size[key])))
    with ThreadPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(read, [k for k in size if DAY_FILE.match(k)][-days:]))
    hourly = pd.concat([p[[c for c in NEEDED if c in p.columns]] for p in parts if len(p)], ignore_index=True) if parts else pd.DataFrame(columns=NEEDED)
    daily = read("engine/item_daily.parquet") if "engine/item_daily.parquet" in size else pd.DataFrame()
    if len(daily):
        daily = daily.assign(house=RETAIL, sold_low_day=daily["sold_day"], turnover_day=daily["sold_day"] / daily["units_day"].where(daily["units_day"] > 0))
    groups = read("engine/item_groups.parquet") if "engine/item_groups.parquet" in size else pd.DataFrame()
    return hourly, daily, groups if {"item_id", "group"} <= set(groups.columns) else pd.DataFrame(columns=["item_id", "group"])


def run(args, store, now=None, cfg=None):
    now, t0 = now or datetime.now(timezone.utc), time.time()
    lines = []

    def out(x):                                          # shown as it goes, so a run that fails still says how far it got
        lines.append(x)
        print(x, flush=True)
    hs = tuple(sorted({int(x) for x in str(getattr(args, "horizons", "1,3,7")).split(",") if x.strip()}))
    cfg = cfg or L.LabCfg(horizons=hs)
    retail = getattr(args, "market", "forever") == "retail"
    avail = [] if retail else [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [RETAIL] if retail else [h for h in FV.parse_houses(getattr(args, "houses", "all"), avail) if h in avail] if avail else []
    out("### forever forecast lab")
    out(f"run at {now.strftime('%Y-%m-%d %H:%M')} UTC; {'RETAIL, one region-wide market' if retail else 'houses ' + (', '.join(map(str, houses)) or 'none')}; up to {args.days} stored days; "
        "REPORT ONLY (this job cannot store anything)")
    if not houses:
        out("Nothing to do: no house to read.")
        return dict(text="\n".join(lines), code=1)
    hourly = {}
    if retail:
        hl, daily, groups = read_retail(store, int(args.days))
        cuts = {RETAIL: 0.05}
        if len(hl):
            hourly[RETAIL] = hl
            d = pd.to_datetime(hl["ts"]).dt.normalize()
            out(f"  {d.nunique()} stored days, {d.min():%b %d} to {d.max():%b %d}; {(d.max() - d.min()).days + 1 - d.nunique()} missing in between; {len(groups):,} items with a group")
    else:
        labels = FDV.house_labels(houses)
        cuts = {h: FDV.AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), FDV.AH_CUTS["alliance"]) for h in houses}
        for h in houses:
            hl = read_hourly(store, h, int(args.days))
            if len(hl):
                hourly[h] = hl
            else:
                out(f"  house {h}: no hourly history stored")
        daily = read_daily(store, int(args.days))
        groups = FB.item_groups(store)
    out(f"read {sum(map(len, hourly.values())):,} hourly rows and {len(daily):,} daily rows in {time.time() - t0:.0f} s")
    for a in [int(x) % 24 for x in str(getattr(args, "anchors", "0")).split(",") if x.strip()]:
        c = replace(cfg, anchor=a)
        out("")
        out(f"################ forecasts made at {a:02d}:00 US Eastern")
        panel, names = L.build_panel(hourly, daily, groups, cuts, c)
        res = L.walk_forward(panel, names, c, log=out)
        out("")
        out(L.report(panel, names, res, c))
        del panel, res
    out(f"{time.time() - t0:.0f} s in all.")
    return dict(text="\n".join(lines), code=0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all")
    ap.add_argument("--market", choices=("forever", "retail"), default="forever")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--horizons", default="1,3,7", help="days ahead, separated by commas")
    ap.add_argument("--anchors", default="0", help="US Eastern hours the forecasts are made at, separated by commas (0 = midnight)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_forecast_lab needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(retail_repo() if args.market == "retail" else FV.hf_repo(), tok)))
    except Exception as e:
        import traceback
        where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)))
        print(f"forever_forecast_lab failed: {FV.scrub(e)}\n  at {FV.scrub(where)}".replace(retail_repo(), "<dataset>"))
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_forecast_lab.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
