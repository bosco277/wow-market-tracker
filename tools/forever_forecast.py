"""Forever forecasts: the newest forecast for every item of every house, and the graded record of past ones.

    python tools/forever_forecast.py            # report only
    python tools/forever_forecast.py --save     # also store engine/h<house>/forecast_now.parquet and, after midnight, forecast_ledger.parquet

Made at the newest of four US Eastern hours (midnight, 6, noon, 18), from hourly/ and daily/ (written by the daily tables job) plus the newest hours straight from the snapshots.
The logic is engine/foreverforecast.py and the models are the forecast lab's (engine/forecastlab.py). Trains in the run itself: nothing is kept between runs.
Needs HF_TOKEN (write access when saving) and scikit-learn.
"""
import argparse
import io
import os
import sys
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from engine import forecastlab as L  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverforecast as FC  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402
import forever_buy as FB  # noqa: E402
import forever_derive as FDV  # noqa: E402
import forever_forecast_lab as LAB  # noqa: E402
import forever_tables as FT  # noqa: E402

MAX_AGE_HOURS = 3.0          # the newest reading may be this much older than the forecast hour; a house with older data gets no forecast (the app keeps the last one and shows its time)


def read_house(store, house, days, at, base_reader=None, pack_reader=None):
    """(hourly rows up to the forecast hour, how many came straight from snapshots)"""
    stored = LAB.read_hourly(store, house, days)
    last = pd.to_datetime(stored["ts"]).max() if len(stored) else at - pd.Timedelta(days=4)
    fresh = pd.DataFrame()
    if last < at - pd.Timedelta(hours=1):
        first = max(last, at - pd.Timedelta(days=4))
        hd = FV.load_house(store, house, first.date(), at.date(), kinds=("commodity",), on_error="skip", base_reader=base_reader, pack_reader=pack_reader)
        fresh = FC.fresh_hourly([s for s in hd.commodity.snapshots if first < s.ts < at])
    return FC.join_hourly(stored, fresh, at), len(fresh)


def run(args, store, now=None, cfg=None, commit=FT.hf_commit, base_reader=None, pack_reader=None):
    now, t0 = now or datetime.now(timezone.utc), time.time()
    lines, files, code = [], {}, 0

    def out(x):
        lines.append(x)
        print(x, flush=True)
    save = bool(getattr(args, "save", False))
    at, anchor = FC.last_anchor(now)
    day = FC.label_day(at, anchor)
    cfg = L.replace_anchor(cfg or L.LabCfg(), anchor)
    avail = [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(getattr(args, "houses", "all"), avail) if h in avail] if avail else []
    out("### forever forecasts")
    out(f"run at {now:%Y-%m-%d %H:%M} UTC; forecasts as of {anchor:02d}:00 US Eastern ({at:%Y-%m-%d %H:%M} UTC); houses {', '.join(map(str, houses)) or 'none'}; " + ("SAVE" if save else "REPORT ONLY (save = no)"))
    if not houses:
        out("Nothing to do: no house to read.")
        return dict(text="\n".join(lines), code=1, files={})
    labels = FDV.house_labels(houses)
    cuts = {h: FDV.AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), FDV.AH_CUTS["alliance"]) for h in houses}
    hourly = {}
    for h in houses:
        try:
            hl, n = read_house(store, h, int(args.days), at, base_reader, pack_reader)
            newest = pd.to_datetime(hl["ts"]).max() if len(hl) else None
            old = newest is None or newest < at - pd.Timedelta(hours=MAX_AGE_HOURS)
            out(f"  {h}: {len(hl):,} hourly rows ({n:,} straight from snapshots), newest {FDV.et(newest) if newest is not None else '-'} ET" + ("; TOO OLD, no forecast for this house" if old else ""))
            if len(hl):
                hourly[h] = hl
            if old:
                code = 1
        except Exception as e:                       # one house failing must not stop the others
            code = 1
            out(f"  {h}: FAILED: {FDV.cause(e)}")
    daily = LAB.read_daily(store, int(args.days))
    out(f"read in {time.time() - t0:.0f} s")
    panel, names = L.build_panel(hourly, daily, FB.item_groups(store), cuts, cfg)
    del hourly
    fc = FC.make(panel, names, day, cfg, out) if len(panel) else pd.DataFrame()
    if fc.empty:
        out("No forecast: too little history, or no item with readings in the last hours.")
        return dict(text="\n".join(lines), code=1, files={})
    made = [h for h in houses if (fc["house"] == h).any()]
    for h in made:
        files[FDV.key_for(h, "forecast_now")] = FDV.to_bytes(FC.now_table(fc, h, at))
    live = {}
    if anchor == 0:                                  # only midnight forecasts go on the record: their days are calendar days
        for h in made:
            try:
                data = FT.read_key(store, FDV.key_for(h, "forecast_ledger"))
                old = pd.read_parquet(io.BytesIO(data)) if data else None
            except Exception as e:                   # a record that cannot be read is never replaced by a fresh one
                code = 1
                out(f"  {h}: the record could not be read, so it is left as it is: {FDV.cause(e)}")
                continue
            led = FC.update_ledger(old, FC.ledger_rows(fc, h, day, at), panel, h)
            files[FDV.key_for(h, "forecast_ledger")] = FDV.to_bytes(led)
            live[h] = led
    out("")
    out(f"  {'horizon':>7} {'forecasts':>9} {'says wait':>17} {'says buy now':>16}")
    for H, r in fc.groupby("horizon"):
        out(f"  {H:>5} d {len(r):>9,} {(r['p_drop'] >= cfg.wait_at).mean():>17.0%} {(r['p_drop'] < cfg.buy_below).mean():>16.0%}")
    if live:
        g = FC.grade_live(pd.concat(live.values(), ignore_index=True))
        out("")
        out("### the record so far (midnight forecasts, written down before their days happened)" if len(g) else "The record starts now: nothing is graded yet.")
        for r in g.itertuples():
            out(f"  {r.horizon} day(s): {r.cases:,} graded from {r.days} midnight(s); misses {r.vs_stay:.2f} x 'stays put'; 80% range held {r.held80:.0%}; chance of 10%+ cheaper: skill {r.skill_cheaper:+.0%}")
    out(f"{len(files)} file(s), {FT.kb(sum(map(len, files.values())))}; {time.time() - t0:.0f} s.")
    if save:
        try:
            commit(files, f"forever forecasts: {len(made)} house(s), {anchor:02d}:00 ET")
            out("Saved in one commit.")
        except Exception as e:
            code = 1
            out(f"UPLOAD FAILED: {FDV.cause(e)}")
    else:
        out("Report only: nothing stored.")
    return dict(text="\n".join(lines), code=code, files=files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all", help="all (default), or house numbers separated by commas (the other houses are also a signal, so 'all' is the real thing)")
    ap.add_argument("--days", type=int, default=60, help="use at most the last N stored days of hourly history")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_forecast needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        import traceback
        where = " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in reversed(traceback.extract_tb(e.__traceback__)))
        print(f"forever_forecast failed: {FV.scrub(e)}\n  at {FV.scrub(where)}")
        return 1
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_forecast.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
