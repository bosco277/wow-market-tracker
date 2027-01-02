"""The confidence label of every item, from its own track record (v0.7.91; logic: trackrecord.py). WoW Forever only.

    python tools/forever_confidence.py                 # report only: every house
    python tools/forever_confidence.py --save          # store engine/h<house>/confidence_record.parquet and confidence_days.parquet

Reads the stored day files (daily/d_YYYY-MM-DD.csv.gz) and works both tables out again from them each time; nothing else is read and nothing is deleted.
Runs in the "Forever daily tables" job, after the day files are stored. Needs HF_TOKEN (write access to save). The dataset's name is blanked out.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

import trackrecord as TR  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine.loader import HFStore  # noqa: E402
from forever_derive import key_for, to_bytes  # noqa: E402
import forever_tables as FT  # noqa: E402

COLUMNS = ["house", "kind", "item_id", "day", "hours", "price_day", "sold_day", "sold_high_day"]


def read_days(store, n):
    """(the last n stored days as one table, whether older days exist)."""
    objs = sorted((o for o in store.list(f"{FD.DAILY_DIR}/") if FD.parse_day_key(o.key)), key=lambda o: o.key)
    with ThreadPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(lambda o: FD.from_csv_gz(store.read_range(o.key, 0, o.size))[COLUMNS], objs[-n:]))
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)), len(objs) > n


def run(args, store, now=None, commit=FT.hf_commit):
    now, save, t0 = now or datetime.now(timezone.utc), bool(getattr(args, "save", False)), time.time()
    lines, files, failed = [], {}, []
    out = lines.append
    daily, older = read_days(store, int(args.days))
    avail = sorted(int(h) for h in daily["house"].unique())
    houses = [h for h in FV.parse_houses(args.houses, avail) if h in avail] if avail else []
    out("### forever confidence")
    out(f"run at {pd.Timestamp(now).tz_convert('America/New_York'):%Y-%m-%d %H:%M} ET; {daily['day'].nunique()} stored days to {daily['day'].max() if len(daily) else '-'}; " + ("SAVE" if save else "REPORT ONLY (save = no)"))
    if not houses:
        out("Nothing to do: no stored days.")
        return dict(text="\n".join(lines), code=1, files={})
    out("")
    out(f"  {'house':>5} {'items':>6} {'High':>6} {'Medium':>6} {'Low':>6} | how often the next 3 days held: {'High':>6} {'Medium':>6} {'Low':>6}")
    total = []
    for h in houses:
        try:
            rec, days = TR.build(daily, h)
            if older:
                days = days.iloc[TR.MEMORY + TR.SPAN:]              # the first days read lack the checks before them: their labels would be too low
            if rec.empty or days.empty:
                out(f"  {h:>5} not enough days yet; the stored tables are left as they are")
                continue
            files[key_for(h, "confidence_record")], files[key_for(h, "confidence_days")] = to_bytes(rec), to_bytes(days)
            s = TR.summary(days)
            share = lambda x: "-" if s[x]["graded"] == 0 else f"{s[x]['share']:.0%}"
            out(f"  {h:>5} {sum(v['items'] for v in s.values()):>6,} " + " ".join(f"{s[x]['items']:>6,}" for x in TR.LABELS) + " | " + " " * 32 + " ".join(f"{share(x):>6}" for x in TR.LABELS))
            total.append(days)
        except Exception as e:                       # one house failing must not stop the others
            failed.append(h)
            out(f"  {h:>5} FAILED: {FV.scrub(e)}")
    if total:
        s = TR.summary(pd.concat(total, ignore_index=True))
        out("  all houses, held: " + ", ".join(f"{x} {s[x]['share']:.0%} of {s[x]['graded']:,}" for x in TR.LABELS if s[x]["graded"]))
    code = 1 if failed or not files else 0
    out("")
    out(f"{len(files)} file(s), {FT.kb(sum(len(v) for v in files.values()))}; {time.time() - t0:.0f} s" + (f"; FAILED: {', '.join(map(str, failed))}" if failed else ""))
    if save and files:
        try:
            commit(files, f"forever confidence: {len(files) // 2} house(s)")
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
    ap.add_argument("--days", type=int, default=150, help="use at most the last N stored days (default 150)")
    ap.add_argument("--save", action="store_true", help="store the tables (default: report only)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_confidence needs HF_TOKEN (write access to save).")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        print(f"forever_confidence failed: {FV.scrub(e)}")
        return 1
    print(r["text"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_confidence.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
