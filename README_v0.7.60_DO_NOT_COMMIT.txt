v0.7.60 (Nov 29): QUICK DERIVE. Derive can now run every hour by adding only the new hours to the work it already did. Same tables as a full run.

WHAT CHANGES
  Forever derive has a new input, mode:
    full  (default) as before: rebuilds everything from the last 96 hours, refreshes the hour-of-day profiles and the past-buyouts list, and keeps its work in
          GitHub's own job cache (not your dataset) for the quick runs. Your Cloudflare Worker's morning run stays a full run (it does not send mode).
    quick loads only the snapshots since the last run, compares just the new hours (instead of all 95 hour-to-hour comparisons), reuses the kept work, the
          profiles and the buyouts, and redoes the per-item work (prices, ranges, walls, shelves) on the newest book. A test shows its tables are the same as a
          full run's at the same hour. It stores items, shelves, the House flips order book and calibration every run; the hourly charts every 6 hours.
          If it cannot use the kept work (first run, engine changed, kept work over 30 hours old), it does a full run instead and the report says why ("full*").
  The report has a new column, "run": full, quick +1 (one new hour added), or full*.
  An hourly quick schedule is built in, OFF until you set the repository variable FOREVER_DERIVE_HOURLY = yes (runs at :50 each hour).
  Also: flip shelves are stored even when a house has none, so the Flips tab can no longer show shelves that are gone. The banner says "Tables fresh / stale".

WHAT IT DOES NOT DO YET: speed-up 3 (doing the per-item work for all items at once). That waits for the real profile (v0.7.59) numbers.

PLACEMENT: unzip into the MAIN folder of wow-market-tracker. Overwrite when asked.
  app.py, engine/derive.py, tools/forever_derive.py, tools/forever_derive.yml, .github/workflows/forever_derive.yml,
  tests/test_derive_incremental.py (NEW), tests/test_forever_derive_quick.py (NEW), tests/test_forever_derive.py, docs/DATA_CONTRACT.md

AFTER YOU PUSH (one step at a time)
  1. If you have not yet: run Forever derive with houses = 110, profile = yes, and send me that report (it decides speed-up 3).
  2. Run Forever derive with save = yes (mode full). This keeps its work in the job cache. About 30 minutes.
  3. About an hour later, run it with save = yes, mode = quick. The report should say "quick +1" (or +2) for every house, and the times should be much lower.
     Send me that report and the run time.
  4. If it looks right, set the repository variable FOREVER_DERIVE_HOURLY = yes. Quick runs then happen every hour at :50, and the Worker's morning run stays full.
