v0.7.57 (Nov 28): FOREVER JOBS READ PACKED DAYS, plus small fixes. Nothing is deleted; no data format changes.

WHAT CHANGES
  1. Forever derive and the Forever daily tables now read each day that has a pack from that one packed file (one download instead of about 24), and
     only today's hours (not packed yet) from hourly files. Every hour is rebuilt exactly, so the results are the same; a test checks snapshots and
     derive tables are identical either way. If a pack cannot be read, that day is read from its hourly files as before, and the report says so.
     The derive report has a new column, "from packs" (for example "72 of 95" hours), and keeps "load s" / "calc s".
  2. "Cheap / expensive for this item": a price that has not moved now counts as normal, not expensive (equal past prices count half).
     The latest-listings report says "expensive now" instead of "dear now".
  3. The banner says "Daily build fresh / stale / very stale" and only warns after 26 / 36 hours, to suit a once-a-day build.
  4. Forever derive has no GitHub schedule any more (it only produced skipped runs); your Cloudflare Worker starts it.

WHAT IT DOES NOT DO YET (next build, v0.7.58): make derive itself fast. Measured on a pretend market the size of a real house, derive's time is spread over the
sales classifier, the hour-of-day profiles and the per-item price walls / shelves; packed files only cut the download part. v0.7.58 keeps the classifier's results
between runs and refreshes the profiles and flips once a day, so derive can run often.

PLACEMENT: unzip into the MAIN folder of wow-market-tracker. Overwrite when asked.
  app.py, lib.py, engine/forever.py, engine/market.py, tools/forever_daily.py, tools/forever_derive.py, tools/forever_derive.yml,
  .github/workflows/forever_derive.yml, tools/forever_latest.py, tests/test_forever_derive.py, tests/test_market.py, tests/test_forever_packed_load.py (NEW),
  docs/DATA_CONTRACT.md

AFTER YOU PUSH
  1. Run "Forever derive" with save = yes (or wait for the Worker at 7:40 AM). In the report, "from packs" should show most hours from packs, and "load s" should
     be lower than before (about 20-34 s per big house). Send me the report.
  2. Nothing else to do: the daily tables job picks up packs by itself on its next run.
Tip: the README_v0.7.5x_DO_NOT_COMMIT.txt files are in the repository; they are harmless, but you can delete them.
