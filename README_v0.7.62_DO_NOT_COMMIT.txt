v0.7.62 - cleanups (A). Unzip over the repo root and push. Do not commit this README.

Changed:
  engine/targets.py        buy-target chances always in order (a steal is never shown as more likely than a great; 1 day never above 3 days)
  tools/forever_buy.py     the report sample matches what the app shows by default and marks 'extreme' / 'no chance' targets
  engine/foreverdaily.py   gold in play ignores listings priced over 10x the item's normal price
  tests/...                new tests for all three
  docs/DATA_CONTRACT.md    notes

Nothing to run by hand. The next scheduled Forever daily tables run (18:47 UTC) uses all of it.
Do NOT use rebuild = yes to clean old days: the old gold-in-play figures age out on their own.
