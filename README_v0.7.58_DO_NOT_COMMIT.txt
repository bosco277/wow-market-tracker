v0.7.58 (Nov 28): a REPORT-ONLY check to find out why derive got slower with packs. No change to what derive stores or how it runs.

WHY
  Your first derive with packs read 72 of 98 hours from packs, as designed, and its tables are proven identical to the hourly-file ones. But the calculation took about
  twice as long on every house (house 110: 196 s, against 91 s two days earlier), and loading was no faster. On a pretend house I could not reproduce the slowdown, so it has
  to be measured on your real data, all in one run so that GitHub's machine speed cannot muddy it.

WHAT IT ADDS
  Forever derive has a new input, compare_packs. With compare_packs = yes it stores nothing; it loads the house(s) you choose three ways in the same run:
    1 from the hourly files (as before v0.7.57)
    2 from the packed days (as now)
    3 from the packed days with each hour's rows grouped by item, the way Blizzard's own files are (a rebuilt hour comes back in auction id order)
  and prints, for each, the load time, the calculation time, the order of the rows, and whether the tables match the first.

PLACEMENT: unzip into the MAIN folder of wow-market-tracker. Overwrite when asked.
  engine/forever.py, tools/forever_derive.py, tools/forever_derive.yml, .github/workflows/forever_derive.yml,
  tests/test_forever_packed_load.py, tests/test_forever_derive.py, docs/DATA_CONTRACT.md

AFTER YOU PUSH
  Actions > "Forever derive" > Run workflow with houses = 110, compare_packs = yes (save can stay no). It takes about 10-15 minutes. Send me the report.
  Meanwhile the daily derive keeps working as now (from packs, about 34 minutes; minutes are free on a public repository).
