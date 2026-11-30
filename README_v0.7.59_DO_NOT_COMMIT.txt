v0.7.59 (Nov 29): REPORT-ONLY profile option for Forever derive. No change to what derive stores or how it runs.

WHAT IT ADDS
  Forever derive has a new input, profile. With profile = yes it stores nothing: it runs derive for the house(s) you choose under Python's profiler and prints
  how many seconds each part takes (sales comparisons, hour-of-day profiles, price walls, shelves, ranges, ...), with the share of the total, and the 15 slowest
  functions. That tells us which of the three planned speed-ups to build first and how much each will save.

PLACEMENT: unzip into the MAIN folder of wow-market-tracker. Overwrite when asked.
  tools/forever_derive.py, tools/forever_derive.yml, .github/workflows/forever_derive.yml, tests/test_forever_derive.py

AFTER YOU PUSH
  Actions > "Forever derive" > Run workflow with houses = 110, profile = yes (save stays no, compare_packs stays no). About 5 minutes. Send me the report.
