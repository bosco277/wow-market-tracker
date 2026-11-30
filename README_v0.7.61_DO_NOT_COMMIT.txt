v0.7.61 (Nov 30): PHASE 2, BUY TARGETS ON WOW FOREVER. The app's Buy targets tab fills in per house.

WHAT CHANGES
  1. The "Forever daily tables" job now also stores each house's HOURLY history (one small file per house per day: lowest price, the price of the cheapest 15% of
     the units, units within 5% of the lowest price, data-quality flags). A day is merged with what is stored, so a shorter run never removes hours.
  2. A new step in the same workflow, right after the daily tables (only when save = yes): "Forever buy targets" (tools/forever_buy.py). For each house it works out,
     per item, three buy-below prices (good / great / steal) against the item's own last 7 days, how often each was actually reached on later days, and the cheapest
     hours of the day. It is the same engine the retail tab used. Item groups are the items' subclasses (Cloth, Herb, Metal & Stone ...).
     The resale check uses the assumed auction house cut (5% Alliance/Horde, 15% Blackwater) until you check the real ones in game.
  3. The app's Buy targets tab reads them for the house you pick (no tab change).

PLACEMENT: unzip into the MAIN folder of wow-market-tracker. Overwrite when asked.
  app.py, engine/foreverdaily.py, tools/forever_daily.py, tools/forever_daily.yml, .github/workflows/forever_daily.yml, tools/forever_buy.py (NEW),
  tests/test_forever_daily.py, tests/test_forever_buy.py (NEW), docs/DATA_CONTRACT.md

AFTER YOU PUSH: BACKFILL THE HOURLY HISTORY (one run at a time, each finished before the next; the packs make these quick)
  Actions > "Forever daily tables" > Run workflow, save = yes, everything else default except:
    1. days = 10, end_date = 2026-11-25
    2. days = 10, end_date = 2026-11-17
    3. days = 4,  end_date blank (today)
  Each saving run also runs the buy targets step at the end, so after run 3 every house has targets built from about two and a half weeks of history.
  Send me the report of run 3 (both parts: daily tables and buy targets). From then on the daily schedule (18:47 UTC) keeps both up to date by itself.
