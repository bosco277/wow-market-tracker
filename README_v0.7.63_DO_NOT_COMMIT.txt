v0.7.63 - Crafting tab, step 1. Unzip over the repo root and push. Do not commit this README.
(If you have not pushed v0.7.62 yet, push that one first; this zip does not include its files.)

New:     craft.py               the crafting engine (the app reads it)
Changed: app.py                 new 'Crafting' tab between House flips and Forecasts; every other tab unchanged
         tests/test_craft.py, tests/test_app_smoke.py, docs/DATA_CONTRACT.md

Nothing to run on GitHub: the tab reads tables that already exist (recipes, items, daily files, the hourly order book).
After the push, Streamlit redeploys by itself; open the Crafting tab.
