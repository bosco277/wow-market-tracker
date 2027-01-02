# WoW Forever Market Desk: handoff for Claude Code

This file is the working brief for this repository. Claude Code reads a `CLAUDE.md` at the repo root at the start of every session. It was written at the
handoff from a Claude chat (Dec 31 2026), which worked without repo access by sending zips of changed files that the owner pushed by hand. From here on,
work directly in the repo.

**Source of truth.** Where this brief and the code disagree, the code wins. `docs/DATA_CONTRACT.md` is the detailed, append-only changelog of every
decision and measurement, version by version (v0.7.x). Read its last ~300 lines before changing anything in the Forever pipeline.

**First step in any new session:**
1. Check `git log` to see which version is actually on `main`. On Dec 31 2026 `main` was still **v0.7.71**; v0.7.72 (with the v0.7.73 fixes) is on branch `claude/v0.7.72`.
2. Read the latest entry in `docs/WORKLOG.md`: what the last session did, and questions waiting for the owner.
3. List your open PRs (`gh pr list`) and check whether the owner merged, commented on or closed any.

---

## 1. What this is

This is a Bloomberg-style trading and crafting-arbitrage desk for **WoW Forever only**. Retail WoW is retired; retail code and data still exist in the repo
and in Backblaze but aren't used.

- **Data.** Hourly auction-house snapshots are stored in a private Hugging Face dataset (the "Forever dataset").
- **Processing.** GitHub Actions jobs turn the snapshots into tables.
- **App.** A Streamlit app (`app.py` + `lib.py` at the root) reads the tables.
- **Storage rule.** Keep everything on Hugging Face. Nothing in the Forever pipeline uses Backblaze.

## 2. Working with the owner (read this first)

- **Who they are.** The owner directs; you are technical director and engineer. Explain things in plain language, because the owner is not a programmer.
  Keep replies short: results first, no recaps of steps.
- **They run you in Auto mode, often unattended for hours or overnight.** Keep working without stopping for questions: take the most reasonable reading,
  write down which reading you took, and carry on. Section 2a says how.
- **Talk designs through first.** For anything that changes what the app shows or how numbers are calculated, the owner wants to agree the design. The owner
  often says "don't make revisions until we talk this out". When they're away, build it on your branch and explain it in the PR (2a). The owner decides by
  merging, or not.
- **Make each step conditional on the last result.** For runs and migrations, look at each result before the next step. Don't fire off a fixed list of runs.
  An early mistake was a backfill run that made no sense because the data start date hadn't been checked first.
- **Keep every app tab unless the owner says to remove one.** In v0.7.48 a port replaced all the tabs and the owner called it a catastrophe. When porting or
  refactoring, keep existing functionality identical.
- **Irreversible actions need an explicit decision from the owner.** This covers deleting data, raw files or old hourly files. Compaction is copy-only.
  Nothing raw has been deleted.

### 2a. Unattended runs, git and backups

**Never push to `main` and never merge into it. The owner reviews and merges everything.** `main` is live: the Streamlit app redeploys from it, and the
scheduled Actions jobs run its code.
- **Your branches.** Work on branches in this repository (not a separate fork, so Actions and tests work the same) named `claude/<topic>`, for example
  `claude/gear-auctions`. Use one branch per piece of work, started from the latest `main`. Commit small, push often; the pushed branches are the backup copies.
- **A pull request for each branch** (`gh pr create`), left open for the owner. The description says, in plain language and in this order:
  1. what changes for the owner: what the app will show differently, or which numbers change and by how much
  2. the evidence: tests passing, and the reports or analysis behind it
  3. anything the owner must do after merging, such as a variable to set or a run to start
  4. a note for `docs/DATA_CONTRACT.md`, included in the branch

  Bump the version (`v0.7.73`, ...) in each PR so versions stay in order.
- **Keeping up with `main`.** Stack dependent work on the earlier branch and say so in the PR. If `main` moves on, rebase or merge `main` into your branch;
  never rewrite a branch the owner may already be reviewing.
- **No force pushes,** except on a branch of yours that has no open PR yet. Never delete branches; old ones are the backups.
- **Deleting anything** in the dataset or in Backblaze needs an explicit decision from the owner.

**GitHub Actions:**
- **Testing your branch.** Run a workflow from your branch's code with `gh workflow run <workflow> --ref claude/<topic>`. This works for workflows that
  already exist on `main`; a brand-new workflow only becomes startable once the owner merges it. Scheduled runs always use `main`'s code.
- **Report-only runs** (`save = no`) can be started whenever you need their numbers, with `gh workflow run ...`. Read their reports yourself with `gh run`.
- **Save runs** only when the report-only run looked right, one house or window at a time where that's an option. Save runs write copy-only and Hugging Face
  keeps commit history.
- **Don't overlap a job with itself,** and don't push changes to a workflow while that workflow is running.
- **Don't change repository secrets.** Change repository variables only when the work needs it, and log it.

**The work log.** Keep `docs/WORKLOG.md`, appending a dated entry per session. It's what the owner reads the next morning. Each entry covers:
- what you did, and what you found, in a few plain sentences each
- the branches you pushed and which PRs wait for review, best merge order first
- which runs you started and their results
- every judgment call you made while the owner was away, and questions waiting for the owner, **at the top** of the entry

**Number crunching.** Long analyses go in `analysis/<date>-<topic>/` as a script plus its output (a table, a chart, a short written finding). Rules:
- Never put raw dataset files or anything naming an account or character in the repo; it's public.
- Write down what you learn in WORKLOG and, where it's a decision, in `docs/DATA_CONTRACT.md`.
- If a question can't be answered with the data, say so instead of guessing.

**When stuck.** If a step fails twice the same way, stop that thread, write down what you tried in WORKLOG, and move on to the next open item rather than
retrying in a loop.

### Hard rules

- **Never name an account or a character.** Not in reports, logs, commit messages, issues or files. The dataset id is private: never print it, and scrub it
  from errors (`engine/forever.py: scrub`).
- **No secrets in the repo.** `HF_TOKEN` is a GitHub secret. The Cloudflare Worker has its own `GITHUB_PAT` secret.
- **The repo is public,** so anything committed is public.

## 3. The pipeline

```
Cloudflare Worker (owner's) ──dispatch──> "Hourly Auction Extractor" (Forever's clock, every 30 min; also the retail fetch unless RETAIL_JOBS = off)
                                            ├─ job `clock` (tools/forever_clock.py) starts the daily jobs below when they are due
                                            └─ its completion starts ──> "Forever Auction Extractor" (fetch_forever.py) ── its last step starts ──> quick "Forever derive"
                                                                                              │   ──> HF dataset: raw hourly snapshots per house
                                                                                              │
  "Forever compact"        daily 06:30 UTC  (FOREVER_COMPACT_BUILD=yes)  copy-only packs: packed/<source>/year=/month=/day=/ledger.parquet
  "Forever daily tables"   daily 18:30 UTC  (FOREVER_DAILY_BUILD=yes)    daily/d_YYYY-MM-DD.csv.gz + hourly/h<house>/h_YYYY-MM-DD.parquet
        └─ buy step  (tools/forever_buy.py, after a saving run)          engine/h<house>/buy_{targets,calibration,when,meta}.parquet + post_when.parquet
        └─ confidence step (tools/forever_confidence.py)                     engine/h<house>/confidence_{record,days}.parquet
  "Forever derive"  full: daily, dispatched by the Cloudflare Worker "forever-derive" (cron 12:40 UTC)
                    quick: after every Forever fetch (v0.7.75)          engine/h<house>/*.parquet (items, shelves, flips, calibration, book_now, gear_now, de_now, ...)
  "Forever tables"         daily (FOREVER_TABLES_DAILY=yes)              tables/forever_{items,recipes,reagents}.csv.gz + meta (Forever static data)
  "Forever craft times"    manual                                        tables/forever_craft_times.csv.gz (cast/cooldown per recipe, Forever client)
  "Forever forecasts"      midnight, 6, noon, 18 ET (FOREVER_FORECAST_BUILD=yes)   engine/h<house>/forecast_{now,ledger}.parquet
  "Forever latest listings" hourly :45, now OFF (FOREVER_LATEST_BUILD not yes): redundant with the hourly quick derive
  "Forever failure alert"  on completion of the jobs above                opens/comments/closes a GitHub issue per failing job
                                                                                              │
                                                             Streamlit app (app.py) reads engine/h<house>/*.parquet, tables/*, daily/*
```

**Two things to know.**
- **Never delete or disable "Hourly Auction Extractor",** even with retail off: it is Forever's clock. To stop retail, set the repository variable `RETAIL_JOBS` to `off`.
- **Don't rely on GitHub's own timers.** They start hours late or not at all. New daily jobs go in `JOBS` in `tools/forever_clock.py`. Jobs that keep work in
  GitHub's job cache (the derive) must be *started* by another job (`gh workflow run`), not chained with `workflow_run`: GitHub gives chained runs a read-only cache.
  GitHub does not run the failure alert after a job started that way, so list such a job in `WATCHED` in `tools/forever_alert_sweep.py`.

**Reproducing it.** Each job has a script in `tools/` and a workflow. Workflows live in `.github/workflows/`, with a copy in `tools/*.yml`; tests check the
copies match. Most jobs are **report-only unless `save = yes`**, and the report appears on the run's summary page and as an artifact.

## 4. Houses and market facts

- **Houses with data (12):**

  | Ruleset | Houses |
  |---|---|
  | PvP | 110, 113, 116 |
  | PvE | 111, 114, 117 |
  | RP | 119, 120, 121 |
  | RP-PvP | 123, 124, 125 |

- **Empty houses:** 112, 115, 118.
- **Neutral houses:** the third in each ruleset (116, 117, 121, 125). The picker labels come from `engine/houses.json`.
- **House 116 is confirmed** (Blackwater, neutral) by a listing test.
- **Data start:** snapshots begin Nov 12 2026, 11:22 PM ET.
- **AH cuts (checked in game Dec 1 from sale mails):** 5% on faction houses, 15% on neutral.
  - The cut is rounded down to the copper.
  - The deposit is refunded on a sale, so it is not subtracted.
  - The numbers live in `AH_CUTS` in `tools/forever_derive.py` and `FEES` in `houseflip.py`; a test keeps them equal.
- **Sales are lower bounds.** A listing posted and sold inside one hour is in no snapshot. Never build a hard cap on sales; show it as a warning.

## 5. Repo map (Forever parts)

| File | What it does |
|---|---|
| `app.py` | Streamlit app. Tabs: **Right now, Market, Buy targets, Flips, House flips, Crafting, Disenchant, Watch list, Forecasts, Confidence** (v0.7.89: only the open one is worked out). Ruleset → House picker; state kept in the page address. |
| `lib.py` | Front-end helpers: `freshness`, `buy_view`, `gsc` / `gsc_cell` (gold as 12g 05s 06c), ... **Do not delete.** The app crashed when it was removed once. |
| `forever_lib.py` | Picker helpers, `apply_now`, reading daily files, `scrub` |
| `houseflip.py` | House flips: buy on neutral, resell on faction (or reverse with bigger margins / high velocity), fees, footnote, Auctionator list format |
| `craft.py` | Crafting engine: recipe book, per-day costs, the `Planner` buy-or-craft tree (loop-safe, cooldowns, Dinkelbach for gold/hour), `NowBook` (buying up the live listings), `suggest_batch`, vendor list, breakdown |
| `rightnow.py` | The Right now tab: this hour's best buys and crafts |
| `trackrecord.py` | Confidence labels from each item's own record (v0.7.91): daily checks of sales and price against the 3 days after; the job is `tools/forever_confidence.py` |
| `watch.py` | Watch lists (items / recipes per house) in the page address: `wi`, `wr` |
| `engine/forever.py` | Loading snapshots (pack-aware), retries, scrubbing |
| `engine/foreverpack.py` | Copy-only ledger packs (round-trip check before storing, sha256 read-back after) |
| `engine/foreverdaily.py` | Daily tables, hourly history, gold-in-play outlier filter |
| `disenchant.py` | Disenchanting: what gear turns into and is worth, the Arcane Salvager, bargains (`de_now`). At the root because the app does not load `engine` |
| `engine/forevergear.py` | Gear (single auctions): following listings, suffix names, daily prices and estimated sales (`gear_daily`), newest listings (`gear_now`) |
| `engine/derive.py` | Derive (full / quick with the Actions cache) |
| `engine/targets.py` | Buy targets (tiers good / great / steal; calibrated chances; `ordered_chances`) |
| `engine/postwhen.py` | "When to post": best hour / weekday, learned on one half of the days, graded on the other |
| `engine/forevercraft.py` | Craft times from Forever's client tables via wago.tools (product `wowf`, build line 1.60.x; never Classic Era) |
| `tools/forever_*.py` | The job scripts |
| `tests/` | pytest suite (~1,100+ tests); see 6. |
| `docs/DATA_CONTRACT.md` | The changelog and decision record |

## 6. Tests

- **Run them:** `python -m pytest -q tests/<file>`. The full suite is large.
- **Slow files:** `tests/test_forever_buy.py` takes about 3 minutes; the derive tests are slow too.
- **App tests** (`tests/test_app_smoke.py`) run `app.py` against a fake Streamlit that records every table (`st.seen`) and widget call:
  - `run_app(data, query=..., session=..., selected_row=..., only_for=...)`
  - `craft_data()` builds the made-up crafting world from `tests/test_craft.py: world()`.
- **Add tests with every change.** A feature isn't done until its tests pass.

## 7. State of the app (as delivered in v0.7.72)

- **Gold display.** Every gold column on every tab shows as **12g 05s 06c** through a pandas Styler; the numbers stay numeric underneath, so sorting works.
  `column_config` leaves gold columns to `gold_text()`.

### Buy targets

- **Columns:**
  - the median, the target and its depth
  - calibrated chances of the target being reached within 1, 3 and 7 days
  - units near the floor
  - **Saving per unit**, **Resale profit per unit** (after the cut) and **Worth**
  - **Sold/day** and **Days to sell near floor**
- **Extras:** an Auctionator export. The app hides targets more than 50% under the median unless a box is ticked.

### Crafting

- **Recipes.** Forever's recipes only (about 2,040 that make an item; the 287 Season of Discovery ones in Blizzard's data are left out, v0.7.90), priced per craft from the last 7 days.
- **Prices:**
  - **Reagents** cost the average of their cheapest 20 units (buy20), falling back to the lowest price.
  - **Crafted items** sell at their lowest listing, after the cut.
  - **Vendor reagents** always cost their vendor price. There's a built-in name list; the owner adds or removes names in the page address (`vadd`, `vdrop`).
- **My professions** (`prof`). The buy-or-craft tree only crafts reagents with ticked professions. Two modes: most profit per craft, or most gold per hour.
  - Cooldown recipes are never chosen as a step automatically; forcing Craft allows them.
  - Auto / Buy / Craft overrides per component in the breakdown.
- **Craft times** come from Forever's client: 2,309 of 2,311 recipes matched. Gold/hour counts casting time only.
- **Batch.** Suggested by default: keep adding crafts while the next craft's reagents cost less than it sells for, at current listings.
  - The sales cap is optional and off by default.
  - Days to sell is always shown.
- **Gear** (v0.7.81) is priced from its own tables, `gear_daily` and `gear_now`. Its sales are a low and a high estimate; suggested batches are held to the low one.
- **Disenchanting** (v0.7.83): "I can disenchant" lets it compete with the auction house and the vendor; its profit column shows either way.
- **Table columns (20):** typical and "now, one craft" are kept strictly apart; "Batch profit now" is separate.
- **Filters:** money-losers are shown by default, sorted to the bottom. The sales filter removes blank rows unless "Keep crafts sold to a vendor" is
  ticked.
- **Vendor flips:** items listed under what a vendor pays.

### Disenchant tab (v0.7.83)

- Gear listed under what its materials sell for, the most to pay, and an Auctionator list.
- **The odds** were checked against 1,374 real disenchants (v0.7.84); greens of item level 31 to 40 and 56+, blues under 56 and epics hardly or not at all. Epics count as 1 Nexus Crystal.
- **Arcane Salvager** (measured): one more at the top of every dust and essence range, nothing for shards, so nothing for blue gear.

### Watch list

- Items and recipes per house, kept in the page address; Buy now flags and Auctionator lists.
- Gear without auction data shows its vendor price only.

### When to post

- Shown in item details and recipe breakdowns.
- **Rules:** a best hour only counts as a "rhythm" if its graded lift is at least 2% and the correlation of the 24 hourly values between the two halves of
  the data (replication) is at least 0.50, with 8+ days of history.
- **Day of week** turns on at 42 days of history (around mid-January 2027).
- **Prices only:** the hourly history has no per-hour sales.

### Forecasts tab (v0.7.77)

- The newest forecast of every item, made every 6 hours by "Forever forecasts" (variable `FOREVER_FORECAST_BUILD`), then the graded record of the midnight ones.
- The models are the forecast lab's (`engine/forecastlab.py`). Change them there, run "Forever forecast lab", and only keep what it proves.

### Confidence tab

Forecasts: fed by "Forever forecast" every 6 hours (v0.7.77). Confidence: each item's own track record (v0.7.91).

## 8. Key measurements and decisions (details in DATA_CONTRACT)

- **Full derive** takes about 30 minutes. `detect_flips` is about 78% of it, because it re-runs `classify_series`.
  - The quick hourly derive takes about 2.5 minutes for 12 houses.
  - A pack-vs-hourly-file comparison showed packs are **not** the slowdown.
- **Packs** are about 3.5× smaller and load in the same time as hourly files. The backlog from Nov 13 on is packed, and the hourly files are kept.
- **Backfill windows** must overlap by at least 2 days, because each run trims 12 h at each end. A `rebuild` run lets those trimmed edge days replace
  complete rows, so don't use `rebuild` to clean history.
- **Buy-target chances** are pooled calibration. They are capped so a deeper tier never shows a higher chance than a shallower one.
- **Post timing threshold:** replication 0.30 let about 6% of pure-noise items through; 0.50 lets about 0.5%.
- **Backblaze emails** ("daily storage cap") are the retired retail data. The owner is keeping it as a possible forecasting training source.

## 9. Open work (the owner's order)

1. **Phase 2 (agreed, not built):**
   1. **Gear and regular auctions in the data.**
      - Done for crafted gear (v0.7.81). Left: gear with random suffixes on the Watch list, one price per suffix (30% of listings; names in `engine/forever_suffixes.csv`).
      - Confirmed: the hourly snapshots and the packs hold regular auctions, with `bonus_lists` and `modifiers` kept.
      - Check whether random suffixes ("of the Bear") are in the data.
   2. **Sign-in with saved per-person watch lists** (Streamlit login).
      - Save each list under an anonymous code in the dataset, never a name or email.
      - Each list item gets a target price.
      - Import the Phase 1 lists from the page address.
   3. **Price alerts to Discord** (a webhook; email if easier), gear first.
      - Alerts are timed to the hourly pulls.
      - Keep tracking an item's best prices even when none reaches the target.
2. **Forecasts on Forever** (January, at 4–6 weeks of history). Consider the retail data in Backblaze as a training source, with its patterns proven on
   Forever before they are trusted.
3. **Smaller items:**
   - faster full derive (`detect_flips` reusing derive's intervals)
   - the selling side of a big batch
   - disenchanting: how many crystals an epic gives; greens of item level 31 to 40 and 56+
   - test the sales estimates with the owner's own purchases and sales (add-on Blackthornes Tradeskills; on the owner's PC only)
   - buying reagents on the neutral house
   - Gordok Ogre Suit (two spells make it; unmatched in craft times)
4. **Owner's decisions, no rush:** deleting old Forever hourly files that are safely packed; what to do with the retail data eventually.
5. **The owner may still send:** in-game price comparisons, vendor-list corrections, and feedback on the Watch list and Crafting features.
