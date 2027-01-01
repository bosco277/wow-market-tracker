# Work log

Newest entry first. Each entry starts with what waits for the owner.

## Jan 1 2027 (overnight)

**Waiting for the owner**
1. Three pull requests, to merge in this order. Each one contains the ones before it.
   1. `claude/hourly-refresh` (v0.7.75): tables refresh every hour, daily jobs start on time, and retail can be switched off.
   2. `claude/forecast-lab-2` (v0.7.76): the forecast test bench, corrected, with its first real results. Nothing in the app changes.
   3. `claude/forever-forecasts` (v0.7.77): forecasts in the app.
2. After v0.7.75 is merged and one automatic round has been seen working: set the repository variable `RETAIL_JOBS` to `off`. That stops all retail jobs. No new Cloudflare worker is needed
   and none should be changed: "Hourly Auction Extractor" stays as Forever's clock.
3. After v0.7.77 is merged: one report-only run of "Forever forecasts", one saving run, then the repository variable `FOREVER_FORECAST_BUILD` = `yes`.
4. Claude can do 2 and 3 once the merges are in.
5. To decide, no rush: should the app also list items to buy for resale? See "Forecasts" below for why it does not yet.

**A mistake to know about**
- The forecast lab now on `main` (v0.7.74) gives false results: it "bought" at the day's middle price after that price was gone, and so called everything proven. Do not use its report.
  v0.7.76 fixes it, with a made-up market that catches exactly this.

**Forecasts: what was found** (12 houses, about three weeks of unseen days in December)
- They work, and equally well at midnight, 6, noon and 6 PM. Prices 3 days ahead: misses 21 to 22% smaller than assuming no change. When it says 75%, it happens about 75% of the time.
- The most useful result: whether to wait. When it says wait (an 80%+ chance of 10% off within 3 days), waiting was about 7% cheaper on average. When it says buy now, waiting cost about 17% more.
- They go stale within hours, so they are made every 6 hours and marked when old.
- Resale picks made about 17% on the typical trade, but only when bought at once. Six hours later they lost. The test also assumes everything sells at the lowest listing. So they are not in the app.

**Jobs: what was found**
- GitHub's timers were hours late: the "hourly" refresh ran 3 to 5 times a day. Everything now hangs on the owner's Cloudflare worker, which is on time to the second.
- No scheduled job has failed in the last 300 runs.

**Judgment calls**
- Retail stays ON until the change that lets Forever run alone is merged and seen working. No stored retail data was deleted.
- The GitHub timers stay as a backup.
- "Wait" first meant a 70% chance. The bands showed 70 to 80% only breaks even, so it became 80%. That choice was made after seeing the results, so the app's own record is its real test.
- The third branch has its own new job, which GitHub cannot start before it is merged. It was tried through the lab's workflow on the branch `claude/forecasts-trial`, which is not for merging.

**Runs started, all report-only** (nothing stored, no variable or secret changed): the forecast lab 7 times (one failed on a fault now fixed, one cancelled), the forecast job once, the derive once.

## Dec 31 2026 (first Claude Code session)

**Waiting for the owner**
1. Review and merge `claude/v0.7.72` (v0.7.72 as delivered, plus the v0.7.73 fixes).
2. Nothing needs to be run after merging. "When to post" fills in after the next scheduled "Forever daily tables" run.
3. Then review and merge `claude/forecast-lab` (it is built on the first branch, so merge that one first). It changes nothing in the app. After merging, run Actions > "Forever
   forecast lab" once with the boxes as they are: that report decides what the Forecasts tab becomes.

**What was found**
- v0.7.72 had never reached GitHub: `main` was still v0.7.71 from Dec 3.
- Two faults in v0.7.72, both fixed on the branch (numbers in `docs/DATA_CONTRACT.md`, v0.7.73):
  - "When to post" named a best weekday for most items whose price was simply falling or rising, and for 9 to 30% of items with no pattern at all. Now about 1% or less.
  - A watched item could come back after "Stop watching".
- The "hourly" quick derive runs only about 3 to 6 times a day, because GitHub skips most scheduled runs. Not fixed yet.
- Forever's fetch starts when the retail fetch finishes, so retail must not be switched off on its own.

**Forecasts (branch `claude/forecast-lab`, v0.7.74)**
- The old forecasts predicted the single cheapest listing from an item's own past prices, were graded on average error, and never ran on Forever.
- The new lab uses stock, sales, thin listings and the other auction houses, and is graded on "wait or buy" and on gold after the cut. It has only been tried on made-up markets.
- Its first version made false claims (2 of 64) on markets with nothing to find; the rule was tightened and it now makes none in 96.

**Judgment calls**
- `CLAUDE.md` is the owner's brief with four corrections (version on `main`, what starts the Forever fetch, the quick derive, gear auctions confirmed in the data).
- The engine version number was left alone: changing it would force every house through a full rebuild for no gain.

**Checks**: all 1,159 tests pass. No Actions run was started and nothing in the dataset was touched.
