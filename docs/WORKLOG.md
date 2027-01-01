# Work log

Newest entry first. Each entry starts with what waits for the owner.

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
