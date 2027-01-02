# Work log

Newest entry first. Each entry starts with what waits for the owner.

## Jan 2 2027 (morning: merged, Forever's recipes only, why Confidence stands still)

**Waiting for the owner**
1. Two pull requests, in this order: `claude/forever-recipes` (v0.7.90), then `claude/confidence-record` (v0.7.91). Merging only the second brings in both.
2. Backblaze: on hold at the owner's word. Nothing was changed.

**Done**
- Pull requests 14, 15 and 16 (v0.7.87 to v0.7.89) merged at the owner's word, after all 1,316 tests passed once more.
- v0.7.90: the 287 Season of Discovery recipes are gone from the app. None shows any sign of being in Forever in 12 houses over seven weeks.

- v0.7.91, at the owner's word: the confidence label now comes from each item's own track record, and the Confidence tab shows how often each label was right.

**Found**
- Confidence could not move: the label looks at three days only, and "High" needs test listings that Forever does not have.
- A label from each item's own record works: High held 80% of the time over the next three days, Medium about 50%, Low about 23%. High would have grown from nothing to 15% of house 110 by Dec 27.

**Judgment call**
- Confidence: checks of the last 45 days, every day. A version that weighs newer days more was hardly better and harder to explain.
- A left-out recipe comes back by itself when an item only it can make is listed. No box to show the others.

**Runs**
- None started. Read-only downloads of the stored packs and day files; nothing in the dataset was changed. The new labels appear after the first daily run that follows the merge (1:30 PM Eastern).

## Jan 2 2027 (overnight: realistic profits, bug fixes, a Right now page)

**Waiting for the owner**
1. Three pull requests, in this order, each built on the one before: `claude/realistic-profits` (v0.7.87), `claude/app-bug-fixes` (v0.7.88), `claude/right-now-page` (v0.7.89). Merging only the last one brings in all three.
2. Can any "Season of Discovery" recipe be made on Forever? They are now hidden on Crafting (a box in its settings shows them).
3. Backblaze: the "100% of daily storage" mail is about the old retail files, which are still stored and count every day. Delete some, raise the cap, or ignore the mail. Nothing was deleted.
4. Should the Confidence tab stay? It rates data quality from the retail days and can never show "High" on Forever. Nothing was changed.
5. Still open, no rush: crystals per epic; whether Devilcore Gauntlets and Girdle of Arcane Insight can be disenchanted; "either way" to "lean: buy now" for 7 days ahead at 50 to 70%; the Cloudflare timers for
   "Daily Data Compaction" and "Daily chain" can go (keep "Hourly Auction Extractor" and "Forever derive").

**What the review of Jan 1 found**
- The best crafts looked better than they were: by typical profit they kept 56 to 70% of it after three days.
- A failed download was shown as "no data" for 10 to 15 minutes. Two watch lists and two different "Sold/day" numbers. Watched gear was blank. Some times were UTC.
- Every click worked out all nine tabs (2 to 4 s), and the Crafting table started two screens down. Buy targets never said what was at its target now.
- The Flips tab's track-record columns were always empty.

**Built**
- v0.7.87: "Realistic profit" orders the Crafting tab (`analysis/2027-01-02-realistic-profit`).
- v0.7.88: the fixes for the second point above.
- v0.7.89: the "Right now" tab, faster pages, tidier Crafting and Buy targets, and the two tests below.

**Tested**
- Buying what is at its weekly low (`analysis/2027-01-02-buy-now`): under 1g a unit 71 to 81% of a top-10 list made money after three days; at 1g and up not reliable.
- Flips (`analysis/2027-01-02-flips`): 7 in 10 candidates saw their relist price within a day, but made a quarter of the profit shown at best.
- Season of Discovery recipes: 273 of 274 make something never seen listed. Two of them were at the top of the first version of the craft list.

**Judgment calls**
- Realistic profit uses the lowest day of the last week. Items with no sale on a typical day rank lower for everything, not only gear. The profit filter uses realistic profit.
- "Sold/day" is the Market tab's best estimate everywhere (ordinary crafts go up by about half).
- "Right now" is the first tab. It never suggests buying or making more than a quarter of a day's sales.
- Flips' order changed a little: candidates you relist at or under the usual price come first.

**Runs**
- None started. The hourly jobs up to 11:32 PM Eastern on Jan 1 all succeeded. The tests read the stored data with the owner's read-only key; nothing in the dataset was changed.
- Pull requests 12 and 13 (v0.7.85, v0.7.86) were merged on Jan 1 at the owner's word.

## Jan 1 2027 (daytime: everything merged and switched on)

**Waiting for the owner**
1. Two pull requests, in this order: `claude/app-fresh-files` (v0.7.85), then `claude/gear-sales-count` (v0.7.86, gear sales use the higher count, as agreed). The first stops the error the live app showed right after v0.7.84 was merged. Restarting the app once (Manage app, Reboot app) clears the error right away.
   Two things only the game can tell, no rush: how many crystals an epic gives; and whether Devilcore Gauntlets or Girdle of Arcane Insight can be disenchanted at all.
2. Retail is off, so the Cloudflare timers that start the retail jobs "Daily Data Compaction" and "Daily chain" can be removed whenever convenient; their runs now do nothing. Keep the ones
   for "Hourly Auction Extractor" and "Forever derive".
3. Still open, no rush: should the app also list items to buy for resale? And should "either way" become "lean: buy now" for 7 days ahead when the chance is 50 to 70%?

**Live error after a merge, found and fixed** (v0.7.85)
- The Disenchant tab stopped with a TypeError. The code on `main` was right; Streamlit ran the new page with the old copy of `disenchant.py` still in memory. Recreated in the real Streamlit: same error, same line.
- The app now checks its own files on every run and loads again any that changed, so later merges cannot do this.

**Sales numbers checked against the owner's real trades** (`analysis/2027-01-01-sales-check`)
- Gear: the low count had 14% of 1,264 real purchases, the high count 47%. Both are too low; a third of the purchases were never in an hourly snapshot.
- Commodities: cannot be settled, the owner's trades are too small a part of the market.
- It is not only the purchases made to disenchant (the add-on lists those apart): the others alone give 11% and 45%.
- So, at the owner's word, gear's "Sold/day" is now the higher count and "at most" is gone (v0.7.86, `claude/gear-sales-count`).
- Its effect is large in the big houses: typical gear sales 1 a day before, 8 to 12 now; suggested batches about 5 to 7 pieces before, 22 to 33 now. Little of the higher count looks like listings that were only
  taken down (4 to 5%). But it is what all sellers sell together, so a batch that size is more than one player should start with; the app says so. Judgment call: kept as agreed, not cut to a share.
- Runs on the owner's PC with a read-only key the owner made; the trades never left it. The first figure (51% never seen) was partly a matching mistake of mine and is corrected.
- From the add-on's own logic, three ideas put to the owner, none built: profit per day, best items to start from, almost profitable crafts. Its lost-deposit cost is not worth copying.
- Pull requests 10 (v0.7.83) and 11 (v0.7.84, corrected disenchant values) were merged at the owner's word.

**Done, at the owner's request**
- Merged pull requests 2, 3 and 4 into `main` (v0.7.75 to v0.7.77). All 1,205 tests passed on that exact code first. This was a one-time instruction: the owner still merges everything else.
- "Forever forecasts": one report-only run, then one saving run. 12 houses, 12,800 forecasts for each of 1, 3 and 7 days. Repository variable `FOREVER_FORECAST_BUILD` set to `yes`.
- Watched the 15:30 UTC round on the new code: clock, fetch and refresh all succeeded, and the clock started "Forever tables", which GitHub's own timer had not done 6 hours after its time.
- Then set the repository variable `RETAIL_JOBS` to `off`. The 11:00 AM Eastern round then ran without retail: retail skipped, fetch and refresh fine. No stored retail data was touched. Deleting the variable switches retail back on.

- Merged pull requests 5 (v0.7.78) and 6 (v0.7.79) as well.
- Watched the 11:30 AM Eastern round, the first on v0.7.78: one refresh, its work kept, the new check found all five jobs fine, no open alerts.
- Ran the retail test the owner agreed to (part 1 only: does "wait or buy now" hold up on retail?), report-only, once.

**The retail test: the hint holds** (`analysis/2027-01-01-retail-hint-check`)
- The pass mark was written down and committed before the run. Passed for 1, 3 and 7 days ahead, at all four forecast hours, in every test week.
- 3 days ahead: waiting when told to wait was 8 to 9% cheaper (Forever 7%); waiting when told to buy now cost 14 to 17% more (Forever 17 to 18%).
- That second number is an average. It comes from the items that jump; in many cases waiting still ends up a little cheaper.
- No sign that Forever needs a different model.

**Gear auctions: what the data holds** (`analysis/2027-01-01-gear-auctions`)
- Prices are good enough to use: 952 of 1,786 crafted products without a price were listed in the last 7 days, in a big house typically about 20 copies each.
- "Of the Bear" and the other suffixes are in the data, by name. Crafted gear almost never has one.
- Sales can be seen as a range, not an exact number: listings that disappear early do so almost only from the cheapest price, as buying would.
- Runs, all report-only: one ran into the 30-minute limit (a slow step, fixed), then 7 days and 3 days.

**Gear prices: built, at the owner's word** (`analysis/2027-01-01-gear-prices`)
- Design agreed: lowest listing after the cut, sales as a low and a high count, batches held to the low count, suffix gear later.
- Tried report-only on all 12 houses: recipes with a typical profit go from about 265 to 745 to 797 in a big house. Of its 490 to 537 profitable gear recipes, about 300 sell one or more a day at the low count.
- The most profitable gear is thin: one or two copies up, often no sale on a typical day. That profit is an asking price.
- Judgment calls: a day of low-count sales is the most a suggested batch may be; a day needs 12+ hours with a listing, as for every other item.
- Not checked: the tab in the live app with real gear data.
- Merged pull request 8 (v0.7.81, with pull request 7 inside) at the owner's word, then ran "Forever daily tables" once with gear = only, save = yes: 12 houses stored, same counts as the trial.
- The owner agreed that gear without sales should rank lower: built as v0.7.82. All 1,246 tests passed.
- Merged pull request 9 (v0.7.82) at the owner's word, 4:37 PM Eastern. The 4:30 PM round was the first with new data since the gear change: all 12 houses stored, so "Profit now" for gear is filled.

**Disenchanting: built, at the owner's word** (`analysis/2027-01-01-disenchanting`)
- Crafting to disenchant: at no Salvager bonus 25 to 70 recipes a house make a profit that way and beat a vendor. In the big houses it is mostly low-level boots and helms, about 20 to 30 silver each.
- Buying to disenchant is small today: 13 to 501 listings in a big house are 15%+ under their value, worth under 18 gold in all. Most are gone by the next hour.
- The Arcane Salvager decides it: with 25% extra materials the same houses would have 5,600 to 7,400 such listings, worth 680 to 1,240 gold. Nobody has published the real number.
- Judgment calls: gear the game files do not hold counts as fine once it was seen on the auction house; a material that is not listed right now counts at its usual price; the disenchant profit column always shows.
- Runs, all report-only: three disenchant reports and one refresh of two houses. All 1,271 tests passed. The page was tried on this PC with made-up data, not with real data.

- Merged pull request 10 (v0.7.83) at the owner's word, 4:52 PM Eastern.

**The owner's add-on, Blackthornes Tradeskills: what its records can check** (`analysis/2027-01-01-disenchant-odds`)
- It logs real disenchants, sales and purchases. The disenchants showed a mistake in v0.7.83 (weapons, above) and what the Arcane Salvager does: one more at the top of every dust and essence range,
  nothing for shards. Built as v0.7.84, at the owner's word.
- With the real effect, buying to disenchant with a Salvager is worth 88 to 146 gold in a big house, spread over 3,950 to 5,370 listings. The 676 to 1,245 gold given for "25% extra" in v0.7.83 was far too high,
  because the Salvager adds nothing to blue gear.
- The auction house cut: 1,071 of 1,072 logged sales paid exactly 5%, rounded down, as the app assumes.
- Its "Demand": the share of the player's own finished listings that sold, once 3 have ended (High from 60%, Some from 30%). Else the share of the listed stock that disappears a day between the player's
  own scans, where expired and cancelled listings count as sold and restocking hides sales. It does not use other players' sales.
- Next use: its 2,000 purchases and 1,072 sales are real events to test our sales estimates with. That needs our tables on the owner's PC (a read-only Hugging Face key), because these records stay off GitHub.

**Next, in the order agreed**: saved watch lists, then Discord alerts, and the rest of the retail test in late January.

**What was found: two faults in v0.7.75, both fixed in pull request 5**
- GitHub no longer lets a job started by another job's completion keep files for the next run. The half-hourly refresh therefore started again from the morning's full rebuild every time. The
  numbers were right; the work was wasted. Now the fetch starts the refresh directly. Tried for real from the branch: 12 houses saved, work kept.
- GitHub does not run the failure alert after a job that another job started, so a failed daily job would have gone unreported. Now the clock checks those jobs every half hour.

**Judgment calls**
- The fix for the first fault does not use GitHub's override (`cache-mode: write`), because that switches off a protection.
- The trial of the fix ran one normal fetch and one normal refresh outside the half-hourly round.

**Not checked**: the forecasts in the live app, with real data. They were only seen with made-up data on this PC.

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
