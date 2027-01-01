# Does "wait or buy now" hold up on retail?

**Why.** The app says "wait" when a 10% dip is 80%+ likely and "buy now" when it is under 50% likely. Those two lines were chosen on Jan 1 2027 after looking at three weeks of Forever
results. Retail has more history and played no part in that choice, so it is a fairer test of the same idea.

## The rule, written down before the first run

- The same lab, model, settings and lines as for Forever (80% and 50%). Nothing is tuned on retail.
- "Wait" holds if waiting made the price paid lower on average, on at least 70% of the unseen days, and in every test week.
- "Buy now" holds if waiting made the price paid higher, judged the same way.
- The answer for 3 days ahead counts most. It must hold at all four forecast hours (midnight, 6, noon and 6 PM Eastern). 1 and 7 days are reported next to it.

## What is different on retail

- One region-wide market: no other auction houses to compare with, which is one of the stronger signals on Forever.
- The cost of 20 units and the share of hours with sales were not stored, so those signals are blank. Sales are one estimate instead of a lower bound.
- So a pass says the idea is sound. A fail would not prove the hint wrong on Forever, but the app should then say less until its own live record is long enough.

## Result

**It holds.** Both halves of the hint passed for 1, 3 and 7 days ahead, at all four forecast hours, in every test week. One run, no changes after seeing it. 66 stored days (Oct 27 to
Dec 31), about 3,000 items, 32 to 39 unseen days. Full output: `report.txt`.

What waiting changed about the average price paid (range over the four forecast hours; minus = cheaper):

| Days ahead | Told to wait: retail | Forever | Told to buy now: retail | Forever | Everybody waiting: retail |
|---|---|---|---|---|---|
| 1 | -11 to -12% | -9% | +2 to +6% | +7 to +9% | -1 to +2% |
| 3 | -8 to -9% | -7% | +14 to +17% | +17 to +18% | +2 to +3% |
| 7 | -6 to -7% | -6 to -7% | +19 to +24% | +14 to +15% | 0% |

- The chances mean what they say on retail too: said 75% for 3 days, came true 75%.
- **The cost of ignoring "buy now" is an average, not the usual case.** On retail, waiting 3 days when told to buy now was still a little cheaper about 65% of the time; on Forever 38 to 39%.
  The loss comes from the minority of items that jump. "Buy now" protects against those.
- The 80% line looks right. Between 70% and 80% (3 days) waiting saved 3% on retail and nothing on Forever, so lowering it would only help on retail.
- For 7 days ahead, chances from 50 to 70% lean towards buying now on both markets (waiting cost 10 to 18% on retail, 8 to 19% on Forever). The app says "either way" there.
- **No sign of a better model for Forever.** On retail a plain recent average is as good as the full model 7 days ahead (misses 14 to 17% smaller than "no change" for both). On Forever the
  full model is still ahead (19 to 20% against 15 to 16%), and it is clearly better at 1 and 3 days on both markets.
- Retail is harder to forecast: 3 days ahead the model's misses are 14 to 16% smaller than "no change", against 21 to 22% on Forever. Comparing prices between auction houses, which retail does not
  have, is one likely reason; this test cannot prove it.

## What it does not show

- It is still a replay, not live trading. It assumes a bid 10% under the lowest price is filled when that price stood in at least two hourly snapshots.
- Both markets cover the same weeks of November and December. The live record in the app starts on Jan 2 2027 and is the next test.
