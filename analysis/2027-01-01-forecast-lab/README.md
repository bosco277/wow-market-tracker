# Can Forever prices be forecast? (Jan 1 2027)

Short answer: yes, usefully, as long as the forecast is fresh. Script: `tools/forever_forecast_lab.py`. Full output: [report.txt](report.txt).

Every forecast was made from data up to that hour and graded on days the model had not seen (Dec 9 to 31), on all 12 houses.

| Question | 1 day | 3 days | 7 days |
|---|---|---|---|
| How much smaller is the average miss than assuming no change? | 12-16% | 21-22% | 19-20% |
| If you need the item and the model says wait, what do you pay compared with buying now? | 7% less | 5-6% less | 5-6% less |
| If it does not say wait and you wait anyway? | 5-6% more | 13% more | 13-14% more |

- When it says 75%, it happens about 75% of the time.
- Buying its best picks at once and reselling after 3 days made about 17% on the typical trade. Six hours later, the same picks lost money on the typical trade.
- That test assumes everything sells at the day's lowest listing, which slow items will not do.
- There are only three weeks of unseen days, all in December. The record the app keeps from now on is the real exam.
