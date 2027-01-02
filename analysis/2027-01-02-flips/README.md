# How good are the Flips tab's picks on Forever?

**Modest. About 7 in 10 candidates saw their relist price within a day, but together they made about a quarter of the profit shown, at best.** Candidates you relist at or under the item's usual price did
best, about half, so the tab now lists those first (v0.7.89). Weak picks made about nothing.

## What was tested
- The tab's own rules replayed on hourly listings: house 110, Dec 16 to 19, and house 113, Dec 25 to 28. Every third hour, using only what was known then.
- 1,481 candidates and 1,214 weak picks, each counted once.

| House 110 / 113 | picks | relist price seen within a day | of the profit shown, at best | sold at the next day's price |
|---|---|---|---|---|
| Candidates | 732 / 748 | 69% / 72% | 24% / 24% | -17% / -23% |
| ... relist at or under the usual price | 278 / 279 | 78% / 79% | **52% / 51%** | -2% / 16% |
| ... relist above it | 454 / 469 | 63% / 67% | 3% / 21% | -28% / -27% |
| Weak | 645 / 569 | 43% / 44% | -7% / 10% | -20% / -22% |

"At best" = your listing sells every time the relist price is seen within 24 hours, otherwise at the next day's middle price.

## What this cannot say
- Eight days, two faction houses. Neutral houses were not replayed.
- In the replay the cheap units stay listed. If you buy them, the relist price may come sooner.
- Nobody can see whether your own listing would have sold before the price fell back.
