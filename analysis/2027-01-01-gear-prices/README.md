# What gear prices change in the Crafting tab (Jan 1 2027)

The Crafting tab's own calculation, with and without the new gear prices (v0.7.81), on all 12 houses. Report only, nothing stored. Typical = the middle of the last 7 days. Made by
`tools/forever_gear.py`; the numbers per house and the top recipes are in `report.txt`.

| | big houses (110, 111, 113, 114) | RP and RP-PvP (119, 120, 123, 124) | neutral 116, 117 | neutral 121, 125 |
|---|---|---|---|---|
| Recipes that make a typical profit, before | 256 to 275 | 289 to 304 | 277, 296 | 90, 116 |
| and now | 745 to 797 | 784 to 845 | 589, 706 | 138, 158 |
| Gear recipes that now sell on the auction house | 867 to 895 | 734 to 781 | 524, 632 | 144, 106 |
| of these with a typical profit | 490 to 537 | 495 to 544 | 313, 411 | 48, 42 |
| and selling 1+ a day at the low count | 298 to 326 | 229 to 294 | 123, 138 | 9, 10 |
| profitable, but without any sale seen on a typical day | 14 to 32 | 91 to 132 | 113, 160 | 35, 28 |

- No joke prices at the top: the most profitable gear is epic and high-end gear at believable prices.
- The top of the list by profit is thin: often one or two copies up, and zero sales on a typical day at the low count. A high profit there is an asking price, not a proven sale. Sales columns and the filter
  "Auction house sales at least" separate the two.
- Profit now is often well under typical profit on those thin items, because one new listing moves the price.
- 6 to 8 items per house were only seen with a random suffix. They are left out and keep their vendor price.
