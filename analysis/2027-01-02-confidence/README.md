# Why the Confidence tab stood still, and a label that moves

**Why it stands still**
1. The label looks at the last three days only. After the third day more history changes nothing.
2. "High" needs test listings of our own, entered as an experiment. Forever has none, so "High" is always 0.
3. House 110 had 39% Low on Nov 27 and 41% on Dec 31; house 116 went from 57% to 64% Low, because its trade became more uneven.

**First test: a label from the item's own record.** Every three days, compare an item's sales per day and price with the three days after. A check holds when sales stay within 1.5 times and the
price within 1.2 times. High: at least 5 checks and about two in three held. Medium: at least 3 checks and about two in five held. Low: everything else.

| Label before | How often the next three days held | Typical miss, sales | Typical miss, price |
|---|---|---|---|
| High | 80% | 1.17 times | 4% |
| Medium | 50 to 54% | 1.28 times | 10% |
| Low | 23 to 24% | 1.52 times | 24% |

Today's label on the same checks: Medium 50%, Low 22%.

House 110 with the new label: no High before Dec 21, 10% on Dec 21, 15% on Dec 27; Low went from 61% (Dec 15) to 46%. The label gets better as history grows.

Data: Dec 3 to 31 2026, 12 houses, 90,320 checks, items only (no gear). Each label was given before the days it is graded on.

**Second test, on all stored days** (`variants.py`, result in `variants.txt`): Nov 14 to Dec 31, 12 houses, graded separately on the first and the second half.

| Way to score the record | Ranking quality (0.5 = coin toss) | High held, first / second half | Medium | Low |
|---|---|---|---|---|
| The old label | 0.655 | no High | | |
| One check every third day | 0.731 | 79% / 80% | 50% / 50% | 23% / 23% |
| A check every day, all days | 0.745 | 84% / 83% | 55% / 52% | 23% / 23% |
| A check every day, last 30 days | 0.745 | 84% / 83% | 55% / 52% | 23% / 23% |
| A check every day, newer ones weigh more | 0.748 | 86% / 87% | 59% / 54% | 23% / 23% |

**Built (v0.7.91): a check every day, the last 45 days.** The weighted version is hardly better and harder to explain. As the job counts it, from the first day on, all houses together: High held 82%
of 23,328 checks, Medium 54% of 86,029, Low 26% of 359,482. House 110 on Dec 31: 223 High, 403 Medium, 658 Low. High there was 0 until Dec 2, 132 on Dec 3 and 223 on Dec 31.
It differs by house: 74 to 84% where High has more than a few items; the two smallest houses (121, 125) have none yet.

**Limits.** It says how steady our numbers are, not whether our sales count is right: sales are still estimates from hourly snapshots. High could only be graded on the later half of the days, because five
checks take 18 days. The shares are written as (held + 1) / (checks + 3), so a few lucky checks are not enough.
