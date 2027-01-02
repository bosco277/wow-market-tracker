# Do the shown craft profits hold until you have sold?

**No. The best crafts by typical profit kept 66 to 81% of it a day later and 56 to 70% after three days.** Priced at the week's lowest day instead, they kept 98 to 101% and 88 to 89%, and earned about the same
gold. So the Crafting tab is now ordered by that number, called "Realistic profit" (v0.7.87).

## What was tested
- Houses 110, 111, 113, 119 (faction) and 116 (neutral); 22 days, Dec 9 to 30; every recipe with a price.
- Reagents bought at the prices of the day shown. The item sold 1 or 3 days later at that day's lowest price, after the cut.
- The 50 best crafts per house and day. First half Dec 9 to 19 (no gear prices yet), second half Dec 20 to 30.

| 50 best, faction houses | kept after 1 day | kept after 3 days | lost money after 3 days |
|---|---|---|---|
| Typical profit (before) | 66% / 81% | 56% / 70% | 21% / 8% |
| Lower quarter of the week | 93% / 96% | 83% / 83% | 13% / 5% |
| **Lowest day of the week (chosen)** | **98% / 101%** | **89% / 88%** | **10% / 5%** |

(first half / second half)

## Why the lowest day
- It is the easiest rule to explain and has nothing to tune; finer rules that treat slow sellers apart did no better.
- The neutral house behaves the same: 104 to 118% kept after a day, 97 to 101% after three.
- It picks crafts that earn about as much: in the second half 88,915 gold after three days, against 88,939 by typical profit.

## Selling speed
Counting it separately adds little once the price is realistic. Crafts of 1g and up, after three days: selling under 5 a day kept 92 to 93%, 5 and more a day 103%. What sold nothing on a typical day now ranks
under everything profitable that sells, for every item and not only for gear.

## A check on prices nobody had seen
The prices of Jan 1, 7:15 PM Eastern, against those of 11:15 PM, 25 best crafts in each of the four faction houses: typical profit kept 50%, realistic profit 109%.

## What this cannot say
- One period, late December, with gear falling about 1% a day. An item can fall under its lowest day of the week.
- The daily price is the lowest listing, not a real sale: it assumes you sell at the going price. Thin gear (one sold a day) may not sell at all.
- Crafts whose item had no listing later are left out: 10% of those that sell under 1 a day, at most 1% of those selling 5 or more.
- Buying more than one craft's reagents walks up the listings; that is in "Batch profit now", not here.
