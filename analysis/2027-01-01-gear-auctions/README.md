# What Forever's gear auctions hold (Jan 1 2027)

Report only, nothing stored. 12 houses; market figures from 7 days and again from 3 days (Dec 29 to 31), the sales check from the 3 days. The 3-day run is `report.txt`.
Made by `tools/forever_gear_report.py` (workflow "Forever health check", report = gear).

## Prices: good enough to use
- 1,786 crafted products have no auction price in the app today. 952 of them were listed in at least one house within 7 days. The other 834 never were.
- A big house (110, 111, 113, 114) has about 880 of them up at any time, typically about 20 copies each. The RP houses have about 640 to 710, with 5 to 7 copies. Neutral houses 116 and 117 have 309 and 429;
  121 and 125 have almost nothing.
- The second cheapest copy typically costs the same as the cheapest. The day's price typically moves 7 to 11% from one day to the next.

## Random suffixes: in the data, by name
- Each suffix has its own bonus number, and the game's client tables name them: 12722 is "of the Bear", 12718 "of the Eagle". 344 numbers, 49 names (`engine/forever_suffixes.csv`).
- 1,621 items carry one, 30% of all listings. Crafted products almost never do.
- The dearest suffix typically costs 4.9 times the cheapest, so a suffixed item needs one price per suffix.
- Another marker (modifier 28, a content tuning number) splits the same item into dozens of "versions" without an effect on what it is. It is ignored.

## Sales: visible, as a range
Blizzard does not say whether a listing was bought or taken down. A buyer takes the cheapest; someone taking a listing down can do it at any price. Share gone within about an hour, with over two hours left:

| | at the cheapest price | dearer |
|---|---|---|
| Crafted products, gone and not replaced | 5% | 0.1% |
| Crafted products, gone and an identical one posted | 11 to 12% | 0.5 to 1% |
| Gear with a suffix, gone and not replaced | 3% | 0.1% |
| Gear with a suffix, gone and an identical one posted | 1% | 0.2 to 0.4% |

- So listings that leave early leave almost only from the cheapest price. That is what buying looks like, and very little is taken down at dearer prices.
- "An identical one posted" was first counted as reposted, not sold. Since it too happens almost only at the cheapest price, much of it may be a sale with another seller's listing following.
  It can also be a seller among many at the same price who posts again to be first. The data cannot tell these apart, so sales are a range: the first line is the low end, both together the high end.
- In a listing's last two hours, sales and running out cannot be told apart. A last copy that disappears is unclear too.
- Listings under what a vendor pays: thousands in the big houses, but by a hair. Buying all of them gains 1 to 4 gold per house. Not worth showing.

## Not known
- How many gear recipes make a profit at these prices. That comes from running them through the crafting engine.
- Whether the sales range is right. A few of the owner's own sales would show it.
