# Do our sales numbers match real trades? (Jan 1 2027)

The owner's add-on logs real purchases and sales with their exact times. `sales_check.py` looks each one up in our hourly data. It runs on the owner's PC only and prints totals. Numbers: `result.txt`.

**Gear: our sales counts are far too low**
- Of 1,264 pieces really bought one at a time, the low count (the app's "Sold/day") had 14%, and the high count ("at most") 47%. Of 50 pieces really sold: 4% and 40%.
- So "at most" is the wrong name: real trades are missing from it about half the time.
- Why: 34% of the purchases match no listing in any hourly snapshot (posted and bought within the hour); 24% were followed by an identical listing, which the low count treats as posted again;
  14% had under about two hours left, which both counts treat as run out.
- It is not only the purchases made to disenchant, which the add-on lists apart. Those: 15% and 47% of 1,076. All the others: 11% and 45% of 188, with a wider margin (high count 32 to 56%).
- Looking up the same purchases at other times finds 2% (low) and 9% (high) by luck.

**Commodities: cannot be settled with this data**
- The owner's trades are 0.02% to 0.05% of all the sales we count for the same items, too small to stand out.
- One good sign: when the owner's listings expired or were taken down, our count did not rise. When theirs sold, the low count rose more than at other times (56% against 27% of the units).

**Limits**
- The purchases are one player's bargains: 76 items on 20 days, mostly cheap greens. Bargains go faster than ordinary listings, so the share never seen is probably lower for gear in general.
- The trades do not show how often the counts include a listing that was only taken down. Another yardstick says rarely: dearer listings leave early at about 1% an hour, the cheapest at 20 to 24%, so about 5%
  of the high count (`taken_down.txt`). Real sales still cannot be worked out by doubling the high count: these trades are one player's.
- 32 purchases of several pieces at once are left out: the add-on keeps one price for all of them, which fits no single listing. Counting them had made "never seen" 51%.
