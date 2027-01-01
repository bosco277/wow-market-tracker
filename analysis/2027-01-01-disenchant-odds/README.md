# Do the disenchant odds hold on Forever? (Jan 1 2027)

The owner's add-on logged 1,374 disenchants on Forever: 338 plain, 1,036 with an Arcane Salvager. `count_disenchants.py` counts them per item level group next to what the app expects (`counts.txt`).

**The odds hold where there is enough data, with one exception.** Green weapons of item level 21 to 30 give Greater Magic Essence, not an astral essence. The log has only 4 such drops, all Greater Magic;
the add-on's author reports the same from 13 more items. At the prices of the day that makes a level 26 to 30 weapon worth about 10 silver instead of 37.

**The Arcane Salvager raises the most you can get by one.** Averages when the material drops:

| Usual amount | expected | plain | with Salvager | expected if the top goes up by one |
|---|---|---|---|---|
| Dust, 1 to 2 | 1.5 | 1.63 (88 drops) | 2.04 (165), 1 to 3 seen | 2 |
| Essence, 1 to 2 | 1.5 | 1.62 (89) | 2.03 (489), 1 to 3 seen | 2 |
| Dust, 2 to 5 | 3.5 | 3.58 (92) | 4.02 (330), 2 to 6 seen | 4 |
| Shard, 1 | 1 | 1 (33) | 1 (48) | 1 |

How often dust, essence or a shard comes up does not change. Blue gear gives a shard, so it gains nothing.

**What it is worth** (the four big houses, listings of 4:31 PM Eastern, before the Salvager's own materials; `report.txt`)

| | no Salvager | with Salvager |
|---|---|---|
| Listings 15%+ under their value | 13 to 326 | 3,950 to 5,370 |
| worth over their price | 0.05 to 2.5g | 88 to 146g |
| Recipes that make a profit disenchanted and beat a vendor | 32 to 43 | 65 to 82 |

That gold is spread over thousands of cheap items, and selling that much material would push its price down.

**Hardly any data:** greens of item level 31 to 40 and 56 and up, blues under 56. **None:** epics.
