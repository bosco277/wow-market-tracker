# Which recipes are really in WoW Forever?

**Question.** Blizzard's recipe data for Forever holds 2,494 recipes, 287 of them in a category called "Season of Discovery" (another game version). Which of those can be made on Forever?

**Answer.** None of the 287 shows any sign of being in Forever, so the app leaves them all out. What Forever did take over has an ordinary category and stays.

| | Season of Discovery | All other recipes |
|---|---|---|
| Recipes | 287 | 2,207 |
| Make an item that was ever listed | 0 (*) | 1,475 |
| Have a scroll of their own (pattern, plans, ...) | 225 | 1,619 |
| That scroll was ever listed | 0 | 680 |

(*) Greater Mystic Wand is listed, but Forever's own recipe makes the same wand.

- Looked at: every item listed in all 12 houses, one day in two from Nov 14 to Dec 31 2026 (a listing lasts up to two days): 8,113 different items.
- 64 of the 287 have the same name as a Forever recipe (Golden Scale Boots, Bottomless Bag, Big Voodoo Robe). Those are older versions of it; Forever's own recipe stays.
- Enchant Gloves - Holy Power and Arcane Power, which guides say came over from Season of Discovery, have the ordinary category "Glove Enchants".
- Community lists (wowforevertalents.com) leave out the same category and say no merchant was seen selling any of them.

**Limits.** An auction house cannot show a soulbound item or a recipe a trainer teaches, so this is strong evidence, not proof. Should an item that only such a recipe makes ever be listed, the app takes that recipe in.

**A test that did not work.** "The item is missing from the client's item table" looked like proof, but 2,262 items that really are on sale are missing there too.

`listed.py` collects the item numbers, `check.py` compares them with the recipes and Forever's client tables (wago.tools).
