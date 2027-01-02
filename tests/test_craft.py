"""craft.py (v0.7.63, revised v0.7.64): profit per craft on one house from price history, auction house vs vendor, the reagent breakdown, vendor flips.
A tiny made-up world:

  1 Ore (auction house; vendor buy price 0.50g but not on the vendor list), 2 Bar (auction house, vendor pays 0.50g), 3 Coarse Thread (on the vendor list: 0.10g;
  someone lists it at 0.05g), 4 Shirt (gear: vendor pays 5g, never on the auction house), 5 Rare Gem (no price anywhere), 6 Arrow (auction house 0.50g, vendor 0.01g)
  recipes: 10 Smelt Bar = 2 Ore -> 1 Bar; 11 Sew Shirt = 1 Bar + 1 Coarse Thread -> 1 Shirt; 12 Gem Ring = 1 Rare Gem -> 1 Bar; 13 Make Arrows = 1 Ore -> 5 Arrows;
           14 a placeholder profession (dropped); 15 a reagent without an amount
  Ore's daily buy20 (average of the cheapest 20 units): 1.10 / blank (-> its lowest price 1.20) / 0.90. Bar's buy20 3.50, its lowest price 3.00.
"""
import os
import sys
import unittest
import unittest.mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import craft as C  # noqa: E402

CUT = 0.05


def world():
    items = pd.DataFrame({"item_id": [1, 2, 3, 4, 5, 6], "name": ["Ore", "Bar", "Coarse Thread", "Shirt", "Rare Gem", "Arrow"],
                          "sell_price_copper": [0, 5000, 0, 50000, 0, 100], "purchase_price_copper": [5000, 0, 1000, 0, 0, 0]})
    recipes = pd.DataFrame({"recipe_id": [10, 11, 12, 13, 14, 15], "recipe": ["Smelt Bar", "Sew Shirt", "Gem Ring", "Make Arrows", "Test", "Broken"],
                            "profession": ["Mining", "Tailoring", "Jewelcrafting", "Engineering", "Test Profession [DNT]", "Mining"],
                            "crafted_item_id": [2, 4, 2, 6, 2, 2], "crafted_item": ["Bar", "Shirt", "Bar", "Arrow", "Bar", "Bar"],
                            "crafted_qty_min": [1, np.nan, 1, 5, 1, 1], "crafted_qty_max": [1, np.nan, 1, 5, 1, 1]})
    reagents = pd.DataFrame({"recipe_id": [10, 11, 11, 12, 13, 14, 15], "reagent_item_id": [1, 2, 3, 5, 1, 1, 1],
                             "reagent": ["Ore", "Bar", "Coarse Thread", "Rare Gem", "Ore", "Ore", "Ore"], "quantity": [2, 1, 1, 1, 1, 1, np.nan]})
    rows = []
    for day, ore, ore20 in (("2026-11-26", 1.0, 1.1), ("2026-11-27", 1.2, np.nan), ("2026-11-28", 0.8, 0.9)):
        rows += [dict(house=110, kind="commodity", item_id=1, day=day, hours=24, price_day=ore, buy20=ore20, sold_low_day=500, units_day=1000),
                 dict(house=110, kind="commodity", item_id=2, day=day, hours=24, price_day=3.0, buy20=3.5, sold_low_day=40, units_day=100),
                 dict(house=110, kind="commodity", item_id=6, day=day, hours=24, price_day=0.5, buy20=0.5, sold_low_day=2000, units_day=5000),
                 dict(house=113, kind="commodity", item_id=1, day=day, hours=24, price_day=99.0, buy20=99.0, sold_low_day=1, units_day=1)]   # another house
    rows.append(dict(house=110, kind="commodity", item_id=1, day="2026-11-29", hours=5, price_day=50.0, buy20=50.0, sold_low_day=1, units_day=1))  # too few hours
    daily = pd.DataFrame(rows)
    book_now = pd.DataFrame({"item_id": [1, 2, 2, 3], "price_gold": [1.1, 0.3, 4.0, 0.05], "quantity": [100, 10, 5, 50], "listings": [1, 1, 1, 1]})
    return items, recipes, reagents, daily, book_now


def build(cut=CUT, add=(), drop=()):
    items, recipes, reagents, daily, book_now = world()
    book, regs = C.recipe_book(recipes, reagents)
    hist, days = C.history(daily, 110)
    vend = C.vendor_items(items, add, drop)
    t = C.craft_table(book, regs, items, hist, days, book_now, cut, vend)
    return t.set_index("recipe_id"), dict(items=items, book=book, regs=regs, hist=hist, days=days, book_now=book_now, vend=vend)


def gear(price=9.0, low=3.0, high=8.0, hours=24):
    """The Shirt (item 4, gear) as engine/h<house>/gear_daily and gear_now hold it."""
    d = pd.DataFrame({"item_id": 4, "day": ["2026-11-26", "2026-11-27", "2026-11-28"], "hours": hours, "price_day": price, "units_day": 6.0, "sold_low_day": low, "sold_high_day": high})
    n = pd.DataFrame({"item_id": [4, 4], "price_gold": [price, price + 1], "quantity": [2, 1], "listings": [2, 1]})
    return d, n


def shirt_world(shard=10.0, shard_now=10.0, quality="Rare"):
    """The world with the Shirt as level 40 gear, and the shard it disenchants into."""
    items, recipes, reagents, daily, book_now = world()
    gear_ids = items["item_id"] == 4
    items = items.assign(quality=np.where(gear_ids, quality, "Common"), item_class=np.where(gear_ids, "Armor", "Tradeskill"), item_level=40)
    items = pd.concat([items, pd.DataFrame({"item_id": [90, 91, 92, 93], "name": ["Large Glowing Shard", "Vision Dust", "Lesser Nether Essence", "Greater Mystic Essence"], "sell_price_copper": 0, "purchase_price_copper": 0,
                                            "quality": "Uncommon", "item_class": "Tradeskill", "item_level": 40})], ignore_index=True)
    rows = [dict(house=110, kind="commodity", item_id=i, day=d, hours=24, price_day=p, buy20=p, sold_low_day=30, units_day=50) for d in ("2026-11-26", "2026-11-27", "2026-11-28")
            for i, p in ((90, shard), (91, 0.1), (92, 0.5), (93, 20.0))]
    book = pd.concat([book_now.assign(quantity=1000), pd.DataFrame({"item_id": [90, 91, 92, 93], "price_gold": [shard_now, 0.1, 0.5, 20.0], "quantity": 1000, "listings": 1})], ignore_index=True)
    return items, recipes, reagents, pd.concat([daily, pd.DataFrame(rows)], ignore_index=True), book


class TestDisenchant(unittest.TestCase):
    """v0.7.83: disenchanting as a third way to sell a craft. The Shirt (recipe 11) costs 3.6 and sells to a vendor for 5."""

    def go(self, can=True, salvager=False, known=True, gear_rows=(None, None), **kw):
        items, recipes, reagents, daily, book_now = shirt_world(**{k: kw.pop(k) for k in ("shard", "shard_now", "quality") if k in kw})
        book, regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily, 110)
        with unittest.mock.patch.object(C.DE, "flags", return_value={4: True} if known else {}):
            de = C.disenchanting(items, can, salvager)
        args = (book, regs, items, C.with_gear(hist, days, gear_rows[0]), days, C.book_with_gear(book_now, gear_rows[1]), CUT, C.vendor_items(items))
        return C.craft_table(*args, de=de, **kw).set_index("recipe_id"), args, de

    def test_it_is_the_best_sale_when_it_pays_most_and_the_player_can(self):
        r = self.go()[0].loc[11]
        self.assertEqual(r["best"], C.DISENCHANT)
        self.assertAlmostEqual(r["sells_typ"], 9.5)
        self.assertAlmostEqual(r["profit_typ"], 9.5 - r["cost_typ"])
        self.assertAlmostEqual(r["de_profit_typ"], r["profit_typ"])
        self.assertAlmostEqual(r["sells_now"], 9.5)
        self.assertEqual(r["sold_day"], 30.0)                                                 # one shard each, 30 shards sold a day
        self.assertEqual(r["profitable_days"], "3 of 3")

    def test_otherwise_the_figure_is_shown_and_nothing_else_changes(self):
        items, recipes, reagents, daily, book_now = shirt_world()
        t, args, _ = self.go(can=False)
        ref = C.craft_table(*args).set_index("recipe_id")
        cols = [c for c in ref.columns if not c.startswith("de_")]
        pd.testing.assert_frame_equal(t[cols], ref[cols])
        self.assertEqual(t.loc[11, "best"], C.VENDOR)
        self.assertAlmostEqual(t.loc[11, "de_value_typ"], 9.5)
        self.assertTrue(ref["de_profit_typ"].isna().all())
        self.assertTrue(t.drop(index=11)["de_value_typ"].isna().all())

    def test_an_unknown_item_counts_once_it_was_seen_on_the_auction_house(self):
        r = self.go(known=False, gear_rows=gear(price=5.1))[0].loc[11]
        self.assertEqual((r["best"], r["de_note"]), (C.DISENCHANT, ""))

    def test_an_item_the_game_files_do_not_hold_never_becomes_the_best_sale(self):
        r = self.go(known=False)[0].loc[11]
        self.assertEqual((r["best"], r["de_note"]), (C.VENDOR, C.DE.UNCHECKED))
        self.assertAlmostEqual(r["de_value_typ"], 9.5)

    def test_craft_to_disenchant_also_lists_what_the_auction_house_pays_more_for(self):
        t = self.go(gear_rows=gear(price=20.0))[0].reset_index()
        self.assertEqual(t.set_index("recipe_id").loc[11, "best"], C.AH)
        self.assertEqual(C.craft_view(t, disenchant=True)["_id"].tolist(), [11])
        low = self.go(shard=5.0, gear_rows=gear(price=20.0))[0].reset_index()                  # 4.75 makes a profit but is under the vendor's 5
        self.assertGreater(low.set_index("recipe_id").loc[11, "de_profit_typ"], 0)
        self.assertTrue(C.craft_view(low, disenchant=True).empty)
        self.assertEqual(C.craft_view(self.go()[0].reset_index(), outlet="de")["_id"].tolist(), [11])

    def test_the_salvager_adds_materials_and_costs_one_per_batch(self):
        plain, more = (self.go(batch=2, quality="Uncommon", salvager=s)[0].loc[11] for s in (False, True))
        self.assertEqual((plain["best"], more["best"]), (C.DISENCHANT, C.DISENCHANT))
        self.assertAlmostEqual(plain["sells_typ"], 0.95 * (0.75 * 1.5 * 0.1 + 0.20 * 1.5 * 20 + 0.05 * 10))
        extra = 0.95 * 0.5 * (0.75 * 0.1 + 0.20 * 20)                                          # half a dust or essence more on average, no extra shard
        self.assertAlmostEqual(more["sells_typ"] - plain["sells_typ"], extra)
        self.assertAlmostEqual(more["batch_profit_now"] - plain["batch_profit_now"], 2 * extra - 0.7)      # two dust at 0.1 and an essence at 0.5

    def test_the_salvager_neither_adds_to_nor_is_charged_for_blue_gear(self):
        plain, more = (self.go(batch=2, salvager=s)[0].loc[11] for s in (False, True))
        self.assertAlmostEqual(more["sells_typ"], plain["sells_typ"])
        self.assertAlmostEqual(more["batch_profit_now"], plain["batch_profit_now"])

    def test_the_breakdown_agrees_with_the_table(self):
        t, args, de = self.go(quality="Uncommon", salvager=True)
        bd = C.breakdown(11, *args, batch=None, de=de)
        self.assertEqual(bd["selling"]["Sell to"].tolist(), [C.AH, C.VENDOR, C.DISENCHANT])
        self.assertAlmostEqual(bd["sells_typ"], t.loc[11, "sells_typ"])
        self.assertEqual(bd["batch"], t.loc[11, "batch"])
        self.assertAlmostEqual(bd["batch_profit"], t.loc[11, "batch_profit_now"])


class TestGear(unittest.TestCase):
    """v0.7.81: gear sells as single auctions and has its own two tables."""

    def go(self, d, n, **kw):
        items, recipes, reagents, daily, book_now = world()
        book, regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily, 110)
        args = (book, regs, items, C.with_gear(hist, days, d), days, C.book_with_gear(book_now.assign(quantity=1000), n), CUT, C.vendor_items(items))
        return C.craft_table(*args, **kw).set_index("recipe_id"), args

    def test_gear_sells_on_the_auction_house_when_that_pays_more_than_the_vendor(self):
        t, _ = self.go(*gear())
        r = t.loc[11]
        self.assertEqual(r["best"], C.AH)
        self.assertAlmostEqual(r["sells_typ"], 9.0 * 0.95)
        self.assertAlmostEqual(r["sells_now"], 9.0 * 0.95)
        self.assertEqual((r["sold_day"], r["sold_low"]), (8.0, 3.0))
        self.assertEqual(self.go(*gear(price=5.1))[0].loc[11, "best"], C.VENDOR)             # 5.1 less the cut is under the vendor's 5

    def test_a_suggested_batch_is_held_to_a_day_of_sales(self):
        self.assertEqual(self.go(*gear())[0].loc[11, "batch"], 8)
        self.assertEqual(self.go(*gear(low=0.0))[0].loc[11, "batch"], 8)                     # the cautious count plays no part
        self.assertEqual(self.go(*gear(low=0.0, high=0.0))[0].loc[11, "batch"], 1)
        t, args = self.go(*gear(), batch=50)
        self.assertEqual(t.loc[11, "batch"], 50)                                             # the player's own number is left alone
        bd = C.breakdown(11, *args, batch=None, most=3)
        self.assertEqual(bd["batch"], 3)
        self.assertIn("all sellers together", C.batch_text(3, 1.0, True, True))

    def test_gear_nobody_buys_comes_after_what_sells_and_before_what_loses_money(self):
        def order(**kw):
            t = self.go(*gear(price=500.0, **kw))[0]
            return list(t.index[t["profit_typ"].notna()]), t["profit_typ"]
        self.assertEqual(order()[0][0], 11)                                                  # it sells: the best profit is first
        ids, p = order(low=0.0, high=0.0)
        self.assertEqual(ids, [13, 11, 10])                                                  # after the arrows, which sell; before the bar, whose realistic profit is a loss
        t = pd.DataFrame({"recipe_id": [1, 2, 3, 4, 5], "best": C.AH, "sold_low": [0.0, 0.0, np.nan, np.nan, 0.0], "sold_day": [0.0, 3.0, 0.0, 7.0, 0.0], "profit_typ": [900.0, 5.0, 2.0, -1.0, np.nan]})
        self.assertEqual(C.ranked(t, "profit_typ")["recipe_id"].tolist(), [2, 1, 3, 4, 5])        # v0.7.87: not only gear
        self.assertEqual(C.ranked(t.assign(best=C.VENDOR), "profit_typ")["recipe_id"].tolist(), [1, 2, 3, 4, 5])

    def test_everything_else_stays_exactly_as_it_was(self):
        a, _ = self.go(None, None)
        b, _ = self.go(*gear())
        rest = [i for i in a.index if i != 11]
        pd.testing.assert_frame_equal(a.loc[rest].sort_index(), b.loc[rest].sort_index())
        self.assertTrue(a["sold_low"].isna().all() and a["batch_most"].isna().all())
        self.assertEqual(a.loc[11, "best"], C.VENDOR)

    def test_too_few_hours_other_days_and_commodities_are_not_taken(self):
        _, _, _, daily, book_now = world()
        hist, days = C.history(daily, 110)
        self.assertEqual(len(C.with_gear(hist, days, gear(hours=5)[0])), len(hist))
        self.assertEqual(len(C.with_gear(hist, days, gear()[0].assign(day="2026-10-01"))), len(hist))
        self.assertEqual(len(C.with_gear(hist, days, gear()[0].assign(item_id=1))), len(hist))
        self.assertEqual(len(C.book_with_gear(book_now, gear()[1].assign(item_id=1))), len(book_now))

    def test_gear_listings_hours_behind_the_others_are_not_now(self):
        b = world()[4].assign(ts=pd.Timestamp("2026-11-30 12:00"))
        n = gear()[1]
        self.assertEqual(len(C.book_with_gear(b, n.assign(ts=pd.Timestamp("2026-11-30 11:00")))), len(b) + 2)
        self.assertEqual(len(C.book_with_gear(b, n.assign(ts=pd.Timestamp("2026-11-30 05:00")))), len(b))


class TestRecipeBook(unittest.TestCase):
    def test_placeholder_professions_are_dropped_and_quantities_read(self):
        _, recipes, reagents, _, _ = world()
        book, regs = C.recipe_book(recipes, reagents)
        self.assertNotIn(14, set(book["recipe_id"]))
        q = book.set_index("recipe_id")["qty"]
        self.assertEqual(q[13], 5.0)
        self.assertEqual(q[11], 1.0)
        self.assertTrue(book.set_index("recipe_id").at[15, "qty_missing"])

    def test_empty_inputs_give_empty_tables(self):
        book, regs = C.recipe_book(pd.DataFrame(), pd.DataFrame())
        self.assertTrue(book.empty and regs.empty)
        self.assertTrue(C.craft_table(book, regs, None, pd.DataFrame(), [], None, CUT).empty)


class TestInputs(unittest.TestCase):
    def test_only_this_house_and_full_enough_days(self):
        _, _, _, daily, _ = world()
        hist, days = C.history(daily, 110)
        self.assertEqual(days, ["2026-11-26", "2026-11-27", "2026-11-28"])
        self.assertFalse((hist["price_day"] > 10).any())
        self.assertEqual(C.history(daily, 110, days=2)[1], ["2026-11-27", "2026-11-28"])

    def test_the_price_of_the_cheapest_20_units_now(self):
        book = pd.DataFrame({"item_id": [1, 1, 2], "price_gold": [1.0, 2.0, 5.0], "quantity": [10, 20, 3]})
        n = C.now_prices(book, 20)
        self.assertAlmostEqual(n[1], (10 * 1.0 + 10 * 2.0) / 20)
        self.assertAlmostEqual(n[2], 5.0)                                          # fewer than 20 listed: the lowest price
        self.assertAlmostEqual(C.now_prices(book)[1], 1.0)

    def test_the_vendor_list_matches_names_and_takes_additions_and_removals(self):
        items = world()[0]
        self.assertEqual(dict(C.vendor_items(items)), {3: 0.1})
        self.assertEqual(sorted(C.vendor_items(items, add=["ore"]).index), [1, 3])
        self.assertTrue(C.vendor_items(items, drop=["COARSE THREAD"]).empty)
        self.assertEqual(sorted(C.vendor_items(items, add=["Bar"]).index), [3])     # Bar has no vendor buy price
        self.assertEqual(C.unmatched_names(items, ["Ore", "Oar", "Bar"]), ["Oar", "Bar"])
        self.assertEqual(C.parse_names("Salt, Coarse Thread\nBleach,,"), ["Salt", "Coarse Thread", "Bleach"])


class TestCraftTable(unittest.TestCase):
    def test_reagents_cost_their_buy20_and_the_row_adds_up(self):
        t, _ = build()
        r = t.loc[10]                       # 2 ore at 1.10 / 1.20 (no buy20) / 0.90 -> cost 2.2 / 2.4 / 1.8; bar sells at its lowest price 3.00 less 5%
        self.assertAlmostEqual(r["cost_typ"], 2.2)
        self.assertAlmostEqual(r["sells_typ"], 2.85)
        self.assertAlmostEqual(r["profit_typ"], 2.85 - 2.2)
        self.assertAlmostEqual(r["margin"], 0.65 / 2.2)
        self.assertEqual(r["best"], C.AH)
        self.assertEqual(r["profitable_days"], "3 of 3")
        self.assertEqual(r["label"], "Bar (Smelt Bar)")

    def test_the_label_shows_the_count_and_the_recipe_only_when_it_differs(self):
        t, _ = build()
        self.assertEqual(t.loc[13, "label"], "Arrow x5 (Make Arrows)")
        _, recipes, reagents, _, _ = world()
        recipes.loc[recipes["recipe_id"] == 13, "recipe"] = "arrow"
        book, regs = C.recipe_book(recipes, reagents)
        t2 = C.craft_table(book, regs, world()[0], *C.history(world()[3], 110), None, CUT).set_index("recipe_id")
        self.assertEqual(t2.loc[13, "label"], "Arrow x5")

    def test_the_crafted_quantity_multiplies_the_value(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[13, "profit_typ"], 5 * 0.5 * 0.95 - 1.1)

    def test_a_vendor_list_reagent_always_costs_its_vendor_price(self):
        t, _ = build()
        r = t.loc[11]                       # bar (buy20 3.50) + coarse thread 0.10 at the vendor, though it is listed at 0.05 now -> shirt the vendor buys for 5g
        self.assertEqual(r["best"], C.VENDOR)
        self.assertAlmostEqual(r["profit_typ"], 5.0 - 3.6)
        self.assertEqual(r["vendor_reagents"], "Coarse Thread")
        self.assertAlmostEqual(r["cost_now"], 0.3 + 0.1)                           # bar: 15 listed (< 20) -> its lowest price 0.30

    def test_removing_a_vendor_reagent_leaves_it_unpriced_with_a_hint(self):
        t, _ = build(drop=["Coarse Thread"])
        self.assertTrue(np.isnan(t.loc[11, "profit_typ"]))
        self.assertIn("no price for Coarse Thread", t.loc[11, "missing"])
        self.assertIn("Also bought from a vendor", t.loc[11, "missing"])

    def test_adding_a_vendor_reagent_prices_it_at_the_vendor(self):
        t, _ = build(add=["Ore"])
        self.assertAlmostEqual(t.loc[10, "cost_typ"], 2 * 0.5)
        self.assertEqual(t.loc[10, "vendor_reagents"], "Ore")

    def test_unpriced_recipes_say_why(self):
        t, _ = build()
        self.assertIn("no price for Rare Gem", t.loc[12, "missing"])
        self.assertIn("amount is missing", t.loc[15, "missing"])
        self.assertTrue(np.isnan(t.loc[15, "cost_now"]))

    def test_the_neutral_cut_lowers_auction_house_sales_only(self):
        t, _ = build(cut=0.15)
        self.assertAlmostEqual(t.loc[10, "profit_typ"], 3.0 * 0.85 - 2.2)
        self.assertAlmostEqual(t.loc[11, "profit_typ"], 5.0 - 3.6)

    def test_profit_now_and_its_conditions_against_the_crafts_own_days(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[10, "profit_now"], 0.3 * 0.95 - 2 * 1.1)
        self.assertEqual(t.loc[10, "conditions"], C.WORSE)
        self.assertAlmostEqual(t.loc[11, "profit_now"], 5.0 - 0.4)
        self.assertEqual(t.loc[11, "conditions"], C.BETTER)
        self.assertTrue(np.isnan(t.loc[13, "profit_now"]))                          # no arrows listed now
        self.assertEqual(t.loc[13, "conditions"], "")

    def test_a_day_that_loses_money_is_counted(self):
        items, recipes, reagents, daily, book_now = world()
        daily.loc[(daily["house"] == 110) & (daily["item_id"] == 1) & (daily["day"] == "2026-11-27"), "price_day"] = 2.0
        book, regs = C.recipe_book(recipes, reagents)
        t = C.craft_table(book, regs, items, *C.history(daily, 110), book_now, CUT).set_index("recipe_id")
        self.assertEqual(t.loc[10, "profitable_days"], "2 of 3")
        self.assertAlmostEqual(t.loc[10, "pays"], 2 / 3)

    def test_speed_is_the_products_typical_units_sold(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[10, "sold_day"], 40)


class TestSales(unittest.TestCase):
    def test_the_market_estimate_counts_for_everything_but_gear(self):
        items, recipes, reagents, daily, book_now = world()
        book, regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily, 110)
        t = C.craft_table(book, regs, items, C.with_gear(hist, days, gear()[0]), days, book_now, CUT, sales=pd.Series({2: 60.0, 4: 999.0})).set_index("recipe_id")
        self.assertEqual((t.at[10, "sold_day"], t.at[13, "sold_day"], t.at[11, "sold_day"]), (60.0, 2000.0, 8.0))

    def test_no_price_history_at_all(self):
        items, recipes, reagents, daily, book_now = world()
        book, regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily.iloc[:0], 110)
        t = C.craft_table(book, regs, items, C.with_gear(hist, days, gear()[0]), days, book_now, CUT, de=C.disenchanting(items, True))
        self.assertTrue(len(t) and t["profit_typ"].isna().all())


class TestRealisticProfit(unittest.TestCase):
    """v0.7.87: the sale at the week's lowest daily price (or now, when lower), the reagents at today's cost; the table is ordered by it."""

    def go(self, bar=(3.0, 2.8, 3.4), now=((2, 3.1, 50), (1, 1.0, 1000)), **kw):
        items, recipes, reagents, daily, _ = world()
        ours = (daily["house"] == 110) & (daily["item_id"] == 2)
        daily.loc[ours, "price_day"] = list(bar)
        book, regs = C.recipe_book(recipes, reagents)
        b = pd.DataFrame(now, columns=["item_id", "price_gold", "quantity"]) if now else None
        return C.craft_table(book, regs, items, *C.history(daily, 110), b, CUT, **kw).set_index("recipe_id")

    def test_it_sells_at_the_weeks_lowest_day_and_buys_at_todays_cost(self):
        r = self.go().loc[10]
        self.assertAlmostEqual(r["sells_real"], 2.8 * 0.95)
        self.assertAlmostEqual(r["profit_real"], 2.8 * 0.95 - 2 * 1.0)
        self.assertAlmostEqual(r["profit_typ"], 3.0 * 0.95 - 2.2)                               # typical stays as it was
        self.assertAlmostEqual(r["gph_real"], r["profit_real"] / (r["craft_s"] / 3600.0))

    def test_a_lower_price_now_counts(self):
        self.assertAlmostEqual(self.go(now=((2, 2.5, 50), (1, 1.0, 1000))).loc[10, "sells_real"], 2.5 * 0.95)

    def test_a_vendor_price_is_the_least_it_can_bring(self):
        self.assertAlmostEqual(self.go(now=((2, 0.2, 50), (1, 1.0, 1000))).loc[10, "sells_real"], 0.5)
        r = self.go().loc[11]
        self.assertEqual((r["best"], r["sells_real"]), (C.VENDOR, 5.0))

    def test_reagents_not_listed_now_cost_their_typical_price(self):
        r = self.go(now=None).loc[10]
        self.assertAlmostEqual(r["profit_real"], 2.8 * 0.95 - r["cost_typ"])

    def test_a_listing_now_without_price_days_gives_no_realistic_profit(self):
        items, recipes, reagents, daily, _ = world()
        items.loc[items["item_id"] == 4, "sell_price_copper"] = 0                               # the shirt: no vendor price, listed now, no days
        book, regs = C.recipe_book(recipes, reagents)
        b = pd.DataFrame({"item_id": [4, 2], "price_gold": [50.0, 1.0], "quantity": [1, 100]})
        r = C.craft_table(book, regs, items, *C.history(daily, 110), b, CUT).set_index("recipe_id").loc[11]
        self.assertGreater(r["profit_now"], 40)
        self.assertTrue(np.isnan(r["profit_typ"]) and np.isnan(r["profit_real"]))

    def test_it_is_never_more_than_the_typical_sale(self):
        for t in (self.go(), self.go(bar=(3.0, 9.0, 3.0)), build()[0]):
            p = t[t["profit_typ"].notna()]
            self.assertTrue((p["sells_real"] <= p["sells_typ"] + 1e-9).all())
            self.assertTrue(t.loc[t["profit_typ"].isna(), "profit_real"].isna().all())

    def test_the_table_and_its_filters_follow_it(self):
        t = self.go(bar=(30.0, 0.1, 30.0)).reset_index()                                        # a bar that typically brings 30 but fell to 0.1 on one day
        self.assertGreater(t.set_index("recipe_id").loc[10, "profit_typ"], 20)
        self.assertEqual(C.craft_view(t)["_id"].tolist()[-1], 10)
        self.assertNotIn(10, C.craft_view(t, min_profit=0.0)["_id"].tolist())
        real = C.craft_view(t)["Realistic profit (g)"]
        self.assertTrue(real.is_monotonic_decreasing)

    def test_gold_per_hour_mode_is_ordered_by_realistic_gold_per_hour(self):
        g = self.go(mode=C.GPH)["gph_real"].dropna()
        self.assertTrue(g.is_monotonic_decreasing)

    def test_the_words(self):
        self.assertIn("1.50g a craft", C.realistic_text(4.0, 1.5))
        self.assertEqual(C.realistic_text(np.nan, 1.0), "")


class TestConditions(unittest.TestCase):
    def test_bands(self):
        days = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6]
        self.assertEqual(C.condition(2.0, days), C.BETTER)
        self.assertEqual(C.condition(1.3, days), C.USUAL)
        self.assertEqual(C.condition(0.5, days), C.WORSE)
        self.assertEqual(C.condition(0.5, days, high_is_good=False), C.CHEAP)
        self.assertEqual(C.condition(2.0, days, high_is_good=False), C.PRICEY)
        self.assertEqual(C.condition(2.0, [1.0, 1.1]), "")                          # too few days
        self.assertEqual(C.condition(np.nan, days), "")


class TestViews(unittest.TestCase):
    def test_the_twelve_columns_best_first_and_filters(self):
        t, _ = build()
        v = C.craft_view(t.reset_index())
        self.assertEqual(list(v.columns), ["_id"] + C.VIEW_COLUMNS)
        self.assertEqual(len(C.VIEW_COLUMNS), 21)                                   # v0.7.87: + Realistic profit; v0.7.83: + Disenchant profit, Disenchant note; v0.7.81: + a second gear sales count; v0.7.68: 12 + Cycles, Gold/hour, Batch, Batch profit, Days to sell
        self.assertEqual(list(v["_id"]), [11, 13, 10])
        tt = t.reset_index()
        self.assertEqual(list(C.craft_view(tt, outlet="vendor")["_id"]), [11])
        self.assertEqual(list(C.craft_view(tt, vendor_reagents=False)["_id"]), [13, 10])
        self.assertEqual(list(C.craft_view(tt, min_sold=100)["_id"]), [13])               # the vendor-sold shirt has no AH sales: out
        self.assertEqual(list(C.craft_view(tt, min_sold=100, vendor_pass=True)["_id"]), [11, 13])
        self.assertEqual(list(C.craft_view(tt, professions=["Mining"])["_id"]), [10])
        self.assertEqual(list(C.craft_view(tt, query="arrow")["_id"]), [13])
        u = C.craft_view(tt, unpriced=True)
        self.assertEqual(sorted(u["_id"]), [12, 15])
        self.assertEqual(list(u.columns), ["_id", "Item crafted", "Profession", "Missing"])

    def test_breakdown_reagents_stock_up_and_max_prices(self):
        _, w = build()
        targets = pd.DataFrame({"item_id": [1], "great_g": [0.9], "great_p3d": [0.7]})
        bd = C.breakdown(10, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"], targets)
        r = bd["reagents"].iloc[0]
        self.assertEqual(list(bd["reagents"].columns), C.REAGENT_COLUMNS)
        self.assertEqual((r["Reagent"], r["Amount"], r["Buy from"]), ("Ore", 2.0, C.AH))
        self.assertAlmostEqual(r["Typical price (g)"], 1.1)
        self.assertAlmostEqual(r["Current price (g)"], 1.1)
        self.assertEqual(r["Current Price Conditions"], C.USUAL)
        self.assertAlmostEqual(r["Stock-up price (g)"], 0.9)
        self.assertAlmostEqual(r["Chance in 3 days (%)"], 70.0)
        self.assertAlmostEqual(bd["headroom"], 2.85 / 2.2)
        self.assertAlmostEqual(2 * r["Max price (g)"], 2.85)                        # bought at the max price the craft breaks even
        self.assertAlmostEqual(r["Cost per craft (g)"], 2.2)
        s = bd["selling"].set_index("Sell to")
        self.assertAlmostEqual(s.at[C.AH, "Per unit, typical (g)"], 3.0)
        self.assertAlmostEqual(s.at[C.AH, "Per craft after cut, now (g)"], 0.3 * 0.95)
        self.assertAlmostEqual(s.at[C.VENDOR, "Per craft after cut, typical (g)"], 0.5)

    def test_breakdown_shares_the_budget_after_the_vendor_reagents(self):
        _, w = build()
        bd = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"])
        rg = bd["reagents"].set_index("Reagent")
        self.assertEqual(rg.at["Coarse Thread", "Buy from"], C.VENDOR)
        self.assertEqual(rg.at["Coarse Thread", "Current Price Conditions"], "Vendor price")
        self.assertTrue(np.isnan(rg.at["Coarse Thread", "Max price (g)"]) and np.isnan(rg.at["Coarse Thread", "Stock-up price (g)"]))
        self.assertAlmostEqual(bd["headroom"], (5.0 - 0.1) / 3.5)
        self.assertAlmostEqual(rg.at["Bar", "Max price (g)"], 4.9)

    def test_headroom_in_words(self):
        self.assertIn("rise 24%", C.headroom_text(1.24))
        self.assertIn("loses money", C.headroom_text(0.8))
        self.assertIn("20% cheaper", C.headroom_text(0.8))
        self.assertIn("vendor reagents cost more", C.headroom_text(-0.5))
        self.assertIn("need a typical price", C.headroom_text(np.nan))

    def test_reagent_list_for_auctionator_skips_vendor_reagents(self):
        _, w = build()
        t, _ = build()
        self.assertEqual(C.reagents_of(t.reset_index(), w["items"], w["vend"].index), ["Bar", "Ore"])

    def test_vendor_flips_buy_only_units_under_the_vendor_price(self):
        _, w = build()
        f = C.vendor_flips(w["book_now"], w["items"])
        self.assertEqual(list(f["Item"]), ["Bar"])
        self.assertEqual(f.iloc[0]["Units under vendor price"], 10)
        self.assertAlmostEqual(f.iloc[0]["Profit (g)"], 10 * (0.5 - 0.3))
        self.assertTrue(C.vendor_flips(pd.DataFrame(), w["items"]).empty)



TIMES = pd.DataFrame({"recipe_id": [10, 11, 13], "cast_s": [3.0, 45.0, 5.0], "cooldown_s": [0.0, 0.0, 0.0]})


def build2(mine=("Mining",), mode=C.PROFIT, times=TIMES, batch=1, cap=None, recipes_fn=None):
    items, recipes, reagents, daily, book_now = world()
    if recipes_fn:
        recipes, reagents = recipes_fn(recipes, reagents)
    book, regs = C.recipe_book(recipes, reagents)
    hist, days = C.history(daily, 110)
    vend = C.vendor_items(items)
    t = C.craft_table(book, regs, items, hist, days, book_now, CUT, vend, times, mine, mode, batch, cap)
    return t.set_index("recipe_id"), dict(items=items, book=book, regs=regs, hist=hist, days=days, book_now=book_now, vend=vend)


class TestBuyOrCraft(unittest.TestCase):
    """v0.7.67: each reagent bought or crafted (only with the player's professions), cycles, craft time, gold per hour, modes, overrides, batch."""

    def test_without_professions_everything_is_bought(self):
        t, _ = build2(mine=())
        self.assertEqual(t.loc[11, "bom"], {2: 1.0, 3: 1.0})
        self.assertEqual(t.loc[11, "cycles"], 1.0)
        self.assertEqual(t.loc[11, "craft_s"], 45.0)

    def test_a_cheaper_craft_is_chosen_when_you_have_the_profession(self):
        t, _ = build2()
        r = t.loc[11]                     # bar: buy at 3.50 (buy20) or smelt from 2 ore (typical 1.10) = 2.20 -> smelt
        self.assertEqual(r["bom"], {1: 2.0, 3: 1.0})
        self.assertEqual(r["steps"], {10: 1.0})
        self.assertEqual(r["cycles"], 2.0)
        self.assertEqual(r["craft_s"], 48.0)
        self.assertAlmostEqual(r["cost_typ"], 2 * 1.1 + 0.1)             # the daily totals 2.3 / 2.5 / 1.9 -> 2.3
        self.assertAlmostEqual(r["profit_typ"], 5.0 - 2.3)
        self.assertAlmostEqual(r["gph"], 2.7 / (48 / 3600))
        self.assertEqual(r["crafted_steps"], "Bar")

    def test_gold_per_hour_mode_buys_when_crafting_takes_too_long(self):
        slow = TIMES.assign(cast_s=[300.0, 45.0, 5.0])        # smelting a bar now takes 5 minutes
        t, _ = build2(times=slow)
        self.assertEqual(t.loc[11, "steps"], {10: 1.0})        # cheapest: still smelt
        g, _ = build2(times=slow, mode=C.GPH)
        self.assertEqual(g.loc[11, "steps"], {})               # per hour: buy the bar
        self.assertAlmostEqual(g.loc[11, "gph"], (5.0 - 3.6) / (45 / 3600))
        self.assertGreater(g.loc[11, "gph"], t.loc[11, "gph"])

    def test_loops_end(self):
        def add_unsmelt(recipes, reagents):        # 1 bar -> 3 ore (Mining): ore and bar could otherwise make each other forever
            recipes = pd.concat([recipes, pd.DataFrame({"recipe_id": [16], "recipe": ["Unsmelt"], "profession": ["Mining"], "crafted_item_id": [1],
                                                        "crafted_item": ["Ore"], "crafted_qty_min": [3], "crafted_qty_max": [3]})], ignore_index=True)
            reagents = pd.concat([reagents, pd.DataFrame({"recipe_id": [16], "reagent_item_id": [2], "reagent": ["Bar"], "quantity": [1]})], ignore_index=True)
            return recipes, reagents
        t, _ = build2(recipes_fn=add_unsmelt)
        self.assertTrue(np.isfinite(t.loc[11, "profit_typ"]))
        self.assertTrue(np.isfinite(t.loc[16, "profit_typ"]))

    def test_a_cooldown_step_is_not_chosen_unless_forced(self):
        cd = TIMES.assign(cooldown_s=[82800.0, 0.0, 0.0])
        t, w = build2(times=cd)
        self.assertEqual(t.loc[11, "steps"], {})
        self.assertIn("[cooldown 23 h]", t.loc[10, "label"])
        b = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"], None, cd, ("Mining",),
                        overrides={2: C.CRAFT})
        self.assertEqual(list(b["steps"]["Crafted along the way"]), ["Bar (Smelt Bar)"])
        self.assertEqual(b["steps"].iloc[0]["Cooldown"], "23 h")

    def test_overrides_force_buying(self):
        _, w = build2()
        b = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"], None, TIMES, ("Mining",),
                        overrides={2: C.BUY})
        self.assertEqual(list(b["reagents"]["Reagent"]), ["Bar", "Coarse Thread"])
        self.assertEqual(b["cycles"], 1.0)
        self.assertEqual(b["choices"], [(2, "Bar", C.BUY)])

    def test_breakdown_shows_steps_choices_and_the_bought_reagents(self):
        _, w = build2()
        b = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"], None, TIMES, ("Mining",), batch=10)
        self.assertEqual(list(b["reagents"]["Reagent"]), ["Ore", "Coarse Thread"])
        self.assertEqual(b["reagents"].iloc[0]["Units for the batch"], 20.0)
        self.assertAlmostEqual(b["reagents"].iloc[0]["Current price (g)"], 1.1)
        self.assertAlmostEqual(b["reagents"].iloc[0]["Batch price now (g)"], 1.1)
        self.assertEqual(b["batch"], 10)
        s5 = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], w["book_now"], CUT, w["vend"], None, TIMES, ("Mining",), batch=None)
        self.assertEqual(s5["batch"], 50)                                   # suggested: 100 ore listed, 2 per shirt
        self.assertIn("Suggested batch: 50 crafts", C.batch_text(s5["batch"], s5["batch_profit"], True))
        self.assertIn("none right now", C.batch_text(0, 0.0, True))
        self.assertEqual(list(b["reagents"].columns), C.REAGENT_COLUMNS)
        self.assertEqual(b["choices"], [(2, "Bar", C.CRAFT)])
        s = b["steps"].iloc[0]
        self.assertEqual((s["Profession"], s["Crafts per craft"], s["Cast (s)"]), ("Mining", 1.0, 3.0))
        self.assertEqual((b["cycles"], b["craft_s"]), (2.0, 48.0))
        self.assertIn("2 crafting cycles, 48.0 s", C.plan_text(b["cycles"], b["craft_s"], b["gph"]))

    def test_craft_time_sources(self):
        t, _ = build2(times=TIMES.iloc[:1])                    # only Smelt Bar has a client time
        self.assertEqual(t.loc[10, "time_source"], "client")
        self.assertEqual(t.loc[15, "time_source"], "profession median")   # Mining: Smelt Bar's 3 s
        self.assertEqual(t.loc[11, "time_source"], "default")
        self.assertEqual(t.loc[11, "craft_s"], C.DEFAULT_CAST_S + 3.0)    # its own default 3 s + smelting the bar 3 s

    def test_a_given_batch_walks_up_the_listings_and_days_to_sell(self):
        t, _ = build2(mine=(), batch=10)
        self.assertEqual(t.loc[10, "batch"], 10)
        self.assertAlmostEqual(t.loc[10, "days_to_sell"], 10 / 40)
        self.assertAlmostEqual(t.loc[10, "cost_now"], 2 * 1.1)            # profit now is always ONE craft
        self.assertAlmostEqual(t.loc[10, "batch_profit_now"], 10 * (0.3 * 0.95) - 20 * 1.1)
        t, _ = build2(mine=(), batch=60)                                   # 120 ore wanted, 100 listed: no batch total
        self.assertAlmostEqual(t.loc[10, "cost_now"], 2 * 1.1)
        self.assertTrue(np.isnan(t.loc[10, "batch_profit_now"]))
        self.assertTrue(np.isnan(t.loc[11, "days_to_sell"]))              # sold to a vendor: no wait

    def test_money_losers_are_listed_unless_hidden(self):
        items, recipes, reagents, daily, book_now = world()
        daily.loc[(daily["house"] == 110) & (daily["item_id"] == 2), "price_day"] = 1.5     # a bar now sells for less than 2 ore cost
        book, regs = C.recipe_book(recipes, reagents)
        t = C.craft_table(book, regs, items, *C.history(daily, 110), book_now, CUT)
        shown = C.craft_view(t)
        self.assertIn(10, list(shown["_id"]))
        self.assertEqual(list(shown["_id"])[-1], 10)                       # at the bottom
        self.assertNotIn(10, list(C.craft_view(t, min_profit=0.0)["_id"]))

    def test_the_suggested_batch(self):
        t, _ = build2(mine=(), batch=None)                                 # None = suggested
        self.assertEqual(t.loc[10, "batch"], 0)                           # a bar sells for 0.29 now, 2 ore cost 2.20: not now
        self.assertEqual(t.loc[13, "batch"], 100)                         # arrows not listed now (typical price used); 100 ore listed
        self.assertAlmostEqual(t.loc[13, "batch_profit_now"], 100 * (5 * 0.5 * 0.95 - 1.1))
        self.assertEqual(t.loc[11, "batch"], 15)                          # 15 bars listed (10 at 0.30, 5 at 4.00): each still pays at the vendor
        self.assertAlmostEqual(t.loc[11, "batch_profit_now"], 15 * (5.0 - 0.1) - (10 * 0.3 + 5 * 4.0))

    def test_suggest_batch_stops_where_the_next_craft_would_lose(self):
        nb = C.NowBook(pd.DataFrame({"item_id": [1, 1], "price_gold": [1.0, 2.0], "quantity": [10, 30]}))
        none = pd.Series(dtype="float64")
        self.assertEqual(C.suggest_batch({1: 1.0}, 1.8, none, nb), 20)     # up to 20 units the cheapest-20 average (1.50); the 21st costs 2.00 > 1.80
        self.assertEqual(C.suggest_batch({1: 1.0}, 2.5, none, nb), 40)     # every unit pays: all 40 listed
        self.assertEqual(C.suggest_batch({1: 1.0}, 1.4, none, nb), 0)      # even one craft loses
        self.assertEqual(C.suggest_batch({9: 1.0}, 9.9, none, nb), 0)      # not listed
        self.assertEqual(C.suggest_batch({}, 9.9, none, nb), 0)
        self.assertEqual(C.suggest_batch({3: 1.0}, 0.5, pd.Series({3: 0.1}), nb), C.MAX_SUGGEST)   # vendor reagents only: no listings to run out of
        self.assertAlmostEqual(C.batch_profit({1: 1.0}, 1.8, none, nb, 21), 21 * 1.8 - (10 * 1.0 + 11 * 2.0))

    def test_the_sales_cap_is_off_unless_asked(self):
        t, _ = build2(mine=(), batch=100)
        self.assertEqual(t.loc[10, "batch"], 100)
        t, _ = build2(mine=(), batch=100, cap=(1.0, 1.0))                  # 40 bars seen sold a day x1 x1 day
        self.assertEqual(t.loc[10, "batch"], 40)
        self.assertEqual(t.loc[11, "batch"], 100)                          # vendor: never capped

    def test_now_book(self):
        nb = C.NowBook(pd.DataFrame({"item_id": [1, 1, 2, 2], "price_gold": [1.0, 2.0, 1.0, 4.0], "quantity": [10, 30, 10, 5]}))
        self.assertAlmostEqual(nb.unit_price(2, 1), 1.0)                     # fewer than 20 listed: exactly the units bought
        self.assertAlmostEqual(nb.unit_price(2, 12), (10 * 1 + 2 * 4) / 12)
        self.assertTrue(np.isnan(nb.unit_price(2, 16)))
        self.assertAlmostEqual(nb.unit_price(1, 1), (10 * 1 + 10 * 2) / 20)
        self.assertAlmostEqual(nb.unit_price(1, 40), (10 * 1 + 30 * 2) / 40)
        self.assertTrue(np.isnan(nb.unit_price(1, 41)))
        self.assertTrue(np.isnan(nb.unit_price(9, 1)))
        self.assertEqual(nb.lowest(1), 1.0)


class TestSeasonOfDiscovery(unittest.TestCase):
    def test_every_one_is_left_out_enchants_too(self):
        r = pd.DataFrame({"recipe_id": [1, 2, 3, 4, 5], "category": ["SEASON OF DISCOVERY", "Season of Discovery", "Plate Belts", None, "SEASON OF DISCOVERY"], "crafted_item_id": [10, 20, 30, 40, None]})
        self.assertEqual(C.not_in_forever(r, set())["recipe_id"].tolist(), [1, 2, 5])
        self.assertEqual(C.not_in_forever(r, {20, 30})["recipe_id"].tolist(), [1, 5])              # its item turned up after all
        self.assertTrue(C.not_in_forever(pd.DataFrame(), {1}).empty)
        self.assertTrue(C.not_in_forever(r.drop(columns="category"), {1}).empty)

    def test_an_item_forevers_own_recipe_makes_proves_nothing(self):
        r = pd.DataFrame({"recipe_id": [1, 2], "category": ["SEASON OF DISCOVERY", "Wands"], "crafted_item_id": [10, 10]})        # Greater Mystic Wand
        self.assertEqual(C.not_in_forever(r, {10})["recipe_id"].tolist(), [1])


if __name__ == "__main__":
    unittest.main()
