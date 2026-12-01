"""craft.py (v0.7.63): profit per recipe on one house from price history, auction house vs vendor, and vendor flips. A tiny made-up world:

  1 Ore (auction house), 2 Bar (auction house, vendor pays 0.50g), 3 Thread (vendor only: buy 0.10g), 4 Shirt (gear: vendor pays 5g, never on the auction house),
  5 Rare Gem (no price anywhere), 6 Arrow (auction house 0.50g, vendor pays 0.01g)
  recipes: 10 Smelt Bar = 2 Ore -> 1 Bar; 11 Sew Shirt = 1 Bar + 1 Thread -> 1 Shirt; 12 Gem Ring = 1 Rare Gem -> 1 Bar; 13 Make Arrows = 1 Ore -> 5 Arrows;
           14 a placeholder profession (dropped); 15 a reagent without an amount
"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import craft as C  # noqa: E402

CUT = 0.05


def world():
    items = pd.DataFrame({"item_id": [1, 2, 3, 4, 5, 6], "name": ["Ore", "Bar", "Thread", "Shirt", "Rare Gem", "Arrow"],
                          "sell_price_copper": [0, 5000, 0, 50000, 0, 100], "purchase_price_copper": [0, 0, 1000, 0, 0, 0]})
    recipes = pd.DataFrame({"recipe_id": [10, 11, 12, 13, 14, 15], "recipe": ["Smelt Bar", "Sew Shirt", "Gem Ring", "Make Arrows", "Test", "Broken"],
                            "profession": ["Mining", "Tailoring", "Jewelcrafting", "Engineering", "Test Profession [DNT]", "Mining"],
                            "crafted_item_id": [2, 4, 2, 6, 2, 2], "crafted_item": ["Bar", "Shirt", "Bar", "Arrow", "Bar", "Bar"],
                            "crafted_qty_min": [1, np.nan, 1, 5, 1, 1], "crafted_qty_max": [1, np.nan, 1, 5, 1, 1]})
    reagents = pd.DataFrame({"recipe_id": [10, 11, 11, 12, 13, 14, 15], "reagent_item_id": [1, 2, 3, 5, 1, 1, 1],
                             "reagent": ["Ore", "Bar", "Thread", "Rare Gem", "Ore", "Ore", "Ore"], "quantity": [2, 1, 1, 1, 1, 1, np.nan]})
    rows = []
    for day, ore in (("2026-11-26", 1.0), ("2026-11-27", 1.2), ("2026-11-28", 0.8)):
        rows += [dict(house=110, kind="commodity", item_id=1, day=day, hours=24, price_day=ore, sold_low_day=500, units_day=1000),
                 dict(house=110, kind="commodity", item_id=2, day=day, hours=24, price_day=3.0, sold_low_day=40, units_day=100),
                 dict(house=110, kind="commodity", item_id=6, day=day, hours=24, price_day=0.5, sold_low_day=2000, units_day=5000),
                 dict(house=113, kind="commodity", item_id=1, day=day, hours=24, price_day=99.0, sold_low_day=1, units_day=1)]   # another house: never used
    rows.append(dict(house=110, kind="commodity", item_id=1, day="2026-11-29", hours=5, price_day=50.0, sold_low_day=1, units_day=1))  # too few hours: left out
    daily = pd.DataFrame(rows)
    book_now = pd.DataFrame({"item_id": [1, 2, 2], "price_gold": [1.1, 0.3, 4.0], "quantity": [100, 10, 5], "listings": [1, 1, 1]})
    return items, recipes, reagents, daily, book_now


def build(cut=CUT):
    items, recipes, reagents, daily, book_now = world()
    book, regs = C.recipe_book(recipes, reagents)
    hist, days = C.history(daily, 110)
    t = C.craft_table(book, regs, items, hist, days, C.now_prices(book_now), cut)
    return t.set_index("recipe_id"), dict(items=items, book=book, regs=regs, hist=hist, days=days, book_now=book_now)


class TestRecipeBook(unittest.TestCase):
    def test_placeholder_professions_are_dropped_and_quantities_read(self):
        _, recipes, reagents, _, _ = world()
        book, regs = C.recipe_book(recipes, reagents)
        self.assertNotIn(14, set(book["recipe_id"]))
        q = book.set_index("recipe_id")["qty"]
        self.assertEqual(q[13], 5.0)
        self.assertEqual(q[11], 1.0)                     # no crafted quantity in the data: one
        self.assertTrue(book.set_index("recipe_id").at[15, "qty_missing"])

    def test_empty_inputs_give_empty_tables(self):
        book, regs = C.recipe_book(pd.DataFrame(), pd.DataFrame())
        self.assertTrue(book.empty and regs.empty)
        self.assertTrue(C.craft_table(book, regs, None, pd.DataFrame(), [], None, CUT).empty)


class TestHistory(unittest.TestCase):
    def test_only_this_house_and_full_enough_days(self):
        _, _, _, daily, _ = world()
        hist, days = C.history(daily, 110)
        self.assertEqual(days, ["2026-11-26", "2026-11-27", "2026-11-28"])
        self.assertFalse((hist["price_day"] > 10).any())

    def test_the_newest_n_days(self):
        _, _, _, daily, _ = world()
        _, days = C.history(daily, 110, days=2)
        self.assertEqual(days, ["2026-11-27", "2026-11-28"])


class TestCraftTable(unittest.TestCase):
    def test_typical_profit_is_the_median_of_each_days_profit_after_the_cut(self):
        t, _ = build()
        r = t.loc[10]                                   # 2 ore (1.0 / 1.2 / 0.8) -> 1 bar at 3.0 less 5%: daily profit 0.85 / 0.45 / 1.25
        self.assertAlmostEqual(r["profit_typ"], 0.85)
        self.assertAlmostEqual(r["cost_typ"], 2.0)
        self.assertEqual(r["best"], C.AH)
        self.assertAlmostEqual(r["pays"], 1.0)
        self.assertEqual(r["days_priced"], 3)
        self.assertAlmostEqual(r["margin"], 0.85 / 2.0)
        self.assertAlmostEqual(r["vendor_profit"], 0.5 - 2.0)

    def test_the_crafted_quantity_multiplies_the_value(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[13, "profit_typ"], 5 * 0.5 * 0.95 - 1.0)

    def test_gear_with_a_vendor_price_is_priced_as_a_vendor_craft_with_a_vendor_reagent_marked(self):
        t, _ = build()
        r = t.loc[11]                                   # bar 3.0 + thread 0.10 (vendor) -> shirt the vendor buys for 5g, no cut
        self.assertEqual(r["best"], C.VENDOR)
        self.assertAlmostEqual(r["profit_typ"], 5.0 - 3.1)
        self.assertTrue(np.isnan(r["ah_profit_typ"]))
        self.assertEqual(r["vendor_reagents"], "Thread")
        self.assertEqual(r["missing"], "")

    def test_a_reagent_with_no_price_anywhere_leaves_the_recipe_unpriced_and_says_why(self):
        t, _ = build()
        r = t.loc[12]
        self.assertTrue(np.isnan(r["profit_typ"]))
        self.assertIn("no price for Rare Gem", r["missing"])

    def test_a_missing_reagent_amount_leaves_the_recipe_unpriced(self):
        t, _ = build()
        self.assertTrue(np.isnan(t.loc[15, "profit_typ"]) and np.isnan(t.loc[15, "cost_now"]))
        self.assertIn("amount is missing", t.loc[15, "missing"])

    def test_the_neutral_cut_lowers_auction_house_profit_only(self):
        t, _ = build(cut=0.15)
        self.assertAlmostEqual(t.loc[10, "profit_typ"], 3.0 * 0.85 - 2.0)
        self.assertAlmostEqual(t.loc[11, "profit_typ"], 5.0 - 3.1)

    def test_profit_now_uses_the_newest_listings_and_is_blank_when_the_product_is_not_listed(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[10, "profit_now"], 0.3 * 0.95 - 2 * 1.1)    # bar lowest now 0.30, ore 1.10
        self.assertTrue(np.isnan(t.loc[13, "profit_now"]))                         # no arrows listed now
        self.assertAlmostEqual(t.loc[11, "profit_now"], 5.0 - (0.3 + 0.1))         # vendor outlet; thread at its vendor price

    def test_vendor_wins_only_when_it_pays_more(self):
        t, _ = build()
        self.assertEqual(t.loc[13, "best"], C.AH)                                 # vendor pays 0.01 an arrow

    def test_a_day_that_loses_money_lowers_pays(self):
        items, recipes, reagents, daily, book_now = world()
        daily.loc[(daily["house"] == 110) & (daily["item_id"] == 1) & (daily["day"] == "2026-11-27"), "price_day"] = 2.0
        book, regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily, 110)
        t = C.craft_table(book, regs, items, hist, days, None, CUT).set_index("recipe_id")
        self.assertAlmostEqual(t.loc[10, "pays"], 2 / 3)

    def test_speed_is_the_products_typical_units_sold(self):
        t, _ = build()
        self.assertAlmostEqual(t.loc[10, "sold_day"], 40)


class TestViews(unittest.TestCase):
    def test_priced_recipes_best_first_and_filters(self):
        t, _ = build()
        v = C.craft_view(t.reset_index())
        self.assertEqual(list(v["_id"]), [11, 13, 10])
        self.assertEqual(list(C.craft_view(t.reset_index(), outlet="vendor")["_id"]), [11])
        self.assertEqual(list(C.craft_view(t.reset_index(), vendor_reagents=False)["_id"]), [13, 10])
        self.assertEqual(list(C.craft_view(t.reset_index(), min_sold=100)["_id"]), [11, 13])    # a vendor craft needs no buyers
        self.assertEqual(list(C.craft_view(t.reset_index(), professions=["Mining"])["_id"]), [10])
        self.assertEqual(list(C.craft_view(t.reset_index(), query="arrow")["_id"]), [13])
        self.assertEqual(sorted(C.craft_view(t.reset_index(), unpriced=True)["_id"]), [12, 15])
        self.assertEqual(list(v.columns), ["_id"] + C.VIEW_COLUMNS)

    def test_breakdown_lists_reagents_and_both_outlets(self):
        _, w = build()
        b = C.breakdown(11, w["book"], w["regs"], w["items"], w["hist"], w["days"], C.now_prices(w["book_now"]), CUT)
        self.assertEqual(list(b["Item"]), ["Bar", "Thread", "Shirt", "Shirt"])
        self.assertEqual(b.iloc[1]["Price from"], "vendor (check it sells it)")
        self.assertAlmostEqual(b.iloc[3]["Typical cost (g)"], 5.0)

    def test_reagent_list_for_auctionator_skips_vendor_reagents(self):
        _, w = build()
        self.assertEqual(C.reagents_of([11, 10], w["regs"], w["items"], skip=["Thread"]), ["Bar", "Ore"])

    def test_vendor_flips_buy_only_units_under_the_vendor_price(self):
        _, w = build()
        f = C.vendor_flips(w["book_now"], w["items"])
        self.assertEqual(list(f["Item"]), ["Bar"])
        r = f.iloc[0]
        self.assertEqual(r["Units under vendor price"], 10)
        self.assertAlmostEqual(r["Profit (g)"], 10 * (0.5 - 0.3))
        self.assertTrue(C.vendor_flips(pd.DataFrame(), w["items"]).empty)


if __name__ == "__main__":
    unittest.main()
