"""watch.py (v0.7.72): the watch lists in the page address, and the Watch list tables."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import craft as C  # noqa: E402
import watch as WL  # noqa: E402
from test_craft import world, TIMES  # noqa: E402


class TestLists(unittest.TestCase):
    def test_round_trip_and_toggle(self):
        d = WL.parse("110:14342.12360|116:7080|bad|117:x.5")
        self.assertEqual(d, {110: [14342, 12360], 116: [7080], 117: [5]})
        self.assertEqual(WL.parse(WL.dump(d)), d)
        d2 = WL.toggle(d, 110, 1, True)
        self.assertEqual(d2[110], [14342, 12360, 1])
        self.assertEqual(d[110], [14342, 12360])                    # the original is untouched
        self.assertNotIn(116, WL.toggle(d, 116, 7080, False))         # an emptied house disappears
        self.assertEqual(WL.toggle(d, 110, 14342, True)[110], [14342, 12360])
        self.assertEqual(WL.parse(""), {})

    def test_two_items_with_one_name_can_be_told_apart(self):
        self.assertEqual(WL.labels([1, 2, 3], ["Ore", "Ring", "Ring"]), {"Ore": 1, "Ring (2)": 2, "Ring (3)": 3})

    def test_words(self):
        self.assertEqual(WL.hour_label(20), "8 PM - 11 PM")
        self.assertEqual(WL.short_post({"verdict": "rhythm", "best_start": 20, "window": 3, "lift_test": 0.032}), "8 PM - 11 PM (+3.2%)")
        self.assertEqual(WL.short_post({"verdict": "none"}), "no reliable hour")
        self.assertEqual(WL.short_post(None), "")


class TestViews(unittest.TestCase):
    def setUp(self):
        self.items, recipes, reagents, daily, self.book_now = world()
        daily["price_min"] = daily["price_day"] * 0.9
        self.daily = daily[daily["house"] == 110]
        self.book, self.regs = C.recipe_book(recipes, reagents)
        hist, days = C.history(daily, 110)
        self.ct = C.craft_table(self.book, self.regs, self.items, hist, days, self.book_now, 0.05, None, TIMES, ("Mining",))
        self.names = C.item_names(self.items)
        self.targets = pd.DataFrame({"item_id": [1, 2], "great_g": [1.2, 0.2], "great_p3d": [0.7, 0.5]})

    def test_items_buy_now_and_gear(self):
        v = WL.items_view([1, 2, 4], self.names, self.daily, C.now_prices(self.book_now), self.targets, pd.Series({1: 500.0}), None,
                          C.vendor_prices(self.items)[1]).set_index("Item")
        self.assertEqual(list(v.index), ["Ore", "Bar", "Shirt"])     # the order starred
        self.assertTrue(v.at["Ore", "Buy now"])                       # 1.10 now, stock-up 1.20
        self.assertFalse(v.at["Bar", "Buy now"])                      # 0.30 now, stock-up 0.20
        self.assertAlmostEqual(v.at["Ore", "Lowest in the last 7 days (g)"], 0.8 * 0.9)
        self.assertAlmostEqual(v.at["Ore", "Sold/day (units)"], 500.0)
        self.assertIn("no auction data", v.at["Shirt", "Note"])
        self.assertIn("vendor pays 5.0000g", v.at["Shirt", "Note"])

    def test_recipes_and_their_reagents(self):
        rv, gv = WL.recipes_view([11, 999], self.ct, C.NowBook(self.book_now), self.targets, None, self.names, C.vendor_items(self.items).index)
        self.assertEqual(list(rv["Item crafted"]), ["Shirt (Sew Shirt)"])  # an unknown recipe is skipped
        self.assertEqual(rv.iloc[0]["Reagents at stock-up price now"], "1 of 1")   # ore (crafting the bar); thread is a vendor reagent
        self.assertEqual(rv.iloc[0]["When to post"], "vendor: any time")
        self.assertEqual(list(gv["Reagent"]), ["Ore"])


if __name__ == "__main__":
    unittest.main()
