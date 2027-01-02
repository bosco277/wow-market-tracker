"""The Right now tab's rules (v0.7.89) and the price now on Buy targets."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tests")]
import craft as CR
import lib
import rightnow as RN


def targets(**kw):
    return pd.DataFrame({"item_id": [1, 2, 3], "great_g": [0.50, 0.50, 5.0], "med7_g": [0.60, 0.60, 6.0], **kw})


def hist(y1=0.60, y2=0.60, y3=6.0):
    return pd.DataFrame({"item_id": [1, 2, 3, 1], "day": ["2026-12-31"] * 3 + ["2026-12-30"], "price_day": [y1, y2, y3, 9.0]})


def book(*rows):
    return pd.DataFrame(rows, columns=["item_id", "price_gold", "quantity"])


SALES = pd.Series({1: 80.0, 2: 80.0, 3: 80.0})
NAMES = {1: "Ore", 2: "Bar"}


class TestBuyNow(unittest.TestCase):
    def run_it(self, b, t=None, h=None, sales=SALES, cut=0.05):
        return RN.buy_now(targets() if t is None else t, b, hist() if h is None else h, sales, cut, NAMES)

    def test_units_cost_and_profit(self):
        # worth 0.60 x 0.95 = 0.57; pay at most = min(0.50, 0.57 / 1.15 = 0.4957); a quarter of a day's sales = 20 units
        r = self.run_it(book((1, 0.40, 5), (1, 0.45, 50), (1, 0.52, 9), (2, 0.55, 9)))
        self.assertEqual(r["Item"].tolist(), ["Ore"])
        r = r.iloc[0]
        self.assertAlmostEqual(r["Pay at most (g)"], 0.57 / 1.15)
        self.assertEqual(r["Buy (units)"], 20)
        cost = 5 * 0.40 + 15 * 0.45
        self.assertAlmostEqual(r["Cost (g)"], cost)
        self.assertAlmostEqual(r["Profit after cut (g)"], 20 * 0.57 - cost)
        self.assertAlmostEqual(r["Gain (%)"], (20 * 0.57 / cost - 1) * 100)

    def test_yesterday_counts_when_it_was_lower_than_the_week(self):
        self.assertTrue(self.run_it(book((1, 0.45, 50)), h=hist(y1=0.45)).empty)         # already this cheap yesterday: a price that moved down, not a dip
        r = self.run_it(book((1, 0.40, 50)), h=hist(y1=0.55)).iloc[0]
        self.assertAlmostEqual(r["Sells for about (g)"], 0.55)
        self.assertTrue(self.run_it(book((1, 0.40, 50)), h=hist(y1=np.nan)).empty)       # no price yesterday: unknown

    def test_what_is_left_out(self):
        self.assertTrue(self.run_it(book((3, 3.5, 5))).empty)                            # 1g and up lost gold in the test
        self.assertTrue(self.run_it(book((1, 0.20, 5))).empty)                           # more than 50% under the median: an odd listing
        self.assertTrue(self.run_it(book((1, 0.40, 5)), sales=pd.Series({1: 3.0})).empty)  # a quarter of a day is not even one unit
        self.assertTrue(self.run_it(book((1, 0.40, 5)), sales=pd.Series(dtype="float64")).empty)
        self.assertEqual(len(self.run_it(book((1, 0.40, 5)))), 1)
        self.assertTrue(self.run_it(book((1, 0.48, 5)), cut=0.15).empty)                 # the neutral house's cut eats the gain

    def test_nothing_to_work_with(self):
        for b, t in ((book(), None), (None, None), (book((1, 0.4, 5)), pd.DataFrame()), (book((1, 0.4, 5)), targets().drop(columns="great_g"))):
            out = RN.buy_now(targets() if t is None else t, b, hist(), SALES, 0.05, NAMES)
            self.assertEqual(out.columns.tolist(), ["_id"] + RN.BUY_COLUMNS)
            self.assertTrue(out.empty)
        self.assertTrue(RN.buy_now(targets(), book((1, 0.4, 5)), pd.DataFrame(), SALES, 0.05, NAMES).empty)

    def test_best_total_profit_first(self):
        r = self.run_it(book((1, 0.45, 2), (2, 0.45, 20)))
        self.assertEqual(r["Item"].tolist(), ["Bar", "Ore"])


class TestCraftNow(unittest.TestCase):
    """One auction house reagent (item 1 at 1g, 1,000 listed) per craft."""
    def table(self, **kw):
        row = dict(recipe_id=7, label="Shirt", profession="Tailoring", best=CR.AH, bom={1: 1.0}, sells_real=3.0, profit_real=2.0, sold_day=40.0, qty=1.0, cooldown_s=0.0)
        row.update(kw)
        return pd.DataFrame([row])

    def run_it(self, n=1000, mine=(), **kw):
        nowb = CR.NowBook(pd.DataFrame({"item_id": [1], "price_gold": [1.0], "quantity": [n]}))
        return RN.craft_now(self.table(**kw), pd.Series(dtype="float64"), nowb, mine)

    def test_a_quarter_of_a_days_sales(self):
        r = self.run_it().iloc[0]
        self.assertEqual(r["Make up to (crafts)"], 10)
        self.assertAlmostEqual(r["Realistic profit in all (g)"], 20.0)
        self.assertAlmostEqual(r["Realistic profit each (g)"], 2.0)
        self.assertAlmostEqual(r["Reagents cost in all (g)"], 10.0)
        self.assertEqual(self.run_it(qty=5.0).iloc[0]["Make up to (crafts)"], 2)          # each craft makes five to sell
        self.assertEqual(self.run_it(sold_day=1.0).iloc[0]["Make up to (crafts)"], 1)

    def test_listings_and_cooldowns_hold_it_back(self):
        self.assertEqual(self.run_it(n=4).iloc[0]["Make up to (crafts)"], 4)
        self.assertEqual(self.run_it(cooldown_s=3600.0).iloc[0]["Make up to (crafts)"], 1)

    def test_what_is_left_out(self):
        self.assertTrue(self.run_it(profit_real=-1.0).empty)
        self.assertTrue(self.run_it(profit_real=np.nan).empty)
        self.assertTrue(self.run_it(sold_day=0.5).empty)
        self.assertTrue(self.run_it(sold_day=np.nan).empty)
        self.assertTrue(self.run_it(mine=["Mining"]).empty)
        self.assertEqual(len(self.run_it(mine=["Tailoring"])), 1)
        self.assertEqual(self.run_it(best=CR.VENDOR, sold_day=np.nan).iloc[0]["Make up to (crafts)"], 1000)      # a vendor takes any number
        self.assertTrue(RN.craft_now(pd.DataFrame(), pd.Series(dtype="float64"), None).empty)


class TestBuyTargetsNow(unittest.TestCase):
    def test_price_now_and_at_target(self):
        from test_app_smoke import buy_tables
        bt = buy_tables()["buy_targets"]
        every = lib.buy_view(bt, max_depth=None, min_prob=0.0) if "min_prob" in lib.buy_view.__code__.co_varnames else lib.buy_view(bt, max_depth=None)
        self.assertTrue(every["Price now (g)"].isna().all())
        self.assertFalse(every["At target now"].any())
        i = int(every.iloc[0]["_id"] if "_id" in every else every.iloc[0]["Item ID"])
        kw = dict(max_depth=None, now=pd.Series({i: 1e-6}))
        got = lib.buy_view(bt, at_now=True, **kw)
        self.assertEqual(len(got), 1)
        self.assertTrue(bool(got.iloc[0]["At target now"]))
        self.assertEqual(len(lib.buy_view(bt, **kw)), len(lib.buy_view(bt, max_depth=None)))


class TestFlipOrder(unittest.TestCase):
    def test_candidates_at_or_under_the_usual_price_come_first(self):
        t = pd.DataFrame({"item_id": [1, 2, 3, 4], "verdict": ["candidate", "candidate", "weak", "no"], "target_gold": [3.0, 1.0, 1.0, 1.0], "long_median_gold": [2.0, 2.0, 2.0, 2.0]})
        self.assertEqual(lib.shelf_table(t)["item_id"].tolist(), [2, 1, 3])
        self.assertEqual(lib.shelf_table(t.drop(columns="long_median_gold"))["item_id"].tolist(), [1, 2, 3])     # older tables keep the engine's order
        self.assertEqual(set(lib.FLIP_RECORD), {"candidate", "weak"})


if __name__ == "__main__":
    unittest.main()
