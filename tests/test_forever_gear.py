"""engine/forevergear.py and tools/forever_gear_report.py (v0.7.80): each listing is followed from its first to its last snapshot, and nothing is stored."""
import argparse
import os
import sys
import unittest

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools")]
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevergear as G  # noqa: E402
from engine import foreverpack as FP  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import ObjectInfo  # noqa: E402
import fetch_forever as FF  # noqa: E402

T0 = pd.Timestamp("2026-12-30 00:20")
BEAR, OWL = {"id": 50, "bonus_lists": [7, 3]}, {"id": 50, "bonus_lists": [9]}


def hour(k, rows, start=T0):
    """One hourly file as the fetcher writes it: rows = (auction id, item, buyout in gold or None, time left[, quantity])."""
    a = []
    for r in rows:
        d = dict(id=r[0], item=r[1], quantity=r[4] if len(r) > 4 else 1, time_left=r[3])
        d["buyout"] = int(r[2] * 10_000) if r[2] is not None else None
        a.append(d)
    ts = start + pd.Timedelta(hours=k)
    return FF.build_frame(a, "forever_us_r1_h110", ts.to_pydatetime(), (ts + pd.Timedelta(minutes=5)).to_pydatetime())


def packed(frames):
    return G.read_pack(FP.parquet_writer(*FP.pack(frames, [f"hour_{k:02d}_20.parquet" for k in range(len(frames))])))


def day(frames):
    runs, ex, t = G.read_runs(*packed(frames))
    return runs, ex, t, G.listings(runs, t).set_index("id")


class TestListings(unittest.TestCase):
    def setUp(self):
        other = (99, {"id": 1}, 1.0, "VERY_LONG")                 # always up, so every hour has a file
        self.frames = [
            hour(0, [other, (1, BEAR, 5.0, "LONG"), (2, BEAR, 4.0, "SHORT"), (3, OWL, 8.0, "LONG")]),
            hour(1, [other, (1, BEAR, 5.0, "LONG"), (3, OWL, 8.0, "LONG"), (5, {"id": 60}, None, "LONG")]),
            hour(2, [other, (4, OWL, 7.5, "VERY_LONG"), (5, {"id": 60}, None, "LONG")]),
            hour(3, [other, (4, OWL, 7.5, "VERY_LONG"), (6, {"id": 70}, 30.0, "LONG", 3)]),
        ]
        self.runs, self.ex, self.t, self.l = day(self.frames)

    def test_what_became_of_each(self):
        self.assertEqual(self.l["fate"].to_dict(), {1: "left", 2: "ran out", 3: "relisted", 4: "up", 5: "left", 6: "up", 99: "up"})
        self.assertEqual(self.l.loc[1, "last"], T0 + pd.Timedelta(hours=1))
        self.assertFalse(self.l.loc[1, "known_start"])
        self.assertTrue(self.l.loc[4, "known_start"])

    def test_the_price_is_per_unit_and_a_bid_only_listing_has_none(self):
        self.assertAlmostEqual(self.l.loc[6, "price"], 10.0)
        self.assertEqual(self.l.loc[6, "quantity"], 3)
        self.assertTrue(np.isnan(self.l.loc[5, "price"]))

    def test_one_new_listing_explains_one_old_one(self):
        keep = (99, {"id": 1}, 1.0, "LONG")
        _, _, _, l = day([hour(0, [keep, (1, OWL, 8.0, "LONG"), (2, OWL, 8.0, "LONG")]), hour(1, [keep, (3, OWL, 7.0, "LONG")]), hour(2, [keep, (3, OWL, 7.0, "LONG")])])
        self.assertEqual(sorted(l.loc[[1, 2], "fate"]), ["left", "relisted"])

    def test_another_version_is_not_a_repost(self):
        keep = (99, {"id": 1}, 1.0, "LONG")
        _, _, _, l = day([hour(0, [keep, (1, OWL, 8.0, "LONG")]), hour(1, [keep, (3, BEAR, 7.0, "LONG")]), hour(2, [keep])])
        self.assertEqual(l.loc[1, "fate"], "left")

    def test_nothing_is_concluded_across_a_hole(self):
        keep = (99, {"id": 1}, 1.0, "LONG")
        _, _, _, l = day([hour(0, [keep, (1, OWL, 8.0, "LONG")]), hour(5, [keep]), hour(6, [keep])])
        self.assertEqual(l.loc[1, "fate"], "unclear")

    def test_a_listing_is_followed_over_midnight(self):
        r1, _, t1 = G.read_runs(*packed(self.frames))
        r2, _, t2 = G.read_runs(*packed([hour(4, [(99, {"id": 1}, 1.0, "LONG"), (4, OWL, 7.5, "LONG")]), hour(5, [(99, {"id": 1}, 1.0, "LONG")])]))
        l = G.listings(pd.concat([r1, r2]), np.concatenate([t1, t2])).set_index("id")
        self.assertEqual((l.loc[4, "first"], l.loc[4, "last"]), (T0 + pd.Timedelta(hours=2), T0 + pd.Timedelta(hours=4)))
        self.assertEqual(l.loc[4, "fate"], "left")

    def test_lowest_and_second_lowest_hour_by_hour(self):
        low = G.hourly_lowest(self.runs, self.t, [50, 60]).set_index("ts")
        self.assertEqual(low["low"].round(4).tolist(), [4.0, 5.0, 7.5, 7.5])
        self.assertEqual(low["n"].tolist(), [3, 2, 1, 1])
        self.assertEqual(low["low2"].round(4).tolist()[:2], [5.0, 8.0])
        self.assertTrue(low["low2"].isna().tolist()[2:] == [True, True])

    def test_versions_say_what_differs(self):
        v = G.versions(self.ex)
        self.assertEqual(sorted(v.loc[v["item_id"] == 50, "bonus"]), [(3, 7), (9,)])
        self.assertEqual(G.describe({"id": 1, "modifiers": [{"type": 9, "value": 2}], "context": 4}), ((), ((9, 2),), ("context",)))

    def test_the_quick_reader_reads_what_the_pack_reader_reads(self):
        data = FP.parquet_writer(*FP.pack(self.frames, [str(k) for k in range(4)]))
        (a, ma), (b, mb) = FP.parquet_reader(data), G.read_pack(data)
        pd.testing.assert_frame_equal(a.drop(columns="item"), b[a.columns].drop(columns="item"))
        pd.testing.assert_frame_equal(ma["files"], mb["files"])
        one = lambda x: G.versions(x.rename(columns={"variant_key": "variant"}).dropna(subset=["item"])).set_index("variant").sort_index()
        pd.testing.assert_frame_equal(one(a), one(b))

    def test_a_market_full_of_the_same_item_does_not_take_forever(self):
        import time
        n, rng = 60_000, np.random.default_rng(1)
        t = pd.date_range("2026-12-25", periods=168, freq="h").to_numpy("datetime64[ns]")
        a = rng.integers(0, 168, n)
        runs = pd.DataFrame({"id": np.arange(n), "item_id": 1, "variant": "1", "first": t[a], "last": t[np.minimum(a + rng.integers(0, 24, n), 167)], "quantity": 1, "price": 1.0, "left": "LONG"})
        t0 = time.time()
        G.listings(runs, t)
        self.assertLess(time.time() - t0, 20)                    # matching every old listing against every new one took many minutes

    def test_where_it_dropped_does_not_make_another_item_but_the_suffix_does(self):
        names = G.suffix_names()
        self.assertEqual((names[12722], names[12718]), ("of the Bear", "of the Eagle"))
        it = [{"id": 5, "bonus_lists": [12722], "modifiers": [{"type": 28, "value": 1}], "context": 3}, {"id": 5, "bonus_lists": [12722]}, {"id": 5, "bonus_lists": [12718]}, {"id": 5}]
        k = G.keys(pd.DataFrame({"variant": list("abcd"), "item_id": 5, "item": it}), names)
        self.assertEqual(k.to_dict(), {"a": "5|of the Bear", "b": "5|of the Bear", "c": "5|of the Eagle", "d": "5|"})

    def test_who_leaves(self):
        a = lambda i, p: (i, {"id": 50}, p, "LONG")
        runs, ex, t, l = day([hour(0, [a(1, 5.0), a(2, 6.0), a(3, 9.0), (4, {"id": 70}, 1.0, "LONG")]), hour(1, [a(2, 6.0), a(3, 9.0)]), hour(2, [a(2, 6.0)])])
        x = G.exits(runs, l.reset_index(), t, G.keys(ex, {})).set_index(["place", "gone"])["hours"].to_dict()
        # hour 0: id 1 was under the cheapest that stayed and is gone; id 2 is the cheapest that stays; id 3 dearer, stays; id 4 had no company. hour 1: id 2 stays, id 3 (dearer) is gone
        self.assertEqual(x, {("cheapest", "gone"): 1, ("cheapest", "stays"): 2, ("dearer", "stays"): 1, ("alone", "gone"): 1, ("dearer", "gone"): 1})

    def test_products(self):
        low = G.hourly_lowest(self.runs, self.t, [50, 70, 80])
        p = G.product_table(low, self.l.reset_index(), self.t, [50, 70, 80]).set_index("item_id")
        self.assertEqual(p["seen"].tolist(), [1.0, 0.25, 0.0])
        self.assertEqual(p["now"].tolist(), [1, 1, 0])
        self.assertAlmostEqual(p.loc[50, "sold_day"], 1 / (3 / 24))           # one likely sale in three hours; the bid-only and the reposted one do not count
        self.assertEqual(p.loc[80, "sold_day"], 0)


PLAIN, REAL_BEAR = {"id": 50}, {"id": 50, "bonus_lists": [12722]}


def two_days(hours=44):
    """Item 50 hour by hour from Dec 29, 7:20 PM Eastern: Dec 30 is hours 5 to 28. One is always up at 5g; the others say what happens to them."""
    out = []
    for k in range(hours):
        rows = [(1, PLAIN, 5.0, "LONG"), (90, REAL_BEAR, 0.01, "LONG")]
        rows += [(2, PLAIN, 4.0, "LONG")] * (6 <= k <= 10)                # the cheapest, and gone: sold
        rows += [(3, PLAIN, 9.0, "LONG")] * (13 <= k <= 14)               # dearer than what stays, and gone: taken down
        rows += [(4, PLAIN, 4.5, "LONG")] * (15 <= k <= 17) + [(5, PLAIN, 4.5, "LONG")] * (k >= 18)     # gone with an identical one following: maybe sold
        rows += [(7, {"id": 60}, 2.0, "LONG")] * (6 <= k <= 8)            # the last copy, and gone: maybe sold
        out.append(hour(k, rows))
    return out


class Mem:
    def __init__(self, files):
        self.files = files

    def list(self, prefix):
        return [ObjectInfo(k, len(v)) for k, v in self.files.items() if k.startswith(prefix)]

    def read_range(self, key, a, b):
        return self.files[key][a:b]


def store_of(frames, packed_days=("2026-12-30",)):
    """The frames as the dataset holds them: whole UTC days packed, the rest hourly files."""
    source, files, days = FV.source_name(110, False), {}, {}
    for k, f in enumerate(frames):
        ts = T0 + pd.Timedelta(hours=k)
        days.setdefault(f"{ts:%Y-%m-%d}", []).append((ts, f))
    for d, fs in days.items():
        if d in packed_days:
            files[FP.pack_key(source, d)] = FP.parquet_writer(*FP.pack([f for _, f in fs], [f"{t}" for t, _ in fs]))
        for t, f in fs:
            files[f"{source}/year={t:%Y}/month={t:%m}/day={t:%d}/hour_{t:%H_%M}.parquet"] = FF.to_parquet_bytes(f)
    return Mem(files)


class TestDailyGear(unittest.TestCase):
    """v0.7.81: the two tables behind the Crafting tab's gear prices."""

    NOW = pd.Timestamp("2026-12-31 19:30", tz="UTC")              # 2:30 PM Eastern on Dec 31: Dec 30 is whole, Dec 31 is not

    def table(self, store):
        runs, t, info = G.window(store, FV.source_name(110, False), self.NOW, 3, {50, 60}, G.suffix_names())
        return G.daily(runs, t, "2026-12-31").set_index("item_id"), info

    def test_one_whole_day_with_its_price_and_both_sales_counts(self):
        d, info = self.table(store_of(two_days()))
        self.assertEqual((info["packs"], info["files"]), (1, 8))                     # Dec 31 only as far as 3 AM Eastern
        self.assertEqual(d.loc[50, "day"], "2026-12-30")
        self.assertEqual(d.loc[50, "hours"], 24)
        self.assertAlmostEqual(d.loc[50, "price_day"], 4.5)                          # the suffixed one at 0.01g is another thing
        self.assertEqual((d.loc[50, "sold_low_day"], d.loc[50, "sold_high_day"]), (1, 2))
        self.assertEqual((d.loc[60, "sold_low_day"], d.loc[60, "sold_high_day"], d.loc[60, "hours"]), (0, 1, 3))

    def test_packs_and_hourly_files_give_the_same_table(self):
        a, _ = self.table(store_of(two_days()))
        b, info = self.table(store_of(two_days(), packed_days=()))
        self.assertEqual(info["packs"], 0)
        pd.testing.assert_frame_equal(a, b)

    def test_older_days_are_kept_and_a_day_built_again_replaces_the_stored_one(self):
        d = self.table(store_of(two_days()))[0].reset_index()[G.DAILY_COLUMNS]
        old = pd.concat([d.assign(day="2026-12-01", price_day=1.0), d.assign(price_day=99.0)])
        m = G.merge_daily(old, d)
        self.assertEqual(sorted(set(m["day"])), ["2026-12-01", "2026-12-30"])
        self.assertNotIn(99.0, set(m["price_day"]))
        self.assertIs(G.merge_daily(pd.DataFrame(), d), d)

    def test_the_newest_listings_by_price_level(self):
        n = G.newest(store_of(two_days()), FV.source_name(110, False), self.NOW, {50}, G.suffix_names())
        self.assertEqual(n["price_gold"].tolist(), [4.5, 5.0])
        self.assertEqual(n["ts"].iloc[0], T0 + pd.Timedelta(hours=43))
        self.assertEqual(list(n.columns), G.NOW_COLUMNS)
        self.assertTrue(G.newest(Mem({}), "x", self.NOW, {50}, {}).empty)


class TestGearJob(unittest.TestCase):
    def go(self, **kw):
        import forever_gear as J
        store = store_of(two_days())
        items = pd.DataFrame({"item_id": [50, 60, 1], "name": ["Sword", "Ring", "Ore"], "sell_price_copper": [100, 100, 1]})
        store.files.update({T.KEYS["items"]: T.to_csv_gz(T.tidy(items, "items")),
                            T.KEYS["recipes"]: T.to_csv_gz(T.tidy(pd.DataFrame({"recipe_id": [1], "recipe": ["Sword"], "profession": ["Smithing"], "crafted_item_id": [50], "crafted_item": ["Sword"]}), "recipes")),
                            T.KEYS["reagents"]: T.to_csv_gz(T.tidy(pd.DataFrame({"recipe_id": [1], "reagent_item_id": [1], "reagent": ["Ore"], "quantity": [1]}), "reagents"))})
        daily = pd.DataFrame({"house": 110, "kind": "commodity", "item_id": 1, "day": ["2026-12-30"], "hours": 24, "price_day": 1.0, "buy20": 1.0, "sold_low_day": 5.0, "units_day": 50.0})
        store.files["daily/d_2026-12-30.csv.gz"] = FD.to_csv_gz(FD.tidy(daily))
        orig, FV.houses_in_store = FV.houses_in_store, lambda s: [110]
        commits = []
        try:
            r = J.run(argparse.Namespace(houses="all", days=3, top=5, **kw), store, now=TestDailyGear.NOW.to_pydatetime(), commit=lambda f, m: commits.append((f, m)))
        finally:
            FV.houses_in_store = orig
        return r, commits

    def test_report_only_stores_nothing_and_shows_what_changes(self):
        r, commits = self.go()
        self.assertEqual((r["code"], commits), (0, []))
        self.assertIn("1 gear recipes with a typical profit; 1 of them sell 1+ a day", r["text"])

    def test_save_stores_one_table_per_house(self):
        r, commits = self.go(save=True)
        self.assertEqual([list(f) for f, _ in commits], [["engine/h110/gear_daily.parquet"]])
        self.assertEqual(r["code"], 0)

    def test_the_daily_workflow_runs_it_and_can_run_it_alone(self):
        import yaml
        with open(os.path.join(_root, ".github/workflows/forever_daily.yml"), encoding="utf-8") as f:
            steps = {s.get("name", "")[:18]: s for s in yaml.safe_load(f)["jobs"]["daily"]["steps"]}
        self.assertIn("'only'", steps["Forever daily tabl"]["if"])
        self.assertIn("'only'", steps["Forever buy target"]["if"])
        self.assertIn("!cancelled()", steps["Forever gear price"]["if"])
        self.assertIn("tools/forever_gear.py", steps["Forever gear price"]["run"])


class TestReport(unittest.TestCase):
    def test_reads_the_packs_and_only_reports(self):
        import forever_gear_report as R
        frames = [hour(k, [(1, BEAR, 5.0, "LONG"), (2, OWL, 9.0, "LONG")] + ([(3, {"id": 60}, 2.0, "LONG")] if k < 3 else [(4, {"id": 60}, 3.0, "LONG")] * (k > 4))) for k in range(8)]
        items = pd.DataFrame({"item_id": [50, 60, 2], "name": ["Sword", "Ring", "Cloth"], "item_class": ["Weapon", "Armor", "Tradeskill"]})
        recipes = pd.DataFrame({"recipe_id": [1, 2, 3, 4], "crafted_item_id": [50, 60, 2, 61]})
        source = FV.source_name(110, False)
        files = {FP.pack_key(source, T0): FP.parquet_writer(*FP.pack(frames, [str(k) for k in range(8)])), T.KEYS["items"]: T.to_csv_gz(T.tidy(items, "items")),
                 T.KEYS["recipes"]: T.to_csv_gz(T.tidy(recipes, "recipes")), f"{FD.DAILY_DIR}/d_2026-12-30.csv.gz": T.to_csv_gz(pd.DataFrame({"house": [110], "kind": ["commodity"], "item_id": [2], "day": ["2026-12-30"]})),
                 f"{source}/year=2026/month=12/day=30/hour_00_20.parquet": b"x"}

        class Mem:
            def list(self, prefix):
                return [ObjectInfo(k, len(v)) for k, v in files.items() if k.startswith(prefix)]

            def read_range(self, key, a, b):
                return files[key][a:b]
        orig, FV.houses_in_store = FV.houses_in_store, lambda store: [110]
        try:
            r = R.run(argparse.Namespace(houses="all", days=7), Mem())
        finally:
            FV.houses_in_store = orig
        self.assertEqual(r["code"], 0)
        self.assertIn("4 recipes name what they make; 1 make something that was traded as a commodity these days; 3 do not", r["text"])
        self.assertIn("2 of the 3 unpriced products were listed", r["text"])
        self.assertIn("crafted products with 2+ versions listed: 1: Sword", r["text"])
        self.assertIn("never listed: 1 products", r["text"])

    def test_the_job_cannot_store_anything(self):
        for p in ("tools/forever_gear_report.py", "engine/forevergear.py"):       # the job that stores gear_daily is tools/forever_gear.py
            with open(os.path.join(_root, p), encoding="utf-8") as f:
                src = f.read()
            for word in ("HfApi", "upload", "create_commit", "CommitOperation", "delete"):
                self.assertNotIn(word, src, p)


if __name__ == "__main__":
    unittest.main()
