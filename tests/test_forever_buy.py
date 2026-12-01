"""tools/forever_buy.py (Forever buy targets) on a pretend dataset: 12 simulated days for houses 110 and 116 (116 at 1.5x the prices), whose hourly history is built
and stored by the real daily code (engine/foreverdaily.build_house(hourly=True) and plan_hourly). Parquet is stood in for by pickle (pyarrow is not installed here)."""
import json
import os
import pickle
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from helpers import mk  # noqa: F401  (sets sys.path)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import forever_buy as FB  # noqa: E402
import forever_derive as FDV  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine import targets as Tg  # noqa: E402
from engine.loader import LocalStore  # noqa: E402
from engine.simulator import MarketSimulator, default_profiles  # noqa: E402
from test_forever_adapter import write  # noqa: E402
from test_forever_derive import scaled  # noqa: E402

NOW = datetime(2026, 10, 13, 2, 0, tzinfo=timezone.utc)


class TestForeverBuy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = MarketSimulator(default_profiles(), seed=11).run(12 * 24).snapshots
        # one snapshot per clock hour at :22, like the real fetcher (the pretend fetcher's timing jitter can put two in one hour and none in the next,
        # and the targets engine works on clock hours)
        t0 = pd.Timestamp("2026-10-01 00:22")
        cls.snaps = [type(s)(ts=t0 + pd.Timedelta(hours=k), book=s.book, kind=s.kind, source=s.source, meta=dict(s.meta)) for k, s in enumerate(raw)]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "lake")
        self.patches = [mock.patch.object(FD, "hourly_to_bytes", pickle.dumps),
                        mock.patch.object(FD, "hourly_from_bytes", lambda b: pickle.loads(b) if b else pd.DataFrame(columns=FD.D.HOURLY_COLUMNS)),
                        mock.patch.object(FDV, "to_bytes", pickle.dumps)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        store = LocalStore(self.root) if os.path.exists(self.root) else None
        for h, m in ((110, 1.0), (116, 1.5)):
            hs = []
            for s in scaled(self.snaps, m):
                s.meta["house"] = h
                hs.append(s)
            _, hl = FD.build_house(hs, h, hourly=True)
            files, _ = FD.plan_hourly(h, hl, lambda k: None)
            for k, v in files.items():
                write(self.root, k, v)
        write(self.root, FV.SOURCES_KEY, json.dumps({FV.source_name(110): dict(house_id=110), FV.source_name(116): dict(house_id=116)}).encode())
        items = T.tidy(pd.DataFrame({"item_id": [1001, 1002, 1003, 1004], "name": ["Pretend Ore", "Pretend Herb", "Pretend Cloth", "Pretend Leather"],
                                     "item_class": ["Trade Goods"] * 4, "item_subclass": ["Metal & Stone", "Herb", "Cloth", "Leather"]}), "items")
        write(self.root, T.KEYS["items"], T.to_csv_gz(items))
        self.store = LocalStore(self.root)
        self.commits = []

    def commit(self, files, message):
        self.commits.append((sorted(files), message))
        for k, v in files.items():
            write(self.root, k, v)

    def go(self, **kw):
        a = SimpleNamespace(**{**dict(houses="all", days=60, save=False), **kw})
        return FB.run(a, self.store, now=NOW, commit=self.commit)

    def test_report_only_builds_the_four_tables_for_each_house_and_stores_nothing(self):
        r = self.go()
        self.assertEqual(self.commits, [])
        self.assertEqual(r["code"], 0, r["text"])
        for h in (110, 116):
            for t in Tg.TABLES:
                self.assertIn(FDV.key_for(h, t), r["files"], (h, t))
        self.assertIn("### a look: house 110", r["text"])

    def test_the_list_has_names_groups_and_each_houses_own_prices(self):
        r = self.go(save=True)
        self.assertEqual(len(self.commits), 1)
        a = pickle.loads(r["files"][FDV.key_for(110, "buy_targets")]).set_index("item_id")
        b = pickle.loads(r["files"][FDV.key_for(116, "buy_targets")]).set_index("item_id")
        self.assertTrue(set(a["name"]) <= {"Pretend Ore", "Pretend Herb", "Pretend Cloth", "Pretend Leather"})
        self.assertTrue(set(a["group"]) <= {"Metal & Stone", "Herb", "Cloth", "Leather"})
        common = a.index.intersection(b.index)
        self.assertGreater(len(common), 0)
        self.assertTrue(((b.loc[common, "med7_g"] / a.loc[common, "med7_g"]).round(2) == 1.5).all())         # houses never pooled
        meta = pickle.loads(r["files"][FDV.key_for(110, "buy_meta")])
        self.assertGreaterEqual(int(meta["days"].iloc[0]), 10)

    def test_the_neutral_house_uses_the_bigger_cut(self):
        seen = {}
        orig = Tg.analyze_targets

        def spy(hl, groups, wcfg, cfg):
            seen[round(float(hl["floor_gold"].median()), 6)] = wcfg.cut
            return orig(hl, groups, wcfg, cfg)
        with mock.patch.object(Tg, "analyze_targets", spy):
            self.go()
        self.assertEqual(sorted(seen.values()), [0.05, 0.15])

    def test_too_little_history_keeps_what_was_stored(self):
        r = self.go(days=3)
        self.assertIn("not enough history for targets yet", r["text"])
        self.assertEqual(r["files"], {})

    def test_the_extreme_line_is_the_apps(self):
        import lib
        self.assertEqual(FB.EXTREME_DEPTH, lib.BUY_EXTREME)

    def test_the_report_sample_marks_extreme_and_ungraded_targets(self):
        r = dict(good_g=14.0, good_p3d=float("nan"), good_depth=0.69, great_g=5.0, great_p3d=0.71, great_depth=0.89, steal_g=30.0, steal_p3d=0.62, steal_depth=0.2)
        self.assertEqual(FB.look_cell(r, "good"), "good 14.0000 (no chance, extreme)")
        self.assertEqual(FB.look_cell(r, "great"), "great 5.0000 (71%, extreme)")
        self.assertEqual(FB.look_cell(r, "steal"), "steal 30.0000 (62%)")

    def test_the_list_keeps_chances_in_order(self):
        lst = self.go()["files"]
        t = pickle.loads(lst[FDV.key_for(110, "buy_targets")])
        for H in (1, 3, 7):
            for a, b in (("good", "great"), ("great", "steal")):
                both = t[[f"{a}_p{H}d", f"{b}_p{H}d"]].dropna()
                self.assertTrue((both[f"{b}_p{H}d"] <= both[f"{a}_p{H}d"] + 1e-12).all())

    def test_a_house_without_history_is_reported_and_skipped(self):
        write(self.root, FV.SOURCES_KEY, json.dumps({FV.source_name(110): dict(house_id=110), FV.source_name(113): dict(house_id=113)}).encode())
        r = self.go(houses="110,113")
        self.assertIn("113 no hourly history stored yet", r["text"])
        self.assertIn(FDV.key_for(110, "buy_targets"), r["files"])


if __name__ == "__main__":
    unittest.main()
