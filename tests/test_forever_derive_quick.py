"""Quick runs of tools/forever_derive.py (v0.7.60): a full run keeps its work in a cache folder; a quick run adds only the new hours. On the pretend dataset of
test_forever_derive, with the last hours written only after the full run, the quick run's tables must equal a full run's at the same hour."""
import json
import os
import pickle
import tempfile
from types import SimpleNamespace
from unittest import mock

import pandas as pd

from helpers import mk  # noqa: F401  (sets sys.path)
import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import forever_derive as FDV  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import LocalStore  # noqa: E402
from test_forever_adapter import base_reader, write, write_house  # noqa: E402
from test_forever_derive import MULT, NOW, DeriveFixture, scaled  # noqa: E402

LATER = NOW + pd.Timedelta(hours=1)


class QuickFixture(DeriveFixture):
    HELD_BACK = 3                                         # the newest hours, written only after the first (full) run

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = os.path.join(self.tmp.name, "lake")
        self.cache = os.path.join(self.tmp.name, "cache")
        sources = {}
        for h, m in MULT.items():
            write_house(self.root, h, scaled(self.snaps[: -self.HELD_BACK], m))
            sources[FV.source_name(h)] = dict(house_id=h)
            sources[FV.source_name(h, False)] = dict(house_id=h)
        write(self.root, FV.SOURCES_KEY, json.dumps(sources).encode())
        items = T.tidy(pd.DataFrame({"item_id": [1001, 1002], "name": ["Pretend Ore", "Pretend Herb"]}), "items")
        write(self.root, T.KEYS["items"], T.to_csv_gz(items))
        self.store = LocalStore(self.root)
        self.commits = []
        p1 = mock.patch.object(FDV, "to_bytes", lambda df: pickle.dumps(df))
        p2 = mock.patch.object(FDV, "from_bytes", lambda b: pickle.loads(b) if b else pd.DataFrame())
        p1.start(), p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def release(self):
        for h, m in MULT.items():
            write_house(self.root, h, scaled(self.snaps[-self.HELD_BACK:], m))

    def go(self, now=LATER, **kw):
        a = SimpleNamespace(**{**dict(hours=40.0, houses="all", save=True, mode="full", cache_dir=self.cache), **kw})
        return FDV.run(a, self.store, now=now, base_reader=base_reader, commit=self.commit)


def comparable(t):
    return t.drop(columns=[c for c in ("run_ts",) if c in t.columns]).reset_index(drop=True)


class TestQuick(QuickFixture):
    def test_a_quick_run_gives_the_same_tables_as_a_full_run_at_the_same_hour(self):
        self.go()                                                            # full run, keeps its work
        self.release()
        self.commits.clear()
        r = self.go(mode="quick")
        self.assertIn(f"quick +{self.HELD_BACK}", r["text"])
        quick = {t: self.table(110, t) for t in ("items", "shelves", "calibration")}
        self.go(mode="full", cache_dir=None)                                 # a full run over the same hours, for comparison
        for t in ("items", "shelves"):
            pd.testing.assert_frame_equal(comparable(self.table(110, t)), comparable(quick[t]), obj=t)
        self.assertEqual(pd.Timestamp(quick["calibration"]["data_last_ts"].iloc[0]), pd.Timestamp(self.snaps[-1].ts))

    def test_a_quick_run_stores_the_small_tables_and_the_charts_only_every_six_hours(self):
        self.go()
        self.release()
        self.commits.clear()
        r = self.go(mode="quick", houses="110")
        keys = sorted(k.rsplit("/", 1)[1] for k in r["files"] if "/h110/" in k)
        self.assertEqual(keys, ["book_now.parquet", "calibration.parquet", "calibration_history.parquet", "items.parquet", "shelves.parquet"])
        self.assertEqual(self.commits[0], "forever derive: house 110 (quick)")

    def test_no_new_hour_means_nothing_to_do(self):
        self.go()
        self.commits.clear()
        r = self.go(mode="quick")
        self.assertIn("no new hour since the last run", r["text"])
        self.assertFalse([c for c in self.commits if "house" in c])

    def test_without_a_cache_a_quick_run_does_a_full_run_and_says_why(self):
        self.release()
        r = self.go(mode="quick")
        self.assertIn("full*", r["text"])
        self.assertIn("full run instead of quick: no cache from an earlier run", r["text"])
        self.assertTrue(os.path.exists(os.path.join(self.cache, "h110", "meta.json")))       # and keeps its work for the next quick run

    def test_a_cache_from_another_engine_version_is_not_used(self):
        self.go()
        self.release()
        with open(os.path.join(self.cache, "h110", "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        meta["engine_version"] = "0.0.1"
        with open(os.path.join(self.cache, "h110", "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh)
        r = self.go(mode="quick", houses="110")
        self.assertIn("another engine version or other settings", r["text"])

    def test_an_old_cache_is_not_extended(self):
        self.go()
        self.release()
        r = self.go(mode="quick", houses="110", now=LATER + pd.Timedelta(hours=40))
        self.assertIn("more than 30 hours old", r["text"])

    def test_the_full_run_refreshes_the_cache_each_time(self):
        self.go()
        with open(os.path.join(self.cache, "h116", "meta.json"), encoding="utf-8") as fh:
            first = json.load(fh)["last_ts"]
        self.release()
        self.go()
        with open(os.path.join(self.cache, "h116", "meta.json"), encoding="utf-8") as fh:
            self.assertGreater(pd.Timestamp(json.load(fh)["last_ts"]), pd.Timestamp(first))
