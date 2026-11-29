"""Reading packed days (engine/forever.py: packed_frames, pack_aware_reader, load_source(use_packs=True)): every snapshot loaded from packs must be identical to the
same snapshot loaded from the hourly files, and so must everything built from them. Pretend dataset of test_forever_compact (houses 110 and 116, commodity and regular
auctions, Oct 1 and Oct 2 complete, Oct 3 running), packed by the real compaction job with pickle standing in for parquet."""
import os
import pickle
import sys
import unittest
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pandas as pd

from helpers import mk  # noqa: F401  (sets sys.path)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import forever_compact as FC  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverpack as P  # noqa: E402
from engine.derive import DeriveConfig, derive  # noqa: E402
from test_forever_adapter import base_reader, write, write_house  # noqa: E402
from test_forever_compact import NOW, CompactFixture, preader, pwriter  # noqa: E402


def same_snapshots(a, b):
    if len(a) != len(b):
        return False, f"{len(a)} snapshots vs {len(b)}"
    for x, y in zip(a, b):
        if (x.ts, x.source, x.kind) != (y.ts, y.source, y.kind):
            return False, f"{x.ts} {x.source} vs {y.ts} {y.source}"
        bx = x.book.sort_values(list(x.book.columns)).reset_index(drop=True)
        by = y.book.sort_values(list(y.book.columns)).reset_index(drop=True)
        if list(bx.columns) != list(by.columns) or not bx.equals(by):
            return False, f"book at {x.ts} differs"
    return True, ""


class TestPackedLoad(CompactFixture):
    def setUp(self):
        super().setUp()
        FC.run(SimpleNamespace(houses="all", kinds="both", days=60, minutes=90, save=True), self.store, now=NOW, reader=pickle.loads, writer=pwriter,
               preader=preader, commit=self.commit)

    def packed_hours(self, house, kind):
        """How many hourly files the stored packs of Oct 1 and 2 list (the pretend fetcher's timing jitter can put 25 in a day)."""
        src = FV.source_name(house, kind == "commodity")
        n = 0
        for d in ("2026-10-01", "2026-10-02"):
            with open(os.path.join(self.root, P.pack_key(src, d)), "rb") as fh:
                n += len(preader(fh.read())[1]["keys"])
        return n

    def load(self, house, kind, use_packs, start=date(2026, 10, 1), end=date(2026, 10, 3)):
        return FV.load_source(self.store, house, kind == "commodity", start, end, base_reader=base_reader, use_packs=use_packs, pack_reader=preader)

    def test_snapshots_from_packs_are_identical_to_snapshots_from_hourly_files(self):
        for h in (110, 116):
            for kind in ("commodity", "auction"):
                a, b = self.load(h, kind, False), self.load(h, kind, True)
                ok, why = same_snapshots(a.snapshots, b.snapshots)
                self.assertTrue(ok, f"{h} {kind}: {why}")
                self.assertEqual(b.packs.days, [date(2026, 10, 1), date(2026, 10, 2)])
                n = self.packed_hours(h, kind)
                self.assertEqual(b.packs.hours_from_packs, n)                        # Oct 1 and 2 from their packs
                self.assertEqual(b.packs.hours_from_files, len(a.snapshots) - n)     # Oct 3 (not packed yet) from its hourly files
                self.assertEqual(a.packs.hours_from_packs, 0)

    def test_derive_gives_the_same_tables_either_way(self):
        cfg = DeriveConfig(window_hours=24.0, history_hours=54.0, flip_hours=54.0, min_daily_high=2.0, slow_daily_est=50.0)
        a = derive(self.load(110, "commodity", False).snapshots, cfg)
        b = derive(self.load(110, "commodity", True).snapshots, cfg)
        for t in ("items", "item_hourly", "flips", "shelves"):
            x = a[t].drop(columns=[c for c in ("run_ts",) if c in a[t].columns])
            y = b[t].drop(columns=[c for c in ("run_ts",) if c in b[t].columns])
            pd.testing.assert_frame_equal(x.reset_index(drop=True), y.reset_index(drop=True), obj=t)

    def test_an_hour_missing_from_its_pack_is_read_from_its_hourly_file(self):
        late = self.snaps[30]                                                         # an Oct 2 hour
        moved = type(late)(ts=late.ts + pd.Timedelta(minutes=29), book=late.book, kind=late.kind, source=late.source, meta=dict(late.meta))
        before = self.load(110, "commodity", True).packs.hours_from_files
        write_house(self.root, 110, [moved], commodity=True)                          # a file that arrived after the day was packed
        b = self.load(110, "commodity", True)
        self.assertEqual(b.packs.hours_from_packs, self.packed_hours(110, "commodity"))
        self.assertEqual(b.packs.hours_from_files, before + 1)                       # the late hour came from its own hourly file
        self.assertTrue(any(s.ts == moved.ts for s in b.snapshots))

    def test_an_unreadable_pack_falls_back_to_the_hourly_files(self):
        src = FV.source_name(116, False)
        write(self.root, P.pack_key(src, "2026-10-01"), b"not a pack")
        a, b = self.load(116, "auction", False), self.load(116, "auction", True)
        self.assertTrue(same_snapshots(a.snapshots, b.snapshots)[0])
        self.assertEqual(b.packs.days, [date(2026, 10, 2)])
        self.assertEqual(len(b.packs.unreadable), 1)
        self.assertIn("day=01", b.packs.unreadable[0][0])

    def test_rows_grouped_by_item_give_the_same_snapshots(self):
        a = self.load(110, "commodity", False)
        b = FV.load_source(self.store, 110, True, date(2026, 10, 1), date(2026, 10, 3), base_reader=base_reader, pack_reader=preader, pack_sort_by_item=True)
        self.assertTrue(same_snapshots(a.snapshots, b.snapshots)[0])
        ids = b.snapshots[5].book["item_id"].tolist()
        self.assertEqual(ids, sorted(ids))

    def test_the_derive_compare_check_times_three_loads_and_finds_the_tables_identical(self):
        import forever_derive as FDV
        r = FDV.run(SimpleNamespace(hours=48.0, houses="110", save=False, compare_packs=True), self.store, now=NOW, base_reader=base_reader, pack_reader=preader)
        lines = [l for l in r["text"].splitlines() if l.strip().startswith(("hourly files", "packed days"))]
        self.assertEqual(len(lines), 3, r["text"])
        self.assertIn("reference", lines[0])
        self.assertTrue(lines[1].rstrip().endswith("identical") and lines[2].rstrip().endswith("identical"), r["text"])
        self.assertIn(" of ", lines[1])
        self.assertEqual(r["files"], {})                                              # report only

    def test_use_packs_false_reads_only_hourly_files(self):
        b = self.load(110, "auction", False)
        self.assertEqual((b.packs.hours_from_packs, b.packs.days), (0, []))


if __name__ == "__main__":
    unittest.main()
