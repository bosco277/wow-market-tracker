"""Quick (incremental) derive must give the same tables as a full derive at the same moment (engine/derive.py: derive_inputs, extend_inputs,
derive(inputs=...)). Simulated market, 60 hours; a full run over the last H hours at hour T is compared with: a full run at an earlier hour, its inputs kept,
then extended hour by hour up to T."""
import unittest

import pandas as pd

from helpers import mk  # noqa: F401  (sets sys.path)

from engine.derive import DeriveConfig, derive, derive_inputs, extend_inputs  # noqa: E402
from engine.simulator import MarketSimulator, default_profiles  # noqa: E402

H = 30.0
CFG = DeriveConfig(window_hours=20.0, history_hours=H, flip_hours=H, min_daily_high=2.0, slow_daily_est=50.0)


def window(snaps, end):
    """What the Forever derive job hands derive: the snapshots of the last H hours up to snapshot `end`."""
    last = snaps[end].ts
    return [s for s in snaps[: end + 1] if s.ts > last - pd.Timedelta(hours=H)]


def comparable(t):
    return t.drop(columns=[c for c in ("run_ts",) if c in t.columns]).reset_index(drop=True)


class TestIncremental(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snaps = MarketSimulator(default_profiles(), seed=7).run(60).snapshots

    def full(self, end):
        return derive(window(self.snaps, end), CFG)

    def quick(self, start_end, end, step=1):
        """Full inputs at snapshot `start_end`, then extended `step` snapshots at a time up to `end`; profile and flips reused from the full run."""
        base = derive(window(self.snaps, start_end), CFG)
        inp = derive_inputs(window(self.snaps, start_end), CFG)
        k = start_end
        while k < end:
            nxt = min(k + step, end)
            inp = extend_inputs(inp, self.snaps[k: nxt + 1], CFG, keep_hours=H)
            k = nxt
        return derive(inputs=inp, cfg=CFG, reuse_profile=base["profile"], reuse_flips=base["flips"]), base

    def test_one_new_hour_gives_the_same_tables_as_a_full_run(self):
        q, _ = self.quick(45, 46)
        f = self.full(46)
        for t in ("items", "item_hourly", "shelves"):
            pd.testing.assert_frame_equal(comparable(f[t]), comparable(q[t]), obj=t)
        cal_cols = ["data_last_ts", "snapshots", "items_tracked", "n_high", "n_medium", "n_low", "median_range_ratio", "median_coverage"]
        pd.testing.assert_frame_equal(f["calibration"][cal_cols], q["calibration"][cal_cols], obj="calibration")

    def test_twelve_new_hours_one_at_a_time_and_all_at_once(self):
        f = self.full(57)
        for step in (1, 12):
            q, _ = self.quick(45, 57, step)
            for t in ("items", "item_hourly", "shelves"):
                pd.testing.assert_frame_equal(comparable(f[t]), comparable(q[t]), obj=f"{t} step {step}")

    def test_profile_and_flips_are_passed_through_from_the_full_run(self):
        q, base = self.quick(45, 50)
        pd.testing.assert_frame_equal(q["profile"], base["profile"])
        pd.testing.assert_frame_equal(q["flips"], base["flips"])

    def test_kept_inputs_only_cover_the_window(self):
        inp = derive_inputs(window(self.snaps, 45), CFG)
        inp = extend_inputs(inp, self.snaps[45:58], CFG, keep_hours=H)
        start = inp.now - pd.Timedelta(hours=H)
        self.assertTrue((inp.intervals["t0"] > start).all())
        self.assertTrue((inp.fu["ts"] > start).all())
        self.assertEqual(inp.snap_ts, [s.ts for s in window(self.snaps, 57)])

    def test_new_snapshots_must_start_where_the_kept_inputs_end(self):
        inp = derive_inputs(window(self.snaps, 45), CFG)
        with self.assertRaises(ValueError):
            extend_inputs(inp, self.snaps[46:50], CFG, keep_hours=H)

    def test_called_the_old_way_derive_is_unchanged(self):
        a = derive(window(self.snaps, 50), CFG)
        b = derive(inputs=derive_inputs(window(self.snaps, 50), CFG), snapshots=window(self.snaps, 50), cfg=CFG)
        for t in ("items", "item_hourly", "shelves", "profile", "flips"):
            pd.testing.assert_frame_equal(comparable(a[t]), comparable(b[t]), obj=t)


if __name__ == "__main__":
    unittest.main()
