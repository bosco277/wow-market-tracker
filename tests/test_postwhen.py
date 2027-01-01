"""engine/postwhen.py (v0.7.72): when to post - a best hour (and weekday) is only claimed when it repeats on days it was not learned from."""
import json
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import postwhen as PW  # noqa: E402


def history(days=20, start="2026-11-02", rng_seed=0, items=None):
    """Hourly lowest prices (ts in UTC). items: {item_id: f(day_index, et_hour, weekday) -> price multiplier}."""
    rng = np.random.default_rng(rng_seed)
    items = items or {}
    rows = []
    ts = pd.date_range(pd.Timestamp(start, tz="America/New_York"), periods=days * 24, freq="h")
    for i, t in enumerate(ts):
        for item, f in items.items():
            rows.append(dict(item_id=item, ts=t.tz_convert("UTC").tz_localize(None), floor_gold=10.0 * f(i // 24, t.hour, t.weekday()) * (1 + rng.normal(0, 0.005)),
                             blip=False, flag_wipe=False, flag_long_gap=False))
    return pd.DataFrame(rows)


EVENING = lambda d, h, w: 1.05 if h in (20, 21, 22) else 1.0           # noqa: E731
FLAT = lambda d, h, w: 1.0                                             # noqa: E731
FIRST_HALF_ONLY = lambda d, h, w: (1.08 if h in (8, 9, 10) else 1.0) if d < 10 else (1.08 if h in (15, 16, 17) else 1.0)   # noqa: E731
TUESDAY = lambda d, h, w: 1.06 if w == 1 else 1.0                       # noqa: E731


class TestPostWhen(unittest.TestCase):
    def test_a_repeating_evening_rhythm_is_found(self):
        r = PW.post_when(history(items={1: EVENING})).set_index("item_id").loc[1]
        self.assertEqual(r["verdict"], "rhythm")
        self.assertEqual(r["best_start"], 20)
        self.assertAlmostEqual(r["lift_test"], 0.05 * 3 / 3 - 0.0, delta=0.01)
        self.assertGreater(r["replication"], 0.9)
        self.assertEqual(len(json.loads(r["hour_profile"])), 24)

    def test_no_pattern_means_no_claim(self):
        r = PW.post_when(history(items={2: FLAT})).set_index("item_id").loc[2]
        self.assertEqual(r["verdict"], "none")

    def test_a_pattern_that_does_not_repeat_is_not_claimed(self):
        r = PW.post_when(history(items={3: FIRST_HALF_ONLY})).set_index("item_id").loc[3]
        self.assertEqual(r["best_start"], 8)                               # learned on the first half...
        self.assertLess(r["lift_test"], PW.MIN_LIFT)                       # ...gone on the second
        self.assertEqual(r["verdict"], "none")

    def test_too_few_days(self):
        r = PW.post_when(history(days=5, items={1: EVENING})).set_index("item_id").loc[1]
        self.assertEqual(r["verdict"], "too few days")
        self.assertEqual(r["weekday_days_needed"], PW.WEEKDAY_DAYS - 5)

    def test_flagged_hours_are_left_out(self):
        h = history(items={1: EVENING})
        h.loc[h.index[:5], "floor_gold"] = 1000.0
        h.loc[h.index[:5], "blip"] = True
        r = PW.post_when(h).set_index("item_id").loc[1]
        self.assertEqual(r["best_start"], 20)

    def test_day_of_week_only_once_there_is_enough_history(self):
        r = PW.post_when(history(days=20, items={4: TUESDAY})).set_index("item_id").loc[4]
        self.assertEqual(r["weekday_verdict"], "too few days")
        r = PW.post_when(history(days=49, items={4: TUESDAY})).set_index("item_id").loc[4]
        self.assertEqual((r["weekday_verdict"], r["best_weekday"]), ("rhythm", "Tue"))
        self.assertAlmostEqual(r["weekday_lift_test"], 0.06, delta=0.01)

    def test_a_steady_drift_is_not_a_rhythm(self):
        # v0.7.73: an item that falls (or rises) a little every hour used to be "best" just after midnight and on Mondays (or Sundays), on every half of the data
        for pct in (-0.05, -0.01, 0.03):
            h = history(days=49, items={5: FLAT})
            h["floor_gold"] *= np.exp(np.log1p(pct) * np.arange(len(h)) / 24.0)
            r = PW.post_when(h).iloc[0]
            self.assertEqual((r["verdict"], r["weekday_verdict"]), ("none", "none"), pct)

    def test_a_falling_item_still_shows_its_real_rhythm(self):
        h = history(days=49, items={1: EVENING})
        h["floor_gold"] *= np.exp(np.log1p(-0.03) * np.arange(len(h)) / 24.0)
        r = PW.post_when(h).iloc[0]
        self.assertEqual((r["verdict"], r["best_start"]), ("rhythm", 20))
        self.assertAlmostEqual(r["lift_test"], 0.05, delta=0.01)

    def test_a_weekday_must_hold_every_graded_week(self):
        one_bad_week = lambda d, h, w: (1.0 if d >= 42 else 1.06) if w == 1 else 1.0      # noqa: E731
        weeks = PW.post_when(history(days=56, items={4: TUESDAY})).iloc[0]
        self.assertEqual((weeks["weekday_verdict"], weeks["best_weekday"]), ("rhythm", "Tue"))
        self.assertEqual(PW.post_when(history(days=56, items={4: one_bad_week})).iloc[0]["weekday_verdict"], "none")

    def test_words(self):
        self.assertEqual(PW.hour_label(20), "8 PM - 11 PM")
        self.assertEqual(PW.hour_label(23), "11 PM - 2 AM")
        self.assertEqual(PW.hour_label(0), "12 AM - 3 AM")
        row = PW.post_when(history(items={1: EVENING})).iloc[0].to_dict()
        self.assertIn("8 PM - 11 PM US Eastern", PW.post_text(row))
        self.assertIn("Day of week: needs 22 more days", PW.post_text(row))
        self.assertIn("no reliable hour", PW.post_text(dict(row, verdict="none")))
        self.assertIn("no hourly history", PW.post_text(None))

    def test_empty(self):
        self.assertTrue(PW.post_when(pd.DataFrame()).empty)


if __name__ == "__main__":
    unittest.main()
