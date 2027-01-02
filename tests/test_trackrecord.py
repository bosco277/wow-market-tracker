"""trackrecord.py and tools/forever_confidence.py (v0.7.91): a steady item earns High with time, a restless one stays Low, no label uses days that came after it, and the app shows the new labels."""
import argparse
import os
import sys
import unittest

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools"), os.path.join(_root, "tests")]

import trackrecord as TR
from engine import foreverdaily as FD

STEADY, RESTLESS, SMALL, NEW = 1, 2, 3, 4


def days_table(n=40, house=110, seed=0):
    """Steady: the same every day. Restless: price and sales jump every three days. Small: never sells 20 a day. New: listed for the last 8 days only."""
    rng, rows = np.random.default_rng(seed), []
    for k, day in enumerate(pd.date_range("2026-11-14", periods=n).strftime("%Y-%m-%d")):
        up = (k // 3) % 2
        for item, sold, price in ((STEADY, 100 + rng.normal(0, 3), 1.0), (RESTLESS, 400 if up else 40, 3.0 if up else 1.0), (SMALL, 2, 1.0), (NEW, 100, 1.0)):
            if item != NEW or k >= n - 8:
                rows.append(dict(house=house, kind="commodity", item_id=item, day=day, hours=24, price_day=price, sold_day=sold, sold_high_day=sold * 1.5))
    return pd.DataFrame(rows)


class TestRecord(unittest.TestCase):
    def setUp(self):
        self.rec, self.hist = TR.build(days_table(), 110)
        self.r = self.rec.set_index("item_id")

    def test_labels(self):
        self.assertEqual(self.r["label"].to_dict(), {STEADY: "High", RESTLESS: "Low", NEW: "Low"})            # Small is not judged: the Market table leaves it out too
        self.assertEqual(self.r.at[STEADY, "held"], self.r.at[STEADY, "checks"])
        self.assertIn("held in 100% of 35 checks", self.r.at[STEADY, "reason"])
        self.assertEqual(self.r.at[NEW, "reason"], "too new to judge: 4 of 9 checks so far")                # 8 days; two days are enough to start

    def test_confidence_grows_with_history(self):
        h = self.hist.set_index("day")
        first = {x: h.index[h[f"n_{x}"] > 0][0] for x in ("medium", "high")}
        self.assertLess(first["medium"], first["high"])
        self.assertEqual(int((pd.Timestamp(first["high"]) - pd.Timestamp("2026-11-14")).days) + 1, 20)          # 15 checks: 3 days before the first, 2 after the last
        self.assertEqual(h["n_high"].iloc[-1], 1)

    def test_no_label_uses_days_that_came_after_it(self):
        d, cut = days_table(), "2026-12-15"
        twisted = d.copy()
        late = twisted["day"] > cut
        twisted.loc[late, ["price_day", "sold_day"]] *= 7
        cols = ["day", "n_high", "n_medium", "n_low"]
        a, b = (TR.build(x, 110)[1] for x in (d, twisted))
        pd.testing.assert_frame_equal(a.loc[a["day"] <= cut, cols], b.loc[b["day"] <= cut, cols])
        short = TR.build(d[d["day"] <= cut], 110)                                                               # and the record of that day is the one a run on that day would have made
        self.assertEqual(short[1][cols].iloc[-1].tolist(), a.loc[a["day"] == cut, cols].iloc[0].tolist())
        self.assertEqual(int((short[0]["label"] == "High").sum()), int(short[1]["n_high"].iloc[-1]))

    def test_old_checks_are_forgotten(self):
        calm, wild = days_table(60), days_table(60)
        calm = calm[calm["item_id"] == STEADY]
        w = wild[wild["item_id"] == RESTLESS].assign(item_id=STEADY)
        d = pd.concat([w[w["day"] < "2026-11-26"], calm[calm["day"] >= "2026-11-26"]])                           # restless for 12 days, calm for 48
        r = TR.build(d, 110)[0].iloc[0]
        self.assertEqual((r["label"], r["checks"], r["held"]), ("High", TR.MEMORY - TR.SPAN + 1, TR.MEMORY - TR.SPAN + 1))

    def test_houses_are_never_pooled_and_short_days_do_not_count(self):
        d = pd.concat([days_table(house=110), days_table(house=113).assign(price_day=5.0)])
        pd.testing.assert_frame_equal(TR.build(d, 110)[0], self.rec)
        self.assertTrue(TR.build(days_table().assign(hours=5), 110)[0].empty)
        for bad in (None, pd.DataFrame(), days_table().drop(columns="sold_day")):
            self.assertTrue(TR.build(bad, 110)[0].empty)

    def test_a_missing_day_is_not_a_failed_check(self):
        d = days_table()
        r = TR.build(d[d["day"] != "2026-12-01"], 110)[0].set_index("item_id")
        self.assertEqual(r.at[STEADY, "held"], r.at[STEADY, "checks"])

    def test_how_often_each_label_held(self):
        s = TR.summary(self.hist)
        self.assertEqual((s["High"]["items"], s["High"]["share"]), (1, 1.0))
        self.assertLess(s["Low"]["share"], 0.9)
        self.assertEqual(TR.summary(self.hist, 5)["High"]["graded"], 5)                                         # the newest three days cannot be graded and do not use up the five
        t = TR.held_over_time(self.hist, least=1)
        last = t[t["tier"] == "High"]
        self.assertTrue(last["share"].iloc[-TR.SPAN:].isna().all())                                             # the newest days cannot be graded yet
        self.assertEqual(last["share"].dropna().iloc[-1], 1.0)
        self.assertEqual(TR.summary(pd.DataFrame()), {})


class TestApply(unittest.TestCase):
    def test_the_record_replaces_the_old_label(self):
        rec = TR.build(days_table(), 110)[0]
        t = pd.DataFrame({"item_id": [STEADY, RESTLESS, 99, NEW], "confidence": ["Medium", "Medium", "Medium", "Low"], "confidence_reason": ["a", "b", "c", "less than 24 hours of data"], "observed_hours": [72, 72, 72, 5]})
        out = TR.apply(t, rec)
        self.assertEqual(out["confidence"].tolist(), ["High", "Low", "Low", "Low"])
        self.assertEqual(out["confidence_reason"].tolist()[2:], ["too new to judge: 0 of 9 checks so far", "less than 24 hours of data"])
        self.assertEqual(t["confidence"].iloc[0], "Medium")                                                     # the table given is not changed
        self.assertEqual(TR.apply(t.drop(columns=["confidence_reason", "observed_hours"]), rec)["confidence"].iloc[0], "High")       # Flips has no reason column
        self.assertIs(TR.apply(t, pd.DataFrame()), t)                                                           # no record yet: the older label stays


class Mem:
    def __init__(self, files):
        self.files = files

    def list(self, prefix):
        import types
        return [types.SimpleNamespace(key=k, size=len(v)) for k, v in self.files.items() if k.startswith(prefix)]

    def read_range(self, key, a, b):
        return self.files[key][a:b]


class TestJob(unittest.TestCase):
    def go(self, n=40, days=150, **kw):
        import forever_confidence as J
        d = days_table(n)
        store, commits = Mem({f"daily/d_{k}.csv.gz": FD.to_csv_gz(FD.tidy(g)) for k, g in d.groupby("day")}), []
        r = J.run(argparse.Namespace(houses="all", days=days, **kw), store, commit=lambda f, m: commits.append(f))
        return r, commits

    def test_report_only_stores_nothing(self):
        r, commits = self.go()
        self.assertEqual((r["code"], commits), (0, []))
        self.assertIn("Report only", r["text"])

    def test_save_stores_two_tables_per_house(self):
        from forever_derive import from_bytes
        r, commits = self.go(save=True)
        self.assertEqual(sorted(commits[0]), ["engine/h110/confidence_days.parquet", "engine/h110/confidence_record.parquet"])
        rec = from_bytes(commits[0]["engine/h110/confidence_record.parquet"])
        self.assertEqual(dict(zip(rec["item_id"], rec["label"])), {STEADY: "High", RESTLESS: "Low", NEW: "Low"})

    def test_the_chart_does_not_start_again_from_zero_when_old_days_are_left_out(self):
        from forever_derive import from_bytes
        r, commits = self.go(n=80, days=60, save=True)
        self.assertEqual(from_bytes(commits[0]["engine/h110/confidence_days.parquet"])["n_high"].min(), 1)

    def test_no_days_at_all(self):
        import forever_confidence as J
        self.assertEqual(J.run(argparse.Namespace(houses="all", days=9), Mem({}))["code"], 1)

    def test_the_daily_workflow_runs_it_after_the_day_files(self):
        import yaml
        with open(os.path.join(_root, ".github/workflows/forever_daily.yml"), encoding="utf-8") as f:
            steps = yaml.safe_load(f)["jobs"]["daily"]["steps"]
        names = [s.get("name", "") for s in steps]
        k = next(i for i, x in enumerate(names) if x.startswith("Forever confidence labels"))
        self.assertGreater(k, names.index("Forever daily tables"))
        self.assertIn("!cancelled()", steps[k]["if"])
        self.assertIn('if [ "$SAVE" = "yes" ]; then EXTRA="--save"; fi', steps[k]["run"])


class TestInTheApp(unittest.TestCase):
    def test_every_tab_shows_the_new_label_and_the_tab_shows_the_record(self):
        from test_app_smoke import run_app, tables
        rec, hist = TR.build(days_table(), 110)
        d = dict(tables(), confidence_record=rec, confidence_days=hist)
        st = run_app(d)
        market = next(x for x, _ in st.seen if "Why" in x.columns)
        self.assertIn("High", set(market["Confidence"]))
        self.assertTrue(market["Why"].str.contains("checks").all())
        flips = next(x for x, _ in st.seen if "Item confidence" in x.columns)
        self.assertEqual(set(flips["Item confidence"]), {"High", "Low"})

    def test_without_a_record_the_older_labels_stay(self):
        from test_app_smoke import run_app, tables
        market = next(x for x, _ in run_app(tables()).seen if "Why" in x.columns)
        self.assertEqual(set(market["Why"]), {"a", "b", "c"})


if __name__ == "__main__":
    unittest.main()
