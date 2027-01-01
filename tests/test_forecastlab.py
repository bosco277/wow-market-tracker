"""engine/forecastlab.py and tools/forever_forecast_lab.py (v0.7.74): the lab finds planted signals, claims nothing on noise, and never looks ahead."""
import argparse
import io
import os
import sys
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools")]
try:
    import sklearn  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False
from engine import forecastlab as L  # noqa: E402

FAST = L.LabCfg(horizons=(1,), trees=50, max_rows=20_000, first_test=18, min_train=800)


def world(kind="noise", days=40, items=90, houses=(110, 111, 113, 114), seed=3):
    """{house: hourly rows}. noise: daily random walks. wander: hourly random walks, so tonight differs from the day's middle price but nothing after tonight can be known. supply: a stock surge today means a 15% lower price tomorrow. lead: house 113 repeats tomorrow what the others did today."""
    rng = np.random.default_rng(seed)
    hours = pd.date_range(pd.Timestamp("2026-11-13", tz=L.TZ), periods=days * 24, freq="h")
    D = np.repeat(np.arange(days), 24)
    out, shared = {}, rng.normal(0, 0.08, (days, items)).cumsum(0)
    for h in houses:
        surge = rng.random((days, items)) < 0.25
        step = rng.normal(0, 0.03, (days, items))
        if kind == "supply":
            step[1:] -= 0.15 * surge[:-1]
            step[1:] += 0.15 * 0.25
        x = step.cumsum(0)
        if kind == "lead":
            x = (np.vstack([shared[:1], shared[:-1]]) if h == 113 else shared) + rng.normal(0, 0.01, (days, items))
        x = x + np.linspace(-2, 2, items)
        hourly = x[D] if kind != "wander" else rng.normal(0, 0.03, (len(D), items)).cumsum(0) + np.linspace(-2, 2, items)
        floor = np.exp(hourly + rng.normal(0, 0.004, (len(D), items)))
        units = (200 * (1 + 2.0 * (surge if kind == "supply" else 0 * surge)))[D] * np.exp(rng.normal(0, 0.05, (len(D), items)))
        out[h] = pd.DataFrame(dict(item_id=np.tile(np.arange(1, items + 1), len(D)), ts=np.repeat(hours.tz_convert("UTC").tz_localize(None), items), floor_gold=floor.ravel(),
                                   units_listed=units.ravel(), u5=units.ravel() * 0.2, u10=units.ravel() * 0.3, p15=floor.ravel() * 1.02, p30=floor.ravel() * 1.05,
                                   spike=False, blip=False, flag_wipe=False, flag_long_gap=False))
    return out


def lab(kind, **kw):
    panel, names = L.build_panel(world(kind, **kw), cfg=FAST)
    return panel, names, L.walk_forward(panel, names, FAST)


@unittest.skipUnless(HAVE, "scikit-learn is not installed")
class TestWhatItFinds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.noise, cls.supply, cls.lead = lab("noise"), lab("supply"), lab("lead")

    def test_noise_proves_nothing(self):
        panel, names, res = self.noise
        self.assertFalse(L.verdicts(res, FAST)["proven"].any())
        self.assertGreater(L.grade_price(res[1]).set_index("method").at["model", "vs_stay"], 0.97)

    def test_what_tonights_price_already_shows_is_not_a_forecast(self):
        # the first version called all of this proven on real data: it compared with the day's middle price and "bought" at it
        panel, names, res = lab("wander")
        self.assertFalse(L.verdicts(res, FAST)["proven"].any(), L.verdicts(res, FAST).to_string())
        g = L.grade_price(res[1]).set_index("method")
        self.assertGreater(g.at["middle", "vs_stay"], 1.1)                         # tonight's price is the better bar
        self.assertGreater(g.at["model", "vs_stay"], 0.97)

    def test_a_planted_supply_signal_is_found_and_named(self):
        panel, names, res = self.supply
        v = L.verdicts(res, FAST).set_index("question")
        self.assertTrue(v.at["price", "proven"])
        self.assertTrue(v.at["10% cheaper within", "proven"])
        g = L.grade_price(res[1]).set_index("method")
        self.assertLess(g.at["model", "vs_stay"], 0.75)
        self.assertGreater(g.at["pullback", "vs_stay"], 0.9)                       # the retail idea, blind to stock, cannot see it
        self.assertTrue(L.importance(panel, names, 1, FAST)["signal"].iloc[0].startswith(("units", "late_units")))

    def test_a_house_that_follows_the_others_is_found(self):
        r = self.lead[2][1]
        g = L.grade_price(r[r["house"] == 113]).set_index("method")
        self.assertLess(g.at["model", "vs_stay"], 0.6)
        self.assertGreater(L.grade_price(r[r["house"] == 110]).set_index("method").at["model", "vs_stay"], 0.9)

    def test_a_blank_or_constant_signal_is_left_out_not_fatal(self):
        # the first run on real data died here: a signal with no value in the whole training window
        t = pd.DataFrame({"x_a": [1.0, 2.0, np.nan], "x_blank": [np.nan] * 3, "x_same": [4.0, 4.0, np.nan]})
        self.assertEqual(L._usable(t, ["x_a", "x_blank", "x_same"]), ["x_a"])

    def test_luck_on_the_whole_market_is_not_proof(self):
        # every item rises on the same lucky days and the model "knew" the days but cannot tell items apart: skill, but not proven
        rng = np.random.default_rng(0)
        days = np.repeat(pd.date_range("2026-12-01", periods=21), 200)
        up = np.repeat(rng.random(21) < 0.5, 200)
        y = (rng.random(len(days)) < np.where(up, 0.6, 0.1)).astype(float)
        r = pd.DataFrame(dict(day=days, week=days - pd.to_timedelta((days - days[0]).days % 7, unit="D"), rise=y, b_rise=0.35, p_rise=np.where(up, 0.6, 0.1)))
        c = L.grade_chance(r, "rise")
        self.assertGreater(c["skill"], 0.15)
        self.assertLess(c["skill_picks"], L.LabCfg().skill_picks)

    def test_ranges_hold_about_as_often_as_they_say(self):
        for res in (self.noise[2], self.supply[2]):
            g = L.grade_ranges(res[1]).set_index(["who", "range"])
            self.assertAlmostEqual(g.at[("model", 80), "held"], 0.8, delta=0.06)
            self.assertAlmostEqual(g.at[("model", 50), "held"], 0.5, delta=0.08)

    def test_the_report_reads_through(self):
        t = L.report(*self.supply, FAST)
        self.assertIn("PROVEN", t)
        self.assertIn("stock", t)
        self.assertEqual(L.report(pd.DataFrame(), [], {}), "Not enough history to test anything yet.")


class TestHonesty(unittest.TestCase):
    def test_nothing_known_at_that_hour_changes_when_the_future_does(self):
        for anchor in (0, 6, 12, 18):
            with self.subTest(anchor=anchor):
                self.check_nothing_leaks(anchor)

    def check_nothing_leaks(self, anchor):
        cfg = replace(FAST, anchor=anchor)
        w = world(days=24, items=12)
        daily = pd.DataFrame([dict(house=h, item_id=i, day=f"{d:%Y-%m-%d}", sold_low_day=float(i), turnover_day=.1, active_share=.5, price_day=1.0, buy20=1.0)
                              for h in w for i in range(1, 13) for d in pd.date_range("2026-11-13", periods=24)])
        a, names = L.build_panel(w, daily, cfg=cfg)
        cut = pd.Timestamp("2026-11-30")
        cut_utc = (cut + pd.Timedelta(hours=anchor or 24)).tz_localize(L.TZ).tz_convert("UTC").tz_localize(None)
        for h in w:
            late = w[h]["ts"] >= cut_utc
            w[h].loc[late, ["floor_gold", "p15", "p30", "units_listed"]] *= 7.0
            w[h].loc[late, "blip"] = True
        unseen = cut if anchor in (0, 18) else cut - pd.Timedelta(days=1)          # the newest daily table stored by that hour is the day before's (or, until 2 PM, the one before that)
        daily.loc[daily["day"] >= f"{unseen:%Y-%m-%d}", ["sold_low_day", "buy20"]] = 999.0
        b, _ = L.build_panel(w, daily, cfg=cfg)
        cols = ["house", "item_id", "day", "price", "middle", "ema25", "trade"] + names
        pd.testing.assert_frame_equal(a.loc[a["day"] <= cut, cols].reset_index(drop=True), b.loc[b["day"] <= cut, cols].reset_index(drop=True))
        self.assertGreater((a["day"] <= cut).sum(), 100)

    def test_the_flags_that_look_ahead_are_not_used(self):
        w = world(days=16, items=6)
        a, _ = L.build_panel(w, cfg=FAST)
        for h in w:
            w[h]["spike"] = True
        pd.testing.assert_frame_equal(a, L.build_panel(w, cfg=FAST)[0])

    @unittest.skipUnless(HAVE, "scikit-learn is not installed")
    def test_models_only_learn_from_outcomes_known_before_the_block(self):
        cfg = L.LabCfg(horizons=(3,), trees=5, max_rows=5000, first_test=20, min_train=300)
        panel, names = L.build_panel(world(days=30, items=30), cfg=cfg)
        a = L.walk_forward(panel, names, cfg)[3]
        b0 = panel["day"].min() + pd.Timedelta(days=20)
        later = (panel["day"] + pd.Timedelta(days=3) >= b0) & panel["y3"].notna()
        panel.loc[later, ["y3", "ret3", "soon3", "later3"]] = 5.0
        panel.loc[later, ["drop3", "rise3"]] = 1.0
        b = L.walk_forward(panel, names, cfg)[3]
        f = ["f_pullback", "f_model", "lo80", "hi80", "p_drop", "b_rise"]
        block = lambda r: r.loc[r["week"] == r["week"].min(), f].reset_index(drop=True)
        self.assertGreater(len(block(a)), 100)
        pd.testing.assert_frame_equal(block(a), block(b))

    def test_outcomes(self):
        w = world(days=16, items=4, houses=(110,))
        h = w[110]
        ts = h["ts"].dt.tz_localize("UTC").dt.tz_convert(L.TZ)
        h[["floor_gold", "p15", "p30"]] = 1.0
        h.loc[(h["item_id"] == 1) & (ts.dt.day == 25) & (ts.dt.hour == 9), "floor_gold"] = 0.5                 # one lone cheap hour: nobody could count on catching it
        h.loc[(h["item_id"] == 2) & (ts.dt.day == 25) & ts.dt.hour.isin([9, 10]), "floor_gold"] = 0.5          # two hours
        h.loc[(h["item_id"] == 3) & (ts.dt.day >= 25), ["floor_gold", "p15"]] = 1.2
        p = L.build_panel(w, cuts={110: 0.05}, cfg=FAST)[0]
        r = p[p["day"] == pd.Timestamp("2026-11-24")].set_index("item_id")
        self.assertEqual(list(r["drop1"]), [0.0, 1.0, 0.0, 0.0])
        self.assertEqual(list(r["rise1"]), [0.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(r.at[3, "ret1"], 1.2 * 0.95 - 1)
        self.assertAlmostEqual(r.at[4, "ret1"], -0.05)
        self.assertAlmostEqual(r.at[3, "soon1"], -0.05)                             # hours later it already costs 1.2
        self.assertTrue(p.loc[p["day"] == p["day"].max(), "y1"].isna().all())

    def test_buying_costs_tonights_price_not_the_days_middle(self):
        w = world(days=16, items=2, houses=(110,))
        h = w[110]
        ts = h["ts"].dt.tz_localize("UTC").dt.tz_convert(L.TZ)
        h[["floor_gold", "p15", "p30"]] = 1.0
        h.loc[(ts.dt.day == 24) & (ts.dt.hour >= 20), ["floor_gold", "p15"]] = 1.5      # it jumps in the evening and stays there
        h.loc[ts.dt.day >= 25, ["floor_gold", "p15"]] = 1.5
        daily = pd.DataFrame([dict(house=110, item_id=i, day=f"{d:%Y-%m-%d}", sold_low_day=50.0, price_day=1.0, buy20=1.1) for i in (1, 2) for d in pd.date_range("2026-11-13", periods=16)])
        r = L.build_panel(w, daily, cuts={110: 0.05}, cfg=FAST)[0]
        r = r[r["day"] == pd.Timestamp("2026-11-24")].iloc[0]
        self.assertAlmostEqual(r["ret1"], 1.5 * 0.95 / (1.1 * 1.5) - 1)                 # not 1.5 x 0.95 / 1.1, a 30% gain nobody could have had
        self.assertAlmostEqual(r["y1"], 0.0)
        self.assertEqual(r["rise1"], 0.0)

    def test_waiting_is_graded_on_what_was_paid(self):
        r = pd.DataFrame(dict(day=pd.Timestamp("2026-12-01"), drop=[1.0, 0.0, 0.0, 1.0], y=[0.5, np.log(1.2), 0.0, -0.3], p_drop=[0.9, 0.8, 0.1, 0.2], b_drop=[0.1, 0.1, 0.9, 0.8]))
        g = L.grade_wait(r).set_index("who")
        self.assertEqual(list(g["cases"][:4]), [2, 2, 2, 0])
        self.assertEqual(g["cases"][4:].sum(), 4)                                                      # every case is in exactly one band of chances
        self.assertAlmostEqual(g.at["the model says wait", "average"], (np.sqrt(0.9 * 1.2) - 1) * 100)      # one got its 10% off, one ended up paying 20% more
        self.assertAlmostEqual(g.at["it says buy now", "cheaper"], 0.5)
        self.assertAlmostEqual(g.at["as many, by past rate", "average"], g.at["it says buy now", "average"])

    def test_empty(self):
        self.assertTrue(L.build_panel({})[0].empty)
        self.assertEqual(L.walk_forward(pd.DataFrame(), []), {})


@unittest.skipUnless(HAVE, "scikit-learn is not installed")
class TestTheJob(unittest.TestCase):
    def test_reads_the_stored_history_and_only_reports(self):
        import json
        import forever_forecast_lab as J
        from engine import forever as FV
        from engine import foreverdaily as FD
        from engine.loader import ObjectInfo, Store
        files = {FV.SOURCES_KEY: json.dumps({FV.source_name(h, True): {} for h in (110, 111, 113, 114)}).encode()}
        for h, d in world("supply", days=34, items=60).items():
            for day, g in d.groupby(d["ts"].dt.tz_localize("UTC").dt.tz_convert(L.TZ).dt.strftime("%Y-%m-%d")):
                buf = io.BytesIO()
                g.to_parquet(buf, index=False)
                files[FD.hourly_key(h, day)] = buf.getvalue()

        class Mem(Store):
            def list(self, prefix):
                return [ObjectInfo(k, len(v)) for k, v in files.items() if k.startswith(prefix)]

            def read_range(self, key, start, end):
                return files[key][start:end]
        before = dict(files)
        r = J.run(argparse.Namespace(houses="all", days=60, horizons="1", anchors="0,12"), Mem(), cfg=FAST)
        self.assertEqual(r["code"], 0)
        self.assertIn("REPORT ONLY", r["text"])
        self.assertEqual(r["text"].count("### 1 verdicts"), 2)
        self.assertEqual(files, before)

    def test_the_retail_history_is_read_into_the_same_shape(self):
        import forever_forecast_lab as J
        hl = world(houses=(110,), items=250)[110]
        groups = pd.DataFrame({"item_id": [1, 2], "group": ["Herb", "Ore"]})
        day = pd.to_datetime(hl["ts"]).dt.strftime("%Y-%m-%d")
        daily = pd.DataFrame({"item_id": [1, 2], "day": [day.iloc[0]] * 2, "sold_day": [50.0, 5.0], "units_day": [100.0, 0.0], "price_day": [1.0, 1.0]})

        def pq(t):
            b = io.BytesIO()
            t.to_parquet(b)
            return b.getvalue()
        files = {f"engine/hourly/h_{d}.parquet": pq(x) for d, x in hl.groupby(day)}
        files.update({"engine/item_daily.parquet": pq(daily), "engine/item_groups.parquet": pq(groups), "engine/other.parquet": b"never read"})

        class Mem:
            def list(self, prefix):
                from engine.loader import ObjectInfo
                return [ObjectInfo(k, len(v)) for k, v in files.items() if k.startswith(prefix)]

            def read_range(self, key, a, b):
                return files[key][a:b]
        h, d, g = J.read_retail(Mem(), 60)
        self.assertEqual(len(h), len(hl))
        self.assertEqual(d["sold_low_day"].tolist(), [50.0, 5.0])
        self.assertEqual(d["turnover_day"].iloc[0], 0.5)
        self.assertTrue(np.isnan(d["turnover_day"].iloc[1]))                    # nothing listed: no share, not a division by zero
        self.assertEqual(len(g), len(groups))
        self.assertEqual(pd.to_datetime(J.read_retail(Mem(), 10)[0]["ts"]).dt.normalize().nunique(), 10)
        r = J.run(argparse.Namespace(market="retail", houses="all", days=60, horizons="1", anchors="0"), Mem(), cfg=FAST)
        self.assertEqual(r["code"], 0)
        self.assertIn("RETAIL, one region-wide market", r["text"])
        self.assertIn("the app's hint", r["text"])
        self.assertIn("told to buy now", r["text"])

    def test_the_hint_holds_only_when_it_is_right_every_week(self):
        days = pd.date_range("2026-12-01", periods=14, freq="D")
        rows = [dict(day=d, week=days[0] if i < 7 else days[7], p_drop=p, drop=float(p > 0.8), y=y) for i, d in enumerate(days) for p, y in ((0.9, 0.0), (0.2, 0.2), (0.6, 0.0))]
        r = pd.DataFrame(rows)
        c = L.check_hint({3: r}).iloc[0]
        self.assertTrue(c["wait_holds"] and c["buy_holds"])
        self.assertAlmostEqual(c["wait"], -10.0)
        self.assertAlmostEqual(c["buy"], (np.exp(0.2) - 1) * 100)
        bad = r.copy()
        bad.loc[(bad["p_drop"] == 0.2) & (bad["week"] == days[7]), "y"] = -0.05      # in the second week waiting was cheaper after all: on average still dearer, but it does not hold
        c = L.check_hint({3: bad}).iloc[0]
        self.assertTrue(c["wait_holds"] and c["buy"] > 0 and not c["buy_holds"])
        self.assertFalse(L.check_hint({3: r[r["day"] < days[9]]}).iloc[0]["wait_holds"])             # 9 days prove nothing

    def test_the_job_cannot_store_anything(self):
        with open(os.path.join(_root, "tools", "forever_forecast_lab.py"), encoding="utf-8") as f:
            src = f.read()
        for word in ("hf_commit", "create_commit", "upload", "delete"):
            self.assertNotIn(word, src)
        with open(os.path.join(_root, "tools", "forever_forecast_lab.yml"), "rb") as a, open(os.path.join(_root, ".github", "workflows", "forever_forecast_lab.yml"), "rb") as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main()
