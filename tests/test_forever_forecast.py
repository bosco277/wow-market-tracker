"""engine/foreverforecast.py and tools/forever_forecast.py (v0.7.77): what the app is shown is what the lab grades, made from data up to the forecast hour only."""
import argparse
import io
import json
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools"), os.path.join(_root, "tests")]
try:
    import sklearn  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False
from engine import daily as D  # noqa: E402
from engine import forecastlab as L  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import foreverforecast as FC  # noqa: E402
from engine.loader import ObjectInfo, Store  # noqa: E402
from engine.schema import Snapshot  # noqa: E402
import test_forecastlab as TL  # noqa: E402

CFG = L.LabCfg(horizons=(1, 3), trees=30, max_rows=10_000, min_train=800)


class TestHours(unittest.TestCase):
    def test_the_newest_of_the_four_hours(self):
        for now, at, hour, day in (("2027-01-01 05:03", "2027-01-01 05:00", 0, "2026-12-31"), ("2027-01-01 10:59", "2027-01-01 05:00", 0, "2026-12-31"),
                                   ("2027-01-01 11:01", "2027-01-01 11:00", 6, "2027-01-01"), ("2027-01-02 04:30", "2027-01-01 23:00", 18, "2027-01-01"),
                                   ("2027-07-01 05:00", "2027-07-01 04:00", 0, "2027-06-30")):                                                                # summer time
            got, h = FC.last_anchor(pd.Timestamp(now))
            self.assertEqual((got, h, FC.label_day(got, h)), (pd.Timestamp(at), hour, pd.Timestamp(day)), now)

    def test_the_day_names_match_the_labs(self):
        ts = pd.date_range("2026-12-01", periods=24 * 20, freq="h")
        hl = pd.DataFrame(dict(item_id=1, ts=ts, floor_gold=1.0, units_listed=5.0, p15=1.0, p30=1.0, u5=1.0, u10=1.0))
        for now in ("2026-12-15 05:10", "2026-12-15 11:10", "2026-12-15 17:10", "2026-12-15 23:10"):
            at, h = FC.last_anchor(pd.Timestamp(now))
            g = L.house_grid(hl[hl["ts"] < at], anchor=h)
            self.assertEqual(g["days"][-1], FC.label_day(at, h), now)
            self.assertTrue(np.isfinite(g["now"][-1]).all())


class TestFreshHours(unittest.TestCase):
    def test_same_numbers_as_the_stored_history(self):
        rng = np.random.default_rng(1)
        snaps = []
        for k in range(6):
            n = 60
            book = pd.DataFrame(dict(auction_id=np.arange(n) + 1000 * k, item_id=rng.integers(1, 5, n), unit_price=rng.integers(100, 9000, n).astype(float), quantity=rng.integers(1, 20, n),
                                     time_left="LONG", variant_key=""))
            snaps.append(Snapshot(ts=pd.Timestamp("2026-12-20 10:16") + pd.Timedelta(hours=k), source="h110", kind="commodity", book=book, meta={"house": 110}))
        ids = {1, 2, 3, 4}
        want = D.hourly_long(D.build_hourly(snaps, FV._no_intervals(), ids), snaps, ids)
        got = FC.fresh_hourly(snaps)
        pd.testing.assert_frame_equal(got, want[got.columns.tolist()], check_dtype=False)
        self.assertTrue(FC.fresh_hourly([]).empty)

    def test_join_keeps_stored_rows_and_drops_what_came_after_the_forecast_hour(self):
        ts = pd.date_range("2026-12-20", periods=5, freq="h")
        a = pd.DataFrame(dict(item_id=1, ts=ts[:3], floor_gold=1.0))
        b = pd.DataFrame(dict(item_id=1, ts=ts[2:], floor_gold=2.0))
        j = FC.join_hourly(a, b, ts[4])
        self.assertEqual(j["floor_gold"].tolist(), [1.0, 1.0, 1.0, 2.0])


@unittest.skipUnless(HAVE, "scikit-learn is not installed")
class TestForecasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = TL.world("supply", days=40, items=40)
        cls.at = pd.Timestamp("2026-12-20 05:00")
        cls.day = pd.Timestamp("2026-12-19")
        cls.full, cls.names = L.build_panel(cls.world, cfg=CFG)
        cut = {h: d[d["ts"] < cls.at] for h, d in cls.world.items()}
        cls.panel, _ = L.build_panel(cut, cfg=CFG)
        cls.fc = FC.make(cls.panel, cls.names, cls.day, CFG)

    def test_it_is_the_labs_forecast(self):
        r = L.fit_block(self.full, self.full[self.full["day"] == self.day], self.names, 1, self.day + pd.Timedelta(days=1), CFG)
        got = self.fc[self.fc["horizon"] == 1].reset_index(drop=True)
        for c in ("f_model", "lo80", "hi80", "p_drop", "p_rise"):
            np.testing.assert_allclose(got[c], r[c].to_numpy(), err_msg=c)                      # the lab had the whole future in its panel, the job had none of it

    def test_the_apps_table(self):
        t = FC.now_table(self.fc, 110, self.at)
        self.assertEqual(list(t.columns), FC.NOW_COLUMNS)
        self.assertEqual(len(t), 40 * 2)
        self.assertTrue((t["lo80"] <= t["lo50"] + 1e-9).mean() > 0.9)
        self.assertTrue(((t["lo50"] <= t["guess"]) & (t["guess"] <= t["hi50"])).all())
        self.assertTrue(t["p_cheaper"].between(0, 1).all())

    def test_the_record_is_never_rewritten_and_fills_in_when_the_days_are_over(self):
        new = FC.ledger_rows(self.fc, 110, self.day, self.at)
        led = FC.update_ledger(None, new, self.panel, 110)
        self.assertEqual(len(led), 40 * 2 * 2)
        self.assertTrue(led["actual"].isna().all())
        later, _ = L.build_panel({h: d[d["ts"] < self.at + pd.Timedelta(days=2)] for h, d in self.world.items()}, cfg=CFG)
        led2 = FC.update_ledger(led, new.assign(guess=999.0), later, 110)
        self.assertEqual(len(led2), len(led))
        self.assertTrue((led2["guess"] < 999).all())
        one = led2[led2["horizon"] == 1]
        self.assertTrue(one["actual"].notna().all() and one["cheaper"].notna().all())
        self.assertTrue(led2.loc[led2["horizon"] == 3, "actual"].isna().all())
        p = later[(later["house"] == 110) & (later["item_id"] == 7) & (later["day"] == self.day + pd.Timedelta(days=1))].iloc[0]
        self.assertAlmostEqual(one.loc[one["item_id"] == 7, "actual"].iloc[0], np.exp(p["middle"]))
        g = FC.grade_live(led2)
        self.assertEqual(g["horizon"].tolist(), [1])
        self.assertLess(g["vs_stay"].iloc[0], 0.9)                                              # the planted signal

    def test_the_app_says_wait_at_the_line_the_lab_graded(self):
        import lib
        self.assertEqual((lib.WAIT_AT, lib.BUY_BELOW), (L.LabCfg().wait_at, L.LabCfg().buy_below))
        v = lib.now_view(lib.clean_now(FC.now_table(self.fc, 110, self.at)), {7: "Thing"}, 1)
        self.assertEqual((v["If you need it"] == "wait for 10% off").tolist(), (v["Chance 10% cheaper (%)"] >= 80).tolist())
        self.assertEqual((v["If you need it"] == "buy now").tolist(), (v["Chance 10% cheaper (%)"] < 50).tolist())
        self.assertIn("Thing", set(v["Item"]))

    def test_the_app_can_read_the_record(self):
        import lib
        led = lib.clean_ledger(FC.update_ledger(None, FC.ledger_rows(self.fc, 110, self.day, self.at), self.panel, 110))
        self.assertEqual(lib.ledger_counts(led)["waiting"], 160)
        self.assertIn("model", lib.item_methods(led, 7))


@unittest.skipUnless(HAVE, "scikit-learn is not installed")
class TestTheJob(unittest.TestCase):
    def setUp(self):
        w = TL.world("supply", days=34, items=30)
        self.files = {FV.SOURCES_KEY: json.dumps({FV.source_name(h, True): {} for h in w}).encode()}
        for h, d in w.items():
            for day, g in d.groupby(d["ts"].dt.tz_localize("UTC").dt.tz_convert(L.TZ).dt.strftime("%Y-%m-%d")):
                buf = io.BytesIO()
                g.to_parquet(buf, index=False)
                self.files[FD.hourly_key(h, day)] = buf.getvalue()
        files = self.files

        class Mem(Store):
            name = "mem"

            def list(self, prefix):
                return [ObjectInfo(k, len(v)) for k, v in files.items() if k.startswith(prefix)]

            def read_range(self, key, start, end):
                return files[key][start:end]
        self.store = Mem()
        self.now = pd.Timestamp("2026-12-17 05:02", tz="UTC").to_pydatetime()                   # the last stored hour is 11 PM on Dec 16
        self.cfg = L.LabCfg(horizons=(1, 3), trees=10, max_rows=5_000, min_train=500)

    def go(self, now=None, **kw):
        sent = []
        with mock.patch("builtins.print"):
            import forever_forecast as J
            r = J.run(argparse.Namespace(houses="all", days=60, **kw), self.store, now=now or self.now, cfg=self.cfg, commit=lambda f, m: sent.append((f, m)))
        return r, sent

    def test_report_only_by_default(self):
        r, sent = self.go()
        self.assertEqual((r["code"], sent), (0, []), r["text"])
        self.assertIn("REPORT ONLY", r["text"])

    def test_a_midnight_run_stores_the_forecast_and_the_record_in_one_commit(self):
        r, sent = self.go(save=True)
        self.assertEqual(len(sent), 1)
        self.assertEqual(sorted(sent[0][0]), sorted(f"engine/h{h}/{n}.parquet" for h in (110, 111, 113, 114) for n in ("forecast_ledger", "forecast_now")))
        self.assertIn("The record starts now", r["text"])

    def test_a_record_that_cannot_be_read_is_never_overwritten(self):
        self.files["engine/h110/forecast_ledger.parquet"] = b"damaged"
        r, sent = self.go(save=True)
        self.assertEqual(r["code"], 1)                                                          # the run fails, so the failure alert opens
        self.assertNotIn("engine/h110/forecast_ledger.parquet", sent[0][0])
        self.assertIn("engine/h110/forecast_now.parquet", sent[0][0])
        self.assertIn("engine/h111/forecast_ledger.parquet", sent[0][0])

    def test_a_second_midnight_adds_to_the_record(self):
        first = self.go(now=pd.Timestamp("2026-12-16 05:02", tz="UTC").to_pydatetime(), save=True)[1][0][0]
        self.files.update(first)
        second = self.go(save=True)[1][0][0]
        led = pd.read_parquet(io.BytesIO(second["engine/h110/forecast_ledger.parquet"]))
        self.assertEqual(sorted(led["made_day"].unique()), ["2026-12-15", "2026-12-16"])
        done = led[(led["made_day"] == "2026-12-15") & (led["horizon"] == 1)]
        self.assertTrue(len(done) and done["actual"].notna().all())

    def test_old_data_makes_no_forecast(self):
        with mock.patch.object(FV, "load_house", side_effect=lambda *a, **k: FV.HouseData(a[1], commodity=mock.Mock(snapshots=[]))):
            r, sent = self.go(now=pd.Timestamp("2026-12-17 23:10", tz="UTC").to_pydatetime(), save=True)
        self.assertEqual((r["code"], sent), (1, []))
        self.assertIn("TOO OLD", r["text"])

    def test_the_workflow(self):
        import yaml
        with open(os.path.join(_root, "tools", "forever_forecast.yml"), "rb") as a, open(os.path.join(_root, ".github", "workflows", "forever_forecast.yml"), "rb") as b:
            t = a.read()
            self.assertEqual(t, b.read())
        d = yaml.safe_load(t)
        on = d.get("on") or d.get(True)
        self.assertEqual(list(on), ["workflow_dispatch"])
        self.assertEqual(on["workflow_dispatch"]["inputs"]["save"]["default"], "no")
        self.assertNotIn("BLIZZARD", t.decode())


if __name__ == "__main__":
    unittest.main()
