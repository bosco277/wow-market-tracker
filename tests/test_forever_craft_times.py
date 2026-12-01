"""v0.7.66: craft times and cooldowns from Forever's client tables (engine/forevercraft.py, tools/forever_craft_times.py). Made-up client tables:

  spell 2657 creates Copper Bar (2840); the recipe id is 2657 itself                         -> 'recipe id', cast 5 s
  spell 2659 is the only spell creating Bronze Bar (2841), makes 2                           -> 'only spell'
  spells 3929 and 9999 create Coarse Blasting Powder (4364); only 3929 has the recipe's reagents -> 'reagents', cast 3 s
  spells 18560 'Mooncloth' and 18561 'Mooncloth Test' both create Mooncloth with the same reagents -> 'name', cooldown 4 days
  item 5555: no spell makes it                                                               -> unmatched
  item 6666: two spells, same reagents, same name                                            -> unmatched (never guessed)
"""
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from engine import forevercraft as FC  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import LocalStore  # noqa: E402
import forever_craft_times as FCT  # noqa: E402

BUILD = "1.60.1.71139"


def recipes():
    r = pd.DataFrame({"recipe_id": [2657, 100, 101, 102, 103, 104], "recipe": ["Smelt Copper", "Smelt Bronze", "Coarse Blasting Powder", "Mooncloth", "Mystery", "Thing"],
                      "profession": ["Mining", "Mining", "Engineering", "Tailoring", "Tailoring", "Engineering"],
                      "crafted_item_id": [2840, 2841, 4364, 14342, 5555, 6666], "crafted_item": ["Copper Bar", "Bronze Bar", "Coarse Blasting Powder", "Mooncloth", "M", "T"],
                      "crafted_qty_min": [1, 2, 1, 1, 1, 1], "crafted_qty_max": [1, 2, 1, 1, 1, 1]})
    g = pd.DataFrame({"recipe_id": [2657, 100, 100, 101, 102, 103, 104], "reagent_item_id": [2770, 2840, 3576, 2835, 14047, 1, 2],
                      "reagent": ["Copper Ore", "Copper Bar", "Tin Bar", "Rough Stone", "Felcloth", "x", "y"], "quantity": [1, 1, 1, 1, 2, 1, 1]})
    return r, g


def client(reagent_style="_"):
    def rc(i):
        return f"Reagent{reagent_style}{i}" + ("]" if reagent_style == "[" else "")

    def rn(i):
        return f"ReagentCount{reagent_style}{i}" + ("]" if reagent_style == "[" else "")
    eff = pd.DataFrame({"ID": range(1, 10), "EffectIndex": 0, "Effect": [24, 24, 24, 24, 24, 24, 24, 24, 6],
                        "EffectBasePoints": [1, 2, 1, 1, 1, 1, 1, 1, 0], "EffectItemType": [2840, 2841, 4364, 4364, 14342, 14342, 6666, 6666, 0],
                        "SpellID": [2657, 2659, 3929, 9999, 18560, 18561, 7001, 7002, 5]})
    sr = {"ID": [1, 2, 3, 4, 5, 6, 7], "SpellID": [2659, 3929, 9999, 18560, 18561, 7001, 7002]}
    for i in range(8):
        sr[rc(i)] = [0] * 7
        sr[rn(i)] = [0] * 7
    sr[rc(0)] = [2840, 2835, 2836, 14047, 14047, 2, 2]
    sr[rn(0)] = [1, 1, 2, 2, 2, 1, 1]
    sr[rc(1)] = [3576, 0, 0, 0, 0, 0, 0]
    sr[rn(1)] = [1, 0, 0, 0, 0, 0, 0]
    names = pd.DataFrame({"ID": [2657, 2659, 3929, 9999, 18560, 18561, 7001, 7002], "Name_lang": ["Smelt Copper", "Smelt Bronze", "Coarse Blasting Powder",
                                                                                            "Old Powder", "Mooncloth", "Mooncloth Test", "Thing", "Thing"]})
    misc = pd.DataFrame({"ID": range(1, 7), "CastingTimeIndex": [14, 14, 16, 16, 16, 1], "SpellID": [2657, 2659, 3929, 9999, 18560, 7001]})
    casts = pd.DataFrame({"ID": [1, 14, 16], "Base": [0, 5000, 3000], "Minimum": [0, 5000, 3000]})
    cds = pd.DataFrame({"ID": [1], "DifficultyID": [0], "CategoryRecoveryTime": [345600000], "RecoveryTime": [0], "SpellID": [18560]})
    return {"SpellEffect": eff, "SpellReagents": pd.DataFrame(sr), "SpellName": names, "SpellMisc": misc, "SpellCastTimes": casts, "SpellCooldowns": cds}


def csv(df):
    return df.to_csv(index=False).encode()


BUILDS = {"wow_cn_beta": [{"version": "1.60.1.70753"}, {"version": BUILD}], "wow_classic_era": [{"version": "1.15.9.69722"}], "wow": [{"version": "12.1.5.69952"}]}


class TestBuilds(unittest.TestCase):
    def test_only_forever_builds_are_found_and_the_newest_is_picked(self):
        f = FC.find_builds(BUILDS)
        self.assertEqual(f, {"wow_cn_beta": ["1.60.1.70753", BUILD]})
        self.assertEqual(FC.newest_build(f), BUILD)
        self.assertIsNone(FC.newest_build(FC.find_builds({"wow_classic_era": ["1.15.9.69722"]})))

    def test_the_live_forever_product_wins_over_a_newer_beta(self):
        f = FC.find_builds({"wowf": [{"version": "1.60.1.71139"}], "wow_classic_beta": [{"version": "1.60.2.71500"}]})
        self.assertEqual(FC.newest_build(f), "1.60.1.71139")

    def test_the_url(self):
        self.assertEqual(FC.db2_url("SpellCastTimes", BUILD), f"https://wago.tools/db2/SpellCastTimes/csv?build={BUILD}")


class TestMatching(unittest.TestCase):
    def table(self, style="_"):
        r, g = recipes()
        return FC.craft_times(r, g, client(style), BUILD).set_index("recipe_id")

    def test_each_way_of_matching(self):
        t = self.table()
        self.assertEqual(t.at[2657, "match"], "recipe id")
        self.assertEqual(t.at[100, "match"], "only spell")
        self.assertEqual((t.at[101, "match"], int(t.at[101, "spell_id"])), ("reagents", 3929))
        self.assertEqual((t.at[102, "match"], int(t.at[102, "spell_id"])), ("name", 18560))
        self.assertTrue(pd.isna(t.at[103, "spell_id"]) and t.at[103, "match"].startswith("unmatched: no spell"))
        self.assertTrue(pd.isna(t.at[104, "spell_id"]) and "2 spells" in t.at[104, "match"])

    def test_cast_times_cooldowns_and_counts(self):
        t = self.table()
        self.assertEqual(t.at[2657, "cast_s"], 5.0)
        self.assertEqual(t.at[101, "cast_s"], 3.0)
        self.assertEqual(t.at[102, "cooldown_s"], 4 * 86400)
        self.assertEqual(t.at[2657, "cooldown_s"], 0.0)
        self.assertEqual(t.at[100, "makes_client"], 2)
        self.assertTrue(np.isnan(t.at[103, "cast_s"]))
        self.assertEqual(set(t.reset_index().columns), set(FC.COLUMNS))

    def test_reagent_columns_in_either_spelling(self):
        self.assertEqual(int(self.table("[").at[101, "spell_id"]), 3929)

    def test_a_missing_column_is_a_clear_error(self):
        r, g = recipes()
        c = client()
        c["SpellMisc"] = c["SpellMisc"].drop(columns=["CastingTimeIndex"])
        with self.assertRaisesRegex(ValueError, "SpellMisc: no column CastingTimeIndex"):
            FC.craft_times(r, g, c, BUILD)

    def test_the_report(self):
        r, g = recipes()
        t = FC.craft_times(r, g, client(), BUILD)
        text = "\n".join(FC.report(t, r, {k: len(v) for k, v in client().items()}, BUILD, FC.find_builds(BUILDS), ["Smelt Copper", "Mystery"]))
        self.assertIn("matched to a spell: 4 (67%)", text)
        self.assertIn("Mooncloth", text)
        self.assertIn("cooldown 4 d", text)
        self.assertIn("Check, how many items one craft makes: client = recipe data on 100%", text)
        self.assertIn("Unmatched (2", text)
        self.assertIn("Smelt Copper", text)


class TestJob(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        r, g = recipes()
        for key, df in ((T.KEYS["recipes"], r), (T.KEYS["reagents"], g)):
            path = os.path.join(self.tmp.name, key)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as fh:
                fh.write(T.to_csv_gz(T.tidy(df, "recipes" if "recipes" in key else "reagents")))
        self.store = LocalStore(self.tmp.name)
        self.urls, self.commits = [], []

    def tearDown(self):
        self.tmp.cleanup()

    def get(self, builds=BUILDS, fail=None):
        tables = client()

        def g(url):
            self.urls.append(url)
            if url == FCT.BUILDS_URL:
                return json.dumps(builds).encode()
            name = url.split("/db2/")[1].split("/")[0]
            if name == fail:
                raise RuntimeError("HTTP 404")
            return csv(tables[name])
        return g

    def go(self, build="", save=False, **kw):
        return FCT.run(SimpleNamespace(build=build, save=save), self.store, get=self.get(**kw), commit=lambda f, m: self.commits.append((f, m)),
                       now=datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc), sleep=lambda s: None)

    def test_report_only_stores_nothing(self):
        r = self.go()
        self.assertEqual(r["code"], 0)
        self.assertEqual(self.commits, [])
        self.assertIn(f"Build used: {BUILD}", r["text"])
        self.assertIn("Report only", r["text"])
        self.assertTrue(all(BUILD in u for u in self.urls if "/db2/" in u))

    def test_save_stores_the_table_and_meta_in_one_commit(self):
        r = self.go(save=True)
        self.assertEqual(len(self.commits), 1)
        files, msg = self.commits[0]
        self.assertEqual(set(files), {FC.KEY, FC.META_KEY})
        t = pd.read_csv(io.BytesIO(files[FC.KEY]), compression="gzip")
        self.assertEqual(int(t["spell_id"].notna().sum()), 4)
        self.assertEqual(json.loads(files[FC.META_KEY])["build"], BUILD)
        self.assertIn("4 of 6 recipes matched", msg)

    def test_no_forever_build_stops_without_downloading_or_using_classic(self):
        r = self.go(builds={"wow_classic_era": [{"version": "1.15.9.69722"}]})
        self.assertEqual(r["code"], 1)
        self.assertIn("No Forever client build", r["text"])
        self.assertFalse(any("/db2/" in u for u in self.urls))

    def test_a_classic_build_typed_in_is_refused(self):
        r = self.go(build="1.15.9.69722")
        self.assertEqual(r["code"], 1)
        self.assertIn("not a Forever build", r["text"])
        self.assertFalse(any("/db2/" in u for u in self.urls))

    def test_a_given_forever_build_is_used(self):
        self.go(build="1.60.1.70753")
        self.assertTrue(all("1.60.1.70753" in u for u in self.urls if "/db2/" in u))

    def test_a_failed_download_stops_and_stores_nothing(self):
        r = self.go(save=True, fail="SpellCooldowns")
        self.assertEqual(r["code"], 1)
        self.assertIn("Could not download SpellCooldowns", r["text"])
        self.assertEqual(self.commits, [])

    def test_the_workflow_copy_matches(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(root, ".github/workflows/forever_craft_times.yml")) as a, open(os.path.join(root, "tools/forever_craft_times.yml")) as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main()
