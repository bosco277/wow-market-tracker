"""The app driven through Streamlit's own test runner: the Watch list (v0.7.73: an item taken off the list stays off, whatever is clicked next) and the tabs (v0.7.89: only the open one is worked out, and
what was set on a closed one is kept). Skipped where Streamlit is missing."""
import json
import os
import sys
import tempfile
import unittest

import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tests")]
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "Streamlit is not installed")
class TestWatchListInTheRealApp(unittest.TestCase):
    def setUp(self):
        from test_app_smoke import HOUSES_JSON, craft_data
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = craft_data()
        with open(os.path.join(tmp.name, "houses.json"), "w", encoding="utf-8") as fh:
            json.dump(HOUSES_JSON, fh)
        for key, blob in d["_files"].items():
            os.makedirs(os.path.dirname(os.path.join(tmp.name, key)), exist_ok=True)
            with open(os.path.join(tmp.name, key), "wb") as fh:
                fh.write(blob)
        os.makedirs(os.path.join(tmp.name, "h110"), exist_ok=True)
        for name, t in list(d.items()) + list(d["h110"].items()):
            if isinstance(t, pd.DataFrame):
                t.to_parquet(os.path.join(tmp.name, "h110", name + ".parquet"))
        os.environ["DERIVED_DIR"] = tmp.name
        self.addCleanup(os.environ.pop, "DERIVED_DIR", None)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(_root)
        self.at = AppTest.from_file(os.path.join(_root, "app.py"), default_timeout=120)
        self.at.query_params["house"] = "110"

    def widget(self, kind, key):
        return next((w for w in getattr(self.at, kind) if w.key == key), None)

    def go(self, tab):
        self.at.query_params["tab"] = tab                                                     # the page address holds the open tab, and this runner sends the address again with every run
        self.at.session_state["tab"] = tab
        self.at.run()
        self.assertEqual([e.value for e in self.at.exception], [], tab)

    def heads(self):
        return [set(d.value.columns) for d in self.at.dataframe]

    def test_only_the_open_tab_is_worked_out(self):
        self.at.run()
        if "_open_tab" not in self.at.session_state:
            self.skipTest("this Streamlit draws every tab")
        self.assertEqual(self.at.session_state["_open_tab"], "Right now")                       # the first tab
        self.assertIsNone(self.widget("multiselect", "craft_mine"))
        for tab, key in (("Market", ("selectbox", "find_item")), ("Crafting", ("multiselect", "craft_mine")), ("Disenchant", ("checkbox", "de_salv")), ("Watch list", ("selectbox", "watch_add_110")),
                         ("Buy targets", None), ("Flips", None), ("House flips", None), ("Forecasts", None), ("Confidence", None), ("Right now", None)):
            self.go(tab)
            self.assertEqual(self.at.session_state["_open_tab"], tab)
            if key:
                self.assertIsNotNone(self.widget(*key), tab)
            for other in (("multiselect", "craft_mine"), ("checkbox", "de_salv"), ("selectbox", "find_item")):
                if other != key:
                    self.assertIsNone(self.widget(*other), (tab, other))

    def test_settings_of_a_closed_tab_are_kept_and_used(self):
        self.go("Crafting")
        self.widget("multiselect", "craft_mine").set_value(["Mining"]).run()
        self.widget("checkbox", "craft_hide_losers").set_value(True).run()
        self.go("Disenchant")
        self.widget("checkbox", "de_salv").set_value(True).run()
        self.go("Market")
        self.go("Right now")
        said = " ".join(c.value for c in self.at.caption)
        self.assertNotIn("No Arcane Salvager is counted", said)
        self.assertNotIn("All professions", said)
        self.go("Crafting")
        self.assertEqual(self.widget("multiselect", "craft_mine").value, ["Mining"])
        self.assertTrue(self.widget("checkbox", "craft_hide_losers").value)
        self.assertEqual(self.at.query_params.get("prof"), "Mining" if isinstance(self.at.query_params.get("prof"), str) else ["Mining"])
        self.widget("multiselect", "craft_mine").set_value([]).run()                               # and it can still be changed after coming back
        self.at.run()
        self.assertEqual(self.widget("multiselect", "craft_mine").value, [])
        self.go("Disenchant")
        self.assertTrue(self.widget("checkbox", "de_salv").value)

    def test_an_item_taken_off_the_list_stays_off(self):
        self.go("Watch list")
        self.assertEqual([e.value for e in self.at.exception], [])
        add = self.widget("selectbox", "watch_add_110")
        add.set_value(next(o for o in add.options if o.startswith("Ore ("))).run()
        self.assertEqual(self.at.query_params.get("wi"), "110:1")
        stop = self.widget("multiselect", "watch_drop_items_110")
        stop.set_value(["Ore"]).run()
        self.assertFalse(self.at.query_params.get("wi"))
        stop = self.widget("multiselect", "watch_drop_items_110")
        if stop is not None:                                   # v0.7.72 kept the pick, and emptying it put the item back
            stop.set_value([]).run()
        self.at.run()
        self.assertFalse(self.at.query_params.get("wi"))
        self.assertEqual([e.value for e in self.at.exception], [])


if __name__ == "__main__":
    unittest.main()
