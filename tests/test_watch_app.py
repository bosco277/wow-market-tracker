"""The Watch list driven through Streamlit's own test runner (v0.7.73): an item taken off the list stays off, whatever is clicked next. Skipped where Streamlit is missing."""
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
        self.at.run()

    def widget(self, kind, key):
        return next((w for w in getattr(self.at, kind) if w.key == key), None)

    def test_an_item_taken_off_the_list_stays_off(self):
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
