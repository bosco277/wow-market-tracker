"""Runs frontend/app.py against stand-ins for Streamlit and Plotly (neither is installed where the tests run), with
small made-up tables. It cannot judge how the page looks; it catches typos, wrong column names and crashes on empty or old tables."""
import ast
import os
import re
import runpy
import json
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_app_dir = os.path.join(_root, "frontend") if os.path.exists(os.path.join(_root, "frontend", "app.py")) else _root


class Any:
    """Accepts any call, attribute, context manager or iteration."""
    calls = []

    def __init__(self, name="x"):
        self._name = name

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return Any(f"{self._name}.{k}")

    def __call__(self, *a, **k):
        Any.calls.append((self._name, a, k))
        return Any(self._name + "()")

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter([Any(), Any(), Any(), Any()])


class Col(Any):
    """A column or tab: anything called on it is done by the page itself, as in Streamlit."""
    def __init__(self, st):
        self._st = st

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return getattr(self._st, k)


def fake_streamlit(selected_row=0, found=None, version="1.51.0", only_for=None, clicks=None):  # only_for: a column name; only tables that have it get the clicked row. clicks: {widget key: new value} the viewer just set, which also calls the widget's on_change
    st = types.ModuleType("streamlit")
    st.__version__ = version
    st.set_page_config = lambda **k: None
    st.cache_data = lambda *a, **k: (lambda f: f)
    st.secrets = {}
    st.session_state = {}
    st.query_params = {}
    st.columns = lambda spec, **k: [Col(st) for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs = lambda names: [Col(st) for _ in names]

    def click(key, k):
        if key in (clicks or {}):
            st.session_state[key] = clicks[key]
            k["on_change"]()

    def selectbox(label, options, index=0, key=None, **k):
        click(key, k)
        return found if key == "find_item" else (options[index] if index is not None and len(options) else None)
    st.selectbox = selectbox
    st.radio = lambda label, options, index=0, **k: options[index]
    st.slider = lambda label, lo, hi, value=None, *a, **k: value
    st.text_input = lambda *a, **k: k.get("value", "") or ""

    def multiselect(label, options, default=None, key=None, **k):
        click(key, k)
        return st.session_state.get(key, default or [])
    st.multiselect = multiselect
    def checkbox(*a, **k):                                 # v0.7.72: like Streamlit, the widget's saved value, else its default (it was always False)
        click(k.get("key"), k)
        default = k.get("value", a[1] if len(a) > 1 else False)
        return st.session_state.get(k.get("key"), default) if k.get("key") else default
    st.checkbox = checkbox
    def number_input(label, *a, **k):                      # the given default value, like Streamlit's first run (None = an empty box)
        if "value" in k:
            return k["value"]
        return a[2] if len(a) > 2 else (a[0] if a and "min_value" not in k and len(a) == 1 else 0.0)
    st.number_input = number_input
    ev = types.SimpleNamespace(selection=types.SimpleNamespace(rows=[selected_row] if selected_row is not None else []))
    seen = []

    nothing = types.SimpleNamespace(selection=types.SimpleNamespace(rows=[]))

    def dataframe(df, **k):
        if type(df).__name__ == "Styler":          # v0.7.65: gold shown as text through a Styler; record the numbers underneath and the styler
            k = dict(k, styler=df)
            df = df.data
        seen.append((df, k))
        return ev if only_for is None or only_for in df.columns else nothing
    st.dataframe = dataframe
    st.seen = seen
    st.column_config = Any("column_config")
    for name in ("title", "caption", "error", "warning", "info", "success", "write", "markdown", "subheader", "metric", "table", "plotly_chart",
                 "divider", "expander", "container", "code", "download_button"):
        setattr(st, name, Any(name))
    st.stop = lambda: sys.exit()                           # like Streamlit: nothing after it runs
    return st


def tables():
    n = 30
    ts = pd.date_range("2026-10-28 00:00", periods=n * 6, freq="h")
    items = pd.DataFrame({
        "item_id": [1, 2, 3], "name": ["Iceweb Spider Silk", "Saronite Ore", ""], "watched": [False, False, False],
        "floor_gold": [1.0, 20.0, 0.5], "daily_low": [900, 5, 100], "daily_est": [1000, 10, 150], "daily_high": [1100, 40, 200],
        "confidence": ["High", "Low", "Medium"], "confidence_reason": ["a", "b", "c"], "now_percentile": [0.5, 0.95, 0.05],
        "band_p10": [0.8, 15.0, 0.4], "band_p90": [1.2, 25.0, 0.7], "wall_est_gold": [1.1, 22.0, 0.6], "wall_low_gold": [1.0, 20.0, 0.5],
        "wall_high_gold": [1.2, 24.0, 0.7], "engine_version": "0.7.6"})
    rng = np.random.default_rng(1)
    hourly = pd.concat([pd.DataFrame({
        "item_id": i, "ts": ts, "floor_gold": 10 * i + rng.normal(0, 0.1, len(ts)), "units_listed": rng.integers(900, 1100, len(ts)),
        "sold_low": 0.5, "sold_est": 1.0, "sold_high": 2.0, "spike": False, "blip": False}) for i in (1, 2, 3)], ignore_index=True)
    shelves = pd.DataFrame({
        "item_id": [1, 2], "name": ["Iceweb Spider Silk", "Saronite Ore"], "verdict": ["candidate", "weak"], "units": [10, 20],
        "avg_price_gold": [1.0, 2.0], "breakeven_gold": [1.05, 2.1], "target_gold": [1.5, 3.0], "net_margin": [0.3, 0.4],
        "net_margin_stress": [0.2, 0.3], "profit_gold": [4.0, 9.0], "profit_stress_gold": [2.0, 5.0], "cost_gold": [10.0, 40.0],
        "sell_hours_low": [3.0, np.inf], "sell_hours_est": [2.0, 4.0], "sell_hours_high": [1.0, 3.0], "confidence": ["Medium"] * 2,
        "daily_low": [1, 2], "daily_est": [3, 4], "daily_high": [5, 6], "engine_version": "0.7.6",
        **{c: ["pass", "warn"] for c in ("test_price", "test_speed", "test_size", "test_margin", "test_regime", "test_book")},
        "long_median_gold": [1.2, 2.5], "long_p10_gold": [1.0, 2.0], "long_p90_gold": [1.4, 3.0], "long_days": [7.0, 5.0]})
    flips = pd.DataFrame({"item_id": [1, 1], "t1": pd.to_datetime(["2026-10-31 17:33:42", "2026-11-01 04:33:45"]),
                          "floor_before_gold": [2.9, 2.7], "floor_after_gold": [3.9, 3.7], "jump": [1.35, 1.37], "units_removed": [93.0, 78.0],
                          "ended_by": ["reverted", "end_of_data"], "revert_hours": [3.0, np.nan], "followup_hours": [3.0, 1.0],
                          "likely_flip": [True, False]})
    cal = pd.DataFrame({"data_last_ts": [pd.Timestamp("2026-11-01 12:00")], "median_range_ratio": [2.9], "n_high": [1], "n_medium": [1], "n_low": [1]})
    return dict(items=items, item_hourly=hourly, profile=pd.DataFrame(), calibration=cal, calibration_history=cal,
                experiment=pd.DataFrame(), flips=flips, shelves=shelves, backtest_summary=pd.DataFrame())


def buy_tables(days=40):
    """The four tables the Daily chain writes for the Buy targets tab, from the engine itself on a made-up market; item ids 1.. so some match the items table."""
    sys.path.insert(0, _root)
    from engine import targets as Tg
    from tests.test_targets import market, named_groups
    hl = market(days=days, noise=0.04, day_walk=0.02, hour_effect={3: -0.08, 4: -0.08, 5: -0.08})
    g = named_groups()
    m = {int(i): n + 1 for n, i in enumerate(sorted(g["item_id"]))}
    hl["item_id"] = hl["item_id"].map(m)
    g["item_id"] = g["item_id"].map(m)
    t = Tg.export_tables(Tg.analyze_targets(hl, g))
    t["buy_targets"] = t["buy_targets"].drop(columns=["name"], errors="ignore")
    return t


def run_app(data, query=None, houses_json=None, session=None, **kw):  # kw: selected_row, found, version, only_for. query: page address values; houses_json: engine/houses.json content; session: widget values already set
    st = fake_streamlit(**kw)
    if query:
        st.query_params.update(query)
    if session:
        st.session_state.update(session)
    px = types.ModuleType("plotly")
    go = types.ModuleType("plotly.graph_objects")
    for name in ("Figure", "Scatter", "Bar", "Heatmap"):
        setattr(go, name, Any(name))
    px.graph_objects = go
    tmp = tempfile.TemporaryDirectory()
    os.environ["DERIVED_DIR"] = tmp.name                   # the app reads <DERIVED_DIR>/h<house>/<table>.parquet and <DERIVED_DIR>/houses.json
    if houses_json is not None:
        with open(os.path.join(tmp.name, "houses.json"), "w", encoding="utf-8") as fh:
            json.dump(houses_json, fh)
    for key, blob in (data.get("_files") or {}).items():   # shared files by dataset key (recipe tables, daily files) for the Crafting tab
        path = os.path.join(tmp.name, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(blob)
    orig_read = pd.read_parquet
    st.reads = []

    def read(path, *a, **k):                               # a table is looked up by its file name; st.reads keeps which house folder was asked for
        st.reads.append(os.path.relpath(path, tmp.name))
        name = os.path.basename(path)[:-len(".parquet")]
        per_house = data.get(os.path.basename(os.path.dirname(path)), {})
        if isinstance(per_house, dict) and name in per_house:
            if isinstance(per_house[name], Exception):         # a table that exists but cannot be fetched
                raise per_house[name]
            return per_house[name].copy()
        if name in data:
            return data[name].copy()
        raise FileNotFoundError(path)
    pd.read_parquet = read
    saved_path = list(sys.path)
    sys.path.insert(0, _app_dir)
    for m in ("lib", "forever_lib", "houseflip", "craft", "rightnow", "trackrecord"):
        sys.modules.pop(m, None)
    try:
        with mock.patch.dict(sys.modules, {"streamlit": st, "plotly": px, "plotly.graph_objects": go}):
            try:
                runpy.run_path(os.path.join(_app_dir, "app.py"), run_name="__main__")
            except SystemExit:
                pass
    finally:
        pd.read_parquet = orig_read
        sys.path[:] = saved_path
        os.environ.pop("DERIVED_DIR", None)
        tmp.cleanup()
    return st


class TestAppSmoke(unittest.TestCase):
    def test_runs_and_tables_hold_numbers(self):
        st = run_app(tables(), selected_row=0)
        self.assertGreaterEqual(len(st.seen), 2)                      # Market table and Flips table
        for df, k in st.seen:
            self.assertNotIn("use_container_width", k)               # the deprecated argument is gone on Streamlit 1.51
            self.assertEqual(k.get("width"), "stretch")
        market = next(d for d, k in st.seen if "Sold/day best" in d and "Gold/day best (g)" in d)
        self.assertTrue(pd.api.types.is_numeric_dtype(market["Sold/day best"]))
        flips = next(d for d, k in st.seen if "Profit at target (g)" in d)
        events = next(d for d, k in st.seen if "Units bought out" in d)                 # the item view's past-buyouts table
        self.assertEqual(len(events), 2)
        self.assertTrue(pd.api.types.is_numeric_dtype(flips["Profit at target (g)"]))
        self.assertTrue(pd.api.types.is_numeric_dtype(flips["Hours to sell (slow case)"]))

    def test_old_streamlit_still_works(self):
        out = run_app(tables(), selected_row=0, version="1.40.0")
        for df, k in out.seen:
            self.assertTrue(k.get("use_container_width"))
            self.assertNotIn("width", k)

    def test_search_box_shows_item_and_watch_list_from_address(self):
        st = run_app(tables(), selected_row=None, found="Saronite Ore (2)", query={"watch": "2"})
        market = next(d for d, k in st.seen if "Watched" in d)
        self.assertTrue(market.loc[market["Item ID"] == 2, "Watched"].iloc[0])      # ?watch=2
        self.assertFalse(market.loc[market["Item ID"] == 1, "Watched"].iloc[0])

    def test_survives_old_shelves_empty_hourly_and_no_flips(self):
        d = tables()
        d["shelves"] = d["shelves"].drop(columns=["test_regime", "long_median_gold", "daily_est"])
        run_app(d, selected_row=0)
        d = tables()
        d["item_hourly"] = pd.DataFrame()
        d["shelves"] = pd.DataFrame()
        run_app(d, selected_row=1)


class TestBuyTargetsTab(unittest.TestCase):
    def data(self, **kw):
        d = tables()
        d.update(buy_tables(**kw))
        return d

    def test_the_list_goes_to_auctionator_in_the_tables_order(self):
        # v0.7.71: the Buy targets table, as filtered and in its order, as an Auctionator shopping list
        Any.calls.clear()
        st = run_app(self.data(), selected_row=None)
        shown = next(d for d, k in st.seen if "Buy below (g)" in d)
        codes = [str(a[0]) for n, a, k in Any.calls if n == "code" and a]
        lst = next(c for c in codes if c.startswith("WMD Buy great "))
        names = [n.strip('"') for n in lst.split("^")[1:]]
        want = [n for n in shown["Item"] if not (n.lower().startswith("item ") and n[5:].isdigit())]
        self.assertEqual(names, want)

    def test_tab_runs_and_the_table_holds_numbers(self):
        st = run_app(self.data(), selected_row=0)
        shown = next(d for d, k in st.seen if "Buy below (g)" in d)
        for c in ("Buy below (g)", "7-day median (g)", "Chance in 3 days (%)", "Worth (g)", "Depth under median (%)", "Saving per unit (g)",
                  "Resale profit per unit (g)", "Sold/day (units)", "Days to sell near floor"):
            self.assertTrue(pd.api.types.is_numeric_dtype(shown[c]), c)
        self.assertNotIn("_id", shown.columns)
        self.assertTrue((shown["Worth (g)"].diff().dropna() <= 1e-9).all())             # best first
        self.assertTrue((shown["Buy below (g)"] < shown["7-day median (g)"]).all())     # a target is always under the median
        self.assertTrue(any("Reached in 3 days (%)" in d for d, k in st.seen))          # the calibration table

    def test_an_extreme_discount_is_hidden_and_counted(self):
        d = self.data()
        d["buy_targets"] = d["buy_targets"].copy()
        d["buy_targets"].loc[0, ["great_depth", "great_g"]] = [0.99, 0.01]               # one item with a 99% discount that passes every other filter
        Any.calls.clear()
        st = run_app(d, selected_row=None)
        shown = next(x for x, k in st.seen if "Buy below (g)" in x)
        self.assertTrue((shown["Depth under median (%)"] < 50.0).all())
        self.assertIn("Note", shown.columns)
        notes = [str(a[0]) for n, a, k in Any.calls if n == "caption" and a]
        self.assertTrue(any("1 more item would pass these filters" in t for t in notes), notes)

    def test_clicking_a_row_opens_the_item_charts_only_when_the_item_has_a_market_row(self):
        first = run_app(self.data(), selected_row=None)
        shown = next(d for d, k in first.seen if "Buy below (g)" in d)
        in_market = [i for i, n in enumerate(shown["Item"]) if n in ("Iceweb Spider Silk", "Saronite Ore")]
        not_in_market = [i for i, n in enumerate(shown["Item"]) if n not in ("Iceweb Spider Silk", "Saronite Ore", "Item 3")]
        self.assertTrue(in_market and not_in_market, list(shown["Item"]))
        def charts(row):
            Any.calls.clear()
            run_app(self.data(), selected_row=row, only_for="Buy below (g)")
            return [k.get("key") for n, a, k in Any.calls if n == "plotly_chart"]
        self.assertIn("buy_price", charts(in_market[0]))                                # the item's price chart, keyed to this tab
        self.assertNotIn("buy_price", charts(not_in_market[0]))                         # no market row: a note, not a crash
        self.assertNotIn("buy_price", charts(None))

    def test_the_other_tabs_still_show_up(self):
        st = run_app(self.data(), selected_row=0)
        self.assertTrue(any("Sold/day best" in d for d, k in st.seen))                  # Market
        self.assertTrue(any("Profit at target (g)" in d for d, k in st.seen))           # Flips

    def test_survives_no_buy_tables_old_buy_tables_and_a_short_history(self):
        run_app(tables(), selected_row=0)                                                # nothing written yet
        d = self.data()
        d["buy_targets"] = d["buy_targets"].drop(columns=[c for c in d["buy_targets"].columns if c.startswith("steal")])
        run_app(d, selected_row=0)                                                       # a table from an older engine
        d = self.data(days=12)
        run_app(d, selected_row=0)
        d = self.data()
        d["buy_calibration"] = pd.DataFrame()
        d["buy_when"] = pd.DataFrame()
        d["buy_meta"] = pd.DataFrame()
        run_app(d, selected_row=0)

    def test_old_streamlit_still_works_with_the_tab(self):
        out = run_app(self.data(), selected_row=0, version="1.40.0")
        for df, k in out.seen:
            self.assertTrue(k.get("use_container_width"))


def ledger_for_smoke(graded=True):
    """Forecasts for items 1 and 2 (not 3): one guess day, 1 / 3 / 7 days ahead, three methods. With graded=True the 1-day targets already have their real price."""
    rows = []
    for i, origin in ((1, 1.0), (2, 20.0)):
        for h, td in ((1, "2026-10-31"), (3, "2026-11-02"), (7, "2026-11-06")):
            for m in ("naive", "ema25", "kinked"):
                rows.append(dict(made_day="2026-10-30", item_id=i, horizon=h, method=m, guess=origin, lo50=origin * 0.9, hi50=origin * 1.1, lo80=origin * 0.8, hi80=origin * 1.25,
                                 origin=origin, jump_bin=2, target_day=td, actual=origin * 1.05 if (graded and h == 1) else np.nan, made_at="2026-10-31T06:17:00Z", engine_version="0.7.30"))
    return pd.DataFrame(rows)


def named(label):
    return [(a, k) for n, a, k in Any.calls if n == label]


class TestForecastViews(unittest.TestCase):
    def test_item_chart_gets_a_forecast_and_the_tab_gets_a_scoreboard(self):
        d = tables()
        d["forecast_ledger"] = ledger_for_smoke()
        Any.calls.clear()
        st = run_app(d, selected_row=0)                                # the Market and Flips tables each open an item; items 1 and 2 both have forecasts
        scatter = [k for a, k in named("Scatter")]
        lines = [k for k in scatter if str(k.get("name", "")).startswith("forecast: ")]
        self.assertGreaterEqual(len(lines), 1)
        self.assertTrue(all(k["name"] == "forecast: Stays put" for k in lines))                    # the honest baseline is the default
        self.assertTrue(all(len(k["x"]) == 4 for k in lines))                                      # the daily price it starts from, then 1, 3 and 7 days ahead
        names = [k.get("name") for k in scatter]
        for nm in ("forecast 80% range", "forecast 50% range", "daily price (median of the day)"):
            self.assertIn(nm, names)
        past = next(df for df, k in st.seen if "Result" in df)                                      # this item's list of forecasts
        self.assertEqual(len(past), 9)
        self.assertEqual(set(past["Result"]), {"waiting", "inside 50% range"})                     # 1-day targets graded (1.05 x the guess, inside 0.9 - 1.1); 3 and 7 days wait
        board = next(df for df, k in st.seen if "Inside 80% range (%)" in df)
        self.assertEqual(len(board), 3)                                                            # only the 1-day forecasts are graded: three methods
        self.assertTrue(pd.api.types.is_numeric_dtype(board["Typical miss (%)"]))
        self.assertTrue(any(str(k.get("key", "")).startswith("fc_") for a, k in named("plotly_chart")))

    def test_item_without_forecasts_gets_an_explanation(self):
        d = tables()
        d["forecast_ledger"] = ledger_for_smoke()
        Any.calls.clear()
        st = run_app(d, selected_row=None, found="item 3")             # item 3 is not in the ledger
        self.assertFalse([k for a, k in named("Scatter") if str(k.get("name", "")).startswith("forecast")])
        self.assertTrue(any("No forecast for this item yet" in str(a[0]) for a, k in named("caption")))
        self.assertFalse(any("Result" in df for df, k in st.seen))

    def test_nothing_graded_yet_shows_the_waiting_message(self):
        d = tables()
        d["forecast_ledger"] = ledger_for_smoke(graded=False)
        Any.calls.clear()
        st = run_app(d, selected_row=0)
        self.assertTrue(any("Nothing is graded yet" in str(a[0]) for a, k in named("info")))
        waiting = next(df for df, k in st.seen if "Forecasts waiting" in df)
        self.assertEqual(list(waiting["Forecasts waiting"]), [6, 6, 6])        # 2 items x 3 methods at each horizon

    def test_the_newest_forecast_fills_the_tab_and_the_item_chart(self):
        d = tables()
        made = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h") - pd.Timedelta(hours=2)
        d["forecast_now"] = pd.DataFrame([dict(item_id=i, horizon=h, made_at=made, price_now=p, guess=p * 1.1, lo50=p, hi50=p * 1.2, lo80=p * 0.8, hi80=p * 1.4, p_cheaper=c, p_higher=0.5,
                                               engine_version="0.7.77") for i, p, c in ((1, 1.0, 0.2), (2, 20.0, 0.9)) for h in (1, 3, 7)])
        Any.calls.clear()
        st = run_app(d, selected_row=0)
        t = next(df for df, k in st.seen if "Chance 10% cheaper (%)" in getattr(df, "columns", []))
        self.assertEqual(len(t), 2)
        self.assertAlmostEqual(t["Chance 10% cheaper (%)"].iloc[0], 90.0)                         # most likely to get cheaper first
        self.assertAlmostEqual(t["Expected change (%)"].iloc[0], 10.0)
        lines = [k for a, k in named("Scatter") if str(k.get("name", "")).startswith("forecast: ")]
        self.assertTrue(lines and all(k["name"] == "forecast: Newest forecast" and len(k["x"]) == 4 for k in lines))
        self.assertFalse(any("a run was missed" in str(a[0]) for a, k in named("warning")))
        d["forecast_now"] = d["forecast_now"].assign(made_at=made - pd.Timedelta(hours=20))
        Any.calls.clear()
        run_app(d)
        self.assertTrue(any("a run was missed" in str(a[0]) for a, k in named("warning")))

    def test_no_ledger_file_at_all(self):
        Any.calls.clear()
        st = run_app(tables(), selected_row=0)                                 # no forecast_ledger table: the page loads it as empty
        self.assertTrue(any("Forecasts are not built for WoW Forever yet" in str(a[0]) for a, k in named("info")))
        self.assertFalse([k for a, k in named("Scatter") if str(k.get("name", "")).startswith("forecast")])
        self.assertFalse(any("Result" in df for df, k in st.seen))



HOUSES_JSON = dict(engine_version="0.7.5", as_of="2026-11-27 16:40 UTC",
                   built={str(h): "2026-11-27 16:32:00" for h in (110, 111, 113, 114, 116, 117)},
                   labels={"110": dict(ruleset="pvp", faction="alliance", confidence="confirmed"), "113": dict(ruleset="pvp", faction="horde", confidence="matched"),
                           "116": dict(ruleset="pvp", faction="neutral", confidence="confirmed"), "111": dict(ruleset="pve", faction="alliance", confidence="likely"),
                           "114": dict(ruleset="pve", faction="horde", confidence="matched"), "117": dict(ruleset="pve", faction="neutral", confidence="assumed")})


def flip_data():
    """tables() for house 110 and the neutral house 116, where item 1 (1.00g on 110) is listed at 0.50g x 30 and 0.90g x 100."""
    d = tables()
    book = pd.DataFrame({"item_id": [1, 1, 2], "price_gold": [0.5, 0.9, 30.0], "quantity": [30, 100, 5], "listings": [1, 2, 1],
                         "ts": pd.Timestamp("2026-11-27 16:32")})
    n_items = d["items"].assign(floor_gold=[2.0, 40.0, 1.0], active_share=[0.9, 0.2, 0.5])
    d["h116"] = {"book_now": book, "items": n_items}
    d["h110"] = {"book_now": book.assign(price_gold=[0.8, 0.9, 10.0])}
    return d


class TestForeverApp(unittest.TestCase):
    """v0.7.50: the same app on WoW Forever data: ruleset, then house; every table read from that house's folder."""

    def test_the_house_in_the_address_picks_the_folder_and_its_ruleset(self):
        st = run_app(tables(), query={"house": "113"}, houses_json=HOUSES_JSON, selected_row=None)
        self.assertEqual((st.query_params.get("ruleset"), st.query_params.get("house")), ("pvp", "113"))
        self.assertIn(os.path.join("h113", "items.parquet"), st.reads)
        self.assertFalse(any(r.startswith("h110") for r in st.reads))

    def test_without_an_address_it_opens_on_pvp_alliance(self):
        st = run_app(tables(), houses_json=HOUSES_JSON, selected_row=None)
        self.assertEqual((st.query_params.get("ruleset"), st.query_params.get("house")), ("pvp", "110"))

    def test_a_ruleset_in_the_address_without_its_house_opens_its_first_house(self):
        st = run_app(tables(), query={"ruleset": "pve"}, houses_json=HOUSES_JSON, selected_row=None)
        self.assertEqual(st.query_params.get("house"), "111")

    def test_house_flips_buys_on_neutral_and_resells_on_alliance_after_the_cut(self):
        st = run_app(flip_data(), houses_json=HOUSES_JSON, selected_row=None)
        hf = next(d for d, k in st.seen if "Profit after cut (g)" in d)
        r = hf.set_index("Item ID").loc[1]
        self.assertAlmostEqual(r["Resell at (g)"], 1.0)                                    # 110's lowest price (no typical price in these tables)
        self.assertAlmostEqual(r["Pay at most (g)"], 0.95 / 1.15)                          # 5% cut, 15% margin
        self.assertEqual(r["Buy (units)"], 30)                                             # only the 0.50g units are cheap enough
        self.assertAlmostEqual(r["Profit after cut (g)"], 30 * (0.95 - 0.5))
        self.assertIn(os.path.join("h116", "book_now.parquet"), st.reads)

    def test_house_flips_and_flips_can_be_exported_as_auctionator_shopping_lists(self):
        Any.calls.clear()
        run_app(flip_data(), houses_json=HOUSES_JSON, selected_row=None)
        codes = [str(a[0]) for n, a, k in Any.calls if n == "code" and a]
        house = [c for c in codes if c.startswith("WMD House flips 116 to 110")]
        self.assertEqual(len(house), 1)
        self.assertIn('^"Iceweb Spider Silk"', house[0])
        flips = [c for c in codes if c.startswith("WMD Flips 110")]
        self.assertEqual(len(flips), 1)
        self.assertTrue(flips[0].count('^"') >= 1)

    def test_the_hourly_current_prices_are_laid_over_the_daily_build(self):
        d = tables()
        d["h110"] = {"now": pd.DataFrame({"item_id": [1], "floor_gold": [0.4321], "units_listed": [7], "n_listings": [1], "now_percentile": [0.05],
                                          "now_ts": pd.Timestamp("2099-01-01 00:32")})}
        Any.calls.clear()
        st = run_app(d, houses_json=HOUSES_JSON, selected_row=None)
        market = next(t for t, k in st.seen if "Sold/day best" in t)
        row = market[market["Item"] == "Iceweb Spider Silk"].iloc[0]
        self.assertAlmostEqual(row["Lowest price (g)"], 0.4321)
        notes = [str(a[0]) for n, a, k in Any.calls if n == "caption" and a]
        self.assertTrue(any("hourly refresh" in t for t in notes))

    def test_the_footnote_lists_the_assumed_cuts(self):
        Any.calls.clear()
        run_app(tables(), houses_json=HOUSES_JSON, selected_row=None)
        notes = [str(a[0]) for n, a, k in Any.calls if n == "caption" and a]
        self.assertTrue(any("Assumptions behind every profit figure" in t and "5%" in t and "15%" in t for t in notes))

    def test_the_neutral_house_explains_that_house_flips_needs_a_faction_house(self):
        Any.calls.clear()
        st = run_app(tables(), query={"house": "116"}, houses_json=HOUSES_JSON, selected_row=None)
        self.assertFalse(any("Profit after cut (g)" in d for d, k in st.seen))
        self.assertTrue(any("Pick your Alliance or Horde house" in str(a[0]) for a, k in named("info")))

    def test_the_experiment_tab_is_gone_and_the_retail_dataset_is_not_read(self):
        with open(os.path.join(_app_dir, "app.py"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn('"Experiment"', src)
        self.assertNotIn("wow-market-data-lake", src)
        self.assertIn('"House flips"', src)



def gz(df):
    import gzip
    import io
    b = io.BytesIO()
    with gzip.GzipFile(fileobj=b, mode="wb", mtime=0) as g:
        g.write(df.to_csv(index=False).encode())
    return b.getvalue()


def craft_data(times=True):
    """tables() plus the made-up crafting world of tests/test_craft.py, stored the way the dataset stores it (house 110), with its craft times."""
    sys.path.insert(0, os.path.join(_root, "tests"))
    from test_craft import world, TIMES
    items, recipes, reagents, daily, book_now = world()
    d = tables()
    files = {"tables/forever_recipes.csv.gz": gz(recipes), "tables/forever_reagents.csv.gz": gz(reagents), "tables/forever_items.csv.gz": gz(items)}
    if times:
        files["tables/forever_craft_times.csv.gz"] = gz(TIMES)
    for day, g in daily.groupby("day"):
        files[f"daily/d_{day}.csv.gz"] = gz(g)
    d["_files"] = files
    d["h110"] = {"book_now": book_now.assign(ts=pd.Timestamp("2026-11-30 12:22"))}
    return d


class TestFixes(unittest.TestCase):
    """v0.7.88: what the review of Jan 1 found."""

    def go(self, d, **kw):
        Any.calls.clear()
        kw.setdefault("selected_row", None)
        return run_app(d, houses_json=HOUSES_JSON, **kw)

    def said(self, kind):
        return " ".join(str(a[0]) for a, k in named(kind) if a)

    def test_without_any_price_history_the_page_runs_to_the_end(self):
        from test_craft import gear
        d = craft_data()
        d["_files"] = {k: v for k, v in d["_files"].items() if not k.startswith("daily/")}
        d["h110"]["gear_daily"] = gear()[0]
        self.go(d)
        self.assertIn("No daily price history", self.said("info"))
        self.assertIn("Assumptions behind every profit figure", self.said("caption"))

    def test_a_table_that_cannot_be_fetched_is_named_and_the_rest_still_shows(self):
        d = craft_data()
        d["h110"]["gear_daily"] = ConnectionError("no route")
        with mock.patch("time.sleep"):
            st = self.go(d)
        self.assertIn("Could not load: gear price history", self.said("warning"))
        self.assertNotIn("no route", self.said("warning"))
        self.assertTrue(any("Realistic profit (g)" in t for t, k in st.seen))

    def test_a_table_that_was_never_written_is_not_a_failure(self):
        self.go(craft_data())
        self.assertNotIn("Could not load", self.said("warning"))

    def test_when_the_market_table_fails_it_does_not_say_to_run_the_job(self):
        d = tables()
        d["h110"] = {"items": ConnectionError("x")}
        with mock.patch("time.sleep"):
            self.go(d)
        self.assertIn("Could not load: the market table", self.said("warning"))

    def test_the_market_box_and_the_watch_list_tab_are_one_list(self):
        d = craft_data()
        st = self.go(d, query={"wi": "110:4|116:9", "watch": "2"})                  # an old bookmark's Market list
        self.assertEqual(st.query_params.get("wi"), "110:4.2|116:9")
        self.assertNotIn("watch", st.query_params)
        shown = next(t for t, k in st.seen if "Lowest in the last 7 days (g)" in t)
        self.assertEqual(len(shown), 2)
        self.assertEqual(st.session_state["watch_box_110"], ["Saronite Ore (2)"])
        st = self.go(d, query={"wi": "110:4|116:9"}, clicks={"watch_box_110": ["Iceweb Spider Silk (1)"]})
        self.assertEqual(st.query_params.get("wi"), "110:4.1|116:9")                # the Shirt is gear, not in the Market table: it stays

    def test_watched_gear_shows_its_prices(self):
        from test_craft import gear
        d = craft_data()
        d["h110"]["gear_daily"], n = gear()
        d["h110"]["gear_now"] = n.assign(ts=pd.Timestamp("2026-11-30 12:22"))
        r = next(t for t, k in self.go(d, query={"wi": "110:4"}).seen if "Lowest in the last 7 days (g)" in t).set_index("Item").loc["Shirt"]
        self.assertEqual((r["Typical price (g)"], r["Price now (g)"], r["Lowest in the last 7 days (g)"], r["Sold/day (units)"], r["Note"]), (9.0, 9.0, 9.0, 8.0, ""))

    def test_sold_a_day_is_the_same_number_on_every_tab(self):
        d = craft_data()
        d["items"].loc[d["items"]["item_id"] == 2, "daily_est"] = 77.0             # item 2 is the Bar in the crafting world
        st = self.go(d, query={"wi": "110:2"})
        market = next(t for t, k in st.seen if "Sold/day best" in t).set_index("Item ID")
        craft = next(t for t, k in st.seen if "Realistic profit (g)" in t).set_index("Item crafted")
        watch = next(t for t, k in st.seen if "Lowest in the last 7 days (g)" in t)
        self.assertEqual([market.at[2, "Sold/day best"], craft.at["Bar (Smelt Bar)", "Sold/day (units)"], watch["Sold/day (units)"].iloc[0]], [77.0] * 3)
        self.assertEqual(craft.at["Arrow x5 (Make Arrows)", "Sold/day (units)"], 2000)     # not in the Market table: the daily files' count

    def test_every_time_on_the_page_is_eastern(self):
        self.go(craft_data(), query={"house": "110"})
        self.assertIn("Sun Nov 1, 7 AM ET", self.said("caption"))
        self.assertIn("Mon Nov 30, 7:22 AM ET", self.said("caption"))
        self.assertNotIn(" UTC", self.said("caption") + self.said("write"))
        self.go(flip_data())
        self.assertIn("Fri Nov 27, 11:32 AM ET", self.said("write"))


class TestCraftingTab(unittest.TestCase):
    """v0.7.63 / v0.7.64: the Crafting tab: every recipe priced per craft from this house's history, auction house or vendor, the reagent breakdown, vendor flips."""

    def test_the_tab_has_the_twelve_columns_ranked_by_typical_profit(self):
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None)
        t = next(d for d, k in st.seen if "Profit, typical (g)" in d)
        self.assertEqual(list(t.columns), __import__("craft").VIEW_COLUMNS)              # the table as shown (the click id is dropped)
        self.assertEqual(list(t["Item crafted"]), ["Shirt (Sew Shirt)", "Arrow x5 (Make Arrows)", "Bar (Smelt Bar)"])
        r = t.set_index("Item crafted")
        self.assertEqual(r.at["Shirt (Sew Shirt)", "Sell to"], "Vendor")
        self.assertAlmostEqual(r.at["Bar (Smelt Bar)", "Profit, typical (g)"], 2.85 - 2.2)     # 5% cut on the Alliance house; ore at its buy20
        self.assertEqual(r.at["Bar (Smelt Bar)", "Profitable days"], "3 of 3")
        self.assertEqual(r.at["Shirt (Sew Shirt)", "Vendor reagents"], "Coarse Thread")

    def test_gear_is_priced_from_its_own_tables_with_sales_as_a_range(self):
        from test_craft import gear
        d = craft_data()
        d["h110"]["gear_daily"], n = gear()
        d["h110"]["gear_now"] = n.assign(ts=pd.Timestamp("2026-11-30 12:22"))
        Any.calls.clear()
        st = run_app(d, houses_json=HOUSES_JSON, selected_row=0, only_for="Profit, typical (g)", query={"wr": "110:11"})
        r = next(x for x, k in st.seen if "Profit, typical (g)" in x).set_index("Item crafted").loc["Shirt (Sew Shirt)"]
        self.assertEqual(r["Sell to"], "Auction house")
        self.assertEqual((r["Sold/day (units)"], r["Gear sold/day, cautious count (units)"]), (8.0, 3.0))
        said = " ".join(str(a[0]) for n_, a, k in Any.calls if n_ == "caption" and a)
        self.assertIn("Gear sales are an estimate", said)
        sell = next(x for x, k in st.seen if "Per craft after cut, typical (g)" in x)
        self.assertAlmostEqual(sell.iloc[0]["Per unit, now (g)"], 9.0)

    def disenchant_data(self, **kw):
        from test_craft import shirt_world
        items, recipes, reagents, daily, book_now = shirt_world(**kw)
        items.loc[items["item_id"] == 4, ["item_id", "name"]] = [252486, "Shirt"]                       # an id the game files say can be disenchanted
        recipes["crafted_item_id"] = recipes["crafted_item_id"].replace(4, 252486)
        d = craft_data()
        d["_files"].update({"tables/forever_items.csv.gz": gz(items), "tables/forever_recipes.csv.gz": gz(recipes)})
        d["_files"].update({f"daily/d_{day}.csv.gz": gz(g) for day, g in daily.groupby("day")})
        ts = pd.Timestamp("2026-11-30 12:22")
        d["h110"]["book_now"] = book_now.assign(ts=ts)
        d["h110"]["de_now"] = pd.DataFrame({"item_id": [252486, 252486], "price_gold": [4.0, 9.0], "quantity": [3, 1], "listings": [3, 1], "ts": ts})
        return d

    def test_the_disenchant_tab_and_the_crafting_figure(self):
        Any.calls.clear()
        worth = 0.95 * (0.75 * 2 * 0.1 + 0.20 * 2 * 20 + 0.05 * 10)                                        # 1-3 dust or essence with the Salvager, one shard
        st = run_app(self.disenchant_data(quality="Uncommon"), houses_json=HOUSES_JSON, selected_row=None, query={"de": "1", "salv": "10"})
        t = next(x for x, k in st.seen if "Pay at most (g)" in x and "Turns into" in x)
        self.assertEqual((t.iloc[0]["Item"], t.iloc[0]["Listed at that price or less (units)"]), ("Shirt", 3))
        self.assertAlmostEqual(t.iloc[0]["Worth disenchanted (g)"], worth)
        self.assertIn("1-3 Vision Dust", t.iloc[0]["Turns into"])
        r = next(x for x, k in st.seen if "Profit, typical (g)" in x).set_index("Item crafted").loc["Shirt (Sew Shirt)"]
        self.assertEqual(r["Sell to"], "Disenchant")
        self.assertAlmostEqual(r["Sells for, typical (g)"], worth)                                          # the Salvager set on the other tab counts here too
        self.assertEqual((st.query_params.get("de"), st.query_params.get("salv")), ("1", "1"))                     # an older address with a percentage still means: used
        lst = next(str(a[0]) for n, a, k in Any.calls if n == "code" and a and str(a[0]).startswith("WMD Disenchant 110"))
        self.assertTrue(lst.endswith("^Shirt"), lst)                                                    # no quotes, so a search also finds suffixed versions

    def test_an_old_copy_of_a_file_left_in_memory_is_loaded_again(self):
        """What happened after v0.7.84 was merged: the new app.py met the old disenchant.py, whose bargains() took one value fewer."""
        import disenchant as DE

        def old(now, gear, values, margin):
            raise AssertionError("the old function was called")
        for stamp in (None, (1, 1)):                                                                    # loaded before the app kept stamps; loaded from an earlier version of the file
            DE.bargains = old
            if stamp is None:
                DE.__dict__.pop("_file_stamp", None)
            else:
                DE._file_stamp = stamp
            st = run_app(self.disenchant_data(quality="Uncommon"), houses_json=HOUSES_JSON, selected_row=None, query={"salv": "1"})
            self.assertTrue(any("Pay at most (g)" in x for x, k in st.seen))
            self.assertIsNot(sys.modules["disenchant"].bargains, old)
        kept = sys.modules["disenchant"].bargains
        run_app(self.disenchant_data(quality="Uncommon"), houses_json=HOUSES_JSON, selected_row=None)
        self.assertIs(sys.modules["disenchant"].bargains, kept)                                         # nothing changed: nothing is loaded again

    def test_without_the_tick_disenchanting_is_only_a_figure(self):
        st = run_app(self.disenchant_data(), houses_json=HOUSES_JSON, selected_row=0, only_for="Profit, typical (g)")
        r = next(x for x, k in st.seen if "Profit, typical (g)" in x).set_index("Item crafted").loc["Shirt (Sew Shirt)"]
        self.assertEqual(r["Sell to"], "Vendor")
        self.assertGreater(r["Disenchant profit, typical (g)"], r["Profit, typical (g)"])
        self.assertIn("Disenchant", list(next(x for x, k in st.seen if "Per craft after cut, typical (g)" in x)["Sell to"]))

    def test_the_disenchant_tab_explains_when_there_are_no_listings(self):
        d = self.disenchant_data()
        del d["h110"]["de_now"]
        Any.calls.clear()
        run_app(d, houses_json=HOUSES_JSON, selected_row=None)
        self.assertTrue(any("No gear listings stored" in str(a[0]) for a, k in named("info")))

    def test_unpriced_recipes_and_vendor_flips_are_shown(self):
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None)
        unp = next(d for d, k in st.seen if list(d.columns) == ["Item crafted", "Profession", "Missing"])
        self.assertEqual(sorted(unp["Item crafted"]), ["Bar (Broken)", "Bar (Gem Ring)"])
        vf = next(d for d, k in st.seen if "Units under vendor price" in d)
        self.assertEqual(list(vf["Item"]), ["Bar"])

    def test_clicking_a_recipe_shows_its_reagents_and_how_to_sell_it(self):
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=0, only_for="Profit, typical (g)")
        rg = next(d for d, k in st.seen if "Stock-up price (g)" in d)
        self.assertEqual(list(rg["Reagent"]), ["Bar", "Coarse Thread"])
        self.assertEqual(list(rg["Buy from"]), ["Auction house", "Vendor"])
        sell = next(d for d, k in st.seen if "Per craft after cut, typical (g)" in d)
        self.assertEqual(list(sell["Sell to"]), ["Auction house", "Vendor"])

    def test_the_reagents_go_to_an_auctionator_list_without_vendor_reagents(self):
        Any.calls.clear()
        run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None)
        codes = [str(a[0]) for n, a, k in Any.calls if n == "code" and a]
        lst = next(c for c in codes if c.startswith("WMD Craft reagents 110"))
        self.assertIn('^"Bar"', lst)
        self.assertIn('^"Ore"', lst)
        self.assertNotIn("Thread", lst)

    def test_vendor_additions_in_the_address_are_used_and_kept(self):
        st = run_app(craft_data(), query={"vadd": "Ore"}, houses_json=HOUSES_JSON, selected_row=None)
        t = next(d for d, k in st.seen if "Profit, typical (g)" in d).set_index("Item crafted")
        self.assertAlmostEqual(t.at["Bar (Smelt Bar)", "Cost to craft, typical (g)"], 1.0)    # 2 ore at the 0.50g vendor price
        self.assertEqual(st.query_params.get("vadd"), "Ore")

    def test_without_recipe_tables_the_tab_explains_and_the_page_still_runs(self):
        Any.calls.clear()
        st = run_app(tables(), houses_json=HOUSES_JSON, selected_row=None)
        self.assertTrue(any("No recipe tables found" in str(a[0]) for a, k in named("info")))
        self.assertTrue(any("Sold/day best" in d for d, k in st.seen))

    def test_the_watch_list_tab_reads_the_address(self):
        # v0.7.72: items and recipes watched on house 110, from the page address
        st = run_app(craft_data(), query={"wi": "110:1.4", "wr": "110:11", "prof": "Mining"}, houses_json=HOUSES_JSON, selected_row=None)
        wi = next(d for d, k in st.seen if "Lowest in the last 7 days (g)" in d)
        self.assertEqual(list(wi["Item"]), ["Ore", "Shirt"])
        wr = next(d for d, k in st.seen if "Reagents at stock-up price now" in d)
        self.assertEqual(list(wr["Item crafted"]), ["Shirt (Sew Shirt)"])
        self.assertEqual(st.query_params.get("wi"), "110:1.4")             # opening the page changes nothing

    def test_ticking_watch_adds_a_recipe_to_the_address(self):
        st = run_app(craft_data(), query={"prof": "Mining"}, clicks={"watch_recipe_110_11_craft": True}, houses_json=HOUSES_JSON, selected_row=0,
                     only_for="Gold/hour, typical (g)")
        self.assertEqual(st.query_params.get("wr"), "110:11")

    def test_a_remembered_tick_never_changes_the_list(self):
        # v0.7.73: the browser still remembers the tick as on, but the recipe is not on the list and nobody clicked: it stays off the list
        st = run_app(craft_data(), query={"prof": "Mining"}, session={"watch_recipe_110_11_craft": True}, houses_json=HOUSES_JSON, selected_row=0,
                     only_for="Gold/hour, typical (g)")
        self.assertFalse(st.query_params.get("wr"))
        self.assertFalse(st.session_state["watch_recipe_110_11_craft"])

    def test_adding_and_stopping_by_the_boxes(self):
        name = "Ore (1)"
        st = run_app(craft_data(), query={"wi": "110:4|116:9"}, clicks={"watch_add_110": name}, houses_json=HOUSES_JSON, selected_row=None)
        self.assertEqual(st.query_params.get("wi"), "110:4.1|116:9")
        self.assertEqual(st.session_state["watch_add_110"], "(choose an item)")      # the box empties itself
        st = run_app(craft_data(), query={"wi": "110:1.4|116:9"}, clicks={"watch_drop_items_110": ["Ore"]}, houses_json=HOUSES_JSON, selected_row=None)
        self.assertEqual(st.query_params.get("wi"), "110:4|116:9")                   # other items and other houses stay
        self.assertEqual(st.session_state["watch_drop_items_110"], [])

    def test_season_of_discovery_recipes_are_left_out(self):
        from test_craft import world
        recipes = world()[1]
        name = lambda st: set(next(x for x, k in st.seen if "Profit, typical (g)" in x)["Item crafted"])
        d = craft_data()
        before = name(run_app(d, houses_json=HOUSES_JSON, selected_row=None))
        rid = int(recipes["recipe_id"].iloc[0])
        odd = recipes[recipes["recipe_id"] == rid].assign(recipe_id=999, recipe="Odd", crafted_item="Odd", crafted_item_id=99999, category="SEASON OF DISCOVERY")
        from test_craft import world as w
        regs = w()[2]
        d["_files"]["tables/forever_recipes.csv.gz"] = gz(pd.concat([recipes, odd]))
        d["_files"]["tables/forever_reagents.csv.gz"] = gz(pd.concat([regs, regs[regs["recipe_id"] == rid].assign(recipe_id=999)]))
        items = w()[0]
        d["_files"]["tables/forever_items.csv.gz"] = gz(pd.concat([items, items.iloc[:1].assign(item_id=99999, name="Odd", sell_price_copper=990000)]))
        self.assertEqual(name(run_app(d, houses_json=HOUSES_JSON, selected_row=None)), before)
        d["_files"]["tables/forever_recipes.csv.gz"] = gz(pd.concat([recipes, odd.assign(category="Belts")]))                       # the same recipe in an ordinary category is Forever's
        self.assertEqual(len(name(run_app(d, houses_json=HOUSES_JSON, selected_row=None)) - before), 1)

    def test_every_earlier_tab_is_kept(self):
        with open(os.path.join(_app_dir, "app.py"), encoding="utf-8") as fh:
            src = fh.read()
        names = ast.literal_eval(re.search(r"^TABS = (\[.*?\])$", src, re.M).group(1))
        for tab in ("Market", "Buy targets", "Flips", "House flips", "Crafting", "Disenchant", "Watch list", "Forecasts", "Confidence"):
            self.assertIn(tab, names)
        self.assertEqual(sorted(names), sorted(re.findall(r'^@tab\("(.*?)"\)$', src, re.M)))      # every tab has its page, and the other way round

    def test_crafting_gold_shows_as_gold_silver_copper_and_stays_numeric(self):
        # v0.7.65 pilot: the text on screen is 12g 05s 06c, the cell underneath is still a number (so the column sorts by value)
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=0, only_for="Profit, typical (g)")
        main = next((d, k) for d, k in st.seen if "Profit, typical (g)" in d)
        df, k = main
        self.assertIn("styler", k)
        self.assertTrue(pd.api.types.is_float_dtype(df["Profit, typical (g)"]))
        html = k["styler"].to_html()
        self.assertIn("65s 00c", html)                                                       # Bar (Smelt Bar): 0.65g
        self.assertNotIn("Profit, typical (g)", k.get("column_config", {}) or {})         # no Streamlit number format on top of the text
        for col in ("Stock-up price (g)", "Per craft after cut, typical (g)", "Profit (g)"):
            self.assertTrue(any(col in d and "styler" in kk for d, kk in st.seen), col)

    def test_every_tab_shows_gold_as_gold_silver_copper(self):
        # v0.7.67: after the Crafting pilot, every table with gold columns goes through the Styler and keeps its numbers underneath
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None)
        gold_tables = [(d, k) for d, k in st.seen if any(str(c).endswith("(g)") for c in d.columns)]
        self.assertGreaterEqual(len(gold_tables), 3)
        for d, k in gold_tables:
            self.assertIn("styler", k, list(d.columns)[:4])
        market = next((d, k) for d, k in st.seen if "Sold/day best" in d)
        self.assertTrue(any(pd.api.types.is_float_dtype(market[0][c]) for c in market[0].columns if str(c).endswith("(g)")))

    def test_my_professions_craft_the_reagents_and_are_kept_in_the_address(self):
        st = run_app(craft_data(), query={"prof": "Mining"}, houses_json=HOUSES_JSON, selected_row=None)
        t = next(d for d, k in st.seen if "Gold/hour, typical (g)" in d).set_index("Item crafted")
        r = t.loc["Shirt (Sew Shirt)"]                                   # the bar is smelted from 2 ore (2.20) instead of bought (3.50)
        self.assertAlmostEqual(r["Cost to craft, typical (g)"], 2.3)
        self.assertEqual(r["Cycles"], 2.0)
        self.assertAlmostEqual(r["Gold/hour, typical (g)"], 2.7 / (48 / 3600))
        self.assertEqual(st.query_params.get("prof"), "Mining")

    def test_the_breakdown_shows_the_plan_and_takes_buy_or_craft_choices(self):
        Any.calls.clear()
        st = run_app(craft_data(), query={"prof": "Mining"}, houses_json=HOUSES_JSON, selected_row=0, only_for="Gold/hour, typical (g)")
        steps = next(d for d, k in st.seen if "Crafted along the way" in d)
        self.assertEqual(list(steps["Crafted along the way"]), ["Bar (Smelt Bar)"])
        rg = next(d for d, k in st.seen if "Stock-up price (g)" in d)
        self.assertEqual(list(rg["Reagent"]), ["Ore", "Coarse Thread"])
        self.assertTrue(any("2 crafting cycles" in str(a[0]) for n, a, k in Any.calls if n == "caption" and a))
        st = run_app(craft_data(), query={"prof": "Mining"}, session={"craft_ovr_11_2": "Buy"}, houses_json=HOUSES_JSON, selected_row=0, only_for="Gold/hour, typical (g)")
        rg = next(d for d, k in st.seen if "Stock-up price (g)" in d)
        self.assertEqual(list(rg["Reagent"]), ["Bar", "Coarse Thread"])
        self.assertFalse(any("Crafted along the way" in d for d, k in st.seen))

    def test_suggested_batch_by_default_and_losers_are_shown(self):
        # v0.7.68: the batch is suggested per recipe; a recipe that loses money is listed (at the bottom), not hidden
        Any.calls.clear()
        st = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None)
        t = next(d for d, k in st.seen if "Batch profit now (g)" in d).set_index("Item crafted")
        self.assertEqual(t.at["Shirt (Sew Shirt)", "Batch"], 15)
        self.assertEqual(t.at["Arrow x5 (Make Arrows)", "Batch"], 100)
        self.assertEqual(list(t.columns), __import__("craft").VIEW_COLUMNS[1:])
        losing = run_app(craft_data(), houses_json=HOUSES_JSON, selected_row=None, session={})
        prices = next(d for d, k in losing.seen if "Profit, typical (g)" in d)
        self.assertTrue((prices["Profit, typical (g)"].diff().dropna() <= 0).all())     # best first, losers last

    def test_craft_times_are_used_when_stored(self):
        st = run_app(craft_data(times=True), houses_json=HOUSES_JSON, selected_row=None)
        t = next(d for d, k in st.seen if "Gold/hour, typical (g)" in d).set_index("Item crafted")
        self.assertAlmostEqual(t.at["Shirt (Sew Shirt)", "Gold/hour, typical (g)"], (5.0 - 3.6) / (45 / 3600))


if __name__ == "__main__":
    unittest.main()
