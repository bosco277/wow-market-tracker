"""WoW market desk, on WoW FOREVER data (v0.7.50). Reads the small tables the Forever derive job writes to engine/h<house>/ in the Forever dataset on Hugging Face.
Pick a ruleset, then an auction house; every tab shows that house (houses are never added together).

Every estimate is shown as low - best - high with a confidence label. Nothing here is advice to buy; the ranges are the point.
Click a row in the Market or Flips table to see that item's charts below it."""
import importlib
import inspect
import os
import sys
import types


def _fresh_files(names=("disenchant", "craft", "rightnow", "watch", "houseflip", "forever_lib", "trackrecord", "lib")):
    """Load the app's own files, again when one has changed since it was loaded (v0.7.85). After a merge Streamlit runs the new app.py at once but can keep the old copies of these in memory, and a
    page that calls a function the new way then fails on the old one. In order: craft uses disenchant."""
    for name in names:
        f = os.stat(os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py"))
        stamp = (f.st_mtime_ns, f.st_size)
        m = sys.modules.get(name)
        if m is None:
            m = importlib.import_module(name)
        elif getattr(m, "_file_stamp", None) != stamp:
            m = importlib.reload(m)
        m._file_stamp = stamp


_fresh_files()

import craft as CR
import disenchant as DE
import watch as WL
import houseflip as HFL
import rightnow as RN
import trackrecord as TR
import forever_lib as F
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import lib

st.set_page_config(page_title="WoW Market Desk · WoW Forever", layout="wide")


def _secret(name):
    try:
        v = st.secrets.get(name)
    except Exception:
        v = None
    return v or os.environ.get(name)


HF_REPO = _secret("FOREVER_HF_REPO") or F.DEFAULT_REPO        # the Forever dataset (the retail dataset is no longer read)


def _stretch() -> dict:
    """Streamlit 1.50+ wants width="stretch"; older versions only know use_container_width. Use whichever this server has."""
    try:
        v = tuple(int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        v = (0, 0)
    return {"width": "stretch"} if v >= (1, 50) else {"use_container_width": True}


WIDE = _stretch()


# v0.7.88: what could not be loaded in this run. A file that does not exist is an empty table, as before; a file that could not be fetched is tried again, reported at the top of the page and never kept:
# the next click asks for it again (before, a failed download counted as "no data" for 10 to 15 minutes, without a word)
FAILED = []


@st.cache_data(ttl=60, show_spinner="Loading tables...")
def _paths(house: int) -> dict:
    """Every table of one house fetched at the same time (v0.7.89; one after the other before): {name: where the copy is, or None when there is no such file}. What fails is left out; _load asks for it again."""
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import hf_hub_download
    token, out = _secret("HF_TOKEN"), {}

    def one(name):
        try:
            out[name] = F.fetch_again(lambda: hf_hub_download(HF_REPO, f"engine/h{int(house)}/{name}.parquet", repo_type="dataset", token=token))
        except F.NotLoaded:
            pass
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(one, TABLE_NAME))
    return out


@st.cache_data(ttl=600, show_spinner="Loading tables...")
def _load(name: str, house: int) -> pd.DataFrame:
    def get():
        local = os.environ.get("DERIVED_DIR")
        if local:
            return pd.read_parquet(os.path.join(local, f"h{int(house)}", f"{name}.parquet"))
        have = _paths(house)
        if name in have:
            return None if have[name] is None else pd.read_parquet(have[name])
        from huggingface_hub import hf_hub_download
        return pd.read_parquet(hf_hub_download(HF_REPO, f"engine/h{int(house)}/{name}.parquet", repo_type="dataset", token=_secret("HF_TOKEN")))
    t = F.fetch_again(get)
    return pd.DataFrame() if t is None else t


def load(name: str, house: int) -> pd.DataFrame:
    """One table of one house: engine/h<house>/<name>.parquet in the Forever dataset; empty when it is not there."""
    try:
        t = _load(name, house)
        return TR.apply(t, load("confidence_record", house)) if name in ("items", "shelves") else t          # v0.7.91: the label comes from the item's own track record
    except F.NotLoaded:
        FAILED.append(TABLE_NAME.get(name, name.replace("_", " ")))
        return pd.DataFrame()


TABLE_NAME = {"items": "the market table", "item_hourly": "hourly prices", "book_now": "current listings", "gear_now": "current gear listings", "gear_daily": "gear price history", "de_now": "gear to disenchant",
              "buy_targets": "buy targets", "buy_calibration": "buy target chances", "buy_when": "the cheapest hours", "buy_meta": "buy target dates", "post_when": "when to post", "now": "the hourly prices update",
              "forecast_now": "the newest forecast", "forecast_ledger": "the forecast record", "shelves": "flips", "flips": "past buyouts", "calibration": "table dates", "calibration_history": "how wide the ranges were",
              "confidence_record": "the confidence labels", "confidence_days": "the confidence record",
              "backtest_summary": "the flip track record"}


@st.cache_data(ttl=600, show_spinner=False)
def _load_houses():
    def get():
        local = os.environ.get("DERIVED_DIR")
        if local:
            path = os.path.join(local, "houses.json")
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(HF_REPO, "engine/houses.json", repo_type="dataset", token=_secret("HF_TOKEN"))
        with open(path, "rb") as fh:
            return fh.read()
    return F.fetch_again(get)


def load_houses() -> tuple:
    """(houses with tables, {house: ruleset / faction / confidence}) from engine/houses.json; every non-empty house, unlabelled, if it is missing."""
    try:
        data = _load_houses()
    except F.NotLoaded:
        FAILED.append("the list of auction houses")
        data = None
    built, labels, _ = F.parse_houses_file(data)
    hmap = F.parse_house_map(None)
    hmap.update({h: {**hmap.get(h, {}), **{k: v for k, v in r.items() if v}} for h, r in labels.items()})
    return (built or sorted(hmap)), hmap


@st.cache_data(ttl=900, show_spinner="Loading recipes and price history...")
def _load_craft_inputs(n_days: int) -> dict:
    out = dict(recipes=pd.DataFrame(), reagents=pd.DataFrame(), items=pd.DataFrame(), times=pd.DataFrame(), daily=F.read_daily([]), error=None)
    local = os.environ.get("DERIVED_DIR")
    lost = []

    def fetch(key):
        def get():
            path = os.path.join(local, key) if local else hf_hub_download(HF_REPO, key, repo_type="dataset", token=token)
            with open(path, "rb") as fh:
                return fh.read()
        try:
            return F.fetch_again(get)
        except F.NotLoaded:
            lost.append("some days of price history" if key.startswith(F.DAILY_DIR) else CRAFT_NAME.get(key, "a crafting table"))
            return None
    try:
        if local:
            folder = os.path.join(local, F.DAILY_DIR)
            keys = sorted(f"{F.DAILY_DIR}/{k}" for k in (os.listdir(folder) if os.path.isdir(folder) else []) if F.day_of_key(k))[-n_days:]
        else:
            from huggingface_hub import HfApi, hf_hub_download
            token = _secret("HF_TOKEN")
            tree = HfApi(token=token).list_repo_tree(HF_REPO, path_in_repo=F.DAILY_DIR, repo_type="dataset")
            keys = sorted(e.path for e in tree if F.day_of_key(getattr(e, "path", "")))[-n_days:]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            blobs = [b for b in ex.map(fetch, keys) if b]
        out["daily"] = F.read_daily(blobs)
        for name, key in (("recipes", CR.RECIPES_KEY), ("reagents", CR.REAGENTS_KEY), ("items", CR.ITEMS_KEY), ("times", CR.TIMES_KEY)):
            out[name] = CR.read_table(fetch(key))
    except Exception as e:
        out["error"] = F.scrub(f"{type(e).__name__}: {e}", HF_REPO)[:300]
    if lost or out["error"]:
        raise F.NotLoaded("; ".join(sorted(set(lost))) or "the crafting tables", out)          # not kept: the next click tries again
    return out


CRAFT_NAME = {CR.RECIPES_KEY: "recipes", CR.REAGENTS_KEY: "reagents", CR.ITEMS_KEY: "item names and vendor prices", CR.TIMES_KEY: "craft times"}


def load_craft_inputs(n_days: int = CR.DAYS + 3) -> dict:
    """{recipes, reagents, items, daily, error} for the Crafting tab: the recipe tables, the item data (names, vendor prices) and the newest stored daily files
    (all houses in each). Never raises: a problem comes back as a short message with the dataset's name blanked out, and what did load is used."""
    try:
        return _load_craft_inputs(n_days)
    except F.NotLoaded as e:
        FAILED.append(str(e))
        return e.partial


def recipe_book_for(cin: dict, house: int):
    """(recipes, their reagents, how many were left out): Forever's recipes only, without Season of Discovery's (v0.7.90)."""
    seen = set()
    for t in (cin["daily"], load("gear_daily", house), load("book_now", house), load("gear_now", house), load("de_now", house)):
        seen |= set(t["item_id"].dropna().astype(int)) if "item_id" in t.columns else set()
    out = CR.not_in_forever(cin["recipes"], seen)
    recipes = cin["recipes"] if out.empty else cin["recipes"].drop(out.index)
    return (*CR.recipe_book(recipes, cin["reagents"]), len(out))


@st.cache_data(ttl=900, show_spinner="Working out every recipe...")
def craft_table_for(house: int, cut: float, vadd: tuple, vdrop: tuple, mine: tuple, mode: str, batch: int, cap, de_args: tuple, data: tuple) -> pd.DataFrame:
    """The Crafting table for one house and one set of choices (cached: the buy-or-craft tree over every recipe takes a few seconds). `data` = what the tables hold right now (craft_stamp): new
    prices, or a table that failed to load and is back, give a new result at once."""
    cin = load_craft_inputs()
    cbook, cregs = recipe_book_for(cin, house)[:2]
    hist, days = CR.history(cin["daily"], house)
    hist = CR.with_gear(hist, days, load("gear_daily", house))
    return CR.craft_table(cbook, cregs, cin["items"], hist, days, CR.book_with_gear(load("book_now", house), load("gear_now", house)), cut, CR.vendor_items(cin["items"], vadd, vdrop), cin["times"],
                          mine, mode, batch, cap, CR.disenchanting(cin["items"], *de_args), market_sales(items))


def craft_stamp(cin: dict, house: int) -> tuple:
    """Changes whenever a table behind the Crafting tab does."""
    d = cin["daily"]
    out = [len(cin["recipes"]), len(cin["reagents"]), len(cin["items"]), len(cin["times"]), len(d), str(d["day"].max()) if len(d) else ""]
    for name in ("gear_daily", "gear_now", "book_now"):
        t = load(name, house)
        out += [len(t), str(t["ts"].max()) if "ts" in t.columns else ""]
    return tuple(out) + (len(items), str(NOW_TS))


def market_sales(table: pd.DataFrame):
    """{item id: units sold a day}, the Market table's best estimate: the one Sold/day every tab shows for everything that is not gear (v0.7.88)."""
    if table.empty or "daily_est" not in table.columns:
        return None
    t = table.drop_duplicates("item_id")
    return pd.Series(t["daily_est"].to_numpy(dtype="float64"), index=t["item_id"].astype(int).to_numpy())


# ---------------------------------------------------------------- Ruleset, then auction house (kept in the page address: ?ruleset=pvp&house=110)
HOUSES, HMAP = load_houses()
RULESETS = F.rulesets_of(HOUSES, HMAP)
_q_house = lib.parse_ids(str(st.query_params.get("house", "")))
_q_house = _q_house[0] if _q_house else 110
_q_rs = str(st.query_params.get("ruleset", "")) or (HMAP.get(_q_house) or {}).get("ruleset", "pvp")
p1, p2, _ = st.columns([1, 1, 2])
RULESET = p1.selectbox("Ruleset", RULESETS, index=RULESETS.index(_q_rs) if _q_rs in RULESETS else 0, format_func=lambda r: F.RULESET_NAME.get(r, r), key="pick_ruleset")
HOUSE_OPTS = F.houses_of(RULESET, HOUSES, HMAP)
HOUSE = p2.selectbox("Auction house", HOUSE_OPTS, index=HOUSE_OPTS.index(_q_house) if _q_house in HOUSE_OPTS else 0,
                     format_func=lambda h: F.picker_label(h, HMAP), key="pick_house",
                     help="WoW Forever has no realms: each auction house is its own market. '(unverified)' = placed by slot order only, not yet confirmed by a listing test.")
try:
    st.query_params["ruleset"] = RULESET
    st.query_params["house"] = str(HOUSE)
except Exception:
    pass

cal, hist, flips = load("calibration", HOUSE), load("calibration_history", HOUSE), load("flips", HOUSE)


def load_items(house: int, cal_table: pd.DataFrame):
    """A house's items from the daily build, with the hourly latest-listings job's current prices laid over them when those are newer."""
    built = pd.to_datetime(cal_table["data_last_ts"]).max() if not cal_table.empty and "data_last_ts" in cal_table.columns else None
    return F.apply_now(load("items", house), load("now", house), built)


items, NOW_TS = load_items(HOUSE, cal)
shelves = load("shelves", HOUSE)


@st.cache_data(ttl=600, show_spinner=False)
def _ledger(house: int, rows: int) -> pd.DataFrame:
    return lib.clean_ledger(load("forecast_ledger", house))


def get_ledger() -> pd.DataFrame:
    """Every midnight forecast, graded once its days are over (v0.7.77). Loaded only where it is shown (v0.7.89)."""
    return _ledger(HOUSE, len(load("forecast_ledger", HOUSE)))


fc_now = lib.clean_now(load("forecast_now", HOUSE))            # the newest forecast, made every 6 hours (v0.7.77)
shelves_old = len(shelves) > 0 and "test_regime" not in shelves.columns
shelves_ver = str(shelves["engine_version"].iloc[0]) if len(shelves) and "engine_version" in shelves.columns else "unknown"
shelves = lib.ensure_shelf_columns(shelves)
backtest = load("backtest_summary", HOUSE)
bt_rates = lib.backtest_rates(backtest) or lib.FLIP_RECORD
buy_targets, buy_cal, buy_when, buy_meta = (load(n, HOUSE) for n in ("buy_targets", "buy_calibration", "buy_when", "buy_meta"))
post_when = load("post_when", HOUSE)          # v0.7.72: when to post, per item (written by the daily buy step)
# v0.7.72: the watch lists (items and recipes, per house) live in the page address, so each person's bookmark holds their own
WATCH = {"item": WL.parse(st.query_params.get(WL.PARAM_ITEMS, "")), "recipe": WL.parse(st.query_params.get(WL.PARAM_RECIPES, ""))}
SALES = market_sales(items)


def watch_save(kind: str, lists: dict):
    WATCH[kind] = lists
    try:
        st.query_params[WL.PARAM_ITEMS if kind == "item" else WL.PARAM_RECIPES] = WL.dump(lists)
    except Exception:
        pass


# v0.7.88: one item list. The Market tab used to keep its own (watch=1,2,3 in the address); an old bookmark's items move to this house's list once
if "watch" in st.query_params:
    for _i in lib.parse_ids(st.query_params.get("watch", "")):
        WATCH["item"] = WL.toggle(WATCH["item"], HOUSE, _i, True)
    watch_save("item", WATCH["item"])
    try:
        del st.query_params["watch"]
    except Exception:
        pass


def watch_toggle(kind: str, wid: int, where: str):
    """A 'Watch' tick for one item or recipe on this house; ticking adds it to the Watch list tab (kept in the page address). The saved list decides what every tick
    shows, and only a click changes the list (v0.7.73): a tick remembered by the browser used to undo 'Stop watching', or the same item's tick on another tab."""
    key = f"watch_{kind}_{HOUSE}_{int(wid)}_{where}"

    def clicked():
        watch_save(kind, WL.toggle(WATCH[kind], HOUSE, int(wid), bool(st.session_state.get(key))))
    st.session_state[key] = int(wid) in WATCH[kind].get(HOUSE, [])
    st.checkbox(f"Watch this {kind} on house {HOUSE}", key=key, on_change=clicked,
                help="Adds it to the Watch list tab. The list is kept in the page address: bookmark the page to keep it.")


def watch_stop(kind: str, ids_by_label: dict):
    """The 'Stop watching' box: what is picked leaves this house's list, and the box empties itself."""
    key = f"watch_drop_{kind}s_{HOUSE}"

    def picked():
        lists = WATCH[kind]
        for label in st.session_state.get(key) or []:
            lists = WL.toggle(lists, HOUSE, ids_by_label[label], False)
        watch_save(kind, lists)
        st.session_state[key] = []
    st.multiselect("Stop watching", list(ids_by_label), key=key, on_change=picked)


def post_row(item_id: int):
    if post_when is None or post_when.empty or "item_id" not in post_when.columns:
        return None
    r = post_when[post_when["item_id"] == int(item_id)]
    return r.iloc[0].to_dict() if len(r) else None
if hist.empty:
    hist = cal

st.title("WoW Market Desk · WoW Forever")
hrs, state = lib.freshness(cal, fresh_hours=26.0, stale_hours=36.0)   # a full derive runs once a day (Cloudflare, 12:40 UTC), quick runs hourly if switched on
NOTICE = st.container()                                       # what could not be loaded, filled in at the end of the run


def report_failures():
    if FAILED:
        with NOTICE:
            st.warning(f"Could not load: {', '.join(dict.fromkeys(FAILED))}. What depends on it is missing or incomplete below. Reload the page to try again; if it stays, the data store may be down.")


if items.empty and FAILED:
    report_failures()
    st.stop()
if items.empty:
    st.error(f"No tables for house {HOUSE} yet. Run the 'Forever derive' workflow with save = yes (GitHub > Actions). If it has run, the app's HF_TOKEN secret "
             "may not be able to read the Forever dataset (Streamlit: Manage app > Settings > Secrets).")
    st.stop()
ver = items["engine_version"].iloc[0] if "engine_version" in items else "?"
st.caption(f"House {F.picker_label(HOUSE, HMAP)} ({F.RULESET_NAME.get(RULESET, RULESET)}). Tables {state}: built from snapshots up to {lib.et_text(cal['data_last_ts'].max())} "
           f"({hrs:.1f} h ago) | engine {ver} | ranges are low - best - high; labels say how much to trust them")
if NOW_TS is not None:
    st.caption(f"Lowest prices, units listed and the House flips order book are from the hourly refresh, as of {lib.et_text(NOW_TS)}. "
               "Sales per day, typical ranges, confidence and the charts come from the derive build above.")


def auctionator_export(table: pd.DataFrame, list_name: str, exact: bool = True):
    """Under a table: the rows as an Auctionator shopping list to import in game (Auctionator > Shopping > Import), best row first."""
    with st.expander("Export to Auctionator (shopping list)"):
        stamp = pd.Timestamp.now(tz="America/New_York").strftime("%b %d %H%M")
        text = HFL.auctionator_list(f"{list_name} {stamp}", table["Item"] if "Item" in table.columns else [], exact)
        st.code(text, language=None)
        st.caption("Copy it (button at the top right of the box), then in game: Auctionator > Shopping > Import, paste, and search the list to see whether the "
                   "deals still stand. Items are in the table's order, best first; items without a known name are left out.")


def gold_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c.endswith("(g)") and pd.api.types.is_numeric_dtype(df[c])]


def gold_text(df: pd.DataFrame):
    """The table with its gold columns shown as 12g 05s 06c (v0.7.65 pilot, Crafting tab). A pandas Styler keeps the real number under the text, so clicking a
    header still sorts by value. Those columns get no Streamlit number format (column_config(..., gold_as_text=True) leaves them out)."""
    cols = gold_columns(df)
    return df.style.format({c: lib.gsc_cell for c in cols}) if cols else df


def column_config(df: pd.DataFrame, gold_as_text: bool = True) -> dict:
    """Numbers stay numbers (so the column sorts properly) and are only formatted for display. Gold columns are shown as 12g 05s 06c by gold_text() (v0.7.67:
    every tab; piloted on Crafting in v0.7.65), so by default they are left out here; gold_as_text=False gives them the old 4-decimal format."""
    cfg = {}
    for c in df.columns:
        if c == "_id" or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            continue
        if gold_as_text and c.endswith("(g)"):
            continue
        if c in ("Item ID", "Days priced", "Batch", "Item level", "Make up to (crafts)"):
            cfg[c] = st.column_config.NumberColumn(c, format="%d")
        elif c.endswith("(g)"):
            cfg[c] = st.column_config.NumberColumn(c, format="%.4f")
        elif c.endswith("(%)"):
            cfg[c] = st.column_config.NumberColumn(c, format="%.1f%%")
        elif c.endswith(("(units)", "passed", "failed", "warned")):
            cfg[c] = st.column_config.NumberColumn(c, format="%d")
        else:
            cfg[c] = st.column_config.NumberColumn(c, format="%.1f")
    if "Watched" in df.columns:
        cfg["Watched"] = st.column_config.CheckboxColumn("Watched")
    return cfg


def score_config(df: pd.DataFrame) -> dict:
    """Column formats for the forecast scoreboards: counts are whole numbers, the 'closer than staying put' ratio shows two decimals."""
    cfg = column_config(df)
    for c in ("Cases", "Items"):
        if c in df.columns:
            cfg[c] = st.column_config.NumberColumn(c, format="%d")
    if "Closer than staying put?" in df.columns:
        cfg["Closer than staying put?"] = st.column_config.NumberColumn("Closer than staying put?", format="%.2f")
    return cfg


def pick_row(df: pd.DataFrame, key: str, height: int = 520, gold_as_text: bool = True):
    """Show a table where one row can be clicked. Returns the item_id of the clicked row, or None. gold_as_text: gold columns as 12g 05s 06c."""
    shown = df.drop(columns=["_id"])
    ev = st.dataframe(gold_text(shown) if gold_as_text else shown, **WIDE, hide_index=True, height=height, key=key,
                      column_config=column_config(df, gold_as_text), on_select="rerun", selection_mode="single-row")
    rows = ev.selection.rows if ev is not None and hasattr(ev, "selection") else []
    return int(df["_id"].iloc[rows[0]]) if rows else None


def time_charts(h: pd.DataFrame, key: str):
    """Three heatmaps, day of week x hour of day (US Eastern): quantity listed, lowest price, sales velocity."""
    tp = lib.time_profiles(h)
    if not tp:
        return
    days = (h["ts"].max() - h["ts"].min()).total_seconds() / 86400
    st.markdown("**When it happens: day of week and hour of day (US Eastern)**")
    st.caption(f"Built from {tp['hours']} hourly readings ({days:.1f} days). Each square is the median of the readings in that hour of that weekday; "
               "with under a month of data most squares rest on one to three readings, so they are a draft. Blank squares have no reading. "
               "Hover a square for its value and how many readings are behind it.")
    n = tp["n"]
    specs = [
        ("units", "Quantity listed (total units on the auction house)", "YlOrBr", lambda v: f"{v:,.0f} units"),
        ("price", "Lowest price", "Blues", lib.gsc),
        ("sold", "Sales velocity (best estimate of units sold per hour)", "Greens", lambda v: f"{v:,.1f} per hour"),
    ]
    for gk, title, scale, fmt in specs:
        z = tp[gk]
        text = z.apply(lambda col: col.map(lambda v: "" if v != v else fmt(v)))
        hover = text.copy()
        for r in range(7):
            for c in range(24):
                hover.iat[r, c] = f"{lib.DOW[r]} {lib.HOURS[c]}: {text.iat[r, c]} ({n.iat[r, c]} reading{'s' if n.iat[r, c] != 1 else ''})"
        f = go.Figure(go.Heatmap(z=z.values, x=lib.HOURS, y=lib.DOW, colorscale=scale, xgap=2, ygap=2, hoverongaps=False,
                                 text=hover.values, hovertemplate="%{text}<extra></extra>", colorbar=dict(thickness=10)))
        f.update_layout(title=title, height=300, margin=dict(l=10, r=10, t=50, b=10), yaxis=dict(autorange="reversed"),
                        xaxis=dict(type="category", tickangle=0, tickmode="array", tickvals=lib.HOURS[::2], ticktext=lib.HOURS[::2]))
        st.plotly_chart(f, **WIDE, key=f"{key}_heat_{gk}")


def item_detail(pick: int, key: str):
    """Everything we know about one item, shown under whichever table it was clicked in."""
    r = items[items["item_id"] == pick]
    if r.empty:
        st.info("That item is not in the tables.")
        return
    r = r.iloc[0]
    title = r["name"] if r["name"] else f"item {pick}"
    st.subheader(f"{title}  (item ID {pick})")
    watch_toggle("item", pick, key)
    st.caption(WL.post_text(post_row(pick)))
    k = st.columns(4)
    k[0].metric("Lowest price now", lib.gsc(r["floor_gold"]), lib.price_position(r))
    k[1].metric("Typical band (p10 - p90)", f"{lib.gsc(r['band_p10'])} - {lib.gsc(r['band_p90'])}")
    k[2].metric("Sold per day (low - best - high)", lib.rng(r["daily_low"], r["daily_est"], r["daily_high"]))
    k[3].markdown(f"**Confidence: <span style='color:{lib.CONF_COLOR[r['confidence']]}'>{r['confidence']}</span>**<br>{r['confidence_reason']}",
                  unsafe_allow_html=True)
    hourly, ledger = load("item_hourly", HOUSE), get_ledger()
    h = hourly[hourly["item_id"] == pick].sort_values("ts").reset_index(drop=True) if "item_id" in hourly else pd.DataFrame()
    if h.empty:
        st.info("No hourly history for this item in the tables yet.")
        return
    newest = lib.item_now(fc_now, pick)
    if len(newest):
        st.caption(lib.now_text(newest))
    methods = (["now"] if len(newest) else []) + lib.item_methods(ledger, pick)
    fc_method = None
    if methods:
        fc_method = st.selectbox("Forecast drawn on the chart", methods, format_func=lambda m: lib.METHOD_NAME.get(m, m), key=f"{key}_fc_method")
        if fc_method not in methods:
            fc_method = methods[0]
    fig = go.Figure()
    when = lib.to_et(h["ts"])                          # the stored times are UTC; the charts show US Eastern
    # Constant lines are drawn as traces (not hline / hrect) so hovering anywhere shows their numbers, same for every point.
    g = lambda v: f"{v:,.4f}g"
    fig.add_trace(go.Scatter(x=when, y=[r["band_p90"]] * len(h), line=dict(width=0), name="typical high (p90)",
                             hovertemplate="%{y:,.4f}g", showlegend=False))
    fig.add_trace(go.Scatter(x=when, y=[r["band_p10"]] * len(h), line=dict(width=0), fill="tonexty", fillcolor="rgba(43,76,89,0.12)",
                             name=f"typical band (p10 {g(r['band_p10'])} - p90 {g(r['band_p90'])})", hovertemplate="%{y:,.4f}g"))
    fig.add_trace(go.Scatter(x=when, y=h["floor_gold"], name="lowest price", line=dict(color="#2B4C59"), hovertemplate="%{y:,.4f}g"))
    sp = h.loc[lib.flag_mask(h, "spike")]
    fig.add_trace(go.Scatter(x=lib.to_et(sp["ts"]), y=sp["floor_gold"], mode="markers", name="price spike", marker=dict(color="#B5483A", size=8),
                             hovertemplate="%{y:,.4f}g"))
    bl = h.loc[lib.flag_mask(h, "blip")]
    fig.add_trace(go.Scatter(x=lib.to_et(bl["ts"]), y=bl["floor_gold"], mode="markers", name="listing blip (likely API)",
                             marker=dict(color="#C28A1B", symbol="x", size=8), hovertemplate="%{y:,.4f}g"))
    for col, nm, first in (("wall_low_gold", "wall low", True), ("wall_high_gold", "wall high", False)):
        if col in r and r[col] == r[col]:
            fig.add_trace(go.Scatter(x=when, y=[r[col]] * len(h), name="price wall (low / high)", legendgroup="wall", showlegend=first,
                                     line=dict(dash="dot", color="#8A9BA3"), hovertemplate=nm + " %{y:,.4f}g"))
    fc = newest if fc_method == "now" else lib.item_forecast(ledger, pick, fc_method) if fc_method else pd.DataFrame()
    dp = lib.item_daily_points(ledger, pick)
    if len(dp):                                      # the record goes back 90 days, the hourly line about 4: older diamonds would squeeze the chart
        dp = dp[dp["day"] >= f"{h['ts'].min() - pd.Timedelta(days=7):%Y-%m-%d}"]
    if len(dp):
        fig.add_trace(go.Scatter(x=[lib.to_et(lib.day_to_utc(d)) for d in dp["day"]], y=dp["price"], mode="markers", name="daily price (median of the day)",
                                 marker=dict(color="#1B2A33", symbol="diamond", size=9), hovertemplate="%{y:,.4f}g"))
    if len(fc) and fc["origin"].iloc[0] == fc["origin"].iloc[0]:
        o, made = float(fc["origin"].iloc[0]), fc["made_day"].iloc[0]
        X = lib.to_et([fc["made_at"].iloc[0]] + list(fc["x"]) if fc_method == "now" else [lib.day_to_utc(made)] + [lib.day_to_utc(d) for d in fc["target_day"]])
        for lo, hi, alpha, nm in (("lo80", "hi80", 0.12, "80% range"), ("lo50", "hi50", 0.26, "50% range")):
            fig.add_trace(go.Scatter(x=X + X[::-1], y=[o] + list(fc[hi]) + list(fc[lo])[::-1] + [o], mode="lines", fill="toself", line=dict(width=0),
                                     fillcolor=f"rgba(58,110,165,{alpha})", name=f"forecast {nm}", hoverinfo="skip"))
        tips = [f"price at the forecast ({made}): {o:,.4f}g"] + [
            f"{lib.HORIZON_NAME.get(int(r['horizon']), str(r['horizon']))} ahead ({r['target_day']}): guess {lib.gsc(r['guess'])}, "
            f"50% range {lib.gsc(r['lo50'])} - {lib.gsc(r['hi50'])}, 80% range {lib.gsc(r['lo80'])} - {lib.gsc(r['hi80'])}" for _, r in fc.iterrows()]
        fig.add_trace(go.Scatter(x=X, y=[o] + list(fc["guess"]), mode="lines+markers", name=f"forecast: {lib.METHOD_NAME.get(fc_method, fc_method)}",
                                 line=dict(color=lib.FORECAST_COLOR, dash="dot"), marker=dict(size=8), text=tips, hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(title=f"Lowest price per hour (US Eastern), {len(h)} hours of history", height=420, hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10), yaxis_title="gold",
                      legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0))
    st.plotly_chart(fig, **WIDE, key=f"{key}_price")
    if len(fc):
        st.caption("Forecast: the dotted line is the guess for the item's middle price over each 24 hours (the diamonds are past days' real middle prices). It follows the price the cheapest "
                   "15% of the units cost, so one odd cheap listing does not move it, and it can sit a little above the lowest price. "
                   "The dark and light blue bands are the 50% and 80% ranges: the real daily price should land inside them about half and four times in five. "
                   "A forecast is a record, not advice. The Forecasts tab says whether the ranges have held.")
    elif len(ledger):
        st.caption("No forecast for this item yet. It needs about a week of prices on this house and a reading in the last few hours.")
    past = lib.item_history_table(ledger, pick)
    if len(past):
        with st.expander(f"Forecasts made for this item so far ({len(past)} newest shown)"):
            st.dataframe(gold_text(past), hide_index=True, **WIDE, column_config=column_config(past))

    rb = lib.daily_ribbon(h)
    rb["ts"] = lib.to_et(rb["ts"])
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=rb["ts"], y=rb["high"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig2.add_trace(go.Scatter(x=rb["ts"], y=rb["low"], fill="tonexty", fillcolor="rgba(43,76,89,0.18)", line=dict(width=0), name="low - high"))
    fig2.add_trace(go.Scatter(x=rb["ts"], y=rb["est"], name="best estimate", line=dict(color="#2B4C59")))
    fig2.update_layout(title="Units sold in the last 24 hours (rolling), as a range", height=340, margin=dict(l=10, r=10, t=40, b=10),
                       legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0))
    st.plotly_chart(fig2, **WIDE, key=f"{key}_sales")
    st.caption(f"{len(lib.hole_hours(h))} hours have no estimate (a hole in our data or a flagged interval). The shaded band is the range; "
               "it is not a statistical confidence interval, it is the spread between the cautious and the generous reading of the same data.")

    if len(shelves):
        s1 = shelves[shelves["item_id"] == pick]
        if len(s1):
            x = s1.iloc[0]
            st.markdown(f"**Flip shelf: {x['verdict']}.** Buy {x['units']:.0f} units (avg {lib.gsc(x['avg_price_gold'])}, break-even "
                        f"{lib.gsc(x['breakeven_gold'])}), relist at {lib.gsc(x['target_gold'])}: net margin {x['net_margin']:.0%}, "
                        f"{x['net_margin_stress']:.0%} if you sell 10% under. Hours to sell {lib.shelf_hours(x)}.")
            st.caption(f"Checks that did not pass: {lib.shelf_watch(x)}. What each check means is explained on the Flips tab, under its table.")
    time_charts(h, key)
    if len(flips):
        f = flips[flips["item_id"] == pick]
        if len(f):
            st.markdown("**Past buyouts of this item's cheap listings**")
            st.caption("Moments in the last 4 days when almost all of the cheapest listings vanished within one hour (bought out, not expired), "
                       "so the lowest price jumped. It may have been a flipper, or just a rush of demand. 'Back to old price?' says how long it took "
                       "for the lowest price to return to within 10% of what it was before. 'Looks like a flipper' means the amount bought was at "
                       "least 3 times a normal hour of sales AND at least half of it was relisted near the new price. Use this to see how long a "
                       "raised price tends to last for this item.")
            ev = lib.past_events_table(f)
            st.dataframe(gold_text(ev), hide_index=True, **WIDE, column_config=column_config(ev))

TABS = ["Right now", "Market", "Buy targets", "Flips", "House flips", "Crafting", "Disenchant", "Watch list", "Forecasts", "Confidence"]
# v0.7.89: only the open tab is worked out (every click used to work out all of them). The widgets of a closed tab are not on the page, and Streamlit forgets those, so their values are held here
TAB_KEYS = {"Market": ("find_", "mk_", "market_"), "Buy targets": ("buy_",), "Flips": ("flip_",), "House flips": ("hf_",), "Crafting": ("craft_",), "Disenchant": ("de_",), "Forecasts": ("fc_", "fcnow_")}
DRAW = {}


def tab(name: str):
    def keep(f):
        DRAW[name] = f
        return f
    return keep


BY_HOUSE = ("find_item", "buy_price_tiers", "buy_groups", "buy_pool", "buy_when_pool")      # their choices differ per house, so a closed tab starts afresh on another house


def hold(name: str):
    """Keep what the widgets of this tab are set to, although they are not on the page (or only just came back)."""
    moved = st.session_state.get("_held_house") != HOUSE
    for k in list(st.session_state):
        k = str(k)
        if not k.startswith(TAB_KEYS.get(name, ("\0",))) or k == "buy_csv" or not isinstance(st.session_state[k], (str, int, float, bool, list, tuple, type(None))):
            continue
        if moved and (k in BY_HOUSE or k.startswith("fc_") or k.endswith("_fc_method")):
            continue
        st.session_state[k] = st.session_state[k]


def draw_tabs():
    can = inspect.signature(st.tabs).parameters
    # older Streamlit versions cannot tell which tab is open: everything is drawn, as before
    boxes = list(st.tabs(TABS, **{k: v for k, v in (("key", "tab"), ("on_change", "rerun"), ("bind", "query-params")) if k in can and "on_change" in can}))
    shown = [n for n, b in zip(TABS, boxes) if getattr(b, "open", None) is not False]
    if len(shown) < len(TABS):
        for name in TABS:
            if name not in shown or st.session_state.get("_open_tab") != name:
                hold(name)
        st.session_state["_open_tab"], st.session_state["_held_house"] = (shown or [None])[0], HOUSE
    for name, box in zip(TABS, boxes):
        if name in shown:
            with box:
                DRAW[name]()


def setting(key: str, default):
    """What a widget on another tab is set to; its default when it has not been on the page yet."""
    return st.session_state.get(key, default)


# ---------------------------------------------------------------- Market
@tab("Market")
def draw_market():
    labels = lib.item_labels(items)                              # {item_id: "Name (id)"}
    by_label = {v: k for k, v in labels.items()}
    options = sorted(by_label)

    # The same list as the Watch list tab (v0.7.88): the saved list fills the box, and only a change by hand changes the list
    wbox = f"watch_box_{HOUSE}"

    def watch_box_changed():
        picked = [by_label[x] for x in st.session_state.get(wbox) or [] if x in by_label]
        kept = [i for i in WATCH["item"].get(HOUSE, []) if i in picked or i not in labels]           # watched gear is not in the Market table: it stays
        watch_save("item", {**WATCH["item"], HOUSE: kept + [i for i in picked if i not in kept]})
    st.session_state[wbox] = [labels[i] for i in WATCH["item"].get(HOUSE, []) if i in labels]
    c1, c2 = st.columns([3, 3])
    found = c1.selectbox("Find an item (type part of a name or an ID)", options, index=None, placeholder="e.g. 'mooncloth' or 14342",
                         key="find_item")
    with c2:
        st.multiselect("Watch list (type to add items)", options, key=wbox, on_change=watch_box_changed,
                       help="The same list as on the Watch list tab, one per house. It is saved in this page's web address: bookmark the page to keep it.")
    watch_ids = WATCH["item"].get(HOUSE, [])
    c3, c4, c5 = st.columns([1, 3, 1])
    minf = c3.number_input("Min price (gold)", 0.0, 100000.0, 0.0, 0.5, key="mk_min")
    conf = c4.multiselect("Confidence", lib.CONF_ORDER, default=lib.CONF_ORDER, key="mk_conf")
    watched = c5.checkbox("Watched only", key="mk_watched")
    if found:
        item_detail(by_label[found], "find")
        st.divider()
    if watched and not watch_ids:
        st.info("Your watch list is empty. Add items in the Watch list box above.")
    t = lib.market_table(items, minf, tuple(conf), "", watched, watch_ids=watch_ids)
    st.write(f"{len(t):,} items, ranked by estimated gold flow per day (best estimate). The low / best / high columns are the honest part. "
             "Click a row to see the item's charts below. Click a column heading to sort by it.")
    sel = None
    if len(t):
        sel = pick_row(lib.market_numbers(t), "market_table")
    if sel is not None:
        item_detail(sel, "market")

# ---------------------------------------------------------------- Buy targets
@tab("Buy targets")
def draw_buy():
    st.write("What to pay when you are gathering inventory: for every item a price that is good compared with its own last week, and how often it shows up. It does not look at what you will do with the items.")
    if buy_targets.empty:
        st.info("No buy targets for this house yet. They are worked out once a day, right after the Forever daily tables, from the house's hourly history; "
                "an item needs most of its last 7 days of prices first. Check the 'Forever daily tables' run on GitHub if this stays empty.")
    else:
        caption, stale = lib.buy_meta_caption(buy_meta)
        if caption:
            (st.warning if stale else st.caption)(caption)
        bt = lib.buy_names(buy_targets, items)
        c1, c2 = st.columns([1, 1])
        tier_key = c1.radio("How low", list(lib.BUY_TIERS), index=1, format_func=lambda k: lib.BUY_TIERS[k], key="buy_tier",
                            help="Good prices come up often; steals are rare but the cheapest. The chance columns say how often.")
        query = c2.text_input("Name or ID contains", key="buy_query")
        at_now = c2.checkbox("Only what is at or under its target right now", value=False, key="buy_at_now", help="By the newest listings, refreshed about once an hour.")
        with st.expander("Filters: price level, group, chance, depth, units"):
            f1, f2 = st.columns(2)
            tiers_present = sorted(bt["price_tier"].dropna().unique().tolist()) if "price_tier" in bt.columns else []
            price_tiers = f1.multiselect("Price level", tiers_present, default=tiers_present, key="buy_price_tiers",
                                         help="Items are judged against items of a similar price, so each level has its own calibration.")
            group_opts = sorted(g for g in bt["group"].dropna().unique().tolist() if g) if "group" in bt.columns else []
            groups_sel = f2.multiselect("Item group", group_opts, key="buy_groups", help="Leave empty for all groups.")
            d2, d3, d4 = st.columns(3)
            min_prob = d2.slider("At least this chance within 3 days (%)", 0, 100, 50, 5, key="buy_min_prob") / 100.0
            min_depth = d3.slider("At least this far under the median (%)", 0, 30, 3, 1, key="buy_min_depth") / 100.0
            min_units = d4.number_input("At least this many units near the floor", min_value=0, value=0, step=10, key="buy_min_units")
            show_extreme = st.checkbox("Include extreme discounts (target more than 50% under the median)", value=False, key="buy_extreme",
                                       help="Left out by default. A price that far under an item's own week is usually a one-off listing or an item whose price swings between two levels. "
                                            "Tick to see them anyway; each carries a note.")
        bfaction = (HMAP.get(HOUSE) or {}).get("faction")
        bcut = HFL.FEES["neutral_cut"] if bfaction == "neutral" else HFL.FEES["faction_cut"]
        view_args = dict(tier=tier_key, price_tiers=price_tiers, groups=groups_sel, query=query, min_depth=min_depth, min_prob=min_prob, prob_days=3, min_units=float(min_units),
                         cut=bcut, sold_day=SALES, now=CR.now_prices(load("book_now", HOUSE)))
        view = lib.buy_view(bt, max_depth=None if show_extreme else lib.BUY_EXTREME, at_now=at_now, **view_args)
        hidden = 0 if show_extreme else len(lib.buy_view(bt, max_depth=None, at_now=at_now, **view_args)) - len(view)
        a1, a0, a2, a3 = st.columns(4)
        a1.metric("Items on this list", f"{len(view):,}")
        a0.metric("At their target right now", f"{int(view['At target now'].sum()) if len(view) else 0:,}")
        a2.metric("Combined worth of the list", lib.short_num(float(view["Worth (g)"].sum())) + "g" if len(view) else "0g",
                  help="Each item's Worth added up: units usually sitting near the floor at that price, times how far the target is under the 7-day median. It assumes you bought every "
                       "item's whole usual pile, so read it as a size gauge, not a total you could realistically save. It is a saving against paying the median, not a profit.")
        rhythm = lib.buy_when_verdict(lib.buy_when_row(buy_when, "everything", tier_key))[1] == "rhythm"
        a3.metric("Best hours (US Eastern)", "see below" if rhythm else "no reliable hour", help="Whether some hours of the day reliably have more low prices. Details at the bottom of this tab.")
        if hidden:
            st.caption(f"{hidden:,} more item{'s' if hidden != 1 else ''} would pass these filters but {'has' if hidden == 1 else 'have'} a target more than 50% under {'its' if hidden == 1 else 'their'} median, "
                       "so they are left out. Tick 'Include extreme discounts' under Filters to see them.")
        if view.empty:
            st.info("No item passes these filters. Loosen the chance or depth sliders.")
        else:
            sel = pick_row(view, "buy_table", height=520)
            st.caption(f"Per unit: 'Saving per unit' = the 7-day median minus the target (Worth is that times the units near the floor); 'Resale profit per unit' = "
                       f"what one unit bought at the target makes if you resell it at the median after this house's {bcut:.0%} cut (negative for a shallow target: "
                       "those only pay as inventory). 'Days to sell near floor' = the units sitting near the floor divided by units seen sold a day; sales we see are "
                       "a lower bound, so the real figure is shorter.")
            st.caption("These are good prices for things you need. As something to resell, a target price has only paid for items under 1g: about three in four of the best such buys made money after 3 days in our "
                       "December test. At 1g and up it was a coin flip that lost gold overall, because a price at its weekly low is often just falling. The Right now tab lists the kind that paid.")
            auctionator_export(view, f"WMD Buy {tier_key} {HOUSE}")
            with st.expander("Copy the list for your in-game notes (best first)"):
                st.code(lib.buy_copy_text(view, 40), language=None)
                st.download_button("Download the whole filtered list (CSV)", view.drop(columns=["_id"]).to_csv(index=False, float_format="%.4f"),
                                   file_name="buy_targets.csv", mime="text/csv", key="buy_csv")
            if sel is not None:
                if sel in set(items["item_id"].astype(int)):
                    item_detail(sel, "buy")
                else:
                    watch_toggle("item", sel, "buy")
                    st.caption("This item has no market-table row yet, so there are no item charts for it.")
        with st.expander("How reliable are these prices?"):
            st.write("We replayed history: for each item and day, set the target from the previous 7 days only, then watched whether the price reached it on that day "
                     "and on the next days. Rows are how far under the median the target was. These are days the tool had not seen when it set the price.")
            pools = sorted(buy_cal["pool"].unique().tolist()) if not buy_cal.empty else []
            if pools:
                pool = st.selectbox("Judged over", pools, index=pools.index("everything") if "everything" in pools else 0, key="buy_pool")
                cv = lib.buy_calibration_view(buy_cal, pool, tier_key)
                st.dataframe(gold_text(cv), hide_index=True, **WIDE, column_config=column_config(cv))
                st.caption("The deeper the target, the less often it is reached and the fewer units are there when it is. 'Saving vs average price' is how much under the "
                           "average hourly price the first reach was. A wait is how many hours into the day it first showed up.")
            else:
                st.caption("Not enough graded days yet.")
        with st.expander("When is it cheapest? (hour of day, US Eastern)"):
            wp = sorted(buy_when["pool"].unique().tolist()) if not buy_when.empty else []
            if not wp:
                st.caption("Not enough days yet to look at hours (it needs about 8 days of data).")
            else:
                wpool = st.selectbox("Judged over", wp, index=wp.index("everything") if "everything" in wp else 0, key="buy_when_pool")
                row = lib.buy_when_row(buy_when, wpool, tier_key)
                words, level = lib.buy_when_verdict(row, int(buy_meta["window_hours"].iloc[0]) if not buy_meta.empty else 3)
                (st.success if level == "rhythm" else st.info)(words)
                lifts = lib.buy_when_lifts(row)
                if lifts:
                    f = go.Figure(go.Bar(x=lib.HOURS, y=lifts, marker_color=["#2E7D4F" if (v == v and v >= 1.15) else "#9AA5AB" for v in lifts]))
                    f.add_hline(y=1.0, line_dash="dot")
                    f.update_layout(title="Chance of reaching the target, by hour, as a multiple of the average (1.0 = same as any hour)", height=300,
                                    margin=dict(l=10, r=10, t=50, b=10), xaxis=dict(type="category"))
                    st.plotly_chart(f, **WIDE, key="buy_when_chart")
                st.caption("The verdict above is based on days the hour pattern was not learned from. A green bar alone means little: with only a few weeks of days, "
                           "some hours always look better by chance.")
        st.caption("These are price levels, not instructions. They are set from the item's own recent past, so after a real shift (a patch, a new season) they lag for about a week. "
                   "Prices shown on the Market tab can be older than these.")

@tab("Flips")
def draw_flips():
    st.write("Cheap units sitting below a gap in the price tiers: buy them, relist at the tier above the gap. These are candidates to "
             "check against the live auction house, not instructions. Limits per flip come from the engine run (units and gold). "
             "Click a row to see the item's charts and its full list of checks below.")
    if shelves_old:
        st.warning(f"This flip table was written by engine {shelves_ver}, but the other tables by engine {ver}, so the normal-price check and "
                   "sales-per-day columns are blank. If you just ran derive: check that its log says 'Uploaded ... files to engine/', then use the menu "
                   "(top right) > Clear cache, or wait 10 minutes. If the engine numbers are old, the engine code in the repo needs updating first.")
    only = st.checkbox("Candidates only (hide weak)", value=False, key="flip_only")
    sh = lib.shelf_table(shelves, ("candidate",) if only else ("candidate", "weak"))
    sel = None
    if sh.empty:
        st.info("No shelves pass right now. That is normal; they are rare.")
    else:
        show = lib.flip_numbers(sh, bt_rates)
        sel = pick_row(show, "flip_table")
        auctionator_export(show, f"WMD Flips {HOUSE}")
        st.caption("How such flips did when we replayed eight days of December listings on two faction houses: the relist price was seen within a day for 7 in 10 candidates and for 4 in 10 weak ones. Taken together, "
                   "candidates made about a quarter of the profit shown, and weak ones about nothing. Best were candidates you relist at or under the item's usual price: about half, so they are listed first. "
                   "This assumes your listing sells as soon as that price is seen, so count on less." + (" Neutral houses were not part of the test." if (HMAP.get(HOUSE) or {}).get("faction") == "neutral" else ""))
    with st.expander("What the checks mean"):
        st.markdown("Each shelf is tested six ways. **Verdict: candidate** means no check failed and at most one warned; **weak** means none failed "
                    "but more than one warned. The 'Watch out for' column lists anything that did not pass.")
        st.table(pd.DataFrame({"Check": [lib.TEST_INFO[c][0] for c in lib.TEST_COLS],
                               "What it asks": [lib.TEST_INFO[c][1] for c in lib.TEST_COLS],
                               "A WARN or FAIL means": [lib.TEST_INFO[c][2] for c in lib.TEST_COLS]}).set_index("Check"))
        st.caption("None of these know whether someone else will undercut you, or whether the cheap units belong to another flipper.")
    if sel is not None:
        item_detail(sel, "flip")
    if not backtest.empty:
        with st.expander("How the screener has done on past hours (backtest)", expanded=False):
            st.write("We replayed the screener on past snapshots, using only what was known at each moment, and looked at what happened next. "
                     "Each shelf is counted once, the first time it appeared. Compare the verdict rows and the pass / warn / fail rows: "
                     "a check is useful if shelves that pass do better than shelves that fail.")
            bt = lib.backtest_table(backtest)
            st.dataframe(gold_text(bt), hide_index=True, **WIDE, column_config=column_config(bt))
            st.caption("The cheap units stay in the book in the replay, so 'reached' is a cautious reading. Undercut risk is the better "
                       "read of whether cheaper listings would have appeared. This is price behaviour, not a record of profit.")

# ---------------------------------------------------------------- House flips (buy on one house of the ruleset, resell on another)
@tab("House flips")
def draw_house():
    faction = (HMAP.get(HOUSE) or {}).get("faction")
    neutral = F.neutral_of(HOUSE, HMAP, HOUSES)
    if faction not in ("alliance", "horde"):
        st.info("Pick your Alliance or Horde house above: this tab compares it with the neutral (Blackwater) house of the same ruleset.")
    elif neutral is None:
        st.info("The neutral house of this ruleset has no tables yet, so there is nothing to compare with.")
    else:
        mine, other = F.picker_label(HOUSE, HMAP), F.picker_label(neutral, HMAP)
        fname = F.HOUSE_NAME[faction]
        direction = st.radio("Direction", ["n2f", "f2n"], horizontal=True, key="hf_direction",
                             format_func=lambda d: f"Buy on Blackwater (neutral), resell on {fname}" if d == "n2f" else f"Buy on {fname}, resell on Blackwater (neutral)")
        h1, h2, h3 = st.columns(3)
        if direction == "n2f":
            need = h1.slider("Margin after the cut, at least (%)", 0, 100, int(HFL.DEFAULTS["min_margin"] * 100), 5, key="hf_margin") / 100.0
            fast_share, fast_margin = None, None
        else:
            need = h1.slider("Margin after the cut, at least (%)", 0, 150, int(HFL.DEFAULTS["min_margin_reverse"] * 100), 5, key="hf_margin_rev",
                             help="The neutral house sells slowly, so the reverse direction asks for a bigger margin...") / 100.0
            fast_share = h2.slider("...unless seen selling on Blackwater in at least this share of hours (%)", 0, 100, int(HFL.DEFAULTS["fast_active_share"] * 100), 5,
                                   key="hf_fast_share") / 100.0
            fast_margin = HFL.DEFAULTS["min_margin"]
        days = h3.slider("Buy no more than the resell house sells in (days)", 1, 7, int(HFL.DEFAULTS["days_to_sell"]), 1, key="hf_days")
        buy_house, sell_house = (neutral, HOUSE) if direction == "n2f" else (HOUSE, neutral)
        cut = HFL.FEES["faction_cut"] if sell_house == HOUSE else HFL.FEES["neutral_cut"]
        book = load("book_now", buy_house)
        sell_items = items if sell_house == HOUSE else load_items(sell_house, load("calibration", sell_house))[0]
        names = {int(i): n for i, n in zip(items["item_id"], items["name"]) if n}
        hf = HFL.flip_table(book, sell_items, cut, need, days, names, fast_share, fast_margin)
        when = lib.et_text(book["ts"].max()) if len(book) and "ts" in book.columns else "unknown"
        st.write(f"Items listed on **{F.picker_label(buy_house, HMAP)}** that can be resold on **{F.picker_label(sell_house, HMAP)}**, biggest profit first. "
                 f"Listings as of {when}. Click a row for the item's charts on your house.")
        if book.empty:
            st.info(f"No order book stored for house {buy_house} yet (the Forever derive job writes it).")
        elif hf.empty:
            st.info("Nothing passes right now with these settings.")
        else:
            a1, a2, a3 = st.columns(3)
            a1.metric("Items", f"{len(hf):,}")
            a2.metric("Profit after cut, all rows", f"{hf['Profit after cut (g)'].sum():,.2f}g", help="If you bought every row's units and sold them all at the resell price.")
            a3.metric("Gold needed, all rows", f"{hf['Cost (g)'].sum():,.2f}g")
            sel_h = pick_row(hf, "house_flip_table")
            auctionator_export(hf, f"WMD House flips {buy_house} to {sell_house}")
            if sel_h is not None:
                if sel_h in set(items["item_id"].astype(int)):
                    item_detail(sel_h, "houseflip")
                else:
                    st.caption("This item has no market row on your house, so there are no charts for it here.")
        st.caption("Profit and margin already have the resell house's auction house cut taken off (the assumptions are in the note at the bottom of the page). "
                   "Sales per day are lower bounds, so 'days to sell' is cautious.")

# Arcane Salvager (v0.7.84: its measured effect, no percentage to fill in): ticked on the Disenchant tab, used by the Crafting and Right now tabs too. Kept in the page address (salv=1; any older salv=...
# also means used); a click is in session_state before the page runs again
DE_SALV_Q = bool(str(st.query_params.get("salv", "")).strip())
de_salv = bool(setting("de_salv", DE_SALV_Q))
CUT = HFL.FEES["neutral_cut"] if (HMAP.get(HOUSE) or {}).get("faction") == "neutral" else HFL.FEES["faction_cut"]
_CRAFTING = []


def crafting() -> types.SimpleNamespace:
    """The Crafting tab's tables and settings, worked out once per run and only when a tab needs them (v0.7.89): Crafting itself, the Watch list's recipes and Right now. The settings are the widgets on
    the Crafting tab; while that tab is closed, what they were last set to, and before that what the page address says."""
    if _CRAFTING:
        return _CRAFTING[0]
    c = types.SimpleNamespace(cin=load_craft_inputs())
    c.book, c.regs, c.left_out = recipe_book_for(c.cin, HOUSE)
    c.profs = sorted(p for p in c.book["profession"].dropna().unique().tolist() if p) if len(c.book) else []
    c.mine_default = [p for p in CR.parse_names(st.query_params.get("prof", "")) if p in c.profs]
    c.mine = [p for p in setting("craft_mine", c.mine_default) if p in c.profs]
    c.de_args = (bool(setting("craft_de", str(st.query_params.get("de", "")) == "1")), de_salv)
    c.known_vendor = [n for n in CR.VENDOR_REAGENTS if n.lower() in {v.lower() for v in CR.item_names(c.cin["items"]).values()}]
    c.vadd = CR.parse_names(setting("craft_vadd", str(st.query_params.get("vadd", ""))))
    c.drop_default = [n for n in CR.parse_names(st.query_params.get("vdrop", "")) if n in c.known_vendor]
    c.vdrop = list(setting("craft_vdrop", c.drop_default))
    c.vend = CR.vendor_items(c.cin["items"], c.vadd, c.vdrop)
    c.mode = setting("craft_mode", CR.PROFIT)
    c.batch = max(int(setting("craft_batch", 1) or 1), 1) if setting("craft_batch_mode", "suggested") == "mine" else None
    c.cap = (float(setting("craft_cap_mult", 2.0) or 2.0), float(setting("craft_cap_days", 2.0) or 2.0)) if setting("craft_cap", False) else None
    c.hist, c.days = CR.history(c.cin["daily"], HOUSE)
    c.hist = CR.with_gear(c.hist, c.days, load("gear_daily", HOUSE))
    c.book_now = load("book_now", HOUSE)
    c.book_all = CR.book_with_gear(c.book_now, load("gear_now", HOUSE))
    c.ct = craft_table_for(HOUSE, CUT, tuple(c.vadd), tuple(c.vdrop), tuple(c.mine), c.mode, c.batch, c.cap, c.de_args, craft_stamp(c.cin, HOUSE)) if len(c.book) else pd.DataFrame()
    _CRAFTING.append(c)
    return c


def disenchant_bargains(cin: dict, margin: float):
    """(table, material prices, material ids) of the gear listed under its disenchant value: the Disenchant tab and Right now."""
    gear, ids = DE.gear_table(cin["items"]), DE.material_ids(cin["items"])
    hist, _ = CR.history(cin["daily"], HOUSE)
    typ = hist.groupby("item_id")["price_day"].median() if len(hist) else pd.Series(dtype="float64")
    price = DE.lower_of(CR.now_prices(load("book_now", HOUSE)), typ)
    return DE.bargains(load("de_now", HOUSE), gear, DE.worth(DE.units(gear, ids, de_salv), price, CUT), margin, de_salv), price, ids


# ---------------------------------------------------------------- Right now (v0.7.89): the best of the other tabs, this hour
@tab("Right now")
def draw_now():
    c, top = crafting(), 10
    stamp = c.book_now["ts"].max() if len(c.book_now) and "ts" in c.book_now.columns else None
    st.write(f"The best things to do on this house right now, by the listings of **{lib.et_text(stamp) if stamp is not None else 'an unknown time'}**. New listings arrive about once an hour, so check the price in game first.")
    names = CR.item_names(c.cin["items"])

    def short(t: pd.DataFrame, list_name: str, names_of=None, exact: bool = True):
        t = t.head(top)
        show = t.drop(columns=["_id"])
        st.dataframe(gold_text(show), hide_index=True, **WIDE, column_config=column_config(show))
        auctionator_export(t if names_of is None else pd.DataFrame({"Item": names_of(t)}), list_name, exact)

    watched = WATCH["item"].get(HOUSE, [])
    if watched and len(buy_targets) and "great_g" in buy_targets.columns:
        low, aim = CR.now_prices(c.book_all), buy_targets.drop_duplicates("item_id").set_index("item_id")["great_g"]
        hits = [i for i in watched if low.get(i, float("nan")) <= aim.get(i, float("nan"))]
        if hits:
            st.success("On your watch list and at its stock-up price now: " + ", ".join(f"{names.get(i) or f'Item {i}'} ({lib.gsc(low[i])})" for i in hits))

    st.subheader("Buy and resell")
    bn = RN.buy_now(buy_targets, c.book_now, c.hist, SALES, CUT, names)
    if bn.empty:
        st.info("Nothing passes right now." if len(buy_targets) else "No buy targets for this house yet.")
    else:
        short(bn, f"WMD Now buy {HOUSE}")
        st.caption(f"Items under 1g at their weekly low that were dearer yesterday; {len(bn):,} pass, the best {min(len(bn), top)} are shown. 'Sells for about' = the lower of the week's middle price and yesterday's. "
                   "'Buy' is at most a quarter of what sells in a day, because others sell too. In our December test 71 to 81% of such a list made money after 3 days, and the lists as a whole made 56 to 117% of the "
                   "profit shown, so spread your gold. Dearer items are left out: there the same rule gained in one half of the month and lost in the other.")

    st.subheader("Craft and sell")
    if c.ct.empty:
        st.info("No recipe tables found.")
    else:
        cn = RN.craft_now(c.ct, c.vend, CR.NowBook(c.book_all), c.mine)
        if cn.empty:
            st.info("No craft makes a realistic profit right now.")
        else:
            rows = c.ct.set_index("recipe_id")
            short(cn, f"WMD Now reagents {HOUSE}", lambda t: CR.reagents_of(rows.loc[t["_id"]], c.cin["items"], c.vend.index))
            st.caption(("Your professions only. " if c.mine else "All professions: tick yours on the Crafting tab to see only what you can make. ") +
                       "'Realistic profit' counts on the lowest price of the last week. 'Make up to' is at most a quarter of what sells in a day, because others sell too. The list to copy holds the reagents.")

    st.subheader("Buy and disenchant")
    dn = disenchant_bargains(c.cin, 0.15)[0]
    if dn.empty:
        st.info("No gear is listed far enough under its disenchant value right now.")
    else:
        short(dn[["_id", "Item", "Quality", "Lowest listed (g)", "Pay at most (g)", "Listed at that price or less (units)", "Cost (g)", "Worth disenchanted (g)", "Profit (g)", "Note"]], f"WMD Now disenchant {HOUSE}", exact=False)
        st.caption(("An Arcane Salvager is counted, as set on the Disenchant tab. " if de_salv else "No Arcane Salvager is counted (set it on the Disenchant tab). ") + "Profit is for every unit listed at 'Pay at most' or less, and an average: single items swing a lot.")


# ---------------------------------------------------------------- Crafting (v0.7.63; v0.7.64 per craft; v0.7.67 buy-or-craft tree, gold per hour, batch; v0.7.89 the table near the top)
@tab("Crafting")
def draw_craft():
    c = crafting()
    cin, cbook, cregs, cbook_now, cvend, ct, mine, cmode, cbatch, ccap, ccut, de_args = c.cin, c.book, c.regs, c.book_now, c.vend, c.ct, c.mine, c.mode, c.batch, c.cap, CUT, c.de_args
    cprofs, chist, cdays, cbook_all = c.profs, c.hist, c.days, c.book_all
    if cin["error"]:
        st.warning(f"Could not load the crafting tables: {cin['error']}")
    if cbook.empty:
        st.info("No recipe tables found. The 'Forever tables' workflow writes them (tables/forever_recipes.csv.gz and tables/forever_reagents.csv.gz).")
    else:
        # your professions, the vendor list (both kept in the page address so a bookmark remembers them), the mode and the batch: crafting() reads these widgets by their keys
        t1, t2, t3 = st.columns([3, 2, 2])
        t1.multiselect("My professions (crafting a reagent is only considered for these)", cprofs, default=c.mine_default, key="craft_mine",
                       help="Tick every profession you can craft with, on any character. Saved in the page address: bookmark the page.")
        cquery = t2.text_input("Recipe or item contains", key="craft_query")
        only_mine = t3.checkbox("Only recipes I can craft", value=False, key="craft_only_mine", help="Uses 'My professions'.")
        hide_losers = t3.checkbox("Hide recipes that lose money", value=False, key="craft_hide_losers")
        with st.expander("Settings: disenchanting, vendor reagents, buy or craft, batch size"):
            if c.left_out:
                st.caption(f"Only recipes of WoW Forever. Blizzard's data also holds {c.left_out:,} recipes from Season of Discovery; none has ever turned up in Forever, so they are left out.")
            st.checkbox("I can disenchant", value=de_args[0] if "craft_de" not in st.session_state else False, key="craft_de",
                        help="Disenchanting then competes with the auction house and the vendor as the best way to sell a craft. 'Disenchant profit' is shown either way. Saved in the page address.")
            v1, v2 = st.columns(2)
            v1.text_input("Also bought from a vendor (item names, separated by commas)", value=str(st.query_params.get("vadd", "")), key="craft_vadd",
                          help="Reagents a vendor stocks without limit that the built-in list misses. They are priced at Forever's vendor price.")
            v2.multiselect("Not bought from a vendor", c.known_vendor, default=c.drop_default, key="craft_vdrop",
                           help="Remove an item from the built-in vendor list; it is then priced at the auction house.")
            b1, b2, b3 = st.columns([2, 2, 2])
            b1.radio("Buy or craft each reagent to get", [CR.PROFIT, CR.GPH], horizontal=True, key="craft_mode",
                     format_func=lambda m: {CR.PROFIT: "Most profit per craft", CR.GPH: "Most gold per hour"}[m],
                     help="Most profit: every reagent you can craft more cheaply than you can buy is crafted. Most gold per hour: crafting a reagent saves "
                          "gold but takes casting time; the choice that earns the most per hour of casting wins.")
            bmode = b2.radio("Batch size", ["suggested", "mine"], horizontal=True, key="craft_batch_mode",
                             format_func=lambda m: {"suggested": "Suggested", "mine": "My number"}[m],
                             help="Suggested: per recipe, the batch that makes the most total profit at the current listings (it stops where the next craft's "
                                  "reagents would cost more than one craft sells for). It does not know how fast you can sell: see 'Days to sell'.")
            if bmode == "mine":
                b2.number_input("Crafts at a time", 1, 100000, 1, 1, key="craft_batch")
            use_cap = b3.checkbox("Cap the batch at observed sales", value=False, key="craft_cap",
                                  help="Off by default: sales we see are a lower bound (a listing posted and sold inside one hour is in no snapshot), so a cap "
                                       "built on them cuts good crafts. On: an auction-house batch is cut to sales/day x multiplier x days.")
            if use_cap:
                k1, k2 = st.columns(2)
                k1.number_input("Multiplier on observed sales", 0.1, 100.0, 2.0, 0.5, key="craft_cap_mult")
                k2.number_input("Days of sales", 0.1, 60.0, 2.0, 0.5, key="craft_cap_days")
        try:
            st.query_params["de"] = "1" if de_args[0] else ""
            st.query_params["prof"] = ", ".join(mine)
            st.query_params["vadd"] = ", ".join(c.vadd)
            st.query_params["vdrop"] = ", ".join(c.vdrop)
        except Exception:
            pass
        bad_names = CR.unmatched_names(cin["items"], c.vadd)
        if bad_names:
            st.caption("No item with a vendor price matches: " + ", ".join(bad_names) + ". Check the spelling (it must match the item's name).")
        with st.expander("Filters: profession, where to sell, profit, sales"):
            c1, c2, c3 = st.columns([2, 2, 1])
            prof_sel = c1.multiselect("Profession", cprofs, key="craft_prof", help="Leave empty for all professions.")
            outlet = c2.radio("Sell to", ["any", "ah", "vendor", "de"], horizontal=True, key="craft_outlet",
                              format_func=lambda o: {"any": "Best of all", "ah": "Auction house", "vendor": "Vendor", "de": "Disenchant"}[o])
            de_only = c2.checkbox("Craft to disenchant: makes a profit that way and beats a vendor", value=False, key="craft_de_only",
                                  help="Every such recipe, even when the auction house pays more: useful for gear that rarely sells there. Best disenchant profit first.")
            min_profit = c3.number_input("Realistic profit at least (g)", -100000.0, 100000.0, None, 0.1, key="craft_min_profit", placeholder="any",
                                         help="Empty = every recipe, the ones that lose money included (they sort to the bottom).")
            d2, d3 = st.columns(2)
            min_pays = d2.slider("Profitable on at least this share of days (%)", 0, 100, 0, 10, key="craft_min_pays") / 100.0
            min_sold = d3.number_input("Auction house sales at least (units/day)", 0.0, 100000.0, 0.0, 1.0, key="craft_min_sold",
                                       help="Removes every recipe whose crafted item sells fewer units a day on this auction house (no sales seen = none).")
            vendor_pass = d3.checkbox("Keep crafts sold to a vendor", value=False, key="craft_vendor_pass",
                                      help="A vendor buys everything, so a vendor craft needs no auction house sales; tick to keep them when filtering by sales.")
            hide_vendor = d2.checkbox("Hide recipes that need a vendor-bought reagent", value=False, key="craft_hide_vendor")
        if hide_losers:
            min_profit = max(float(min_profit), 0.0) if min_profit is not None else 0.0
        if not cdays:
            st.info("No daily price history for this house yet (the 'Forever daily tables' workflow writes it), so only vendor-only recipes can be priced.")
        profs_shown = [p for p in (prof_sel or cprofs) if p in mine] if only_mine else prof_sel
        if only_mine and not profs_shown:
            st.info("Tick your professions under 'My professions' to use 'Only recipes I can craft'.")
        cview = CR.craft_view(ct, profs_shown if not (only_mine and not profs_shown) else ["-"], outlet, min_profit, min_pays, min_sold,
                              vendor_reagents=not hide_vendor, query=cquery, vendor_pass=vendor_pass, disenchant=de_only)
        st.caption("Per craft, best realistic profit first: what you would still make if the price fell to its lowest of the week before you sold. Click a recipe for its plan, reagents and stock-up prices.")
        if cview.empty:
            st.info("No recipe passes these filters.")
        else:
            csel = pick_row(cview, "craft_table")
            shown_t = ct.set_index("recipe_id").loc[cview["_id"]].reset_index()
            auctionator_export(pd.DataFrame({"Item": CR.reagents_of(shown_t, cin["items"], cvend.index)}), f"WMD Craft reagents {HOUSE}")
            if csel is not None:
                r = cview[cview["_id"] == csel].iloc[0]
                prefix = f"craft_ovr_{csel}_"
                ovr = {}
                for k, v in list(st.session_state.items()):
                    if str(k).startswith(prefix) and v in (CR.BUY, CR.CRAFT):
                        try:
                            ovr[int(str(k)[len(prefix):])] = v
                        except ValueError:
                            pass
                row_batch = int(r["Batch"]) if pd.notna(r["Batch"]) else 1
                most = ct.set_index("recipe_id").at[csel, "batch_most"]
                bd = CR.breakdown(csel, cbook, cregs, cin["items"], chist, cdays, cbook_all, ccut, cvend, buy_targets, cin["times"], mine, cmode, ovr,
                                  max(row_batch, 1) if (cbatch is not None or ccap) else None, most, CR.disenchanting(cin["items"], *de_args))
                st.markdown(f"**{r['Item crafted']}**")
                watch_toggle("recipe", csel, "craft")
                if r["Sell to"] == CR.AH:
                    st.caption(WL.post_text(post_row(int(ct.set_index("recipe_id").at[csel, "crafted_item_id"]))))
                real = ct.set_index("recipe_id").loc[csel]
                st.caption(CR.realistic_text(real["sells_real"], real["profit_real"]))
                st.caption(CR.plan_text(bd["cycles"], bd["craft_s"], bd["gph"]))
                st.caption(CR.batch_text(bd["batch"], bd["batch_profit"], cbatch is None and not ccap, pd.notna(most) and bd["batch"] == most))
                if bd["choices"]:
                    st.markdown("**Buy or craft** (Auto follows the mode above; your choice applies wherever the item appears in this recipe)")
                    cols = st.columns(min(len(bd["choices"]), 4))
                    for n, (i, name, planned) in enumerate(bd["choices"]):
                        cols[n % len(cols)].selectbox(f"{name} (now: {planned})", [CR.AUTO, CR.BUY, CR.CRAFT], key=f"{prefix}{i}")
                if len(bd["steps"]):
                    st.dataframe(gold_text(bd["steps"]), hide_index=True, **WIDE, column_config=column_config(bd["steps"]))
                st.caption(CR.headroom_text(bd["headroom"]))
                st.dataframe(gold_text(bd["reagents"]), hide_index=True, **WIDE, column_config=column_config(bd["reagents"]))
                st.caption("What you buy. Prices are per unit; 'Current price' = the cheapest 20 units now (one craft), 'Batch price now' = the average when "
                           "buying the whole batch up the listings. Stock-up price = this reagent's 'great' Buy target on this house: buy more than today's need at or below "
                           "it; the chance says how often it showed up within 3 days. Max price = the most you can pay with every auction house reagent at the same "
                           "markup over typical and still break even (the vendor reagents are paid first). A vendor reagent always costs its vendor price.")
                st.dataframe(gold_text(bd["selling"]), hide_index=True, **WIDE, column_config=column_config(bd["selling"]))
                if bd["cooldown_s"] > 0:
                    st.caption("This recipe has a cooldown: gold per hour only holds for the crafts the cooldown allows.")
        if len(ct):
            priced = ct[ct["profit_typ"].notna()]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Recipes priced", f"{len(priced):,} of {len(ct):,}")
            m2.metric("Realistic profit above zero", f"{int((priced['profit_real'] > 0).sum()):,}", help=f"On a typical day {int((priced['profit_typ'] > 0).sum()):,} would make money.")
            m3.metric("Vendor is the better outlet", f"{int(((priced['best'] == CR.VENDOR) & (priced['profit_typ'] > 0)).sum()):,}")
            m4.metric("Crafting a reagent yourself", f"{int((priced['cycles'] > 1).sum()):,}", help="Recipes whose plan crafts at least one reagent.")
        with st.expander("What the columns mean"):
            st.write("What every recipe earns on this house, per craft, from the last week of prices. Each reagent is bought or, with a profession you have, crafted "
                     "(whichever the mode in the settings prefers); reagents cost the average of their cheapest 20 units, vendor reagents their vendor price; what the recipe makes "
                     "sells at its lowest listing (after the cut) or to a vendor (no cut), whichever pays more.")
            st.caption("'Realistic profit' = the sale at the lowest daily price of the last week (or the price now, when that is lower), less what the reagents cost now. Prices move before you sell, and "
                       "the crafts that look best are often the ones whose price is briefly high: in our test on December prices the best crafts by typical profit kept 66 to 81% of it a day "
                       "later and 56 to 70% after three days; by realistic profit nearly all of it, and 88%. An item can still fall further.")
            if cdays:
                now_when = lib.et_text(cbook_now["ts"].max()) if len(cbook_now) and "ts" in cbook_now.columns else "unknown"
                st.caption(f"Typical = the middle value over the last {len(cdays)} days with prices ({cdays[0]} to {cdays[-1]}, US Eastern days; today is not in it yet). "
                           f"'Profitable days' = on how many of those days the craft made money. 'Profit now' and 'Current Price Conditions' use the hourly listings as of "
                           f"{now_when}, for ONE craft (the reagents' cheapest 20 units). 'Batch profit now' = the whole batch at the current listings, buying up the "
                           f"listings. 'Cycles' = presses of Create per craft, the reagents you craft included; 'Gold/hour, typical' = typical profit per hour of "
                           f"casting (Forever's own cast times; buying, mailing and posting not counted). Auction house cut on this house: {ccut:.0%} (checked in game Dec 1).")
                if chist["sold_high_day"].notna().any():
                    st.caption("Gear sales are an estimate. Blizzard does not say whether a listing was bought or taken down, so this is a count of listings that left the way sold ones do. Checked against about 1,300 real trades, 'Sold/day' saw a little under half of them and the 'cautious count' about one in seven, so gear can sell better than shown. "
                               "It counts all sellers together, not your share. A suggested batch of gear is held to one day of it, so start smaller: every piece needs its own buyer. What sells nothing on a typical day is listed below everything profitable that does sell: its profit is only an asking price. Gear that was not listed on enough days keeps its vendor price.")
                if ct["de_value_typ"].notna().any():
                    st.caption("'Disenchant profit' = what the craft's dust, essences, shards or crystals sell for after the cut, less the cost to craft. It is an average: the odds were checked against about "
                               "1,400 real disenchants on Forever, but single items swing a lot. Epics count as one Nexus Crystal, which nobody has confirmed. " +
                               ("An Arcane Salvager is counted: up to one more dust or essence from green gear, nothing extra from blue; one is taken off each batch of green gear that is sold disenchanted. " if de_salv else "No Arcane Salvager is counted (set it on the Disenchant tab). ") +
                               "'Not checked' = the item is not in the game files and was never seen listed here, so try one before making more; such a craft is never picked as 'Disenchant' by itself. "
                               "When disenchanting is the best sale, 'Sold/day' = how many of the item a day the sales of its main material would take.")
            if cin["times"].empty:
                st.caption("No craft times stored yet (the 'Forever craft times' workflow writes them): every recipe uses its profession's typical time or 3 seconds.")
        unp = CR.craft_view(ct, prof_sel, unpriced=True, query=cquery)
        with st.expander(f"Recipes that cannot be priced yet ({len(unp):,})"):
            st.dataframe(unp.drop(columns=["_id"]), hide_index=True, **WIDE)
    st.subheader("Vendor flips")
    vf = CR.vendor_flips(cbook_now, cin["items"])
    st.write("Items listed on this auction house for less than a vendor pays for them: buy the units under the vendor price and sell them to any vendor. No crafting, no cut. "
             "From the hourly listings, so they may be gone already.")
    if vf.empty:
        st.info("Nothing is listed under its vendor price right now.")
    else:
        st.dataframe(gold_text(vf), hide_index=True, **WIDE, column_config=column_config(vf))
        auctionator_export(vf, f"WMD Vendor flips {HOUSE}")
    st.caption("Vendor prices are Forever's own (from Blizzard's item data); compare one or two with a vendor in game.")


# ---------------------------------------------------------------- Disenchant (v0.7.83): gear listed for less than its materials sell for
@tab("Disenchant")
def draw_de():
    st.write("Weapons and armor listed on this house for less than their dust, essences, shards or crystals sell for. Buy at or under 'Pay at most', disenchant, sell the materials.")
    cin = load_craft_inputs()
    de_gear, de_ids, de_book = DE.gear_table(cin["items"]), DE.material_ids(cin["items"]), load("de_now", HOUSE)
    e1, e2, e3 = st.columns(3)
    de_margin = e1.slider("Profit over what you pay, at least (%)", 0, 100, 15, 5, key="de_margin", help="Sets 'Pay at most'. Some room is wise: the odds are averages and material prices move.") / 100.0
    salv = e2.checkbox("I use an Arcane Salvager", value=DE_SALV_Q, key="de_salv", help="The camp item that makes disenchanting more efficient (Enchanting 140). Sit by the fire for a minute; the buff lasts an hour. "
                       "Counted over about 1,000 disenchants: green gear gives up to one more dust or essence (1-2 becomes 1-3, 2-5 becomes 2-6). Shards stay the same, so blue gear gains nothing.")
    try:
        st.query_params["salv"] = "1" if salv else ""
    except Exception:
        pass
    de_qual = e1.multiselect("Quality", [DE.UNCOMMON, DE.RARE, DE.EPIC], key="de_quality", help="Leave empty for all.")
    de_query = e2.text_input("Item contains", key="de_query")
    de_sure = e3.checkbox("Hide what is not confirmed", value=False, key="de_sure", help="Epics: nobody has confirmed how many crystals they give.")
    dcut = HFL.FEES["neutral_cut"] if (HMAP.get(HOUSE) or {}).get("faction") == "neutral" else HFL.FEES["faction_cut"]
    dhist, _ = CR.history(cin["daily"], HOUSE)
    de_typ = dhist.groupby("item_id")["price_day"].median() if len(dhist) else pd.Series(dtype="float64")
    de_price = DE.lower_of(CR.now_prices(load("book_now", HOUSE)), de_typ)
    if de_gear.empty or not de_ids:
        st.info("No item data found. The 'Forever tables' workflow writes it (tables/forever_items.csv.gz).")
    elif de_book.empty:
        st.info("No gear listings stored for this house yet. The next refresh with new auction data writes them (about once an hour).")
    else:
        dt = DE.bargains(de_book, de_gear, DE.worth(DE.units(de_gear, de_ids, salv), de_price, dcut), de_margin, salv)
        dt = dt[(dt["Quality"].isin(de_qual) if de_qual else True) & dt["Item"].astype(str).str.lower().str.contains(de_query.strip().lower(), regex=False) & ((dt["Note"] == "") | (not de_sure))]
        if dt.empty:
            st.info("Nothing is listed far enough under its value right now.")
        else:
            salv_cost = DE.salvager_cost(de_ids, de_price) if salv and (dt["Quality"] == DE.UNCOMMON).any() else 0.0
            n1, n2, n3 = st.columns(3)
            n1.metric("Gear at or under 'Pay at most'", f"{int(dt['Listed at that price or less (units)'].sum()):,}")
            n2.metric("Gold needed to buy it all", lib.gsc(float(dt["Cost (g)"].sum())))
            n3.metric("Profit if all materials sell", lib.gsc(float(dt["Profit (g)"].sum()) - (salv_cost if salv_cost == salv_cost else 0.0)),
                      help="After the cut" + (", less the materials of one Arcane Salvager." if salv else "."))
            dshow = dt.drop(columns=["_id"])
            st.dataframe(gold_text(dshow), hide_index=True, height=520, **WIDE, column_config=column_config(dshow))
            auctionator_export(dt, f"WMD Disenchant {HOUSE}", exact=False)
        st.caption(f"Listings as of {lib.et_text(de_book['ts'].max())}. About half of such bargains are gone by the next hourly snapshot, so check the live price. Worth = the average materials at the lower of "
                   f"their price now and their typical price, after the {dcut:.0%} cut.")
        st.caption("Every value is an average, and single items swing a lot around it. The odds were checked against about 1,400 real disenchants on Forever; few of those were greens of item level 31 to 40 or 56 and up, or blues under 56. Epics count as one Nexus Crystal, which nobody has confirmed.")
    if de_ids:
        with st.expander("What gear turns into, and what that is worth here"):
            ot = DE.odds_table(de_ids, de_price, dcut, salv)
            st.dataframe(gold_text(ot), hide_index=True, **WIDE, column_config=column_config(ot))
            st.caption("By item level, not the level needed to wear it. Gear the game files mark as not disenchantable (enchanter-made wands, most PvP rewards) is left out everywhere.")

# ---------------------------------------------------------------- Watch list (v0.7.72: kept in the page address)
@tab("Watch list")
def draw_watch():
    st.write(f"The items and recipes you watch on house {HOUSE}. Tick 'Watch this item' in any item's details (Market, Buy targets, Flips) or 'Watch this recipe' "
             "in a recipe's breakdown on the Crafting tab, or add an item below. Each house has its own list.")
    cin = load_craft_inputs()
    wnames = CR.item_names(cin["items"])
    if wnames:
        by_name = {}
        for i, n in sorted(wnames.items(), key=lambda x: x[1].lower()):
            by_name.setdefault(f"{n} ({i})", i)

        def add_watched():
            choice = st.session_state.get(f"watch_add_{HOUSE}")
            if choice in by_name:
                watch_save("item", WL.toggle(WATCH["item"], HOUSE, by_name[choice], True))
            st.session_state[f"watch_add_{HOUSE}"] = "(choose an item)"            # the box empties itself, so a later 'Stop watching' is not undone
        st.selectbox("Add an item to watch (type to search)", ["(choose an item)"] + list(by_name), index=0, key=f"watch_add_{HOUSE}", on_change=add_watched)
    wi, wr = WATCH["item"].get(HOUSE, []), WATCH["recipe"].get(HOUSE, [])
    st.subheader("Watched items")
    if not wi:
        st.info("No items watched on this house yet.")
    else:
        wd = cin["daily"]
        wd = wd[(wd["house"].astype(int) == int(HOUSE))] if len(wd) else wd
        if len(wd) and "hours" in wd.columns:
            wd = wd[pd.to_numeric(wd["hours"], errors="coerce").fillna(0) >= CR.MIN_DAY_HOURS]
            wd = wd[wd["day"].astype(str).isin(sorted(wd["day"].astype(str).unique())[-CR.DAYS:])]
        wsold, wgear = SALES, load("gear_daily", HOUSE)                                             # v0.7.88: gear has its own tables
        if len(wgear) and len(wd):
            wgear = wgear[wgear["item_id"].isin(wi) & wgear["day"].astype(str).isin(set(wd["day"].astype(str))) & (pd.to_numeric(wgear["hours"], errors="coerce") >= CR.MIN_DAY_HOURS)]
            gsold = wgear.groupby("item_id")["sold_high_day"].median()
            wsold = gsold if wsold is None else gsold.combine_first(wsold)
            wd = pd.concat([wd[~wd["item_id"].isin(set(wgear["item_id"]))], wgear], ignore_index=True)
        _, wvsell = CR.vendor_prices(cin["items"])
        wv = WL.items_view(wi, wnames, wd, CR.now_prices(CR.book_with_gear(load("book_now", HOUSE), load("gear_now", HOUSE))), buy_targets, wsold, post_when, wvsell)
        st.dataframe(gold_text(wv.drop(columns=["_id"])), hide_index=True, **WIDE, column_config=column_config(wv.drop(columns=["_id"])))
        st.caption("Typical = the middle of the last week's daily lowest prices; Price now = the lowest listing this hour. Stock-up price = the item's 'great' Buy "
                   "target on this house, with how often it showed up within 3 days; 'Buy now' = it is listed at or under that price now. When to post = the hours "
                   "its price reliably runs higher (US Eastern), or 'no reliable hour'. Gear has no stock-up price and no hours; its sales are the same estimate as on the Crafting tab.")
        if wv["Buy now"].any():
            auctionator_export(wv[wv["Buy now"]], f"WMD Watch buy now {HOUSE}")
        watch_stop("item", WL.labels(wv["_id"], wv["Item"]))
    st.subheader("Watched recipes")
    if not wr:
        st.info("No recipes watched on this house yet (tick 'Watch this recipe' in a recipe's breakdown on the Crafting tab).")
    else:
        cs = crafting()
        rv, gv = WL.recipes_view(wr, cs.ct, CR.NowBook(cs.book_all), buy_targets, post_when, wnames, cs.vend.index)
        if rv.empty:
            st.info("The watched recipes are not in the Crafting table (no recipe tables loaded, or they cannot be priced).")
        else:
            st.dataframe(gold_text(rv.drop(columns=["_id"])), hide_index=True, **WIDE, column_config=column_config(rv.drop(columns=["_id"])))
            st.caption("Profit, batch and the buy-or-craft plan follow your settings on the Crafting tab (professions, mode, batch). 'Reagents at stock-up price now' "
                       "counts the bought reagents listed at or under their 'great' Buy target this hour.")
            if len(gv):
                st.dataframe(gold_text(gv), hide_index=True, **WIDE, column_config=column_config(gv))
                if gv["Buy now"].any():
                    auctionator_export(gv[gv["Buy now"]].rename(columns={"Reagent": "Item"}), f"WMD Watch reagents {HOUSE}")
            watch_stop("recipe", WL.labels(rv["_id"], rv["Item crafted"]))
    st.caption("Your lists live in this page's address: bookmark the page to keep them. Sharing the link gives the other person a copy of your lists.")

# ---------------------------------------------------------------- Forecasts
@tab("Forecasts")
def draw_forecasts():
    ledger = get_ledger()
    cnt = lib.ledger_counts(ledger)
    if len(fc_now):
        age = lib.now_age(fc_now)
        st.markdown(f"**The newest forecast** (made {lib.et_text(fc_now['made_at'].max())}, renewed every 6 hours)")
        if age > lib.FORECAST_STALE_HOURS:
            st.warning(f"This forecast is {age:.0f} hours old, so a run was missed. Prices here move within hours: treat it as out of date.")
        f1, f2, f3 = st.columns(3)
        fc_hz_all = sorted(int(h) for h in fc_now["horizon"].unique())
        fc_hz = f1.selectbox("Looking ahead", fc_hz_all, index=min(1, len(fc_hz_all) - 1), format_func=lambda h: lib.HORIZON_NAME.get(int(h), f"{int(h)} days"), key="fc_now_horizon")
        if fc_hz not in fc_hz_all:
            fc_hz = fc_hz_all[0]
        fc_q = f2.text_input("Name or ID contains", key="fc_now_query")
        fc_min = f3.number_input("Price at least (gold)", min_value=0.0, value=0.0, step=1.0, key="fc_now_min")
        fv = lib.now_view(fc_now, dict(zip(items["item_id"].astype(int), items["name"])) if len(items) else {}, fc_hz, str(fc_q or ""), float(fc_min or 0))
        fc_pick = pick_row(fv, "fc_now_table")
        st.caption("Chance 10% cheaper / higher: how likely the price is to touch 10% under / over the price now at some point in that time. An item can have a high chance of both: many prices "
                   "here swing both ways every day. Guess and range are for the middle price of the last of those days. "
                   "If you need it: 'wait' is said from an 80% chance of 10% off, 'buy now' under 50%; in between it is close: waiting usually gets the 10%, but the misses cost more. Tested on 19 December days the model had not seen "
                   "(3 days ahead): waiting when it said wait was cheaper 94% of the time, about 7% less on average; waiting when it said buy now cost about 17% more on average. Waiting means looking every hour or so, and paying the going price if 10% off never comes. 'Price now' is what the cheapest 15% of the units cost, so it can sit a little above "
                   "the lowest listing.")
        if fc_pick is not None:
            item_detail(fc_pick, "fcnow")
        st.divider()
    if not cnt["made"]:
        if len(fc_now):
            st.info("The record starts with the next midnight forecast: each one is written down, then graded when its days are over.")
        else:
            st.info("Forecasts are not built for WoW Forever yet. They appear here, and on each item's price chart, once the 'Forever forecasts' job has run.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Forecasts recorded", f"{cnt['made']:,}")
        m2.metric("Items forecast", f"{cnt['items']:,}")
        m3.metric("Graded so far", f"{cnt['graded']:,}")
        m4.metric("Waiting for their day", f"{cnt['waiting']:,}")
        st.caption(f"Every forecast is written down with its ranges BEFORE the day happens, then graded against the day's real middle price "
                   f"(US Eastern days). Only the midnight forecasts go on this record. Guesses were made after days {cnt['first_origin']} to {cnt['last_origin']}"
                   + (f"; the latest day graded so far is {cnt['last_target']}." if cnt["last_target"] else "."))
        board = lib.ledger_scoreboard(ledger)
        if not board["graded"]:
            st.info("Nothing is graded yet. A forecast is graded at the first midnight after its day: 1-day forecasts a day later, 3-day forecasts after three days, "
                    "7-day forecasts after a week. The scoreboard fills in by itself.")
            wt = board["waiting"]
            if len(wt):
                wdf = pd.DataFrame({"Looking ahead": [lib.HORIZON_NAME.get(int(h), f"{int(h)} days") for h in wt["horizon"]], "Forecasts waiting": wt["rows"].astype(int).to_numpy(),
                                    "Items": wt["items"].astype(int).to_numpy(), "First day due": wt["first_target"].to_numpy(), "Last day due": wt["last_target"].to_numpy()})
                st.dataframe(wdf, hide_index=True, **WIDE, column_config={c: st.column_config.NumberColumn(c, format="%d") for c in ("Forecasts waiting", "Items")})
        else:
            ovr = board["overall"]
            ov = lib.score_table(ovr)
            st.markdown("**Scoreboard: every graded forecast so far**")
            st.dataframe(gold_text(ov), hide_index=True, **WIDE, column_config=score_config(ov))
            st.caption("Typical miss: how far the real price was from the guess, in percent (the middle case; half the cases missed by less). Closer than staying put?: below 1.00 means "
                       "that method's guesses were closer than simply assuming the price stays where it was, over exactly the same cases; 'Stays put' is 1.00 by definition. "
                       "Inside 50% / 80% range: should be near 50 and 80. Much lower means the ranges are too narrow, much higher means they are wider than they need to be. "
                       f"A row with under {lib.MIN_TRUST_CASES} cases is a first look, not a verdict.")
            hz_all = [int(h) for h in sorted(ovr["horizon"].unique())]
            hname = lambda h: lib.HORIZON_NAME.get(int(h), f"{int(h)} days")

            def bars(col, title, target):
                f = go.Figure()
                for m in lib.METHODS:
                    s1 = ovr[ovr["method"] == m]
                    if s1.empty:
                        continue
                    f.add_trace(go.Bar(x=[hname(h) for h in s1["horizon"]], y=(s1[col] * 100.0).tolist(), name=lib.METHOD_NAME[m], marker_color=lib.METHOD_COLOR[m],
                                       customdata=s1["cases"].tolist(), hovertemplate="%{y:.1f}% (%{customdata} cases)<extra></extra>"))
                f.add_trace(go.Scatter(x=[hname(h) for h in hz_all], y=[target] * len(hz_all), mode="lines", line=dict(dash="dash", color="#B5483A"),
                                       name=f"target {target}%", hovertemplate=f"target {target}%<extra></extra>"))
                f.update_layout(title=title, height=340, barmode="group", yaxis=dict(range=[0, 100], title="%"), margin=dict(l=10, r=10, t=40, b=10),
                                legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0))
                return f
            a, b = st.columns(2)
            a.plotly_chart(bars("hit50", "Real price inside the 50% range (should be near 50%)", 50), **WIDE, key="fc_bars50")
            b.plotly_chart(bars("hit80", "Real price inside the 80% range (should be near 80%)", 80), **WIDE, key="fc_bars80")

            hz = st.selectbox("Accuracy as it comes in, looking ahead", hz_all, format_func=hname, key="fc_horizon")
            if hz not in hz_all:
                hz = hz_all[0]
            ot = lib.accuracy_over_time(ledger, int(hz))

            def running(col, title, target, label):
                f = go.Figure()
                for m in lib.METHODS:
                    s1 = ot[ot["method"] == m]
                    if s1.empty:
                        continue
                    f.add_trace(go.Scatter(x=pd.to_datetime(s1["target_day"]), y=s1[col], mode="lines+markers", name=lib.METHOD_NAME[m], line=dict(color=lib.METHOD_COLOR[m]),
                                           customdata=s1["cases"].tolist(), hovertemplate=label + " after %{customdata} graded cases<extra></extra>"))
                if len(ot):
                    x = pd.to_datetime(ot["target_day"])
                    f.add_trace(go.Scatter(x=[x.min(), x.max()], y=[target, target], mode="lines", line=dict(dash="dash", color="#B5483A"), name="target", hoverinfo="skip"))
                f.update_layout(title=title, height=340, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="left", x=0))
                return f
            a, b = st.columns(2)
            a.plotly_chart(running("inside80", f"Share inside the 80% range, running total ({hname(hz)} ahead)", 80, "%{y:.1f}% inside"), **WIDE, key="fc_run80")
            b.plotly_chart(running("vs_naive", f"Closer than staying put? Running ratio, below 1.00 is better ({hname(hz)} ahead)", 1.0, "ratio %{y:.2f}"), **WIDE, key="fc_runnaive")
            st.caption("Each point is the running total over every forecast whose day had arrived by that date, so early points move a lot and settle as cases accumulate.")
            with st.expander("By price level (the item's daily price when the guess was made)"):
                lvt = lib.score_table(board["levels"])
                st.dataframe(gold_text(lvt), hide_index=True, **WIDE, column_config=score_config(lvt))
                st.caption("Cheap items usually swing the most, so expect wider ranges and larger misses there.")

# ---------------------------------------------------------------- Confidence
@tab("Confidence")
def draw_confidence():
    days = load("confidence_days", HOUSE)
    s = TR.summary(days, 14)
    st.write("How far you can trust an item's numbers, judged by its own record: did its sales per day and its price stay close to what we showed, over the next 3 days?")
    if not s:
        st.info("No track record for this house yet. It is worked out once a day, right after the Forever daily tables. Until then the labels are the older, simpler ones, which look at the last 3 days only.")
    else:
        for col, x in zip(st.columns(3), TR.LABELS):
            held = f"their numbers held {s[x]['share']:.0%} of the time (last two weeks)" if s[x]["graded"] else "none checked yet"
            col.markdown(f"**<span style='color:{lib.CONF_COLOR[x]}'>{x}</span>: {s[x]['items']:,} items**<br>{held}", unsafe_allow_html=True)
        mix, held = TR.mix(days), TR.held_over_time(days)
        a, b = st.columns(2)
        fig = go.Figure()
        for x in TR.LABELS:
            m = mix[mix["tier"] == x]
            fig.add_trace(go.Scatter(x=m["day"], y=m["items"], name=x, stackgroup="one", line=dict(color=lib.CONF_COLOR[x])))
        fig.update_layout(title="Items by confidence label over time", height=340, margin=dict(l=10, r=10, t=40, b=10))
        a.plotly_chart(fig, **WIDE, key="conf_mix")
        fig = go.Figure()
        for x in TR.LABELS:
            m = held[held["tier"] == x]
            fig.add_trace(go.Scatter(x=m["day"], y=m["share"], name=x, line=dict(color=lib.CONF_COLOR[x])))
        fig.update_layout(title="How often the numbers held (last 7 days)", height=340, margin=dict(l=10, r=10, t=40, b=10), yaxis=dict(tickformat=".0%", range=[0, 1]))
        b.plotly_chart(fig, **WIDE, key="conf_held")
        st.caption(f"Data to {days['day'].iloc[-1]}. Renewed once a day. Each label was given before the days it is graded on.")
    need = TR.NEED
    st.markdown(f"""
**How labels are decided**
- Every day we compare an item's sales per day and price over the last 3 days with the 3 days that follow. The check **holds** when sales stay within {TR.SALES_X} times and the price within {TR.PRICE_X - 1:.0%}.
- **High**: at least {need["High"][0]} checks, and about two in three or more held.
- **Medium**: at least {need["Medium"][0]} checks, and about two in five or more held.
- **Low**: everything else, also items that are too new to judge.
- Only the checks of the last {TR.MEMORY} days count, so an item can lose its label when its market gets restless.

A High label means the numbers are steady. It does not prove the sales count itself: sales are estimates from hourly snapshots.
""")
    if "median_range_ratio" in hist:
        with st.expander("How wide the sales ranges are"):
            fig = go.Figure(go.Scatter(x=lib.to_et(hist["data_last_ts"]), y=hist["median_range_ratio"], line=dict(color="#2B4C59")))
            fig.update_layout(title="Median range width (high / low sales per day). Smaller = tighter error bars", height=340, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, **WIDE, key="conf_range")

draw_tabs()

# ---------------------------------------------------------------- Assumptions (footnote under every tab)
st.divider()
st.caption("**Assumptions behind every profit figure on this page.** " + " ".join(HFL.assumptions()))
report_failures()
