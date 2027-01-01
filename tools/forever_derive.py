"""Forever derive: the app's tables, one set per WoW Forever auction house (the same engine.derive the retail app was built on).

    python tools/forever_derive.py                      # report only: every house with data, the last 96 hours
    python tools/forever_derive.py --save               # store the tables in the Forever dataset
    python tools/forever_derive.py --houses 110,113,116 --save

For each house it loads that house's hourly commodity snapshots (never pooled with another house), runs engine.derive.derive with Forever settings, and adds
the latest order book by price level (book_now, for the House flips tab). Stored in the Forever dataset, one folder per house:
    engine/h<house>/items.parquet, item_hourly.parquet, profile.parquet, flips.parquet, shelves.parquet, calibration.parquet,
                    calibration_history.parquet (this run appended), book_now.parquet,
                    gear_now.parquet (v0.7.81: the newest listings of gear that recipes make or use, engine/forevergear.py),
                    de_now.parquet (v0.7.83: the newest listings of gear that can be disenchanted, up to 2.5x its value, disenchant.py)
    engine/houses.json   which houses were built, when, and their labels (ruleset, faction, confirmed or not) from engine/forevertables.py
One commit per house as it is built, then the houses list (v0.7.51: an upload failure loses that house only). It reads only the Forever dataset (HF_TOKEN; no Blizzard calls) and never deletes anything.
Sales figures are LOWER BOUNDS: a listing posted and sold inside one hour is in no snapshot.
"""
import argparse
import io
import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import disenchant as DE  # noqa: E402
from engine import __version__ as ENGINE_VERSION  # noqa: E402
from engine import forever as FV  # noqa: E402
from engine import forevergear as G  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.derive import DeriveConfig, DeriveInputs, derive, derive_inputs, extend_inputs  # noqa: E402
from engine.loader import HFStore  # noqa: E402
from engine.schema import COPPER_PER_GOLD  # noqa: E402
import forever_tables as FT  # noqa: E402

PREFIX = "engine"
HOUSES_KEY = f"{PREFIX}/houses.json"
TABLES = ("items", "item_hourly", "profile", "flips", "shelves", "calibration", "calibration_history", "book_now")
HISTORY_KEEP_DAYS = 60
# Forever settings. Retail's cut-offs were set for retail volumes (an item had to be able to sell 20 a day to be tracked, and under 500 a day counted as slow);
# Forever sells far fewer units, and our sales numbers are lower bounds, so the cut-offs are lower. Not calibrated: a first setting, shown in the report.
# ASSUMED auction house cut by house faction (Classic-era values, NOT yet checked on WoW Forever). The flip shelves of a house are worked out with its own cut;
# the app's House flips tab uses the same numbers (frontend houseflip.FEES; a test keeps them equal). Shown in the report and in the app's footnote.
AH_CUTS = dict(alliance=0.05, horde=0.05, neutral=0.15)
FOREVER_CFG = dict(window_hours=72.0, history_hours=96.0, flip_hours=96.0, min_daily_high=2.0, slow_daily_est=50.0, max_items=3000)


def key_for(house: int, table: str) -> str:
    return f"{PREFIX}/h{int(house)}/{table}.parquet"


def to_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def from_bytes(data) -> pd.DataFrame:
    if not data:
        return pd.DataFrame()
    try:
        return pd.read_parquet(io.BytesIO(data))
    except Exception:
        return pd.DataFrame()


def book_now(snap) -> pd.DataFrame:
    """The latest order book by price level: item_id, price_gold, quantity, listings (every item listed, not only tracked ones; the House flips tab buys from it)."""
    b = snap.book
    if b is None or b.empty:
        return pd.DataFrame(columns=["item_id", "price_gold", "quantity", "listings", "ts"])
    g = b.groupby(["item_id", "unit_price"]).agg(quantity=("quantity", "sum"), listings=("quantity", "size")).reset_index()
    g["price_gold"] = g["unit_price"] / COPPER_PER_GOLD
    g["ts"] = pd.Timestamp(snap.ts)
    return g[["item_id", "price_gold", "quantity", "listings", "ts"]].sort_values(["item_id", "price_gold"]).reset_index(drop=True)


def append_history(old: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    hist = pd.concat([old, cal], ignore_index=True) if old is not None and len(old) else cal.copy()
    hist = hist.drop_duplicates(subset=["data_last_ts", "engine_version"], keep="last")
    ts = pd.to_datetime(hist["data_last_ts"])
    return hist[ts > ts.max() - pd.Timedelta(days=HISTORY_KEEP_DAYS)].reset_index(drop=True)


def house_labels(houses) -> dict:
    """{house: {ruleset, faction, confidence}} from the code's house map (so a confirmed house never shows as unverified because a stored copy is old)."""
    m = T.house_map()["houses"]
    return {str(h): {k: m.get(str(h), {}).get(k) for k in ("ruleset", "faction", "confidence")} for h in houses}


def gear_ids(store) -> set:
    """The items recipes make or use (for gear_now); empty when the recipe tables are not stored."""
    return G.craft_ids(*(T.from_csv_gz(FT.read_key(store, T.KEYS[k]), k) for k in ("recipes", "reagents")))


def disenchantable(store) -> tuple:
    """(what each item disenchants into, the material ids) for de_now; (None, {}) when the item table is not stored."""
    data = FT.read_key(store, T.KEYS["items"])
    if not data:
        return None, {}
    items = T.from_csv_gz(data, "items")
    ids = DE.material_ids(items)
    u = DE.units(DE.gear_table(items), ids)
    return (u if len(u) else None), ids


def disenchant_now(f: tuple, u: pd.DataFrame, book: pd.DataFrame, usual: pd.Series) -> pd.DataFrame:
    """de_now from the newest hourly file: listings up to DE.KEEP_UP_TO x what the item is worth at the newest material prices (before the cut). A material that is not listed right now, common on
    the small neutral houses, counts at its usual price."""
    low = book.groupby("item_id")["price_gold"].min().combine_first(usual)
    ceiling = DE.worth(u, low, 0.0).dropna()
    df = G.read_hour(f[0], set(ceiling.index), [c for c in G.HOURLY_COLUMNS if c not in ("item", "variant_key", "time_left")])
    return DE.levels(df, G.hour_time(df, f[1]), ceiling)


def item_names(store) -> dict:
    data = FT.read_key(store, T.KEYS["items"])
    if not data:
        return {}
    try:
        t = pd.read_csv(io.BytesIO(data), compression="gzip", keep_default_na=False, na_values=[""])
        return {int(i): str(n) for i, n in zip(t["item_id"], t["name"]) if isinstance(n, str) and n}
    except Exception:
        return {}


def packed_share(sl) -> str:
    """'72 of 95': hours read from packed day files (the rest from hourly files)."""
    p = getattr(sl, "packs", None)
    if p is None:
        return "-"
    return f"{p.hours_from_packs} of {p.hours_from_packs + p.hours_from_files}"


def cause(e) -> str:
    """The error and what caused it (the Hub's own message is often only 'Error while uploading ...'), with the dataset's name blanked out."""
    parts, seen = [], set()
    while e is not None and id(e) not in seen and len(parts) < 4:
        seen.add(id(e))
        parts.append(f"{type(e).__name__}: {e}")
        e = e.__cause__ or e.__context__
    return FV.scrub(" <- ".join(parts))[:600]


def et(ts) -> str:
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert("America/New_York").strftime("%m-%d %H:%M") if pd.Timestamp(ts).tzinfo is None else \
        pd.Timestamp(ts).tz_convert("America/New_York").strftime("%m-%d %H:%M")


def compare_packs(args, store, houses, cfg, names, start, end, hours, base_reader=None, pack_reader=None):
    """REPORT ONLY: one house loaded three ways in the same run (hourly files; packed days; packed days with rows grouped by item like Blizzard's files), with the
    load and derive times of each and whether the tables are identical. Written for v0.7.58 after the first run with packs took 196 s of calc for house 110
    (91 s two days before from hourly files)."""
    lines = ["", "### compare: hourly files vs packed days (report only, nothing stored)"]
    for h in houses:
        lines.append(f"  house {h}:")
        lines.append(f"    {'loaded from':<34} {'snapshots':>9} {'from packs':>10} {'load s':>6} {'calc s':>6}  {'book row order (first item ids of an hour)':<44} tables")
        ref = None
        for label, use, by_item in (("hourly files", False, False), ("packed days", True, False), ("packed days, rows grouped by item", True, True)):
            t0 = time.time()
            hd = FV.load_house(store, h, start, end, kinds=("commodity",), on_error="skip", base_reader=base_reader, use_packs=use,
                               pack_reader=pack_reader, pack_sort_by_item=by_item)
            snaps = list(hd.commodity.snapshots)
            if snaps:
                snaps = [s for s in snaps if s.ts > snaps[-1].ts - pd.Timedelta(hours=hours)]
            t_load = time.time() - t0
            t1 = time.time()
            res = derive(snaps, cfg, names=names) if len(snaps) >= 3 else None
            t_calc = time.time() - t1
            order = list(snaps[len(snaps) // 2].book["item_id"].head(6)) if snaps else []
            same = "-"
            if res is not None:
                tables = {t: res[t].drop(columns=[c for c in ("run_ts",) if c in res[t].columns]).reset_index(drop=True) for t in ("items", "item_hourly", "shelves")}
                if ref is None:
                    ref, same = tables, "reference"
                else:
                    try:
                        for t in tables:
                            pd.testing.assert_frame_equal(ref[t], tables[t], obj=t)
                        same = "identical"
                    except AssertionError as e:
                        same = "DIFFERENT: " + str(e).splitlines()[0][:80]
            lines.append(f"    {label:<34} {len(snaps):>9} {packed_share(hd.commodity):>10} {t_load:>6.0f} {t_calc:>6.0f}  {str(order):<44} {same}")
            del hd, snaps, res
    return lines


# ------------------------------------------------------------------------------------------------ quick runs (v0.7.60)
# A full run keeps, per house, what derive worked out from the snapshots (the hour-by-hour sales comparisons, lowest price and units per hour) and the
# hour-of-day profiles and past-buyouts list, in a cache folder (GitHub's job cache in the workflow, not the dataset). A quick run loads only the snapshots
# since then, compares just the new hours, and redoes the per-item work on the newest book; a test shows its tables equal a full run's at the same hour.
QUICK_MAX_AGE_HOURS = 30.0        # a cache older than this is not extended (a full run rebuilds it)
HOURLY_STORE_EVERY_HOURS = 6.0    # a quick run stores item_hourly (the charts, the biggest table) at most this often; items, shelves, book_now and calibration every run
QUICK_TABLES = ("items", "shelves", "calibration", "calibration_history", "book_now")


def cfg_signature(cfg: DeriveConfig) -> str:
    return json.dumps({k: v for k, v in sorted(vars(cfg).items()) if k != "shelf"}, default=str, sort_keys=True) + "|" + json.dumps(vars(cfg.shelf), default=str, sort_keys=True)


def write_cache(cache_dir, house, inputs: DeriveInputs, profile_t, flips_t, meta: dict):
    d = os.path.join(cache_dir, f"h{int(house)}")
    os.makedirs(d, exist_ok=True)
    for name, df in (("intervals", inputs.intervals), ("fu", inputs.fu), ("profile", profile_t), ("flips", flips_t)):
        with open(os.path.join(d, f"{name}.parquet"), "wb") as fh:
            fh.write(to_bytes(df if df is not None else pd.DataFrame()))
    m = dict(meta, last_ts=str(pd.Timestamp(inputs.now)), snap_ts=[str(pd.Timestamp(t)) for t in inputs.snap_ts])
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=1)


def read_cache(cache_dir, house):
    """(inputs, profile, flips, meta) or (None, None, None, why)."""
    d = os.path.join(cache_dir or "", f"h{int(house)}")
    if not cache_dir or not os.path.exists(os.path.join(d, "meta.json")):
        return None, None, None, "no cache from an earlier run"
    try:
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        t = {}
        for name in ("intervals", "fu", "profile", "flips"):
            with open(os.path.join(d, f"{name}.parquet"), "rb") as fh:
                t[name] = from_bytes(fh.read())
        inputs = DeriveInputs(intervals=t["intervals"], fu=t["fu"], last_book=pd.DataFrame(), now=pd.Timestamp(meta["last_ts"]),
                              snap_ts=[pd.Timestamp(x) for x in meta["snap_ts"]])
        return inputs, t["profile"], t["flips"], meta
    except Exception as e:
        return None, None, None, f"cache unreadable ({type(e).__name__})"


# the parts of derive the profile reports on by name (engine functions); the three planned speed-ups map onto them
PROFILE_PARTS = [
    ("classify_series", "sales comparisons, hour by hour (speed-up 1: keep them between runs)"),
    ("_floors_and_units", "lowest price and units per item per hour"),
    ("profile", "hour-of-day profiles (speed-up 2: once a day)"),
    ("detect_flips", "past buyouts list (speed-up 2: add new events only)"),
    ("flag_spikes", "spike flags, per item (speed-up 3)"),
    ("flag_blips", "blip flags, per item (speed-up 3)"),
    ("price_bands", "typical price ranges, per item (speed-up 3)"),
    ("wall_report", "price walls, per item (speed-up 3)"),
    ("shelves_for_item", "flip shelves, per item (speed-up 3)"),
    ("aggregate_rates", "sales per day from the comparisons"),
    ("tsm_style_market_value", "market value, per item"),
]


def profile_houses(houses, store, cfg, names, start, end, hours, base_reader=None, pack_reader=None):
    """REPORT ONLY: derive for each chosen house under Python's profiler; prints the named parts and the top functions by own time."""
    import cProfile
    import pstats
    lines = ["", "### profile: where derive's calculation time goes (report only, nothing stored)"]
    for h in houses:
        t0 = time.time()
        hd = FV.load_house(store, h, start, end, kinds=("commodity",), on_error="skip", base_reader=base_reader, pack_reader=pack_reader)
        snaps = list(hd.commodity.snapshots)
        if snaps:
            snaps = [s for s in snaps if s.ts > snaps[-1].ts - pd.Timedelta(hours=hours)]
        t_load = time.time() - t0
        if len(snaps) < 3:
            lines.append(f"  house {h}: too few snapshots; skipped")
            continue
        listings = sum(len(s.book) for s in snaps) / len(snaps)
        pr = cProfile.Profile()
        t1 = time.time()
        pr.enable()
        res = derive(snaps, cfg, names=names)
        pr.disable()
        total = time.time() - t1
        st = pstats.Stats(pr)
        lines.append(f"  house {h}: {len(snaps)} snapshots, {listings:,.0f} listings an hour, {len(res['items']):,} items tracked; load {t_load:.0f} s, "
                     f"derive {total:.0f} s under the profiler (the profiler itself adds some time)")
        lines.append(f"    {'part':<24} {'seconds':>7} {'share':>6} {'calls':>7}  what it is")
        by_name = {}
        for (f, _, name), (cc, nc, tt, ct, _) in st.stats.items():
            if "engine" in f.replace("\\", "/"):
                by_name.setdefault(name, [0, 0.0])
                by_name[name][0] += nc
                by_name[name][1] = max(by_name[name][1], ct)
        for name, what in PROFILE_PARTS:
            if name in by_name:
                n, ct = by_name[name]
                lines.append(f"    {name:<24} {ct:>7.1f} {ct / max(total, 1e-9):>6.0%} {n:>7,}  {what}")
        lines.append("    top 15 functions by their own time (not counting what they call):")
        rows = sorted(((tt, nc, f, name) for (f, _, name), (cc, nc, tt, ct, _) in st.stats.items()), reverse=True)[:15]
        for tt, nc, f, name in rows:
            where = os.path.basename(f) if f else "?"
            lines.append(f"      {tt:>7.1f} s {nc:>10,} calls  {name} ({where})")
        del hd, snaps, res, pr, st
    return lines


def run(args, store, now=None, base_reader=None, commit=FT.hf_commit, pack_reader=None):
    now = now or datetime.now(timezone.utc)
    lines = []
    out = lines.append
    code = 0
    hours = float(args.hours)
    save = bool(getattr(args, "save", False))
    avail = FV.houses_in_store(store)
    if not avail:
        return dict(text="### forever derive\nThe sources file could not be read, so no house is known. Wrong dataset name, or a token without access to it.", code=1, files={}, houses=[])
    avail = [h for h in avail if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(args.houses, avail) if h in avail]
    cfg = DeriveConfig(**{**FOREVER_CFG, "window_hours": min(FOREVER_CFG["window_hours"], hours), "history_hours": hours, "flip_hours": hours})
    labels = house_labels(houses)
    end = now.date()
    start = end - timedelta(days=int(math.ceil(hours / 24.0)))
    out("### forever derive")
    out(f"run at {now.strftime('%Y-%m-%d %H:%M')} UTC; engine {ENGINE_VERSION}; last {hours:.0f} hours of each house; houses: {', '.join(map(str, houses)) or 'none'}; "
        + ("SAVE" if save else "REPORT ONLY (save = no)") + f"; mode {getattr(args, 'mode', 'full') or 'full'}")
    out(f"Forever settings (not calibrated): tracked if it could have sold {cfg.min_daily_high:g}+ a day; 'slow' under {cfg.slow_daily_est:g} a day; rates over the last {cfg.window_hours:g} h.")
    out("Sales are LOWER BOUNDS: a listing posted and sold inside one hour is in no snapshot.")
    out(f"Auction house cut (checked in game Dec 1), used for each house's flip shelves: Alliance and Horde {AH_CUTS['alliance']:.0%}, neutral {AH_CUTS['neutral']:.0%}.")
    if not houses:
        out("Nothing to do: no house to read.")
        return dict(text="\n".join(lines), code=1, files={}, houses=[])
    names = item_names(store)
    out(f"Item names: {len(names):,} known" + ("" if names else " (run the Forever tables workflow to store them)") + ".")
    if getattr(args, "profile", False):
        lines.extend(profile_houses(houses, store, cfg, names, start, end, hours, base_reader, pack_reader))
        return dict(text="\n".join(lines), code=0, files={}, houses=[], saved=[])
    if getattr(args, "compare_packs", False):
        lines.extend(compare_packs(args, store, houses, cfg, names, start, end, hours, base_reader, pack_reader))
        return dict(text="\n".join(lines), code=0, files={}, houses=[], saved=[])
    out("")
    out("### 1 houses")
    out(f"  {'house':>5} {'snapshots':>9}  {'first (ET)':<11} {'last (ET)':<11} {'items':>6} {'High':>5} {'Med':>5} {'Low':>5} {'flips':>6} {'shelves':>7} {'book items':>10} {'from packs':>10} {'run':>9} {'load s':>6} {'calc s':>6}")
    crafted, suffixes = gear_ids(store), G.suffix_names()
    try:
        de_units, _ = disenchantable(store)
    except Exception as e:
        de_units, code = None, 1
        out(f"  gear to disenchant: FAILED, the stored listings stay: {cause(e)}")
    mode = getattr(args, "mode", "full") or "full"
    now_naive = pd.Timestamp(now).tz_convert(None) if pd.Timestamp(now).tzinfo is not None else pd.Timestamp(now)
    cache_dir = getattr(args, "cache_dir", None)
    files, built, failed, saved, upload_failed = {}, {}, [], {}, []
    for h in houses:
        t0 = time.time()
        try:
            cut = AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), AH_CUTS["alliance"])
            hcfg = replace(cfg, shelf=replace(cfg.shelf, ah_cut=cut))
            sig = cfg_signature(hcfg)
            how, why_full, new_hours, store_hourly = "full", "", 0, True
            res = None
            if mode == "quick":
                kept, kprof, kflips, meta = read_cache(cache_dir, h)
                if kept is None:
                    why_full = meta
                elif meta.get("engine_version") != ENGINE_VERSION or meta.get("cfg") != sig:
                    why_full = "the cache was made by another engine version or other settings"
                elif now_naive - kept.now > pd.Timedelta(hours=QUICK_MAX_AGE_HOURS):
                    why_full = f"the cache is more than {QUICK_MAX_AGE_HOURS:.0f} hours old"
                else:
                    hd = FV.load_house(store, h, kept.now.date(), end, kinds=("commodity",), on_error="skip", base_reader=base_reader, pack_reader=pack_reader)
                    t_load = time.time() - t0
                    new = [s for s in hd.commodity.snapshots if s.ts >= kept.now]
                    if not new or pd.Timestamp(new[0].ts) != kept.now:
                        why_full = "the hour the cache ends on was not found in the files"
                    elif len(new) == 1:
                        out(f"  {h:>5} quick: no new hour since the last run ({et(kept.now)} ET); nothing to do")
                        continue
                    else:
                        t1 = time.time()
                        inputs = extend_inputs(kept, new, hcfg, keep_hours=hours)
                        res = derive(inputs=inputs, cfg=hcfg, names=names, reuse_profile=kprof, reuse_flips=kflips)
                        res["book_now"] = book_now(new[-1])
                        how, new_hours, snaps_n, first_ts, last_ts = "quick", len(new) - 1, len(inputs.snap_ts), inputs.snap_ts[0], new[-1].ts
                        stored = pd.Timestamp(meta.get("hourly_stored_ts") or "1970-01-01")
                        store_hourly = last_ts - stored >= pd.Timedelta(hours=HOURLY_STORE_EVERY_HOURS)
                        cache_meta = dict(engine_version=ENGINE_VERSION, cfg=sig, hourly_stored_ts=str(last_ts if store_hourly else stored))
                        cache_args = (inputs, kprof, kflips)
                        sl = hd.commodity
            if res is None:                          # full run (the default, or a quick run that could not use its cache)
                t0 = time.time()
                hd = FV.load_house(store, h, start, end, kinds=("commodity",), on_error="skip", base_reader=base_reader, pack_reader=pack_reader)
                t_load = time.time() - t0
                snaps = [s for s in hd.commodity.snapshots]
                if snaps:
                    last_ts = snaps[-1].ts
                    snaps = [s for s in snaps if s.ts > last_ts - pd.Timedelta(hours=hours)]
                if len(snaps) < 3:
                    out(f"  {h:>5} {len(snaps):>9}  too few snapshots in the last {hours:.0f} hours; skipped")
                    code = 1
                    continue
                t1 = time.time()
                inputs = derive_inputs(snaps, hcfg)
                res = derive(snaps, hcfg, names=names, inputs=inputs)
                res["book_now"] = book_now(snaps[-1])
                snaps_n, first_ts, last_ts = len(snaps), snaps[0].ts, snaps[-1].ts
                cache_meta = dict(engine_version=ENGINE_VERSION, cfg=sig, hourly_stored_ts=str(last_ts))
                cache_args = (inputs, res["profile"], res["flips"])
                sl = hd.commodity
                del snaps
            res["calibration_history"] = append_history(from_bytes(FT.read_key(store, key_for(h, "calibration_history"))), res["calibration"])
            it, cal = res["items"], res["calibration"].iloc[0]
            label = how if how == "full" and mode == "full" else (f"quick +{new_hours}" if how == "quick" else "full*")
            out(f"  {h:>5} {snaps_n:>9}  {et(first_ts):<11} {et(last_ts):<11} {len(it):>6} {int(cal.get('n_high', 0)):>5} {int(cal.get('n_medium', 0)):>5} "
                f"{int(cal.get('n_low', 0)):>5} {len(res['flips']):>6} {len(res['shelves']):>7} {res['book_now']['item_id'].nunique():>10} {packed_share(sl):>10} "
                f"{label:>9} {t_load:>6.0f} {time.time() - t1:>6.0f}")
            if why_full:
                out(f"        full run instead of quick: {why_full}")
            if cache_dir:
                write_cache(cache_dir, h, *cache_args, cache_meta)
            names_to_store = TABLES if how == "full" else QUICK_TABLES + (("item_hourly",) if store_hourly else ())
            mine = {}
            for k in names_to_store:
                df = res.get(k)
                # shelves and flips are stored even when empty (v0.7.60), so an old file cannot keep showing shelves that are gone
                if df is not None and (len(df) or k in ("shelves", "flips")):
                    mine[key_for(h, k)] = to_bytes(df)
            if crafted:                              # the newest gear listings (v0.7.81); a problem here costs the house's gear prices only, and the run is marked failed so it is reported
                try:
                    newest = G.newest_file(store, FV.source_name(h, False), now)
                    gn = G.now_of(newest, crafted, suffixes) if newest else []
                    if len(gn):
                        mine[key_for(h, "gear_now")] = to_bytes(gn)
                    if newest and de_units is not None:          # stored even when empty, so bargains that are gone do not stay on the Disenchant tab
                        mine[key_for(h, "de_now")] = to_bytes(disenchant_now(newest, de_units, res["book_now"], it.drop_duplicates("item_id").set_index("item_id")["band_p50"]))
                except Exception as e:
                    code = 1
                    out(f"        gear listings: FAILED, the stored ones stay: {cause(e)}")
            files.update(mine)
            built[h] = str(pd.Timestamp(last_ts))
            if save:                                 # each house is stored as soon as it is built: an upload failure loses that house only
                try:
                    commit(mine, f"forever derive: house {h} ({how})")
                    saved[h] = built[h]
                except Exception as e:
                    upload_failed.append(h)
                    code = 1
                    out(f"        house {h}: UPLOAD FAILED (the other houses are not affected): {cause(e)}")
            if sl.result.skipped:
                out(f"        {len(sl.result.skipped)} file(s) skipped (unreadable)")
            for key, why in (sl.packs.unreadable if sl.packs else []):
                out(f"        packed day not readable, read from its hourly files instead: {FV.scrub(key)} ({why})")
            del hd, res
        except Exception as e:                       # one house failing must not stop the others
            failed.append(h)
            code = 1
            out(f"  {h:>5} FAILED: {cause(e)}")
    # houses.json lists every house with stored tables: the ones stored now, plus earlier ones (kept as they were), so one failed house does not vanish from the app
    listed = dict(saved) if save else dict(built)
    if save:
        try:
            old = json.loads((FT.read_key(store, HOUSES_KEY) or b"{}").decode("utf-8")).get("built") or {}
            for k, v in old.items():
                listed.setdefault(int(k), v)
        except Exception:
            pass
    houses_file = None
    if listed:
        houses_file = json.dumps(dict(engine_version=ENGINE_VERSION, built={str(k): v for k, v in sorted(listed.items())}, labels=house_labels(sorted(listed)),
                                      as_of=now.strftime("%Y-%m-%d %H:%M UTC")), indent=1, sort_keys=True).encode("utf-8")
        files[HOUSES_KEY] = houses_file
    out("from packs = hours read from packed day files (one download per day) instead of hourly files; run = full, or quick +N (N new hours added to the kept work),")
    out("or full* (a quick run that had to rebuild, reason underneath); load s = downloading and reading; calc s = the derive itself.")
    out("")
    out("### 2 storing")
    total = sum(len(v) for v in files.values())
    out(f"  {len(files)} file(s), {FT.kb(total)} in all, for {len(built)} house(s)" + (f"; failed to build: {', '.join(map(str, failed))}" if failed else ""))
    if save:
        if saved and houses_file is not None:
            try:
                commit({HOUSES_KEY: houses_file}, "forever derive: houses list")
            except Exception as e:
                code = 1
                out(f"  houses list: UPLOAD FAILED: {cause(e)}")
        out(f"Saved {len(saved)} house(s), one commit each" + (f"; upload failed for: {', '.join(map(str, upload_failed))}" if upload_failed else "") + ".")
    elif files:
        out("Report only: nothing stored. Run again with save = yes to store them.")
    return dict(text="\n".join(lines), code=code, files=files, houses=sorted(built), saved=sorted(saved))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=96.0, help="hours of snapshots per house (default 96: rates use the last 72, charts show all of it)")
    ap.add_argument("--houses", default="all", help="all (default), or house numbers separated by commas")
    ap.add_argument("--save", action="store_true", help="store the tables (default: report only)")
    ap.add_argument("--mode", default="full", choices=["full", "quick"],
                    help="full (default): rebuild everything from the last --hours of snapshots; quick: extend the cache with the hours since the last run (falls back to full)")
    ap.add_argument("--cache-dir", default=None, dest="cache_dir", help="folder kept between runs (GitHub's job cache in the workflow) for quick runs")
    ap.add_argument("--profile", action="store_true", help="report only: show where derive's calculation time goes for the chosen houses (use --houses 110)")
    ap.add_argument("--compare-packs", action="store_true", dest="compare_packs",
                    help="report only: load the chosen houses from hourly files and from packed days, time both, check the tables match (use --houses 110)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_derive needs HF_TOKEN (write access to the Forever dataset to save).")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except SystemExit:
        raise
    except Exception as e:
        print(f"forever_derive failed: {FV.scrub(e)}")
        return 1
    print(r["text"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_derive.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
