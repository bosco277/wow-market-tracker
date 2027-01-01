"""Forever forecasts for the app (v0.7.77): the forecast lab's model, pointed at now.

The signals, the models, the ranges and the chances are engine/forecastlab.py's own (build_panel, fit_block), so what the app shows is exactly what the lab graded on unseen days.
Forecasts are made at four fixed US Eastern hours, the ones the lab tests: midnight, 6, noon and 18.

  forecast_now      the newest forecast, one row per item and horizon: price now, guess, 50% / 80% ranges, chance of 10%+ cheaper within / 10%+ higher in that many days
  forecast_ledger   the record: every MIDNIGHT forecast, written down before its days happen and graded when they are over (columns of lib.LEDGER_COLUMNS, plus the two chances and
                    what came of them). A row, once written, never changes its guess.

Prices are the DEPTH price (p15): what the cheapest 15% of the units cost, so one odd cheap listing does not count. Gold per unit.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import __version__
from . import forecastlab as L
from .daily import depth_prices, depth_units
from .derive import _floors_and_units
from .schema import COPPER_PER_GOLD, Snapshot

ANCHORS = (0, 6, 12, 18)
LEDGER_DAYS = 90
NOW_COLUMNS = ["item_id", "horizon", "made_at", "price_now", "guess", "lo50", "hi50", "lo80", "hi80", "p_cheaper", "p_higher", "engine_version"]
LEDGER_COLUMNS = ["made_day", "item_id", "horizon", "method", "guess", "lo50", "hi50", "lo80", "hi80", "origin", "jump_bin", "target_day", "actual", "made_at", "engine_version",
                  "p_cheaper", "p_higher", "cheaper", "higher"]


def last_anchor(now_utc) -> Tuple[pd.Timestamp, int]:
    """(naive UTC time, US Eastern hour) of the newest of the four forecast hours that has passed."""
    t = pd.Timestamp(now_utc)
    t = (t.tz_localize("UTC") if t.tzinfo is None else t).tz_convert(L.TZ)
    hour = max(a for a in ANCHORS if a <= t.hour)
    at = pd.Timestamp(year=t.year, month=t.month, day=t.day, hour=hour, tz=L.TZ)
    return at.tz_convert("UTC").tz_localize(None), hour


def label_day(at_utc: pd.Timestamp, anchor: int) -> pd.Timestamp:
    """The lab's name for the 24 hours that end at this forecast hour (house_grid): the date they end on, or for midnight the day just ended."""
    d = pd.Timestamp(at_utc).tz_localize("UTC").tz_convert(L.TZ).tz_localize(None).normalize()
    return d - pd.Timedelta(days=1) if anchor == 0 else d


def fresh_hourly(snaps: Sequence[Snapshot]) -> pd.DataFrame:
    """The hourly rows the lab reads (lowest price, units, units near the floor, depth prices) straight from commodity snapshots: the newest hours, which the daily job has not stored yet."""
    cols = ["item_id", "ts", "floor_gold", "units_listed", "u5", "u10", "p15", "p30", "flag_wipe", "flag_long_gap"]
    snaps = sorted((s for s in snaps if s.kind == "commodity"), key=lambda s: s.ts)
    if not snaps:
        return pd.DataFrame(columns=cols)
    ids = {int(i) for s in snaps for i in s.book["item_id"].unique()}
    fu = _floors_and_units(snaps, snaps[0].ts - pd.Timedelta(hours=1))
    if fu.empty:
        return pd.DataFrame(columns=cols)
    fu["floor_gold"] = fu["floor"] / COPPER_PER_GOLD
    h = fu.merge(depth_units(snaps, ids), on=["item_id", "ts"], how="left").merge(depth_prices(snaps, ids), on=["item_id", "ts"], how="left")
    h["item_id"], h["flag_wipe"], h["flag_long_gap"] = h["item_id"].astype(int), False, False
    return h[cols].sort_values(["item_id", "ts"]).reset_index(drop=True)


def join_hourly(stored: Optional[pd.DataFrame], fresh: pd.DataFrame, at_utc) -> pd.DataFrame:
    """Stored history plus the newest hours, nothing after the forecast hour. Where both have an hour the stored row wins (its flags are real)."""
    parts = [p for p in (stored, fresh) if p is not None and len(p)]
    if not parts:
        return pd.DataFrame(columns=fresh.columns if fresh is not None else [])
    d = pd.concat(parts, ignore_index=True)
    d = d[pd.to_datetime(d["ts"]) < pd.Timestamp(at_utc)]
    return d.drop_duplicates(["item_id", "ts"], keep="first").reset_index(drop=True)


def make(panel: pd.DataFrame, names: List[str], day: pd.Timestamp, cfg: L.LabCfg, log=lambda *_: None) -> pd.DataFrame:
    """Forecasts for the cases of one day, by models trained on every case whose outcome was known by then. Long: one row per house, item and horizon, in log gold (fit_block's columns)."""
    out = []
    for H in cfg.horizons:
        r = L.fit_block(panel, panel[panel["day"] == day], names, H, day + pd.Timedelta(days=1), cfg, log)
        if r is not None:
            out.append(r.assign(horizon=H))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def now_table(fc: pd.DataFrame, house: int, made_at) -> pd.DataFrame:
    """The app's table for one house, in gold."""
    if fc.empty:
        return pd.DataFrame(columns=NOW_COLUMNS)
    r = fc[fc["house"] == house]
    g = lambda c: np.exp(r["price"] + r[c]).to_numpy()
    return pd.DataFrame(dict(item_id=r["item_id"].astype(int).to_numpy(), horizon=r["horizon"].astype(int).to_numpy(), made_at=pd.Timestamp(made_at), price_now=np.exp(r["price"]).to_numpy(),
                             guess=g("f_model"), lo50=g("lo50"), hi50=g("hi50"), lo80=g("lo80"), hi80=g("hi80"), p_cheaper=r["p_drop"].to_numpy(float), p_higher=r["p_rise"].to_numpy(float),
                             engine_version=__version__))[NOW_COLUMNS].sort_values(["item_id", "horizon"]).reset_index(drop=True)


def ledger_rows(fc: pd.DataFrame, house: int, day: pd.Timestamp, made_at) -> pd.DataFrame:
    """One midnight's forecasts as ledger rows: the model, and 'stays put' with its own ranges as the bar."""
    if fc.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    r = fc[fc["house"] == house]
    price, parts = np.exp(r["price"]).to_numpy(), []
    for method, f, p in (("naive", "f_stay", "s"), ("model", "f_model", "")):
        g = lambda c: np.exp(r["price"] + r[c]).to_numpy()
        parts.append(pd.DataFrame(dict(made_day=f"{day:%Y-%m-%d}", item_id=r["item_id"].astype(int).to_numpy(), horizon=r["horizon"].astype(int).to_numpy(), method=method, guess=g(f),
                                       lo50=g(p + "lo50"), hi50=g(p + "hi50"), lo80=g(p + "lo80"), hi80=g(p + "hi80"), origin=price, jump_bin=-1,
                                       target_day=[f"{day + pd.Timedelta(days=int(h)):%Y-%m-%d}" for h in r["horizon"]], actual=np.nan, made_at=f"{pd.Timestamp(made_at):%Y-%m-%dT%H:%M:%SZ}",
                                       engine_version=__version__, p_cheaper=r["p_drop" if method == "model" else "b_drop"].to_numpy(float),
                                       p_higher=r["p_rise" if method == "model" else "b_rise"].to_numpy(float), cheaper=np.nan, higher=np.nan)))
    return pd.concat(parts, ignore_index=True)[LEDGER_COLUMNS]


def update_ledger(old: Optional[pd.DataFrame], new: pd.DataFrame, panel: pd.DataFrame, house: int) -> pd.DataFrame:
    """Adds this midnight's rows (never rewriting a forecast already recorded) and fills in what has happened since. panel: the MIDNIGHT panel (its 'middle' is a day's real price)."""
    key = ["made_day", "item_id", "horizon", "method"]
    parts = [p.reindex(columns=LEDGER_COLUMNS) for p in (old, new) if p is not None and len(p)]
    if not parts:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    d = pd.concat(parts, ignore_index=True).drop_duplicates(key, keep="first")
    newest = pd.to_datetime(d["made_day"]).max()
    d = d[pd.to_datetime(d["made_day"]) > newest - pd.Timedelta(days=LEDGER_DAYS)].reset_index(drop=True)
    p = panel[panel["house"] == house] if len(panel) else panel
    if p.empty:
        return d
    p = p.assign(_d=p["day"].dt.strftime("%Y-%m-%d"))
    real = p.drop_duplicates(["_d", "item_id"]).set_index(["_d", "item_id"])
    want = d["actual"].isna()
    d.loc[want, "actual"] = np.exp(real["middle"].reindex(pd.MultiIndex.from_frame(d.loc[want, ["target_day", "item_id"]])).to_numpy())
    for h in d["horizon"].unique():
        for col, src in (("cheaper", f"drop{h}"), ("higher", f"rise{h}")):
            m = d[col].isna() & (d["horizon"] == h)
            if src in real.columns and m.any():
                d.loc[m, col] = real[src].reindex(pd.MultiIndex.from_frame(d.loc[m, ["made_day", "item_id"]])).to_numpy()
    return d


def grade_live(ledger: pd.DataFrame) -> pd.DataFrame:
    """The live record in short: per horizon, how the model's miss compares with 'stays put', how often its 80% range held, and how its chances of 10%+ cheaper did."""
    rows = []
    g = ledger[ledger["actual"].notna()] if len(ledger) else ledger
    for h, x in (g.groupby("horizon") if len(g) else ()):
        x = x.assign(miss=np.abs(np.log(x["actual"] / x["guess"])))
        m, n = x[x["method"] == "model"], x[x["method"] == "naive"]
        if m.empty or n.empty:
            continue
        b = lambda q: float(((q["p_cheaper"] - q["cheaper"]) ** 2).mean())
        rows.append(dict(horizon=int(h), cases=len(m), days=m["made_day"].nunique(), vs_stay=float(m["miss"].mean() / n["miss"].mean()) if n["miss"].mean() > 0 else np.nan,
                         held80=float(((m["actual"] >= m["lo80"]) & (m["actual"] <= m["hi80"])).mean()), skill_cheaper=1 - b(m) / b(n) if b(n) > 0 else np.nan))
    return pd.DataFrame(rows)
