"""Confidence from each item's own track record (v0.7.91). Used by the daily job (tools/forever_confidence.py) and the app.

Every day, an item's sales per day and price over the last 3 days are compared with the 3 days that follow. The check HOLDS when sales stay within 1.5 times and the price within 1.2 times.
An item's label comes from its checks of the last 45 days:
    High     at least 15 checks, and about two in three or more held
    Medium   at least 9 checks, and about two in five or more held
    Low      everything else, also what is too new to judge
Measured on 12 houses, Nov 14 to Dec 31 2026 (analysis/2027-01-02-confidence): over the next 3 days High held 82%, Medium 54%, Low 26% of the time.
It says how STEADY our numbers are for an item. It cannot say whether the sales count itself is right: sales are estimates from hourly snapshots.

Checks on neighbouring days share most of their days, so three of them count as one (EFFECTIVE), and the share is pulled toward one in three until there are enough of them.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

SPAN = 3                    # days looked at, and days they are compared with
SALES_X, PRICE_X = 1.5, 1.2
MEMORY = 45                 # days of checks an item is judged on
MIN_HOURS = 12              # a day with fewer usable hours does not count
MIN_HIGH = 20.0             # the same line as the Market table: items that cannot have sold this many a day are left out
NEED = {"High": (15, 0.65), "Medium": (9, 0.40)}      # label: (checks, share held after the pull)
EFFECTIVE = 1.0 / SPAN
LABELS = ("High", "Medium", "Low")
RECORD_COLUMNS = ["item_id", "label", "reason", "checks", "held", "score", "sales_x", "price_x", "last_day"]
HISTORY_COLUMNS = ["day"] + [f"{k}_{x.lower()}" for k in ("n", "graded", "held") for x in LABELS]


def _mean(x: np.ndarray) -> np.ndarray:
    """Mean per row of the days that have a number; blank with fewer than two."""
    n = np.isfinite(x).sum(axis=1)
    return np.where(n >= 2, np.nansum(x, axis=1) / np.maximum(n, 1), np.nan)


def _score(ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(checks, checks that held, score) per row."""
    n, held = np.isfinite(ok).sum(axis=1), np.nansum(ok, axis=1)
    return n, held, (held * EFFECTIVE + 1.0) / (n * EFFECTIVE + 3.0)


def _label(n: np.ndarray, score: np.ndarray) -> np.ndarray:
    return np.select([(n >= c) & (score >= s) for c, s in NEED.values()], list(NEED), "Low")


def _times(x: float) -> str:
    return f"{x:.1f}x" if x < 10 else "10x or more"


def reason(n: int, held: int, score: float, sales_x: float, price_x: float) -> str:
    """One line for the "Why" column."""
    need = NEED["Medium"][0]
    if n < need:
        return f"too new to judge: {int(n)} of {need} checks so far"
    t = f"held in {held / n:.0%} of {int(n)} checks; sales usually within {_times(sales_x)}, price within {max(price_x - 1, 0.01):.0%}"
    if n < NEED["High"][0] and score >= NEED["High"][1]:
        t += f" (High needs {NEED['High'][0]} checks)"
    return t


def build(daily: pd.DataFrame, house: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(record, history) of one house from the stored day files.
    record   one row per item that sells enough to be judged, as of the newest stored day
    history  one row per day: how many items had each label that day, and (once the 3 days after it are over) how many of them held"""
    empty = pd.DataFrame(columns=RECORD_COLUMNS), pd.DataFrame(columns=HISTORY_COLUMNS)
    need = {"house", "item_id", "day", "hours", "sold_day", "sold_high_day", "price_day"}
    if daily is None or daily.empty or not need <= set(daily.columns):
        return empty
    d = daily[(daily["house"] == int(house)) & (daily["hours"] >= MIN_HOURS)]
    if "kind" in d.columns:
        d = d[d["kind"] == "commodity"]
    if d.empty:
        return empty
    d = d.assign(day=pd.to_datetime(d["day"])).drop_duplicates(["item_id", "day"], keep="last")
    days = pd.date_range(d["day"].min(), d["day"].max())
    ids = np.sort(d["item_id"].unique())
    at = (np.searchsorted(ids, d["item_id"].to_numpy()), (d["day"] - days[0]).dt.days.to_numpy())

    def grid(c):
        g = np.full((len(ids), len(days)), np.nan)
        g[at] = pd.to_numeric(d[c], errors="coerce").to_numpy(dtype=float)
        return g
    sold, high, price = grid("sold_day"), grid("sold_high_day"), grid("price_day")
    end = len(days)
    ok, es, ep = (np.full((len(ids), end + 1), np.nan) for _ in range(3))     # column t: the days before t against t and the days after it
    live = np.zeros((len(ids), end + 1), dtype=bool)
    for t in range(SPAN, end + 1):
        s0, p0 = _mean(sold[:, t - SPAN:t]), _mean(price[:, t - SPAN:t])
        live[:, t] = np.isfinite(s0) & (p0 > 0) & (np.nan_to_num(_mean(high[:, t - SPAN:t])) >= MIN_HIGH)
        if t > end - SPAN:
            continue                                                           # the days after it are not over
        s1, p1 = _mean(sold[:, t:t + SPAN]), _mean(price[:, t:t + SPAN])
        v = live[:, t] & np.isfinite(s1) & (p1 > 0)
        es[v, t], ep[v, t] = np.abs(np.log((s1[v] + 1) / (s0[v] + 1))), np.abs(np.log(p1[v] / p0[v]))
        ok[v, t] = (es[v, t] <= np.log(SALES_X) + 1e-9) & (ep[v, t] <= np.log(PRICE_X) + 1e-9)

    def known(t):
        """The checks whose days were all over before day t."""
        return slice(max(SPAN, t - MEMORY), max(SPAN, t - SPAN + 1))
    rows = []
    for t in range(SPAN, end + 1):
        n, _, score = _score(ok[:, known(t)])
        lab, v, done = _label(n, score), live[:, t], ok[:, t]
        row = dict(day=days[t - 1].strftime("%Y-%m-%d"))
        for x in LABELS:
            m = v & (lab == x)
            g = m & np.isfinite(done)
            row.update({f"n_{x.lower()}": int(m.sum()), f"graded_{x.lower()}": int(g.sum()), f"held_{x.lower()}": int(done[g].sum())})
        rows.append(row)
    k = known(end)
    n, held, score = _score(ok[:, k])
    keep = (n > 0) | live[:, end]
    with np.errstate(all="ignore"):
        sx, px = (np.array([np.exp(np.nanmedian(r)) if np.isfinite(r).any() else np.nan for r in e[:, k]]) for e in (es, ep))
    rec = pd.DataFrame({"item_id": ids, "label": _label(n, score), "checks": n, "held": held.astype(int), "score": score.round(4), "sales_x": sx.round(4), "price_x": px.round(4),
                        "last_day": days[-1].strftime("%Y-%m-%d")})[keep].reset_index(drop=True)
    rec["reason"] = [reason(*r) for r in zip(rec["checks"], rec["held"], rec["score"], rec["sales_x"], rec["price_x"])]
    return rec[RECORD_COLUMNS], pd.DataFrame(rows, columns=HISTORY_COLUMNS)


def apply(table: pd.DataFrame, record: pd.DataFrame) -> pd.DataFrame:
    """A table with item_id and confidence (Market items, Flips) with the labels of the track record laid over it. Without a record the table stays as it is. An item with less than a day of
    data keeps its "Low"."""
    if table is None or table.empty or record is None or record.empty or not {"item_id", "confidence"} <= set(table.columns):
        return table
    r = record.drop_duplicates("item_id").set_index("item_id")
    out = table.copy()
    fresh = pd.to_numeric(out["observed_hours"], errors="coerce").lt(24).to_numpy() if "observed_hours" in out.columns else np.zeros(len(out), dtype=bool)
    lab = out["item_id"].map(r["label"]).fillna("Low")
    out["confidence"] = np.where(fresh, out["confidence"], lab)
    if "confidence_reason" in out.columns:
        why = out["item_id"].map(r["reason"]).fillna(reason(0, 0, 0.0, 1.0, 1.0))
        out["confidence_reason"] = np.where(fresh, out["confidence_reason"], why)
    return out


def mix(history: pd.DataFrame) -> pd.DataFrame:
    """History as (day, tier, items) for the chart."""
    if history is None or history.empty:
        return pd.DataFrame(columns=["day", "tier", "items"])
    return pd.concat([pd.DataFrame({"day": pd.to_datetime(history["day"]), "tier": x, "items": history[f"n_{x.lower()}"]}) for x in LABELS], ignore_index=True)


def held_over_time(history: pd.DataFrame, window: int = 7, least: int = 30) -> pd.DataFrame:
    """(day, tier, share): how often the numbers held for the items of each label, over the last `window` days; blank where fewer than `least` were graded."""
    if history is None or history.empty:
        return pd.DataFrame(columns=["day", "tier", "share"])
    out = []
    for x in LABELS:
        g, h = (history[f"{k}_{x.lower()}"].rolling(window, min_periods=1).sum() for k in ("graded", "held"))
        done = history[[f"graded_{y.lower()}" for y in LABELS]].sum(axis=1) > 0
        out.append(pd.DataFrame({"day": pd.to_datetime(history["day"]), "tier": x, "share": (h / g).where((g >= least) & done)}))
    return pd.concat(out, ignore_index=True)


def summary(history: pd.DataFrame, last: int = 0) -> Dict[str, dict]:
    """{label: {items today, graded, share that held}} over the whole history, or over the `last` days that can be graded."""
    if history is None or history.empty:
        return {}
    out, past = {}, history.tail(last + SPAN) if last else history
    for x in LABELS:
        g, h = int(past[f"graded_{x.lower()}"].sum()), int(past[f"held_{x.lower()}"].sum())
        out[x] = dict(items=int(history[f"n_{x.lower()}"].iloc[-1]), graded=g, share=h / g if g else np.nan)
    return out
