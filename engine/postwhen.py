"""When to post: does an item's price reliably run higher at some hours of the day (or days of the week)? (v0.7.72)

From one house's hourly history (hourly/h<house>/h_YYYY-MM-DD.parquet: item_id, ts in UTC, floor_gold = the lowest listing that hour, with blip / wipe /
long-gap flags). For selling, a higher lowest listing at an hour means you can list higher then. Per item:

  1. Each usable hour's lowest price divided by the median of the 25 hours around it (12 before, 12 after): 1.03 = 3% above what it was around then. v0.7.73: it used
     to be the calendar day's median, and then any item whose price was steadily falling "ran higher" just after midnight, every day, and passed the test below.
  2. The best `window` hours in a row (wrapping past midnight) are LEARNED on the first half of the days and GRADED on the second half: the lift there is the number
     to trust, because a pattern that does not repeat comes out near zero on days it was not learned from. 'Replication' = the correlation of the 24 hourly
     values between the two halves (about 0 = noise, near 1 = a repeating rhythm).
  3. Verdict 'rhythm' only when the graded lift is at least MIN_LIFT and replication at least MIN_REPLICATION, with MIN_DAYS of history; otherwise 'none' (or
     'too few days'). The app says "no reliable hour" for 'none' rather than pointing at noise.
Day of week works the same way (each day's median against the median of the 7 days around it, learned on the first half of the weeks), but only once WEEKDAY_DAYS of
history exist; before that it reports how many more days it needs. A weekday is claimed only when the graded lift is at least MIN_LIFT, the seven weekday values repeat
between the halves (MIN_WEEKDAY_REPLICATION) AND that weekday ran high in every single graded week: a handful of weeks is a small sample (v0.7.73; before, the lift alone
was enough, and the calendar week as the yardstick made Monday the "best day" of every falling item).
This looks at prices only: the hourly history has no sales per hour.
"""
import json
from typing import Optional

import numpy as np
import pandas as pd

TZ = "America/New_York"
WINDOW = 3
MIN_DAYS = 8
MIN_HOURS_PER_DAY = 12
MIN_LIFT = 0.02
MIN_REPLICATION = 0.50     # 0.30 let about 6% of pure-noise items through as a "rhythm"; 0.50 about 0.5% (v0.7.72 check)
WEEKDAY_DAYS = 42
MIN_WEEKDAY_REPLICATION = 0.70
MIN_WEEKDAY_WEEKS = 3      # graded weeks that must hold the named weekday
COLUMNS = ["item_id", "days", "verdict", "best_start", "window", "lift_learn", "lift_test", "replication", "hour_profile",
           "weekday_verdict", "best_weekday", "weekday_lift_test", "weekday_days_needed"]
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _usable(hl: pd.DataFrame) -> pd.DataFrame:
    d = hl[["item_id", "ts", "floor_gold"] + [c for c in ("blip", "flag_wipe", "flag_long_gap", "spike") if c in hl.columns]].copy()
    bad = pd.Series(False, index=d.index)
    for c in ("blip", "flag_wipe", "flag_long_gap", "spike"):
        if c in d.columns:
            bad |= d[c].fillna(False).astype(bool)
    d = d[~bad & (pd.to_numeric(d["floor_gold"], errors="coerce") > 0)]
    ts = pd.to_datetime(d["ts"], utc=True).dt.tz_convert(TZ)
    d = d.assign(day=ts.dt.strftime("%Y-%m-%d"), hour=ts.dt.hour, weekday=ts.dt.weekday, floor_gold=d["floor_gold"].astype(float))
    n = d.groupby(["item_id", "day"])["floor_gold"].transform("size")
    d = d[n >= MIN_HOURS_PER_DAY]
    d["slot"] = ts.reindex(d.index).dt.tz_convert("UTC").dt.floor("h")
    d["ratio"] = np.nan
    for _, pos in d.groupby("item_id").indices.items():
        g = d.iloc[pos]
        d.iloc[pos, d.columns.get_loc("ratio")] = g["floor_gold"].to_numpy() / _around(g.groupby("slot")["floor_gold"].median(), "h", 25, 18).reindex(g["slot"]).to_numpy()
    return d


def _around(s: pd.Series, freq: str, window: int, need: int) -> pd.Series:
    """The median of the `window` steps centred on each step (at least `need` readings). Blank at the two ends, where the window would be one-sided and a drifting price
    would look high or low for no other reason."""
    grid = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq=freq))
    base = grid.rolling(window, center=True, min_periods=need).median()
    half = window // 2
    base.iloc[:half] = np.nan
    base.iloc[len(base) - half:] = np.nan
    return base


def _windows(profile: np.ndarray, window: int) -> np.ndarray:
    """Mean of each `window` consecutive hours starting at 0..23 (wrapping)."""
    p = np.concatenate([profile, profile[:window - 1]])
    return np.array([np.nanmean(p[s:s + window]) for s in range(24)])


def _hour_one(g: pd.DataFrame, window: int) -> dict:
    days = sorted(g["day"].unique())
    out = {"days": len(days), "verdict": "too few days", "best_start": np.nan, "window": window, "lift_learn": np.nan, "lift_test": np.nan,
           "replication": np.nan, "hour_profile": None}
    prof = g.groupby("hour")["ratio"].median().reindex(range(24)).to_numpy()
    out["hour_profile"] = json.dumps([round(float(x), 5) if np.isfinite(x) else None for x in prof])     # 24 values, US Eastern hours 0..23
    if len(days) < MIN_DAYS:
        return out
    half = len(days) // 2
    a = g[g["day"].isin(days[:half])].groupby("hour")["ratio"].median().reindex(range(24)).to_numpy()
    b = g[g["day"].isin(days[half:])].groupby("hour")["ratio"].median().reindex(range(24)).to_numpy()
    if np.isfinite(a).sum() < 18 or np.isfinite(b).sum() < 18:
        return out
    wa, wb = _windows(a, window), _windows(b, window)
    s = int(np.nanargmax(wa))
    ok = np.isfinite(a) & np.isfinite(b)
    rep = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 12 and np.nanstd(a[ok]) > 0 and np.nanstd(b[ok]) > 0 else 0.0
    lift_b = float(wb[s] - 1.0)
    out.update(best_start=s, lift_learn=float(wa[s] - 1.0), lift_test=lift_b, replication=rep,
               verdict="rhythm" if (lift_b >= MIN_LIFT and rep >= MIN_REPLICATION) else "none")
    return out


def _weekday_one(g: pd.DataFrame, n_days: int) -> dict:
    out = {"weekday_verdict": "too few days", "best_weekday": None, "weekday_lift_test": np.nan, "weekday_days_needed": max(WEEKDAY_DAYS - n_days, 0)}
    if n_days < WEEKDAY_DAYS:
        return out
    dm = g.groupby(["day", "weekday"])["floor_gold"].median().reset_index()
    dm["date"] = pd.to_datetime(dm["day"])
    dm["week"] = dm["date"].dt.to_period("W-SUN").astype(str)
    dm["r"] = dm["floor_gold"].to_numpy() / _around(dm.set_index("date")["floor_gold"], "D", 7, 6).reindex(dm["date"]).to_numpy()
    dm = dm[dm["r"].notna()]
    weeks = sorted(dm["week"].unique())
    half = len(weeks) // 2
    later = dm[dm["week"].isin(weeks[half:])]
    a = dm[dm["week"].isin(weeks[:half])].groupby("weekday")["r"].median().reindex(range(7))
    b = later.groupby("weekday")["r"].median().reindex(range(7))
    if a.notna().sum() < 7 or b.notna().sum() < 7:
        return out
    wd = int(a.idxmax())
    lift = float(b[wd] - 1.0)
    each = later.loc[later["weekday"] == wd, "r"]
    rep = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 0.0
    holds = len(each) >= MIN_WEEKDAY_WEEKS and bool((each > 1.0).all())
    out.update(best_weekday=WEEKDAYS[wd], weekday_lift_test=lift,
               weekday_verdict="rhythm" if (lift >= MIN_LIFT and rep >= MIN_WEEKDAY_REPLICATION and holds) else "none")
    return out


def post_when(hl: pd.DataFrame, ids: Optional[set] = None, window: int = WINDOW) -> pd.DataFrame:
    """One row per item (COLUMNS). `ids` limits the work to these items (None = every item in the history)."""
    if hl is None or hl.empty:
        return pd.DataFrame(columns=COLUMNS)
    d = _usable(hl if ids is None else hl[hl["item_id"].isin(ids)])
    rows = []
    for item, g in d.groupby("item_id"):
        r = {"item_id": int(item)}
        r.update(_hour_one(g, window))
        r.update(_weekday_one(g, r["days"]))
        rows.append(r)
    return pd.DataFrame(rows, columns=COLUMNS)


def hour_label(start, window: int = WINDOW) -> str:
    """12 -> '12 PM - 3 PM' (US Eastern)."""
    if start is None or not np.isfinite(start):
        return ""

    def h12(h):
        h %= 24
        return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"
    s = int(start)
    return f"{h12(s)} - {h12(s + window)}"


def post_text(row: Optional[dict]) -> str:
    """One plain sentence for the app."""
    if not row:
        return "When to post: no hourly history for this item on this house yet."
    days = int(row.get("days") or 0)
    v = row.get("verdict")
    if v == "too few days":
        t = f"When to post: not enough history yet ({days} days; it needs {MIN_DAYS})."
    elif v == "rhythm":
        t = (f"When to post: {hour_label(row.get('best_start'), int(row.get('window') or WINDOW))} US Eastern - its lowest listing has run "
             f"{row.get('lift_test', 0):+.1%} against the day's typical then, on days the pattern was not learned from ({days} days of history).")
    else:
        t = (f"When to post: no reliable hour ({days} days of history) - its price does not run higher at the same hours from one half of the days to "
             f"the other, so any hour is as good as another.")
    wv = row.get("weekday_verdict")
    if wv == "too few days":
        t += f" Day of week: needs {int(row.get('weekday_days_needed') or 0)} more days of history."
    elif wv == "rhythm":
        t += f" Day of week: {row.get('best_weekday')} ({row.get('weekday_lift_test', 0):+.1%} on weeks it was not learned from)."
    else:
        t += " Day of week: no reliable day."
    return t
