"""Forever forecast lab (v0.7.74): can anything we store say where a Forever price is going, and would acting on it have made gold? A TEST BENCH: it stores nothing and feeds nothing.

What is different from the retail bake-off (engine/forecast.py), which found "tomorrow = today" nearly unbeatable:
  1. The price forecast is the DEPTH price (p15: where the cheapest 15% of the units have been reached), the day's median. One odd cheap listing cannot move it.
  2. The forecast may use everything known that evening, not only the item's own past prices: stock against its normal level, how thin the cheap end is, sales, the last hours
     against the day, the item's group, the whole house, and THE SAME ITEM ON THE OTHER HOUSES.
  3. Besides "what will the price be", it answers what a player decides on: will it be 10%+ cheaper within h days (wait), will it stand 10%+ higher in h days (buy or hold now)?
  4. It is also graded in gold: buy the picks at tonight's price (or the next morning's), sell h days later at the lowest listing after the auction house cut.

EVERYTHING IS MEASURED FROM TONIGHT'S PRICE (the last three hours of the Eastern day), v0.7.76. The first version measured from the middle price of the day and called everything
proven, with picks making 74% a day: when a price has climbed since noon, "tomorrow is dearer than today's middle" is already visible tonight, and nobody can still buy at the noon price.

ANY HOUR (LabCfg.anchor, v0.7.76): a forecast need not wait for midnight. With anchor = 12 a "day" runs from noon to noon, "tonight" is 9 to noon, and "1 day ahead" is the middle price of
the next 24 hours. The model learns from the same hour on earlier days. The daily sales columns are used only from days whose table was already stored by then.

Honesty rules (each one tested):
  * A forecast made on the evening of US Eastern day D sees nothing after D. The spike and blip flags look 12 hours AHEAD, so they are never used here (medians shrug off odd hours
    instead), and the sales columns, which were built with those flags, enter one day late.
  * Walk forward: each block of test days is forecast by models trained only on days whose OUTCOME was known before the block began. The last training days set the width of the ranges.
  * Every method is graded on exactly the same cases. The bar for a price is "it stays put"; the bar for a chance is the plain past rate among items like it (same price level, same
    jumpiness). Something counts as proven only if it beats its bar by a margin, on most test days AND in every test week: thousands of items on one day are one piece of evidence,
    not thousands. A chance must also win with each day's average set equal to the bar's (skill_picks): items move together, so a few lucky weeks on the direction of the
    whole market can look like skill. That was seen on made-up markets with nothing to find, and is why these two conditions exist.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

TZ = "America/New_York"
QS = (0.10, 0.25, 0.50, 0.75, 0.90)


@dataclass(frozen=True)
class LabCfg:
    horizons: Tuple[int, ...] = (1, 3, 7)
    anchor: int = 0                # the US Eastern hour forecasts are made at (0 = midnight)
    min_hours: int = 12            # readings a day needs
    first_test: int = 21           # days of history before the first test day
    block: int = 7                 # test days per retraining
    cal_days: int = 5              # the last training days: they set the width of the ranges, no model sees them
    move: float = 0.10             # "10% cheaper / higher"
    max_rows: int = 150_000        # training rows per model (a fixed random sample above this)
    trees: int = 150
    min_train: int = 2_000
    beat: float = 0.03             # a price forecast must cut the average miss by this much
    skill: float = 0.05            # a chance must cut the squared error (Brier) by this much
    skill_picks: float = 0.02      # ... and by this much at telling items apart on the same day
    days_won: float = 0.70         # ... and win on this share of the test days
    min_test_days: int = 10        # fewer test days prove nothing
    pick_share: float = 0.05       # the gold test buys the top 5% of each day's cases
    wait_at: float = 0.80          # "wait" is said from this chance of 10% cheaper ...
    buy_below: float = 0.50        # ... and "buy now" under this one; in between it is close (measured Jan 1 2027, by band)
    min_price: float = 0.05        # ... among items worth at least 5 silver
    min_sold: float = 20.0         # ... that were seen selling 20+ units the day before, so a stack can be sold again
    seed: int = 7


def replace_anchor(cfg: LabCfg, anchor: int) -> LabCfg:
    return replace(cfg, anchor=int(anchor))


def _quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN columns: an item with no reading that day
        return fn(*a, **k)


# ---------------------------------------------------------------- hourly history -> one grid per house

def house_grid(hl: pd.DataFrame, min_hours: int = 12, anchor: int = 0) -> Optional[dict]:
    """{days, items, name: days x items array} for one house: each day's figures from that day's hours only. A day is the 24 hours that end at the anchor hour, named after the date they end on
    (for midnight: the day just ended)."""
    if hl is None or hl.empty:
        return None
    d = hl
    for c in ("flag_wipe", "flag_long_gap"):                     # known at the time; spike / blip are NOT used (they look ahead)
        if c in d.columns:
            d = d[~d[c].fillna(False).astype(bool)]
    d = d[pd.to_numeric(d["floor_gold"], errors="coerce") > 0]
    if d.empty:
        return None
    t = pd.to_datetime(d["ts"])
    t = (t.dt.tz_localize("UTC") if t.dt.tz is None else t).dt.tz_convert(TZ).dt.tz_localize(None)
    t = t + pd.Timedelta(hours=(24 - anchor) % 24)
    day = t.dt.normalize()
    days = pd.date_range(day.min(), day.max(), freq="D")
    items = np.sort(d["item_id"].astype(int).unique())
    di, hi, ii = (day - days[0]).dt.days.to_numpy(), t.dt.hour.to_numpy(), np.searchsorted(items, d["item_id"].astype(int).to_numpy())

    def cube(x):
        A = np.full((len(days), 24, len(items)), np.nan)
        A[di, hi, ii] = pd.to_numeric(pd.Series(np.asarray(x)), errors="coerce").to_numpy(float)
        return A
    floor = d["floor_gold"].to_numpy(float)
    col = lambda c: d[c].to_numpy(float) if c in d.columns else np.full(len(d), np.nan)
    units = col("units_listed")
    F, P15, P30, U = cube(floor), cube(col("p15")), cube(col("p30")), cube(units)
    P15 = np.where(np.isfinite(P15), P15, F)
    n = np.isfinite(F).sum(1)
    ok = n >= min_hours
    med = lambda A: np.where(ok, _quiet(np.nanmedian, A, axis=1), np.nan)
    g = {"days": days, "items": items, "price": np.log(med(P15)), "floor": np.log(med(F)), "units": np.log(np.maximum(med(U), 1.0))}
    here = ok & (np.isfinite(P15[:, 21:]).sum(1) >= 2)           # tonight = the last three hours of the day, at least two of them seen
    tonight = lambda A: np.where(here, np.log(_quiet(np.nanmedian, A[:, 21:], axis=1)), np.nan)
    g["now"], g["now_floor"] = tonight(P15), tonight(F)
    for nm, a, b in (("soon", 2, 6), ("later", 6, 12)):          # the first hours of a day = the hours after the forecast before it
        g[nm] = np.where(np.isfinite(P15[:, a:b]).sum(1) >= (b - a) // 2, np.log(_quiet(np.nanmedian, P15[:, a:b], axis=1)), np.nan)
    late = np.isfinite(F[:, 18:]).sum(1) >= 3
    g["late"] = np.where(ok & late, np.log(_quiet(np.nanmedian, P15[:, 18:], axis=1)), g["price"]) - g["price"]
    g["late_units"] = np.where(ok & late, np.log(np.maximum(_quiet(np.nanmedian, U[:, 18:], axis=1), 1.0)), g["units"]) - g["units"]
    S = np.sort(F, axis=1)                                       # blanks sort to the end
    g["low2"] = np.where(ok, np.log(S[:, 1]), np.nan)            # the lowest price that stood in at least two hourly snapshots: one you could have caught
    q = _quiet(np.nanquantile, F, [0.1, 0.9], axis=1)
    g["swing"] = np.where(ok, np.log(q[1] / q[0]), np.nan)
    g["gap15"] = g["price"] - g["floor"]
    g["gap30"] = np.log(med(P30)) - g["price"]
    for c in ("u5", "u10"):
        g[c] = med(cube(col(c) / np.maximum(units, 1.0)))
    return g


def _lag(A: np.ndarray, k: int) -> np.ndarray:
    """A as it stood k days earlier (k < 0: k days later)."""
    out = np.full_like(A, np.nan, dtype=float)
    if k == 0:
        return A.astype(float)
    if abs(k) < len(A):
        if k > 0:
            out[k:] = A[:-k]
        else:
            out[:k] = A[-k:]
    return out


def _roll(A: np.ndarray, w: int, how: str, need: int) -> np.ndarray:
    return getattr(pd.DataFrame(A).rolling(w, min_periods=need), how)().to_numpy()


def _ema(A: np.ndarray, a: float) -> np.ndarray:
    return pd.DataFrame(A).ewm(alpha=a, adjust=False, ignore_na=True).mean().to_numpy()


DAILY_FEATURES = ("sold_low_day", "turnover_day", "active_share")


def build_panel(hourly: Dict[int, pd.DataFrame], daily: Optional[pd.DataFrame] = None, groups: Optional[pd.DataFrame] = None, cuts: Optional[Dict[int, float]] = None,
                cfg: LabCfg = LabCfg()) -> Tuple[pd.DataFrame, List[str]]:
    """(one row per house, item and evening, the feature names). Columns: house, item_id, day, x_* (known that evening), price / ema25 (log gold), and per horizon h: y<h> (log change of
    the depth price), drop<h> / rise<h> (1 / 0), ret<h> (gold made per gold spent). A blank outcome = that day is not in the data."""
    grids = {h: g for h, g in ((int(h), house_grid(hl, cfg.min_hours, cfg.anchor)) for h, hl in hourly.items()) if g is not None}
    if not grids:
        return pd.DataFrame(), []
    frames = {h: (pd.DataFrame(g["now"], index=g["days"], columns=g["items"]), pd.DataFrame(g["price"], index=g["days"], columns=g["items"])) for h, g in grids.items()}
    start = min(g["days"][0] for g in grids.values())
    grp = groups.drop_duplicates("item_id").set_index("item_id")["group"] if groups is not None and len(groups) else pd.Series(dtype=object)
    parts, names = [], []
    for h, g in grids.items():
        P, N, days, items = g["price"], g["now"], g["days"], g["items"]          # P = the day's middle price, N = tonight's
        chg = P - _lag(P, 1)
        e25, e50 = _ema(P, 0.25), _ema(P, 0.5)
        sd = _roll(chg, 14, "std", 5)
        X = {"r1": chg, "r3": P - _lag(P, 3), "r7": P - _lag(P, 7), "dev25": N - e25, "fast_slow": e50 - e25, "dev_med7": N - _roll(P, 7, "median", 4),
             "low14": N - _roll(P, 14, "min", 5), "high14": N - _roll(P, 14, "max", 5), "vol": sd, "level": N, "late": N - P, "late_r1": N - _lag(N, 1), "late_units": g["late_units"], "swing": g["swing"],
             "gap15": g["gap15"], "gap30": g["gap30"], "u5": g["u5"], "u10": g["u10"], "units": g["units"],
             "units_dev": g["units"] - _roll(g["units"], 7, "median", 4), "units_r1": g["units"] - _lag(g["units"], 1),
             "below": N - g["low2"]}
        house_r1 = _quiet(np.nanmedian, chg, axis=1)[:, None]
        X["house_r1"] = np.repeat(house_r1, len(items), 1)
        codes = pd.Series([grp.get(int(i)) for i in items], dtype=object)
        C = pd.DataFrame(chg, columns=range(len(items)))
        by = C.T.groupby(codes.to_numpy(), dropna=True).median().T if codes.notna().any() else pd.DataFrame(index=C.index)
        X["group_r1"] = np.column_stack([by[c].to_numpy() if c in by.columns else np.full(len(days), np.nan) for c in codes]) - house_r1
        others = [k for k in frames if k != h]
        if others:                                               # the same item elsewhere: how far this house sits from the others against its usual distance, and how they moved
            def middle(j):
                O = np.stack([frames[k][j].reindex(index=days, columns=items).to_numpy() for k in others])
                return np.where(np.isfinite(O).sum(0) >= min(3, len(others)), _quiet(np.nanmedian, O, axis=0), np.nan)
            Mn, Md = middle(0), middle(1)
            X["other_gap"] = (N - Mn) - _roll(N - Mn, 14, "median", 5)
            X["other_r1"] = Mn - _lag(Md, 1)
            X["other_r3"] = Mn - _lag(Md, 3)
        known = 1 if cfg.anchor == 0 or cfg.anchor >= 15 else 2    # a day's table is stored about 2 PM the next day, and its flags look 12 hours ahead
        dh = daily[(daily["house"] == h)] if daily is not None and len(daily) else pd.DataFrame()
        cost, trade = np.exp(N), np.exp(N) >= cfg.min_price
        if len(dh):
            dh = dh.assign(_d=pd.to_datetime(dh["day"])).drop_duplicates(["_d", "item_id"], keep="last")
            wide = lambda c: dh.pivot(index="_d", columns="item_id", values=c).reindex(index=days, columns=items).to_numpy(float)
            for c in DAILY_FEATURES:
                if c in dh.columns:
                    X[c] = _lag(wide(c), known)
            if "sold_low_day" in X:
                X["sold_dev"] = np.log1p(X["sold_low_day"]) - _roll(np.log1p(X["sold_low_day"]), 7, "median", 4)
            if {"buy20", "price_day"} <= set(dh.columns):        # what 20 units cost above the lowest listing (last known day), at tonight's price; never less than tonight's depth price
                cost = np.fmax(cost, np.exp(g["now_floor"]) * np.fmax(_lag(wide("buy20") / wide("price_day"), known), 1.0))
            if "sold_low_day" in X:
                trade = trade & (X["sold_low_day"] >= cfg.min_sold)
        age = np.where(np.isfinite(P).cumsum(0) > 0, np.isfinite(P).cumsum(0), np.nan)
        X["days_seen"] = age
        X["weekday"] = np.repeat(days.day_of_week.to_numpy(float)[:, None], len(items), 1)
        X["market_day"] = np.repeat(((days - start).days).to_numpy(float)[:, None], len(items), 1)
        cut = (cuts or {}).get(h, 0.05)
        keep = np.isfinite(N) & np.isfinite(X["dev_med7"]) & np.isfinite(sd)
        r, c = np.nonzero(keep)
        out = {"house": np.full(len(r), h), "item_id": items[c], "day": days[r], "price": N[r, c], "middle": P[r, c], "ema25": e25[r, c], "trade": trade[r, c]}
        names = names or []
        for k, A in X.items():
            out["x_" + k] = A[r, c]
            if "x_" + k not in names:
                names.append("x_" + k)
        for H in cfg.horizons:
            ahead_p, f = _lag(P, -H), g["now_floor"]
            out[f"y{H}"] = (ahead_p - N)[r, c]
            ahead = np.stack([_lag(g["low2"], -k) for k in range(1, H + 1)])
            low = np.where(np.isfinite(ahead).all(0), ahead.min(0), np.nan)
            out[f"drop{H}"] = np.where(np.isfinite(low) & np.isfinite(f), (low <= f + np.log(1 - cfg.move)).astype(float), np.nan)[r, c]
            out[f"rise{H}"] = np.where(np.isfinite(ahead_p), (ahead_p - N >= np.log(1 + cfg.move)).astype(float), np.nan)[r, c]
            sale = np.exp(_lag(g["floor"], -H)) * (1 - cut)
            out[f"ret{H}"] = (sale / cost - 1.0)[r, c]
            for nm in ("soon", "later"):                             # bought 2 to 6 / 6 to 12 hours after the forecast instead
                out[f"{nm}{H}"] = (sale / (cost * np.exp(_lag(g[nm], -1) - N)) - 1.0)[r, c]
        parts.append(pd.DataFrame(out))
    panel = pd.concat(parts, ignore_index=True)
    return panel.sort_values(["day", "house", "item_id"]).reset_index(drop=True), names


# ---------------------------------------------------------------- models

def _sample(n: int, cap: int, seed: int) -> np.ndarray:
    return np.arange(n) if n <= cap else np.sort(np.random.default_rng(seed).choice(n, cap, replace=False))


def _usable(t: pd.DataFrame, names: List[str]) -> List[str]:
    """The signals that say anything in these training rows. One that is blank or the same everywhere teaches nothing, and scikit-learn before 1.10 crashes on it."""
    return [n for n in names if t[n].nunique(dropna=True) > 1]


def _gbm(kind: str, cfg: LabCfg, q: float = 0.5):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_iter=cfg.trees, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=5.0, random_state=cfg.seed)
    return HistGradientBoostingClassifier(**kw) if kind == "chance" else HistGradientBoostingRegressor(loss="quantile", quantile=q, **kw)


def _pullback_fit(t: pd.DataFrame, H: int) -> np.ndarray:
    """The best retail idea on two numbers: how far today sits from its average, ordinary moves and spikes with their own slopes (engine/forecast.py 'kinked')."""
    X, y = _pullback_x(t), np.clip(t[f"y{H}"].to_numpy(), -1, 1)
    w = np.ones(len(y))
    for _ in range(5):
        b = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        r = y - X @ b
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-4)
        w = np.sqrt(np.minimum(1.0, 1.345 * s / np.maximum(np.abs(r), 1e-12)))
    return b


def _pullback_x(t: pd.DataFrame) -> np.ndarray:
    d = np.clip(t["x_dev25"].to_numpy(), -1, 1)
    s = np.clip(d, -0.23, 0.23)
    return np.column_stack([np.ones(len(d)), s, d - s])


class _Like:
    """The plain past rate among items like this one: five price levels x five levels of jumpiness from day to day x five sizes of swing inside the day, edges from the training days; a thin
    cell leans on the overall rate."""
    def __init__(self, t: pd.DataFrame, y: np.ndarray):
        self.e = [(c, np.nanquantile(t[c], [.2, .4, .6, .8])) for c in ("price", "x_vol", "x_swing")]
        k = self.key(t)
        n, s = np.bincount(k, minlength=125), np.bincount(k, weights=y, minlength=125)
        self.p = (s + 50 * y.mean()) / (n + 50)

    def key(self, t):
        k = np.zeros(len(t), int)
        for c, e in self.e:
            k = k * 5 + np.digitize(t[c], e)
        return k

    def __call__(self, t):
        return self.p[self.key(t)]


def _pinball(y, f, q):
    return np.maximum(q * (y - f), (q - 1) * (y - f))


def fit_block(panel: pd.DataFrame, test: pd.DataFrame, names: List[str], H: int, b0: pd.Timestamp, cfg: LabCfg = LabCfg(), log=lambda *_: None) -> Optional[pd.DataFrame]:
    """Forecasts for the test cases by models trained only on cases whose outcome was known before the day b0. None when there is too little to learn from. The app's forecasts
    (engine/foreverforecast.py) are made by this same function."""
    known = panel[(panel["day"] + pd.Timedelta(days=H) < b0) & panel[f"y{H}"].notna() & panel[f"drop{H}"].notna()]      # the outcome day itself lies before b0
    c0 = b0 - pd.Timedelta(days=H + cfg.cal_days)
    cal, train = known[known["day"] >= c0], known[known["day"] + pd.Timedelta(days=H) < c0]
    if test.empty or len(train) < cfg.min_train or len(cal) < 200:
        return None
    tr = train.iloc[_sample(len(train), cfg.max_rows, cfg.seed)]
    use = _usable(tr, names)
    X, Xc, Xt = tr[use].to_numpy(float), cal[use].to_numpy(float), test[use].to_numpy(float)
    y, yc = np.clip(tr[f"y{H}"].to_numpy(), -2, 2), cal[f"y{H}"].to_numpy()
    r = test[["house", "item_id", "day", "price", "x_vol", "x_dev25", "trade"]].copy()
    r["week"] = b0
    for c, src in (("y", f"y{H}"), ("ret", f"ret{H}"), ("soon", f"soon{H}"), ("later", f"later{H}"), ("drop", f"drop{H}"), ("rise", f"rise{H}")):
        r[c] = test[src]
    r["f_stay"] = 0.0
    r["f_middle"] = test["middle"] - test["price"]
    r["f_average"] = test["ema25"] - test["price"]
    r["f_pullback"] = _pullback_x(test) @ _pullback_fit(tr, H)
    qc, qt = [], []
    for q in QS:
        m = _gbm("price", cfg, q).fit(X, y)
        qc.append(m.predict(Xc)); qt.append(m.predict(Xt))
    qc, qt = np.sort(np.array(qc), 0), np.sort(np.array(qt), 0)
    r["f_model"] = qt[2]
    k = np.digitize(cal["x_vol"], np.nanquantile(cal["x_vol"], [.2, .4, .6, .8]))
    kt = np.digitize(test["x_vol"], np.nanquantile(cal["x_vol"], [.2, .4, .6, .8]))
    for nm, lo, hi, cover in (("50", 1, 3, 0.5), ("80", 0, 4, 0.8)):              # ranges widened or narrowed until they held on the last training days
        s = np.quantile(np.maximum(qc[lo] - yc, yc - qc[hi]), cover)
        r["lo" + nm], r["hi" + nm] = np.minimum(qt[lo] - s, qt[2]), np.maximum(qt[hi] + s, qt[2])
        e = [np.quantile(yc[k == j], [(1 - cover) / 2, (1 + cover) / 2]) if (k == j).sum() >= 50 else np.quantile(yc, [(1 - cover) / 2, (1 + cover) / 2]) for j in range(5)]
        r["slo" + nm], r["shi" + nm] = np.array(e)[kt, 0], np.array(e)[kt, 1]     # the bar for ranges: "stays put", with past misses by jumpiness
    for ev in ("drop", "rise"):
        a = tr[f"{ev}{H}"].to_numpy()
        r["b_" + ev] = _Like(tr, a)(test)
        r["p_" + ev] = _gbm("chance", cfg).fit(X, a).predict_proba(Xt)[:, 1] if 0 < a.mean() < 1 else a.mean()
    log(f"  {H}-day: trained on {len(tr):,} cases up to {train['day'].max():%b %d}, {len(test):,} forecasts from {test['day'].min():%b %d}"
        + (f"; blank in training: {', '.join(n[2:] for n in names if n not in use)}" if len(use) < len(names) else ""))
    return r


def walk_forward(panel: pd.DataFrame, names: List[str], cfg: LabCfg = LabCfg(), log=lambda *_: None) -> Dict[int, pd.DataFrame]:
    """{horizon: every graded case, forecast by models that saw only earlier outcomes}."""
    out = {}
    if panel.empty:
        return out
    days = pd.date_range(panel["day"].min(), panel["day"].max(), freq="D")
    first = days[0] + pd.Timedelta(days=cfg.first_test)
    for H in cfg.horizons:
        cases = panel[panel[f"y{H}"].notna() & panel[f"drop{H}"].notna() & panel[f"ret{H}"].notna()]
        got = [fit_block(cases, cases[(cases["day"] >= b0) & (cases["day"] < b0 + pd.Timedelta(days=cfg.block))], names, H, b0, cfg, log)
               for b0 in pd.date_range(first, days[-1], freq=f"{cfg.block}D")]
        got = [r for r in got if r is not None]
        if got:
            out[H] = pd.concat(got, ignore_index=True)
    return out


# ---------------------------------------------------------------- grading

METHODS = {"stay": "tonight's price stays put", "middle": "today's middle price", "average": "recent average", "pullback": "pullback (best of retail)", "model": "model, all signals"}


def _every_week(r: pd.DataFrame, better: pd.Series) -> bool:
    """Did it win on average in every test week (a block of 3 or more days)? `better` is the bar's loss minus the method's, per case."""
    d = better.groupby([r["week"], r["day"]]).mean()
    w = d.groupby(level=0).agg(["mean", "size"])
    return bool((w.loc[w["size"] >= 3, "mean"] > 0).all())


def _pct(x):
    return float(np.expm1(x) * 100)


def grade_price(r: pd.DataFrame) -> pd.DataFrame:
    rows, base = [], np.abs(r["y"] - r["f_stay"])
    by = base.groupby(r["day"]).mean()
    for m in METHODS:
        a = np.abs(r["y"] - r[f"f_{m}"])
        d = a.groupby(r["day"]).mean()
        rows.append(dict(method=m, cases=len(r), days=len(by), typical_miss=_pct(a.median()), average_miss=_pct(a.mean()), vs_stay=float(a.mean() / base.mean()) if base.mean() > 0 else np.nan,
                         days_won=float((d < by).mean()), every_week=_every_week(r, base - a)))
    return pd.DataFrame(rows)


def grade_ranges(r: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for who, p in (("stays put", "s"), ("model", "")):
        for nm, cover in (("50", 0.5), ("80", 0.8)):
            lo, hi = r[f"{p}lo{nm}"], r[f"{p}hi{nm}"]
            loss = _pinball(r["y"], lo, (1 - cover) / 2) + _pinball(r["y"], hi, (1 + cover) / 2)
            rows.append(dict(who=who, range=int(nm), held=float(((r["y"] >= lo) & (r["y"] <= hi)).mean()), width=_pct((hi - lo).median()), loss=float(loss.mean())))
    return pd.DataFrame(rows)


def grade_chance(r: pd.DataFrame, ev: str) -> dict:
    y, p, b = r[ev], r["p_" + ev], r["b_" + ev]
    sm, sb = (p - y) ** 2, (b - y) ** 2
    dm, db = sm.groupby(r["day"]).mean(), sb.groupby(r["day"]).mean()
    level = (p - p.groupby(r["day"]).transform("mean") + b.groupby(r["day"]).transform("mean")).clip(0, 1)      # the model's picks at the bar's average for the day
    sp = (level - y) ** 2
    top = p >= p.groupby(r["day"]).transform(lambda x: x.quantile(0.9))
    bins = pd.cut(p, [-0.01, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01], labels=False)
    table = pd.DataFrame({"said": p, "came": y}).groupby(bins).agg(cases=("said", "size"), said=("said", "mean"), came=("came", "mean"))
    return dict(event=ev, cases=len(r), days=len(dm), rate=float(y.mean()), skill=float(1 - sm.mean() / sb.mean()) if sb.mean() > 0 else 0.0, days_won=float((dm < db).mean()),
                skill_picks=float(1 - sp.mean() / sb.mean()) if sb.mean() > 0 else 0.0, every_week=_every_week(r, sb - sm) and _every_week(r, sb - sp),
                top_rate=float(y[top].mean()), table=table[table["cases"] >= 50].reset_index(drop=True))


def grade_gold(r: pd.DataFrame, cfg: LabCfg = LabCfg(), when: str = "ret") -> pd.DataFrame:
    """Each evening every method buys its favourite cases among the items that can be resold; what the gold became after the cut. when: ret = bought at once, soon = 2 to 6 hours later, later = 6 to 12. Returns are clipped at +200% so one freak sale cannot carry a method, and a method's result
    is the average of its DAYS, not of its cases."""
    r = r[r["trade"].astype(bool) & r[when].notna()]
    ret = r[when].clip(-1, 2)
    rows = []
    if r.empty:
        return pd.DataFrame([dict(who=w, every_week=False, cases=0, days=0, average=0.0, typical=0.0, paid=0.0, days_up=0.0) for w in ("everything", "model: best chance of a rise")])
    for who, score in (("everything", None), ("biggest dip (simple rule)", -r["x_dev25"]), ("model: best expected price", r["f_model"]), ("model: best chance of a rise", r["p_rise"])):
        pick = pd.Series(True, index=r.index) if score is None else score >= score.groupby(r["day"]).transform(lambda x: x.quantile(1 - cfg.pick_share))
        d = ret[pick].groupby(r.loc[pick, "day"]).mean()
        w = d.groupby(r.groupby("day")["week"].first()).agg(["mean", "size"])
        rows.append(dict(who=who, every_week=bool((w.loc[w["size"] >= 3, "mean"] > 0).all()), cases=int(pick.sum()), days=len(d), average=float(d.mean() * 100), typical=float(ret[pick].median() * 100), paid=float((ret[pick] > 0).mean()), days_up=float((d > 0).mean())))
    return pd.DataFrame(rows)


def grade_wait(r: pd.DataFrame, cfg: LabCfg = LabCfg()) -> pd.DataFrame:
    """Somebody who needs the item anyway: buy now, or bid 10% under the price now and, if that never comes, pay the middle price h days ahead? What waiting changed about the price paid
    (negative = cheaper), when the model said wait, when it said buy now, in between, for as many items a day as it said wait for but picked by the plain past rate, and by how sure it was."""
    paid = pd.Series(np.where(r["drop"] == 1, np.log(1 - cfg.move), r["y"]), index=r.index)
    say = r["p_drop"] >= cfg.wait_at
    n = say.groupby(r["day"]).transform("sum")
    plain = r["b_drop"].groupby(r["day"]).rank(method="first", ascending=False) <= n
    rows = []
    bands = [(f"  it says {lo:.0%} to {hi:.0%}", (r["p_drop"] >= lo) & (r["p_drop"] < hi + (hi == 1))) for lo, hi in ((0, .3), (.3, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1))]
    for who, m in [("the model says wait", say), ("as many, by past rate", plain), ("it says buy now", r["p_drop"] < cfg.buy_below), ("in between", ~say & (r["p_drop"] >= cfg.buy_below))] + bands:
        x = paid[m]
        d = x.groupby(r.loc[m, "day"]).mean()
        rows.append(dict(who=who, cases=int(m.sum()), share=float(m.mean()), average=_pct(x.mean()) if len(x) else 0.0, typical=_pct(x.median()) if len(x) else 0.0,
                         cheaper=float((x < 0).mean()) if len(x) else 0.0, days=len(d), days_won=float((d < 0).mean()) if len(d) else 0.0))
    return pd.DataFrame(rows)


def check_hint(res: Dict[int, pd.DataFrame], cfg: LabCfg = LabCfg()) -> pd.DataFrame:
    """Does the app's hint hold? One row per horizon; the rule was written down before it was first used (v0.7.79). "Wait" holds if waiting made the price paid lower on average, on most test
    days and in every test week; "buy now" holds if waiting made it higher, the same way. `all` = what waiting does for every case: the hint is only worth something where it differs."""
    rows = []
    for H, r in res.items():
        paid = pd.Series(np.where(r["drop"] == 1, np.log(1 - cfg.move), r["y"]), index=r.index)
        row = dict(horizon=H, days=r["day"].nunique(), all=_pct(paid.mean()))
        for who, m, sign in (("wait", r["p_drop"] >= cfg.wait_at, -1), ("buy", r["p_drop"] < cfg.buy_below, 1)):
            x, t = paid[m] * sign, r[m]
            d = x.groupby(t["day"]).mean()
            row[who] = _pct(paid[m].mean()) if m.any() else np.nan
            row[who + "_share"], row[who + "_days"] = float(m.mean()), float((d > 0).mean()) if len(d) else np.nan
            row[who + "_holds"] = bool(len(d) >= cfg.min_test_days and x.mean() > 0 and (d > 0).mean() >= cfg.days_won and _every_week(t, x))
        rows.append(row)
    return pd.DataFrame(rows)


def verdicts(res: Dict[int, pd.DataFrame], cfg: LabCfg = LabCfg()) -> pd.DataFrame:
    """One plain row per question and horizon: proven, not proven, or too few test days to say."""
    rows = []
    for H, r in res.items():
        g = grade_price(r).set_index("method")
        few = g.at["model", "days"] < cfg.min_test_days
        m = g.at["model", "vs_stay"]
        rows.append(dict(horizon=H, question="price", proven=bool(not few and m <= 1 - cfg.beat and g.at["model", "days_won"] >= cfg.days_won and g.at["model", "every_week"]), few=few,
                         result=f"misses {abs(1 - m):.0%} {'less' if m < 1 else 'more'} than 'tonight's price stays put', better on {g.at['model', 'days_won']:.0%} of days"))
        for ev, q in (("drop", "10% cheaper within"), ("rise", "10% higher in")):
            c = grade_chance(r, ev)
            rows.append(dict(horizon=H, question=q, few=few, proven=bool(not few and c["skill"] >= cfg.skill and c["skill_picks"] >= cfg.skill_picks
                                                                                 and c["days_won"] >= cfg.days_won and c["every_week"]),
                             result=f"skill {c['skill']:+.0%} over the past rate of similar items ({c['skill_picks']:+.0%} at telling items apart), better on {c['days_won']:.0%} of days; its top tenth came true {c['top_rate']:.0%} (all: {c['rate']:.0%})"))
        t = grade_gold(r, cfg).set_index("who")
        k, a = t.loc["model: best chance of a rise"], t.loc["everything"]
        rows.append(dict(horizon=H, question="gold", proven=bool(not few and k["every_week"]) and k["average"] > 0 and k["typical"] > 0 and k["days_up"] >= cfg.days_won, few=few,
                         result=f"its picks made {k['average']:+.1f}% a trade (typical {k['typical']:+.1f}%), up on {k['days_up']:.0%} of days; buying everything made {a['average']:+.1f}%"))
    return pd.DataFrame(rows)


def importance(panel: pd.DataFrame, names: List[str], H: int, cfg: LabCfg = LabCfg(), top: int = 10) -> pd.DataFrame:
    """Which signals the price model leans on: how much worse it gets on the last 7 days when one signal is shuffled (trained on the days whose outcome came before them)."""
    c = panel[panel[f"y{H}"].notna()]
    if c.empty:
        return pd.DataFrame(columns=["signal", "worse"])
    b0 = c["day"].max() - pd.Timedelta(days=6)
    tr, te = c[c["day"] + pd.Timedelta(days=H) < b0], c[c["day"] >= b0]
    if len(tr) < cfg.min_train or te.empty:
        return pd.DataFrame(columns=["signal", "worse"])
    tr, te = tr.iloc[_sample(len(tr), cfg.max_rows, cfg.seed)], te.iloc[_sample(len(te), 30_000, cfg.seed)]
    names = _usable(tr, names)
    m = _gbm("price", cfg).fit(tr[names].to_numpy(float), np.clip(tr[f"y{H}"], -2, 2))
    X, y, rng = te[names].to_numpy(float), te[f"y{H}"].to_numpy(), np.random.default_rng(cfg.seed)
    base = np.abs(y - m.predict(X)).mean()
    rows = []
    for j, n in enumerate(names):
        Z = X.copy()
        Z[:, j] = rng.permutation(Z[:, j])
        rows.append((n[2:], float(np.abs(y - m.predict(Z)).mean() / base - 1) * 100))
    return pd.DataFrame(rows, columns=["signal", "worse"]).sort_values("worse", ascending=False).head(top).reset_index(drop=True)


SIGNALS = {"r1": "yesterday's move", "r3": "3-day move", "r7": "7-day move", "dev25": "distance from its recent average", "fast_slow": "short against longer average", "dev_med7": "distance from its 7-day middle",
           "low14": "height above its 14-day low", "high14": "distance under its 14-day high", "vol": "jumpiness", "level": "price level", "late": "tonight's price against the day", "late_r1": "tonight against last night",
           "late_units": "evening stock against the day", "swing": "swing inside the day", "gap15": "gap between the cheapest listing and the depth price", "gap30": "steepness of the listings",
           "u5": "share of stock within 5% of the cheapest", "u10": "share of stock within 10% of the cheapest", "units": "stock", "units_dev": "stock against its normal level", "units_r1": "change in stock",
           "below": "how far it dipped today", "house_r1": "the whole house's move", "group_r1": "its group's move", "other_gap": "price against the other houses", "other_r1": "the other houses' move",
           "other_r3": "the other houses' 3-day move", "sold_low_day": "units seen sold", "turnover_day": "share of stock seen sold", "active_share": "hours with sales", "sold_dev": "sales against normal",
           "days_seen": "days of history", "weekday": "weekday", "market_day": "age of the market"}


def report(panel: pd.DataFrame, names: List[str], res: Dict[int, pd.DataFrame], cfg: LabCfg = LabCfg()) -> str:
    L: List[str] = []
    out = L.append
    if panel.empty or not res:
        return "Not enough history to test anything yet."
    out(f"{panel['house'].nunique()} houses, {panel['item_id'].nunique():,} items, evenings {panel['day'].min():%b %d} to {panel['day'].max():%b %d}; {len(names)} signals.")
    out("")
    out("### 1 verdicts (proven = beats its bar by a clear margin, on most of the unseen days and in every week)")
    v = verdicts(res, cfg)
    for r in v.itertuples():
        out(f"  {'TOO FEW DAYS' if r.few else 'PROVEN' if r.proven else 'not proven':<13} {r.question + (f' {r.horizon} day' + ('s' if r.horizon > 1 else '')):<29} {r.result}")
    out(f"  the app's hint ('wait' from a {cfg.wait_at:.0%} chance, 'buy now' under {cfg.buy_below:.0%}): what waiting changed about the price paid")
    for c in check_hint(res, cfg).itertuples():
        say = lambda ok: "HOLDS" if ok else "DOES NOT HOLD"
        out(f"    {c.horizon} day{'s' if c.horizon > 1 else ' '}: told to wait {c.wait:+6.1f}% ({c.wait_share:.0%} of cases, right on {c.wait_days:.0%} of days) {say(c.wait_holds)}; "
            f"told to buy now {c.buy:+6.1f}% ({c.buy_share:.0%}, right on {c.buy_days:.0%} of days) {say(c.buy_holds)}; everybody waiting {c.all:+6.1f}%; {c.days} unseen days")
    for H, r in res.items():
        out("")
        out(f"### 2 the price {H} day{'s' if H > 1 else ''} ahead ({r['day'].nunique()} unseen evenings)")
        out("  'typical miss' of tonight's price is how much a price normally moves; below 1.000 = closer than assuming no change")
        out(f"  {'method':<27} {'cases':>9} {'typical miss':>12} {'average miss':>12} {'vs stays put':>12} {'days won':>8}")
        for g in grade_price(r).itertuples():
            out(f"  {METHODS[g.method]:<27} {g.cases:>9,} {g.typical_miss:>11.1f}% {g.average_miss:>11.1f}% {g.vs_stay:>12.3f} {g.days_won:>8.0%}")
        for g in grade_ranges(r).itertuples():
            out(f"  {g.range}% range, {g.who:<10}: held {g.held:.0%}, typical width {g.width:.0f}% of the price (score {g.loss:.4f}, lower is better)")
        tiers = pd.cut(np.exp(r["price"]), [0, 0.1, 1, 10, 100, np.inf], labels=["under 10s", "10s to 1g", "1g to 10g", "10g to 100g", "over 100g"])
        for t, x in r.groupby(tiers, observed=True):
            if len(x) >= 500:
                s = grade_price(x).set_index("method")
                out(f"  {t:<12} {len(x):>9,} cases: model {s.at['model', 'vs_stay']:.3f} of 'stays put' (average miss {s.at['stay', 'average_miss']:.0f}% -> {s.at['model', 'average_miss']:.0f}%)")
        for ev, text in (("drop", f"chance it is 10%+ cheaper within {H} day(s)"), ("rise", f"chance it is 10%+ higher in {H} day(s)")):
            c = grade_chance(r, ev)
            out(f"  {text}: happened {c['rate']:.0%}; skill {c['skill']:+.1%}; the model's top tenth {c['top_rate']:.0%}")
            out("    said -> came true: " + ", ".join(f"{x.said:.0%} -> {x.came:.0%}" for x in c["table"].itertuples()))
        out(f"  needing the item anyway: waiting up to {H} day(s) for 10% off instead of buying now changed the price paid by ('wait' is said from a {cfg.wait_at:.0%} chance, 'buy now' under {cfg.buy_below:.0%})")
        for g in grade_wait(r, cfg).itertuples():
            out(f"    {g.who:<29} {g.cases:>8,} cases ({g.share:.0%}): average {g.average:+6.1f}%, typical {g.typical:+6.1f}%, cheaper {g.cheaper:.0%}, good days {g.days_won:.0%}")
        for when, text in (("ret", "at once"), ("soon", "2 to 6 hours later"), ("later", "6 to 12 hours later")):
            out(f"  in gold: buy {text} (20 units), sell {H} day(s) ahead at the lowest listing, after the cut; items from {cfg.min_price:g}g seen selling {cfg.min_sold:g}+ a day")
            for g in grade_gold(r, cfg, when).itertuples():
                out(f"    {g.who:<29} {g.cases:>8,} trades: average {g.average:+6.1f}%, typical {g.typical:+6.1f}%, paid {g.paid:.0%}, good days {g.days_up:.0%}")
    H = 3 if 3 in res else list(res)[0]
    imp = importance(panel, names, H, cfg)
    if len(imp):
        out("")
        out(f"### 3 what the {H}-day price model leans on (how much worse it gets without each signal)")
        for r in imp.itertuples():
            out(f"  {SIGNALS.get(r.signal, r.signal):<52} {r.worse:+.1f}%")
    out("")
    out("Read with care: 'in gold' assumes the units sell at the lowest listing of that day; slow sellers may not. Items on the same day move together, so days count, not cases.")
    return "\n".join(L)
