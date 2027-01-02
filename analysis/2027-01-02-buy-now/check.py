"""Buying what is cheap right now and selling it 1 or 3 days later: which rule makes money? Needs HF_TOKEN and FOREVER_HF_REPO-style settings as the jobs use; prints only totals.
Run from the repository's root: python analysis/2027-01-02-buy-now/check.py [file to keep the downloaded prices in]"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
root = os.getcwd(); sys.path[:0] = [root, os.path.join(root, "tools")]
import numpy as np, pandas as pd
from engine import forever as FV, foreverdaily as FD
from engine.loader import HFStore
import forever_gear as FG

HOUSES, CUT = (110, 111, 113, 119), 0.95
keep = sys.argv[1] if len(sys.argv) > 1 else None
if keep and os.path.exists(keep):
    H = pd.read_pickle(keep)
else:
    store = FV.RetryStore(HFStore(FV.hf_repo(), os.environ["HF_TOKEN"])); days = [f"{d:%Y-%m-%d}" for d in pd.date_range("2026-11-20", "2026-12-31")]
    def get(a):
        try:
            return FD.hourly_from_bytes(FG.FT.read_key(store, FD.hourly_key(*a))).assign(house=a[0])
        except Exception:
            return None
    with ThreadPoolExecutor(12) as ex:
        H = pd.concat([x for x in ex.map(get, [(h, d) for h in HOUSES for d in days]) if x is not None])
    if keep:
        H.to_pickle(keep)
out = []
for h, g in H.groupby("house"):
    g = g.assign(t=g["ts"].dt.floor("h")).drop_duplicates(["t", "item_id"])
    P = g.pivot(index="t", columns="item_id", values="floor_gold"); ix = pd.date_range(P.index.min(), P.index.max(), freq="h"); P = P.reindex(ix); P = P.loc[:, P.notna().mean() > 0.7]
    U = g.pivot(index="t", columns="item_id", values="u5").reindex(index=ix, columns=P.columns)
    q10, med = P.rolling(168, min_periods=120).quantile(0.10).shift(1), P.rolling(168, min_periods=120).median().shift(1)      # only what was known at the time
    D = P.rolling(24, min_periods=12).median()
    for k in range(200, len(P) - 96, 6):
        t = pd.DataFrame(dict(p=P.iloc[k], q=q10.iloc[k], m=med.iloc[k], u=U.iloc[k], y=D.iloc[k - 1], d1=D.iloc[k + 48], d3=D.iloc[k + 96])).dropna(subset=["p", "q", "m", "y"])
        out.append(t[(t.p <= t.q) & (t.p > t.m * 0.5)].assign(house=h, t=P.index[k]))
R = pd.concat(out); R = R[R.d3.notna()]; R["u"] = R.u.clip(upper=100); R["day"] = R.t.dt.date; days = sorted(R.day.unique()); half = days[len(days) // 2]
print(f"{len(R):,} times an item was at or under its 'great' price, {days[0]} to {days[-1]}; second half from {half}")
for name, worth in (("worth = the week's median", R.m), ("worth = lower of median and yesterday", R[["m", "y"]].min(axis=1))):
    print(name)
    R["gain"] = worth * CUT - R.p
    for lo, hi, text in ((0.005, 1, "under 1g"), (1, 1e9, "1g and up")):
        for least in (0, 0.15):
            for part, pm in (("1st half", R.day < half), ("2nd half", R.day >= half)):
                g = R[pm & (R.p >= lo) & (R.p < hi) & (R.gain > least * R.p)]; g = g.assign(gold=g.gain * g.u)
                t = g[g.groupby(["house", "t"]).gold.rank(ascending=False, method="first") <= 10]
                r1, r3 = t.d1 * CUT - t.p, t.d3 * CUT - t.p
                print(f"  {text:<10} gain over {least:.0%} {part}: top 10 lists, {len(t):>5} buys, made money after 1 day {(r1 > 0).mean():.0%}, 3 days {(r3 > 0).mean():.0%}, middle {(r3 / t.p).median():+.0%} | gold shown {t.gold.sum():>7,.0f}, got {(r3 * t.u).sum():>7,.0f} = {(r3 * t.u).sum() / t.gold.sum():.0%}")
