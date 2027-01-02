"""Ways to score an item's record, compared on all stored days (Nov 14 to Dec 31 2026, 12 houses)."""
import os, sys, time
sys.path.insert(0, os.getcwd())
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np
import forever_lib as F
from engine import forever as FV
from engine.loader import HFStore
s = sys.argv[1]; t0 = time.time()
if not os.path.exists(s + r"\alldaily.pkl"):
    st = FV.RetryStore(HFStore(FV.hf_repo(), os.environ["HF_TOKEN"])); L = [o for o in st.list("daily/") if F.day_of_key(o.key)]
    with ThreadPoolExecutor(8) as ex: B = list(ex.map(lambda o: st.read_range(o.key, 0, o.size), L))
    print(len(L), "files", round(sum(map(len, B)) / 1e6, 1), "MB", L[0].key, L[-1].key); F.read_daily(B).to_pickle(s + r"\alldaily.pkl")
D = pd.read_pickle(s + r"\alldaily.pkl"); D = D[(D.kind == "commodity") & (D.hours >= 12)].copy(); D["day"] = pd.to_datetime(D.day); print(D.shape, D.day.min().date(), D.day.max().date(), round(time.time() - t0), "s")
print(D.groupby("day").agg(houses=("house", "nunique"), rows=("item_id", "size"), sold=("sold_day", "count")).iloc[[0, 1, 2, 3, 4, -3, -2, -1]].to_string())
days = pd.date_range(D.day.min(), D.day.max()); K = ["house", "item_id"]
W = {c: D.pivot_table(index=K, columns="day", values=c).reindex(columns=days) for c in ("sold_day", "price_day", "sold_high_day", "sold_low_day", "active_share")}
ix = W["sold_day"].index; W = {c: v.reindex(ix).to_numpy() for c, v in W.items()}
def w(c, a, b):
    X = W[c][:, a:b]; n = np.isfinite(X).sum(1); return np.where(n >= 2, np.nansum(X, 1) / np.maximum(n, 1), np.nan)
T = range(3, len(days) - 2); ok = np.full((len(ix), len(days)), np.nan); hi = ok.copy(); old = ok.copy()
for t in T:
    a, b, p, q = w("sold_day", t-3, t), w("sold_day", t, t+3), w("price_day", t-3, t), w("price_day", t, t+3); h = w("sold_high_day", t-3, t)
    v = np.isfinite(a) & np.isfinite(b) & (p > 0) & (q > 0) & (h >= 20)
    with np.errstate(all="ignore"): g = (np.abs(np.log((b+1)/(a+1))) <= np.log(1.5)) & (np.abs(np.log(q/p)) <= np.log(1.2))
    ok[v, t] = g[v]; l = w("sold_low_day", t-3, t); act = w("active_share", t-3, t); old[v, t] = np.where(((act < .3) & (a < 500)) | (h / np.maximum(l, 1) > 5), 0, 1)[v]
def rec(t, mode, span, half=None):
    c = np.arange(t - 3, 2, -3 if mode == "every3" else -1)           # checks whose outcome days are over by t
    c = c[c >= 3]
    if span: c = c[c > t - span]
    if not len(c): return np.zeros(len(ix)), np.full(len(ix), np.nan)
    O = ok[:, c]; f = np.isfinite(O); wt = (0.5 ** ((t - 3 - c) / half) if half else np.ones(len(c))) * (1 if mode == "every3" else 1/3)
    n = (f * wt).sum(1); return n, (np.nansum(O * wt, 1) + 1) / (n + 3)
from itertools import product
def auc(x, y):
    r = pd.Series(x).rank().to_numpy(); n1 = y.sum(); return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
for name, mode, span, half in (("every 3rd day, all", "every3", None, None), ("every day, all", "daily", None, None), ("every day, 30 d", "daily", 30, None), ("every day, half-life 21 d", "daily", None, 21), ("every day, half-life 10 d", "daily", None, 10)):
    P = []
    for t in range(18, len(days) - 2, 3):
        n, r = rec(t, mode, span, half); v = np.isfinite(ok[:, t]); P.append(pd.DataFrame(dict(t=t, n=n[v], r=np.where(n[v] > 0, r[v], 1/3), y=ok[v, t], old=old[v, t])))
    P = pd.concat(P); P["half"] = np.where(P.t < 33, "first", "second"); P["lab"] = np.select([(P.n >= 5) & (P.r >= .65), (P.n >= 3) & (P.r >= .4)], ["High", "Medium"], "Low")
    print(f"== {name}: ranking quality {auc(P.r, P.y):.3f} (today's label {auc(P.old, P.y):.3f}), first {auc(P[P.half=='first'].r, P[P.half=='first'].y):.3f} second {auc(P[P.half=='second'].r, P[P.half=='second'].y):.3f}")
    print(P.pivot_table(index="lab", columns="half", values="y", aggfunc=["mean", "size"]).round(2).to_string())
np.savez(s + r"\conf_ok.npz", ok=ok, old=old)
