"""Does an item's own record say how far its numbers can be trusted? Checks every 3 days: sales/day and price of the last 3 days against the next 3."""
import sys
import pandas as pd, numpy as np
D = pd.read_pickle(sys.argv[1] + r"\review.pkl")["daily"]; D = D[(D.kind == "commodity") & (D.hours >= 12)].copy(); D["day"] = pd.to_datetime(D.day)
print(D.day.min().date(), D.day.max().date(), D.house.nunique(), "houses")
days = pd.date_range(D.day.min(), D.day.max()); K = ["house", "item_id"]
def wide(c): return D.pivot_table(index=K, columns="day", values=c).reindex(columns=days)
S, P, LO, HI, A = (wide(c) for c in ("sold_day", "price_day", "sold_low_day", "sold_high_day", "active_share"))
def w(X, a, b): return X.iloc[:, a:b].mean(axis=1).where(X.iloc[:, a:b].notna().sum(axis=1) >= 2)
rows = []
for t in range(3, len(days) - 2, 3):
    r = pd.DataFrame({"s0": w(S, t-3, t), "s1": w(S, t, t+3), "p0": w(P, t-3, t), "p1": w(P, t, t+3), "lo": w(LO, t-3, t), "hi": w(HI, t-3, t), "act": w(A, t-3, t)}); r["t"] = t; rows.append(r)
X = pd.concat(rows).reset_index().dropna(subset=["s0", "s1", "p0", "p1"]); X = X[X.hi >= 20]
X["es"] = np.abs(np.log((X.s1 + 1) / (X.s0 + 1))); X["ep"] = np.abs(np.log(X.p1 / X.p0)); X["ok"] = (X.es <= np.log(1.5)) & (X.ep <= np.log(1.2))
X["old"] = np.where(((X.act < .3) & (X.s0 < 500)) | (X.hi / X.lo.clip(lower=1) > 5), "Low", "Medium")
X = X.sort_values(K + ["t"]); g = X.groupby(K); X["n"] = g.cumcount(); X["good"] = g.ok.cumsum() - X.ok; X["rec"] = (X.good + 1) / (X.n + 3)
print("checks", len(X), "held", round(X.ok.mean(), 3)); print("today's label:\n", X.groupby("old").ok.agg(["mean", "size"]).round(3).to_string())
Y = X[X.n >= 5]; Y = Y.assign(bin=pd.cut(Y.rec, [0, .2, .35, .5, .65, .8, 1]), half=np.where(Y.t < Y.t.median(), "earlier", "later")); print(Y.pivot_table(index="bin", columns="half", values="ok", aggfunc=["mean", "size"], observed=True).round(2).to_string())
def lab(d): return np.select([(d.n >= 5) & (d.rec >= .65), (d.n >= 3) & (d.rec >= .4)], ["High", "Medium"], "Low")
X["new"] = lab(X); print("new label, how often the next 3 days held:"); print(X[X.n >= 3].assign(half=lambda d: np.where(d.t < d.t.median(), "earlier", "later")).pivot_table(index="new", columns="half", values="ok", aggfunc=["mean", "size"]).round(2).to_string())
print("share of items by label over time (house 110):"); q = X[X.house == 110]; print(pd.crosstab(q.t.map(lambda t: days[t].date()), q.new, normalize="index").round(2).to_string())
l = X[X.t == X.t.max()]; print("latest, all houses:\n", pd.crosstab(l.house, l.new).to_string()); print(pd.crosstab(l.old, l.new))
print("typical miss by label: sales", X[X.n >= 3].groupby("new").es.median().pipe(np.exp).round(2).to_dict(), "price", X[X.n >= 3].groupby("new").ep.median().pipe(np.exp).round(3).to_dict())
print("today's label on the same checks (3 or more before):", X[X.n >= 3].groupby("old").ok.mean().round(2).to_dict())
