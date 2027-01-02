"""How much of a shown craft profit is left when you sell 1 or 3 days later, and which way of stating it holds best (v0.7.87).

python check.py <folder>   the folder holds tables.pkl: {"tables": the four static tables by their key, "daily": 30 days of daily files, (house, "gear_daily"): that house's gear days}. Stays off the repo.
For every recipe, house and day: reagents bought at that day's prices, the item sold at a later day's lowest price after the cut. Only crafts sold on the auction house, no crafted reagents.
Ways compared: shown = the week's middle value (the app until v0.7.86); q25 = the lower quarter of the week's days; min = the week's lowest day (chosen); adapt5 / adapt20 = min for what sells under
5 / 20 a day, q25 for the rest. Always the newest day when that is lower."""
import os, sys, pickle
root, s = os.getcwd(), sys.argv[1]
sys.path[:0] = [root]
import numpy as np, pandas as pd
import craft as CR
D = pickle.load(open(s + "/tables.pkl", "rb")); T = D["tables"]
book, regs = CR.recipe_book(T[CR.RECIPES_KEY], T[CR.REAGENTS_KEY]); vend = CR.vendor_items(T[CR.ITEMS_KEY]); _, sellv = CR.vendor_prices(T[CR.ITEMS_KEY])
daily = D["daily"]; daily = daily[daily["day"].astype(str) < "2027-01-01"]
book = book[~book.qty_missing].set_index("recipe_id", drop=False)
out = []
for h in (110, 111, 113, 119, 116):
    cut = .15 if h == 116 else .05
    hist, days = CR.history(daily, h, days=60); hist = CR.with_gear(hist, days, D[h, "gear_daily"])
    BUY, LOW = CR.price_matrix(hist, days, vend)
    gear = set(hist.loc[hist.sold_high_day.notna(), "item_id"])
    SL = hist.pivot_table(index="item_id", columns="day", values="sold_low_day", aggfunc="first").reindex(columns=days)
    SH = hist.pivot_table(index="item_id", columns="day", values="sold_high_day", aggfunc="first").reindex(columns=days)
    SD = SH.combine_first(SL)
    p = book.crafted_item_id.to_numpy(); q = book.qty.to_numpy()
    S = pd.DataFrame(LOW.reindex(p).to_numpy() * q[:, None] * (1 - cut), index=book.index, columns=days)
    sold = pd.DataFrame(SD.reindex(p).to_numpy(), index=book.index, columns=days)
    m = regs[regs.recipe_id.isin(book.index)].join(BUY, on="reagent_item_id"); v = m[days].mul(m.quantity, axis=0)
    C = v.groupby(m.recipe_id).sum().mask(v.isna().groupby(m.recipe_id).any()).reindex(book.index)
    vv = sellv.reindex(p).to_numpy() * q
    n = len(days)
    for o in range(6, n - 1):
        w = days[o - 6:o + 1]
        t = pd.DataFrame(dict(house=h, day=days[o], item=p, gear=[i in gear for i in p], s_typ=S[w].median(axis=1), s_last=S[days[o]], s_low=S[w].min(axis=1), s_q25=S[w].quantile(.25, axis=1),
                              s3=S[w[-3:]].median(axis=1), c_typ=C[w].median(axis=1), c_last=C[days[o]], sd=sold[w].median(axis=1), nd=S[w].notna().sum(axis=1), vend=vv,
                              vol=np.log(S[w]).std(axis=1)), index=book.index)
        t["profit_typ"] = t.s_typ - t.c_typ
        for k in (1, 2, 3):
            if o + k < n: t[f"s_f{k}"] = S[days[o + k]]; t[f"sold_f{k}"] = sold[days[o + 1:o + k + 1]].sum(axis=1, min_count=1)
        out.append(t.reset_index())
R = pd.concat(out); R = R[R.s_typ.notna() & R.c_last.notna() & ~(R.vend >= R.s_typ)]
print(R.shape, R.day.min(), R.day.max(), R.groupby("house").size().to_dict())

R = R[R.s_last.notna()].copy()
days = sorted(R.day.unique()); half = days[len(days) // 2]
sd = R.sd.fillna(0)
mn = R[["s_low", "s_last"]].min(axis=1); q = R[["s_q25", "s_last"]].min(axis=1)
R["shown"] = R.profit_typ; R["q25"] = q - R.c_last; R["min"] = mn - R.c_last
R["adapt5"] = np.where(sd < 5, mn, q) - R.c_last
R["adapt20"] = np.where(sd < 20, mn, q) - R.c_last
R["bucket"] = pd.cut(sd, [-1, .99, 5, 20, 1e9], labels=["0", "1-5", "5-20", "20+"])
C = ["shown", "q25", "adapt5", "adapt20", "min"]
def line(t, c, r): return f"shown {t[c].sum():>7,.0f} got {r.sum():>7,.0f} kept {r.sum()/t[c].sum():.0%} middle {(r/t[c]).median():.0%} under half {(r<t[c]/2).mean():.0%} lost {(r<=0).mean():.0%}"
for nm, H in (("faction", [110,111,113,119]), ("neutral", [116])):
  for part, g1 in (("1st", R[R.day < half]), ("2nd", R[R.day >= half])):
    for k in (1, 3):
        g0 = g1[g1.house.isin(H) & g1[f"s_f{k}"].notna()]
        for c in C:
            g = g0[g0[c] > 0]; t = g[g.groupby(["house", "day"])[c].rank(ascending=False, method="first") <= 50]
            print(nm, part, f"+{k} top50 {c:<8}", line(t, c, t[f"s_f{k}"] - t.c_last))
g0 = R[R.s_f3.notna() & (R.house != 116)]
for c in ("shown", "q25", "min"):
    for a, b in g0[g0[c] >= 1].groupby("bucket", observed=True): print(f"+3, {c} >= 1g, sold/day {a:<5}", len(b), line(b, c, b.s_f3 - b.c_last))
# order: does weighing speed in find crafts that hold better? count of the top 50 that later made at least 80% of the shown number
g0 = g0.assign(r=g0.s_f3 - g0.c_last)
for c in C:
    g = g0[g0[c] > 0]; t = g[g.groupby(["house", "day"])[c].rank(ascending=False, method="first") <= 50]; print(c, "median sold/day of the top 50", t.sd.median(), "share under 1 a day", round((t.sd.fillna(0) < 1).mean(), 2))
