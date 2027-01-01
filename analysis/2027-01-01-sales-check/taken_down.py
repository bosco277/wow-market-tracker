"""How much of the gear sales counts could be listings that were only taken down? Needs HF_TOKEN (read). Run from the repository root."""
import os, sys
import numpy as np, pandas as pd
root = os.getcwd()
sys.path[:0] = [root, os.path.join(root, "tools")]
from engine import forever as FV, forevergear as G
from engine.loader import HFStore
import craft as CR
import forever_gear as FG
st = FV.RetryStore(HFStore(FV.hf_repo(), os.environ["HF_TOKEN"]))
names = G.suffix_names()
ids = G.craft_ids(CR.read_table(FG.FT.read_key(st, CR.RECIPES_KEY)), CR.read_table(FG.FT.read_key(st, CR.REAGENTS_KEY)))
for h in (110, 111):
    runs, t, info = G.window(st, FV.source_name(h, False), pd.Timestamp("2027-01-01 23:00"), 5, ids, names)
    lst = G.listings(runs, t)
    sl = G.sales(lst, t)
    e = G.exits(runs, lst, t, pd.Series({v: str(i) for v, i in runs.drop_duplicates("variant").set_index("variant")["item_id"].items()}))
    e = e[e["left"].isin(G.LONG)]
    p = e.pivot_table(index="place", columns="gone", values="hours", aggfunc="sum").fillna(0)
    p["hours"] = p.sum(axis=1)
    for c in ("gone", "reposted"):
        p[c + " %/h"] = 100 * p[c] / p["hours"]
    print("house", h, "days", round((t[-1] - t[0]) / np.timedelta64(1, "D"), 1)); print(p.round(2).to_string())
    c, d = p.loc["cheapest"], p.loc["dearer"]
    for k, cols in (("low", ["gone"]), ("high", ["gone", "reposted"])):
        r = sum(d[x] for x in cols) / d["hours"]
        print(f"  {k}: cheapest leave {sum(c[x] for x in cols) / c['hours']:.1%} an hour, dearer ones {r:.1%}: at that rate {r * c['hours'] / sum(c[x] for x in cols):.0%} of the {k} count's cheapest would be taken down")
    print("  high count made of:", {"gone, cheapest": round(sl[(sl.low > 0)].low.sum()), "followed by the same": round(sl[(sl.high > 0) & (sl.fate == "relisted")].high.sum()), "last copy": round(sl[(sl.high > 0) & (sl.low == 0) & (sl.fate == "left")].high.sum())}, "pieces", "| average pieces per listing", round(sl[sl.high > 0].high.mean(), 2))
    rl = sl[(sl.fate == "relisted") & (sl.high > 0)]
    top = sl.groupby("item_id").high.sum().sort_values(ascending=False); print("  share of the high count from the 10 busiest items", round(top.head(10).sum() / top.sum(), 2))
