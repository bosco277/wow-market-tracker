"""The Flips tab replayed on Forever's own listings: what it would have shown, and what came of it. Needs HF_TOKEN as the jobs use it; prints only totals.
Run from the repository's root, once per house: python analysis/2027-01-02-flips/check.py 110 2026-12-16 2026-12-19 (about 3 minutes; 113 2026-12-25 2026-12-28 was the other one)"""
import os, sys
from datetime import date, timedelta
root = os.getcwd(); sys.path[:0] = [root, os.path.join(root, "tools")]
import numpy as np, pandas as pd
from engine import forever as FV, foreverdaily as FD, shelf_backtest as SB
from engine.loader import HFStore
import forever_gear as FG

house, a, b, CUT = int(sys.argv[1]), date.fromisoformat(sys.argv[2]), date.fromisoformat(sys.argv[3]), 0.95
store = FV.RetryStore(HFStore(FV.hf_repo(), os.environ["HF_TOKEN"]))
F = SB.backtest_shelves(FV.load_house(store, house, a, b, kinds=("commodity",), on_error="skip").snapshots("commodity"), step=3)
print(SB.summarize_backtest(F).round(2).head(4).to_string())
H = pd.concat([FD.hourly_from_bytes(FG.FT.read_key(store, FD.hourly_key(house, str(a + timedelta(days=n))))) for n in range((b - a).days + 3)])
x = H.assign(t=H["ts"].dt.floor("h")).drop_duplicates(["t", "item_id"]).pivot(index="t", columns="item_id", values="floor_gold"); x = x.reindex(pd.date_range(x.index.min(), x.index.max(), freq="h"))
later, best = x.rolling(24, min_periods=12).median().shift(-24), x[::-1].rolling(24, min_periods=6).max()[::-1].shift(-1)
F = F[F.first_seen & F.item_id.isin(x.columns)].copy()
r, c = x.index.get_indexer(F.t0.dt.floor("h")), x.columns.get_indexer(F.item_id)
F["later"], F["hit"] = later.to_numpy()[r, c], best.to_numpy()[r, c] >= F.target_gold * 0.98
F = F[F.later.notna()]; F["plan"] = (F.target_gold * CUT - F.avg_price_gold) * F.units
F["low"] = (F[["later", "target_gold"]].min(axis=1) * CUT - F.avg_price_gold) * F.units                     # sold at the next day's price, never above the relist price
F["high"] = F["low"].where(~F.hit, F.plan)                                                                  # sold at the relist price whenever that price was seen within 24 hours
q = F[F.verdict == "candidate"]; usual = q.target_gold <= q.long_median_gold
for name, g in (("candidates", q), ("  relist price at or under the usual price", q[usual]), ("  relist price above it", q[~usual]), ("weak", F[F.verdict == "weak"])):
    print(f"{house} {name:<44}{len(g):>5} | relist price seen within a day {g.hit.mean():.0%} | of the profit shown: {g.high.sum() / g.plan.sum():.0%} if sold whenever that price was seen, {g.low.sum() / g.plan.sum():.0%} at the next day's price")
