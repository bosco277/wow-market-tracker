"""Every item id ever listed: all 12 houses, auctions and commodities, one day in two of the packs (a listing lasts up to two days)."""
import os, sys, time, io
from datetime import date, timedelta
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.getcwd())
import pandas as pd, pyarrow.parquet as pq
from engine import forever as FV, foreverpack as FP
from engine.loader import HFStore
t0 = time.time(); st = FV.RetryStore(HFStore(FV.hf_repo(), os.environ["HF_TOKEN"]))
H = (110, 111, 113, 114, 116, 117, 119, 120, 121, 123, 124, 125)
def one(a):
    h, com, d = a; k = FP.pack_key(FV.source_name(h, com), d)
    try:
        b = st.read(k) if hasattr(st, "read") else st.read_range(k, 0, 10**10)
        f = pq.ParquetFile(io.BytesIO(b)); c = [x for x in f.schema.names if "item" in x.lower()][0]
        v = f.read(columns=[c]).to_pandas()[c].value_counts(); return pd.DataFrame(dict(house=h, com=com, day=d, item_id=v.index, n=v.values)), len(b), None
    except Exception as e: return None, 0, f"{h} {com} {d} {type(e).__name__} {FV.scrub(str(e))[:90]}"
x = one((110, False, date(2026, 12, 20))); print(x[1], x[2], None if x[0] is None else x[0].shape, round(time.time() - t0, 1), "s", flush=True)
if x[0] is None: sys.exit()
days = [date(2026, 11, 14) + timedelta(days=i) for i in range(0, 48, 2)] + [date(2026, 12, 31)]
jobs = [(h, c, d) for h in H for c in (False, True) for d in days]
with ThreadPoolExecutor(12) as ex: R = list(ex.map(one, jobs))
bad = [r[2] for r in R if r[2]]; print(len(jobs), "files", round(sum(r[1] for r in R) / 1e6), "MB", len(bad), "failed", bad[:4], round(time.time() - t0), "s")
pd.concat([r[0] for r in R if r[0] is not None], ignore_index=True).to_pickle(sys.argv[1] + r"\ever.pkl")
