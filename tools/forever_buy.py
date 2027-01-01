"""Forever buy targets: the app's Buy targets tab for each WoW Forever auction house (the same engine/targets.py the retail tab was built on).

    python tools/forever_buy.py                    # report only: every house with hourly history, the last 60 stored days
    python tools/forever_buy.py --save             # store the tables
    python tools/forever_buy.py --houses 110,116 --days 30

For each house it reads that house's hourly history (hourly/h<house>/h_YYYY-MM-DD.parquet, written by the "Forever daily tables" job; never pooled with another
house), and works out, per item, three buy-below prices against the item's own last 7 days, how often each was reached on later days (calibrated on history the
tool had not seen), and which hours of the day are cheapest. Item groups are the items' subclasses (Cloth, Herb, Metal & Stone ...) from the stored item table.
The resale check uses the house's auction house cut (Alliance / Horde 5%, neutral 15%; checked in game Dec 1, Horde taken to match Alliance).
Stored in the Forever dataset: engine/h<house>/buy_targets.parquet, buy_calibration.parquet, buy_when.parquet, buy_meta.parquet, in one commit.
A house with too little history keeps whatever was stored before. Nothing is deleted. Needs HF_TOKEN.
"""
import argparse
import io
import os
import re
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402

from engine import forever as FV  # noqa: E402
from engine import foreverdaily as FD  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine import postwhen as PW  # noqa: E402
from engine import targets as Tg  # noqa: E402
from engine import windows as W  # noqa: E402
from engine.loader import HFStore  # noqa: E402
import forever_derive as FDV  # noqa: E402
import forever_tables as FT  # noqa: E402

NEEDED = ["item_id", "ts", "floor_gold", "p15", "u5", "blip", "flag_wipe", "flag_long_gap"]
DAY_RE = re.compile(r"^hourly/h(\d+)/h_(\d{4}-\d{2}-\d{2})\.parquet$")


def history_keys(store, house):
    """[(day, key, size)] of the house's stored hourly days, oldest first."""
    out = []
    for o in store.list(f"{FD.HOURLY_DIR}/h{int(house)}/"):
        m = DAY_RE.match(o.key)
        if m and int(m.group(1)) == int(house):
            out.append((m.group(2), o.key, o.size))
    return sorted(out)


def read_history(store, house, days):
    keys = history_keys(store, house)
    if days and len(keys) > days:
        keys = keys[-days:]
    parts = []
    for _, k, size in keys:
        df = FD.hourly_from_bytes(store.read_range(k, 0, size))
        parts.append(df[[c for c in NEEDED if c in df.columns]])
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=NEEDED)), [d for d, _, _ in keys]


def item_groups(store):
    """item_id, group (subclass, else class), name from the stored item table; empty if it is not there."""
    data = FT.read_key(store, T.KEYS["items"])
    if not data:
        return pd.DataFrame(columns=["item_id", "group", "name"])
    try:
        t = pd.read_csv(io.BytesIO(data), compression="gzip", keep_default_na=False, na_values=[""])
        sub = t.get("item_subclass", pd.Series("", index=t.index)).fillna("").astype(str)
        cls = t.get("item_class", pd.Series("", index=t.index)).fillna("").astype(str)
        g = pd.DataFrame({"item_id": pd.to_numeric(t["item_id"], errors="coerce"), "group": sub.where(sub.str.len() > 0, cls),
                          "name": t.get("name", pd.Series("", index=t.index)).fillna("").astype(str)}).dropna(subset=["item_id"])
        g["item_id"] = g["item_id"].astype(int)
        return g[g["group"].str.len() > 0].drop_duplicates("item_id").reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=["item_id", "group", "name"])


EXTREME_DEPTH = 0.50      # the same line as the app's "Include extreme discounts" box (lib.BUY_EXTREME; a test keeps them equal)


def look_cell(r: dict, t: str) -> str:
    """One target in the report sample: price, chance within 3 days, and a word when it is extreme or has no graded chance."""
    g, p, d = r.get(t + "_g"), r.get(t + "_p3d"), r.get(t + "_depth")
    if g is None or pd.isna(g):
        return f"{t} -"
    note = []
    if pd.notna(p):
        note.append(f"{p:.0%}")
    else:
        note.append("no chance")
    if d is not None and pd.notna(d) and d >= EXTREME_DEPTH:
        note.append("extreme")
    return f"{t} {g:.4f} ({', '.join(note)})"


def run(args, store, now=None, commit=FT.hf_commit):
    now = now or datetime.now(timezone.utc)
    t0 = time.time()
    save = bool(getattr(args, "save", False))
    days = int(getattr(args, "days", 60))
    lines = []
    out = lines.append
    code = 0
    avail = [h for h in FV.houses_in_store(store) if h not in T.EMPTY_HOUSES]
    houses = [h for h in FV.parse_houses(getattr(args, "houses", "all"), avail) if h in avail]
    labels = FDV.house_labels(houses)
    out("### forever buy targets")
    out(f"run at {now.strftime('%Y-%m-%d %H:%M')} UTC; houses {', '.join(map(str, houses)) or 'none'}; up to the last {days} stored days of hourly history; "
        + ("SAVE" if save else "REPORT ONLY (save = no)"))
    out(f"Auction house cut for the resale check (checked in game Dec 1): Alliance and Horde {FDV.AH_CUTS['alliance']:.0%}, neutral {FDV.AH_CUTS['neutral']:.0%}.")
    if not houses:
        out("Nothing to do: no house to read.")
        return dict(text="\n".join(lines), code=1, files={})
    groups = item_groups(store)
    names = dict(zip(groups["item_id"], groups["name"])) if len(groups) else {}
    out(f"Item groups: {groups['group'].nunique() if len(groups) else 0} (item subclasses) for {len(groups):,} items.")
    out("")
    out(f"  {'house':>5} {'days':>4}  {'first':<10} {'last':<10} {'items':>6} {'on list':>7} {'graded rows':>11} {'secs':>5}")
    files, tops, posts = {}, {}, {}
    for h in houses:
        t1 = time.time()
        try:
            hl, got = read_history(store, h, days)
            if hl.empty:
                out(f"  {h:>5} no hourly history stored yet (the Forever daily tables job writes it); nothing changed")
                continue
            cut = FDV.AH_CUTS.get((labels.get(str(h)) or {}).get("faction"), FDV.AH_CUTS["alliance"])
            wcfg = W.WindowConfig(cut=cut)
            tg = Tg.analyze_targets(hl, groups if len(groups) else None, wcfg,
                                    Tg.TargetConfig(lookback_days=7, tier_edges=wcfg.tiers, min_items=wcfg.min_items))
            tables = Tg.export_tables(tg, built_at=pd.Timestamp(now).tz_convert(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now))
            out(f"  {h:>5} {len(got):>4}  {got[0]:<10} {got[-1]:<10} {tg['items']:>6,} {len(tg['list']):>7,} {len(tg['calibration']):>11,} {time.time() - t1:>5.0f}")
            if not len(tg["list"]):
                out(f"        not enough history for targets yet (an item needs about {int(0.75 * 7)} of its last 7 days); the stored tables are left as they are")
                continue
            for name, df in tables.items():
                files[FDV.key_for(h, name)] = FDV.to_bytes(df)
            tops[h] = tg["list"]
            pw = PW.post_when(hl)                               # v0.7.72: when to post, per item (hour of day; day of week once there is enough history)
            files[FDV.key_for(h, "post_when")] = FDV.to_bytes(pw)
            posts[h] = pw
        except Exception as e:
            code = 1
            out(f"  {h:>5} FAILED: {FDV.cause(e)}")
    look = next((h for h in (110, 113, 116) if h in tops), next(iter(tops), None))
    if look is not None:
        lst = tops[look]                                       # already sorted by score_g: units usually near the floor x how far the great target is under the median
        tiers = [c[:-2] for c in lst.columns if c.endswith("_g") and c not in ("med7_g", "last_g", "score_g")]
        out("")
        extreme = lst["great_depth"].fillna(0.0) >= EXTREME_DEPTH if "great_depth" in lst.columns else pd.Series(False, index=lst.index)
        out(f"### a look: house {look}, top 8 of the list as the app shows it by default (prices in gold; p3d = chance the price is reached within 3 days, from replayed history)")
        for r in lst[~extreme].head(8).to_dict("records"):
            nm = r.get("name") if isinstance(r.get("name"), str) and r.get("name") else names.get(int(r["item_id"]), f"Item {int(r['item_id'])}")
            parts = [f"median {r['med7_g']:.4f}"] + [look_cell(r, t) for t in tiers]
            out(f"  {nm[:28]:<28} " + "  ".join(parts))
        if extreme.any():
            out(f"  Left out above: {int(extreme.sum()):,} item(s) whose great target is {EXTREME_DEPTH:.0%}+ under the median (a one-off listing or a price that swings between two levels; "
                "the app hides them unless 'Include extreme discounts' is ticked). A target marked 'extreme' is that far under; 'no chance' = too few graded days at that depth.")
    if posts:
        out("")
        out("### when to post (hour of day, US Eastern; learned on the first half of the days, graded on the second)")
        for h, pw in posts.items():
            n = len(pw)
            r = int((pw["verdict"] == "rhythm").sum()) if n else 0
            few = int((pw["verdict"] == "too few days").sum()) if n else 0
            wd = pw["weekday_days_needed"].min() if n else None
            out(f"  {h:>5} {n:>6,} items: {r:,} with a reliable best hour, {n - r - few:,} with none, {few:,} with too few days"
                + (f"; day of week needs {int(wd)} more days" if wd else "; day of week: on"))
        if look in posts and len(posts[look]):
            best = posts[look][posts[look]["verdict"] == "rhythm"].sort_values("lift_test", ascending=False).head(5)
            for r in best.to_dict("records"):
                out(f"        {names.get(int(r['item_id']), 'Item ' + str(int(r['item_id'])))[:28]:<28} {PW.hour_label(r['best_start'], int(r['window'])):<15} "
                    f"{r['lift_test']:+.1%} on unseen days (replication {r['replication']:.2f})")
    out("")
    total = sum(len(v) for v in files.values())
    out(f"{len(files)} file(s), {FT.kb(total)}; {time.time() - t0:.0f} s.")
    if save and files:
        try:
            commit(files, f"forever buy targets and post timing: {len(tops)} house(s)")
            out("Saved in one commit.")
        except Exception as e:
            code = 1
            out(f"UPLOAD FAILED: {FDV.cause(e)}")
    elif files:
        out("Report only: nothing stored.")
    return dict(text="\n".join(lines), code=code, files=files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--houses", default="all")
    ap.add_argument("--days", type=int, default=60, help="use at most the last N stored days of hourly history (default 60)")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_buy needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        print(f"forever_buy failed: {FV.scrub(e)}")
        return 1
    print(r["text"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_buy.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
