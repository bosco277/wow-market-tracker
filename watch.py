"""The watch list (v0.7.72, Phase 1): items and recipes you starred, per house, kept in the page address so each person's bookmark holds their own list.

Address values: wi = watched items, wr = watched recipes, each 'house:id.id.id|house:id' (for example wi=110:14342.12360|116:7080). Nothing is stored anywhere
else, so lists never mix between people; sharing a link shares a copy of the list. Phase 2 moves the lists to a per-person saved file (sign-in) so the hourly
job can send price alerts.
"""
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

PARAM_ITEMS, PARAM_RECIPES = "wi", "wr"
MAX_PER_HOUSE = 200


def parse(text) -> Dict[int, List[int]]:
    """'110:1.2|116:3' -> {110: [1, 2], 116: [3]}; anything unreadable is skipped, order kept, each id once."""
    out: Dict[int, List[int]] = {}
    for part in str(text or "").split("|"):
        if ":" not in part:
            continue
        h, ids = part.split(":", 1)
        try:
            house = int(h.strip())
        except ValueError:
            continue
        seen = out.setdefault(house, [])
        for x in ids.split("."):
            x = x.strip()
            if x.isdigit() and int(x) not in seen:
                seen.append(int(x))
    return {h: v[:MAX_PER_HOUSE] for h, v in out.items() if v}


def dump(lists: Dict[int, List[int]]) -> str:
    return "|".join(f"{h}:" + ".".join(str(i) for i in v) for h, v in sorted(lists.items()) if v)


def toggle(lists: Dict[int, List[int]], house: int, item: int, on: bool) -> Dict[int, List[int]]:
    """A copy with `item` added to (on) or removed from (off) `house`'s list."""
    out = {h: list(v) for h, v in lists.items()}
    cur = out.setdefault(int(house), [])
    if on and int(item) not in cur:
        cur.append(int(item))
    if not on and int(item) in cur:
        cur.remove(int(item))
    return {h: v for h, v in out.items() if v}


def labels(ids: Iterable[int], names: Iterable[str]) -> Dict[str, int]:
    """{name: id} for the 'Stop watching' box; when two watched things share a name, each shows its id, so removing one never removes the other."""
    pairs = [(int(i), str(n)) for i, n in zip(ids, names)]
    seen = [n for _, n in pairs]
    return {(n if seen.count(n) == 1 else f"{n} ({i})"): i for i, n in pairs}


ITEM_COLUMNS = ["Item", "Typical price (g)", "Price now (g)", "Current Price Conditions", "Lowest in the last 7 days (g)", "Stock-up price (g)",
                "Chance in 3 days (%)", "Buy now", "Sold/day (units)", "When to post", "Note"]


def hour_label(start, window: int = 3) -> str:
    """20 -> '8 PM - 11 PM' (US Eastern; the same words as engine/postwhen.hour_label, kept here so the app does not import the engine)."""
    if start is None or not np.isfinite(start):
        return ""

    def h12(h):
        h %= 24
        return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"
    s = int(start)
    return f"{h12(s)} - {h12(s + window)}"


def short_post(row: Optional[dict]) -> str:
    """'8 PM - 11 PM (+3.2%)', 'no reliable hour' or 'too few days', from one row of engine/h<house>/post_when.parquet."""
    if not row:
        return ""
    v = row.get("verdict")
    if v == "rhythm":
        return f"{hour_label(row.get('best_start'), int(row.get('window') or 3))} ({row.get('lift_test', 0):+.1%})"
    return "too few days" if v == "too few days" else "no reliable hour"


def post_text(row: Optional[dict]) -> str:
    """The full sentence (the same as engine/postwhen.post_text)."""
    if not row:
        return "When to post: no hourly history for this item on this house yet."
    days = int(row.get("days") or 0)
    v = row.get("verdict")
    if v == "too few days":
        t = f"When to post: not enough history yet ({days} days)."
    elif v == "rhythm":
        t = (f"When to post: {hour_label(row.get('best_start'), int(row.get('window') or 3))} US Eastern - its lowest listing has run "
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


def items_view(ids: Iterable[int], names: Dict[int, str], daily_house: pd.DataFrame, now_low: pd.Series, targets: Optional[pd.DataFrame],
               sold_day: Optional[pd.Series], post: Optional[pd.DataFrame], vendor_sell: Optional[pd.Series] = None) -> pd.DataFrame:
    """One row per watched item, in the order starred: typical (7-day median of the daily lowest price), now (lowest listing this hour), its condition against
    its own days, the lowest seen in 7 days, the Buy targets 'great' price with its chance, a Buy now tick when it is listed at or under that price now, sales,
    and when to post. An item with no auction data on this house says so and shows what a vendor pays. Gear comes in through daily_house and now_low like everything else (v0.7.88); it has no
    Buy target, so no stock-up price."""
    import craft as CR
    ids = [int(i) for i in ids]
    tg = targets.drop_duplicates("item_id").set_index("item_id") if targets is not None and len(targets) and "item_id" in targets.columns else pd.DataFrame()
    pw = post.drop_duplicates("item_id").set_index("item_id") if post is not None and len(post) and "item_id" in post.columns else pd.DataFrame()
    d = daily_house if daily_house is not None else pd.DataFrame()
    rows = []
    for i in ids:
        di = d[d["item_id"] == i] if len(d) else d
        vals = pd.to_numeric(di["price_day"], errors="coerce").to_numpy() if len(di) else np.array([])
        typ = float(np.nanmedian(vals)) if len(vals) and np.isfinite(vals).any() else np.nan
        low7 = float(pd.to_numeric(di["price_min"], errors="coerce").min()) if len(di) and "price_min" in di.columns else np.nan
        low7 = float(np.nanmin(vals)) if not np.isfinite(low7) and np.isfinite(vals).any() else low7
        nw = float(now_low.get(i, np.nan)) if now_low is not None else np.nan
        su = float(tg.at[i, "great_g"]) if len(tg) and i in tg.index and "great_g" in tg.columns else np.nan
        ch = float(tg.at[i, "great_p3d"]) * 100.0 if len(tg) and i in tg.index and "great_p3d" in tg.columns and pd.notna(tg.at[i, "great_p3d"]) else np.nan
        note = ""
        if not np.isfinite(typ) and not np.isfinite(nw):
            vs = float(vendor_sell.get(i, np.nan)) if vendor_sell is not None else np.nan
            note = "no auction data on this house" + (f"; a vendor pays {vs:.4f}g" if np.isfinite(vs) else "")
        rows.append({"_id": i, "Item": names.get(i) or f"Item {i}", "Typical price (g)": typ, "Price now (g)": nw,
                     "Current Price Conditions": CR.condition(nw, vals, high_is_good=False), "Lowest in the last 7 days (g)": low7,
                     "Stock-up price (g)": su, "Chance in 3 days (%)": ch, "Buy now": bool(np.isfinite(nw) and np.isfinite(su) and nw <= su),
                     "Sold/day (units)": float(sold_day.get(i, np.nan)) if sold_day is not None else np.nan,
                     "When to post": short_post(pw.loc[i].to_dict() if len(pw) and i in pw.index else None), "Note": note})
    return pd.DataFrame(rows, columns=["_id"] + ITEM_COLUMNS)


RECIPE_COLUMNS = ["Item crafted", "Realistic profit (g)", "Profit, typical (g)", "Profit now, one craft (g)", "Current Price Conditions", "Gold/hour, typical (g)", "Batch",
                  "Batch profit now (g)", "Reagents at stock-up price now", "When to post"]
REAGENT_COLUMNS = ["Recipe", "Reagent", "Price now (g)", "Stock-up price (g)", "Buy now"]


def recipes_view(ids: Iterable[int], ct: pd.DataFrame, nowb, targets: Optional[pd.DataFrame], post: Optional[pd.DataFrame], names: Dict[int, str],
                 vend_ids: Iterable[int] = ()) -> tuple:
    """(recipes table, reagents table) for the watched recipes, from the Crafting table (its plan, mode and batch as set on the Crafting tab). A reagent counts
    as at its stock-up price when its price now (cheapest 20 units) is at or under its 'great' Buy target; vendor reagents are left out."""
    ids = [int(i) for i in ids]
    empty = (pd.DataFrame(columns=["_id"] + RECIPE_COLUMNS), pd.DataFrame(columns=REAGENT_COLUMNS))
    if ct is None or ct.empty or not ids:
        return empty
    t = ct.set_index("recipe_id")
    tg = targets.drop_duplicates("item_id").set_index("item_id") if targets is not None and len(targets) and "item_id" in targets.columns else pd.DataFrame()
    pw = post.drop_duplicates("item_id").set_index("item_id") if post is not None and len(post) and "item_id" in post.columns else pd.DataFrame()
    vend = {int(i) for i in vend_ids}
    rrows, grows = [], []
    for rid in ids:
        if rid not in t.index:
            continue
        r = t.loc[rid]
        hit = tot = 0
        for i, u in (r["bom"] or {}).items():
            if int(i) in vend:
                continue
            nw = nowb.unit_price(int(i), float(u)) if nowb is not None else np.nan
            su = float(tg.at[int(i), "great_g"]) if len(tg) and int(i) in tg.index and "great_g" in tg.columns else np.nan
            ok = bool(np.isfinite(nw) and np.isfinite(su) and nw <= su)
            tot += 1
            hit += int(ok)
            grows.append({"Recipe": r["label"], "Reagent": names.get(int(i)) or f"Item {int(i)}", "Price now (g)": nw, "Stock-up price (g)": su, "Buy now": ok})
        p = int(r["crafted_item_id"])
        rrows.append({"_id": rid, "Item crafted": r["label"], "Realistic profit (g)": r["profit_real"], "Profit, typical (g)": r["profit_typ"], "Profit now, one craft (g)": r["profit_now"],
                      "Current Price Conditions": r["conditions"], "Gold/hour, typical (g)": r["gph"], "Batch": int(r["batch"]),
                      "Batch profit now (g)": r["batch_profit_now"], "Reagents at stock-up price now": f"{hit} of {tot}" if tot else "",
                      "When to post": short_post(pw.loc[p].to_dict() if len(pw) and p in pw.index else None) if r["best"] not in ("Vendor", "Disenchant") else ("vendor: any time" if r["best"] == "Vendor" else "disenchant: any time")})
    return pd.DataFrame(rrows, columns=["_id"] + RECIPE_COLUMNS), pd.DataFrame(grows, columns=REAGENT_COLUMNS)
