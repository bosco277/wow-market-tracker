"""The Right now tab (v0.7.89): what to buy, craft and disenchant on one house this hour. No Streamlit in here, so it can be tested on its own.

Buy now. Items listed at or under their 'great' Buy target that should sell for more within days. Tested on a month of hourly prices in four houses, buying at the price listed and selling 3 days later
(analysis/2027-01-02-buy-now):
  - worth = the LOWER of the 7-day median and yesterday's price, after the cut. By the median alone the lists lost gold, because they filled up with items whose price had simply moved down.
  - under 1g a unit and at least 15% to gain: 71 to 81% of a top-10 list made money, and the lists kept 56 to 117% of the profit shown (up to 100 units of each item). At 1g and up the same rule gained in one half of the month and lost in the other, so those are not listed (the Buy targets tab has them).
Craft now. The Crafting table's realistic profit, for as many crafts as the listings allow and at most a quarter of what sells in a day: others sell too.
"""
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

import craft as CR

MAX_PRICE, MIN_PRICE = 1.0, 0.005      # gold per unit: the range where buying the dip paid in the test
MIN_GAIN = 0.15                        # after the cut, on what you pay
MAX_DEPTH = 0.50                       # further under its median than this is usually an odd listing
SHARE = 0.25                           # never more than this share of what the house sells in a day, bought or crafted: others sell too
BUY_COLUMNS = ["Item", "Price now (g)", "Pay at most (g)", "Buy (units)", "Cost (g)", "Sells for about (g)", "Profit after cut (g)", "Gain (%)", "Sold/day (units)"]
CRAFT_COLUMNS = ["Item crafted", "Profession", "Sell to", "Make up to (crafts)", "Realistic profit each (g)", "Realistic profit in all (g)", "Reagents cost in all (g)", "Sold/day (units)"]


def yesterday(hist: pd.DataFrame) -> pd.Series:
    """{item id: its price on the newest day of the history} (craft.history rows); an item without that day has none."""
    if hist is None or hist.empty:
        return pd.Series(dtype="float64")
    d = hist[hist["day"] == hist["day"].max()].drop_duplicates("item_id")
    return pd.Series(pd.to_numeric(d["price_day"], errors="coerce").to_numpy(dtype="float64"), index=d["item_id"].astype(int).to_numpy())


def buy_now(targets: Optional[pd.DataFrame], book: Optional[pd.DataFrame], hist: pd.DataFrame, sales: Optional[pd.Series], cut: float, names: Dict[int, str]) -> pd.DataFrame:
    """Every item that passes the rule at the top of this file, best total profit first. Units: everything listed at or under 'pay at most', no more than SHARE of a day's sales."""
    none = pd.DataFrame(columns=["_id"] + BUY_COLUMNS)
    if targets is None or targets.empty or book is None or book.empty or sales is None or not {"item_id", "great_g", "med7_g"} <= set(targets.columns):
        return none
    t = targets.drop_duplicates("item_id").set_index("item_id")[["great_g", "med7_g"]].astype("float64")
    t["sell"] = pd.concat([t["med7_g"], yesterday(hist).reindex(t.index)], axis=1).min(axis=1, skipna=False)
    t["worth"] = t["sell"] * (1.0 - float(cut))
    t["most"] = pd.concat([t["great_g"], t["worth"] / (1.0 + MIN_GAIN)], axis=1).min(axis=1, skipna=False)
    t["sold"] = sales.reindex(t.index).astype("float64")
    t["cap"] = np.floor(t["sold"] * SHARE)
    t["low"] = CR.now_prices(book).reindex(t.index)
    t = t[(t["low"] <= t["most"]) & (t["low"] >= MIN_PRICE) & (t["low"] < MAX_PRICE) & (t["low"] > t["med7_g"] * (1.0 - MAX_DEPTH)) & (t["cap"] >= 1)]
    if t.empty:
        return none
    b = book[book["item_id"].isin(t.index)].sort_values(["item_id", "price_gold"], kind="mergesort")
    b = b[b["price_gold"] <= b["item_id"].map(t["most"])]
    before = b.groupby("item_id")["quantity"].cumsum() - b["quantity"]
    take = np.minimum((b["item_id"].map(t["cap"]) - before).clip(lower=0), b["quantity"].astype("float64"))
    g = pd.DataFrame({"item_id": b["item_id"], "units": take, "cost": take * b["price_gold"]}).groupby("item_id").sum()
    t = t.join(g)
    profit = t["worth"] * t["units"] - t["cost"]
    out = pd.DataFrame({"_id": t.index.astype(int), "Item": [names.get(int(i)) or f"Item {int(i)}" for i in t.index], "Price now (g)": t["low"].to_numpy(), "Pay at most (g)": t["most"].to_numpy(),
                        "Buy (units)": t["units"].to_numpy(), "Cost (g)": t["cost"].to_numpy(), "Sells for about (g)": t["sell"].to_numpy(), "Profit after cut (g)": profit.to_numpy(),
                        "Gain (%)": (profit / t["cost"] * 100.0).to_numpy(), "Sold/day (units)": t["sold"].to_numpy()})
    return out.sort_values("Profit after cut (g)", ascending=False, kind="mergesort").reset_index(drop=True)


def craft_now(ct: pd.DataFrame, vend: pd.Series, nowb: "CR.NowBook", professions: Iterable[str] = (), share: float = SHARE) -> pd.DataFrame:
    """The crafts that should make the most gold right now, from the Crafting table: reagents bought up the live listings, sold at the realistic price (the week's lowest day). Crafts: as many as still
    add profit, at most `share` of what sells in a day (at least 1), one for a recipe with a cooldown; a vendor takes any number. Auction house crafts that sell less than one a day are left out."""
    cols = ["_id"] + CRAFT_COLUMNS
    if ct is None or ct.empty or "profit_real" not in ct.columns:
        return pd.DataFrame(columns=cols)
    t = ct[(ct["profit_real"] > 0) & ((ct["best"] == CR.VENDOR) | (ct["sold_day"] >= 1))]
    want = {p for p in professions}
    t = t[t["profession"].isin(want)] if want else t
    rows = []
    for r in t.itertuples():
        k = CR.suggest_batch(r.bom, r.sells_real, vend, nowb)
        if r.best != CR.VENDOR:
            k = min(k, max(int(r.sold_day * share // r.qty), 1))
        k = min(k, 1) if r.cooldown_s > 0 else k
        total = CR.batch_profit(r.bom, r.sells_real, vend, nowb, k) if k > 0 else 0.0
        if total > 0:
            rows.append((int(r.recipe_id), r.label, r.profession, r.best, k, total / k, total, k * r.sells_real - total, r.sold_day if r.best != CR.VENDOR else np.nan))
    return pd.DataFrame(rows, columns=cols).sort_values("Realistic profit in all (g)", ascending=False, kind="mergesort").reset_index(drop=True)
