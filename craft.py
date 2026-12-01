"""Crafting on WoW Forever (v0.7.63): what every recipe earns on one auction house, from its price history, and items a vendor pays more for than the auction house asks.

Inputs (all in the Forever dataset; nothing here downloads):
  tables/forever_recipes.csv.gz, tables/forever_reagents.csv.gz   every recipe, what it makes (and how many) and its reagents
  tables/forever_items.csv.gz                                       names, vendor sell price (sell_price_copper) and vendor buy price (purchase_price_copper)
  daily/d_YYYY-MM-DD.csv.gz                                         one row per house, item and US Eastern day: the day's typical lowest price, units seen sold
  engine/h<house>/book_now.parquet                                  the newest hourly order book (every item listed)

Per recipe, two outlets for what it makes:
  auction house   the item's typical lowest price that day x how many the recipe makes, less the house's AH cut (assumed: 5% faction, 15% neutral)
  vendor          the vendor sell price x how many it makes: no cut, no deposit, sells at once
Reagents cost their typical lowest price that day. A reagent that never shows on this auction house in the window but has a vendor buy price is priced at that vendor price
and marked "check vendor": the item data gives every item a buy price, not whether a vendor really sells it.

Typical profit = the median over the window's days of (outlet value - reagent cost), each day priced with that day's prices. "Pays" = the share of those days the best outlet
was profitable. Profit now = the same sum at the newest hourly prices. Batch size is not modelled yet: one craft at the lowest prices.
"""
import io
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

COPPER_PER_GOLD = 10000.0
DAYS = 7                    # days of history behind "typical"
MIN_DAY_HOURS = 12          # an item-day with fewer usable hours is not used (the daily job trims the edges of its window, so the newest stored day is often partial)
RECIPES_KEY = "tables/forever_recipes.csv.gz"
REAGENTS_KEY = "tables/forever_reagents.csv.gz"
ITEMS_KEY = "tables/forever_items.csv.gz"
AH, VENDOR = "Auction house", "Vendor"


def read_table(data: Optional[bytes]) -> pd.DataFrame:
    """A stored gzip CSV table, or an empty frame when it is missing or unreadable."""
    if not data:
        return pd.DataFrame()
    try:
        return pd.read_csv(io.BytesIO(data), compression="gzip", keep_default_na=False, na_values=[""])
    except Exception:
        return pd.DataFrame()


def is_test_profession(name) -> bool:
    n = str(name or "").lower()
    return "[dnt]" in n or n.startswith("test profession")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def recipe_book(recipes: pd.DataFrame, reagents: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(recipes, reagents) ready to price. Recipes: recipe_id, recipe, profession, crafted_item_id, crafted_item, qty (the average of the crafted quantity's min and max,
    1 when the data has none), qty_missing (a reagent without a usable amount: the recipe cannot be priced). Placeholder professions and recipes that make no item are dropped,
    and so are recipes without reagents."""
    rcols = ["recipe_id", "recipe", "profession", "crafted_item_id", "crafted_item", "qty", "qty_missing"]
    gcols = ["recipe_id", "reagent_item_id", "reagent", "quantity"]
    if recipes is None or recipes.empty or reagents is None or reagents.empty:
        return pd.DataFrame(columns=rcols), pd.DataFrame(columns=gcols)
    r = recipes.copy()
    for c in ("recipe_id", "crafted_item_id", "crafted_qty_min", "crafted_qty_max"):
        r[c] = _num(r[c]) if c in r.columns else np.nan
    for c in ("recipe", "profession", "crafted_item"):
        r[c] = r[c].fillna("").astype(str) if c in r.columns else ""
    r = r[~r["profession"].map(is_test_profession)].dropna(subset=["recipe_id", "crafted_item_id"])
    r["recipe_id"] = r["recipe_id"].astype(int)
    r["crafted_item_id"] = r["crafted_item_id"].astype(int)
    q = r[["crafted_qty_min", "crafted_qty_max"]].mean(axis=1, skipna=True)
    r["qty"] = q.where(q > 0, 1.0).fillna(1.0)
    r = r.drop_duplicates("recipe_id")
    g = reagents.copy()
    for c in ("recipe_id", "reagent_item_id", "quantity"):
        g[c] = _num(g[c]) if c in g.columns else np.nan
    g["reagent"] = g["reagent"].fillna("").astype(str) if "reagent" in g.columns else ""
    g = g.dropna(subset=["recipe_id", "reagent_item_id"])
    g["recipe_id"] = g["recipe_id"].astype(int)
    g["reagent_item_id"] = g["reagent_item_id"].astype(int)
    g = g[g["recipe_id"].isin(set(r["recipe_id"]))]
    bad = set(g.loc[~(g["quantity"] > 0), "recipe_id"])
    r = r[r["recipe_id"].isin(set(g["recipe_id"]))].copy()
    r["qty_missing"] = r["recipe_id"].isin(bad)
    return r[rcols].reset_index(drop=True), g[gcols].reset_index(drop=True)


def history(daily: pd.DataFrame, house: int, days: int = DAYS, min_hours: float = MIN_DAY_HOURS) -> Tuple[pd.DataFrame, List[str]]:
    """(rows, days): one house's commodity rows from the newest `days` days that have any usable row (an item-day with fewer than `min_hours` usable hours is left out)."""
    cols = ["item_id", "day", "price_day", "sold_low_day", "units_day"]
    if daily is None or daily.empty:
        return pd.DataFrame(columns=cols), []
    d = daily[daily["house"].astype(int) == int(house)]
    if "kind" in d.columns:
        d = d[d["kind"].fillna("commodity") == "commodity"]
    d = d[_num(d["hours"]).fillna(0) >= float(min_hours)] if "hours" in d.columns else d
    d = d[_num(d["price_day"]) > 0]
    keep = sorted(d["day"].astype(str).unique())[-int(days):]
    d = d[d["day"].astype(str).isin(keep)].copy()
    d["day"] = d["day"].astype(str)
    d["item_id"] = d["item_id"].astype(int)
    for c in cols[2:]:
        d[c] = _num(d[c]) if c in d.columns else np.nan
    return d[cols].reset_index(drop=True), keep


def now_prices(book_now: Optional[pd.DataFrame]) -> pd.Series:
    """Lowest price listed now per item (gold), from the hourly order book."""
    if book_now is None or book_now.empty or "price_gold" not in book_now.columns:
        return pd.Series(dtype="float64")
    b = book_now[_num(book_now["quantity"]) > 0] if "quantity" in book_now.columns else book_now
    return b.groupby(b["item_id"].astype(int))["price_gold"].min().astype("float64")


def vendor_prices(items: Optional[pd.DataFrame]) -> Tuple[pd.Series, pd.Series]:
    """(vendor buy price, vendor sell price) per item in gold; only prices above zero."""
    if items is None or items.empty or "item_id" not in items.columns:
        return pd.Series(dtype="float64"), pd.Series(dtype="float64")
    it = items.dropna(subset=["item_id"]).drop_duplicates("item_id")
    idx = _num(it["item_id"]).astype(int)

    def col(c):
        v = (_num(it[c]) / COPPER_PER_GOLD) if c in it.columns else pd.Series(np.nan, index=it.index)
        s = pd.Series(v.to_numpy(), index=idx.to_numpy())
        return s[s > 0]
    return col("purchase_price_copper"), col("sell_price_copper")


def item_names(items: Optional[pd.DataFrame]) -> Dict[int, str]:
    if items is None or items.empty or "name" not in items.columns:
        return {}
    it = items.dropna(subset=["item_id"])
    return {int(i): str(n) for i, n in zip(_num(it["item_id"]), it["name"].fillna("")) if str(n)}


def _reagent_prices(regs: pd.DataFrame, P: pd.DataFrame, buy_v: pd.Series) -> Tuple[pd.DataFrame, set]:
    """(reagent x day price matrix, ids priced at the vendor). A reagent with no auction price on any day of the window takes its vendor buy price, if it has one."""
    ids = sorted(set(regs["reagent_item_id"]))
    RP = P.reindex(ids)
    seen = RP.notna().any(axis=1)
    vend = {i for i in ids if not bool(seen.get(i, False)) and i in buy_v.index}
    for i in vend:
        RP.loc[i] = float(buy_v[i])
    return RP, vend


def craft_table(book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
                now: Optional[pd.Series], cut: float) -> pd.DataFrame:
    """One row per recipe: typical cost, typical value and profit for each outlet, the best outlet, how often it paid, profit now, product speed, and what is missing."""
    cols = ["recipe_id", "recipe", "profession", "crafted_item_id", "crafted_item", "qty", "cost_typ", "ah_value_typ", "vendor_value", "ah_profit_typ", "vendor_profit",
            "best", "profit_typ", "margin", "pays", "days_priced", "cost_now", "ah_value_now", "profit_now", "sold_day", "units_day", "vendor_reagents", "missing"]
    if book is None or book.empty:
        return pd.DataFrame(columns=cols)
    now = now if now is not None else pd.Series(dtype="float64")
    buy_v, sell_v = vendor_prices(items)
    names = item_names(items)
    P = hist.pivot_table(index="item_id", columns="day", values="price_day", aggfunc="first").reindex(columns=days) if len(hist) and days else pd.DataFrame(columns=days)
    RP, vend = _reagent_prices(regs, P, buy_v)
    D = list(days)

    # reagent cost per recipe and day (blank if any reagent has no price that day)
    m = regs.join(RP, on="reagent_item_id")
    val = m[D].mul(m["quantity"], axis=0) if D else pd.DataFrame(index=m.index)
    any_nan = val.isna().groupby(m["recipe_id"]).any() if D else pd.DataFrame()
    cost = val.groupby(m["recipe_id"]).sum() if D else pd.DataFrame()
    if D:
        cost = cost.mask(any_nan)
    b = book.set_index("recipe_id")
    cost = cost.reindex(b.index) if D else pd.DataFrame(index=b.index)
    cost.loc[b["qty_missing"].to_numpy()] = np.nan

    qty = b["qty"].astype(float)
    prod = b["crafted_item_id"].astype(int)
    ah_val = (P.reindex(prod.to_numpy()).set_axis(b.index).mul(qty, axis=0) * (1.0 - float(cut))) if D else pd.DataFrame(index=b.index)
    v_val = sell_v.reindex(prod.to_numpy()).set_axis(b.index) * qty
    ah_prof = ah_val - cost if D else pd.DataFrame(index=b.index)
    v_prof = (-cost).add(v_val, axis=0) if D else pd.DataFrame(index=b.index)

    def med(x):
        return x.median(axis=1, skipna=True) if D else pd.Series(np.nan, index=b.index)
    out = b[["recipe", "profession", "crafted_item_id", "crafted_item", "qty"]].copy()
    out["cost_typ"] = med(cost)
    out["ah_value_typ"] = med(ah_val)
    out["vendor_value"] = v_val
    out["ah_profit_typ"] = med(ah_prof)
    out["vendor_profit"] = med(v_prof)
    vend_better = out["vendor_profit"].notna() & ~(out["ah_profit_typ"] > out["vendor_profit"])
    out["best"] = np.where(vend_better, VENDOR, np.where(out["ah_profit_typ"].notna(), AH, ""))
    out["profit_typ"] = np.where(out["best"] == VENDOR, out["vendor_profit"], out["ah_profit_typ"])
    out["margin"] = out["profit_typ"] / out["cost_typ"].where(out["cost_typ"] > 0)
    if D:
        best_daily = v_prof.where(pd.Series(out["best"] == VENDOR, index=b.index), ah_prof, axis=0)
        n = best_daily.notna().sum(axis=1)
        out["pays"] = ((best_daily > 0).sum(axis=1) / n.where(n > 0)).astype(float)
        out["days_priced"] = n.astype(int)
    else:
        out["pays"], out["days_priced"] = np.nan, 0

    # now: the newest hourly prices (a vendor-priced reagent keeps its vendor price; any other reagent not listed now leaves the sum blank)
    rnow = pd.Series({i: (float(now[i]) if i in now.index else (float(buy_v[i]) if i in vend else np.nan)) for i in set(regs["reagent_item_id"])}, dtype="float64")
    cv = regs["reagent_item_id"].map(rnow) * regs["quantity"]
    cn = cv.groupby(regs["recipe_id"]).sum().mask(cv.isna().groupby(regs["recipe_id"]).any())
    out["cost_now"] = cn.reindex(b.index)
    out.loc[b["qty_missing"].to_numpy(), "cost_now"] = np.nan
    out["ah_value_now"] = now.reindex(prod.to_numpy()).set_axis(b.index) * qty * (1.0 - float(cut))
    out["profit_now"] = np.where(out["best"] == VENDOR, out["vendor_value"] - out["cost_now"], out["ah_value_now"] - out["cost_now"])

    sold = hist.groupby("item_id")[["sold_low_day", "units_day"]].median() if len(hist) else pd.DataFrame(columns=["sold_low_day", "units_day"])
    out["sold_day"] = sold["sold_low_day"].reindex(prod.to_numpy()).to_numpy()
    out["units_day"] = sold["units_day"].reindex(prod.to_numpy()).to_numpy()

    # what is missing, in words
    nopx = set(RP.index[~RP.notna().any(axis=1)]) if len(RP) else set()
    by_recipe = regs.groupby("recipe_id")["reagent_item_id"].apply(list).to_dict()
    rname = dict(zip(regs["reagent_item_id"], regs["reagent"]))

    def nm(i):
        return names.get(int(i)) or rname.get(int(i)) or f"Item {int(i)}"
    vr, miss = [], []
    for rid, row in out.iterrows():
        ids = by_recipe.get(rid, [])
        vr.append(", ".join(nm(i) for i in ids if i in vend))
        why = []
        if bool(b.at[rid, "qty_missing"]):
            why.append("a reagent amount is missing in the recipe data")
        np_ = [nm(i) for i in ids if i in nopx]
        if np_:
            why.append("no price for " + ", ".join(np_))
        if pd.isna(row["ah_value_typ"]) and pd.isna(row["vendor_value"]):
            why.append("what it makes has no auction or vendor price (gear sells as single auctions, not covered yet)")
        miss.append("; ".join(why))
    out["vendor_reagents"], out["missing"] = vr, miss
    out = out.reset_index()
    return out[cols].sort_values("profit_typ", ascending=False, na_position="last").reset_index(drop=True)


VIEW_COLUMNS = ["Recipe", "Profession", "Makes", "Qty", "Best outlet", "Typical profit (g)", "Margin (%)", "Pays (% of days)", "Profit now (g)", "Reagent cost (g)",
                "AH profit (g)", "Vendor profit (g)", "Sold/day (units)", "Days priced", "Check vendor", "Missing"]


def craft_view(t: pd.DataFrame, professions: Optional[Iterable[str]] = None, outlet: str = "any", min_profit: float = 0.0, min_pays: float = 0.0,
               min_sold: float = 0.0, vendor_reagents: bool = True, unpriced: bool = False, query: str = "") -> pd.DataFrame:
    """The Craft table as shown: priced recipes first by typical profit; `_id` holds the recipe id for clicks. outlet: 'any', 'ah' or 'vendor'.
    min_sold only applies to recipes sold on the auction house (a vendor buys everything). unpriced=True lists only the recipes that cannot be priced, with the reason."""
    if t is None or t.empty:
        return pd.DataFrame(columns=VIEW_COLUMNS + ["_id"])
    v = t.copy()
    if unpriced:
        v = v[v["profit_typ"].isna()]
    else:
        v = v[v["profit_typ"].notna()]
        if outlet == "ah":
            v = v[v["best"] == AH]
        elif outlet == "vendor":
            v = v[v["best"] == VENDOR]
        v = v[v["profit_typ"] >= float(min_profit)]
        if min_pays > 0:
            v = v[v["pays"].fillna(0) >= float(min_pays)]
        if min_sold > 0:
            v = v[(v["best"] == VENDOR) | (v["sold_day"].fillna(0) >= float(min_sold))]
        if not vendor_reagents:
            v = v[v["vendor_reagents"] == ""]
    if professions:
        v = v[v["profession"].isin(list(professions))]
    q = (query or "").strip().lower()
    if q:
        v = v[v["recipe"].str.lower().str.contains(q, regex=False) | v["crafted_item"].str.lower().str.contains(q, regex=False)]
    return pd.DataFrame({"_id": v["recipe_id"].astype(int).to_numpy(), "Recipe": v["recipe"].to_numpy(), "Profession": v["profession"].to_numpy(),
                         "Makes": v["crafted_item"].to_numpy(), "Qty": v["qty"].to_numpy(), "Best outlet": v["best"].to_numpy(),
                         "Typical profit (g)": v["profit_typ"].to_numpy(), "Margin (%)": v["margin"].to_numpy() * 100.0, "Pays (% of days)": v["pays"].to_numpy() * 100.0,
                         "Profit now (g)": v["profit_now"].to_numpy(), "Reagent cost (g)": v["cost_typ"].to_numpy(), "AH profit (g)": v["ah_profit_typ"].to_numpy(),
                         "Vendor profit (g)": v["vendor_profit"].to_numpy(), "Sold/day (units)": v["sold_day"].to_numpy(), "Days priced": v["days_priced"].to_numpy(),
                         "Check vendor": v["vendor_reagents"].to_numpy(), "Missing": v["missing"].to_numpy()}).reset_index(drop=True)


def breakdown(recipe_id: int, book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
              now: Optional[pd.Series], cut: float) -> pd.DataFrame:
    """What one craft is made of: each reagent (amount, typical and current price, where the price comes from, cost), then the product on each outlet."""
    now = now if now is not None else pd.Series(dtype="float64")
    buy_v, sell_v = vendor_prices(items)
    names = item_names(items)
    P = hist.pivot_table(index="item_id", columns="day", values="price_day", aggfunc="first").reindex(columns=days) if len(hist) and days else pd.DataFrame(columns=days)
    g = regs[regs["recipe_id"] == int(recipe_id)]
    RP, vend = _reagent_prices(g, P, buy_v) if len(g) else (pd.DataFrame(), set())
    rows = []
    for r in g.itertuples():
        i = int(r.reagent_item_id)
        typ = float(RP.loc[i].median(skipna=True)) if i in RP.index else np.nan
        nw = float(buy_v[i]) if i in vend else (float(now[i]) if i in now.index else np.nan)
        src = "vendor (check it sells it)" if i in vend else ("auction house" if pd.notna(typ) else "no price")
        rows.append({"Part": "reagent", "Item": names.get(i) or r.reagent or f"Item {i}", "Amount": float(r.quantity) if pd.notna(r.quantity) else np.nan,
                     "Typical price (g)": typ, "Price now (g)": nw, "Price from": src,
                     "Typical cost (g)": typ * r.quantity if pd.notna(r.quantity) else np.nan, "Cost now (g)": nw * r.quantity if pd.notna(r.quantity) else np.nan})
    b = book[book["recipe_id"] == int(recipe_id)]
    if len(b):
        x = b.iloc[0]
        p, q = int(x["crafted_item_id"]), float(x["qty"])
        typ = float(P.loc[p].median(skipna=True)) if p in P.index else np.nan
        nw = float(now[p]) if p in now.index else np.nan
        nm = names.get(p) or x["crafted_item"] or f"Item {p}"
        rows.append({"Part": f"sell on the auction house (after the {cut:.0%} cut)", "Item": nm, "Amount": q, "Typical price (g)": typ, "Price now (g)": nw,
                     "Price from": "auction house" if pd.notna(typ) else "not traded here", "Typical cost (g)": typ * q * (1 - cut), "Cost now (g)": nw * q * (1 - cut)})
        vs = float(sell_v[p]) if p in sell_v.index else np.nan
        rows.append({"Part": "sell to a vendor (no cut)", "Item": nm, "Amount": q, "Typical price (g)": vs, "Price now (g)": vs,
                     "Price from": "vendor" if pd.notna(vs) else "vendor does not buy it", "Typical cost (g)": vs * q, "Cost now (g)": vs * q})
    return pd.DataFrame(rows, columns=["Part", "Item", "Amount", "Typical price (g)", "Price now (g)", "Price from", "Typical cost (g)", "Cost now (g)"])


def reagents_of(recipe_ids: Iterable[int], regs: pd.DataFrame, items: Optional[pd.DataFrame], skip: Iterable[str] = ()) -> List[str]:
    """Reagent names of these recipes, in recipe order, each once (for the Auctionator list); names in `skip` (vendor reagents) are left out."""
    names = item_names(items)
    skip = {s.strip().lower() for s in skip if s}
    out, seen = [], set()
    for rid in recipe_ids:
        for r in regs[regs["recipe_id"] == int(rid)].itertuples():
            n = names.get(int(r.reagent_item_id)) or r.reagent
            if n and n.lower() not in seen and n.lower() not in skip:
                seen.add(n.lower())
                out.append(n)
    return out


VENDOR_FLIP_COLUMNS = ["Item", "Item ID", "Lowest listed (g)", "Vendor pays (g)", "Units under vendor price", "Cost (g)", "Profit (g)"]


def vendor_flips(book_now: Optional[pd.DataFrame], items: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Items listed on the auction house for less than a vendor pays: buy every unit under the vendor price, sell them to a vendor (no cut). Best profit first."""
    if book_now is None or book_now.empty:
        return pd.DataFrame(columns=VENDOR_FLIP_COLUMNS)
    _, sell_v = vendor_prices(items)
    names = item_names(items)
    b = book_now.copy()
    b["item_id"] = b["item_id"].astype(int)
    b["vendor"] = b["item_id"].map(sell_v)
    b = b[b["vendor"].notna() & (b["price_gold"] < b["vendor"]) & (_num(b["quantity"]) > 0)]
    if b.empty:
        return pd.DataFrame(columns=VENDOR_FLIP_COLUMNS)
    b["cost"] = b["price_gold"] * b["quantity"]
    b["profit"] = (b["vendor"] - b["price_gold"]) * b["quantity"]
    g = b.groupby("item_id").agg(low=("price_gold", "min"), vendor=("vendor", "first"), units=("quantity", "sum"), cost=("cost", "sum"), profit=("profit", "sum")).reset_index()
    out = pd.DataFrame({"Item": [names.get(int(i), f"Item {int(i)}") for i in g["item_id"]], "Item ID": g["item_id"].astype(int), "Lowest listed (g)": g["low"],
                        "Vendor pays (g)": g["vendor"], "Units under vendor price": g["units"], "Cost (g)": g["cost"], "Profit (g)": g["profit"]})
    return out.sort_values("Profit (g)", ascending=False).reset_index(drop=True)
