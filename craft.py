"""Crafting on WoW Forever: what every recipe earns on one auction house, from its price history, and items a vendor pays more for than the auction house asks.
v0.7.63 first version; v0.7.64 per-craft columns, reagents priced by depth (buy20), a vendor-reagent list, stock-up and max prices per reagent.

Inputs (all in the Forever dataset; nothing here downloads):
  tables/forever_recipes.csv.gz, tables/forever_reagents.csv.gz   every recipe, what it makes (and how many) and its reagents
  tables/forever_items.csv.gz                                       names, vendor sell price (sell_price_copper) and vendor buy price (purchase_price_copper)
  daily/d_YYYY-MM-DD.csv.gz                                         one row per house, item and US Eastern day: price_day (the day's typical lowest price), buy20
                                                                    (typical average price of the cheapest 20 units), units seen sold
  engine/h<house>/book_now.parquet                                  the newest hourly order book (every item listed)
  engine/h<house>/buy_targets.parquet                               the Buy targets list (the stock-up price is its 'great' target)

Prices
  reagent        bought from the auction house: buy20 (blank buy20 -> the lowest listing). A reagent on the vendor list (VENDOR_REAGENTS plus the player's additions, less his
                 removals) always costs its vendor buy price, even when someone lists it cheaper. A reagent with no auction price and not on the list has no price.
  crafted item   sold on the auction house: the lowest listing (you have to match it to sell), less the house's cut (5% faction, 15% neutral; checked in game Dec 1);
                 sold to a vendor: the vendor sell price, no cut.
Everything in the main table is per craft (you cannot make less than one). "Typical" = the middle value over the window's days, each day priced with that day's prices;
typical profit = typical sells-for - typical cost, so the row adds up. Profitable days = on how many of the days priced the better outlet made money.
Current Price Conditions compares profit now with the craft's own days: above most of them = better than usual, below most = worse than usual.
"""
import io
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

COPPER_PER_GOLD = 10000.0
DAYS = 7                    # days of history behind "typical"
MIN_DAY_HOURS = 12          # an item-day with fewer usable hours is not used (the daily job trims the edges of its window, so the newest stored day is often partial)
DEPTH_UNITS = 20            # reagents are priced at the average of the cheapest 20 units (the daily table's buy20); fewer listed -> the lowest listing
USUAL_BAND = (0.15, 0.85)   # "usual" = between these quantiles of the craft's (or reagent's) own daily values
MIN_DAYS_FOR_CONDITIONS = 3
RECIPES_KEY = "tables/forever_recipes.csv.gz"
REAGENTS_KEY = "tables/forever_reagents.csv.gz"
ITEMS_KEY = "tables/forever_items.csv.gz"
AH, VENDOR = "Auction house", "Vendor"
BETTER, USUAL, WORSE = "Better than usual", "Usual", "Worse than usual"
CHEAP, PRICEY = "Cheap", "Pricey"

# Reagents vendors keep in stock without limit, matched by name against Forever's item table (an item Forever does not have is simply not used) and priced at
# Forever's own vendor buy price. The player adds and removes names in the app; anything vendor-bought that is missing here is priced at the auction house.
VENDOR_REAGENTS = (
    "Coarse Thread", "Fine Thread", "Silken Thread", "Heavy Silken Thread", "Rune Thread",
    "Empty Vial", "Leaded Vial", "Crystal Vial", "Imbued Vial",
    "Weak Flux", "Strong Flux",
    "Salt", "Refreshing Spring Water", "Ice Cold Milk",
    "Mild Spices", "Hot Spices", "Soothing Spices", "Stormwind Seasoning Herbs",
    "Bleach", "Red Dye", "Blue Dye", "Gray Dye", "Yellow Dye", "Green Dye", "Black Dye", "Purple Dye", "Orange Dye", "Pink Dye",
    "Simple Wood", "Star Wood", "Copper Rod",
)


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


def parse_names(text) -> List[str]:
    """'Coarse Thread, Salt' -> ['Coarse Thread', 'Salt'] (commas or new lines; blanks dropped)."""
    return [p.strip() for p in str(text or "").replace("\n", ",").split(",") if p.strip()]


# ------------------------------------------------------------------ inputs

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
    cols = ["item_id", "day", "price_day", "buy20", "sold_low_day", "units_day"]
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


def now_prices(book_now: Optional[pd.DataFrame], units: int = 1) -> pd.Series:
    """Per item, from the hourly order book: units=1 -> the lowest price listed now; units=N -> the average price per unit of the cheapest N units, or the lowest
    price when fewer than N are listed (the same rule as the daily table's buy20)."""
    if book_now is None or book_now.empty or "price_gold" not in book_now.columns:
        return pd.Series(dtype="float64")
    b = book_now[_num(book_now["quantity"]) > 0].copy() if "quantity" in book_now.columns else book_now.assign(quantity=1)
    b["item_id"] = b["item_id"].astype(int)
    low = b.groupby("item_id")["price_gold"].min().astype("float64")
    if units <= 1:
        return low
    b = b.sort_values(["item_id", "price_gold"], kind="mergesort")
    b["cum"] = b.groupby("item_id")["quantity"].cumsum()
    b["before"] = b["cum"] - b["quantity"]
    take = np.minimum((float(units) - b["before"]).clip(lower=0), b["quantity"].astype(float))
    b["spend"] = take * b["price_gold"]
    tot = b.groupby("item_id").agg(spend=("spend", "sum"), units=("quantity", "sum"))
    avg = (tot["spend"] / float(units)).where(tot["units"] >= units)
    return avg.fillna(low).astype("float64")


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


def vendor_items(items: Optional[pd.DataFrame], add: Iterable[str] = (), drop: Iterable[str] = (), base: Iterable[str] = VENDOR_REAGENTS) -> pd.Series:
    """{item id: vendor buy price in gold} for the vendor list: `base` plus `add`, less `drop` (names, any case), matched against the item table; items without a
    vendor buy price are left out."""
    buy_v, _ = vendor_prices(items)
    want = {n.strip().lower() for n in list(base) + list(add) if n and n.strip()} - {n.strip().lower() for n in drop if n and n.strip()}
    ids = {i for i, n in item_names(items).items() if n.strip().lower() in want}
    return buy_v[buy_v.index.isin(ids)].astype("float64")


def unmatched_names(items: Optional[pd.DataFrame], names: Iterable[str]) -> List[str]:
    """The names that match no item (or an item without a vendor buy price): shown under the add box so a typo is noticed."""
    buy_v, _ = vendor_prices(items)
    known = {n.strip().lower() for i, n in item_names(items).items() if i in buy_v.index}
    return [n for n in names if n.strip().lower() not in known]


# ------------------------------------------------------------------ the sums

def _matrices(regs: pd.DataFrame, hist: pd.DataFrame, days: List[str], vend: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(reagent x day prices, item x day lowest prices). Reagents: buy20, else the lowest price; vendor-list reagents their vendor price every day."""
    if len(hist) and days:
        low = hist.pivot_table(index="item_id", columns="day", values="price_day", aggfunc="first").reindex(columns=days)
        b20 = hist.pivot_table(index="item_id", columns="day", values="buy20", aggfunc="first").reindex(index=low.index, columns=days)
    else:
        low = pd.DataFrame(columns=days, dtype="float64")
        b20 = low.copy()
    ids = sorted(set(regs["reagent_item_id"])) if len(regs) else []
    RP = b20.reindex(ids).combine_first(low.reindex(ids)).reindex(columns=days)
    for i in ids:
        if i in vend.index:
            RP.loc[i] = float(vend[i])
    return RP.astype("float64"), low.astype("float64")


def _reagent_now(regs: pd.DataFrame, book_now: Optional[pd.DataFrame], vend: pd.Series) -> pd.Series:
    nb = now_prices(book_now, DEPTH_UNITS)
    ids = set(regs["reagent_item_id"]) if len(regs) else set()
    return pd.Series({i: (float(vend[i]) if i in vend.index else (float(nb[i]) if i in nb.index else np.nan)) for i in ids}, dtype="float64")


def _band(values) -> Tuple[float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype="float64")
    if len(v) < MIN_DAYS_FOR_CONDITIONS:
        return np.nan, np.nan
    return float(np.quantile(v, USUAL_BAND[0])), float(np.quantile(v, USUAL_BAND[1]))


def condition(now: float, values, high_is_good: bool = True) -> str:
    """Where `now` sits against the item's or craft's own days: above most of them / usual / below most. Blank when now is unknown or there are too few days."""
    lo, hi = _band(values)
    if not np.isfinite(now) or not np.isfinite(lo):
        return ""
    if high_is_good:
        return BETTER if now > hi else (WORSE if now < lo else USUAL)
    return CHEAP if now < lo else (PRICEY if now > hi else USUAL)


def craft_table(book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
                book_now: Optional[pd.DataFrame], cut: float, vend: Optional[pd.Series] = None) -> pd.DataFrame:
    """One row per recipe, per craft: typical sells-for / cost / profit / margin through the better outlet, profitable days, profit now and its condition, product
    speed, vendor reagents and what is missing. `vend` = vendor_items(...) (None: the built-in list)."""
    cols = ["recipe_id", "recipe", "profession", "crafted_item_id", "crafted_item", "qty", "label", "best", "sells_typ", "cost_typ", "profit_typ", "margin",
            "ah_value_typ", "vendor_value", "ah_profit_typ", "vendor_profit", "pays", "days_priced", "profitable_days", "sells_now", "cost_now", "profit_now",
            "conditions", "sold_day", "units_day", "vendor_reagents", "missing"]
    if book is None or book.empty:
        return pd.DataFrame(columns=cols)
    vend = vendor_items(items) if vend is None else vend
    _, sell_v = vendor_prices(items)
    names = item_names(items)
    D = list(days)
    RP, LOW = _matrices(regs, hist, D, vend)
    b = book.set_index("recipe_id")
    qty = b["qty"].astype(float)
    prod = b["crafted_item_id"].astype(int)

    # reagent cost per recipe and day (blank when any reagent has no price that day)
    m = regs.join(RP, on="reagent_item_id")
    if D:
        val = m[D].mul(m["quantity"], axis=0)
        cost = val.groupby(m["recipe_id"]).sum().mask(val.isna().groupby(m["recipe_id"]).any()).reindex(b.index)
        ah_val = LOW.reindex(prod.to_numpy()).set_axis(b.index).mul(qty, axis=0) * (1.0 - float(cut))
    else:
        cost = pd.DataFrame(index=b.index, dtype="float64")
        ah_val = pd.DataFrame(index=b.index, dtype="float64")
    cost.loc[b["qty_missing"].to_numpy()] = np.nan
    v_val = sell_v.reindex(prod.to_numpy()).set_axis(b.index) * qty

    def med(x):
        return x.median(axis=1, skipna=True) if D else pd.Series(np.nan, index=b.index)
    out = b[["recipe", "profession", "crafted_item_id", "crafted_item", "qty"]].copy()
    out["cost_typ"] = med(cost)
    out["ah_value_typ"] = med(ah_val)
    out["vendor_value"] = v_val
    out["ah_profit_typ"] = out["ah_value_typ"] - out["cost_typ"]
    out["vendor_profit"] = out["vendor_value"] - out["cost_typ"]
    vend_better = out["vendor_profit"].notna() & ~(out["ah_profit_typ"] > out["vendor_profit"])
    has_any = out["ah_value_typ"].notna() | out["vendor_value"].notna()
    out["best"] = np.where(vend_better, VENDOR, np.where(out["ah_value_typ"].notna(), AH, np.where(has_any, VENDOR, "")))
    is_v = out["best"] == VENDOR
    out["sells_typ"] = np.where(is_v, out["vendor_value"], out["ah_value_typ"])
    out["profit_typ"] = out["sells_typ"] - out["cost_typ"]
    out["margin"] = out["profit_typ"] / out["cost_typ"].where(out["cost_typ"] > 0)

    if D:
        keep_ah = np.broadcast_to(~is_v.to_numpy()[:, None], ah_val.shape)
        daily_best = ah_val.where(keep_ah, np.repeat(v_val.to_numpy()[:, None], len(D), axis=1)) - cost
    else:
        daily_best = pd.DataFrame(index=b.index, dtype="float64")
    n = daily_best.notna().sum(axis=1) if D else pd.Series(0, index=b.index)
    k = (daily_best > 0).sum(axis=1) if D else pd.Series(0, index=b.index)
    out["pays"] = (k / n.where(n > 0)).astype(float)
    out["days_priced"] = n.astype(int)
    out["profitable_days"] = [f"{int(a)} of {int(c)}" if c else "" for a, c in zip(k, n)]

    # now: reagents at the cheapest 20 units listed (vendor list: vendor price), the crafted item at its lowest listing
    rnow = _reagent_now(regs, book_now, vend)
    cv = regs["reagent_item_id"].map(rnow) * regs["quantity"]
    cn = cv.groupby(regs["recipe_id"]).sum().mask(cv.isna().groupby(regs["recipe_id"]).any())
    out["cost_now"] = cn.reindex(b.index)
    out.loc[b["qty_missing"].to_numpy(), "cost_now"] = np.nan
    low_now = now_prices(book_now, 1)
    ah_now = low_now.reindex(prod.to_numpy()).set_axis(b.index) * qty * (1.0 - float(cut))
    out["sells_now"] = np.where(is_v, out["vendor_value"], ah_now)
    out["profit_now"] = out["sells_now"] - out["cost_now"]
    out["conditions"] = [condition(pn, daily_best.loc[rid].to_numpy() if D else [], True) for rid, pn in zip(out.index, out["profit_now"])]

    sold = hist.groupby("item_id")[["sold_low_day", "units_day"]].median() if len(hist) else pd.DataFrame(columns=["sold_low_day", "units_day"])
    out["sold_day"] = sold["sold_low_day"].reindex(prod.to_numpy()).to_numpy()
    out["units_day"] = sold["units_day"].reindex(prod.to_numpy()).to_numpy()

    nopx = set(RP.index[~RP.notna().any(axis=1)]) if len(RP) else set()
    by_recipe = regs.groupby("recipe_id")["reagent_item_id"].apply(list).to_dict()
    rname = dict(zip(regs["reagent_item_id"], regs["reagent"]))

    def nm(i):
        return names.get(int(i)) or rname.get(int(i)) or f"Item {int(i)}"
    vr, miss, label = [], [], []
    for rid, row in out.iterrows():
        ids = by_recipe.get(rid, [])
        vr.append(", ".join(nm(i) for i in ids if i in vend.index))
        why = []
        if bool(b.at[rid, "qty_missing"]):
            why.append("a reagent amount is missing in the recipe data")
        np_ = [nm(i) for i in ids if i in nopx]
        if np_:
            why.append("no price for " + ", ".join(np_) + " (if a vendor sells it, add it under 'Also bought from a vendor')")
        if pd.isna(row["ah_value_typ"]) and pd.isna(row["vendor_value"]):
            why.append("what it makes has no auction or vendor price (gear sells as single auctions, not covered yet)")
        miss.append("; ".join(why))
        item = row["crafted_item"] or nm(row["crafted_item_id"])
        q = float(row["qty"])
        lab = item + (f" x{q:g}" if q != 1 else "")
        if row["recipe"] and row["recipe"].strip().lower() != item.strip().lower():
            lab += f" ({row['recipe']})"
        label.append(lab)
    out["vendor_reagents"], out["missing"], out["label"] = vr, miss, label
    out = out.reset_index()
    return out[cols].sort_values("profit_typ", ascending=False, na_position="last").reset_index(drop=True)


VIEW_COLUMNS = ["Item crafted", "Profession", "Sell to", "Sells for, typical (g)", "Cost to craft, typical (g)", "Profit, typical (g)", "Margin, typical (%)",
                "Profitable days", "Profit now (g)", "Current Price Conditions", "Sold/day (units)", "Vendor reagents"]


def craft_view(t: pd.DataFrame, professions: Optional[Iterable[str]] = None, outlet: str = "any", min_profit: float = 0.0, min_pays: float = 0.0,
               min_sold: float = 0.0, vendor_reagents: bool = True, unpriced: bool = False, query: str = "") -> pd.DataFrame:
    """The Crafting table as shown (per craft): priced recipes by typical profit; `_id` holds the recipe id for clicks. outlet: 'any', 'ah' or 'vendor'.
    min_sold only applies to recipes sold on the auction house (a vendor buys everything). unpriced=True: only the recipes that cannot be priced, columns
    Item crafted, Profession, Missing."""
    if unpriced:
        if t is None or t.empty:
            return pd.DataFrame(columns=["_id", "Item crafted", "Profession", "Missing"])
        v = t[t["profit_typ"].isna()]
    else:
        if t is None or t.empty:
            return pd.DataFrame(columns=["_id"] + VIEW_COLUMNS)
        v = t[t["profit_typ"].notna()]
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
    if unpriced:
        return pd.DataFrame({"_id": v["recipe_id"].astype(int).to_numpy(), "Item crafted": v["label"].to_numpy(), "Profession": v["profession"].to_numpy(),
                             "Missing": v["missing"].to_numpy()}).reset_index(drop=True)
    return pd.DataFrame({"_id": v["recipe_id"].astype(int).to_numpy(), "Item crafted": v["label"].to_numpy(), "Profession": v["profession"].to_numpy(),
                         "Sell to": v["best"].to_numpy(), "Sells for, typical (g)": v["sells_typ"].to_numpy(), "Cost to craft, typical (g)": v["cost_typ"].to_numpy(),
                         "Profit, typical (g)": v["profit_typ"].to_numpy(), "Margin, typical (%)": v["margin"].to_numpy() * 100.0,
                         "Profitable days": v["profitable_days"].to_numpy(), "Profit now (g)": v["profit_now"].to_numpy(),
                         "Current Price Conditions": v["conditions"].to_numpy(), "Sold/day (units)": v["sold_day"].to_numpy(),
                         "Vendor reagents": v["vendor_reagents"].to_numpy()}).reset_index(drop=True)


REAGENT_COLUMNS = ["Reagent", "Amount", "Buy from", "Typical price (g)", "Current price (g)", "Current Price Conditions", "Stock-up price (g)",
                   "Chance in 3 days (%)", "Max price (g)", "Cost per craft (g)"]
SELL_COLUMNS = ["Sell to", "Per unit, typical (g)", "Per unit, now (g)", "Per craft after cut, typical (g)", "Per craft after cut, now (g)"]


def breakdown(recipe_id: int, book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
              book_now: Optional[pd.DataFrame], cut: float, vend: Optional[pd.Series] = None, targets: Optional[pd.DataFrame] = None) -> dict:
    """One recipe, for the click-through: {reagents (REAGENT_COLUMNS, prices per unit), selling (SELL_COLUMNS: the auction house and vendor rows), headroom,
    sells_typ (the better outlet, per craft)}.

    Stock-up price = the reagent's 'great' Buy target on this house and its chance within 3 days. Max price shares the budget out in proportion: budget = typical
    sells-for (better outlet) - the vendor reagents; headroom = budget / the auction house reagents' typical cost; each reagent's max = its typical price x headroom.
    Bought at exactly those prices the craft breaks even; below them it makes money."""
    vend = vendor_items(items) if vend is None else vend
    _, sell_v = vendor_prices(items)
    names = item_names(items)
    D = list(days)
    g = regs[regs["recipe_id"] == int(recipe_id)]
    b = book[book["recipe_id"] == int(recipe_id)]
    empty = dict(reagents=pd.DataFrame(columns=REAGENT_COLUMNS), selling=pd.DataFrame(columns=SELL_COLUMNS), headroom=np.nan, sells_typ=np.nan)
    if b.empty:
        return empty
    RP, LOW = _matrices(g, hist, D, vend)
    rnow = _reagent_now(g, book_now, vend)
    tg = targets.drop_duplicates("item_id").set_index("item_id") if targets is not None and len(targets) and "item_id" in targets.columns else pd.DataFrame()

    x = b.iloc[0]
    p, q = int(x["crafted_item_id"]), float(x["qty"])
    lowp = LOW.loc[p] if p in LOW.index else pd.Series(dtype="float64")
    ah_unit_typ = float(lowp.median(skipna=True)) if len(lowp) and lowp.notna().any() else np.nan
    ah_unit_now = float(now_prices(book_now, 1).get(p, np.nan))
    v_unit = float(sell_v[p]) if p in sell_v.index else np.nan
    selling = pd.DataFrame([[AH, ah_unit_typ, ah_unit_now, ah_unit_typ * q * (1 - cut), ah_unit_now * q * (1 - cut)],
                            [VENDOR, v_unit, v_unit, v_unit * q, v_unit * q]], columns=SELL_COLUMNS)

    rows = []
    for r in g.itertuples():
        i = int(r.reagent_item_id)
        is_v = i in vend.index
        hist_i = RP.loc[i].to_numpy() if i in RP.index else np.array([])
        typ = float(np.nanmedian(hist_i)) if len(hist_i) and np.isfinite(hist_i).any() else np.nan
        nw = float(rnow.get(i, np.nan))
        su, ch = np.nan, np.nan
        if not is_v and len(tg) and i in tg.index:
            su = float(tg.at[i, "great_g"]) if "great_g" in tg.columns else np.nan
            ch = float(tg.at[i, "great_p3d"]) * 100.0 if "great_p3d" in tg.columns and pd.notna(tg.at[i, "great_p3d"]) else np.nan
        rows.append({"Reagent": names.get(i) or r.reagent or f"Item {i}", "Amount": float(r.quantity) if pd.notna(r.quantity) else np.nan,
                     "Buy from": VENDOR if is_v else (AH if np.isfinite(typ) else "no price"), "Typical price (g)": typ, "Current price (g)": nw,
                     "Current Price Conditions": "Vendor price" if is_v else condition(nw, hist_i, high_is_good=False),
                     "Stock-up price (g)": su, "Chance in 3 days (%)": ch, "Max price (g)": np.nan,
                     "Cost per craft (g)": typ * r.quantity if pd.notna(r.quantity) else np.nan, "_vendor": is_v})
    rg = pd.DataFrame(rows)
    ah_typ = ah_unit_typ * q * (1 - cut)
    v_typ = v_unit * q
    sells_typ = v_typ if (np.isfinite(v_typ) and not (np.isfinite(ah_typ) and ah_typ > v_typ)) else ah_typ
    headroom = np.nan
    if len(rg) and np.isfinite(sells_typ) and rg["Cost per craft (g)"].notna().all():
        vcost = float(rg.loc[rg["_vendor"], "Cost per craft (g)"].sum())
        acost = float(rg.loc[~rg["_vendor"], "Cost per craft (g)"].sum())
        if acost > 0:
            headroom = (sells_typ - vcost) / acost
            rg.loc[~rg["_vendor"], "Max price (g)"] = (rg.loc[~rg["_vendor"], "Typical price (g)"] * max(headroom, 0.0)).to_numpy()
    rg = rg.drop(columns=["_vendor"]) if len(rg) else pd.DataFrame(columns=REAGENT_COLUMNS)
    return dict(reagents=rg[REAGENT_COLUMNS], selling=selling, headroom=headroom, sells_typ=sells_typ)


def headroom_text(h: float) -> str:
    """One plain line about a recipe's headroom."""
    if not np.isfinite(h):
        return "Max prices need a typical price for the crafted item and every reagent."
    if h <= 0:
        return "Even with the auction house reagents free, the vendor reagents cost more than this craft typically sells for."
    if h < 1:
        return f"At typical prices this craft loses money: the auction house reagents would have to be {1 - h:.0%} cheaper to break even."
    return f"Auction house reagent prices can rise {h - 1:.0%} above typical before this craft stops paying."


def reagents_of(recipe_ids: Iterable[int], regs: pd.DataFrame, items: Optional[pd.DataFrame], skip_ids: Iterable[int] = ()) -> List[str]:
    """Reagent names of these recipes, in recipe order, each once (for the Auctionator list); items in `skip_ids` (vendor reagents) are left out."""
    names = item_names(items)
    skip = {int(i) for i in skip_ids}
    out, seen = [], set()
    for rid in recipe_ids:
        for r in regs[regs["recipe_id"] == int(rid)].itertuples():
            if int(r.reagent_item_id) in skip:
                continue
            n = names.get(int(r.reagent_item_id)) or r.reagent
            if n and n.lower() not in seen:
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
