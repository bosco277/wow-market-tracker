"""Crafting on WoW Forever: what every recipe earns on one auction house, from its price history, and items a vendor pays more for than the auction house asks.
v0.7.63 first version; v0.7.64 per-craft columns, reagents priced by depth (buy20), a vendor-reagent list, stock-up and max prices per reagent.

v0.7.81 gear priced from its own tables, with a low and a high sales count. v0.7.83 disenchanting as a third way to sell (disenchant.py).

Inputs (all in the Forever dataset; nothing here downloads):
  tables/forever_recipes.csv.gz, tables/forever_reagents.csv.gz   every recipe, what it makes (and how many) and its reagents
  tables/forever_items.csv.gz                                       names, vendor sell price (sell_price_copper) and vendor buy price (purchase_price_copper)
  daily/d_YYYY-MM-DD.csv.gz                                         one row per house, item and US Eastern day: price_day (the day's typical lowest price), buy20
                                                                    (typical average price of the cheapest 20 units), units seen sold
  engine/h<house>/book_now.parquet                                  the newest hourly order book (every item listed)
  engine/h<house>/buy_targets.parquet                               the Buy targets list (the stock-up price is its 'great' target)
  engine/h<house>/gear_daily.parquet, gear_now.parquet              the same two things for gear, which sells as single auctions (v0.7.81; with_gear, book_with_gear)

Prices
  reagent        bought from the auction house: buy20 (blank buy20 -> the lowest listing). A reagent on the vendor list (VENDOR_REAGENTS plus the player's additions, less his
                 removals) always costs its vendor buy price, even when someone lists it cheaper. A reagent with no auction price and not on the list has no price.
  crafted item   sold on the auction house: the lowest listing (you have to match it to sell), less the house's cut (5% faction, 15% neutral; checked in game Dec 1);
                 sold to a vendor: the vendor sell price, no cut.
Everything in the main table is per craft (you cannot make less than one). "Typical" = the middle value over the window's days, each day priced with that day's prices;
typical profit = typical sells-for - typical cost, so the row adds up. Profitable days = on how many of the days priced the better outlet made money.
Current Price Conditions compares profit now with the craft's own days: above most of them = better than usual, below most = worse than usual.
Realistic profit (v0.7.87) is what the table is ordered by: reagents at what they cost now, the sale at the lowest of the window's daily prices and the price now, never under the vendor price.
You sell after the price has moved, and the crafts that look best are the ones whose price is briefly high: on three weeks of Forever data the top crafts by typical profit kept 66% to 81% of it a
day later and 56% to 70% after three days; by realistic profit 98% to 101% and 88% to 89%, for about the same gold earned (analysis/2027-01-02-realistic-profit).
"""
import io
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import disenchant as DE

COPPER_PER_GOLD = 10000.0
DAYS = 7                    # days of history behind "typical"
MIN_DAY_HOURS = 12          # an item-day with fewer usable hours is not used (the daily job trims the edges of its window, so the newest stored day is often partial)
DEPTH_UNITS = 20            # reagents are priced at the average of the cheapest 20 units (the daily table's buy20); fewer listed -> the lowest listing
USUAL_BAND = (0.15, 0.85)   # "usual" = between these quantiles of the craft's (or reagent's) own daily values
MIN_DAYS_FOR_CONDITIONS = 3
RECIPES_KEY = "tables/forever_recipes.csv.gz"
REAGENTS_KEY = "tables/forever_reagents.csv.gz"
ITEMS_KEY = "tables/forever_items.csv.gz"
TIMES_KEY = "tables/forever_craft_times.csv.gz"     # cast and cooldown seconds per recipe, from Forever's client (job: Forever craft times)
AH, VENDOR, DISENCHANT = "Auction house", "Vendor", "Disenchant"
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

SEASONAL = "SEASON OF DISCOVERY"      # the recipe category of another game version. None of its 287 recipes has a sign of being in Forever (v0.7.90, analysis/2027-01-02-forever-recipes)


def not_in_forever(recipes: pd.DataFrame, listed: Iterable[int]) -> pd.DataFrame:
    """The Season of Discovery recipes. What Forever took over from that version has an ordinary category (Enchant Gloves - Holy Power), often under the same name (Golden Scale Boots), and stays.
    Should an item only such a recipe makes ever be in `listed` (the items seen on the auction houses), that recipe is real after all and is not returned."""
    if recipes is None or recipes.empty or not {"category", "crafted_item_id"} <= set(recipes.columns):
        return pd.DataFrame(columns=getattr(recipes, "columns", []))
    season, made = recipes["category"].astype(str).str.strip().str.upper() == SEASONAL, _num(recipes["crafted_item_id"])
    return recipes[season & ~(made.isin(set(listed)) & ~made.isin(set(made[~season].dropna())))]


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


GEAR_NOW_MAX_LAG = pd.Timedelta(hours=3)        # gear listings older than this against the other listings are not shown as "now"


def with_gear(hist: pd.DataFrame, days: List[str], gear: Optional[pd.DataFrame], min_hours: float = MIN_DAY_HOURS) -> pd.DataFrame:
    """history() plus the gear rows (engine/h<house>/gear_daily.parquet) of the same days, for items that are not sold as commodities. sold_low_day / sold_high_day are the low and the high sales
    count; sold_high_day is blank for everything else."""
    out = hist.assign(sold_high_day=np.nan)
    if gear is None or gear.empty or not days or "price_day" not in gear.columns:
        return out
    g = gear[gear["day"].astype(str).isin(days) & (_num(gear["hours"]) >= float(min_hours)) & (_num(gear["price_day"]) > 0) & ~gear["item_id"].astype(int).isin(set(hist["item_id"]))]
    if g.empty:
        return out
    g = g.assign(item_id=g["item_id"].astype(int), day=g["day"].astype(str), buy20=np.nan)[list(out.columns)]
    return pd.concat([out, g], ignore_index=True) if len(out) else g.reset_index(drop=True)


def book_with_gear(book_now: Optional[pd.DataFrame], gear_now: Optional[pd.DataFrame]) -> pd.DataFrame:
    """The newest order book plus the newest gear listings, for items that are not in the book already; gear listings that are hours behind the book are left out."""
    b = pd.DataFrame() if book_now is None else book_now
    if gear_now is None or gear_now.empty or "price_gold" not in gear_now.columns:
        return b
    if b.empty:
        return gear_now
    if "ts" in b.columns and pd.Timestamp(b["ts"].max()) - pd.Timestamp(gear_now["ts"].max()) > GEAR_NOW_MAX_LAG:
        return b
    return pd.concat([b, gear_now[~gear_now["item_id"].astype(int).isin(set(b["item_id"].astype(int)))]], ignore_index=True)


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


# ------------------------------------------------------------------ prices

DEFAULT_CAST_S = 3.0        # a recipe with no craft time from the client table and no profession median to fall back on
MAX_DEPTH = 6               # how deep the buy-or-craft tree may go
PROFIT, GPH = "profit", "gph"
AUTO, BUY, CRAFT = "Auto", "Buy", "Craft"


def price_matrix(hist: pd.DataFrame, days: List[str], vend: pd.Series) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(buy prices, lowest prices), item x day. Buying: the day's buy20, else its lowest price; vendor-list items their vendor price every day. Lowest: price_day
    (what a crafted item sells at)."""
    if len(hist) and days:
        low = hist.pivot_table(index="item_id", columns="day", values="price_day", aggfunc="first").reindex(columns=days)
        b20 = hist.pivot_table(index="item_id", columns="day", values="buy20", aggfunc="first").reindex(index=low.index, columns=days)
    else:
        low = pd.DataFrame(columns=days, dtype="float64")
        b20 = low.copy()
    buy = b20.combine_first(low).reindex(columns=days)
    ids = sorted(set(buy.index) | set(int(i) for i in vend.index))
    buy = buy.reindex(ids)
    for i in vend.index:
        buy.loc[int(i)] = float(vend[i])
    return buy.astype("float64"), low.astype("float64")


class NowBook:
    """The newest hourly order book, for buying a given number of units: the average price of the cheapest max(units, 20) units (20 = the buy20 rule). With
    fewer than 20 listed, the average of exactly the units bought (1 unit = the lowest price); more units than are listed gives NaN (v0.7.68: before, any
    purchase of up to 20 units took the lowest price, which made a batch look cheaper than the listings allow)."""

    def __init__(self, book_now: Optional[pd.DataFrame]):
        self.levels: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if book_now is None or book_now.empty or "price_gold" not in book_now.columns:
            return
        b = book_now[_num(book_now["quantity"]) > 0] if "quantity" in book_now.columns else book_now.assign(quantity=1)
        b = b.sort_values(["item_id", "price_gold"], kind="mergesort")
        for i, g in b.groupby(b["item_id"].astype(int)):
            self.levels[int(i)] = (g["price_gold"].to_numpy(dtype="float64"), g["quantity"].to_numpy(dtype="float64"))

    def lowest(self, item: int) -> float:
        lv = self.levels.get(int(item))
        return float(lv[0][0]) if lv is not None else np.nan

    def listed(self, item: int) -> float:
        lv = self.levels.get(int(item))
        return float(lv[1].sum()) if lv is not None else 0.0

    def total(self, item: int, units: float) -> float:
        """What buying `units` costs in all, by the unit_price rule (so a few units cost the cheapest-20 average, like the typical price)."""
        return float(units) * self.unit_price(item, units) if units > 0 else 0.0

    def unit_price(self, item: int, units: float = 1.0) -> float:
        lv = self.levels.get(int(item))
        if lv is None:
            return np.nan
        p, q = lv
        want = max(float(units), float(DEPTH_UNITS))
        if q.sum() < want:
            if float(units) > q.sum():
                return np.nan                                     # not enough listed
            want = float(units)                                   # fewer than 20 listed: the average of exactly the units bought (1 unit = the lowest)
        before = np.concatenate([[0.0], np.cumsum(q)[:-1]])
        take = np.minimum(np.clip(want - before, 0, None), q)
        return float((take * p).sum() / want)


def craft_seconds(times: Optional[pd.DataFrame], book: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """(cast seconds, cooldown seconds, source) per recipe id. From tables/forever_craft_times.csv.gz (Forever's client); a recipe it does not cover takes its
    profession's median cast ('profession median'), else DEFAULT_CAST_S ('default')."""
    ids = book["recipe_id"].astype(int)
    cast = pd.Series(np.nan, index=ids.to_numpy())
    cd = pd.Series(0.0, index=ids.to_numpy())
    src = pd.Series("default", index=ids.to_numpy(), dtype="object")
    if times is not None and len(times) and {"recipe_id", "cast_s"} <= set(times.columns):
        t = times.assign(recipe_id=_num(times["recipe_id"]), cast_s=_num(times["cast_s"]),
                         cooldown_s=_num(times["cooldown_s"]) if "cooldown_s" in times.columns else 0.0).dropna(subset=["recipe_id"])
        t = t.drop_duplicates("recipe_id").set_index(t["recipe_id"].astype(int).to_numpy())
        hit = t["cast_s"].reindex(cast.index)
        cast = hit
        src[hit.notna().to_numpy()] = "client"
        cd = t["cooldown_s"].reindex(cd.index).fillna(0.0)
    prof = book.set_index(ids.to_numpy())["profession"]
    med = cast.groupby(prof).median()
    fill = prof.map(med)
    use = cast.isna() & fill.notna()
    src[use.to_numpy()] = "profession median"
    cast = cast.fillna(fill).fillna(DEFAULT_CAST_S)
    return cast.astype(float), cd.astype(float), src


class Planner:
    """Buy or craft, for every reagent, down the recipe tree.

    An item can be bought (if it has a buy price) or crafted by a recipe of one of `mine` (the player's professions). Crafting it costs its reagents (each again
    bought or crafted) divided by how many the recipe makes, and takes the recipe's cast time plus its reagents' crafting time. An item already on the path
    above is only bought (no loops: Lesser <-> Greater essences, elemental transmutes), the tree stops at MAX_DEPTH, and a recipe with a cooldown (Arcanite,
    Mooncloth, transmutes) is not chosen by itself as a step: the cooldown limits how many you make; forcing Craft for that item allows it.
    Each item's choice minimises cost + lam x time: lam = 0 gives the cheapest plan (max profit per craft); the gold-per-hour mode searches for the lam that
    maximises (sells for - cost) / time (Dinkelbach's method: exact, because each choice adds to cost and time independently).
    overrides {item id: 'Buy' | 'Craft'} force a choice wherever that item appears."""

    def __init__(self, book: pd.DataFrame, regs: pd.DataFrame, unit_price: pd.Series, cast: pd.Series, cooldown: pd.Series, mine: Iterable[str] = ()):
        self.unit_price = unit_price
        self.cast, self.cooldown = cast, cooldown
        self.mine = set(mine or ())
        b = book.set_index(book["recipe_id"].astype(int))
        self.yield_ = b["qty"].astype(float).to_dict()
        self.prof = b["profession"].to_dict()
        self.makes = b["crafted_item_id"].astype(int).to_dict()
        ok = ~b["qty_missing"].astype(bool)
        self.reagents: Dict[int, List[Tuple[int, float]]] = {}
        for rid, g in regs.groupby("recipe_id"):
            self.reagents[int(rid)] = [(int(i), float(q)) for i, q in zip(g["reagent_item_id"], g["quantity"])]
        self.makers: Dict[int, List[int]] = {}
        for rid in b.index[ok.to_numpy()]:
            if self.prof.get(rid) in self.mine and rid in self.reagents:
                self.makers.setdefault(int(self.makes[rid]), []).append(int(rid))

    def _price(self, item):
        p = self.unit_price.get(item, np.nan)
        return float(p) if p is not None and np.isfinite(p) else np.nan

    def _best(self, item, lam, anc, depth, ov, memo, missing):
        key = (item, anc)
        if key in memo:
            return memo[key]
        choice = ov.get(item, AUTO)
        opts = []
        p = self._price(item)
        if choice != CRAFT and np.isfinite(p):
            opts.append((p, 0.0, {item: 1.0}, {}))
        if choice != BUY and depth < MAX_DEPTH and item not in anc:
            for rid in self.makers.get(item, []):
                if self.cooldown.get(rid, 0.0) > 0 and choice != CRAFT:
                    continue
                o = self._make(rid, lam, anc | {item}, depth + 1, ov, memo, missing)
                if o is not None:
                    y = self.yield_.get(rid, 1.0) or 1.0
                    opts.append((o[0] / y, o[1] / y, {k: v / y for k, v in o[2].items()}, {k: v / y for k, v in o[3].items()}))
        if not opts and choice == CRAFT and np.isfinite(p):
            opts.append((p, 0.0, {item: 1.0}, {}))           # forced craft impossible here: fall back to buying
        if not opts:
            missing.add(item)
            memo[key] = None
            return None
        best = min(opts, key=lambda o: o[0] + lam * o[1])
        memo[key] = best
        return best

    def _make(self, rid, lam, anc, depth, ov, memo, missing):
        cost, time, bom, steps = 0.0, float(self.cast.get(rid, DEFAULT_CAST_S)), {}, {rid: 1.0}
        for item, amt in self.reagents.get(rid, []):
            b = self._best(item, lam, anc, depth, ov, memo, missing)
            if b is None:
                return None
            cost += amt * b[0]
            time += amt * b[1]
            for k, v in b[2].items():
                bom[k] = bom.get(k, 0.0) + amt * v
            for k, v in b[3].items():
                steps[k] = steps.get(k, 0.0) + amt * v
        return cost, time, bom, steps

    def plan(self, rid: int, lam: float = 0.0, overrides: Optional[Dict[int, str]] = None) -> Tuple[Optional[dict], set]:
        """(plan, items with no price that could not be crafted). plan: cost and time per craft of `rid` (its own cast included), bom {item bought: units per
        craft}, steps {recipe crafted along the way: crafts per craft}, cycles (1 + the steps)."""
        missing: set = set()
        o = self._make(int(rid), lam, frozenset({self.makes.get(int(rid))}), 1, overrides or {}, {}, missing)
        if o is None:
            return None, missing
        steps = {k: v for k, v in o[3].items() if k != int(rid)}
        return dict(cost=o[0], time=o[1], bom=o[2], steps=steps, cycles=1.0 + sum(steps.values()), lam=lam), missing

    def best(self, rid: int, sells: float, mode: str = PROFIT, overrides: Optional[Dict[int, str]] = None) -> Tuple[Optional[dict], set]:
        p, miss = self.plan(rid, 0.0, overrides)
        if p is None or mode != GPH or not np.isfinite(sells) or p["time"] <= 0:
            return p, miss
        ratio = (sells - p["cost"]) / p["time"]
        if ratio <= 0:
            return p, miss                                    # loses money at its cheapest: nothing to trade time against
        for _ in range(30):
            q, _m = self.plan(rid, ratio, overrides)
            r2 = (sells - q["cost"]) / q["time"] if q["time"] > 0 else ratio
            if r2 <= ratio + 1e-12:
                break
            p, ratio = q, r2
        return p, miss

    def tree_items(self, rid: int, overrides: Optional[Dict[int, str]] = None, plan: Optional[dict] = None) -> List[int]:
        """Items in this recipe's tree that one of the player's professions can craft: the recipe's own reagents and those of every step crafted, in order."""
        plan = plan or self.plan(rid, 0.0, overrides)[0] or dict(steps={})
        seen, out = set(), []
        for r in [int(rid)] + list(plan["steps"]):
            for item, _ in self.reagents.get(r, []):
                if item not in seen:
                    seen.add(item)
                    if item in self.makers:
                        out.append(item)
        return out


def _fmt_cd(s: float) -> str:
    if s >= 86400:
        return f"{s / 86400:.1f} d"
    if s >= 3600:
        return f"{s / 3600:.0f} h"
    return f"{s / 60:.0f} min"


MAX_SUGGEST = 1000          # a suggested batch never goes above this (a recipe bought wholly from vendors has no listings to run out of)


def disenchanting(items: Optional[pd.DataFrame], compete: bool = False, salvager: bool = False) -> dict:
    """What craft_table and breakdown need to price disenchanting: the outcomes of every item (disenchant.py), whether the player can disenchant (compete: it may then be the best sale), and
    whether an Arcane Salvager is used: more dust and essence from green gear, and one Salvager's materials per batch of it (it adds nothing to blue gear)."""
    gear, ids = DE.gear_table(items), DE.material_ids(items)
    return dict(units=DE.units(gear, ids, salvager), note=gear["note"], listed_note=DE.seen_listed(gear["note"], gear["quality"]), ids=ids, compete=bool(compete), salvager=bool(salvager),
                gains=set(gear.index[gear["quality"] == DE.UNCOMMON]))


def _disenchant_values(de: Optional[dict], prod: pd.Series, qty: pd.Series, low: pd.DataFrame, nowb: "NowBook", sold: pd.Series, cut: float) -> dict:
    """Per recipe: what one craft is worth disenchanted, after the cut: each day, now, and how many of the item a day the main material's sales would take; plus the note."""
    none = dict(daily=pd.DataFrame(np.nan, index=prod.index, columns=low.columns, dtype="float64"), now=pd.Series(np.nan, index=prod.index), sold=pd.Series(np.nan, index=prod.index),
                note=pd.Series("", index=prod.index), salvager=pd.Series(0.0, index=prod.index))
    made = prod[prod.isin(de["units"].index)] if de else prod.iloc[:0]
    if not len(made):
        return none
    u = de["units"].loc[made.to_numpy()].set_axis(made.index)
    out = dict(none)
    if len(low.columns):
        out["daily"] = pd.DataFrame({d: DE.worth(u, low[d], cut) for d in low.columns}).reindex(columns=low.columns).mul(qty[made.index], axis=0).reindex(prod.index)
    now = pd.Series({i: nowb.lowest(i) for i in u.columns}, dtype="float64")
    out["now"] = (DE.worth(u, now, cut) * qty[made.index]).reindex(prod.index)
    typ = low.reindex(u.columns).median(axis=1, skipna=True).astype("float64") if len(low.columns) else pd.Series(np.nan, index=u.columns)
    main = (u * typ.fillna(0.0)).idxmax(axis=1)
    out["sold"] = pd.Series([sold.get(m, np.nan) / u.at[r, m] if u.at[r, m] > 0 else np.nan for r, m in main.items()], index=main.index, dtype="float64").reindex(prod.index)
    seen = made.isin(low.index[low.notna().any(axis=1)]) | made.map(nowb.lowest).notna()
    out["note"] = made.map(de["listed_note"]).where(seen, made.map(de["note"])).reindex(prod.index).fillna("")
    if de["salvager"]:
        cost = DE.salvager_cost(de["ids"], now.combine_first(typ))
        out["salvager"] = pd.Series(np.where(prod.isin(de["gains"]), cost if np.isfinite(cost) else 0.0, 0.0), index=prod.index)
    return out


def suggest_batch(bom: Dict[int, float], sells: float, vend: pd.Series, nowb: "NowBook", limit: int = MAX_SUGGEST) -> int:
    """The batch that makes the most total profit at the current listings: keep adding crafts while the next craft's reagents (the next units still listed)
    cost less than one craft sells for. 0 = even the first craft loses money now, or a reagent is not listed. Buying cost per unit follows NowBook.unit_price,
    so the total cost only gets steeper with each craft and the search can halve its way to the answer. The selling side is not modelled (see days to sell)."""
    if not bom or sells is None or not np.isfinite(sells):
        return 0
    ah = {int(i): float(u) for i, u in bom.items() if i not in vend.index}
    vcost = sum(float(u) * float(vend[i]) for i, u in bom.items() if i in vend.index)
    kmax = int(limit)
    for i, u in ah.items():
        kmax = min(kmax, int(np.floor(nowb.listed(i) / u + 1e-9)) if u > 0 else kmax)
    if kmax < 1:
        return 0

    def profit(k):
        if k <= 0:
            return 0.0
        c = sum(nowb.total(i, u * k) for i, u in ah.items())
        return k * (sells - vcost) - c
    if not profit(1) > 0:
        return 0
    lo, hi = 1, kmax
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if profit(mid) - profit(mid - 1) > 0:
            lo = mid
        else:
            hi = mid - 1
    return lo


def batch_profit(bom: Dict[int, float], sells: float, vend: pd.Series, nowb: "NowBook", k: int) -> float:
    """Total profit of k crafts at the current listings (NaN when a reagent is not listed deep enough)."""
    if k <= 0 or not bom or sells is None or not np.isfinite(sells):
        return 0.0 if k <= 0 else np.nan
    c = 0.0
    for i, u in bom.items():
        c += k * float(u) * float(vend[i]) if i in vend.index else nowb.total(int(i), float(u) * k)
    return k * sells - c


def craft_table(book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
                book_now: Optional[pd.DataFrame], cut: float, vend: Optional[pd.Series] = None, times: Optional[pd.DataFrame] = None,
                mine: Iterable[str] = (), mode: str = PROFIT, batch: Optional[int] = None, cap: Optional[Tuple[float, float]] = None,
                de: Optional[dict] = None, sales: Optional[pd.Series] = None) -> pd.DataFrame:
    """One row per recipe, per craft, with each reagent bought or crafted as the Planner chooses (mode PROFIT: cheapest; GPH: best gold per hour). Columns:
    sells-for / cost / profit / margin (typical), profitable days, profit now and its condition, sold/day, cycles, seconds, gold per hour, the batch used and
    days to sell, vendor reagents, what is missing, and the plan itself (bom, steps).
    profit_now = ONE craft at the current listings (cheapest-20 rule), compared with the craft's own days for the conditions.
    profit_real = the realistic profit (see the top of this file): sells_real - what the reagents cost now (typical cost when they are not listed deep enough). Rows are ordered by it.
    batch = crafts at a time; None = suggested per recipe (suggest_batch: the most total profit at current listings). batch_profit_now = that batch's total
    at current listings (buying walks up the listings). cap = (multiplier, days): when given, an auction-house batch is cut to observed sales/day x
    multiplier x days (sales are a lower bound, so the cap is off unless asked for).
    Gear (hist rows with sold_high_day, see with_gear): sold_day is the high sales count and sold_low the low one (v0.7.86: the high one fits real trades better, and both are too low); a suggested batch is held to
    batch_most = what sells in a day, at least 1, because every piece needs its own buyer.
    sales {item id: units sold a day} = the Market table's best estimate, used for everything that is not gear, so Sold/day is the same number on every tab (v0.7.88; the daily files' cautious count before,
    and still for an item it does not hold).
    Disenchanting (de, see disenchanting()): de_value_typ / de_profit_typ / de_profit_now are filled for everything that can be disenchanted. It becomes the best sale only when the player can
    disenchant (de['compete']), it pays more than the auction house and the vendor, and the item is in the game files or has been seen listed (see disenchant.py). sold_day is then how many of the item a day the main
    material's sales would take, and batch_profit_now has one Arcane Salvager taken off when one is used on green gear."""
    cols = ["recipe_id", "recipe", "profession", "crafted_item_id", "crafted_item", "qty", "label", "best", "sells_typ", "cost_typ", "profit_typ", "margin",
            "sells_real", "profit_real", "gph_real", "ah_value_typ", "vendor_value", "pays", "days_priced", "profitable_days", "sells_now", "cost_now", "profit_now", "conditions", "sold_day", "sold_low", "batch_most", "units_day",
            "cycles", "craft_s", "gph", "cooldown_s", "time_source", "batch", "batch_profit_now", "days_to_sell", "vendor_reagents", "crafted_steps", "missing", "bom", "steps",
            "de_value_typ", "de_profit_typ", "de_profit_now", "de_note"]
    if book is None or book.empty:
        return pd.DataFrame(columns=cols)
    vend = vendor_items(items) if vend is None else vend
    _, sell_v = vendor_prices(items)
    names = item_names(items)
    D = list(days)
    BUYP, LOW = price_matrix(hist, D, vend)
    unit = BUYP.median(axis=1, skipna=True) if D else pd.Series({int(i): float(v) for i, v in vend.items()})
    cast, cdown, tsrc = craft_seconds(times, book)
    planner = Planner(book, regs, unit, cast, cdown, mine)
    nowb = NowBook(book_now)
    rname = dict(zip(regs["reagent_item_id"], regs["reagent"]))
    rec_name = dict(zip(book["recipe_id"].astype(int), book["recipe"]))

    def nm(i):
        return names.get(int(i)) or rname.get(int(i)) or f"Item {int(i)}"

    b = book.set_index(book["recipe_id"].astype(int))
    prod = b["crafted_item_id"].astype(int)
    qty = b["qty"].astype(float)
    ah_daily = LOW.reindex(prod.to_numpy()).set_axis(b.index).mul(qty, axis=0) * (1.0 - float(cut)) if D else pd.DataFrame(index=b.index, dtype="float64")
    ah_typ = ah_daily.median(axis=1, skipna=True) if D else pd.Series(np.nan, index=b.index)
    v_val = sell_v.reindex(prod.to_numpy()).set_axis(b.index) * qty
    best = np.where(v_val.notna() & ~(ah_typ > v_val), VENDOR, np.where(ah_typ.notna(), AH, ""))
    best = pd.Series(best, index=b.index)
    sells_typ = pd.Series(np.where(best == VENDOR, v_val, ah_typ), index=b.index)
    sold_all = hist.groupby("item_id")["sold_low_day"].median().astype("float64") if len(hist) else pd.Series(dtype="float64")
    sold_all = sold_all if sales is None else pd.to_numeric(sales, errors="coerce").dropna().astype("float64").combine_first(sold_all)
    dv = _disenchant_values(de, prod, qty, LOW.reindex(columns=D), nowb, sold_all, cut)
    de_typ = dv["daily"].median(axis=1, skipna=True) if D else pd.Series(np.nan, index=b.index)
    if de and de["compete"]:
        win = (de_typ > sells_typ.fillna(0.0)) & (dv["note"] != DE.UNCHECKED)
        best, sells_typ = best.mask(win, DISENCHANT), sells_typ.mask(win, de_typ)
    sold = hist.groupby("item_id")[["sold_low_day", "units_day"]].median() if len(hist) else pd.DataFrame(columns=["sold_low_day", "units_day"])
    low_count = _num(sold["sold_low_day"].reindex(prod.to_numpy())).set_axis(b.index)
    high = hist.groupby("item_id")["sold_high_day"].median().dropna() if len(hist) and "sold_high_day" in hist.columns else pd.Series(dtype="float64")
    high = _num(high.reindex(prod.to_numpy())).set_axis(b.index)
    sold_low = low_count.where(high.notna()).mask(best == DISENCHANT)
    sold_day = high.combine_first(sold_all.reindex(prod.to_numpy()).set_axis(b.index)).mask(best == DISENCHANT, dv["sold"]).astype("float64")
    batch_most = (sold_day / qty).apply(np.floor).clip(lower=1).where(sold_low.notna() & (best == AH))

    rows = []
    for rid in b.index:
        x = b.loc[rid]
        st = sells_typ[rid]
        plan, miss = (None, set()) if bool(x["qty_missing"]) else planner.best(rid, st if np.isfinite(st) else np.nan, mode)
        r = {"recipe_id": rid, "plan": plan, "miss": miss}
        rows.append(r)

    # daily cost of each plan's bill of materials
    long = [(r["recipe_id"], i, u) for r in rows if r["plan"] for i, u in r["plan"]["bom"].items()]
    lf = pd.DataFrame(long, columns=["recipe_id", "item", "units"])
    if D and len(lf):
        m = lf.join(BUYP, on="item")
        val = m[D].mul(m["units"], axis=0)
        cost_daily = val.groupby(m["recipe_id"]).sum().mask(val.isna().groupby(m["recipe_id"]).any()).reindex(b.index)
    else:
        cost_daily = pd.DataFrame(np.nan, index=b.index, columns=D)
    planned = pd.Series({r["recipe_id"]: r["plan"] is not None for r in rows})
    if D:
        ok = planned.reindex(cost_daily.index).fillna(False).astype(bool).to_numpy()[:, None]
        cost_daily = cost_daily.where(np.broadcast_to(ok, cost_daily.shape))
    is_v = (best == VENDOR).to_numpy()
    if D:
        sells_daily = ah_daily.where(np.broadcast_to(~is_v[:, None], ah_daily.shape), np.repeat(v_val.to_numpy()[:, None], len(D), axis=1))
        sells_daily = sells_daily.mask(np.broadcast_to((best == DISENCHANT).to_numpy()[:, None], ah_daily.shape), dv["daily"])
        prof_daily = sells_daily - cost_daily
    else:
        prof_daily = pd.DataFrame(index=b.index, dtype="float64")

    out = b[["recipe", "profession", "crafted_item_id", "crafted_item", "qty"]].copy()
    out["best"] = best
    out["sells_typ"] = sells_typ
    out["ah_value_typ"] = ah_typ
    out["vendor_value"] = v_val
    out["cost_typ"] = cost_daily.median(axis=1, skipna=True) if D else np.nan
    out["profit_typ"] = out["sells_typ"] - out["cost_typ"]
    out["margin"] = out["profit_typ"] / out["cost_typ"].where(out["cost_typ"] > 0)
    n = prof_daily.notna().sum(axis=1) if D else pd.Series(0, index=b.index)
    k = (prof_daily > 0).sum(axis=1) if D else pd.Series(0, index=b.index)
    out["pays"] = (k / n.where(n > 0)).astype(float)
    out["days_priced"] = n.astype(int)
    out["profitable_days"] = [f"{int(a)} of {int(c)}" if c else "" for a, c in zip(k, n)]
    out["sold_day"] = sold_day
    out["sold_low"] = sold_low
    out["batch_most"] = batch_most
    out["units_day"] = sold["units_day"].reindex(prod.to_numpy()).to_numpy()
    out["cooldown_s"] = cdown.reindex(b.index).fillna(0.0)
    out["time_source"] = tsrc.reindex(b.index)

    sells_now, cost_now, cyc, secs, eb_l, bp, dts, vr, steps_txt, missing, labels, boms, stps = ([] for _ in range(13))
    for r in rows:
        rid, plan = r["recipe_id"], r["plan"]
        x = b.loc[rid]
        q = float(x["qty"])
        sn = out.at[rid, "vendor_value"] if best[rid] == VENDOR else dv["now"][rid] if best[rid] == DISENCHANT else nowb.lowest(int(x["crafted_item_id"])) * q * (1.0 - float(cut))
        sells_now.append(sn)
        s_for_batch = sn if np.isfinite(sn) else out.at[rid, "sells_typ"]      # nothing listed now: you would set the price; take the typical one
        if batch is None:
            eb = suggest_batch(plan["bom"], s_for_batch, vend, nowb) if plan else 0
            if np.isfinite(batch_most[rid]):
                eb = min(eb, int(batch_most[rid]))
        else:
            eb = max(int(batch or 1), 1)
        if cap and best[rid] in (AH, DISENCHANT) and np.isfinite(out.at[rid, "sold_day"]) and out.at[rid, "sold_day"] > 0 and eb > 0:
            eb = max(1, min(eb, int(out.at[rid, "sold_day"] * float(cap[0]) * float(cap[1]) // q)))
        eb_l.append(eb)
        bp.append(batch_profit(plan["bom"], s_for_batch, vend, nowb, eb) - (dv["salvager"][rid] if best[rid] == DISENCHANT and eb > 0 else 0.0) if plan else np.nan)
        if plan:
            c = 0.0
            for i, u in plan["bom"].items():
                pi = float(vend[i]) if i in vend.index else nowb.unit_price(i, u)
                c += u * pi
            cost_now.append(c)
            cyc.append(plan["cycles"])
            secs.append(plan["time"])
            vr.append(", ".join(nm(i) for i in plan["bom"] if i in vend.index))
            steps_txt.append(", ".join(f"{nm(planner.makes[s])}" for s in plan["steps"]))
            missing.append("")
            boms.append(plan["bom"])
            stps.append(plan["steps"])
        else:
            cost_now.append(np.nan)
            cyc.append(np.nan)
            secs.append(np.nan)
            vr.append("")
            steps_txt.append("")
            why = []
            if bool(x["qty_missing"]):
                why.append("a reagent amount is missing in the recipe data")
            if r["miss"]:
                why.append("no price for " + ", ".join(nm(i) for i in sorted(r["miss"])) + " (if a vendor sells it, add it under 'Also bought from a vendor')")
            missing.append("; ".join(why))
            boms.append({})
            stps.append({})
        if pd.isna(out.at[rid, "sells_typ"]):
            missing[-1] = "; ".join([m for m in [missing[-1], "what it makes has no auction price (not listed on enough days) and no vendor price"] if m])
        sd = out.at[rid, "sold_day"]
        dts.append(eb * q / sd if best[rid] in (AH, DISENCHANT) and np.isfinite(sd) and sd > 0 else np.nan)
        item = x["crafted_item"] or nm(x["crafted_item_id"])
        lab = item + (f" x{q:g}" if q != 1 else "")
        if x["recipe"] and x["recipe"].strip().lower() != item.strip().lower():
            lab += f" ({x['recipe']})"
        if out.at[rid, "cooldown_s"] > 0:
            lab += f" [cooldown {_fmt_cd(out.at[rid, 'cooldown_s'])}]"
        labels.append(lab)
    out["sells_now"], out["cost_now"] = sells_now, cost_now
    out["profit_now"] = out["sells_now"] - out["cost_now"]
    out["conditions"] = [condition(pn, prof_daily.loc[rid].to_numpy() if D else [], True) for rid, pn in zip(out.index, out["profit_now"])]
    out["cycles"], out["craft_s"], out["batch"], out["batch_profit_now"], out["days_to_sell"] = cyc, secs, eb_l, bp, dts
    hours = (out["craft_s"] / 3600.0).where(out["craft_s"] > 0)
    out["gph"] = out["profit_typ"] / hours
    week_low = ah_daily.min(axis=1, skipna=True).mask(best == DISENCHANT, dv["daily"].min(axis=1, skipna=True)) if D else pd.Series(np.nan, index=b.index)
    low = pd.concat([week_low, out["sells_now"]], axis=1).astype("float64").min(axis=1, skipna=True)           # the week's lowest day, or now when that is lower
    out["sells_real"] = pd.concat([low, v_val], axis=1).astype("float64").max(axis=1, skipna=True)             # a vendor always takes it
    out["profit_real"] = out["sells_real"] - out["cost_now"].fillna(out["cost_typ"])
    out["gph_real"] = out["profit_real"] / hours
    out["vendor_reagents"], out["crafted_steps"], out["missing"], out["label"] = vr, steps_txt, missing, labels
    out["bom"], out["steps"] = boms, stps
    out["de_value_typ"], out["de_note"] = de_typ, dv["note"]
    out["de_profit_typ"], out["de_profit_now"] = de_typ - out["cost_typ"], dv["now"] - out["cost_now"]
    out.loc[out["cost_typ"].isna(), ["profit_typ", "margin", "gph"]] = np.nan
    out.loc[out["profit_typ"].isna(), ["sells_real", "profit_real", "gph_real"]] = np.nan          # a listing now without the days behind it is not enough
    out = out.reset_index().rename(columns={"index": "recipe_id"})
    return ranked(out[cols], "gph_real" if mode == GPH else "profit_real")


def ranked(t: pd.DataFrame, by: str) -> pd.DataFrame:
    """Best first by `by`; recipes without a price last. What sells on the auction house in theory only (0 sold on a typical day) comes after every profitable
    recipe that does sell, and before the ones that lose money: its profit is an asking price (v0.7.82 for gear, the owner's choice; v0.7.87 for everything)."""
    unsold = (t["best"] == AH) & (_num(t["sold_day"]) == 0) & (_num(t[by]) > 0)
    group = np.where(_num(t[by]).isna(), 3, np.where(unsold, 1, np.where(_num(t[by]) > 0, 0, 2)))
    return t.assign(_g=group).sort_values(["_g", by], ascending=[True, False], na_position="last", kind="mergesort").drop(columns="_g").reset_index(drop=True)


VIEW_COLUMNS = ["Item crafted", "Sell to", "Realistic profit (g)", "Sold/day (units)", "Profit now, one craft (g)", "Profit, typical (g)", "Batch", "Batch profit now (g)", "Days to sell",
                "Profitable days", "Current Price Conditions", "Cost to craft, typical (g)", "Sells for, typical (g)", "Margin, typical (%)", "Gold/hour, typical (g)", "Cycles", "Profession",
                "Disenchant profit, typical (g)", "Gear sold/day, cautious count (units)", "Vendor reagents", "Disenchant note"]


def craft_view(t: pd.DataFrame, professions: Optional[Iterable[str]] = None, outlet: str = "any", min_profit: Optional[float] = None, min_pays: float = 0.0,
               min_sold: float = 0.0, vendor_reagents: bool = True, unpriced: bool = False, query: str = "", vendor_pass: bool = False, disenchant: bool = False) -> pd.DataFrame:
    """The Crafting table as shown: `_id` holds the recipe id for clicks; rows keep the table's order (realistic profit, or realistic gold per hour in that mode), so
    money-losers sit at the bottom. min_profit (on the realistic profit) None = every priced recipe, losers included (v0.7.68; it could not go below 0 before, which hid them).
    outlet: 'any', 'ah' or 'vendor'. min_sold removes every row with fewer units seen sold a day, a blank counting as none (v0.7.68: vendor crafts
    passed it before, which left rows with no sales after 'sales > 1'); vendor_pass=True lets crafts sold to a vendor through (a vendor buys everything).
    disenchant=True: only crafts that make a profit disenchanted and are worth more that way than at a vendor, whatever the auction house pays; best disenchant profit first.
    unpriced=True: only the recipes that cannot be priced: Item crafted, Profession, Missing."""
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
        elif outlet == "de":
            v = v[v["best"] == DISENCHANT]
        if disenchant:
            v = v[(v["de_profit_typ"] > 0) & (v["de_value_typ"] > v["vendor_value"].fillna(0))].sort_values("de_profit_typ", ascending=False, kind="mergesort")
        if min_profit is not None:
            v = v[v["profit_real"] >= float(min_profit)]
        if min_pays > 0:
            v = v[v["pays"].fillna(0) >= float(min_pays)]
        if min_sold > 0:
            keep = v["sold_day"].fillna(0) >= float(min_sold)
            v = v[(keep | (v["best"] == VENDOR)) if vendor_pass else keep]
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
                         "Realistic profit (g)": v["profit_real"].to_numpy(), "Profit, typical (g)": v["profit_typ"].to_numpy(), "Disenchant profit, typical (g)": v["de_profit_typ"].to_numpy(), "Margin, typical (%)": v["margin"].to_numpy() * 100.0,
                         "Profitable days": v["profitable_days"].to_numpy(), "Profit now, one craft (g)": v["profit_now"].to_numpy(),
                         "Current Price Conditions": v["conditions"].to_numpy(), "Sold/day (units)": v["sold_day"].to_numpy(),
                         "Gear sold/day, cautious count (units)": v["sold_low"].to_numpy(),
                         "Cycles": v["cycles"].to_numpy(), "Gold/hour, typical (g)": v["gph"].to_numpy(), "Batch": v["batch"].astype(int).to_numpy(),
                         "Batch profit now (g)": v["batch_profit_now"].to_numpy(), "Days to sell": v["days_to_sell"].to_numpy(),
                         "Vendor reagents": v["vendor_reagents"].to_numpy(), "Disenchant note": v["de_note"].to_numpy()})[["_id"] + VIEW_COLUMNS].reset_index(drop=True)


REAGENT_COLUMNS = ["Reagent", "Amount", "Buy from", "Typical price (g)", "Current price (g)", "Current Price Conditions", "Stock-up price (g)",
                   "Chance in 3 days (%)", "Max price (g)", "Cost per craft (g)", "Units for the batch", "Batch price now (g)"]
STEP_COLUMNS = ["Crafted along the way", "Profession", "Crafts per craft", "Cast (s)", "Cooldown"]
SELL_COLUMNS = ["Sell to", "Per unit, typical (g)", "Per unit, now (g)", "Per craft after cut, typical (g)", "Per craft after cut, now (g)"]


def breakdown(recipe_id: int, book: pd.DataFrame, regs: pd.DataFrame, items: Optional[pd.DataFrame], hist: pd.DataFrame, days: List[str],
              book_now: Optional[pd.DataFrame], cut: float, vend: Optional[pd.Series] = None, targets: Optional[pd.DataFrame] = None,
              times: Optional[pd.DataFrame] = None, mine: Iterable[str] = (), mode: str = PROFIT, overrides: Optional[Dict[int, str]] = None,
              batch: Optional[int] = 1, most: Optional[int] = None, de: Optional[dict] = None) -> dict:
    """One recipe, for the click-through, with the buy-or-craft plan (mode and the player's overrides applied):
      reagents  what you buy (REAGENT_COLUMNS; prices per unit; stock-up = the house's 'great' Buy target; max price shares the budget out in proportion:
                budget = typical sells-for - vendor reagents, headroom = budget / the auction-house reagents' typical cost, each max = typical x headroom)
      steps     what you craft along the way (STEP_COLUMNS)
      selling   the auction house and vendor rows (SELL_COLUMNS)
      choices   [(item id, name, 'Buy' or 'Craft' as planned)] for every item in the tree one of your professions can craft
      headroom, sells_typ, cycles, craft_s, gph, cooldown_s, missing (names)
    most = the largest batch to suggest (craft_table's batch_most, for gear). de = disenchanting(...): adds its row to `selling`, and its value when it is the best sale."""
    vend = vendor_items(items) if vend is None else vend
    _, sell_v = vendor_prices(items)
    names = item_names(items)
    D = list(days)
    empty = dict(reagents=pd.DataFrame(columns=REAGENT_COLUMNS), steps=pd.DataFrame(columns=STEP_COLUMNS), selling=pd.DataFrame(columns=SELL_COLUMNS),
                 choices=[], headroom=np.nan, sells_typ=np.nan, cycles=np.nan, craft_s=np.nan, gph=np.nan, cooldown_s=0.0, missing=[], batch=0,
                 batch_profit=np.nan)
    b = book[book["recipe_id"] == int(recipe_id)]
    if b.empty:
        return empty
    BUYP, LOW = price_matrix(hist, D, vend)
    unit = BUYP.median(axis=1, skipna=True) if D else pd.Series({int(i): float(v) for i, v in vend.items()})
    cast, cdown, _ = craft_seconds(times, book)
    planner = Planner(book, regs, unit, cast, cdown, mine)
    nowb = NowBook(book_now)
    rname = dict(zip(regs["reagent_item_id"], regs["reagent"]))

    def nm(i):
        return names.get(int(i)) or rname.get(int(i)) or f"Item {int(i)}"
    x = b.iloc[0]
    p, q = int(x["crafted_item_id"]), float(x["qty"])
    lowp = LOW.loc[p] if p in LOW.index else pd.Series(dtype="float64")
    ah_unit_typ = float(lowp.median(skipna=True)) if len(lowp) and lowp.notna().any() else np.nan
    ah_unit_now = nowb.lowest(p)
    v_unit = float(sell_v[p]) if p in sell_v.index else np.nan
    selling = pd.DataFrame([[AH, ah_unit_typ, ah_unit_now, ah_unit_typ * q * (1 - cut), ah_unit_now * q * (1 - cut)],
                            [VENDOR, v_unit, v_unit, v_unit * q, v_unit * q]], columns=SELL_COLUMNS)
    ah_typ, v_typ = ah_unit_typ * q * (1 - cut), v_unit * q
    sells_typ = v_typ if (np.isfinite(v_typ) and not (np.isfinite(ah_typ) and ah_typ > v_typ)) else ah_typ
    dv = _disenchant_values(de, pd.Series([p]), pd.Series([q]), LOW.reindex(columns=D), nowb, pd.Series(dtype="float64"), cut)
    de_typ = float(dv["daily"].median(axis=1, skipna=True).iloc[0]) if D else np.nan
    de_best = bool(de and de["compete"] and np.isfinite(de_typ) and de_typ > (sells_typ if np.isfinite(sells_typ) else 0.0) and dv["note"].iloc[0] != DE.UNCHECKED)
    sells_typ = de_typ if de_best else sells_typ
    if np.isfinite(de_typ):
        selling = pd.concat([selling, pd.DataFrame([[DISENCHANT, de_typ / q / (1 - cut), dv["now"].iloc[0] / q / (1 - cut), de_typ, dv["now"].iloc[0]]], columns=SELL_COLUMNS)], ignore_index=True)
    plan, miss = planner.best(int(recipe_id), sells_typ, mode, overrides)
    res = dict(empty, selling=selling, sells_typ=sells_typ, cooldown_s=float(cdown.get(int(recipe_id), 0.0)), missing=[nm(i) for i in sorted(miss)])
    if plan is None:
        return res
    sn = dv["now"].iloc[0] if de_best else v_unit * q if (np.isfinite(v_unit) and sells_typ == v_typ) else ah_unit_now * q * (1 - cut)
    if batch is None:
        eb = suggest_batch(plan["bom"], sn if np.isfinite(sn) else sells_typ, vend, nowb)
        eb = min(eb, int(most)) if most is not None and np.isfinite(most) else eb
    else:
        eb = max(int(batch), 1)
    tg = targets.drop_duplicates("item_id").set_index("item_id") if targets is not None and len(targets) and "item_id" in targets.columns else pd.DataFrame()
    rows = []
    for i, u in plan["bom"].items():
        is_v = i in vend.index
        hist_i = BUYP.loc[i].to_numpy() if i in BUYP.index else np.array([])
        typ = float(np.nanmedian(hist_i)) if len(hist_i) and np.isfinite(hist_i).any() else np.nan
        nw = float(vend[i]) if is_v else nowb.unit_price(i, u)                 # one craft: the cheapest-20 rule, the same footing as the typical price
        nb = float(vend[i]) if is_v else nowb.unit_price(i, u * eb)            # the batch: up the listings
        su, ch = np.nan, np.nan
        if not is_v and len(tg) and i in tg.index:
            su = float(tg.at[i, "great_g"]) if "great_g" in tg.columns else np.nan
            ch = float(tg.at[i, "great_p3d"]) * 100.0 if "great_p3d" in tg.columns and pd.notna(tg.at[i, "great_p3d"]) else np.nan
        rows.append({"Reagent": nm(i), "Amount": u, "Buy from": VENDOR if is_v else AH, "Typical price (g)": typ, "Current price (g)": nw,
                     "Current Price Conditions": "Vendor price" if is_v else condition(nw, hist_i, high_is_good=False), "Stock-up price (g)": su,
                     "Chance in 3 days (%)": ch, "Max price (g)": np.nan, "Cost per craft (g)": typ * u, "Units for the batch": u * eb,
                     "Batch price now (g)": nb, "_vendor": is_v})
    rg = pd.DataFrame(rows)
    headroom = np.nan
    if len(rg) and np.isfinite(sells_typ) and rg["Cost per craft (g)"].notna().all():
        vcost = float(rg.loc[rg["_vendor"], "Cost per craft (g)"].sum())
        acost = float(rg.loc[~rg["_vendor"], "Cost per craft (g)"].sum())
        if acost > 0:
            headroom = (sells_typ - vcost) / acost
            rg.loc[~rg["_vendor"], "Max price (g)"] = (rg.loc[~rg["_vendor"], "Typical price (g)"] * max(headroom, 0.0)).to_numpy()
    rg = rg.drop(columns=["_vendor"]) if len(rg) else pd.DataFrame(columns=REAGENT_COLUMNS)
    rec_name = dict(zip(book["recipe_id"].astype(int), book["recipe"]))
    steps = pd.DataFrame([{"Crafted along the way": f"{nm(planner.makes[s])} ({rec_name.get(s, '')})",
                           "Profession": planner.prof.get(s, ""), "Crafts per craft": n, "Cast (s)": float(cast.get(s, np.nan)),
                           "Cooldown": _fmt_cd(cdown.get(s, 0.0)) if cdown.get(s, 0.0) > 0 else ""} for s, n in plan["steps"].items()], columns=STEP_COLUMNS)
    crafted_items = {planner.makes[s] for s in plan["steps"]}
    choices = [(i, nm(i), CRAFT if i in crafted_items else BUY) for i in planner.tree_items(int(recipe_id), overrides, plan)]
    gph = (sells_typ - plan["cost"]) / (plan["time"] / 3600.0) if plan["time"] > 0 and np.isfinite(sells_typ) else np.nan
    return dict(res, reagents=rg[REAGENT_COLUMNS], steps=steps, choices=choices, headroom=headroom, cycles=plan["cycles"], craft_s=plan["time"], gph=gph,
                batch=eb, batch_profit=batch_profit(plan["bom"], sn if np.isfinite(sn) else sells_typ, vend, nowb, eb) - (dv["salvager"].iloc[0] if de_best and eb > 0 else 0.0))


def plan_text(cycles: float, secs: float, gph: float) -> str:
    """One plain line: cycles, crafting time, gold per hour (at typical prices)."""
    if not np.isfinite(cycles):
        return ""
    g = f"{gph:,.2f}g per hour of crafting" if np.isfinite(gph) else "no gold-per-hour figure"
    return f"{cycles:g} crafting cycle{'s' if cycles != 1 else ''}, {secs:.1f} s of casting per craft: {g} at typical prices (casting time only)."


def batch_text(k: int, total: float, suggested: bool, held: bool = False) -> str:
    """One plain line about the batch. held = the suggestion was cut to what gear seems to sell in a day."""
    if suggested and k <= 0:
        return "Suggested batch: none right now. At the current listings even one craft's reagents cost more than it sells for (or a reagent is not listed)."
    t = f"{total:,.2f}g" if total is not None and np.isfinite(total) else "no total (a reagent is not listed deep enough)"
    if suggested and held:
        return (f"Suggested batch: {k:,} craft{'s' if k != 1 else ''}, {t} profit in all at the current listings. Held to our estimate of what all sellers together sell in a day. "
                "Every piece needs its own buyer and others list too, so start smaller.")
    if suggested:
        return (f"Suggested batch: {k:,} craft{'s' if k != 1 else ''}, {t} profit in all at the current listings. It stops where the next craft's reagents "
                "would cost more than one craft sells for; how fast you can sell them is in 'Days to sell'.")
    return f"Batch of {k:,}: {t} profit in all at the current listings."


def realistic_text(sells: float, profit: float) -> str:
    """One plain line: where a recipe's realistic profit comes from."""
    if not (np.isfinite(sells) and np.isfinite(profit)):
        return ""
    return f"Realistic profit: {profit:,.2f}g a craft. It counts on {sells:,.2f}g for the sale (after the cut, at the lowest price of the last week or now), with the reagents bought at today's prices."


def headroom_text(h: float) -> str:
    """One plain line about a recipe's headroom."""
    if not np.isfinite(h):
        return "Max prices need a typical price for the crafted item and every reagent."
    if h <= 0:
        return "Even with the auction house reagents free, the vendor reagents cost more than this craft typically sells for."
    if h < 1:
        return f"At typical prices this craft loses money: the auction house reagents would have to be {1 - h:.0%} cheaper to break even."
    return f"Auction house reagent prices can rise {h - 1:.0%} above typical before this craft stops paying."


def reagents_of(t: pd.DataFrame, items: Optional[pd.DataFrame], vend_ids: Iterable[int] = (), limit: int = 30) -> List[str]:
    """What to buy on the auction house for the first `limit` rows of the Crafting table (each plan's bill of materials, vendor items left out), each name
    once, for the Auctionator list."""
    names = item_names(items)
    skip = {int(i) for i in vend_ids}
    out, seen = [], set()
    for bom in t["bom"].head(limit) if "bom" in t.columns else []:
        for i in (bom or {}):
            if int(i) in skip:
                continue
            n = names.get(int(i)) or f"Item {int(i)}"
            if n.lower() not in seen:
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
