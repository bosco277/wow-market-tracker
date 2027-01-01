"""What a piece of gear is worth disenchanted on WoW Forever (v0.7.83; v0.7.84 checked against real disenchants). Used by the Crafting and Disenchant tabs, by the derive job (the newest listings, de_now) and by the report
tools/forever_disenchant_report.py. Only needs numpy and pandas.

Groups: by ITEM level, quality and weapon / armor, as in Forever's client (table ItemDisenchantLoot, build 1.60.1.71619; no enchanting skill is required for any group). The client does not hold
what comes out: that is decided on the server. The materials, amounts and chances below are published ones (rankedboost's Forever page, same item level groups); blue, epic and level 61+ follow the
older games. v0.7.84 compared them with 1,374 disenchants made on Forever (analysis/2027-01-01-disenchant-odds): they fit where there are enough, except that green WEAPONS of item level 21 to 30 give
Greater Magic Essence, not an astral one. Hardly counted yet: greens of level 31 to 40 and 56+, blues under 56, epics (none at all). Epics of level 56+ count as ONE Nexus Crystal.
Which items can be disenchanted: the client's "no disenchant" flag (ItemSparse Flags_0, bit 0x8000), kept in engine/forever_disenchant_flags.csv. Most old gear is not in the client's table. Of the
1,145 tradeable (bind on equip) pieces that are, 11 cannot be disenchanted (enchanter-made wands and a few odd ones), so gear seen on the auction house counts as fine; gear that is neither in the
table nor ever seen listed is NOT CHECKED.
The camp item Arcane Salvager gives "Boosted Disenchanting". Counted over 1,036 disenchants: the most dust or essence a green gives goes up by one (1-2 becomes 1-3, 2-5 becomes 2-6), every amount
about equally likely; the chances stay the same and a shard stays one shard. So it adds nothing to blue gear; for epics it is not known and nothing is added.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

UNCOMMON, RARE, EPIC = "Uncommon", "Rare", "Epic"
# (top item level, dust, (least, most), essence, (least, most), shard, shard chance on armor, on weapons, essence chance on armor, on weapons, dust chance on weapons)
GREEN: List[tuple] = [
    (15, "Strange Dust", (1, 2), "Lesser Magic Essence", (1, 2), None, 0.0, 0.0, 0.20, 0.80, 0.20),
    (20, "Strange Dust", (2, 3), "Greater Magic Essence", (1, 2), "Small Glimmering Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (25, "Strange Dust", (4, 6), "Lesser Astral Essence", (1, 2), "Small Glimmering Shard", 0.10, 0.10, 0.15, 0.75, 0.15),
    (30, "Soul Dust", (1, 2), "Greater Astral Essence", (1, 2), "Large Glimmering Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (35, "Soul Dust", (2, 5), "Lesser Mystic Essence", (1, 2), "Small Glowing Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (40, "Vision Dust", (1, 2), "Greater Mystic Essence", (1, 2), "Large Glowing Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (45, "Vision Dust", (2, 5), "Lesser Nether Essence", (1, 2), "Small Radiant Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (50, "Dream Dust", (1, 2), "Greater Nether Essence", (1, 2), "Large Radiant Shard", 0.05, 0.05, 0.20, 0.75, 0.20),
    (55, "Dream Dust", (2, 5), "Lesser Eternal Essence", (1, 2), "Small Brilliant Shard", 0.05, 0.03, 0.20, 0.75, 0.22),
    (60, "Illusion Dust", (1, 2), "Greater Eternal Essence", (1, 2), "Large Brilliant Shard", 0.05, 0.03, 0.20, 0.75, 0.22),
    (99, "Illusion Dust", (2, 5), "Greater Eternal Essence", (2, 3), "Large Brilliant Shard", 0.05, 0.03, 0.20, 0.75, 0.22),
]
WEAPON_ESSENCE = {25: "Greater Magic Essence", 30: "Greater Magic Essence"}      # by top item level: green weapons that give another essence than armor of the same level
BLUE = [(25, "Small Glimmering Shard"), (30, "Large Glimmering Shard"), (35, "Small Glowing Shard"), (40, "Large Glowing Shard"), (45, "Small Radiant Shard"), (50, "Large Radiant Shard"),
        (55, "Small Brilliant Shard"), (99, "Large Brilliant Shard")]
PURPLE = [(45, "Small Radiant Shard", 3.0), (50, "Large Radiant Shard", 3.0), (55, "Small Brilliant Shard", 3.0), (99, "Nexus Crystal", 1.0)]      # one crystal until someone counts
MATERIALS = sorted({x for g in GREEN for x in (g[1], g[3], g[5]) if x} | {b[1] for b in BLUE} | {p[1] for p in PURPLE})
SALVAGER = {"Vision Dust": 2, "Lesser Nether Essence": 1}        # what one Arcane Salvager is made of (Enchanting 140); its buff lasts an hour
MINOR = 0.01                                                     # a material expected less often than this may be without a price
EPIC_NOTE, UNCHECKED = "Epic: amount unconfirmed", "Not checked: may not be disenchantable"
FLAG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engine", "forever_disenchant_flags.csv")
NOW_COLUMNS = ["item_id", "price_gold", "quantity", "listings", "ts"]
KEEP_UP_TO = 2.5                                                 # listings dearer than this many times the value are not stored


def _green(item_level: float, weapon: bool, salvager: bool = False) -> List[tuple]:
    """[(chance, least, most, material)] of a green item; with an Arcane Salvager the most dust or essence is one higher."""
    top, dust, d, ess, e, shard, sa, sw, ea, ew, dw = next(g for g in GREEN if item_level <= g[0])
    s, es = (sw, ew) if weapon else (sa, ea)
    ess, more = WEAPON_ESSENCE.get(top, ess) if weapon else ess, int(bool(salvager))
    return [(dw if weapon else 1 - s - es, d[0], d[1] + more, dust), (es, e[0], e[1] + more, ess)] + ([(s, 1, 1, shard)] if shard and s else [])


def outcome(quality: str, item_class: str, item_level: float, salvager: bool = False) -> Dict[str, float]:
    """{material: average number per item}; empty when it cannot be disenchanted (common, no level, outside the client's groups)."""
    if item_class not in ("Weapon", "Armor") or item_level is None or not np.isfinite(item_level) or not 5 <= item_level <= 99:
        return {}
    q = str(quality).strip().capitalize()
    if q == UNCOMMON:
        return {m: p * (a + b) / 2 for p, a, b, m in _green(item_level, item_class == "Weapon", salvager)}
    if q == RARE:
        m = next(b[1] for b in BLUE if item_level <= b[0])
        return {m: 0.995, "Nexus Crystal": 0.005} if item_level > 55 else {m: 1.0}
    if q == EPIC and item_level >= 40:
        p = next(p for p in PURPLE if item_level <= p[0])
        return {p[1]: p[2]}
    return {}


def turns_into(quality: str, item_class: str, item_level: float, salvager: bool = False) -> str:
    """'75% 1-2 Soul Dust, 20% 1-2 Greater Astral Essence, 5% 1 Large Glimmering Shard', or '1 Large Glowing Shard' when it is (almost) always the same."""
    o = outcome(quality, item_class, item_level)
    if o and str(quality).strip().capitalize() == UNCOMMON:
        return ", ".join(f"{p:.0%} {a if a == b else f'{a}-{b}'} {m}" for p, a, b, m in sorted(_green(item_level, item_class == "Weapon", salvager), reverse=True))
    return ", ".join(f"{max(round(n), 1)} {m}" for m, n in o.items() if n >= MINOR)


def flags(path: str = FLAG_FILE) -> Dict[int, bool]:
    """{item id: can it be disenchanted} for the green to epic weapons and armor in Forever's client."""
    t = pd.read_csv(path)
    return {int(i): bool(c) for i, c in zip(t["item_id"], t["can"])}


def material_ids(items: Optional[pd.DataFrame]) -> Dict[str, int]:
    """{material: item id} by name (the lowest id, should a name occur twice)."""
    if items is None or not len(items) or "name" not in items.columns:
        return {}
    t = items[items["name"].isin(MATERIALS)].dropna(subset=["item_id"])
    return {str(n): int(i) for n, i in t.assign(item_id=t["item_id"].astype(int)).groupby("name")["item_id"].min().items()}


def gear_table(items: Optional[pd.DataFrame], can: Optional[Dict[int, bool]] = None) -> pd.DataFrame:
    """Every item with a disenchant outcome, by item id: name, quality, item_class, item_level, note ('' = the client has the item and allows it; else what is not confirmed).
    Items the client marks as not disenchantable are left out."""
    cols = ["name", "quality", "item_class", "item_level", "note"]
    if items is None or not len(items) or not {"item_id", "name", "quality", "item_class", "item_level"} <= set(items.columns):
        return pd.DataFrame(columns=cols)
    can = flags() if can is None else can
    t = items[items["item_class"].isin(["Weapon", "Armor"])].dropna(subset=["item_id"]).drop_duplicates("item_id")
    t = t.assign(item_id=t["item_id"].astype(int), quality=t["quality"].astype(str).str.strip().str.capitalize(), item_level=pd.to_numeric(t["item_level"], errors="coerce"))
    t = t[np.array([bool(outcome(q, c, l)) and can.get(i, True) for i, q, c, l in zip(t["item_id"], t["quality"], t["item_class"], t["item_level"])], dtype=bool)]
    note = [UNCHECKED if i not in can else (EPIC_NOTE if q == EPIC else "") for i, q in zip(t["item_id"], t["quality"])]
    return t.assign(note=note).set_index("item_id")[cols]


def seen_listed(note: pd.Series, quality: pd.Series) -> pd.Series:
    """The notes of items that are (or were) on the auction house: 'not checked' falls away, the one about epics stays."""
    return note.mask(note == UNCHECKED, "").mask(quality == EPIC, EPIC_NOTE)


def units(gear: pd.DataFrame, ids: Dict[str, int], salvager: bool = False) -> pd.DataFrame:
    """Item x material id: the average number of each material per item, with or without an Arcane Salvager. An item whose material is not in the item data is left out."""
    rows, index = [], []
    for i, q, c, l in zip(gear.index, gear["quality"], gear["item_class"], gear["item_level"]):
        o = outcome(q, c, l, salvager)
        if all(m in ids or n < MINOR for m, n in o.items()):
            rows.append({ids[m]: n for m, n in o.items() if m in ids})
            index.append(int(i))
    return pd.DataFrame(rows, index=index, columns=sorted(ids.values()), dtype="float64").fillna(0.0)


def worth(u: pd.DataFrame, prices: pd.Series, cut: float) -> pd.Series:
    """Average gold per item after the auction house cut; NaN when a material that matters has no price."""
    p = pd.to_numeric(prices, errors="coerce").reindex(u.columns).astype("float64")
    known = p.notna().to_numpy()
    v = (u.loc[:, known] * p[known]).sum(axis=1) * (1 - float(cut))
    return v.mask((u.loc[:, ~known] >= MINOR).any(axis=1)).astype("float64")


def lower_of(now: pd.Series, typical: pd.Series) -> pd.Series:
    """Material prices for buying decisions: the lower of now and typical, because selling the materials takes a while."""
    return pd.concat([now.astype("float64"), typical.astype("float64")], axis=1).min(axis=1)


def salvager_cost(ids: Dict[str, int], prices: pd.Series) -> float:
    """What the materials of one Arcane Salvager cost; NaN without a price."""
    return float(sum(n * float(prices.get(ids.get(m, -1), np.nan)) for m, n in SALVAGER.items()))


def odds_table(ids: Dict[str, int], prices: pd.Series, cut: float, salvager: bool = False) -> pd.DataFrame:
    """What gear turns into and what that is worth, per quality, kind and item level group."""
    rows, low = [], 5
    for top in [g[0] for g in GREEN]:
        for q in (UNCOMMON, RARE, EPIC):
            kinds = ("Weapon", "Armor") if q == UNCOMMON else ("Armor",)
            rows += [(q, c if q == UNCOMMON else "Weapon or armor", f"{low}-{top}" if top < 99 else f"{low} and up", top, c) for c in kinds if outcome(q, c, top)]
        low = top + 1
    g = pd.DataFrame(rows, columns=["quality", "kind", "levels", "item_level", "item_class"])
    v = worth(units(g, ids, salvager), prices, cut).reindex(g.index)
    return pd.DataFrame({"Quality": g["quality"], "Kind": g["kind"], "Item levels": g["levels"], "Turns into": [turns_into(q, c, l, salvager) for q, c, l in zip(g["quality"], g["item_class"], g["item_level"])],
                         "Worth disenchanted (g)": v}).sort_values("Quality", key=lambda s: s.map({UNCOMMON: 0, RARE: 1, EPIC: 2}), kind="mergesort").reset_index(drop=True)


# ------------------------------------------------------------------------------------------------- the newest listings (engine/h<house>/de_now.parquet, stored by every derive run)

def levels(df: pd.DataFrame, ts, ceiling: pd.Series) -> pd.DataFrame:
    """NOW_COLUMNS from one hourly file's listings: every version of an item together (a random suffix changes nothing about disenchanting), by price level, up to KEEP_UP_TO x its value."""
    d = df.drop_duplicates("id")
    qty = pd.to_numeric(d["quantity"], errors="coerce").fillna(1).clip(lower=1)
    price = (pd.to_numeric(d["buyout"], errors="coerce") / qty).round() / 10_000.0
    d = pd.DataFrame({"item_id": d["item_id"].astype("int64"), "price_gold": price, "quantity": qty.astype("int64")})
    d = d[(d["price_gold"] > 0) & (d["price_gold"] <= KEEP_UP_TO * d["item_id"].map(ceiling))]
    g = d.groupby(["item_id", "price_gold"]).agg(quantity=("quantity", "sum"), listings=("quantity", "size")).reset_index()
    return g.assign(ts=pd.Timestamp(ts))[NOW_COLUMNS].sort_values(["item_id", "price_gold"]).reset_index(drop=True)


BARGAIN_COLUMNS = ["Item", "Quality", "Item level", "Turns into", "Lowest listed (g)", "Worth disenchanted (g)", "Pay at most (g)", "Listed at that price or less (units)", "Cost (g)", "Profit (g)", "Note"]


def bargains(now: Optional[pd.DataFrame], gear: pd.DataFrame, values: pd.Series, margin: float, salvager: bool = False) -> pd.DataFrame:
    """Gear listed for less than it is worth disenchanted: pay at most = value / (1 + margin); cost and profit are for every unit listed at that price or less. Best profit first."""
    none = pd.DataFrame(columns=["_id"] + BARGAIN_COLUMNS)
    if now is None or not len(now) or "price_gold" not in now.columns:
        return none
    d = now.assign(item_id=now["item_id"].astype(int))
    d = d.assign(v=d["item_id"].map(values))
    d["most"] = d["v"] / (1 + float(margin))
    d = d[d["v"].notna() & (d["price_gold"] <= d["most"]) & d["item_id"].isin(gear.index)]
    if not len(d):
        return none
    d = d.assign(cost=d["price_gold"] * d["quantity"], gain=(d["v"] - d["price_gold"]) * d["quantity"])
    g = d.groupby("item_id").agg(low=("price_gold", "min"), v=("v", "first"), most=("most", "first"), units=("quantity", "sum"), cost=("cost", "sum"), gain=("gain", "sum"))
    x = gear.loc[g.index]
    out = pd.DataFrame([g.index.astype(int), x["name"], x["quality"], x["item_level"], [turns_into(q, c, l, salvager) for q, c, l in zip(x["quality"], x["item_class"], x["item_level"])],
                        g["low"], g["v"], g["most"], g["units"], g["cost"], g["gain"], seen_listed(x["note"], x["quality"])], index=none.columns).T.infer_objects()
    return out.sort_values("Profit (g)", ascending=False, kind="mergesort").reset_index(drop=True)
