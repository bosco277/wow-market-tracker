"""What a piece of gear is worth disenchanted on WoW Forever (v0.7.83, used by the report tools/forever_disenchant_report.py only).

Groups: by ITEM level, quality and weapon / armor, as in Forever's client (table ItemDisenchantLoot, build 1.60.1.71619; no enchanting skill is required for any group). The client does not hold
what comes out: that is decided on the server. The materials, amounts and chances below are the published ones (rankedboost's Forever table, same item level groups; blue, epic and level 61+ from
the Classic tables); none of the sources states a sample on Forever. So every value is an ESTIMATE until it is checked against real disenchants.
The camp item Arcane Salvager gives "Boosted Disenchanting": "chance of bonus disenchanting output is increased". Nobody has published how much, so it enters as a player-set bonus, 0 by default.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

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
BLUE = [(25, "Small Glimmering Shard"), (30, "Large Glimmering Shard"), (35, "Small Glowing Shard"), (40, "Large Glowing Shard"), (45, "Small Radiant Shard"), (50, "Large Radiant Shard"),
        (55, "Small Brilliant Shard"), (99, "Large Brilliant Shard")]
PURPLE = [(45, "Small Radiant Shard", 3.0), (50, "Large Radiant Shard", 3.0), (55, "Small Brilliant Shard", 3.0), (60, "Nexus Crystal", 1.0), (99, "Nexus Crystal", 1.5)]
MATERIALS = sorted({x for g in GREEN for x in (g[1], g[3], g[5]) if x} | {b[1] for b in BLUE} | {p[1] for p in PURPLE})


def outcome(quality: str, item_class: str, item_level: float) -> Dict[str, float]:
    """{material: average number per item}; empty when it cannot be disenchanted (common, no level, outside the client's groups)."""
    if item_class not in ("Weapon", "Armor") or item_level is None or not np.isfinite(item_level) or item_level < 5:
        return {}
    q, weapon = str(quality).strip().capitalize(), item_class == "Weapon"
    if q == UNCOMMON:
        top = next(g for g in GREEN if item_level <= g[0]) if item_level <= 99 else None
        if top is None:
            return {}
        _, dust, d, ess, e, shard, sa, sw, ea, ew, dw = top
        s, es = (sw, ew) if weapon else (sa, ea)
        out = {dust: (dw if weapon else 1 - s - es) * sum(d) / 2, ess: es * sum(e) / 2}
        if shard and s:
            out[shard] = s
        return out
    if q == RARE:
        m = next((b[1] for b in BLUE if item_level <= b[0]), None)
        return {} if m is None else ({m: 0.995, "Nexus Crystal": 0.005} if item_level > 55 else {m: 1.0})
    if q == EPIC and item_level >= 40:
        m = next((p for p in PURPLE if item_level <= p[0]), None)
        return {} if m is None else {m[1]: m[2]}
    return {}


def value(quality: str, item_class: str, item_level: float, prices: Dict[str, float], cut: float, bonus: float = 0.0) -> Optional[float]:
    """Average gold per item after the auction house cut; None when it cannot be disenchanted or a material has no price. bonus = extra output, 0.1 = 10% more materials."""
    o = outcome(quality, item_class, item_level)
    if not o or any(not np.isfinite(prices.get(m, np.nan)) for m in o if o[m] >= 0.01):
        return None
    return sum(n * prices.get(m, 0.0) for m, n in o.items() if np.isfinite(prices.get(m, np.nan))) * (1 - cut) * (1 + bonus)
