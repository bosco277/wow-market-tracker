"""disenchant.py (v0.7.83): the odds add up, the groups follow the client's item levels, what cannot be disenchanted never gets a value, and bargains are counted right."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools")]
import disenchant as DE  # noqa: E402

IDS = {m: 1000 + n for n, m in enumerate(DE.MATERIALS)}
ONE = pd.Series(1.0, index=list(IDS.values()))


def items(*rows):
    """(id, name, quality, class, item level) plus every material."""
    rows = list(rows) + [(i, m, "Common", "Tradeskill", 1) for m, i in IDS.items()]
    return pd.DataFrame(rows, columns=["item_id", "name", "quality", "item_class", "item_level"])


GEAR = items((1, "Blue Vest", "Rare", "Armor", 40), (2, "Green Axe", "UNCOMMON", "Weapon", 30), (3, "Purple Hat", "Epic", "Armor", 61), (4, "Magic Wand", "Uncommon", "Weapon", 15),
             (5, "Grey Rag", "Poor", "Armor", 30), (6, "Odd Cape", "Rare", "Armor", 40), (7, "Potion", "Rare", "Consumable", 40))
CAN = {1: True, 2: True, 3: True, 4: False}


class TestOutcome(unittest.TestCase):
    def test_the_chances_of_every_green_group_add_up_to_one(self):
        for g in DE.GREEN:
            for weapon in (True, False):
                self.assertAlmostEqual(sum(p for p, *_ in DE._green(g[0], weapon)), 1.0, places=6, msg=(g[0], weapon))

    def test_groups_change_where_the_client_changes_them(self):
        self.assertIn("Strange Dust", DE.outcome("UNCOMMON", "Armor", 25))
        self.assertIn("Soul Dust", DE.outcome("UNCOMMON", "Armor", 26))
        self.assertEqual(DE.outcome("Rare", "Weapon", 50), {"Large Radiant Shard": 1.0})
        self.assertEqual(DE.outcome("Epic", "Armor", 65), {"Nexus Crystal": 1.0})                 # one crystal until someone counts

    def test_what_cannot_be_disenchanted_has_no_outcome(self):
        for q, c, l in (("Common", "Armor", 30), ("Uncommon", "Consumable", 30), ("Uncommon", "Armor", 4), ("Epic", "Armor", 30), ("Uncommon", "Armor", float("nan")), ("Rare", "Armor", 120)):
            self.assertEqual(DE.outcome(q, c, l), {})
            self.assertEqual(DE.turns_into(q, c, l), "")

    def test_green_weapons_of_level_21_to_30_give_greater_magic_essence(self):
        for level in (21, 25, 26, 30):
            o = DE.outcome("Uncommon", "Weapon", level)
            self.assertIn("Greater Magic Essence", o)
            self.assertFalse([m for m in o if "Astral" in m])
            self.assertFalse([m for m in DE.outcome("Uncommon", "Armor", level) if "Magic" in m])
        self.assertIn("Lesser Mystic Essence", DE.outcome("Uncommon", "Weapon", 31))
        self.assertIn("Lesser Magic Essence", DE.outcome("Uncommon", "Weapon", 15))

    def test_the_salvager_adds_one_to_the_most_dust_and_essence_and_nothing_to_shards(self):
        self.assertEqual(DE.turns_into("Uncommon", "Armor", 45, True), "75% 2-6 Vision Dust, 20% 1-3 Lesser Nether Essence, 5% 1 Small Radiant Shard")
        a, b = DE.outcome("Uncommon", "Weapon", 50), DE.outcome("Uncommon", "Weapon", 50, True)
        self.assertAlmostEqual(b["Greater Nether Essence"] / a["Greater Nether Essence"], 2 / 1.5)
        self.assertEqual(b["Large Radiant Shard"], a["Large Radiant Shard"])
        for q in ("Rare", "Epic"):
            self.assertEqual(DE.outcome(q, "Armor", 60), DE.outcome(q, "Armor", 60, True))
        for g in DE.GREEN:
            self.assertAlmostEqual(sum(p for p, *_ in DE._green(g[0], True, True)), 1.0, places=6)

    def test_the_words(self):
        self.assertEqual(DE.turns_into("Uncommon", "Armor", 30), "75% 1-2 Soul Dust, 20% 1-2 Greater Astral Essence, 5% 1 Large Glimmering Shard")
        self.assertEqual(DE.turns_into("Rare", "Armor", 60), "1 Large Brilliant Shard")
        self.assertEqual(DE.turns_into("Epic", "Armor", 50), "3 Large Radiant Shard")


class TestGear(unittest.TestCase):
    def test_the_game_files_decide_what_can_be_disenchanted(self):
        g = DE.gear_table(GEAR, CAN)
        self.assertEqual(sorted(g.index), [1, 2, 3, 6])                                            # no wand, no poor quality, no potion
        self.assertEqual(g["note"].to_dict(), {1: "", 2: "", 3: DE.EPIC_NOTE, 6: DE.UNCHECKED})

    def test_gear_seen_on_the_auction_house_counts_as_checked(self):
        n = DE.seen_listed(pd.Series([DE.UNCHECKED, DE.UNCHECKED, "", DE.EPIC_NOTE]), pd.Series(["Rare", "Epic", "Uncommon", "Epic"]))
        self.assertEqual(n.tolist(), ["", DE.EPIC_NOTE, "", DE.EPIC_NOTE])
        now = pd.DataFrame({"item_id": [6], "price_gold": [1.0], "quantity": [1]})
        self.assertEqual(DE.bargains(now, DE.gear_table(GEAR, CAN), pd.Series({6: 2.0}), 0.15)["Note"].tolist(), [""])

    def test_the_stored_flags(self):
        f = DE.flags()
        self.assertGreater(len(f), 5000)
        self.assertFalse(f[11287])                                                                 # Lesser Magic Wand: made by enchanters, cannot be disenchanted
        self.assertTrue(f[252486])                                                                 # Ironfeather Leggings
        self.assertTrue(DE.gear_table(pd.DataFrame()).empty)

    def test_worth_after_the_cut_with_a_salvager_and_without_a_price(self):
        g = DE.gear_table(GEAR, CAN)
        v = DE.worth(DE.units(g, IDS), ONE * 2, 0.05)
        self.assertAlmostEqual(v[1], 1.9)
        self.assertAlmostEqual(v[2], (0.20 * 1.5 + 0.75 * 1.5 + 0.05) * 2 * 0.95)
        more = DE.worth(DE.units(g, IDS, True), ONE * 2, 0.05)
        self.assertAlmostEqual(more[1], 1.9)                                                       # a blue: one shard either way
        self.assertAlmostEqual(more[2], (0.20 * 2 + 0.75 * 2 + 0.05) * 2 * 0.95)
        v = DE.worth(DE.units(g, IDS), ONE.drop(IDS["Large Glowing Shard"]), 0.05)
        self.assertTrue(np.isnan(v[1]))                                                            # its shard has no price: no value, never a guess
        self.assertTrue(np.isfinite(v[2]))

    def test_buying_uses_the_lower_price_and_the_salvager_its_materials(self):
        low = DE.lower_of(pd.Series({1: 2.0, 2: 5.0}), pd.Series({1: 3.0, 2: 4.0, 3: 1.0}))
        self.assertEqual(low.to_dict(), {1: 2.0, 2: 4.0, 3: 1.0})
        self.assertAlmostEqual(DE.salvager_cost(IDS, ONE * 2), 6.0)
        self.assertTrue(np.isnan(DE.salvager_cost({}, ONE)))

    def test_the_odds_table_has_every_group(self):
        t = DE.odds_table(IDS, ONE, 0.0)
        self.assertEqual(len(t), 2 * len(DE.GREEN) + len(DE.GREEN) + 6)                            # greens by kind, blues, epics from level 41
        self.assertTrue(t["Worth disenchanted (g)"].notna().all())
        s = DE.odds_table(IDS, ONE, 0.0, True)
        green = t["Quality"] == "Uncommon"
        self.assertTrue((s["Worth disenchanted (g)"] > t["Worth disenchanted (g)"])[green].all())
        self.assertTrue((s["Turns into"] == t["Turns into"])[~green].all())


class TestListings(unittest.TestCase):
    def hour(self):
        return pd.DataFrame({"id": [1, 2, 3, 4, 5, 5], "item_id": [1, 1, 1, 1, 2, 2], "buyout": [10_000, 10_000, 60_000, np.nan, 5_000, 5_000], "quantity": 1})

    def test_levels_are_counted_once_and_dear_ones_left_out(self):
        t = DE.levels(self.hour(), "2027-01-01 20:00", pd.Series({1: 2.0, 2: 1.0}))
        self.assertEqual(list(t.columns), DE.NOW_COLUMNS)
        self.assertEqual(t[["item_id", "price_gold", "quantity"]].values.tolist(), [[1, 1.0, 2], [2, 0.5, 1]])     # 6g is over 2.5x the value, one has no buyout, one is listed twice

    def test_bargains(self):
        g = DE.gear_table(GEAR, CAN)
        now = pd.DataFrame({"item_id": [1, 1, 1, 2, 4], "price_gold": [1.0, 1.6, 1.9, 5.0, 0.01], "quantity": [2, 1, 4, 1, 9], "listings": 1, "ts": pd.Timestamp("2027-01-01")})
        t = DE.bargains(now, g, pd.Series({1: 2.0, 2: 1.0}), 0.25)
        self.assertEqual(list(t.columns), ["_id"] + DE.BARGAIN_COLUMNS)
        r = t.iloc[0]
        self.assertEqual((len(t), r["Item"], r["Pay at most (g)"], r["Listed at that price or less (units)"]), (1, "Blue Vest", 1.6, 3))
        self.assertAlmostEqual(r["Cost (g)"], 3.6)
        self.assertAlmostEqual(r["Profit (g)"], 2.4)
        self.assertTrue(pd.api.types.is_numeric_dtype(t["Profit (g)"]) and pd.api.types.is_numeric_dtype(t["Item level"]))
        for none in (None, pd.DataFrame(), now.assign(price_gold=99.0)):
            self.assertTrue(DE.bargains(none, g, pd.Series({1: 2.0}), 0.15).empty)

    def test_the_report_cannot_store_anything(self):
        with open(os.path.join(_root, "tools", "forever_disenchant_report.py"), encoding="utf-8") as f:
            src = f.read()
        for word in ("HfApi", "upload", "commit", "delete"):
            self.assertNotIn(word, src)


if __name__ == "__main__":
    unittest.main()
