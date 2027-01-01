"""engine/disenchant.py (v0.7.83): the published odds add up, the groups follow the client's item levels, and a missing price never becomes a value."""
import os
import sys
import unittest

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [_root, os.path.join(_root, "tools")]
from engine import disenchant as DE  # noqa: E402

ONE = {m: 1.0 for m in DE.MATERIALS}


class TestDisenchant(unittest.TestCase):
    def test_the_chances_of_every_green_group_add_up_to_one(self):
        for g in DE.GREEN:
            for c in ("Weapon", "Armor"):
                o = DE.outcome("Uncommon", c, g[0])
                n = o[g[1]] / (sum(g[2]) / 2) + o[g[3]] / (sum(g[4]) / 2) + (o.get(g[5], 0) if g[5] else 0)
                self.assertAlmostEqual(n, 1.0, places=6, msg=(g[0], c))

    def test_groups_change_where_the_client_changes_them(self):
        self.assertIn("Strange Dust", DE.outcome("UNCOMMON", "Armor", 25))
        self.assertIn("Soul Dust", DE.outcome("UNCOMMON", "Armor", 26))
        self.assertEqual(DE.outcome("Rare", "Weapon", 50), {"Large Radiant Shard": 1.0})
        self.assertEqual(DE.outcome("Epic", "Armor", 60), {"Nexus Crystal": 1.0})

    def test_what_cannot_be_disenchanted_has_no_value(self):
        for q, c, l in (("Common", "Armor", 30), ("Uncommon", "Consumable", 30), ("Uncommon", "Armor", 4), ("Epic", "Armor", 30), ("Uncommon", "Armor", float("nan"))):
            self.assertEqual(DE.outcome(q, c, l), {})
            self.assertIsNone(DE.value(q, c, l, ONE, 0.05))

    def test_value_after_the_cut_with_a_bonus_and_without_a_price(self):
        self.assertAlmostEqual(DE.value("Rare", "Armor", 40, {"Large Glowing Shard": 2.0}, 0.05), 1.9)
        self.assertAlmostEqual(DE.value("Rare", "Armor", 40, {"Large Glowing Shard": 2.0}, 0.05, 0.1), 2.09)
        self.assertIsNone(DE.value("Rare", "Armor", 40, {}, 0.05))
        self.assertIsNone(DE.value("Rare", "Armor", 40, {"Large Glowing Shard": float("nan")}, 0.05))

    def test_the_report_cannot_store_anything(self):
        for p in ("tools/forever_disenchant_report.py", "engine/disenchant.py"):
            with open(os.path.join(_root, p), encoding="utf-8") as f:
                src = f.read()
            for word in ("HfApi", "upload", "commit", "delete"):
                self.assertNotIn(word, src, p)


if __name__ == "__main__":
    unittest.main()
