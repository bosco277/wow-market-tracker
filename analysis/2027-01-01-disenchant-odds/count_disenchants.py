"""Counts the disenchants the add-on Blackthornes Tradeskills has logged, and sets them next to the odds in disenchant.py.

    python count_disenchants.py "<WoW>/_forever_/WTF/Account/<account>/SavedVariables/Blackthornes_TS.lua"

Reads the file as text (nothing in it is run) and prints totals per item level group only: no account, character or item owner.
Group names are the add-on's: 2 = green, 3 = blue, 4 = epic; then armor / weapon / any; then the top item level.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import disenchant as DE  # noqa: E402

ITEMS = {10940: "Strange Dust", 11083: "Soul Dust", 11137: "Vision Dust", 11176: "Dream Dust", 16204: "Illusion Dust", 10938: "Lesser Magic Essence", 10939: "Greater Magic Essence",
         10998: "Lesser Astral Essence", 11082: "Greater Astral Essence", 11134: "Lesser Mystic Essence", 11135: "Greater Mystic Essence", 11174: "Lesser Nether Essence",
         11175: "Greater Nether Essence", 16202: "Lesser Eternal Essence", 16203: "Greater Eternal Essence", 10978: "Small Glimmering Shard", 11084: "Large Glimmering Shard",
         11138: "Small Glowing Shard", 11139: "Large Glowing Shard", 11177: "Small Radiant Shard", 11178: "Large Radiant Shard", 14343: "Small Brilliant Shard",
         14344: "Large Brilliant Shard", 20725: "Nexus Crystal"}
TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[A-Za-z_]\w*|[{}\[\]=,;]')


def table(text, name):
    """One named table of the saved file as nested dicts."""
    at = re.search(r'\["' + name + r'"\]\s*=\s*(?=\{)', text)
    if not at:
        return {}
    it = (m.group() for m in TOKEN.finditer(text, at.end()))

    def value(t):
        if t != "{":
            return t[1:-1] if t[0] == '"' else float(t) if re.match(r"-?\d", t) else t
        out, n, t = {}, 1, next(it)
        while t != "}":
            if t == "[":
                key = value(next(it)); next(it); next(it); out[key] = value(next(it))
            elif t not in ",;":
                out[n] = value(t); n += 1
            t = next(it)
        return out
    return value(next(it))


def main(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    for name, salvager in (("disenchantLog", False), ("salvagerLog", True)):
        bands = table(text, name).get("bands", {})
        print(f"### {'with an Arcane Salvager' if salvager else 'without'}: {sum(b['casts'] for b in bands.values()):,.0f} disenchants")
        for key, b in sorted(bands.items(), key=lambda q: -q[1]["casts"]):
            q, kind, top = str(key).split(":")
            level, n = 60 if top == "top" else int(top), b["casts"]
            want = DE.outcome({"2": "Uncommon", "3": "Rare", "4": "Epic"}[q], "Weapon" if kind == "weapon" else "Armor", level, salvager)
            got = {ITEMS.get(int(m), int(m)): g for m, g in b["got"].items()}
            print(f"{key:<14} {n:>4.0f} | " + "; ".join(f"{m}: {got[m]['times'] / n:.0%} of the time, {got[m]['min']:.0f}-{got[m]['max']:.0f}, {got[m]['total'] / n:.2f} each time (app {want.get(m, 0):.2f})"
                                                        for m in sorted(got, key=lambda m: -got[m]["times"])))


if __name__ == "__main__":
    main(sys.argv[1])
