import sys, os
sys.path.insert(0, os.getcwd())
import pandas as pd, numpy as np
s = sys.argv[1]; E = pd.read_pickle(s + r"\ever.pkl"); seen = set(E.item_id.astype(int)); print("items ever listed", len(seen), E.groupby("house").item_id.nunique().to_dict())
C = pd.read_pickle(s + r"\client.pkl"); T = pd.read_pickle(s + r"\review.pkl")["tables"]
it, rc, rg, tm = (T[f"tables/forever_{k}.csv.gz"] for k in ("items", "recipes", "reagents", "craft_times"))
it = it.drop_duplicates("item_id").set_index("item_id")
m = rc.merge(tm[["recipe_id", "spell_id", "makes_client"]], on="recipe_id", how="left"); m["cid"] = pd.to_numeric(m.crafted_item_id); m["sod"] = m.category.astype(str).str.upper().eq("SEASON OF DISCOVERY")
e = C["ItemEffect"].merge(C["ItemXItemEffect"][["ItemEffectID", "ItemID"]], left_on="ID", right_on="ItemEffectID"); m["teach"] = m.spell_id.map(e[e.SpellID.isin(m.spell_id.dropna())].groupby("SpellID").ItemID.apply(lambda x: sorted(set(x))))
# scrolls also by name: "Pattern: X"
cls = C["Item"].set_index("ID").ClassID; byname = {}
nm = C["ItemSparse"].set_index("ID").Display_lang.astype(str).to_dict(); nm.update({int(i): str(n) for i, n in it.name.items() if n})
for i, n in nm.items():
    if cls.get(i) == 9 and ": " in n: byname.setdefault(n.split(": ", 1)[1].strip().lower(), []).append(i)
m["scrolls"] = [sorted(set(a if isinstance(a, list) else []) | set(byname.get(str(r).strip().lower(), []))) for a, r in zip(m.teach, m.recipe)]
m["scrolls"] = [[i for i in x if cls.get(i) == 9] for x in m.scrolls]
m["has_scroll"] = m.scrolls.map(len) > 0; m["made_seen"] = m.cid.isin(seen); m["scroll_seen"] = m.scrolls.map(lambda x: any(i in seen for i in x))
m["proof"] = m.made_seen | m.scroll_seen
print(m.groupby("sod")[["has_scroll", "made_seen", "scroll_seen", "proof"]].agg("sum").assign(n=m.groupby("sod").size()))
x = E[E.item_id.isin([i for l in m[m.sod].scrolls for i in l] + m[m.sod].cid.dropna().astype(int).tolist())]; x = x.assign(name=x.item_id.map(nm)); print("SoD things listed:"); print(x.groupby(["item_id", "name"]).agg(houses=("house", "nunique"), days=("day", "nunique"), first=("day", "min"), last=("day", "max"), rows=("n", "sum")).to_string())
print("SoD with proof:"); print(m[m.sod & m.proof][["recipe", "profession", "cid", "made_seen", "scrolls", "scroll_seen"]].to_string())
g = rg.assign(i=pd.to_numeric(rg.reagent_item_id)); n = m.set_index("recipe_id"); g["sod"] = g.recipe_id.map(n.sod); g["ok"] = g.i.isin(seen)
q = g.groupby("recipe_id").ok.all(); m["reag_seen"] = m.recipe_id.map(q); print(m.groupby("sod").reag_seen.agg(["sum", "count"]))
no = m[~m.sod & ~m.proof]; print("other recipes without proof:", len(no), "| made item:", no.cid.notna().sum(), "| no item (enchants etc.)", no.cid.isna().sum()); print(no.groupby(["profession", no.cid.notna(), "has_scroll"]).size().to_string())
m.to_pickle(s + r"\rec_proof.pkl")

# by each recipe's own scroll and item, not by name
own = m.teach.map(lambda x: isinstance(x, list)); listed = m.teach.map(lambda x: isinstance(x, list) and any(i in seen for i in x)); other = set(m[~m.sod].cid.dropna())
print("own scroll:", own.groupby(m.sod).sum().to_dict(), "| own scroll listed:", listed.groupby(m.sod).sum().to_dict())
print("Season of Discovery items listed that no other recipe makes:", int((m.sod & m.made_seen & ~m.cid.isin(other)).sum()), "| same name as another recipe:", int(m[m.sod].recipe.isin(set(m[~m.sod].recipe)).sum()))
