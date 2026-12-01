"""Craft times and cooldowns for WoW Forever's recipes, from Forever's own game client tables (v0.7.66).

wago.tools publishes the client's data tables (DB2) per client build as CSV: https://wago.tools/db2/<Table>/csv?build=<version>. Forever's client is the 1.60.x build
line (filed there under a product name that does not say "Forever"; the build number is what identifies it). Five tables are used:
  SpellEffect     which spell creates which item (Effect 24 = create item; EffectItemType = the item; EffectBasePoints = how many)
  SpellReagents   each spell's reagents and amounts (tells apart two spells that make the same item)
  SpellName       spell names (a last tie-breaker, and the report)
  SpellMisc       each spell's CastingTimeIndex
  SpellCastTimes  the cast time behind that index, in milliseconds (Base)
  SpellCooldowns  RecoveryTime / CategoryRecoveryTime in milliseconds (transmutes, Mooncloth, Arcanite ...)

A recipe (from Forever's static data: tables/forever_recipes.csv.gz, tables/forever_reagents.csv.gz) is matched to the spell that creates its item:
  'recipe id'   the recipe id is itself one of those spells
  'only spell'  exactly one spell creates the item
  'reagents'    several do; exactly one has the recipe's reagents and amounts
  'name'        still several; exactly one has the recipe's name
Anything else is left unmatched and listed, never guessed. Column names differ a little between exports (Reagent[0] / Reagent_0), so they are found loosely.
"""
import io
import re
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

CREATE_ITEM = 24
BUILD_LINE = "1.60."            # Forever's client builds
TABLES = ("SpellEffect", "SpellReagents", "SpellName", "SpellMisc", "SpellCastTimes", "SpellCooldowns")
KEY = "tables/forever_craft_times.csv.gz"
META_KEY = "tables/forever_craft_times_meta.json"
COLUMNS = ["recipe_id", "recipe", "profession", "spell_id", "match", "cast_s", "cooldown_s", "makes_client", "build"]
BUILD_RE = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")


def db2_url(table: str, build: str) -> str:
    return f"https://wago.tools/db2/{table}/csv?build={build}"


def version_key(v: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def find_builds(obj, line: str = BUILD_LINE) -> Dict[str, List[str]]:
    """{product: [versions]} for every build of `line` named anywhere in the builds list (any JSON shape: the walk keeps the nearest dict key as the product)."""
    out: Dict[str, List[str]] = {}

    def walk(o, product):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, k if isinstance(v, (list, dict)) and not str(k).lower() in ("version", "build", "name") else product)
        elif isinstance(o, list):
            for v in o:
                walk(v, product)
        elif isinstance(o, str):
            for m in BUILD_RE.findall(o):
                if m.startswith(line):
                    out.setdefault(product or "?", [])
                    if m not in out[product or "?"]:
                        out[product or "?"].append(m)
    walk(obj, None)
    return {p: sorted(v, key=version_key) for p, v in out.items()}


FOREVER_PRODUCT = "wowf"       # wago.tools' product for the live Forever client (v0.7.67: first run listed it beside two beta products of the same build line)


def newest_build(found: Dict[str, List[str]]) -> Optional[str]:
    """The newest build of the live Forever product when it is listed (a beta build is never picked over it), else the newest of the line anywhere."""
    if found.get(FOREVER_PRODUCT):
        return max(found[FOREVER_PRODUCT], key=version_key)
    allv = [v for vs in found.values() for v in vs]
    return max(allv, key=version_key) if allv else None


def read_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data), low_memory=False)


def _norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def col(df: pd.DataFrame, *names: str) -> Optional[str]:
    """The first column whose loose name (lower case, letters and digits only) equals one of `names`' loose names."""
    look = {_norm(c): c for c in df.columns}
    for n in names:
        if _norm(n) in look:
            return look[_norm(n)]
    return None


def _need(df: pd.DataFrame, table: str, *names: str) -> str:
    c = col(df, *names)
    if c is None:
        raise ValueError(f"{table}: no column {names[0]} (columns: {', '.join(map(str, df.columns[:30]))})")
    return c


def creators(effect: pd.DataFrame) -> pd.DataFrame:
    """spell_id, item_id, count: every create-item effect."""
    e = effect
    ce, ci, cs = _need(e, "SpellEffect", "Effect"), _need(e, "SpellEffect", "EffectItemType"), _need(e, "SpellEffect", "SpellID")
    cb = col(e, "EffectBasePoints")
    x = e[pd.to_numeric(e[ce], errors="coerce") == CREATE_ITEM]
    out = pd.DataFrame({"spell_id": pd.to_numeric(x[cs], errors="coerce"), "item_id": pd.to_numeric(x[ci], errors="coerce"),
                        "count": pd.to_numeric(x[cb], errors="coerce") if cb else np.nan}).dropna(subset=["spell_id", "item_id"])
    out = out[out["item_id"] > 0]
    out["spell_id"] = out["spell_id"].astype(int)
    out["item_id"] = out["item_id"].astype(int)
    return out.drop_duplicates(["spell_id", "item_id"]).reset_index(drop=True)


def spell_reagents(sr: pd.DataFrame) -> Dict[int, frozenset]:
    """{spell id: frozenset of (item id, amount)} from SpellReagents (Reagent0..7 with ReagentCount0..7)."""
    cs = _need(sr, "SpellReagents", "SpellID")
    sid = pd.to_numeric(sr[cs], errors="coerce")
    parts = []
    for i in range(8):
        a = col(sr, f"Reagent{i}", f"Reagent[{i}]", f"Reagent_{i}")
        b = col(sr, f"ReagentCount{i}", f"ReagentCount[{i}]", f"ReagentCount_{i}")
        if a:
            parts.append(pd.DataFrame({"s": sid, "i": pd.to_numeric(sr[a], errors="coerce"),
                                       "n": pd.to_numeric(sr[b], errors="coerce") if b else 1.0}))
    if not parts:
        return {}
    long = pd.concat(parts, ignore_index=True)
    long = long[long["s"].notna() & (long["i"] > 0)]
    long["n"] = long["n"].fillna(1.0)
    return {int(k): frozenset((int(i), int(n)) for i, n in zip(g["i"], g["n"])) for k, g in long.groupby("s")}


def spell_names(sn: pd.DataFrame) -> Dict[int, str]:
    ci, cn = _need(sn, "SpellName", "ID"), _need(sn, "SpellName", "Name_lang", "Name")
    ids = pd.to_numeric(sn[ci], errors="coerce")
    return {int(i): str(n) for i, n in zip(ids, sn[cn].fillna("")) if pd.notna(i)}


def cast_ms(misc: pd.DataFrame, casts: pd.DataFrame) -> Dict[int, float]:
    """{spell id: cast time in ms} through SpellMisc.CastingTimeIndex -> SpellCastTimes.Base (no index or 0 -> 0 ms, an instant craft)."""
    ms, mi = _need(misc, "SpellMisc", "SpellID"), _need(misc, "SpellMisc", "CastingTimeIndex", "CastingTimesID")
    ci, cb = _need(casts, "SpellCastTimes", "ID"), _need(casts, "SpellCastTimes", "Base", "CastTime")
    base = dict(zip(pd.to_numeric(casts[ci], errors="coerce"), pd.to_numeric(casts[cb], errors="coerce")))
    m = misc.assign(_s=pd.to_numeric(misc[ms], errors="coerce"), _i=pd.to_numeric(misc[mi], errors="coerce")).dropna(subset=["_s"]).drop_duplicates("_s")
    return {int(s): float(base.get(i, 0.0) or 0.0) if pd.notna(i) else 0.0 for s, i in zip(m["_s"], m["_i"])}


def cooldown_ms(cd: pd.DataFrame) -> Dict[int, float]:
    """{spell id: the longer of RecoveryTime and CategoryRecoveryTime, ms}; only spells with a cooldown."""
    cs = _need(cd, "SpellCooldowns", "SpellID")
    r, c = col(cd, "RecoveryTime"), col(cd, "CategoryRecoveryTime")
    v = pd.concat([pd.to_numeric(cd[x], errors="coerce") for x in (r, c) if x], axis=1).max(axis=1) if (r or c) else pd.Series(0.0, index=cd.index)
    s = pd.to_numeric(cd[cs], errors="coerce")
    out: Dict[int, float] = {}
    for sid, ms in zip(s, v):
        if pd.notna(sid) and pd.notna(ms) and ms > 0:
            out[int(sid)] = max(out.get(int(sid), 0.0), float(ms))
    return out


def match_recipes(recipes: pd.DataFrame, reagents: pd.DataFrame, made: pd.DataFrame, sreg: Dict[int, frozenset], names: Dict[int, str]) -> pd.DataFrame:
    """recipe_id, spell_id (blank when unmatched), match (method, or why it failed)."""
    by_item: Dict[int, List[int]] = {}
    for s, i in zip(made["spell_id"], made["item_id"]):
        by_item.setdefault(int(i), []).append(int(s))
    rreg: Dict[int, frozenset] = {}
    for rid, g in reagents.groupby("recipe_id"):
        q = pd.to_numeric(g["quantity"], errors="coerce")
        rreg[int(rid)] = frozenset((int(i), int(n)) for i, n in zip(pd.to_numeric(g["reagent_item_id"], errors="coerce"), q) if pd.notna(i) and pd.notna(n))
    rows = []
    for r in recipes.itertuples(index=False):
        rid = int(r.recipe_id)
        item = int(r.crafted_item_id) if pd.notna(r.crafted_item_id) else None
        name = str(r.recipe or "").strip().lower()
        cands = sorted(set(by_item.get(item, []))) if item is not None else []
        sid, how = None, ""
        if rid in cands:
            sid, how = rid, "recipe id"
        elif len(cands) == 1:
            sid, how = cands[0], "only spell"
        else:
            pool = cands                     # a same-named spell that makes some other item is never taken
            same = [s for s in pool if sreg.get(s) == rreg.get(rid)] if rreg.get(rid) else []
            if len(same) == 1:
                sid, how = same[0], "reagents"
            else:
                named = [s for s in (same or pool) if names.get(s, "").strip().lower() == name]
                if len(named) == 1:
                    sid, how = named[0], "name"
                else:
                    how = f"unmatched: {len(cands)} spells make the item" if cands else "unmatched: no spell makes the item"
        rows.append({"recipe_id": rid, "spell_id": sid, "match": how})
    out = pd.DataFrame(rows, columns=["recipe_id", "spell_id", "match"])
    out["spell_id"] = out["spell_id"].astype("Int64")
    return out


def craft_times(recipes: pd.DataFrame, reagents: pd.DataFrame, tables: Dict[str, pd.DataFrame], build: str) -> pd.DataFrame:
    """The stored table (COLUMNS): one row per recipe that makes an item, with its spell, cast seconds and cooldown seconds (blank when unmatched)."""
    r = recipes.copy()
    r["recipe_id"] = pd.to_numeric(r["recipe_id"], errors="coerce")
    r["crafted_item_id"] = pd.to_numeric(r.get("crafted_item_id"), errors="coerce")
    r = r.dropna(subset=["recipe_id", "crafted_item_id"])
    r["recipe_id"] = r["recipe_id"].astype(int)
    for c in ("recipe", "profession"):
        r[c] = r[c].fillna("").astype(str) if c in r.columns else ""
    g = reagents.copy()
    g["recipe_id"] = pd.to_numeric(g["recipe_id"], errors="coerce")
    g = g.dropna(subset=["recipe_id"])
    made = creators(tables["SpellEffect"])
    m = match_recipes(r, g, made, spell_reagents(tables["SpellReagents"]), spell_names(tables["SpellName"]))
    casts = cast_ms(tables["SpellMisc"], tables["SpellCastTimes"])
    cds = cooldown_ms(tables["SpellCooldowns"])
    cnt = {(int(s), int(i)): c for s, i, c in zip(made["spell_id"], made["item_id"], made["count"])}
    out = r[["recipe_id", "recipe", "profession", "crafted_item_id"]].merge(m, on="recipe_id", how="left")
    sid = out["spell_id"]
    out["cast_s"] = [casts.get(int(s), np.nan) / 1000.0 if pd.notna(s) else np.nan for s in sid]
    out["cooldown_s"] = [cds.get(int(s), 0.0) / 1000.0 if pd.notna(s) else np.nan for s in sid]
    out["makes_client"] = [cnt.get((int(s), int(i)), np.nan) if pd.notna(s) else np.nan for s, i in zip(sid, out["crafted_item_id"])]
    out["build"] = build
    return out[COLUMNS].sort_values(["profession", "recipe"]).reset_index(drop=True)


def report(t: pd.DataFrame, recipes: pd.DataFrame, sizes: Dict[str, int], build: str, found: Dict[str, List[str]], samples: Iterable[str] = ()) -> List[str]:
    """The report lines: builds found, the build used, the tables read, how recipes matched (overall and per profession), cooldowns, a sample, and a check of how
    many items each spell makes against the recipe data."""
    out = []
    if found:
        for p, vs in found.items():
            out.append(f"  builds of the {BUILD_LINE}x line listed under '{p}': {len(vs)} (newest {vs[-1]})")
    out.append(f"Build used: {build}")
    out.append("Tables read: " + ", ".join(f"{k} {v:,} rows" for k, v in sizes.items()))
    n = len(t)
    ok = t["spell_id"].notna()
    out.append(f"Recipes that make an item: {n:,}; matched to a spell: {int(ok.sum()):,} ({ok.mean():.0%})" if n else "No recipes to match.")
    if n:
        out.append("  how: " + ", ".join(f"{k} {v:,}" for k, v in t["match"].value_counts().items()))
        out.append("")
        out.append(f"  {'profession':<20} {'recipes':>7} {'matched':>7} {'median cast':>11} {'instant':>7} {'cooldown':>8}")
        for p, g in t.groupby("profession"):
            k = g["spell_id"].notna()
            med = g.loc[k, "cast_s"].median()
            out.append(f"  {p[:20]:<20} {len(g):>7,} {int(k.sum()):>7,} {('%.1f s' % med) if pd.notna(med) else '-':>11} "
                       f"{int((g.loc[k, 'cast_s'] == 0).sum()):>7,} {int((g['cooldown_s'] > 0).sum()):>8,}")
        q = pd.to_numeric(recipes.set_index("recipe_id").reindex(t["recipe_id"])[["crafted_qty_min", "crafted_qty_max"]].mean(axis=1), errors="coerce").to_numpy() \
            if {"crafted_qty_min", "crafted_qty_max"} <= set(recipes.columns) else np.full(n, np.nan)
        mc = t["makes_client"].to_numpy(dtype="float64")
        both = np.isfinite(q) & np.isfinite(mc)
        if both.any():
            same = np.isclose(mc[both], q[both])
            plus1 = np.isclose(mc[both] + 1, q[both])
            out.append("")
            out.append(f"Check, how many items one craft makes: client = recipe data on {same.mean():.0%} of {int(both.sum()):,} matched recipes"
                       + (f" (client + 1 = recipe data on {plus1.mean():.0%}: the client may count from zero)" if plus1.mean() > same.mean() else ""))
        cd = t[t["cooldown_s"] > 0].sort_values("cooldown_s", ascending=False)
        if len(cd):
            out.append("")
            out.append(f"Recipes with a cooldown ({len(cd):,}), longest first:")
            for r in cd.head(15).itertuples():
                out.append(f"  {r.recipe[:40]:<40} {r.profession[:16]:<16} cast {r.cast_s:.1f} s, cooldown {fmt_dur(r.cooldown_s)}")
        want = [s.lower() for s in samples]
        pick = t[t["recipe"].str.lower().isin(want)] if want else t.head(0)
        if len(pick):
            out.append("")
            out.append("Sample:")
            for r in pick.itertuples():
                out.append(f"  {r.recipe[:40]:<40} {r.profession[:16]:<16} " + (f"cast {r.cast_s:.1f} s  ({r.match})" if pd.notna(r.spell_id) else r.match))
        un = t[~ok]
        if len(un):
            out.append("")
            out.append(f"Unmatched ({len(un):,}), first 20:")
            for r in un.head(20).itertuples():
                out.append(f"  {r.recipe[:40]:<40} {r.profession[:16]:<16} {r.match}")
    return out


def fmt_dur(s: float) -> str:
    if s >= 86400:
        return f"{s / 86400:g} d"
    if s >= 3600:
        return f"{s / 3600:g} h"
    if s >= 60:
        return f"{s / 60:g} min"
    return f"{s:g} s"
