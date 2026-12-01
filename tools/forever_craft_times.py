"""Forever craft times: how long each WoW Forever recipe takes to cast, and its cooldown, from Forever's own game client tables (v0.7.66).

    python tools/forever_craft_times.py                          # report only: newest Forever client build on wago.tools
    python tools/forever_craft_times.py --build 1.60.1.71139     # a given build
    python tools/forever_craft_times.py --save                   # store tables/forever_craft_times.csv.gz (+ a small meta file)

Reads the recipe tables already in the Forever dataset (tables/forever_recipes.csv.gz, tables/forever_reagents.csv.gz, from Forever's static data), downloads six
client tables for one Forever build from wago.tools (SpellEffect, SpellReagents, SpellName, SpellMisc, SpellCastTimes, SpellCooldowns; public CSV, no login),
and matches every recipe that makes an item to the spell that creates it (logic and rules: engine/forevercraft.py). Only Forever builds (the 1.60.x line) are
used: if none is listed and no --build is given, the job stops and says so; it never falls back to Classic Era data.
The report lists the builds found, how many recipes matched and how, per profession (median cast, instant crafts, cooldowns), a check of how many items one
craft makes against the recipe data, the recipes with cooldowns, a sample and the unmatched ones. Needs HF_TOKEN (read; write only with --save). Nothing in the
report names an account or a character. Nothing is deleted.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine import forever as FV  # noqa: E402
from engine import forevercraft as FC  # noqa: E402
from engine import forevertables as T  # noqa: E402
from engine.loader import HFStore  # noqa: E402
import forever_tables as FT  # noqa: E402

BUILDS_URL = "https://wago.tools/api/builds"
SAMPLES = ("Smelt Copper", "Smelt Tin", "Smelt Bronze", "Coarse Blasting Powder", "Crafted Heavy Shot", "Aquadynamic Fish Attractor", "Transmute: Arcanite",
           "Mooncloth", "Bolt of Silk Cloth", "Heavy Leather")
USER_AGENT = "wow-market-tracker craft-times job (GitHub Actions; one download per table)"


def http_get(url: str, tries: int = 3, sleep=time.sleep) -> bytes:
    """GET with a few retries on network trouble or a 5xx / 429 answer; any other refusal is raised at once."""
    import requests
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=180)
            if r.status_code == 200:
                return r.content
            last = RuntimeError(f"HTTP {r.status_code} from {url.split('?')[0]}")
            if r.status_code < 500 and r.status_code != 429:
                raise last
        except RuntimeError:
            raise
        except Exception as e:      # network trouble
            last = e
        sleep(10 * 2 ** i)
    raise last


def run(args, store, get=http_get, commit=FT.hf_commit, now=None, sleep=time.sleep) -> dict:
    """{text, code, files}: the report, the exit code, and the files that were (or would be) stored."""
    now = now or datetime.now(timezone.utc)
    lines = ["### forever craft times", f"run at {now:%Y-%m-%d %H:%M} UTC; " + ("SAVE" if args.save else "report only (nothing stored)")]
    recipes = T.from_csv_gz(FT.read_key(store, T.KEYS["recipes"]), "recipes")
    reagents = T.from_csv_gz(FT.read_key(store, T.KEYS["reagents"]), "reagents")
    if recipes.empty:
        lines.append("No recipe table in the dataset (run 'Forever tables' first). Nothing to match.")
        return dict(text="\n".join(lines), code=1, files={})
    meta = {}
    try:
        meta = json.loads(FT.read_key(store, T.KEYS["meta"]) or b"{}")
        if meta.get("version"):
            lines.append(f"Forever static-data version of the recipe tables: {meta['version']}")
    except Exception:
        pass

    found = {}
    build = (args.build or "").strip()
    try:
        found = FC.find_builds(json.loads(get(BUILDS_URL)))
    except Exception as e:
        lines.append(f"Could not read the builds list from wago.tools ({FV.scrub(e)}).")
    if not build:
        build = FC.newest_build(found) or ""
    elif not build.startswith(FC.BUILD_LINE):
        lines.append(f"Build {build} is not a Forever build (Forever's client builds start with {FC.BUILD_LINE}). Stopping: no Classic Era data is used.")
        return dict(text="\n".join(lines), code=1, files={})
    if not build:
        lines.append(f"No Forever client build ({FC.BUILD_LINE}x) found on wago.tools. Stopping: no Classic Era data is used. "
                     "If you know a Forever build number, run again with it in the 'build' box.")
        return dict(text="\n".join(lines), code=1, files={})

    tables, sizes = {}, {}
    for name in FC.TABLES:
        try:
            df = FC.read_csv(get(FC.db2_url(name, build)))
        except Exception as e:
            lines.append(f"Could not download {name} for build {build}: {FV.scrub(e)}. Stopping; nothing stored.")
            return dict(text="\n".join(lines), code=1, files={})
        tables[name], sizes[name] = df, len(df)
        sleep(1.0)
    try:
        t = FC.craft_times(recipes, reagents, tables, build)
    except ValueError as e:
        lines.append(f"The client tables are not in the expected shape: {e}. Stopping; nothing stored.")
        return dict(text="\n".join(lines), code=1, files={})
    lines += FC.report(t, recipes, sizes, build, found, SAMPLES)

    files = {FC.KEY: T.to_csv_gz(t),
             FC.META_KEY: json.dumps({"build": build, "made": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "recipes": int(len(t)),
                                      "matched": int(t["spell_id"].notna().sum()), "static_version": meta.get("version")},
                                     indent=1).encode()}
    if args.save:
        if t["spell_id"].notna().sum() == 0:
            lines.append("")
            lines.append("No recipe matched a spell: nothing stored.")
            return dict(text="\n".join(lines), code=1, files={})
        commit(files, f"Forever craft times from client build {build} ({int(t['spell_id'].notna().sum())} of {len(t)} recipes matched)")
        lines.append("")
        lines.append(f"Saved {FC.KEY} and {FC.META_KEY} in one commit.")
    else:
        lines.append("")
        lines.append("Report only: run again with save = yes to store the table.")
    return dict(text="\n".join(lines), code=0, files=files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", default="", help="a Forever client build (1.60.x.y); blank = the newest listed on wago.tools")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--out", default="out")
    args = ap.parse_args(argv)
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        print("forever_craft_times needs HF_TOKEN.")
        return 1
    try:
        r = run(args, FV.RetryStore(HFStore(FV.hf_repo(), tok)))
    except Exception as e:
        print(f"forever_craft_times failed: {FV.scrub(e)}")
        return 1
    print(r["text"])
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "forever_craft_times.txt"), "w", encoding="utf-8") as f:
        f.write(r["text"] + "\n")
    return r["code"]


if __name__ == "__main__":
    sys.exit(main())
