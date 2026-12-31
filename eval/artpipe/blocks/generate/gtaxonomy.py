"""Style and subject taxonomy for the generate bench, derived from data.

Source: the local Civitai survey (`data/artpipe/civitai/survey_images.jsonl`: one row per top-reacted public image, with its prompt and
reaction total). Each prompt is matched against a keyword lexicon per group. A prompt can fall in several groups, so shares are of
matched prompts, not of images. Reaction weight is the image's total reactions (the survey keeps only the total; the like+heart+0.5
laugh+0.5 cry weighting needs per-type counts, which only the small reaction corpus has).
Groups the survey cannot see well (game-asset needs such as icons, UI, effects, tiles) keep a floor so they are still benched.

`python gtaxonomy.py` rewrites `taxonomy.json` next to this file: group lists, source counts and brief budgets. The file holds counts
only (no prompts, no images), so other blocks may reuse it.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "taxonomy.json"

# group -> regex of lower-case prompt words. Lexicons are generic art vocabulary, no names.
STYLE_LEX = {
    "photoreal": r"photo(?!shop)|photograph|photorealis|realistic|35mm|dslr|film grain|hyperreal|raw photo",
    "dark_moody": r"\bdark\b|moody|low[- ]key|chiaroscuro|\bnoir\b|gloomy|dim light|horror|gothic|ominous|shadowy|night",
    "painterly": r"digital painting|concept art|painterly|brush ?strokes?|matte painting|artstation|\bpainting\b",
    "oil_painting": r"oil paint|oil on canvas|impasto|renaissance|baroque|canvas",
    "watercolor": r"water ?colou?r|gouache|\bwash\b|aquarelle",
    "ink_wash": r"ink wash|sumi|ukiyo|woodblock|calligraphy|ink draw|ink paint|brush pen|chinese painting|hokusai",
    "pencil_sketch": r"pencil|graphite|charcoal|sketch|cross-?hatch|pen and ink",
    "line_art": r"line ?art|lineart|outline|monochrome|coloring page|colouring page|inked",
    "comic_manga": r"comic|manga|halftone|graphic novel|speech bubble|\bpanel|screentone",
    "cel_anime": r"\banime\b|cel[- ]shad|screencap|2d\b|masterpiece, best quality|1girl|1boy",
    "semi_real": r"semi[- ]?real|2\.5d|realistic anime|stylized realis|stylised realis",
    "chibi_cute": r"chibi|kawaii|super[- ]deformed|\bcute\b|adorable|mascot",
    "flat_vector": r"vector|flat (design|colou?r|illustration)|minimalis|geometric shapes|infographic|svg",
    "toon_3d": r"3d render|3d model|pixar|octane|blender|\bcgi\b|unreal engine|cartoon 3d|toon shad|\b3d\b",
    "iso_lowpoly": r"isometric|low[- ]poly|voxel|polygon|minecraft|diorama",
    "pixel_art": r"pixel|16[- ]bit|8[- ]bit|\bsprite|retro game|dot art",
    "stained_glass": r"stained glass|mosaic|leadlight|tiffany",
    "craft_clay": r"papercraft|paper cut|paper art|origami|clay|plasticine|claymation|felt\b|knitted|crochet|embroider|quilt",
    "retro_vaporwave": r"vaporwave|synthwave|retrowave|retro|\b80s\b|\b90s\b|neon|vhs|lo-?fi|cyberpunk|y2k",
    "surreal_abstract": r"surreal|abstract|psychedelic|fractal|dreamlike|double exposure|glitch|kaleidoscop|cosmic|ethereal",
    # round 2: groups the gap corpus showed missing (`output/blocks/gaps/REPORT.md`, taxonomy compared with the corpus)
    "typography_poster": r"typograph|lettering|\bposter\b|title text|logo design|\bfont\b|calligraph|graphic design|headline|book cover|album cover|movie poster",
    "pop_graphic": r"tattoo|flash sheet|graffiti|linocut|woodcut|engrav|screen ?print|risograph|\bsticker|pop art|street art|stencil|lowbrow",
}
SUBJECT_LEX = {
    "human": r"1girl|1boy|\bgirl\b|\bboy\b|\bwoman\b|\bman\b|portrait|\bpeople\b|person|lady|princess|warrior|knight|maid|\bmodel\b|\bface\b",
    "humanoid": r"\belf\b|\belves\b|robot|android|cyborg|\bdemon\b|angel|vampire|catgirl|fox ?girl|anthro|furry|orc|\bmech\b|mecha|witch|ghost|golem",
    "animal": r"\bcat\b|\bdog\b|\bfox\b|\bwolf\b|\bbird\b|horse|rabbit|\bbear\b|animal|\bowl\b|tiger|\bdeer\b|\bfish\b|kitten|puppy|\blion\b",
    "creature": r"dragon|monster|creature|beast|\bgolem\b|slime|kraken|phoenix|chimera|tentacle|alien|demon lord|dinosaur|spirit",
    "vehicle": r"\bcar\b|motorcycle|\bbike\b|spaceship|airship|starship|\bship\b|\bboat\b|\btrain\b|aircraft|\btank\b|vehicle|\btruck\b|helicopter|\bplane\b",
    "building": r"building|castle|\bhouse\b|\btower\b|temple|\bcity\b|cityscape|skyscraper|architecture|cathedral|\bcabin\b|village|ruins|\bstreet\b",
    "prop": r"\bsword\b|\bshield\b|weapon|\bstaff\b|\bbook\b|\bbottle\b|potion|\bchest\b|\blamp\b|jewel|crown|\bring\b|\bkey\b|furniture|\bchair\b|\bcup\b|\bhat\b|\bbag\b",
    "food": r"\bfood\b|cake|\bfruit\b|burger|pizza|\bsushi\b|\bcoffee\b|\btea\b|dessert|ice cream|bread|noodle|cookie|\bmeal\b|sandwich|chocolate",
    "plant": r"\bflower|\btree\b|\bplant\b|\bleaf\b|\bleaves\b|\brose\b|mushroom|\bvine\b|\bcactus\b|blossom|bouquet|\bgarden\b|\bmoss\b",
    "icon_ui": r"\bicon\b|\blogo\b|\bbadge\b|\bemblem\b|\bsticker\b|\bbutton\b|\binterface\b|\bhud\b|\bui\b|\bwidget\b|\bavatar\b|\bemoji\b",
    "vfx": r"explosion|fire\b|flame|lightning|magic (circle|spell|effect)|\bsmoke\b|\bspark|\bparticle|\baura\b|splash|energy|\bglow",
    "environment": r"landscape|scenery|\bforest\b|mountain|\bocean\b|\bbeach\b|\bsky\b|\bdesert\b|\bfield\b|\briver\b|\blake\b|\bcave\b|waterfall|sunset|outdoors|\bsnow\b|valley",
    "multi_character": r"2girls|2boys|3girls|multiple (girls|boys|people)|\bcouple\b|\bgroup\b|\bcrowd\b|\bteam\b|\bduo\b|\bfamily\b|\bfriends\b|\bpair of\b|\btwo (girls|women|men|people|characters)",
    "text_graphic": r"\btext\b|lettering|typograph|\bword\b|\bquote\b|\bsign\b|signage|\btitle\b|caption|\bletters\b|\bbanner\b|slogan",
    "pattern_symbol": r"pattern|seamless|mandala|ornament|symbol|\brune|glyph|sigil|geometric|emblem|\bcrest\b|tessellat|sacred geometry|celtic|\bknot\b",
    "portrait": r"portrait|headshot|close[- ]up|\bbust\b|head and shoulders|upper body|selfie|\bface\b",
    "sheet": r"character sheet|sprite ?sheet|tile ?set|turnaround|model sheet|icon set|asset (pack|sheet)|concept sheet|reference sheet|collection of|\bset of\b",
    "perspective": r"fisheye|wide[- ]angle|from (above|below)|low angle|high angle|bird'?s[- ]eye|worm'?s[- ]eye|dutch angle|foreshorten|extreme perspective|vanishing point|tilt[- ]shift|dynamic angle",
}
# Game-asset needs (sprites, tiles, icons, UI, effects, props, creatures, vehicles, architecture) the survey under-counts. A group
# below its floor share is lifted to it, so the bench still runs it with enough briefs.
BASE = 8  # briefs per group at least, in each split (round 1 had 3 to 8)
STYLE_FLOOR = 0.035
SUBJECT_FLOOR = 0.05
GAME_NEEDS = {"pop_graphic": "stickers, decals", "typography_poster": "title screens, posters", "pixel_art": "sprites, tiles", "flat_vector": "icons, UI", "iso_lowpoly": "tiles, props", "toon_3d": "props, characters",
              "craft_clay": "props"}
GAME_SUBJECTS = {"sheet": "sprite sheets, tilesets", "text_graphic": "title and sign art", "pattern_symbol": "decals, emblems",
                 "portrait": "dialogue portraits", "icon_ui": "icons, UI", "vfx": "effects", "prop": "props", "creature": "creatures", "vehicle": "vehicles",
                 "building": "architecture", "human": "sprites", "humanoid": "sprites"}


# Gap clusters of the gap corpus (1,895 liked images; `output/blocks/gaps/REPORT.md`): cluster id -> (popularity share, bench blind spot).
# The bench carries each as named briefs (`gbriefs.CLUSTER_NOUNS`) and reports it as a cluster.
GAP_CLUSTERS = {
    "painterly_portrait": {"corpus_clusters": "c34 c8 c1 c36", "popularity": 0.114, "styles": ["painterly", "oil_painting", "semi_real"], "subjects": ["portrait"]},
    "dark_fantasy": {"corpus_clusters": "c19 c22 c40", "popularity": 0.100, "styles": ["dark_moody"], "subjects": ["creature", "humanoid", "human"]},
    "east_asian_ink": {"corpus_clusters": "c46", "popularity": 0.037, "styles": ["ink_wash"], "subjects": ["animal", "plant", "building", "environment"]},
    "game_sheet": {"corpus_clusters": "c33 c4 c47 c23", "popularity": 0.034, "styles": ["pixel_art", "flat_vector", "cel_anime", "iso_lowpoly"], "subjects": ["sheet", "icon_ui"]},
    "mecha_cyborg": {"corpus_clusters": "c41", "popularity": 0.039, "styles": ["semi_real", "toon_3d", "photoreal", "painterly"], "subjects": ["humanoid"]},
    "typography": {"corpus_clusters": "c25 c24 c7", "popularity": 0.056, "styles": ["typography_poster"], "subjects": ["text_graphic"]},
}


# The gap corpus (1,895 liked images, `data/artpipe/civitai/gap_corpus/corpus.jsonl`) labels each image with a style and a subject (capped
# per label at collection, so its top shares are flatter than the survey's). Its labels map onto the bench groups as below; a group
# without a label there (semi_real, vfx, icon_ui, multi_character, perspective, sheet) keeps its survey share. `person` counts half to
# `human` and half to `portrait`.
CORPUS_STYLE = {"cel_anime": "cel_anime", "cinematic_dark": "dark_moody", "surreal_abstract": "surreal_abstract", "photoreal": "photoreal",
                "concept_painterly": "painterly", "retro_vaporwave": "retro_vaporwave", "oil_painting": "oil_painting", "chibi_cute": "chibi_cute",
                "manga_comic": "comic_manga", "pencil_sketch": "pencil_sketch", "flat_vector": "flat_vector", "typography_poster": "typography_poster",
                "toon_3d": "toon_3d", "watercolor": "watercolor", "pixel_art": "pixel_art", "craft_material": "craft_clay", "ink_wash": "ink_wash",
                "iso_lowpoly": "iso_lowpoly", "line_art": "line_art", "pop_graphic": "pop_graphic", "stained_glass": "stained_glass"}
CORPUS_SUBJECT = {"landscape_nature": "environment", "animal": "animal", "building_interior": "building", "object_prop": "prop", "person": "human",
                  "humanoid_role": "humanoid", "pattern_symbol": "pattern_symbol", "creature": "creature", "plant_flower": "plant",
                  "vehicle_mecha": "vehicle", "text_graphic": "text_graphic", "food_drink": "food"}
MINOR = ("pixel_art",)  # an uncommon use (round 2): the minimum number of briefs and no tuning beyond its current recipe
WEIGHT_BASE = 8     # briefs of a group at least (round 2: every group, in each split)
WEIGHT_EXTRA = 14   # extra briefs for the group with the largest blended share; the others get that in proportion
EXTRA_FLOOR = {"styles": 0.02, "subjects": 0.03}  # floors of the blended share (round 1 used 0.035 and 0.05)


def corpus_path() -> Path:
    home = Path(os.environ.get("ARTPIPE_HOME") or os.environ.get("ARTPIPE_ROOT") or HERE.parents[3])
    return home / "data/artpipe/civitai/gap_corpus/corpus.jsonl"


def corpus_counts() -> tuple[dict, dict]:
    rows = [json.loads(line) for line in corpus_path().read_text().split("\n") if line.strip()] if corpus_path().is_file() else []
    st, su = {}, {}
    for r in rows:
        if r.get("style") in CORPUS_STYLE:
            g = CORPUS_STYLE[r["style"]]
            st[g] = st.get(g, 0) + 1
        if r.get("subject") in CORPUS_SUBJECT:
            g = CORPUS_SUBJECT[r["subject"]]
            if g == "human":
                su["human"] = su.get("human", 0) + 0.5
                su["portrait"] = su.get("portrait", 0) + 0.5
            else:
                su[g] = su.get(g, 0) + 1
    return st, su


def blend(survey: dict, corpus: dict, floor: float) -> dict:
    """Blended share: the mean of the survey share and the corpus share where the corpus labels the group, else the survey share; floored, renormalised."""
    z = sum(corpus.values()) or 1
    raw = {k: (0.5 * (v + corpus[k] / z) if k in corpus else v) for k, v in survey.items()}
    lifted = {k: max(v, floor) for k, v in raw.items()}
    t = sum(lifted.values())
    return {k: v / t for k, v in lifted.items()}


def weighted_totals(share: dict) -> dict:
    """Briefs per group in each split: WEIGHT_BASE plus WEIGHT_EXTRA in proportion to the blended share (largest group = base + extra)."""
    top = max(share.values())
    out = {k: WEIGHT_BASE + int(round(WEIGHT_EXTRA * v / top)) for k, v in share.items()}
    out.update({k: WEIGHT_BASE for k in MINOR})
    return out


def survey_path() -> Path:
    home = Path(os.environ.get("ARTPIPE_HOME") or os.environ.get("ARTPIPE_ROOT") or HERE.parents[3])
    return home / "data/artpipe/civitai/survey_images.jsonl"


def count(rows: list[dict], lex: dict[str, str]) -> dict:
    pats = {k: re.compile(v) for k, v in lex.items()}
    out = {k: {"images": 0, "weight": 0} for k in lex}
    for r in rows:
        text = str(r.get("prompt") or "").lower()
        w = int(r.get("reactions") or 0)
        for k, p in pats.items():
            if p.search(text):
                out[k]["images"] += 1
                out[k]["weight"] += w
    return out


def shares(counts: dict, floor: float) -> dict:
    """Share per group: the mean of its image share and its weight share (of matched), lifted to `floor`, then renormalised."""
    ti = sum(c["images"] for c in counts.values()) or 1
    tw = sum(c["weight"] for c in counts.values()) or 1
    raw = {k: 0.5 * (c["images"] / ti + c["weight"] / tw) for k, c in counts.items()}
    lifted = {k: max(v, floor) for k, v in raw.items()}
    z = sum(lifted.values())
    return {k: v / z for k, v in lifted.items()}


def budgets(share: dict, base: int, extra: int) -> dict:
    """Briefs per group: `base` for all, plus up to `extra` more for the most common (proportional to share, rounded)."""
    top = max(share.values())
    return {k: base + int(round(extra * v / top)) for k, v in share.items()}


def build() -> dict:
    path = survey_path()
    rows = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    rows = [r for r in rows if r.get("prompt")]
    sc, uc = count(rows, STYLE_LEX), count(rows, SUBJECT_LEX)
    ss, us = shares(sc, STYLE_FLOOR), shares(uc, SUBJECT_FLOOR)
    cs, cu = corpus_counts()
    bs, bu = blend(ss, cs, EXTRA_FLOOR["styles"]), blend(us, cu, EXTRA_FLOOR["subjects"])
    wt_s, wt_u = weighted_totals(bs), weighted_totals(bu)
    return {
        "schema": "artpipe.generate_taxonomy/2",
        "source": "civitai survey_images.jsonl (prompt keyword lexicons; weight = total reactions); gap clusters from the gap corpus",
        "prompts": len(rows), "reaction_total": sum(int(r.get("reactions") or 0) for r in rows),
        "styles": {k: {**sc[k], "share": round(ss[k], 4), "game_need": GAME_NEEDS.get(k, ""),
                       "floor_lifted": bool(sc[k]["images"] and ss[k] <= STYLE_FLOOR * 1.05),
                       "corpus_images": cs.get(k, 0), "blend_share": round(bs[k], 4), "weighted_briefs": wt_s[k]}
                   for k in STYLE_LEX},
        "subjects": {k: {**uc[k], "share": round(us[k], 4), "game_need": GAME_SUBJECTS.get(k, ""),
                         "corpus_images": cu.get(k, 0), "blend_share": round(bu[k], 4), "weighted_briefs": wt_u[k]}
                     for k in SUBJECT_LEX},
        "corpus": {"images": sum(cs.values()), "source": "gap_corpus corpus.jsonl style and subject labels (capped per label at collection)"},
        "gap_clusters": GAP_CLUSTERS,
        "briefs": {"style": {"tune": budgets(ss, BASE, 4), "held": budgets(ss, BASE, 4)},
                   "subject_min": {"tune": BASE, "held": BASE}, "per_group_min": BASE},
    }


def load() -> dict:
    return json.loads(OUT.read_text())


def main() -> int:
    doc = build()
    OUT.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{doc['prompts']} prompts, {doc['reaction_total']} reactions")
    for part in ("styles", "subjects"):
        print(f"\n{part}: images, weight, share")
        for k, v in sorted(doc[part].items(), key=lambda kv: -kv[1]["share"]):
            print(f"  {k:18s} {v['images']:5d} {v['weight']:9d} {v['share']:.3f}  {v['game_need']}")
    print("\nbrief budgets:", json.dumps(doc["briefs"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
