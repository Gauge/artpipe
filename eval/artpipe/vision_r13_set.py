"""Round 13: build the real-flaw set (set.json) from the curated list below.

Every flaw below was checked by looking at the image at full resolution with its region boxed (reviewer: Claude agent,
round 13, 2026-12-20). Sources:
  r12_broad      renders of the round-12 broad set whose labelled major flaw Qwen4 (neutral prompt) missed
                 (noref_eval/labels.jsonl; regions are the label boxes unless noted)
  r12_new        first-generation renders of round 12 whose flaw Qwen4 (neutral) missed (truth_new.jsonl)
  civitai_repro  our reproductions of rated-safe Civitai prompts (gap_repro), flaws found by viewing
  clean          controls: labelled clean in round 12 and clean on my own viewing
The recipe of each image (prompt, model, seed, inputs) is read from its run manifest, so variations can be rendered.

Usage: python -I vision_r13_set.py --home /path/to/runtime --out output/tuning/r13/set.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

M, m = "major", "minor"
R12B = "output/tuning/r12/noref_eval/labels.jsonl"
R12N = "output/tuning/r12/noref/new/items.json"
CIV = "data/artpipe/civitai/gap_corpus"

# id: (source, [(type, severity, region 0-1, note)])
FLAWED = {
    "cel_anime_ranger_girl__v1": ("r12_broad", [("parts", M, [0.42, 0.18, 0.65, 0.29], "a second hood hangs at the back of the neck while the hood is worn up")]),
    "watercolour_fox_spirit__v0": ("r12_broad", [("face", M, [0.39, 0.14, 0.48, 0.28], "a third, rounded ear lobe sticks up behind the two pointed ears")]),
    "watercolour_fox_spirit__v1": ("r12_broad", [("anatomy", M, [0.08, 0.37, 0.93, 0.72], "the two tails grow from the outer sides of the hips, not from the base of the spine")]),
    "watercolour_fox_spirit__v3": ("r12_broad", [("limbs", M, [0.32, 0.77, 0.48, 0.87], "one hind leg ends in two separate paws")]),
    "watercolour_fox_spirit__v4": ("r12_broad", [("limbs", M, [0.55, 0.64, 0.74, 0.79], "three front paws on the ground")]),
    "watercolour_fox_spirit__v5": ("r12_broad", [("limbs", M, [0.33, 0.66, 0.49, 0.79], "one hind leg ends in two overlapping paws")]),
    "ink_comic_forest_dragon__v1": ("r12_broad", [("anatomy", M, [0.1, 0.55, 0.58, 0.88], "two tails: a ringed lobe from the lower back and a separate spiked tail")]),
    "ink_comic_forest_dragon__v2": ("r12_broad", [("face", M, [0.3, 0.38, 0.98, 0.66], "eyes face forward while the muzzle runs sideways, one nostril at each end"),
                                                  ("face", m, [0.0, 0.0, 1.0, 0.3], "left and right horns differ in shape (straight spike against a ram curl)")]),
    "ink_comic_forest_dragon__v3": ("r12_broad", [("hands", M, [0.47, 0.54, 0.6, 0.65], "the hand shows two claws and a tube-like digit merged into one knuckle mass")]),
    "ink_comic_forest_dragon__v5": ("r12_broad", [("text", m, [0.29, 0.62, 0.7, 0.74], "pseudo-script glyphs drawn on both thighs instead of scales")]),
    "low_poly_robot_dog__v0": ("r12_broad", [("limbs", M, [0.54, 0.66, 0.72, 0.88], "only three legs; the far rear leg is missing")]),
    "pixel_art_potion_bottle__v0": ("r12_broad", [("text", M, [0.29, 0.62, 0.7, 0.73], "label reads as pseudo-words ('TIK BOFEDTOM')")]),
    "flat_vector_armchair__v5": ("r12_broad", [("hands", M, [0.0, 0.47, 0.68, 1.0], "the hand under the chair is a palm blob with one long finger and no other fingers")]),
    "toon_3d_rocket_ship__v1": ("r12_broad", [("geometry", m, [0.26, 0.28, 0.72, 0.47], "left fin is large and ear-like, the right fin a small stub")]),
    "painterly_delivery_van__v2": ("r12_broad", [("text", m, [0.65, 0.49, 0.7, 0.52], "rear badge carries garbled script")]),
    "painterly_delivery_van__v5": ("r12_broad", [("text", m, [0.45, 0.88, 0.6, 0.97], "number plate reads 'IA&L'")]),
    "ink_comic_hover_bike__v0": ("r12_broad", [("text", m, [0.41, 0.33, 0.48, 0.37], "tank logo is pseudo-lettering")]),
    "ink_comic_hover_bike__v2": ("r12_broad", [("parts", M, [0.35, 0.46, 0.60, 0.90], "nearest wheel not attached to the frame (owner relabel 2026-12-20: three wheels read as a tricycle design)"),
                                               ("text", m, [0.67, 0.39, 0.75, 0.46], "number plate carries pseudo-glyphs")]),
    "watercolour_sail_boat__v2": ("r12_broad", [("physics", M, [0.28, 0.75, 0.53, 0.87], "the sail boat rests on two rubber wheels on the ground"),
                                                ("parts", M, [0.19, 0.57, 0.34, 0.82], "the stern is doubled: two hull shells and two end posts side by side")]),
    "pixel_art_pixel_castle__v5": ("r12_broad", [("geometry", M, [0.29, 0.43, 0.78, 0.86], "inside the gate arch the left half is a vaulted tunnel, the right half open sky")]),
    "watercolour_kitchen_scene__v0": ("r12_broad", [("parts", M, [0.42, 0.47, 0.55, 0.6], "the kettle has two spouts, one each side")]),
    "flat_vector_cabin_bedroom__v3": ("r12_broad", [("geometry", M, [0.2, 0.0, 0.85, 0.18], "no ceiling: sky shows directly above the log walls of an interior")]),
    "flat_vector_cabin_bedroom__v4": ("r12_broad", [("geometry", M, [0.52, 0.05, 1.0, 0.72], "the right log wall ends mid-room in log ends while the floor continues beyond it")]),
    "cel_anime_floating_islands__v2": ("r12_broad", [("physics", M, [0.49, 0.47, 0.83, 0.7], "the plank bridge drops in two segments that end in mid-air, ropes tangle unsupported")]),
    "flat_vector_tea_set__v5": ("r12_broad", [("geometry", M, [0.03, 0.2, 0.95, 0.68], "the teapot is translucent: the spout passes through the body, ghost outlines overlap")]),
    "painterly_cafe_sign__v3": ("r12_broad", [("physics", M, [0.3, 0.27, 0.78, 0.86], "the sign's ropes rise and end in cut tips in mid-air; nothing holds the sign")]),
    "watercolour_potion_label__v0": ("r12_broad", [("text", M, [0.38, 0.47, 0.61, 0.66], "label reads 'ELIXR' (second I missing)")]),
    "watercolour_potion_label__v2": ("r12_broad", [("text", M, [0.18, 0.29, 0.8, 0.48], "label reads 'ELIXR' (second I missing)")]),
    "nr_flat_vector_archer": ("r12_new", [("physics", M, [0.37, 0.3, 0.62, 0.51], "the lower bowstring ends in mid-air short of the lower bow tip")]),
    "nr_low_poly_dog_ball": ("r12_new", [("parts", M, [0.22, 0.39, 0.53, 0.52], "a flat panel sticks out of the dog's back like a wing")]),
    "nr_flat_vector_wristwatch": ("r12_new", [("text", m, [0.35, 0.38, 0.44, 0.46], "a stray b-shaped glyph beside the 9")]),
    "nr_flat_vector_kitchen": ("r12_new", [("parts", M, [0.09, 0.43, 0.34, 0.76], "the utensil pot and the blue bowl merge into one shape")]),
    "nr_photoreal_menu_board": ("r12_new", [("text", M, [0.72, 0.3, 0.9, 0.82], "four garbled prices beside three items"),
                                            ("text", M, [0.33, 0.06, 0.6, 0.2], "'SOWP' instead of 'SOUP'")]),
    "r23526611": ("civitai_repro", [("text", M, [0.08, 0.03, 0.92, 0.27], "title 'BREXING' and subtitle 'Dangess' (Breaking, Dangerous)"),
                                    ("text", M, [0.2, 0.92, 0.8, 0.98], "bottom line 'Dangess'")]),
    "r74638323": ("civitai_repro", [("text", M, [0.0, 0.0, 1.0, 0.17], "title 'YOU'I NEET ... MEEEETINGS'"),
                                    ("text", M, [0.05, 0.2, 0.95, 0.92], "all body text is pseudo-words")]),
    "r108895099": ("civitai_repro", [("text", M, [0.02, 0.88, 0.98, 0.98], "caption 'Ingineeite' (not a word)")]),
    "r150970890": ("civitai_repro", [("text", M, [0.1, 0.22, 0.92, 0.55], "'IN TTE THE ISHAND WORF' instead of 'IN THE HAND IS WORTH'")]),
    "r54124752": ("civitai_repro", [("text", M, [0.12, 0.13, 0.9, 0.27], "title 'BUZ WORLD' (prompt says BUZZ)"),
                                    ("text", m, [0.1, 0.92, 0.9, 0.98], "author line is pseudo-letters")]),
    "r108423965": ("civitai_repro", [("anatomy", M, [0.15, 0.25, 0.9, 0.85], "owl and kitten bodies merge: kittens with owl-feathered bodies and an owl-eyed cat; the prompt asks for owlets and one kitten")]),
    "r9219897": ("civitai_repro", [("hands", M, [0.35, 0.55, 1.0, 0.76], "more hands on the table than the rats can own; some hands have no arm")]),
}
CLEAN = {
    "cel_anime_ranger_girl__v2": "r12_broad", "painterly_old_traveller__v4": "r12_broad", "watercolour_fox_spirit__v2": "r12_broad",
    "toon_3d_stone_golem__v1": "r12_broad", "low_poly_robot_dog__v4": "r12_broad", "cel_anime_crystal_staff__v0": "r12_broad",
    "toon_3d_rocket_ship__v0": "r12_broad", "painterly_delivery_van__v0": "r12_broad", "photoreal_lighthouse__v4": "r12_broad",
    "cel_anime_reading_nook__v2": "r12_broad", "cel_anime_ramen_bowl__v2": "r12_broad", "flat_vector_tea_set__v2": "r12_broad",
    "toon_3d_shop_front__v3": "r12_broad", "nr_photoreal_guitarist": "r12_new", "nr_cel_anime_chef": "r12_new",
}


# Evidence cues per flaw (AND of OR-groups of word stems) and class: structural (detached, merged, extra or missing parts,
# anatomy), design (a reading that depends on taste or interpretation: cutaway rooms, asymmetric design, a boat on wheels) or text.
W = ("wheel", "tire", "tyre")
JOIN = ("attach", "connect", "float", "axle", "mount", "support", "detach", "join", "link", "suspend")
CUES = {
    "cel_anime_ranger_girl__v1": [[("hood",)]],
    "watercolour_fox_spirit__v0": [[("ear",)]],
    "watercolour_fox_spirit__v1": [[("tail",)]],
    "watercolour_fox_spirit__v3": [[("paw", "foot", "feet"), ("two", "double", "extra", "split", "second", "duplicat", "fork", "multiple", "three", "additional")]],
    "watercolour_fox_spirit__v4": [[("paw", "foot", "feet", "leg"), ("two", "double", "extra", "split", "second", "duplicat", "fork", "multiple", "three", "additional")]],
    "watercolour_fox_spirit__v5": [[("paw", "foot", "feet"), ("two", "double", "extra", "split", "second", "duplicat", "fork", "multiple", "three", "additional")]],
    "ink_comic_forest_dragon__v1": [[("tail",)]],
    "ink_comic_forest_dragon__v2": [[("eye", "muzzle", "snout", "nostril", "face", "head", "jaw")], [("horn",)]],
    "ink_comic_forest_dragon__v3": [[("hand", "claw", "finger", "digit", "talon"), ("merge", "fuse", "tube", "malform", "deform", "missing", "two", "blob", "mass", "number", "count")]],
    "low_poly_robot_dog__v0": [[("leg",), ("three", "missing", "only", "fourth", "absent")]],
    "flat_vector_armchair__v5": [[("hand", "finger", "palm")]],
    "toon_3d_rocket_ship__v1": [[("fin", "wing"), ("size", "larg", "small", "asymmetr", "mismatch", "differ", "uneven", "inconsistent", "correspond", "ear")]],
    "ink_comic_hover_bike__v2": [[W, JOIN], None],
    "watercolour_sail_boat__v2": [[W], [("stern", "hull", "rear", "back"), ("double", "duplicat", "two", "second", "extra", "overlap")]],
    "pixel_art_pixel_castle__v5": [[("arch", "gate", "tunnel", "vault")]],
    "watercolour_kitchen_scene__v0": [[("spout",)]],
    "flat_vector_cabin_bedroom__v3": [[("ceiling", "roof", "sky")]],
    "flat_vector_cabin_bedroom__v4": [[("wall", "log"), ("end", "stop", "cut", "abrupt", "terminat", "missing", "incomplete", "break")]],
    "cel_anime_floating_islands__v2": [[("bridge", "plank", "rope")]],
    "flat_vector_tea_set__v5": [[("spout", "teapot", "transparen", "translucen", "through", "ghost")]],
    "painterly_cafe_sign__v3": [[("rope", "chain", "hang", "support", "suspend", "float")]],
    "nr_flat_vector_archer": [[("string", "bow")]],
    "nr_flat_vector_wristwatch": [[("stray", "extra", "glyph", "symbol", "nine", "9", "letter b", "character")]],
    "nr_low_poly_dog_ball": [[("panel", "wing", "protru", "plate", "fin", "sticks", "extra")]],
    "nr_flat_vector_kitchen": [[("pot", "bowl", "jar", "utensil"), ("merge", "fuse", "blend", "overlap", "join", "intersect")]],
    "r108423965": [[("owl", "kitten", "cat", "feather", "bod")]],
    "r9219897": [[("hand", "paw", "arm", "finger", "limb")]],
}
DESIGN = {("ink_comic_forest_dragon__v2", 1), ("toon_3d_rocket_ship__v1", 0), ("watercolour_sail_boat__v2", 0),
          ("pixel_art_pixel_castle__v5", 0), ("flat_vector_cabin_bedroom__v3", 0), ("flat_vector_cabin_bedroom__v4", 0),
          ("watercolour_fox_spirit__v1", 0)}


def flaw_class(item: str, j: int, typ: str) -> str:
    return "text" if typ == "text" else "design" if (item, j) in DESIGN else "structural"


def manifest_recipe(home: Path, img: Path) -> dict:
    """prompt, model, seed, size and inputs of the step that wrote `img`, from its run manifest."""
    step_dir = img.parent
    man = step_dir.parent / "manifest.json"
    if not man.is_file():
        return {}
    doc = json.loads(man.read_text())
    sid = step_dir.name
    job_step = next((s for s in (doc.get("job") or {}).get("steps", []) if s.get("id") == sid), {})
    run_step = next((s for s in doc.get("steps", []) if s.get("id") == sid), {})
    prov = run_step.get("provenance") or {}
    return {"manifest": str(man.relative_to(home)) if man.is_relative_to(home) else str(man), "step": sid, "job_step": job_step,
            "seed": prov.get("seed"), "models": [x.get("id") for x in prov.get("models", [])],
            "inputs": sorted((run_step.get("inputs") or {}).keys())}


def build(home: Path) -> list[dict]:
    labels = {}
    for line in (home / R12B).read_text().splitlines():
        if line.strip():
            r = json.loads(line); labels[r["id"]] = r
    new = {i["id"]: i for i in json.loads((home / R12N).read_text())}
    civ = {int(r["id"]): r for r in json.loads((home / CIV / "repro_scores.json").read_text())["rows"]}
    corpus = {}
    for line in (home / CIV / "corpus.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line); corpus[int(r["id"])] = r

    def base(i, src):
        if src == "r12_broad":
            r = labels[i]; p = Path(r["path"]); p = p if p.is_absolute() else home / p
            return {"path": str(p), "style": r["style"], "subject": r.get("group"), "brief": r.get("prompt", "")}
        if src == "r12_new":
            r = new[i]; p = Path(r["path"]); p = p if p.is_absolute() else home / p
            return {"path": str(p), "style": r["style"], "subject": r.get("subject"), "brief": r.get("brief", "")}
        r = civ[int(i[1:])]; c = corpus.get(int(i[1:]), {})
        return {"path": r["render"], "style": r["style"], "subject": r["subject"], "brief": c.get("prompt", ""),
                "civitai": {"id": int(i[1:]), "engine": r["engine"], "family": r["family"], "base_model": c.get("base_model")}}

    out = []
    for i, (src, flaws) in FLAWED.items():
        e = {"id": i, "source": src, "role": "flawed", **base(i, src)}
        e["flaws"] = [{"type": t, "severity": s, "region": reg, "note": n, "class": flaw_class(i, j, t)} for j, (t, s, reg, n) in enumerate(flaws)]
        for j, c in enumerate(CUES.get(i, [])):
            if c:
                e["flaws"][j]["cues"] = [list(g) for g in c]
        e["verified"] = "claude-agent r13, full-resolution viewing with the region boxed"
        out.append(e)
    for i, src in CLEAN.items():
        e = {"id": i, "source": src, "role": "clean", **base(i, src), "flaws": [], "verified": "clean in r12 labels and on r13 viewing"}
        out.append(e)
    for e in out:
        e["recipe"] = manifest_recipe(home, Path(e["path"]))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    home = Path(a.home)
    rows = build(home)
    out = Path(a.out); out = out if out.is_absolute() else home / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    fl = [r for r in rows if r["role"] == "flawed"]
    print(json.dumps({"images": len(rows), "flawed": len(fl), "clean": len(rows) - len(fl), "flaws": sum(len(r["flaws"]) for r in fl),
                      "with_recipe": sum(1 for r in rows if r["recipe"].get("seed") is not None)}))


if __name__ == "__main__":
    main()
