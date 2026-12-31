"""Build `part_keys`: pictures with one known parent element and exact masks of its named sub-parts.

Sources, five subject groups:
- objects, clothing and scenery: cases of `segment_composites` (procedural, CC0) with the parent taken as the
  union of its parts;
- faces and clothing: the Aka and Midori artist rigs (CC BY 4.0, by seagetch; NOTICE.md beside each PSD), full
  figure, so eyes and brows are small. A part's mask is its visible share of the artist's layers. The mouth is the
  mouth's inside: the artist's lip layer also carries the skin around it;
- animals: a cat, a bird and a fish drawn here from known shapes (CC0) in four styles.

    "$PY" eval/artpipe/blocks/partsplit/build_cases.py [--root DIR] [--keys DIR]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "layers"), str(ROOT / "tools/artpipe")]

import build_artist  # noqa: E402
import layer_scenes as ls  # noqa: E402
import psd  # noqa: E402

SET = "part_keys"
RIG_HEIGHT = 1600
CC0 = "CC0-1.0 (project procedural fixture, eval/artpipe/blocks/partsplit/build_cases.py)"
RIG_LICENCE = "CC BY 4.0 ({} by seagetch, Inochi2D example models; https://github.com/Inochi2D/example-models)"

# segment_composites case prefix -> (group, parent name, masks that make the parent, parts asked for)
COMPOSITES = {
    "obj_lamp_": ("objects", "lamp", None, ["lampshade", "lamp_stand", "lamp_base"]),
    "obj_guitar_": ("objects", "guitar", None, ["sound_hole", "guitar_neck", "guitar_bridge"]),
    "obj_teaset_samecolour_": ("objects", "tea_set", None, ["spoon", "teacup"]),
    "scene_village_": ("scenery", "building", ["building", "window"], ["window"]),
    "scene_fortress_samecolour_": ("scenery", "fortress", ["stone_wall", "watchtower", "red_flag"],
                                   ["red_flag", "watchtower"]),
    "char_traveller_": ("clothing", "traveller", None, ["belt", "buckle", "hat", "boots"]),
}
# Parts another part or a gap in the drawing cuts in two: one piece or two are both right.
EITHER = {"belt": [1, 2], "teacup": [1, 2]}
EYE = ("White", "Eyeball", "Light", "Eyelash", "Eyeslash", "Eyelid")


def rig_parts(names):
    """Part name -> PSD layer names, by the artist's own layer names."""
    eye = lambda s: [n for n in names if n.startswith(f"Eye {s} ") and "hadow" not in n  # noqa: E731
                     and "Eyelid2" not in n and any(w in n for w in EYE)]
    return {
        "face": {"eye": eye("L") + eye("R"), "iris": ["Eye L Eyeball", "Eye R Eyeball", "Eye L Light", "Eye R Light"],
                 "eyebrow": ["Eyebrow L", "Eyebrow R"], "mouth": ["Mouth Inner"]},
        "clothes": {"ribbon": [n for n in names if n.endswith("Ribbon") and "Collar" not in n],
                    "skirt": [n for n in names if n.endswith(("Skirt", "Skirt Frill"))]},
    }


def scale_layer(rgba, size):
    """`build_artist.scale_rgba`, computed only where the layer has pixels (most rig layers are small)."""
    h, w = rgba.shape[:2]
    rows, cols = np.flatnonzero(rgba[..., 3].any(1)), np.flatnonzero(rgba[..., 3].any(0))
    out = np.zeros((size[1], size[0], 4), np.uint8)
    if not len(rows):
        return out
    fx, fy = w / size[0], h / size[1]
    x0, x1 = int(cols[0] / fx), min(size[0], int(cols[-1] / fx) + 1)
    y0, y1 = int(rows[0] / fy), min(size[1], int(rows[-1] / fy) + 1)
    sx, sy = int(x0 * fx), int(y0 * fy)
    f = rgba[sy:min(h, int(np.ceil(y1 * fy)) + 1), sx:min(w, int(np.ceil(x1 * fx)) + 1)].astype(np.float32)
    f[..., :3] *= f[..., 3:4] / 255
    box = (x0 * fx - sx, y0 * fy - sy, min(x1 * fx - sx, f.shape[1]), min(y1 * fy - sy, f.shape[0]))
    pm = np.stack([np.asarray(Image.fromarray(f[..., c]).resize((x1 - x0, y1 - y0), Image.Resampling.BOX, box=box))
                   for c in range(4)], axis=2)
    a = np.clip(pm[..., 3:4], 0, 255)
    rgb = np.where(a > 1e-3, pm[..., :3] * 255 / np.maximum(a, 1e-3), 0)
    out[y0:y1, x0:x1] = np.concatenate([np.clip(np.rint(rgb), 0, 255), np.rint(a)], 2)
    return out


def rig_cases(name, path):
    doc = psd.read(path)
    size = (round(doc["width"] * RIG_HEIGHT / doc["height"]), RIG_HEIGHT)
    layers = [(la["name"], scale_layer(la["rgba"], size), la["blend"]) for la in doc["layers"] if la["visible"]]
    canvas = np.empty(size[::-1] + (3,), np.float32)
    canvas[:] = build_artist.BACKDROP
    seen, through = {}, np.ones(size[::-1], np.float32)
    for n, rgba, blend in layers:
        a = rgba[..., 3:4].astype(np.float32) / 255
        c = rgba[..., :3].astype(np.float32)
        canvas = canvas * (1 - a + a * c / 255) if blend == "multiply" else canvas * (1 - a) + (
            np.clip(canvas + c, 0, 255) if blend == "add" else c) * a
    for n, rgba, blend in reversed(layers):
        a = rgba[..., 3].astype(np.float32) / 255
        seen[n] = a * through
        if blend == "normal":
            through = through * (1 - a)
    image = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    pick = lambda ns: np.clip(np.sum([seen[n] for n in ns], 0), 0, 1)  # noqa: E731
    head = [n for n in seen if n.startswith(("Face", "Nose", "Mouth", "Lip", "Eye")) or n.endswith(("Shadow", "shadow"))
            and "Hair" in n and "Back" not in n]
    body = [n for n in seen if n.split(": ")[-1] in ("Body", "Skirt", "Skirt Frill", "Ribbon", "Collar", "Collar2",
                                                      "Collar Ribbon", "Heart Robe", "Breast L", "Breast R")]
    groups = {"face": ("faces", head), "clothes": ("clothing", body)}
    for parent, parts in rig_parts(list(seen)).items():
        group, members = groups[parent]
        masks = {p: pick(ns) for p, ns in parts.items() if ns}
        yield {"id": f"{name}_{parent}", "group": group, "style": "cel_anime", "image": image, "parent": parent,
               "parent_mask": np.maximum(pick(members), np.max(list(masks.values()), 0)), "masks": masks,
               "licence": RIG_LICENCE.format(name.title()), "source": {"kind": "artist_psd", "file": path.name}}


def animal_cases(size=(640, 480)):
    e, p, u, limb = ls._ellipse, ls._poly, ls._union, ls._limb
    animals = {
        "cat": ((205, 150, 95), [("tail", (190, 130, 80), limb(170, 330, 90, 210, 16)),
                                 (None, (205, 150, 95), e(290, 320, 140, 90)),
                                 ("paw", (240, 230, 215), u(e(200, 412, 30, 16), e(300, 415, 30, 16), e(400, 408, 30, 16))),
                                 ("ear", (150, 90, 70), u(p([(385, 175), (400, 95), (440, 155)]),
                                                          p([(490, 155), (530, 95), (545, 175)]))),
                                 (None, (215, 160, 105), e(465, 225, 95, 82)),
                                 ("eye", (60, 150, 70), u(e(430, 210, 15, 18), e(500, 210, 15, 18))),
                                 ("nose", (200, 90, 100), p([(455, 240), (475, 240), (465, 254)]))]),
        "bird": ((70, 120, 190), [("tail", (40, 70, 130), p([(180, 270), (60, 230), (80, 300), (190, 310)])),
                                  (None, (80, 135, 205), e(300, 280, 140, 90)),
                                  (None, (80, 135, 205), e(440, 190, 66, 60)),
                                  ("wing", (45, 85, 155), e(270, 265, 88, 48)),
                                  ("beak", (240, 170, 40), p([(498, 178), (566, 198), (498, 214)])),
                                  ("eye", (20, 20, 25), e(456, 178, 10, 10)),
                                  ("leg", (225, 140, 50), u(limb(270, 365, 262, 440, 6), limb(330, 365, 336, 440, 6)))]),
        "fish": ((235, 120, 50), [("tail", (205, 80, 40), p([(180, 240), (70, 160), (100, 240), (70, 330)])),
                                  (None, (240, 130, 60), e(330, 240, 170, 92)),
                                  ("fin", (200, 75, 40), u(p([(270, 155), (330, 90), (390, 156)]),
                                                           p([(290, 326), (330, 385), (370, 324)]))),
                                  ("eye", (25, 25, 30), e(440, 215, 13, 13))]),
    }
    for i, (name, (_, shapes)) in enumerate(animals.items()):
        for j, style in enumerate(("flat", "cel", "soft", "textured")):
            rng = np.random.default_rng(100 * i + j)
            pal = [((170, 205, 180), (225, 235, 205)), ((190, 205, 230), (235, 235, 245))][(i + j) % 2]
            picture = ls._background(size, "flat" if style == "flat" else "gradient", rng, pal)[..., :3].astype(np.float32)
            vis, parent = {}, np.zeros(size[::-1], np.float32)
            for part, rgb, draw in shapes:
                rgba = ls._paint(ls._alpha(size, draw), rgb, style, rng)
                a = rgba[..., 3].astype(np.float32) / 255
                picture = picture * (1 - a[..., None]) + rgba[..., :3] * a[..., None]
                for k in vis:
                    vis[k] = vis[k] * (1 - a)
                if part:
                    vis[part] = np.maximum(vis.get(part, 0), a)
                parent = np.maximum(parent, a)
            yield {"id": f"{name}_{style}", "group": "animals", "style": {"flat": "flat_vector", "cel": "cel_anime",
                   "soft": "toon_3d", "textured": "painterly"}[style], "image": np.rint(picture).astype(np.uint8),
                   "parent": name, "parent_mask": parent, "masks": vis, "licence": CC0, "source": {"kind": "procedural"}}


def composite_cases(folder):
    doc = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for case in doc["cases"]:
        rule = next((v for k, v in COMPOSITES.items() if case["id"].startswith(k)), None)
        if rule is None:
            continue
        group, parent, members, parts = rule
        masks = {k: np.asarray(Image.open(folder / v).convert("L"), np.float32) / 255 for k, v in case["masks"].items()}
        with Image.open(folder / case["image"]) as im:
            im = im.convert("RGBA")
            image = np.asarray(Image.alpha_composite(Image.new("RGBA", im.size, (225, 225, 220, 255)), im).convert("RGB"))
        yield {"id": case["id"], "group": group, "style": case["style"], "image": image, "parent": parent,
               "parent_mask": np.max([masks[m] for m in members or masks], 0), "masks": {p: masks[p] for p in parts},
               "licence": case["licence"], "source": {"kind": "procedural", "from": "segment_composites"}}


def write(case, folder):
    import part_split

    base = folder / "cases" / case["id"]
    base.mkdir(parents=True)
    save = lambda m, p: Image.fromarray(np.rint(np.clip(m, 0, 1) * 255).astype(np.uint8)).save(p)  # noqa: E731
    Image.fromarray(case["image"]).save(base / "image.png")
    save(case["parent_mask"], base / "parent.png")
    rel, counts, files = f"cases/{case['id']}", {}, {}
    for name, m in case["masks"].items():
        save(m, base / f"part_{name}.png")
        single = case.get("single", {}).get(name)       # instances drawn one by one: the count is known, not measured
        for i, one in enumerate(single or []):
            save(one, base / f"one_{name}_{i}.png")
            files[f"one_{name}_{i}"] = f"{rel}/one_{name}_{i}.png"
        n = len(single) if single else len(part_split.instances(m, join=1))
        counts[name] = EITHER.get(name, [n, n])
    return {"id": case["id"], "style": case["style"], "subject": case["group"], "image": f"{rel}/image.png",
            "masks": {n: f"{rel}/part_{n}.png" for n in case["masks"]}, "files": {"parent": f"{rel}/parent.png", **files},
            "vars": {"group": case["group"], "parent": case["parent"], "instances": counts,
                     "spacing": case.get("spacing", "as_drawn")},
            "props": {"size": list(case["image"].shape[1::-1])}, "source": case["source"], "licence": case["licence"]}


def _build(job, folder):
    name, path = job
    cases = {"animals": lambda: animal_cases(), "composites": lambda: composite_cases(path)}.get(
        name, lambda: rig_cases(name, path))()
    return [write(c, folder) for c in cases]


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    ap.add_argument("--keys", type=Path, help="folder with aka_inochi2d/ and midori_inochi2d/")
    args = ap.parse_args(argv)
    root = args.root or harness.validation_root()
    folder = root / SET
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    jobs = [("animals", None)]
    if (root / "segment_composites/manifest.json").is_file():
        jobs.append(("composites", root / "segment_composites"))
    for name, rel in (("aka", "aka_inochi2d/Aka.psd"), ("midori", "midori_inochi2d/Midori.psd")):
        if args.keys and (args.keys / rel).is_file():
            jobs.append((name, args.keys / rel))
    with ProcessPoolExecutor(len(jobs)) as pool:
        rows = [r for part in pool.map(_build, jobs, [folder] * len(jobs)) for r in part]
    (folder / "manifest.json").write_text(json.dumps(
        {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["partsplit"],
         "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "builder": "eval/artpipe/blocks/partsplit/build_cases.py", "cases": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "cases": len(rows), "manifest": str(folder / "manifest.json")}))


if __name__ == "__main__":
    main()
