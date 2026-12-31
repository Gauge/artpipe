"""Lit answer keys for the light-split bench: known albedo, normals, light, shading and highlights.

`lit_case(seed, kind, style, background, edge, shading)` builds a `layer_scenes` scene or character in an
unlit albedo style (`flat`, `textured`, `pixel_art`, `line_art`), gives every layer a surface and lights it
with a random key light and ambient (`light_split.relight`, stored-value arithmetic, so the truth is the
same model the export uses):

- surface: a height field per layer that is NOT the light-split bevel prior: the blurred silhouette raised
  to a power, a random planar tilt and low-frequency bumps (the ground faces up; the backdrop is flat);
- shading: `soft` (Lambert), `cel` (two tones) or `cel3` (three tones);
- highlights: Blinn-Phong on the figure, the rock and the character's head and hair;
- cast shadow: the scene's Multiply shadow layer, unchanged.

`write_case` saves `cases/<id>/`: the lit stack (`layerset.json`, the input), `source.png`, `truth.npz`
(per layer albedo, normal, shading, highlight, alpha, visible share) and `truth.json` (light, relight
lights, roles). Procedural, CC0, deterministic.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/blocks/layers"))

import layer_scenes  # noqa: E402
import layerset  # noqa: E402
import light_split  # noqa: E402

STYLES = ("flat", "textured", "pixel_art", "line_art")
SHADING = ("soft", "cel", "cel3")
BANDS = {"soft": 0, "cel": 1, "cel3": 2}
SPECULAR = ("figure", "rock", "head", "hair")
LICENCE = "CC0-1.0 (project procedural lit known-answer fixture, eval/artpipe/blocks/lightsplit/light_scenes.py)"
# Fixed lights for the relight measure: from the right and from above, both away from most source lights.
RELIGHTS = [
    {"key": {"direction": [0.75, 0.2, 0.63], "colour": [1.0, 0.92, 0.8], "intensity": 0.7}, "ambient": [0.22, 0.25, 0.32]},
    {"key": {"direction": [-0.1, 0.85, 0.52], "colour": [0.85, 0.92, 1.0], "intensity": 0.7}, "ambient": [0.28, 0.24, 0.22]},
]


def surface(alpha, rng, *, kind="shape"):
    """Unit normals (H, W, 3) for one layer's coverage."""
    from scipy import ndimage

    h, w = alpha.shape
    flat = np.zeros((h, w, 3))
    flat[..., 2] = 1.0
    m = alpha > 0
    if kind == "flat" or not m.any():
        return flat
    if kind == "ground":
        n = np.zeros((h, w, 3))
        n[..., 1], n[..., 2] = 0.55, 0.835
        return n
    dist = ndimage.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1]
    r = max(2.0, float(dist.max()))
    soft = ndimage.gaussian_filter(m.astype(float), sigma=0.45 * r)
    hgt = (soft / max(float(soft[m].max()), 1e-6)) ** rng.uniform(0.6, 1.1) * r * rng.uniform(2.0, 3.5)
    yy, xx = np.mgrid[0:h, 0:w]
    tilt = rng.uniform(-0.35, 0.35, 2)
    hgt = hgt + tilt[0] * xx + tilt[1] * yy
    bumps = ndimage.gaussian_filter(rng.standard_normal((h, w)), sigma=max(3.0, 0.25 * r))
    bumps = bumps / max(float(np.abs(bumps).max()), 1e-6) * 0.15 * r
    hgt = hgt + bumps
    n = light_split.normals_from_height(hgt, m)
    return np.where(m[..., None], n, flat)


def random_light(rng):
    az = rng.uniform(0, 2 * math.pi)
    el = math.radians(rng.uniform(20, 60))
    d = [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
    amb_level = rng.uniform(0.25, 0.5)
    tint = 1 + rng.uniform(-0.12, 0.12, 3)
    amb = np.clip(amb_level * tint, 0.05, 0.6)
    col = np.clip(1 + rng.uniform(-0.12, 0.08, 3), 0.7, 1.0)
    col = col / col.max()
    inten = float(min(rng.uniform(0.6, 0.85), 1.0 - amb.max()))
    return {"key": {"direction": [round(v, 4) for v in d], "colour": [round(float(v), 4) for v in col],
                    "intensity": round(inten, 4)}, "ambient": [round(float(v), 4) for v in amb]}


def lit_case(seed, *, kind="scene", style="flat", background="flat", edge="antialiased", shading="soft"):
    rng = np.random.default_rng(seed + 7000)
    if kind == "scene":
        base = layer_scenes.scene_case(seed, style=style, background=background, edge=edge)
    else:
        base = layer_scenes.character_case(seed, style=style, background=background, edge=edge)
    truth = base.truth
    light = random_light(rng)
    lit = layerset.LayerSet(truth.width, truth.height, profile=truth.profile,
                            source={"name": base.id, "kind": "procedural_lit", "seed": seed})
    keys = {}
    for layer in truth.ordered():
        rgba = layer.rgba.copy()
        if layer.blend == "normal" and layer.role not in ("effect",):
            skind = "flat" if layer.role == "background" else ("ground" if layer.name == "ground" else "shape")
            n = surface(layer.alpha, rng, kind=skind)
            spec = None
            if any(s in layer.name for s in SPECULAR):
                spec = light_split.specular(n, light, strength=rng.uniform(0.35, 0.6), shininess=rng.uniform(18, 40))
            lit_rgb = light_split.relight(rgba[..., :3], n, light, highlight=spec, bands=BANDS[shading])
            s_lin = np.minimum(light_split.shade(n, light, bands=BANDS[shading]), 1.0)
            shading8 = np.clip(np.rint(light_split.encode(s_lin) * 255), 0, 255).astype(np.uint8)
            hl = np.clip(lit_rgb.astype(np.float64) - rgba[..., :3].astype(np.float64) * shading8 / 255.0, 0, 255)
            keys[layer.name] = {"albedo": rgba[..., :3].copy(), "normal": n.astype(np.float32), "shading": shading8,
                                "highlight": np.rint(hl).astype(np.uint8)}
            rgba[..., :3] = lit_rgb
        lit.add(layer.name, rgba, group=layer.group, z=layer.z, role=layer.role, blend=layer.blend,
                opacity=layer.opacity, side=layer.side, completed=layer.completed,
                source={"kind": "answer_key", "builder": "light_scenes.py", "seed": seed})
    vis = lit.visible_masks()
    for name, k in keys.items():
        k["alpha"] = lit.get(name).alpha.copy()
        k["visible"] = vis[name].astype(np.float32)
    cid = f"{kind}_{style}_{shading}_{background}_{edge}_{seed}"
    roles = {layer.name: layer.role for layer in lit.layers}
    return {"id": cid, "kind": kind, "style": style, "shading": shading, "background": background, "edge": edge,
            "seed": seed, "lit": lit, "source": lit.composite(), "keys": keys, "light": light, "roles": roles}


def write_case(case, set_dir):
    from PIL import Image

    rel = Path("cases") / case["id"]
    dest = Path(set_dir) / rel
    case["lit"].save(dest)
    Image.fromarray(case["source"], "RGBA").save(dest / "source.png")
    arrays = {f"{name}|{k}": v for name, keys in case["keys"].items() for k, v in keys.items()}
    np.savez_compressed(dest / "truth.npz", **arrays)
    (dest / "truth.json").write_text(json.dumps({"light": case["light"], "relights": RELIGHTS, "roles": case["roles"],
                                                 "layers": list(case["keys"])}, indent=1) + "\n")
    style_map = {"flat": "flat_vector", "textured": "painterly", "pixel_art": "pixel_art", "line_art": "line_art"}
    return {"id": case["id"], "style": style_map[case["style"]], "subject": case["kind"] if case["kind"] == "scene" else "character",
            "image": str(rel / "source.png"),
            "files": {"layerset": str(rel / "layerset.json"), "truth": str(rel / "truth.npz"),
                      "truth_json": str(rel / "truth.json")},
            "props": {"size": [case["lit"].width, case["lit"].height], "mode": "RGBA", "layers": len(case["lit"].layers)},
            "tags": [f"shading_{case['shading']}", f"bg_{case['background']}", f"edge_{case['edge']}"],
            "vars": {"style": case["style"], "shading": case["shading"], "subject": case["kind"],
                     "background": case["background"], "edge": case["edge"]},
            "source": {"kind": "procedural", "recipe": {"builder": "eval/artpipe/blocks/lightsplit/light_scenes.py",
                                                        "seed": case["seed"], "kind": case["kind"], "style": case["style"],
                                                        "shading": case["shading"], "background": case["background"],
                                                        "edge": case["edge"]}},
            "licence": LICENCE}


def load_truth(case_files):
    """(keys {layer: {albedo, normal, shading, highlight, alpha, visible}}, truth.json doc)."""
    data = np.load(case_files["truth"])
    keys = {}
    for k in data.files:
        name, field = k.split("|", 1)
        keys.setdefault(name, {})[field] = data[k]
    doc = json.loads(Path(case_files["truth_json"]).read_text())
    return keys, doc
