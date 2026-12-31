"""Build `relight_keys`: exact maps plus reference pictures under new lights.

`python build_cases.py RENDERED...` copies the finished cases of each `lightkeys` render folder (procedural 3D,
CC0) and adds procedural layer stacks from the lightsplit bench's generator, lit by `light_split`. The set folder
is this builder's own and is rebuilt whole."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe"), str(ROOT / "eval/artpipe/blocks"),
                str(ROOT / "eval/artpipe/blocks/lightsplit"), str(HERE)]

import harness  # noqa: E402
import keys  # noqa: E402
import light_scenes  # noqa: E402
import light_split  # noqa: E402
import relight  # noqa: E402

SET = "relight_keys"
STYLE = {"flat": "flat_vector", "textured": "painterly", "pixel_art": "pixel_art", "line_art": "line_art"}
MIN_SHADOW = 0.005


def rendered(folder, tag, dest):
    doc = json.loads((folder / "truth.json").read_text())
    out = dest / "cases" / f"{tag}_{folder.name}"
    out.mkdir(parents=True)
    for leaf in ("source.png", "truth.json", "flatlit.json"):
        shutil.copyfile(folder / leaf, out / leaf)
    for f in folder.glob("*.*.png"):                     # <layer>.<map>.png
        shutil.copyfile(f, out / f.name)
    shutil.copytree(folder / "relit", out / "relit")
    truth = np.load(folder / "truth.npz")
    np.savez_compressed(out / "normals.npz", **{n: truth[f"{n}|normal"].astype(np.float32) for n in doc["layers"]})
    split, _, rows, relief = keys.load(out)
    shadowed = []
    cel = "_cel_" in folder.name
    for j, (lights, ambient, ref) in enumerate(rows):
        lights = [{**li, "shadow": False, "bands": 2 if cel and "direction" in li else 0} for li in lights]
        open_ = keys.composite(relight.relight(split, lights, ambient=ambient, relief=relief, detail=0.0)[0])
        total, key = keys.plain_light(split, lights, ambient)
        true = keys.ground_shadow(split, ref, open_)
        # A shadow is the main light missing: ground it hardly reaches has none to lose.
        if true.mean() >= MIN_SHADOW and (key / total)[true].mean() >= 0.2:
            shadowed.append(j)
    return {"id": out.name, "style": "cel_anime" if cel else "painterly",
            "subject": doc["geometry"].get("subject_type", "character"),
            "props": {"family": "rendered", "relights": len(rows), "bands": 2 if cel else 0, "shadowed": shadowed,
                      "layout": doc["geometry"].get("layout", "diorama")},
            "source": {"kind": "procedural_3d", "recipe": folder.name}, "licence": "CC0-1.0 (project procedural 3D key)"}


def analytic(style, kind, shading, seed, dest):
    case = light_scenes.lit_case(seed, kind=kind, style=style, shading=shading)
    out = dest / "cases" / f"analytic_{kind}_{style}_{shading}_{seed}"
    (out / "relit").mkdir(parents=True)
    bands, rng = light_scenes.BANDS[shading], np.random.default_rng(seed + 40)
    layers = [l for l in case["lit"].ordered() if l.name in case["keys"]]
    names = [l.name for l in layers]

    def picture(light, spec=None):
        pic = None
        for name in names:
            k = case["keys"][name]
            rgb = light_split.relight(k["albedo"], k["normal"], light, bands=bands) if light else \
                light_split.recompose(k["albedo"], k["shading"], k["highlight"])
            a = k["alpha"][..., None] / 255.0
            pic = rgb * a if pic is None else rgb * a + pic * (1 - a)
        return Image.fromarray(np.clip(np.rint(pic), 0, 255).astype(np.uint8))

    picture(None).save(out / "source.png")
    relights = []
    for j in range(2):
        light = light_scenes.random_light(rng)
        leaf = f"relit/{j + 1}.png"
        picture(light).save(out / leaf)
        relights.append({**light, "reference": leaf})
    np.savez_compressed(out / "truth.npz", **{f"{n}|{f}": case["keys"][n][f] for n in names
                                              for f in ("alpha", "albedo", "shading", "highlight", "normal")})
    (out / "truth.json").write_text(json.dumps({"light": case["light"], "relights": relights, "layers": [
        {"name": l.name, "role": l.role, "z": l.z} for l in layers]}, indent=1) + "\n")
    return {"id": out.name, "style": STYLE[style], "subject": kind if kind == "scene" else "character",
            "props": {"family": "analytic", "relights": 2, "bands": bands, "shadowed": [], "layout": kind},
            "source": {"kind": "procedural", "recipe": {"builder": "light_scenes.lit_case", "seed": seed, "style": style,
                                                        "kind": kind, "shading": shading}},
            "licence": light_scenes.LICENCE}


def build(folders):
    dest = harness.validation_root() / SET
    shutil.rmtree(dest, ignore_errors=True)
    jobs = []
    for folder in folders:
        folder = Path(folder)
        tag = folder.parents[1].name.removesuffix("-full")
        jobs += [(rendered, f, tag, dest) for f in sorted(folder.iterdir()) if (f / "truth.json").is_file()]
    grid = itertools.product(light_scenes.STYLES, ("scene", "character"), ("soft", "cel3"), range(2))
    jobs += [(analytic, style, kind, shading, 9100 + i, dest) for i, (style, kind, shading, _) in enumerate(grid)]
    with ProcessPoolExecutor(6) as pool:
        rows = [f.result() for f in [pool.submit(*job) for job in jobs]]
    for r in rows:
        r["image"] = f"cases/{r['id']}/source.png"
        r["files"] = {"truth_json": f"cases/{r['id']}/truth.json"}
    (dest / "manifest.json").write_text(json.dumps({"schema": harness.SCHEMA, "set": SET, "blocks": ["relight"],
                                                    "builder": "eval/artpipe/blocks/relight/build_cases.py",
                                                    "cases": rows}, indent=1) + "\n")
    return rows


if __name__ == "__main__":
    made = build(sys.argv[1:])
    print(json.dumps({"cases": len(made), "shadowed": sum(len(r["props"]["shadowed"]) for r in made)}))
