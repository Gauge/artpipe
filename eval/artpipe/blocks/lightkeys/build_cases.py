"""Render the deterministic 3D answer keys; requires NumPy, SciPy and Pillow."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT / "tools/artpipe")]
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

import flatlit  # noqa: E402
import harness  # noqa: E402
import layerset  # noqa: E402
import light_split  # noqa: E402
from lightkeys.scene import FLOOR_HEIGHT, FLOOR_SLOPE, HORIZON_Z, SUBJECTS, camera, layout, surfaces  # noqa: E402

BUILDER = "eval/artpipe/blocks/lightkeys/build_cases.py"
LICENCE = "CC0-1.0 (original procedural geometry, materials and lights)"
SET = "rendered"
STYLES = ("cel", "painterly")
SIZE = (320, 256)
SEED = 4800


def rig(i):
    """JSON-native view-space rig. The directional key is also the shadow light."""
    rotations = ((-.72, .62, .32), (.61, .70, .36), (-.43, .79, .44), (.58, .78, -.24))
    keys = ((1.0, .89, .76), (.69, .87, 1.0), (1.0, .69, .60), (.82, 1.0, .76))
    rims = ((.38, .67, 1.0), (1.0, .49, .33), (.66, .73, 1.0), (1.0, .62, .38))
    ambients = ((.15, .19, .25), (.24, .17, .14), (.16, .20, .24), (.20, .15, .19))
    direction = light_split.unit(rotations[i]).tolist()
    return {
        "key": {"direction": direction, "colour": list(keys[i]), "intensity": .61},
        "ambient": list(ambients[i]),
        "rim": {"direction": [-direction[0], .33, -.87], "colour": list(rims[i]), "intensity": .10},
        "point": {"position": [-direction[0] * 2.3, .32 + .13 * i, 1.45],
                  "colour": list(rims[i]), "intensity": .23, "falloff": 1.15},
    }


def holdout_rig(seed):
    """Draw a source rig independently of the four development rigs."""
    rng = np.random.default_rng(seed)
    azimuth, up = rng.uniform(0, 2*np.pi), rng.uniform(.38, .84)
    radial = np.sqrt(1-up*up)
    direction = [radial*np.cos(azimuth), up, radial*np.sin(azimuth)]
    colour = rng.uniform(.58, 1.0, 3)
    return {
        "key": {"direction": direction, "colour": (colour / colour.max()).tolist(),
                "intensity": float(rng.uniform(.49, .70))},
        "ambient": rng.uniform(.13, .26, 3).tolist(),
        "rim": {"direction": [-direction[0], .34, -.72], "colour": rng.uniform(.38, 1., 3).tolist(),
                "intensity": float(rng.uniform(.06, .16))},
        "point": {"position": [float(rng.uniform(-2.1, 2.1)), float(rng.uniform(.2, 1.6)),
                              float(rng.uniform(1.3, 2.8))],
                  "colour": rng.uniform(.30, 1., 3).tolist(), "intensity": float(rng.uniform(.19, .31)),
                  "falloff": float(rng.uniform(.9, 1.5))},
    }


def byte(value):
    return np.clip(np.rint(value), 0, 255).astype(np.uint8)


def texture(point, style):
    """Procedural pigment in 3D. The same pigment is used under every light."""
    x, y, z = np.moveaxis(point, -1, 0)
    if style == "cel":
        return np.ones_like(x)
    dabs = np.sin(13*x + 24*y + 15*z + np.sin(18*x - 7*y)) * np.sin(4*x - 9*y + 6*z)
    brush = np.sin(38*y + 11*z + 9*x + 2*np.sin(8*y - 12*x))
    grain = np.sin(159*x + 173*y - 111*z) * np.sin(149*y + 117*z)
    return 1 + .062*dabs + .033*brush + .016*grain


def maps_for_surface(point, normal, rgb, gloss, mask, style):
    albedo = byte(rgb * texture(point, style)[..., None])
    albedo[~mask] = 0
    return {
        "albedo": albedo,
        "normal": normal.astype(np.float32),
        "depth": np.where(mask, np.clip((point[..., 2] + 4) / 8, 0, 1), 0).astype(np.float32),
        "alpha": mask.astype(np.uint8) * 255,
        "point": point,
        "gloss": gloss,
    }


def background(origin, style, rig_id):
    x, y = origin[..., 0], origin[..., 1]
    floor_z = (FLOOR_HEIGHT - y) / FLOOR_SLOPE
    floor = floor_z >= HORIZON_Z
    point = np.stack((x, y, np.where(floor, floor_z, -3.9)), axis=-1)
    normal = np.where(floor[..., None], light_split.unit([0, 1, FLOOR_SLOPE]), [0., 0., 1.])
    # Pigmented floor seams and several layered ridgelines make true hidden colour observable.
    tile = (np.floor((x + .21*floor_z) * 1.8) + np.floor(floor_z * 2)) % 2
    rolling = .32 + .12*np.sin(3*x + rig_id) + .07*np.cos(7*x)
    hill = .59 + .19*np.sin(1.6*x - rig_id)
    sky = np.where((y < rolling)[..., None], [122, 151, 155],
                   np.where((y < hill)[..., None], [143, 171, 173], [190, 211, 204]))
    floor_rgb = np.where(tile[..., None] > 0, [173, 152, 131], [162, 142, 123])
    rgb = np.where(floor[..., None], floor_rgb, sky)
    return maps_for_surface(point, normal, rgb, np.zeros_like(x), np.ones_like(floor), style), floor


def light_surface(surface, light, style):
    """Separate the renderer's diffuse factor and additive terms before 8-bit blending."""
    n, p = surface["normal"], surface["point"]
    bands = 2 if style == "cel" else 0
    diffuse = light_split.shade(n, light, bands=bands)
    pt = light["point"]
    delta = np.asarray(pt["position"]) - p
    distance_sq = np.sum(delta * delta, axis=-1)
    direction = delta / np.sqrt(np.maximum(distance_sq[..., None], 1e-9))
    lambert = np.clip(np.sum(n * direction, axis=-1), 0, 1)
    diffuse += (pt["intensity"] * lambert / (1 + pt["falloff"] * distance_sq))[..., None] * pt["colour"]

    shine = light_split.specular(n, light, strength=1.0, shininess=34 if bands else 19)
    shine *= surface["gloss"][..., None]
    rim = light["rim"]
    grazing = np.square(np.clip(1 - n[..., 2], 0, 1))
    edge = grazing * np.clip(n @ light_split.unit(rim["direction"]), 0, 1)
    highlight = shine + (edge * rim["intensity"])[..., None] * rim["colour"]
    if "emission" in surface:
        highlight += surface["emission"]
    shade8 = byte(light_split.encode(diffuse) * 255)
    highlight8 = byte(light_split.encode(highlight) * 255)
    shade8[surface["alpha"] == 0] = 0
    highlight8[surface["alpha"] == 0] = 0
    return shade8, highlight8


def shadow(caster, point, floor, light):
    """A ground-only ray-traced Multiply shadow for one caster."""
    rays = point[floor]
    direction = np.array(light["key"]["direction"])
    covered = np.zeros(len(rays), dtype=bool)
    for solid in caster.solids:
        distance, _ = solid.intersect(rays, direction)
        covered |= np.isfinite(distance)
    mask = np.zeros_like(floor)
    mask[floor] = covered
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    rgba[..., :3] = [173, 171, 179]
    rgba[..., 3] = mask * 255
    return rgba


def render(elements, fields, floor, light, style, size):
    """Return the lit stack and its exact decomposition at the sampled raster resolution."""
    w, h = size
    lit = layerset.LayerSet(w, h, source={"kind": "procedural_3d", "licence": LICENCE})
    splits, shadows = [], []
    for name, role, field in fields:
        albedo, alpha = field["albedo"], field["alpha"]
        shading, highlight = light_surface(field, light, style)
        rgb = light_split.recompose(albedo, shading, highlight)
        rgba = layerset.bleed_colour(np.dstack((rgb, alpha)), 2)
        layer = lit.add(name, rgba, role=role)
        normal, depth = field["normal"], field["depth"]
        direct = light_split.encode(np.minimum(light_split.shade(normal, light), 1))
        residual = shading / 255 - direct
        splits.append(light_split.LayerSplit(name, alpha, albedo, shading, highlight, normal, depth,
                                             residual, np.full(alpha.shape, -1, np.int16), role=role, z=layer.z))
        if role == "background":
            for caster in elements:
                rgba = shadow(caster, field["point"], floor, light)
                layer = lit.add(f"shadow_{caster.name}", rgba, blend="multiply", role="shadow",
                                source={"caster": caster.name, "receiver": name})
                shadows.append({"name": layer.name, "rgba": rgba, "caster": caster.name, "z": layer.z})
    return lit, light_split.Split(w, h, splits, shadows, light, {"engine": "analytic_3d"})


def geometry(index, size, seed):
    style = STYLES[index % len(STYLES)]
    subject = SUBJECTS[(index // len(STYLES)) % len(SUBJECTS)]
    rig_id = (index // (len(STYLES) * len(SUBJECTS))) % 4
    elements = layout(subject, rig_id, np.random.default_rng(seed))
    origin, ray = camera(size)
    backdrop, floor = background(origin, style, rig_id)
    fields = [("background", "background", backdrop)]
    for element in elements:
        point, normal, rgb, gloss, mask = surfaces(element, origin, ray)
        mask &= ~floor | (point[..., 2] >= backdrop["point"][..., 2] - 1e-10)
        fields.append((element.name, element.role, maps_for_surface(point, normal, rgb, gloss, mask, style)))
    return style, subject, rig_id, elements, fields, floor


def write_case(index, seed, size, set_dir, *, varied=False, holdout=False):
    if varied or holdout:
        from lightkeys import variety

        style, subject, rig_id, elements, fields, floor, details = variety.geometry(index, size, seed,
                                                                                   holdout=holdout)
        if details["samples"] == 4:
            raster = variety.render_antialiased
        else:
            raster = render
    else:
        style, subject, rig_id, elements, fields, floor = geometry(index, size, seed)
        details = {"layout": "diorama", "samples": 1, "subject_type": "character", "backdrop": "stripes"}
        raster = render
    cid = f"{subject}_{style}_{seed}"
    rel = Path("cases") / cid
    dest = set_dir / rel
    dest.mkdir(parents=True, exist_ok=False)
    light = holdout_rig(seed) if holdout else rig(rig_id)
    lit, split = raster(elements, fields, floor, light, style, size)
    source = lit.composite()
    lit.provenance.append({"builder": BUILDER, "seed": seed, "index": index, "licence": LICENCE,
                           "varied": varied or holdout, "holdout": holdout, "size": list(size)})
    flatlit.write(dest, source, split, lit, meta=lit.provenance[0])

    visible, hidden = lit.visible_masks(), lit.hidden_masks()
    arrays = {}
    for ls in split.layers:
        for key in ("albedo", "alpha", "shading", "highlight", "normal", "depth"):
            arrays[f"{ls.name}|{key}"] = getattr(ls, key)
        arrays[f"{ls.name}|visible"] = visible[ls.name].astype(np.float32)
        arrays[f"{ls.name}|hidden"] = hidden[ls.name]
    np.savez_compressed(dest / "truth.npz", **arrays)

    # The benchmark relights the stored normals/albedo using its directional model.
    # The reference images additionally re-render the entire rig, including its cast shadows.
    relights = []
    (dest / "relit").mkdir()
    for j in range(4):
        alternate = rig(j)
        alternate["key"]["direction"] = light_split.unit([(-1)**j * .51, .40 + .11*j, (-1)**(j//2) * .73]).tolist()
        alternate["point"]["position"] = [(-1)**(j+1) * 1.4, .8 - .3*j, 1.45 + .4*j]
        label = f"relit/{j + 1}.png"
        relit, _ = raster(elements, fields, floor, alternate, style, size)
        Image.fromarray(relit.composite()).save(dest / label)
        relights.append({**alternate, "reference": label})
    doc = {"light": light, "relights": relights, "roles": {layer.name: layer.role for layer in lit.layers},
           "layers": [ls.name for ls in split.layers], "draw_order": [layer.name for layer in lit.ordered()],
           "shadows": [{"caster": s["caster"], "receiver": "background", "z": s["z"],
                        "file": f"shadows/{s['name']}.png"} for s in split.shadows],
           "geometry": {"camera": "orthographic", "pixel_samples": details["samples"], "floor_slope": FLOOR_SLOPE,
                        "floor_height": FLOOR_HEIGHT, "horizon_z": HORIZON_Z, "depth_range": [-4, 4],
                        "subject": subject, "rig": rig_id, **details}}
    (dest / "truth.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    files = {k: str(rel / v) for k, v in {"layerset": "layerset.json", "truth": "truth.npz", "truth_json": "truth.json",
                                           "flatlit": "flatlit.json"}.items()}
    return {"id": cid, "image": str(rel / "source.png"), "files": files, "subject": details["subject_type"],
            "style": "cel_anime" if style == "cel" else "painterly", "licence": LICENCE,
            "props": {"size": list(size), "layers": len(lit.layers), "mode": "RGBA"},
            "source": {"kind": "procedural_3d", "recipe": lit.provenance[0]},
            "vars": {"style": "flat" if style == "cel" else "textured",
                     "shading": "cel3" if style == "cel" else "soft", "subject": details["subject_type"],
                     "background": details["backdrop"], "edge": "antialiased" if details["samples"] == 4 else "hard",
                     "layout": details["layout"]}}


def build(root, *, count=24, seed=SEED, size=SIZE, varied=False, holdout=False, jobs=1, on_case=None):
    if count < 1 or jobs < 1 or min(size) < 32:
        raise ValueError("count and jobs must be positive and each dimension must be at least 32")
    set_dir = Path(root) / SET
    set_dir.mkdir(parents=True, exist_ok=False)
    write = partial(write_case, size=size, set_dir=set_dir, varied=varied, holdout=holdout)
    indices, seeds = range(count), range(seed, seed + count)

    def collect(results):
        rows = []
        for i, row in enumerate(results, 1):
            rows.append(row)
            if on_case:
                on_case(i, row)
        return rows

    if jobs == 1:
        rows = collect(map(write, indices, seeds))
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            rows = collect(pool.map(write, indices, seeds))
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["lightsplit", "layers"],
           "builder": BUILDER, "cases": rows}
    manifest = set_dir / "manifest.json"
    manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=harness.validation_root())
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=SIZE)
    parser.add_argument("--varied", action="store_true", help="cycle six additional scene layouts")
    parser.add_argument("--holdout", action="store_true", help="vary source lights and geometry independently")
    parser.add_argument("-j", "--jobs", type=int, default=1)
    args = parser.parse_args()
    manifest = build(args.root, count=args.count, seed=args.seed, size=tuple(args.size), varied=args.varied,
                     holdout=args.holdout, jobs=args.jobs,
                     on_case=lambda n, row: print(f"{n}/{args.count} {row['id']}", flush=True))
    print(manifest)


if __name__ == "__main__":
    main()
