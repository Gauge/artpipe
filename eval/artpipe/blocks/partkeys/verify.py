"""Verify published keys against the Blender scene-ID, isolated depth and rig passes."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image

from figures import Figure, MODELS

MIN_AREA = 16
MIN_WIDTH = 3
HIDDEN_SHARE = .10


def read_evidence(folder):
    rig = json.loads((folder / "rig.json").read_text())
    with np.load(folder / "geometry_passes.npz", allow_pickle=False) as passes:
        ids = passes["scene_ids"]
        isolated = {}
        for name in rig["id_order"]:
            x, y = rig["bones"][name]["origin"]
            crop = passes[name]
            plane = np.full(ids.shape, np.inf, dtype=np.float32)
            plane[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
            isolated[name] = plane
    return rig, ids, isolated


def box(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1] if x.size else None


def projection(rig, p):
    u, v, _, _ = np.asarray(rig["world_to_camera"]) @ [*p, 1]
    return [(u / rig["scale"] + .5) * rig["size"], (.5 - v / rig["scale"]) * rig["size"]]


def draw_order(depth, ids, names):
    """Count actual frontmost ownership at intersections. Both directions can occur."""
    order = []
    for i, front in enumerate(names, 1):
        wins = ids == i
        for rear in names:
            if front != rear:
                count = np.count_nonzero(wins & np.isfinite(depth[rear]))
                if count:
                    order.append([front, rear, int(count)])
    return order


def pairwise_depth_order(depth):
    """Count nearer surfaces even where a third part hides the intersection."""
    bounds = {name: box(np.isfinite(plane)) for name, plane in depth.items()}
    rows = []
    for a, b in combinations(depth, 2):
        if bounds[a] is None or bounds[b] is None:
            continue
        ax0, ay0, ax1, ay1 = bounds[a]
        bx0, by0, bx1, by1 = bounds[b]
        x0, y0, x1, y1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
        if x0 >= x1 or y0 >= y1:
            continue
        za, zb = depth[a][y0:y1, x0:x1], depth[b][y0:y1, x0:x1]
        overlap = np.isfinite(za) & np.isfinite(zb)
        if not overlap.any():
            continue
        front_a = int(np.count_nonzero(overlap & (za < zb)))
        front_b = int(np.count_nonzero(overlap & (zb < za)))
        rows.append([a, b, front_a, front_b, int(overlap.sum()) - front_a - front_b])
    return rows


def mask_facts(full, visible):
    full_px, visible_px = int(full.sum()), int(visible.sum())
    bounds = box(full)
    return {
        "box": bounds,
        "full_px": full_px, "visible_px": visible_px,
        "hidden": not full_px or visible_px / full_px < HIDDEN_SHARE,
        "too_small": full_px < MIN_AREA or min(bounds[2] - bounds[0], bounds[3] - bounds[1]) < MIN_WIDTH,
    }


def colour_ids(ids):
    # Unique palette for the exact IDs, with black reserved for the backdrop.
    codes = np.arange(int(ids.max()) + 1, dtype=np.uint32) * 0x9E3779
    return np.stack([(codes[ids] >> shift).astype(np.uint8) for shift in (16, 8, 0)], axis=-1)


def canonical_parents(tree, name):
    """Expand numbered and sided canonical entries against a rig name."""
    tokens = name.split("_")
    number = int(tokens.pop()) if tokens[-1].isdigit() else None
    side = tokens.pop() if tokens[-1] in ("l", "r") else None
    stem = "_".join(tokens)
    if stem == "body" or stem == "prop":
        return [None] if not side and number is None else []
    if stem in ("pupil", "highlight") and side and number is None:
        return [f"iris_{side}"]
    parents = []
    for row in tree:
        if row["name"] != stem or row["sided"] != (side is not None):
            continue
        if number is not None and not 1 <= number <= row["count"]:
            continue
        parent = row["parent"]
        if side and any(p["name"] == parent and p["sided"] for p in tree):
            parent = f"{parent}_{side}"
        parents.append(parent)
    return parents


def verify(folder, plant=None, *, trees=None):
    folder = Path(folder)
    request = json.loads((folder / "request.json").read_text())
    key = json.loads((folder / "parts.json").read_text())
    rig, ids, isolated = read_evidence(folder)
    names = rig["id_order"]
    parts = key["parts"]
    masks = {name: {kind: np.asarray(Image.open(folder / parts[name][kind])) for kind in ("mask", "visible_mask")}
             for name in names if name in parts}
    if plant:
        plant(parts, masks, rig)
    errors = []
    model = request["model"]
    authored = Figure(model, request["pose"]).pieces
    if set(names) != set(authored):
        errors.append("rig inventory")
    if key.get("case") != request or request["split"] != MODELS[model][1]:
        errors.append("case identity")
    if set(parts) != set(names):
        errors.append("part inventory")
    if ids.shape != (rig["size"], rig["size"]) or int(ids.max()) > len(names):
        return errors + ["invalid scene ID render"]
    # A scene winner must have an isolated hit at the same pixel, and must
    # agree with the nearest isolated surface (allowing subpixel numerical ties).
    nearest = np.full(ids.shape, np.inf, np.float32)
    for plane in isolated.values():
        np.minimum(nearest, plane, out=nearest)
    mismatch = np.count_nonzero(np.isfinite(nearest) != (ids != 0))
    for i, name in enumerate(names, 1):
        win = ids == i
        mismatch += np.count_nonzero(win & np.isfinite(nearest) & (isolated[name] > nearest + 1e-5))
    if mismatch:
        errors.append(f"scene/isolated ray disagreement ({mismatch} px)")

    for i, name in enumerate(names, 1):
        if name not in parts:
            continue
        row = parts[name]
        full, visible = np.isfinite(isolated[name]), ids == i
        for field, expected in (("mask", full), ("visible_mask", visible)):
            if not np.array_equal(masks[name][field], expected.astype(np.uint8) * 255):
                errors.append(f"{name} {field}")
        for field, value in mask_facts(full, visible).items():
            if row.get(field) != value:
                errors.append(f"{name} {field}")
        bone = rig["bones"][name]
        if row.get("name") != name:
            errors.append(f"{name} name")
        if row.get("parent") != bone["parent"] or name not in authored or bone["parent"] != authored[name].parent:
            errors.append(f"{name} parent")
        if trees is not None and bone["parent"] not in canonical_parents(trees[MODELS[model][0]], name):
            errors.append(f"{name} canonical parent")
        # Numbered toes retain the side token before the number.
        tokens = name.split("_")
        token = tokens[-2] if tokens[-1].isdigit() else tokens[-1]
        expected_side = {"l": "left", "r": "right"}.get(token)
        if row.get("side") != expected_side:
            errors.append(f"{name} side")
        anchor = projection(rig, bone["head_world"])
        tail = projection(rig, bone["tail_world"])
        limit = max(.001, .02 * np.linalg.norm(np.subtract(tail, anchor)))
        joint = np.asarray(row.get("joint"), dtype=float)
        if joint.shape != (2,) or not np.isfinite(joint).all() or np.linalg.norm(joint - anchor) > limit:
            errors.append(f"{name} joint")
    if key["occlusion"] != draw_order(isolated, ids, names):
        errors.append("draw order")
    if key.get("depth_order") != pairwise_depth_order(isolated):
        errors.append("pairwise depth order")
    if not np.array_equal(np.asarray(Image.open(folder / "coloured_parts.png")), colour_ids(ids)):
        errors.append("colour ID image")
    return errors


def plants():
    def shifted(_, masks, rig):
        name = "hand_l"
        masks[name]["mask"] = np.roll(masks[name]["mask"], 4, axis=1)

    def swapped(_, masks, rig):
        masks["hand_l"], masks["hand_r"] = masks["hand_r"], masks["hand_l"]

    def missing(parts, masks, rig):
        del parts["index_l"]

    def parent(parts, masks, rig):
        parts["hand_l"]["parent"] = "body"

    def joint(parts, masks, rig):
        name = "forearm_l"
        bone = rig["bones"][name]
        start, end = (projection(rig, bone[field]) for field in ("head_world", "tail_world"))
        parts[name]["joint"][0] += .05 * np.linalg.norm(np.subtract(end, start))

    return {
        "shifted_mask": (shifted, "hand_l mask"),
        "swapped_sides": (swapped, "hand_l mask"),
        "missing_finger": (missing, "part inventory"),
        "wrong_parent": (parent, "hand_l parent"),
        "joint_shift_5pct": (joint, "forearm_l joint"),
    }


def check_plants(folder):
    return {name: expected in verify(folder, plant) for name, (plant, expected) in plants().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--trees", type=Path, help="partcut's artpipe.parttrees/1 JSON")
    args = parser.parse_args()
    trees = json.loads(args.trees.read_text())["trees"] if args.trees else None
    results = []
    for folder in args.folders:
        errors = verify(folder, trees=trees)
        print(json.dumps({"id": folder.name, "errors": errors}), flush=True)
        results.extend(errors)
    return int(bool(results))


if __name__ == "__main__":
    raise SystemExit(main())
