"""Build or resume the part-figure keys with the shared headless Blender session."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe"), str(HERE.parent / "layers")]
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

from blender_session import BlenderSession
import paths as art_paths
from subject_stylize import stylize_object_layer

from figures import MODELS, TAKES
from verify import (
    check_plants, colour_ids, draw_order, mask_facts, pairwise_depth_order, projection, read_evidence, verify,
)

OUTPUT = art_paths.runtime_home / "data/artpipe/validation/part_figures"
PREVIEW = {
    ("tall_adult", 0), ("tall_adult", 2), ("broad_adult", 5), ("tall_adult", 9),
    ("hound", 8), ("shorebird", 6), ("service_robot", 1), ("sixleg_creature", 7),
}


def roster(size, threads):
    for index, (model, (kind, split)) in enumerate(MODELS.items()):
        for i, (pose, yaw, occupancy, style) in enumerate(TAKES):
            if kind not in ("person", "robot") and i != 6:
                yaw += (36 if yaw >= 0 else -25)
            yield {"id": f"{model}_{i:02d}", "model": model, "body_type": kind, "split": split,
                   "take": i, "seed": 19027 + index * 10 + i, "size": size, "threads": threads,
                   "pose": pose, "yaw": yaw, "occupancy": occupancy, "style": style}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def ready(folder, case):
    try:
        report = json.loads((folder / "verified.json").read_text())
        request = json.loads((folder / "request.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        report.get("id") == case["id"]
        and all(request.get(field) == value for field, value in case.items() if field != "threads")
    )


def publish(folder, case):
    rig, ids, depth = read_evidence(folder)
    names = rig["id_order"]
    parts = {}
    (folder / "masks").mkdir(exist_ok=True)
    for i, name in enumerate(names, 1):
        full, visible = np.isfinite(depth[name]), ids == i
        token = name.split("_")[-2 if name.rsplit("_", 1)[-1].isdigit() else -1]
        row = {"name": name, "parent": rig["bones"][name]["parent"],
               "side": {"l": "left", "r": "right"}.get(token), "source": "posed Blender rig",
               "joint": projection(rig, rig["bones"][name]["head_world"]), "score": 1,
               **mask_facts(full, visible)}
        for field, pixels in (("mask", full), ("visible_mask", visible)):
            row[field] = f"masks/{name}_{field}.png"
            Image.fromarray(pixels.astype(np.uint8) * 255).save(folder / row[field])
        parts[name] = row

    image = np.asarray(Image.open(folder / "blender_rgba.png").convert("RGBA"))
    if case["style"] in ("cel_anime", "painterly"):
        rgb = stylize_object_layer(image, case["style"], case["seed"])[..., :3]
        if case["style"] == "painterly":
            rgb = np.rint(.58 * rgb + .42 * image[..., :3]).astype(np.uint8)
        image = np.dstack((rgb, image[..., 3]))
    bg = Image.new("RGBA", (case["size"], case["size"]), (221, 226, 229, 255))
    Image.alpha_composite(bg, Image.fromarray(image)).convert("RGB").save(folder / "source.png")
    Image.fromarray(colour_ids(ids)).save(folder / "coloured_parts.png")
    write_json(folder / "parts.json", {
        "schema": "artpipe.partfigures/1", "case": case, "license": "CC0-1.0",
        "parts": parts, "occlusion": draw_order(depth, ids, names), "depth_order": pairwise_depth_order(depth),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUTPUT)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case", action="append", help="only build the given case ID; repeatable")
    parser.add_argument("--preview", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify-only", action="store_true")
    modes.add_argument("--republish", action="store_true",
                       help="rebuild exported PNGs and parts.json from existing Blender passes")
    args = parser.parse_args()
    args.root = args.root.resolve()
    cases = list(roster(args.size, args.threads))
    if args.preview:
        cases = [c for c in cases if (c["model"], c["take"]) in PREVIEW]
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case["id"] in selected]
        unknown = selected.difference(case["id"] for case in cases)
        if unknown:
            parser.error(f"unknown case IDs: {', '.join(sorted(unknown))}")
    if args.limit:
        cases = cases[:args.limit]
    session = None
    reports = []
    try:
        for case in cases:
            folder = args.root / case["split"] / case["id"]
            current = folder / "request.json"
            finished = folder / "verified.json"
            if args.republish:
                finished.unlink(missing_ok=True)
                publish(folder, json.loads(current.read_text()))
            elif not args.verify_only and not ready(folder, case):
                folder.mkdir(parents=True, exist_ok=True)
                finished.unlink(missing_ok=True)
                write_json(current, case)
                if session is None:
                    session = BlenderSession(art_paths.runtime_home / "data/artpipe/partkeys_blender", threads=args.threads)
                session.run(folder, str(HERE / "render.py"))
                publish(folder, case)
            errors = verify(folder)
            plants = check_plants(folder) if case["id"] == "tall_adult_00" else {}
            report = {"id": case["id"], "errors": errors, "plants": plants}
            if not errors and all(plants.values()) and not args.verify_only:
                write_json(finished, report)
            print(json.dumps(report), flush=True)
            reports.append(report)
    finally:
        if session:
            session.close()
    return int(any(row["errors"] or not all(row["plants"].values()) for row in reports))


if __name__ == "__main__":
    sys.exit(main())
