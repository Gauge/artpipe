"""Write reference sets as artpipe.char3d.inventory/1 documents for refcheck runs.

- labels: a folder of per-view RGBA renders plus per-view part ID images and a legend
  (the char3d test bed layout: VIEW/yawNNN_rgba.png, VIEW/yawNNN_ids.png, legend.json).
- views: plain view images with no inventory (figure-level checks only).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import refcheck  # noqa: E402


def from_labels(folder, out, state="dressed", removal_prefix="minus_"):
    """Write a set from a labelled render folder. Parts sharing one element and side merge."""
    folder, out = Path(folder), Path(out)
    legend = json.loads((folder / "legend.json").read_text())["parts"]
    cam = json.loads((folder / "camera.json").read_text())["views"]
    names = {0: "front", 45: "three_quarter", 90: "side", 135: "back_three_quarter", 180: "back"}
    groups = {}
    for part, info in legend.items():
        # Body parts stay separate; others merge per element and side (boots_left, hair_back ...).
        key = part if info["element"] in ("body", "hair") else (
            f"{info['element']}_{info['side']}" if info["side"] in ("left", "right") and
            sum(1 for p in legend.values() if p["element"] == info["element"]) > 1 else info["element"])
        groups.setdefault(key, {"ids": [], "type": info["type"], "side": info["side"], "element": info["element"]})["ids"].append(info["id"])
    views, elements = [], {k: {"id": k, "type": g["type"], "side": g["side"], "layer": 0, "canonical": "",
                              "views": {}} for k, g in groups.items()}
    for key, view in cam.items():
        yaw = int(round(view["yaw_deg"]))
        name = names.get(yaw, key)
        rgba = folder / state / f"{key}_rgba.png"
        dst = out / "views" / f"{name}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.open(rgba).save(dst)
        views.append({"id": name, "image": f"views/{name}.png", "yaw": yaw})
        ids = np.asarray(Image.open(folder / state / f"{key}_ids.png"))
        for k, g in groups.items():
            m = np.isin(ids, g["ids"])
            p = out / "masks" / name / f"{k}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.astype(np.uint8) * 255).save(p)
            entry = {"visible": bool(m.any()), "mask": f"masks/{name}/{k}.png"}
            gone = folder / f"{removal_prefix}{g['element']}" / f"{key}_rgba.png"
            if gone.is_file():
                entry["removed"] = str(gone)
            elements[k]["views"][name] = entry
    # Layer: across part boundaries the nearer part draws over; rank by net wins.
    score = {k: 0 for k in groups}
    code = {i: k for k, g in groups.items() for i in g["ids"]}
    for key in cam:
        ids = np.asarray(Image.open(folder / state / f"{key}_ids.png")).astype(int)
        depth = np.load(folder / state / f"{key}_depth.npy")
        for a, b, da, db in ((ids[:, :-1], ids[:, 1:], depth[:, :-1], depth[:, 1:]), (ids[:-1], ids[1:], depth[:-1], depth[1:])):
            edge = (a != b) & (a > 0) & (b > 0)
            for x, y, dx, dy in zip(a[edge], b[edge], da[edge], db[edge]):
                if x in code and y in code and code[x] != code[y]:
                    near, far = (code[x], code[y]) if dx < dy else (code[y], code[x])
                    score[near] += 1
                    score[far] -= 1
    for i, k in enumerate(sorted(groups, key=lambda k: score[k])):
        elements[k]["layer"] = i
    doc = {"schema": "artpipe.char3d.inventory/1", "character": folder.name, "views": views,
           "elements": list(elements.values())}
    (out / "inventory.json").write_text(json.dumps(doc, indent=1) + "\n")
    return out / "inventory.json"


def from_views(paths, out):
    """A set with no elements: figure-level checks only. Each spec is NAME=PATH or
    NAME=PATH@YAW (give the yaw for names that do not say it, e.g. 0 for portraits)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    views = []
    for spec in paths:
        name, _, path = spec.partition("=")
        path, at, yaw = path.rpartition("@") if "@" in path else (path, "", "")
        views.append({"id": name, "image": str(Path(path).resolve()), "yaw": float(yaw) if at else refcheck.yaw_for(name)})
    doc = {"schema": "artpipe.char3d.inventory/1", "views": views, "elements": []}
    (out / "inventory.json").write_text(json.dumps(doc, indent=1) + "\n")
    return out / "inventory.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("labels")
    a.add_argument("folder")
    a.add_argument("out")
    b = sub.add_parser("views")
    b.add_argument("out")
    b.add_argument("view", nargs="+", help="NAME=PATH or NAME=PATH@YAW")
    args = ap.parse_args(argv)
    print(from_labels(args.folder, args.out) if args.cmd == "labels" else from_views(args.view, args.out))


if __name__ == "__main__":
    main()
