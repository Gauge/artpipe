"""Element inventory: one record per object of a character, with a mask and cutout per view.

Schema (artpipe.char3d.inventory/1):
  views: [{"id", "image", "yaw"}]
  elements: [{"id", "type", "name", "side", "canonical", "layer", "hides", "pair", "views": {...}}]

Mask backend (`--masks`):
- "sam3" (default): official facebookresearch/sam3 text-prompted instance masks from sam3.safetensors.
- "vlmsam": Qwen3-VL-4B grounded boxes into SAM 2.1.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / "tools/artpipe"
for _p in (HERE, TOOLS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import element_masks  # noqa: E402
from element_masks import TYPE_RANK, figure_mask, geo_side  # noqa: E402

STOP = {"the", "a", "of", "and", "with", "left", "right", "center", "centre", "character", "s", "her", "his"}


def tokens(s):
    return {t for t in re.split(r"[^a-z]+", str(s).lower().replace("_", " ")) if t and t not in STOP}


def base_name(name):
    """A grounded name without the '(type, side)' the model sometimes repeats after the id."""
    return str(name or "").split(" (")[0].strip().lower()


def match_score(canon, pred):
    t = 2.0 if pred.get("type") == canon["type"] else 0.0
    side = str(pred.get("side", "")).lower()
    s = 1.0 if side == canon["side"] or (canon["side"] in ("both", "center") and side == "center") else 0.0
    a, b = tokens(canon["element"]) | tokens(canon.get("canonical", "")[:60]), tokens(pred.get("name", ""))
    j = len(a & b) / max(len(a | b), 1)
    if base_name(pred.get("name")) == canon["element"].lower():
        return t + s + 10, 1.0
    return t + s + 3 * j, j


def layer(canon):
    eid = canon.get("element") or canon.get("id") or ""
    desc = canon.get("canonical") or canon.get("name") or eid
    return element_masks.base_layer(eid, canon.get("type", ""), desc)


def fix_pair_sides(preds, seg, view):
    """Grounded X_left / X_right names follow where the masks sit across the figure."""
    rgba = np.array(Image.open(view["image"]).convert("RGBA"))
    fg = figure_mask(rgba)
    pairs = {}
    for p in preds:
        n = base_name(p.get("name"))
        for suf in ("_left", "_right"):
            if n.endswith(suf) and p.get("mask"):
                pairs.setdefault(n[:-len(suf)], {})[suf] = p
    for stem, got in pairs.items():
        geo = {}
        for suf, p in got.items():
            m = np.array(Image.open(seg / p["mask"])) > 127
            geo[suf] = geo_side(m, fg, view["yaw"], None) if m.any() else None
        want = {suf: f"_{g}" for suf, g in geo.items() if g in ("left", "right")}
        if len(set(want.values())) < len(want):
            continue
        for suf, new in want.items():
            if new != suf:
                p = got[suf]
                p["name_vlm"], p["name"] = p["name"], stem + new
                p["side_fixed"] = True


def build(args):
    cross = json.loads(Path(args.crossview).read_text())
    views = []
    for v in args.view:
        vid, rest = v.split("=", 1)
        image, _, yaw = rest.rpartition(":")
        views.append({"id": vid, "image": image, "yaw": float(yaw)})
    out = Path(args.out)
    method = args.masks or args.method
    seg = Path(args.segment) if args.segment else out / "segment"
    if not args.segment:
        batch = [{"image": v["image"], "view": str(int(v["yaw"])), "out": str(seg), "stem": v["id"]} for v in views]
        seg.mkdir(parents=True, exist_ok=True)
        (seg / "batch.json").write_text(json.dumps(batch, indent=1))
        _run_segment(args, method, seg / "batch.json", Path(args.crossview))
    preds = {}
    for v in views:
        inv = seg / f"{v['id']}_inventory.json"
        preds[v["id"]] = json.loads(inv.read_text())["elements"] if inv.exists() else []
        if not args.no_side_fix:
            fix_pair_sides(preds[v["id"]], seg, v)
    elements, absent = [], []
    masks_by_view: dict[str, dict[str, object]] = {v["id"]: {} for v in views}
    for c in cross:
        shows = c["views"]
        present = [k for k, s in shows.items() if not str(s).lower().startswith(("absent", "hidden"))]
        if not present and all(str(s).lower().startswith("absent") for s in shows.values()):
            absent.append({"id": c["element"], "note": "absent in every view"})
            continue
        typ = element_masks.infer_type(c.get("canonical") or c["element"], c.get("type"))
        c_typed = dict(c, type=typ)
        rec = {"id": c["element"], "type": typ, "name": c["element"].replace("_", " "),
               "side": c["side"], "parent": c.get("parent"), "attach": c.get("attach", ""),
               "canonical": c.get("canonical", ""), "conflict": bool(c.get("conflict")),
               "conflict_note": c.get("conflict_note", ""), "consistency": c.get("score"),
               "layer": layer(c_typed), "hides": [], "hidden_in": [], "views": {}}
        for v in views:
            s = str(shows.get(v["id"], "hidden"))
            visible = not s.lower().startswith(("absent", "hidden"))
            entry = {"shows": s, "visible": visible,
                     "agrees": None if not visible else not s.upper().startswith(("WRONG", "ALSO")),
                     "mask": None, "rgba": None, "completed_rgba": None, "mask_source": None,
                     "match": None, "area_px": 0}
            if not visible:
                rec["hidden_in"].append(v["id"])
            else:
                scored = sorted(((match_score(c_typed, p), p) for p in preds[v["id"]] if p.get("mask")),
                                key=lambda t: -t[0][0])
                if scored and scored[0][0][0] >= args.min_score:
                    (score, overlap), p = scored[0]
                    m = np.array(Image.open(seg / p["mask"])) > 127
                    if m.any():
                        d = out / v["id"]
                        d.mkdir(parents=True, exist_ok=True)
                        img = np.array(Image.open(v["image"]).convert("RGB"))
                        Image.fromarray((m * 255).astype(np.uint8)).save(d / f"{c['element']}_mask.png")
                        rgba = np.dstack([img, (m * 255).astype(np.uint8)])
                        Image.fromarray(rgba, "RGBA").save(d / f"{c['element']}.png")
                        entry.update(mask=str(d / f"{c['element']}_mask.png"), rgba=str(d / f"{c['element']}.png"),
                                     mask_source=method, match=p.get("name"), area_px=int(m.sum()),
                                     match_score=round(score, 2), name_overlap=round(overlap, 2))
                        masks_by_view[v["id"]][c["element"]] = m
            rec["views"][v["id"]] = entry
        elements.append(rec)
    element_masks.refine_layers_by_containment(elements, masks_by_view)
    ids = {e["id"] for e in elements}
    for e in elements:
        for a, b in (("_left", "_right"), ("_right", "_left")):
            if e["id"].endswith(a) and e["id"][:-len(a)] + b in ids:
                e["pair"] = e["id"][:-len(a)] + b
        e.setdefault("pair", None)
        e["pair_differs"] = None
    from scipy.ndimage import binary_dilation

    for v in views:
        masks = masks_by_view[v["id"]]
        for e in elements:
            if e["id"] not in masks:
                continue
            ring = binary_dilation(masks[e["id"]], iterations=args.touch_px) & ~masks[e["id"]]
            for o in elements:
                if (o["id"] in masks and o["layer"] < e["layer"] and o["id"] not in e["hides"]
                        and (ring & masks[o["id"]]).sum() >= args.touch_min):
                    e["hides"].append(o["id"])
    for v in views:
        masks = masks_by_view[v["id"]]
        for a, ma in masks.items():
            same = [b for b, mb in masks.items()
                    if b != a and (ma & mb).sum() >= args.same_iou * max((ma | mb).sum(), 1)]
            if same:
                next(e for e in elements if e["id"] == a)["views"][v["id"]]["shared_with"] = same
    inv = {"schema": "artpipe.char3d.inventory/1", "character": args.character, "views": views,
           "policy": ("front view is primary truth; other views fill only what it cannot show; counts and "
                      "positions take the majority of views that can show them; one off view cannot override"),
           "mask_method": method, "elements": elements, "absent": absent}
    out.mkdir(parents=True, exist_ok=True)
    (out / "inventory.json").write_text(json.dumps(inv, indent=1))
    n_masked = sum(1 for e in elements for v in e["views"].values() if v["mask"])
    n_visible = sum(1 for e in elements for v in e["views"].values() if v["visible"])
    distinct = sum(1 for e in elements for v in e["views"].values() if v["mask"] and not v.get("shared_with"))
    print(f"{len(elements)} elements, {len(absent)} absent; masks for {n_masked}/{n_visible} visible views, "
          f"{distinct} not shared with another element -> {out / 'inventory.json'}")


def _side_from_mask(mask, fg, yaw):
    return geo_side(mask, fg, yaw, None)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", str(name).lower()).strip("-")


def known_elements(path, views):
    """A known element list in audit form (element, type, side, views{id: text})."""
    data = json.loads(Path(path).read_text())
    rows = data["elements"] if isinstance(data, dict) else data
    out = []
    for r in rows:
        if "element" in r and isinstance(r.get("views"), dict):
            typ = element_masks.infer_type(r.get("canonical") or r.get("name") or r["element"], r.get("type"))
            out.append(dict(r, type=typ))
            continue
        name = r.get("name") or r.get("id")
        words = tokens(name) | set(re.split(r"[^a-z]+", str(name).lower()))
        side = r.get("side") or ("left" if "left" in words else "right" if "right" in words else "center")
        yaws = r.get("visible_yaws")
        near = lambda y: yaws is None or any(abs(((y - a + 180) % 360) - 180) <= 22.5 for a in yaws)
        typ = element_masks.infer_type(name, r.get("type"))
        out.append({"element": slug(name), "name": name, "canonical": r.get("canonical") or name,
                    "type": typ, "side": side,
                    "views": {v["id"]: (name if near(v["yaw"]) else "hidden") for v in views}})
    return out


def _run_segment(args, masks_backend: str, batch_json: Path, ground_json: Path | None) -> None:
    import paths
    canon = Path(os.environ.get("ARTPIPE_CANONICAL", paths.runtime_home))
    cmd = [
        str(element_masks.comfy_python()),
        "-I",
        str(Path(__file__).with_name("view_segment.py")),
        "infer",
        "--masks",
        masks_backend,
        "--threshold",
        str(args.threshold),
        "--min-threshold",
        str(args.min_threshold),
        "--priority",
        str(args.priority),
        "--device",
        str(args.device),
        "--map",
        str(batch_json),
    ]
    if ground_json is not None:
        cmd += ["--ground", str(ground_json)]
    if getattr(args, "sam3_weights", None):
        cmd += ["--sam3-weights", str(args.sam3_weights)]
    if getattr(args, "sam3_code", None):
        cmd += ["--sam3-code", str(args.sam3_code)]
    if getattr(args, "ground_each", False):
        cmd.append("--ground-each")
    if getattr(args, "sam_select", False):
        cmd.append("--sam-select")
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(ARTPIPE_HOME=str(canon), ARTPIPE_CANONICAL=str(canon), HF_HUB_OFFLINE="1")
    subprocess.run(cmd, check=True, env=env)


def gate(args):
    """Accept a reference set only if every element has a mask in each view where it is visible and
    no cross-view conflict is left unexplained. Writes gate.json; exit 1 on failure."""
    views = []
    for v in args.view:
        vid, rest = v.split("=", 1)
        image, _, yaw = rest.rpartition(":")
        views.append({"id": vid, "image": image, "yaw": float(yaw)})
    out = Path(args.out)
    seg = Path(args.segment) if args.segment else out / "segment"
    if not args.segment:
        batch = [{"image": v["image"], "view": str(int(v["yaw"])), "out": str(seg), "stem": v["id"]} for v in views]
        seg.mkdir(parents=True, exist_ok=True)
        (seg / "batch.json").write_text(json.dumps(batch, indent=1))
        ground_path = None
        if args.elements:
            ground_path = seg / "elements.json"
            ground_path.write_text(json.dumps(known_elements(args.elements, views), indent=1))
        elif args.audit:
            ground_path = Path(args.audit)
        _run_segment(args, args.masks, seg / "batch.json", ground_path)
    imgs, fgs, preds = {}, {}, {}
    for v in views:
        rgba = np.array(Image.open(v["image"]).convert("RGBA"))
        img = rgba[..., :3].astype(float)
        imgs[v["id"]], fgs[v["id"]] = img, figure_mask(rgba)
        inv = json.loads((seg / f"{v['id']}_inventory.json").read_text())["elements"]
        ps = []
        for el in inv:
            if not el.get("mask"):
                continue
            m = np.array(Image.open(seg / el["mask"])) > 127
            if m.sum() < args.min_area:
                continue
            side = _side_from_mask(m, fgs[v["id"]], v["yaw"]) or str(el.get("side", "center")).lower()
            ys = np.nonzero(fgs[v["id"]])[0]
            h = (np.nonzero(m)[0].mean() - ys.min()) / max(ys.max() - ys.min(), 1)
            ps.append({"name": el.get("name", ""), "type": str(el.get("type", "")).lower(), "side": side, "h": h,
                       "vlm_side": str(el.get("side", "")).lower(), "mask": m, "file": el["mask"],
                       "rgb": img[m].mean(0)})
        preds[v["id"]] = ps
    front = min(views, key=lambda v: abs(((v["yaw"] + 180) % 360) - 180))
    canon_list = []
    listing = (json.loads(Path(args.audit).read_text()) if args.audit
               else known_elements(args.elements, views) if args.elements else None)
    if listing is not None:
        for c in listing:
            if all(str(s).lower().startswith("absent") for s in c["views"].values()):
                continue
            canon_list.append({"id": c["element"], "type": element_masks.infer_type(c.get("name") or c["element"], c.get("type")),
                               "side": c["side"], "name": c.get("name"),
                               "visible": {k: not str(s).lower().startswith(("absent", "hidden"))
                                           for k, s in c["views"].items()},
                               "audit_conflict": bool(c.get("conflict")), "audit_note": c.get("conflict_note", "")})
    else:
        for k, p in enumerate(preds[front["id"]]):
            canon_list.append({"id": f"{p['type']}_{p['side']}_{k}", "type": p["type"], "side": p["side"],
                               "name": p["name"], "visible": {}, "audit_conflict": False, "audit_note": ""})
    for k, c in enumerate(canon_list):
        c["views"] = {}
        if listing is None:
            c["views"][front["id"]] = preds[front["id"]][k]
    for v in views:
        if listing is None and v["id"] == front["id"]:
            continue
        taken = set()
        pairs = []
        for ci, c in enumerate(canon_list):
            ref = c["views"].get(front["id"])
            for pj, p in enumerate(preds[v["id"]]):
                if base_name(p["name"]) == c["id"].lower():
                    pairs.append((-1000.0, ci, pj, 0.0))
                    continue
                if p["type"] != c["type"]:
                    continue
                cname = c.get("name") or c["id"]
                overlap = len(tokens(cname) & tokens(p["name"])) / max(len(tokens(cname) | tokens(p["name"])), 1)
                col = np.abs(ref["rgb"] - p["rgb"]).mean() if ref is not None else 0.0
                side = 0 if (p["side"] == c["side"] or "center" in (p["side"], c["side"])) else 50
                dh = abs(ref["h"] - p["h"]) * 300 if ref is not None else 0.0
                pairs.append((col + side + dh - 60 * overlap, ci, pj, col))
        for cost, ci, pj, col in sorted(pairs):
            c = canon_list[ci]
            if v["id"] in c["views"] or pj in taken or col > 2 * args.max_colour:
                continue
            c["views"][v["id"]] = preds[v["id"]][pj]
            taken.add(pj)
    for c in canon_list:
        if c["type"] not in TYPE_RANK and c["views"]:
            got = [p["type"] for p in c["views"].values() if p["type"] in TYPE_RANK]
            c["type"] = max(set(got), key=got.count) if got else c["type"]
    explained = json.loads(Path(args.explain).read_text()) if args.explain else {}
    problems, elements = [], []
    for c in canon_list:
        rec = {"id": c["id"], "name": c.get("name") or c["id"], "type": c["type"], "side": c["side"],
               "views": {}, "conflicts": []}
        heights, colours = {}, {}
        for v in views:
            p = c["views"].get(v["id"])
            should = c["visible"].get(v["id"], True) if c["visible"] else True
            entry = {"visible": should, "mask": None}
            if p is not None:
                d = out / "masks" / v["id"]
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray((p["mask"] * 255).astype(np.uint8)).save(d / f"{c['id']}.png")
                a_dir = out / "alone" / v["id"]
                a_dir.mkdir(parents=True, exist_ok=True)
                alpha = (p["mask"] * 255).astype(np.uint8)
                Image.fromarray(np.dstack([imgs[v["id"]].astype(np.uint8), alpha]), "RGBA").save(a_dir / f"{c['id']}.png")
                entry.update(mask=str(d / f"{c['id']}.png"), alone=str(a_dir / f"{c['id']}.png"),
                             match=p["name"], side=p["side"])
                ys = np.nonzero(fgs[v["id"]])[0]
                heights[v["id"]] = (np.nonzero(p["mask"])[0].mean() - ys.min()) / max(ys.max() - ys.min(), 1)
                colours[v["id"]] = p["rgb"]
                a = abs(((v["yaw"] + 180) % 360) - 180)
                if c["side"] in ("left", "right") and p["side"] in ("left", "right") and p["side"] != c["side"] \
                        and not 60 < a < 120:
                    rec["conflicts"].append({"kind": "side", "view": v["id"],
                                             "note": f"{c['side']} element drawn on the character's {p['side']}"})
            elif should and c["visible"]:
                rec["conflicts"].append({"kind": "missing_mask", "view": v["id"], "note": "visible but no mask"})
            elif should:
                rec.setdefault("warnings", []).append(f"no mask in {v['id']} (visibility unknown without an audit)")
            rec["views"][v["id"]] = entry
        if c["type"] in ("body", "face"):
            heights, colours = {}, {}
        if len(heights) >= 2:
            med = float(np.median(list(heights.values())))
            for vid, h in heights.items():
                if abs(h - med) > args.max_height:
                    rec["conflicts"].append({"kind": "position", "view": vid,
                                             "note": f"height {h:.2f} of figure vs median {med:.2f}"})
        if len(colours) >= 2:
            med = np.median(np.array(list(colours.values())), axis=0)
            for vid, col in colours.items():
                if np.abs(col - med).mean() > args.max_colour:
                    rec["conflicts"].append({"kind": "colour", "view": vid,
                                             "note": f"mean colour off by {np.abs(col - med).mean():.0f} levels"})
        for v in views:
            p = c["views"].get(v["id"])
            if p is None:
                continue
            same = [o["id"] for o in canon_list if o is not c and o["views"].get(v["id"]) is not None
                    and (p["mask"] & o["views"][v["id"]]["mask"]).sum()
                    >= args.same_iou * max((p["mask"] | o["views"][v["id"]]["mask"]).sum(), 1)]
            if same:
                rec["conflicts"].append({"kind": "shared_mask", "view": v["id"],
                                         "note": "same mask as " + ", ".join(same) + " (not separated)"})
        if c["audit_conflict"]:
            rec["conflicts"].append({"kind": "audit", "view": None, "note": c["audit_note"]})
        for cf in rec["conflicts"]:
            key = f"{c['id']}:{cf['kind']}:{cf['view']}"
            cf["explained"] = explained.get(key) or explained.get(f"{c['id']}:{cf['kind']}")
            if not cf["explained"]:
                problems.append(key + " " + cf["note"])
        elements.append(rec)
    verdict = {"ok": not problems, "masks_backend": args.masks, "views": views, "elements": len(elements),
               "masks": sum(1 for e in elements for v in e["views"].values() if v["mask"]),
               "visible": sum(1 for e in elements for v in e["views"].values() if v["visible"]),
               "unexplained": problems,
               "how_to_explain": "add {\"ELEMENT:KIND:VIEW\": \"reason\"} to --explain, or fix the view",
               "inventory": elements}
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate.json").write_text(json.dumps(verdict, indent=1, default=str))
    print(json.dumps({k: verdict[k] for k in ("ok", "masks_backend", "elements", "masks", "visible")}
                     | {"unexplained": len(problems), "first": problems[:8], "report": str(out / "gate.json")}))
    return 0 if verdict["ok"] else 1


def _add_mask_opts(p):
    p.add_argument("--masks", choices=element_masks.BACKENDS, default=element_masks.DEFAULT_BACKEND,
                   help=f"element mask backend (default: {element_masks.DEFAULT_BACKEND})")
    p.add_argument("--threshold", type=float, default=element_masks.DEFAULT_THRESHOLD,
                   help="SAM 3 confidence threshold (0..1]")
    p.add_argument("--min-threshold", type=float, default=element_masks.DEFAULT_MIN_THRESHOLD,
                   help="SAM 3 fallback confidence threshold")
    p.add_argument("--priority", type=int, default=element_masks.DEFAULT_PRIORITY,
                   help="broker GPU queue priority")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sam3-weights", help="explicit path to sam3.safetensors")
    p.add_argument("--sam3-code", help="explicit path to facebookresearch/sam3 directory")
    p.add_argument("--ground-each", action="store_true", help="with vlmsam: one query per element")
    p.add_argument("--sam-select", action="store_true", help="with vlmsam: pick among SAM 2's three masks by box fit")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--crossview", required=True)
    b.add_argument("--segment", help="reuse per-view segment output instead of running the isolation step")
    b.add_argument("--out", required=True)
    b.add_argument("--view", action="append", required=True, help="ID=IMAGE:YAW")
    b.add_argument("--character", default="target")
    b.add_argument("--method", default=element_masks.DEFAULT_BACKEND)
    b.add_argument("--min-score", type=float, default=3.0)
    b.add_argument("--no-side-fix", action="store_true", help="keep the model's left/right names for pairs")
    b.add_argument("--same-iou", type=float, default=0.9, help="mask IoU at which two elements count as one mask")
    b.add_argument("--touch-px", type=int, default=3, help="border width for the occlusion test")
    b.add_argument("--touch-min", type=int, default=20, help="shared border pixels that count as occluding")
    _add_mask_opts(b)
    b.set_defaults(masks=None)

    g = sub.add_parser("gate", help="reference-set gate: masks in every visible view, no unexplained conflicts")
    g.add_argument("--view", action="append", required=True, help="ID=IMAGE:YAW (yaw 0 front, 90 her left, 180 back)")
    g.add_argument("--out", required=True)
    g.add_argument("--segment", help="reuse per-view segment output instead of running the isolation step")
    g.add_argument("--audit", help="cross-view audit JSON (element list with per-view notes) to seed the elements")
    g.add_argument("--elements", help="known element list (audit list, or records with name and visible_yaws)")
    g.add_argument("--explain", help="JSON of accepted conflicts: ELEMENT:KIND:VIEW -> reason")
    g.add_argument("--min-area", type=int, default=60)
    g.add_argument("--same-iou", type=float, default=0.9, help="mask IoU at which two elements count as not separated")
    g.add_argument("--max-height", type=float, default=0.08, help="largest centroid height spread, figure fraction")
    g.add_argument("--max-colour", type=float, default=45.0, help="largest mean colour difference, 0-255")
    _add_mask_opts(g)

    args = ap.parse_args(argv)
    return {"build": build, "gate": gate}[args.cmd](args) or 0


if __name__ == "__main__":
    sys.exit(main())
