"""Per-element inventory gate for an accepted turnaround, using the char3d inventory tool.

The tool (eval/artpipe/char3d/inventory.py, `gate`) names every element in each view, masks it
with the selected mask backend (default SAM 3 text-prompted instance masks, or Qwen3-VL boxes into
SAM 2.1 with `masks="vlmsam"`), and lists cross-view conflicts (missing masks, wrong side,
position and colour drift). This wrapper feeds it the accepted body views composited onto white,
keeps every pass under OUT/inventory/pass-N/, and writes OUT/inventory.json: the one file the 3D
step reads, with names, masks per view, layer order and which elements each one hides.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Accepted body view -> (inventory view id, yaw). Yaw 90 shows the character's left side.
VIEWS = [("body_front", "front", 0), ("body_three_quarter", "threequarter", 45), ("body_side", "side", 90),
         ("body_back_three_quarter", "backthreequarter", 135), ("body_back", "back", 180),
         ("body_side_right", "sideright", 270), ("body_three_quarter_right", "threequarterright", 315)]
VIEW_NAME = {vid: name for name, vid, _ in VIEWS}


def straight_alpha(rgb, alpha):
    """RGBA whose soft-edge pixels carry the colour of the nearest solid figure pixel: the figure was
    composited over a flat backdrop, and backdrop colour left in the edge reads as a halo. (Dividing
    the backdrop share back out amplifies noise at low alpha and measured worse.)"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))
    import pixelize
    a = np.asarray(alpha, dtype=np.uint8)
    rgba = np.dstack([np.asarray(rgb.convert("RGB"), dtype=np.uint8), a])
    fixed, _, _ = pixelize._defringe_rgb(rgba, 1, 64)
    return Image.fromarray(np.dstack([fixed, a]).astype(np.uint8), "RGBA")


def _white(src: Path, mask: Path | None, dst: Path, bg_rgb: tuple[int, int, int] = (200, 200, 200)):
    """Prepare a flat-backdrop RGB view for element segmentation without erasing white clothing.

    Opaque views (already matted onto refset's flat background_rgb) keep their pixels unchanged so
    white garments retain contrast against the neutral backdrop. Transparent RGBA views are composited
    onto `bg_rgb` using `mask` when provided, or their alpha channel otherwise.
    """
    with Image.open(src) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    if mask is not None and mask.exists():
        with Image.open(mask) as m:
            alpha = np.asarray(m.convert("L"), dtype=np.float32)[..., None] / 255.0
    elif int(rgba[..., 3].min()) < 250:
        alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    else:
        Image.fromarray(rgba[..., :3], "RGB").save(dst)
        return
    bg = np.array(bg_rgb, dtype=np.float32)
    out = rgba[..., :3].astype(np.float32) * alpha + bg * (1.0 - alpha)
    Image.fromarray(out.round().astype(np.uint8), "RGB").save(dst)


def run(out: Path, accepted: dict, tool: Path, pass_no: int, *, audit=None, explain=None, elements=None,
        masks=None, mask_threshold=None, mask_min_threshold=None, priority=None) -> dict:
    """Gate the accepted body views; returns {ok, elements, masks, visible, unexplained, views, folder}."""
    folder = out / "inventory" / f"pass-{pass_no}"
    (folder / "views").mkdir(parents=True, exist_ok=True)
    if not tool.exists():
        return {"ok": False, "why": f"inventory tool not found at {tool}", "folder": str(folder)}
    args = []
    for name, vid, yaw in VIEWS:
        rec = accepted.get(name)
        if not rec:
            continue
        dst = folder / "views" / f"{vid}.png"
        _white(out / rec["file"], out / rec["mask"] if rec.get("mask") else None, dst)
        args += ["--view", f"{vid}={dst}:{yaw}"]
    if not args:   # one view still gets a mask per element; cross-view checks need two
        return {"ok": False, "why": "no accepted body views", "folder": str(folder)}
    cmd = [sys.executable, str(tool), "gate", *args, "--out", str(folder)]
    if masks:
        cmd += ["--masks", str(masks)]
    if mask_threshold is not None:
        cmd += ["--threshold", str(mask_threshold)]
    if mask_min_threshold is not None:
        cmd += ["--min-threshold", str(mask_min_threshold)]
    if priority is not None:
        cmd += ["--priority", str(priority)]
    if elements:   # the listed elements are located and masked in every view (name, visible_yaws)
        cmd += ["--elements", str(elements)]
    if audit:
        cmd += ["--audit", str(audit)]
    if explain:
        cmd += ["--explain", str(explain)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    (folder / "tool.log").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:])
    report = folder / "gate.json"
    if not report.exists():
        return {"ok": False, "why": f"inventory tool failed (exit {proc.returncode}); see {folder / 'tool.log'}",
                "folder": str(folder)}
    verdict = json.loads(report.read_text())
    return {"ok": bool(verdict["ok"]), "masks_backend": verdict.get("masks_backend"),
            "elements": verdict["elements"], "masks": verdict["masks"],
            "visible": verdict["visible"], "unexplained": verdict["unexplained"], "folder": str(folder),
            "views": [v["id"] for v in verdict["views"]]}


def offending_views(result: dict) -> dict:
    """{accepted image name: [conflict notes]} for conflicts tied to one view."""
    bad = {}
    for line in result.get("unexplained", []):
        key = line.split(" ", 1)[0]
        parts = key.split(":")
        if len(parts) >= 3 and parts[2] in VIEW_NAME:
            bad.setdefault(VIEW_NAME[parts[2]], []).append(line)
    return bad


def _layer_fn(tool: Path):
    spec = importlib.util.spec_from_file_location("char3d_inventory", tool)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(tool.parent))
    spec.loader.exec_module(mod)
    return mod.layer


def write_inventory(out: Path, result: dict, tool: Path, accepted: dict) -> Path:
    """OUT/inventory.json from the last gate pass, with masks copied beside the set."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))
    import element_masks

    verdict = json.loads((Path(result["folder"]) / "gate.json").read_text())
    layer = _layer_fn(tool)
    masks_dir = out / "inventory" / "masks"
    elements = []
    masks_by_view = {}
    for e in verdict["inventory"]:
        typ = element_masks.infer_type(e.get("name") or e["id"], e.get("type"))
        rec = {"id": e["id"], "type": typ, "side": e["side"],
               "layer": layer({"type": typ, "element": e["id"], "name": e.get("name")}), "hides": [],
               "conflicts": e.get("conflicts", []), "views": {}}
        for vid, v in e["views"].items():
            entry = {"visible": v["visible"], "mask": None, "image": accepted[VIEW_NAME[vid]]["file"]}
            if v.get("mask"):
                dst = masks_dir / vid / f"{e['id']}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(Path(v["mask"]).read_bytes())
                entry["mask"] = str(dst.relative_to(out))
                entry["match"] = v.get("match")
                with Image.open(dst) as im:
                    masks_by_view.setdefault(vid, {})[e["id"]] = np.asarray(im.convert("L")) > 127
            rec["views"][vid] = entry
        elements.append(rec)
    element_masks.refine_layers_by_containment(elements, masks_by_view)
    # An element hides another where its mask covers ground that the other occupies in a view it is
    # visible in from a different angle: approximated by the higher layer bordering the lower one.
    for vid in {vid for e in elements for vid in e["views"]}:
        masks = {}
        for e in elements:
            m = e["views"].get(vid, {}).get("mask")
            if m:
                with Image.open(out / m) as im:
                    masks[e["id"]] = np.asarray(im.convert("L")) > 127
        from scipy import ndimage
        grown = {k: ndimage.binary_dilation(m, iterations=4) for k, m in masks.items()}
        for a in elements:
            for b in elements:
                if a is b or a["id"] not in masks or b["id"] not in masks or a["layer"] <= b["layer"]:
                    continue
                if (masks[a["id"]] & grown[b["id"]]).sum() > 0.02 * max(1, masks[b["id"]].sum()) \
                        and b["id"] not in a["hides"]:
                    a["hides"].append(b["id"])
    # View images with the figure mask as alpha, so the measured checks (refcheck) see the figure exactly.
    views = []
    for v in verdict["views"]:
        rec = accepted[VIEW_NAME[v["id"]]]
        dst = out / "inventory" / "views" / f"{v['id']}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(out / rec["file"]) as im:
            rgba = im.convert("RGBA")
        if rec.get("mask") and (out / rec["mask"]).exists():
            with Image.open(out / rec["mask"]) as m:
                rgba = straight_alpha(rgba.convert("RGB"), m.convert("L"))
        rgba.save(dst)
        views.append({"id": v["id"], "yaw": v["yaw"], "image": str(dst.relative_to(out)), "source": rec["file"]})
    for e in elements:
        e.setdefault("canonical", e["id"].replace("_", " "))
        for vid, entry in e["views"].items():
            entry["image"] = next(v["image"] for v in views if v["id"] == vid)
    doc = {"schema": "artpipe.char3d.inventory/1", "source_tool": "eval/artpipe/char3d/inventory.py gate",
           "views": views, "ok": verdict["ok"], "unexplained": verdict["unexplained"],
           "layer_order": [e["id"] for e in sorted(elements, key=lambda e: e["layer"])],
           "elements": elements}
    path = out / "inventory.json"
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return path


def _view_yaw(vid):
    return next(y for _, v, y in VIEWS if v == vid)


def fix_plan(result: dict, out: Path, accepted: dict, grow: int = 10) -> dict:
    """Local repairs for the last gate pass: {accepted image name: {"mode": "local"|"regenerate",
    "fixes": [{element, kind, note, mask, reference}]}}. A view is regenerated whole only when most
    of its visible elements conflict; otherwise each conflicting element gets a masked edit, with
    the nearest view where that element has no conflict as its reference."""
    from scipy import ndimage

    verdict = json.loads((Path(result["folder"]) / "gate.json").read_text())
    folder = Path(result["folder"]) / "fixmasks"
    plan = {}
    unexplained = {line.split(" ", 1)[0] for line in verdict["unexplained"]}
    for vid in {vid for e in verdict["inventory"] for vid in e["views"]}:
        name = VIEW_NAME[vid]
        visible = [e for e in verdict["inventory"] if e["views"].get(vid, {}).get("visible")]
        bad = [(e, c) for e in visible for c in e.get("conflicts", [])
               if c.get("view") == vid and f"{e['id']}:{c['kind']}:{vid}" in unexplained]
        if not bad:
            continue
        if len({e["id"] for e, _ in bad}) > len(visible) / 2:
            plan[name] = {"mode": "regenerate", "fixes": [], "why": f"{len(bad)} of {len(visible)} elements conflict"}
            continue
        with Image.open(out / accepted[name]["file"]) as im:
            size = im.size
        fg = None
        if accepted[name].get("mask") and (out / accepted[name]["mask"]).exists():
            with Image.open(out / accepted[name]["mask"]) as m:
                fg = np.asarray(m.convert("L")) > 127
        fixes = []
        for e, c in bad:
            own = e["views"][vid].get("mask")
            others = sorted((v for v, ev in e["views"].items() if v != vid and ev.get("mask")
                             and not any(x.get("view") == v for x in e.get("conflicts", []))),
                            key=lambda v: abs(((_view_yaw(v) - _view_yaw(vid)) + 180) % 360 - 180))
            if own:
                with Image.open(own) as m:
                    region = np.asarray(m.convert("L")) > 127
            elif others:
                # Views share one canvas, scale and ground line, so the element's rows carry over.
                with Image.open(e["views"][others[0]]["mask"]) as m:
                    rows = (np.asarray(m.convert("L")) > 127).any(1)
                region = np.zeros((size[1], size[0]), bool)
                region[rows] = True
                region &= ndimage.binary_dilation(fg, iterations=grow) if fg is not None else True
            else:
                continue
            region = ndimage.binary_dilation(region, iterations=grow)
            dst = folder / vid / f"{e['id']}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((region * 255).astype(np.uint8)).save(dst)
            fixes.append({"element": e["id"], "kind": c["kind"], "note": c["note"], "mask": str(dst),
                          "reference": VIEW_NAME[others[0]] if others else "body_front"})
        if fixes:
            plan[name] = {"mode": "local", "fixes": fixes}
    return plan
