"""Known-bad proof and calibration for `./art brief check` (tools/artpipe/refbrief_check.py).

    python eval/artpipe/intake/briefcheck.py BRIEF_DIR OUT_DIR [--extra NAME=IMAGE ...]

Generic: known-bad copies are made from the brief's own outfit view (the view the proportions role
uses): wrong hair colour (hue turned), legs stretched 10%, one item painted over with the colour
around it, feet cut off by the frame, feet removed, and the style source with its lower half
flattened to cel fills (a second style mixed in), and the hands darkened like gloves. `--extra` adds other images (for example other
styles of the same character) to show the spread. Every case is checked in one SAM 3 batch and one
DINOv3 pass. Writes OUT_DIR/cases/*.png and OUT_DIR/results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

import refbrief
import refbrief_check as rc
import refbrief_image as ri


def rgba(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).copy()


def mask(path, shape):
    with Image.open(path) as im:
        m = np.asarray(im.convert("L")) >= 128
    return m if m.shape == shape else None


def hue_turn(a, m, degrees):
    """Turn the Lab hue of the masked pixels by `degrees`, keeping lightness and chroma."""
    out = a.copy()
    lab = ri.srgb_to_lab(a[..., :3][m])
    c, h = np.hypot(lab[:, 1], lab[:, 2]), np.arctan2(lab[:, 2], lab[:, 1]) + np.radians(degrees)
    lab[:, 1], lab[:, 2] = c * np.cos(h), c * np.sin(h)
    out[..., :3][m] = ri.lab_to_srgb(lab)
    return out


def paint_over(a, m, around):
    """Fill the item with the dominant colour of the ring around it (as if never drawn)."""
    import cv2

    out = a.copy()
    m = cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & around   # its outline too
    ring = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~m & around
    sw = ri.swatches(a[..., :3], ring, k=2)
    out[..., :3][m] = ri.lab_to_srgb(np.array([sw[0]["lab"]]))[0]
    return out


def stretch_legs(a, hip_frac, factor=1.10):
    box = ri.bbox(a[..., 3] >= 128)
    cut = int(box[1] + hip_frac * (box[3] - box[1]))
    bottom = Image.fromarray(a[cut:]).resize((a.shape[1], int((a.shape[0] - cut) * factor)), Image.BICUBIC)
    return np.concatenate([a[:cut], np.asarray(bottom)], 0)


def cut_feet(a, frac=0.94):
    box = ri.bbox(a[..., 3] >= 128)
    return a[:int(box[1] + frac * (box[3] - box[1]))].copy()


def remove_feet(a, ankle_frac):
    out = a.copy()
    box = ri.bbox(a[..., 3] >= 128)
    y = int(box[1] + ankle_frac * (box[3] - box[1]))
    out[y:, :, 3] = 0
    return out


def flatten_lower(a, frac=0.5, k=6):
    """Cel-flatten the lower part of a figure: every pixel takes its cluster's flat colour."""
    out = a.copy()
    fg = a[..., 3] >= 128
    box = ri.bbox(fg)
    y = int(box[1] + frac * (box[3] - box[1]))
    sel = fg.copy()
    sel[:y] = False
    sw = ri.swatches(a[..., :3], sel, k=k, min_share=0.0)
    centres = np.array([s["lab"] for s in sw])
    lab = ri.srgb_to_lab(a[..., :3][sel])
    idx = ((lab[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
    out[..., :3][sel] = ri.lab_to_srgb(centres[idx])
    return out


def dark_hands(a, points, conf=0.3):
    """Hands darkened (a glove the design does not have): the hull of each hand's DWPose points, grown."""
    import cv2
    import refpose

    out, fg = a.copy(), a[..., 3] >= 128
    r = max(3, int(0.012 * a.shape[0]))
    for idx in (refpose.L_HAND, refpose.R_HAND):
        q = np.array([points[i][:2] for i in idx if points[i][2] >= conf], np.float32)
        if len(q) < 3:
            continue
        m = np.zeros(fg.shape, np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(q).astype(np.int32), 1)
        m = (cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0) & fg
        lab = ri.srgb_to_lab(out[..., :3][m])
        lab[:, 0] *= 0.35
        lab[:, 1:] *= 0.2
        out[..., :3][m] = ri.lab_to_srgb(lab)
    return out


def on_grey(a, grey=200, bottom=True):
    """Flatten onto the refset backdrop so the check finds the figure the way it does on a render.
    bottom=False leaves no margin under the figure (a frame that cuts it)."""
    al = a[..., 3:4].astype(np.float32) / 255
    rgb = a[..., :3] * al + grey * (1 - al)
    pad = max(8, a.shape[0] // 20)
    canvas = np.full((a.shape[0] + (2 if bottom else 1) * pad, a.shape[1] + 2 * pad, 3), grey, np.uint8)
    canvas[pad:pad + a.shape[0], pad:-pad] = rgb.astype(np.uint8)
    return canvas


def cases(folder, out: Path) -> dict:
    """{name: (path, what it is, checks expected to fail)}."""
    doc = refbrief.load(folder)
    home = refbrief.brief_path(folder).parent
    t = next(t for t in doc["targets"].values() if t["role"] == "proportions")
    view = doc["references"][t["ref"]]["views"][t["view"]]
    front = rgba(home / view["file"])
    lm = t["values"]["landmarks"]
    colours = next((v for v in doc["targets"].values() if v["role"] == "colours" and v["ref"] == t["ref"]), {})
    files = colours.get("files", {})
    items = [i for i in (next(v for v in doc["targets"].values() if v["role"] == "outfit" and v["ref"] == t["ref"]
                              and v["view"] == t["view"])["values"]["items"]) if f"mask:{i}" in files]
    small = min(items, key=lambda i: (np.asarray(Image.open(home / files[f"mask:{i}"])) > 0).sum())
    hair = mask(home / files["mask:hair"], front.shape[:2]) if "mask:hair" in files else None
    item_mask = mask(home / files[f"mask:{small}"], front.shape[:2])
    style = next(t2 for t2 in doc["targets"].values() if t2["role"] == "art_style")
    sview = doc["references"][style["ref"]]["views"][style["view"]]
    source = rgba(home / sview["file"])
    pose = next((v for v in doc["targets"].values() if v["role"] == "pose" and v["ref"] == t["ref"]
                 and v["view"] == t["view"]), None)
    made = {
        "outfit_view": (front, "the brief's outfit view itself", ["style"]),
        "hair_hue_40": (hue_turn(front, hair, 40), "hair hue turned 40 degrees", ["colours"]),
        "hair_hue_20": (hue_turn(front, hair, 20), "hair hue turned 20 degrees (subtle)", ["colours"]),
        "legs_stretch_10": (stretch_legs(front, lm["hip"]), "legs 10% longer", ["proportions"]),
        "legs_shrink_10": (stretch_legs(front, lm["hip"], 0.90), "legs 10% shorter", ["proportions"]),
        "legs_stretch_15": (stretch_legs(front, lm["hip"], 1.15), "legs 15% longer (intake case)", ["proportions"]),
        f"no_{rc_safe(small)}": (paint_over(front, item_mask, front[..., 3] >= 128),
                                 f"{small} painted over with the colour around it", ["items"]),
        "feet_cut": (cut_feet(front), "frame cuts the figure at the shins", ["figure"]),
        "feet_removed": (remove_feet(front, lm["ankle"] + 0.02), "feet removed below the ankles", ["figure"]),
        "style_source": (source, "the style source itself (arms down, three-quarter)", ["pose"]),
        "style_mixed": (flatten_lower(source), "style source with its lower half cel-flattened", ["style"]),
    }
    if pose and (pose.get("values") or {}).get("points"):
        made["dark_hands"] = (dark_hands(front, pose["values"]["points"]), "hands darkened like a glove", ["hands"])
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, (a, what, expect) in made.items():
        p = out / f"{name}.png"
        Image.fromarray(on_grey(a, bottom=name != "feet_cut")).save(p)
        res[name] = (p, what, expect)
    return res


def rc_safe(name):
    return "".join(c if c.isalnum() else "_" for c in name.lower())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("brief")
    ap.add_argument("out", type=Path)
    ap.add_argument("--extra", action="append", default=[], help="NAME=IMAGE, shown for spread")
    ap.add_argument("--phrase", action="append", default=[], help="ITEM=PHRASE passed to the check")
    args = ap.parse_args(argv)
    made = cases(args.brief, args.out / "cases")
    for item in args.extra:
        name, _, path = item.partition("=")
        made[name] = (Path(path), "extra image", None)
    names = list(made)
    extra = {}
    for item in args.phrase:
        k, _, v = item.partition("=")
        extra.setdefault(k, []).append(v)
    doc = rc.check(args.brief, [str(made[n][0]) for n in names], out=args.out / "check", extra_phrases=extra,
                   blocking="all")   # the known-bad run measures every gate, advisory ones included
    rows = {}
    for n, r in zip(names, doc["results"]):
        expect = made[n][2]
        caught = None if expect is None else all(c in r["fails"] for c in expect)
        rows[n] = {"what": made[n][1], "expect_fail": expect, "fails": r["fails"], "caught": caught,
                   **{k: r.get(k) for k in ("figure", "colours", "items", "proportions", "pose", "hands", "face",
                                                "style")}}
    summary = {n: {"fails": v["fails"], "expect": v["expect_fail"], "caught": v["caught"]} for n, v in rows.items()}
    (args.out / "results.json").write_text(json.dumps({"summary": summary, "cases": rows}, indent=1, default=rc._plain) + "\n")
    print(json.dumps(summary, default=rc._plain))


if __name__ == "__main__":
    main()
