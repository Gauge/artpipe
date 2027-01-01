"""Show every gate check failing on a known-bad image, next to its passing original.

Takes a gated refset folder (images plus refset.json), writes corrupted copies with targeted
defects into OUT, builds a refset.json that pairs each copy with the entry it pretends to be, runs
the gate on originals and copies, and reports for each case whether the targeted check passed on
the original and failed on the copy.

  $PY eval/artpipe/refset/knownbad.py SRC/refset.json --input REF.png --other OTHER_DESIGN.png --source-style SRC_STYLE.png --out OUT \
      [--inventory inv.json --footwear 'NAME IN INVENTORY']
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[2] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


def _load(p):
    with Image.open(p) as im:
        return im.convert("RGBA")


def mittens(entry: dict):
    """Image builder: each requested hand's skin, inside a disc past the wrist, filled to its convex
    hull with one flat skin colour, so no fingers can be told apart (a generated stumps case)."""
    def build(img):
        from scipy.spatial import ConvexHull
        a = np.asarray(img.convert("RGBA")).copy()
        h = a.shape[0] * 0.86
        kp = entry["keypoints"]["body"]
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        rgb = a[..., :3].astype(int)
        skin = (rgb[..., 0] - rgb[..., 2] > 18) & (rgb[..., 0] > 150)
        for elbow, wrist in ((3, 4), (6, 7)):
            e, w = np.array(kp[elbow], float), np.array(kp[wrist], float)
            d = (w - e) / max(np.linalg.norm(w - e), 1e-6)
            c = w + d * 0.035 * h
            disc = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= (0.08 * h) ** 2
            pts = np.argwhere(skin & disc)
            if len(pts) < 10:
                continue
            hull = ConvexHull(pts[:, ::-1])
            poly = Image.new("L", img.size, 0)
            ImageDraw.Draw(poly).polygon([tuple(map(float, v)) for v in pts[:, ::-1][hull.vertices]], fill=255)
            inside = (np.asarray(poly) > 0) & disc
            a[inside, :3] = np.median(rgb[skin & disc], axis=0).astype(np.uint8)
        return Image.fromarray(a, "RGBA")
    return build


def cases(by_name: dict, base: Path, other: Path | None, inventory_item: str | None = None,
          source_style: Path | None = None, exposed: Path | None = None, sleeves: Path | None = None,
          stumps: Path | None = None, front_back: Path | None = None):
    """(case, targeted check, source entry name, pretend-entry overrides, image builder)."""
    def text(img):
        img = img.copy()
        d = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(32, img.width // 10))
        except OSError:
            font = ImageFont.load_default()
        d.text((img.width * 0.08, img.height * 0.04), "MODEL SHEET", fill=(20, 20, 20, 255), font=font)
        return img

    def duplicate(img):
        w, h = img.size
        small = img.resize((w // 2, h // 2), Image.Resampling.LANCZOS)
        out = Image.new("RGBA", (w, h), img.getpixel((2, 2)))
        out.paste(small, (0, h // 2 - h // 8))
        out.paste(small, (w // 2, h // 2 - h // 8))
        return out

    def crop(img):
        w, h = img.size
        out = Image.new("RGBA", (w, h), img.getpixel((2, 2)))
        out.paste(img, (0, -int(h * 0.12)))
        return out

    def blur(img):
        return img.filter(ImageFilter.GaussianBlur(4))

    def noisy_bg(img):
        a = np.asarray(img).astype(np.int16)
        rng = np.random.default_rng(0)
        grad = np.linspace(-60, 60, a.shape[1])[None, :, None]
        a[..., :3] = np.clip(a[..., :3] + grad + rng.normal(0, 12, a[..., :3].shape), 0, 255)
        return Image.fromarray(a.astype(np.uint8), "RGBA")

    def white_bg(img):
        a = np.asarray(img.convert("RGBA")).copy()
        back = np.abs(a[..., :3].astype(np.int16) - a[2, 2, :3].astype(np.int16)).max(-1) <= 2
        a[back, :3] = 252
        return Image.fromarray(a, "RGBA")

    def mirror(img):
        return ImageOps.mirror(img)

    def squash(img):
        w, h = img.size
        a = np.asarray(img)
        bg = tuple(int(v) for v in a[2, 2])
        small = img.resize((w, int(h * 0.88)), Image.Resampling.LANCZOS)
        out = Image.new("RGBA", (w, h), bg)
        out.paste(small, (0, h - small.height))
        return out

    def same(img):
        return img

    def backdrop_box(img):
        """Paste the figure over a lighter, slightly graded rectangle with a floor shadow."""
        sys.path.insert(0, str(HERE.parents[2] / "tools/artpipe"))
        import design_views
        a = np.asarray(img).copy()
        _, mask, _ = design_views.extract_foreground(a)
        ys, xs = np.where(mask)
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        back = a.astype(np.int16).copy()
        box = back[max(0, y0 - 40):min(a.shape[0], y1 + 30), max(0, x0 - 60):min(a.shape[1], x1 + 60), :3]
        box += (np.linspace(9, 3, box.shape[0])[:, None, None]).astype(np.int16)
        cy, cx = y1, (x0 + x1) // 2
        yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]
        shadow = ((xx - cx) / ((x1 - x0) * 0.45)) ** 2 + ((yy - cy) / 18.0) ** 2 <= 1
        back[shadow, :3] -= 28
        back = np.clip(back, 0, 255).astype(np.uint8)
        back[mask] = a[mask]
        return Image.fromarray(back, "RGBA")

    def no_legs(img):
        """Paint the lower legs and feet with the background colour, removing footwear."""
        a = np.asarray(img).copy()
        bg = a[2, 2].copy()
        fg = np.abs(a[..., :3].astype(int) - bg[:3].astype(int)).sum(-1) > 30
        rows = np.where(fg.any(1))[0]
        top, bottom = rows.min(), rows.max()
        a[int(top + (bottom - top) * 0.62):] = bg
        return Image.fromarray(a, "RGBA")

    out = [
        ("text overlay", "artifacts", "body_front", {}, text),
        ("two figures", "background", "body_front", {}, duplicate),
        ("two figures (VLM)", "artifacts", "body_front", {}, duplicate),
        ("head cut off", "cropping", "body_front", {}, crop),
        ("blurred", "sharpness", "body_front", {}, blur),
        ("gradient noisy background", "background", "body_front", {}, noisy_bg),
        ("backdrop left in another colour", "background", "body_front", {}, white_bg),
        ("pasted backdrop box and floor shadow", "background", "body_front", {}, backdrop_box),
        ("pasted backdrop box and floor shadow (VLM)", "artifacts", "body_front", {}, backdrop_box),
        ("front image as a back view", "back_view", "body_front", {"camera": {"yaw": 180}}, same),
        # the face count misses faces the pose model does not find; the view question covers it
        ("front image as a back view (VLM)", "view_angle", "body_front", {"camera": {"yaw": 180}}, same),
        ("A-pose image for arms_up request", "pose_body", "body_front", {"_pose_from": "rom_arms_up_front"}, same),
        ("vertically squashed figure", "cross_view", "body_side", {}, squash),
        ("mirrored side view", "facing", "body_side", {}, mirror),
        ("fist image for open-palm request", "pose_hand", "hand_left_fist_back", {"_pose_from": "hand_left_open_palm"}, same),
        ("fist image for open-palm request (VLM)", "hand_fingers", "hand_left_fist_back", {"_pose_from": "hand_left_open_palm"}, same),
        ("happy face for angry request", "expression", "expr_happy", {"vrm_preset": "angry"}, same),
        ("outfit image as a base bodysuit view", "bodysuit", "body_front", {"outfit": "bodysuit"}, same),
    ]
    if inventory_item:
        out.append(("lower legs and footwear removed", f"inventory:{inventory_item}", "body_front", {}, no_legs))
    if other is not None:
        out.append(("other design (outfit) as a turned view", "identity_body", "body_side", {"_image": str(other)}, same))
        out.append(("other outfit against the outfit's corpus", "identity_corpus", "body_side", {"_image": str(other)}, same))
        out.append(("other outfit colours in a pose view", "palette", "body_side", {"_image": str(other)}, same))
    if exposed is not None:
        out.append(("legs exposed that the reference's skirt hides", "occlusion", "body_front", {"_image": str(exposed)}, same))
    if sleeves is not None:
        out.append(("sleeves the reference does not have", "arm_colour", "body_front", {"_image": str(sleeves)}, same))
    if "body_front" in by_name and "body_side" in by_name:
        out.append(("front view submitted as the side view", "view_angle", "body_side",
                    {"_image": str(base / by_name["body_front"]["file"])}, same))
    if front_back is not None:
        out.append(("front-only details on a back view", "front_on_back", "body_back", {"_image": str(front_back)}, same))
    if stumps is not None:
        out.append(("hands without separate fingers", "hands", "body_front", {"_image": str(stumps)}, same))
    front = by_name.get("body_front") or {}
    if any("hand" in v for v in front.get("visible", [])) and (front.get("keypoints") or {}).get("body"):
        out.append(("hands painted into mittens", "hands", "body_front", {}, mittens(front)))
    if source_style is not None:
        out.append(("source-style input as target style", "style", "body_front", {"_image": str(source_style)}, same))
    return [c for c in out if c[2] in by_name]


def main(argv=None):
    import gate as gatemod

    ap = argparse.ArgumentParser()
    ap.add_argument("refset", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--other", type=Path, help="a different design of the character (another outfit), for identity cases")
    ap.add_argument("--source-style", type=Path, help="an image in the source style, for the style case")
    ap.add_argument("--exposed", type=Path, help="a front where clothing the reference keeps closed is opened, for the occlusion case")
    ap.add_argument("--sleeves", type=Path, help="a front whose arms wear sleeves the reference lacks, for the arm colour case")
    ap.add_argument("--stumps", type=Path, help="a front whose hands are fists or stumps, for the open-hand case")
    ap.add_argument("--front-back", type=Path, help="a back view that shows front-only items, for the front-on-back case")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--inventory", type=Path, help="inventory JSON; adds per-view object checks")
    ap.add_argument("--footwear", help="inventory name of the footwear, for the object-removed case")
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--corpus-outfit", default="default")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    src = json.loads(a.refset.read_text())
    base = a.refset.parent
    by_name = {e["name"]: e for e in src["images"]}
    a.out.mkdir(parents=True, exist_ok=True)
    entries = []
    for e in src["images"]:   # originals first, so cross-view and identity refer to the real front
        e = {k: v for k, v in e.items() if k != "candidates"}
        Image.open(base / e["file"]).save(a.out / e["file"])
        entries.append(e)
    plan = []
    for i, (case, target, name, over, fn) in enumerate(cases(by_name, base, a.other, a.footwear, a.source_style, a.exposed, a.sleeves, a.stumps, a.front_back)):
        e = copy.deepcopy({k: v for k, v in by_name[name].items() if k != "candidates"})
        img = _load(over.get("_image") or (base / e["file"]))
        if over.get("_image"):
            img = img.resize(tuple(e["camera"]["size"]), Image.Resampling.LANCZOS)
        fake = f"bad{i:02d}"
        fn(img).save(a.out / f"{fake}.png")
        if "_pose_from" in over:
            e["keypoints"] = by_name[over["_pose_from"]]["keypoints"] if over["_pose_from"] in by_name else None
            e["pose"] = by_name.get(over["_pose_from"], e)["pose"]
        for key, value in over.items():
            if key.startswith("_"):
                continue
            if key == "camera":
                e["camera"] = {**e["camera"], **value}
            else:
                e[key] = value
        e.update(name=fake, file=f"{fake}.png")
        entries.append(e)
        plan.append((case, target, name, fake))
    doc = {**src, "images": entries}
    (a.out / "refset.json").write_text(json.dumps(doc, indent=1))
    import build
    g = gatemod.Gate(device=a.device, vlm_context=build.gpu_lease if a.device == "cuda" else None,
                     corpus=a.corpus, corpus_outfit=a.corpus_outfit)
    res = g.evaluate(a.out / "refset.json", a.input, json.loads(a.inventory.read_text()) if a.inventory else None)
    g.close()
    rows = []
    for case, target, name, fake in plan:
        orig = res["results"][name][0]["checks"].get(target)
        bad = res["results"][fake][0]["checks"].get(target)
        rows.append({"case": case, "check": target, "original": orig and orig["ok"],
                     "known_bad": bad and bad["ok"], "bad_value": bad and bad.get("value"),
                     "why": bad and bad.get("why"),
                     "caught": bool(bad) and not bad["ok"]})
    (a.out / "knownbad.json").write_text(json.dumps({"rows": rows, "gate": res}, indent=1))
    for r in rows:
        print(f"{r['case']:45s} {r['check']:14s} original={r['original']} known_bad={r['known_bad']} caught={r['caught']}")


if __name__ == "__main__":
    main()
