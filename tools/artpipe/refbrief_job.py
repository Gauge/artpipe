"""Generation inputs from a character brief: role-labelled reference images and the targets as text.

Used by refset's front step (`brief` input) so a view is made from the brief rather than one image.
Each image is told which roles it gives and which of its traits to ignore; the measured targets
(items, palette, proportions) and the style, render, lighting and expression text go in the prompt.
"""

from __future__ import annotations

from pathlib import Path
import re

import refbrief

WORDS = {"art_style": "art style", "render_look": "rendering and shading", "face": "face", "skin_tone": "skin tone",
         "hair": "hairstyle", "lighting": "lighting", "outfit": "outfit", "accessories": "accessories",
         "colours": "colours", "proportions": "body proportions", "body_shape": "body shape", "pose": "pose",
         "expression": "facial expression"}
# Traits an image must not pass on when another image gives them.
GUARDED = ("art_style", "render_look", "pose", "outfit", "colours", "proportions", "face", "hair")
HUES = ((15, "red"), (45, "orange"), (70, "yellow"), (160, "green"), (235, "teal"), (285, "blue"),
        (320, "purple"), (350, "pink"), (360, "red"))


def colour_name(lab) -> str:
    """Plain words for a CIE Lab colour: lightness plus hue, or a grey."""
    import math

    L, a, b = lab
    chroma = math.hypot(a, b)
    if L >= 93 and chroma < 15:
        return "warm off-white" if b > 3 else "off-white"
    light = ("near-black" if L < 15 else "very dark" if L < 30 else "dark" if L < 45 else "" if L < 70
             else "light" if L < 88 else "very pale")
    if chroma < 8:
        hue = "grey" if light != "near-black" else ""
    else:
        h = math.degrees(math.atan2(b, a)) % 360
        hue = next(name for limit, name in HUES if h < limit)
        if chroma < 18:
            hue = "greyish " + hue
    return " ".join(w for w in (light, hue) if w) or "black"


def _view_file(doc, home, ref, view):
    views = doc["references"][ref].get("views") or {}
    if view is None and len(views) == 1:
        view = next(iter(views))
    rec = views.get(view) or {}
    return (home / rec["file"]) if rec.get("file") else None, rec.get("label")


def sources(doc, home: Path, view: str = "front") -> list[dict]:
    """Reference images for a VIEW: [{path, ref, roles, ignore}], the pose or outfit source first.

    Every non-rejected role whose image shows this view (or has a single view) contributes its
    reference view once; expression-only and notes-only images are left out (their crops are
    added separately as close-ups)."""
    out = {}
    for r in doc["roles"]:
        if r.get("status") == "rejected" or r["role"] in ("notes",):
            continue
        path, label = _view_file(doc, home, r["ref"], r.get("view"))
        if path is None or (label not in (view, None, "unknown") and r["role"] in ("outfit", "accessories", "colours",
                                                                                  "proportions", "body_shape", "pose")):
            continue
        rec = out.setdefault(str(path), {"path": str(path), "ref": r["ref"], "roles": [],
                                         "ignore": list(doc["references"][r["ref"]].get("ignore") or [])})
        if r["role"] not in rec["roles"]:
            rec["roles"].append(r["role"])
    items = [v for v in out.values() if set(v["roles"]) - {"expression"}]
    first = lambda v: (0 if {"pose", "outfit"} & set(v["roles"]) else 1)
    return sorted(items, key=first)


def crops(doc, home: Path) -> dict:
    """Close-up crops by role: {"face": path, "expression": path, "style:hair": path, ...}."""
    out = {}
    for r in doc["roles"]:
        if r.get("status") == "rejected":
            continue
        files = (doc.get("targets", {}).get(r["id"]) or {}).get("files") or {}
        if r["role"] in ("face", "expression") and files.get("face"):
            out.setdefault(r["role"], str(home / files["face"]))
        if r["role"] in ("art_style", "render_look"):
            for k, v in files.items():
                if k.startswith("style:") and k != "style:face":
                    out.setdefault(k, str(home / v))
    return out


def image_roles(images: list[dict]) -> list[str]:
    """One sentence per image: what to take from it and what not to copy."""
    given = {r for im in images for r in im["roles"]}
    lines = []
    for im in images:
        own = [WORDS[r] for r in im["roles"] if r in WORDS]
        skip = [WORDS[r] for r in GUARDED if r in given and r not in im["roles"]]
        extra = list(dict.fromkeys(skip + [WORDS.get(w, w) for w in im.get("ignore") or []
                                           if w not in im["roles"]]))
        text = "the character reference for its " + ", ".join(own) + " only"
        if extra:
            text += "; do not copy its " + ", ".join(extra)
        lines.append(text)
    return lines


def _text(doc, role):
    for r in doc["roles"]:
        if r["role"] == role and r.get("status") != "rejected":
            d = ((doc.get("targets", {}).get(r["id"]) or {}).get("values") or {}).get("description")
            if isinstance(d, dict):
                d = d.get("text")
            if d:   # the background is a view setting, not a character trait
                keep = [x for x in re.split(r"(?<=\.)\s+", d.strip()) if "background" not in x.lower()]
                return " ".join(keep).strip().rstrip(".") or None
    return None


def targets(doc, view: str = "front", hex_codes: bool = True, expression: str | None = None) -> list[str]:
    """The brief's measured targets as plain sentences."""
    merged = doc.get("merged") or {}
    lines = []
    items = []
    for r in doc["roles"]:
        if r["role"] in ("outfit", "accessories") and r.get("status") != "rejected":
            _, label = _view_file(doc, Path("."), r["ref"], r.get("view"))
            if label in (view, None, "unknown"):
                items += [i for i in r.get("items") or [] if i not in items and i not in (r.get("ignore") or [])]
    if items:
        lines.append("Outfit and accessories, each clearly visible: " + ", ".join(items))
    pal = merged.get("palette") or {}
    if pal:
        lines.append("Colours: " + "; ".join(
            f"{k} {colour_name(v['lab'])}" + (f" ({v['hex']})" if hex_codes else "") for k, v in pal.items()))
    heads = (((merged.get("proportions") or {}).get("proportions") or {}).get("values") or {}).get("heads")
    if heads:
        lines.append(f"Proportions: the figure is about {heads:.1f} heads tall, as in the design sheet")
    for role, label in (("art_style", "Art style"), ("render_look", "Rendering"), ("lighting", "Lighting"),
                        ("expression", "Expression")):
        t = expression.rstrip(".") if role == "expression" and expression else _text(doc, role)
        if t:
            lines.append(f"{label}: {t}")
    return lines


def front_prompt(doc, roles: list[str], *, view_words: str, framing: str, background: str,
                 skeleton: bool = False, view: str = "front", hex_codes: bool = True, extra: str = "",
                 expression: str | None = None) -> str:
    """The instruction for one view made from the brief. `roles` names each input image in order;
    `expression` replaces the brief's expression text (a neutral base view)."""
    lines = [" ".join(f"Image {i} is {role}." for i, role in enumerate(roles, 1))] if roles else []
    lines.append("Draw this one character: " + framing.rstrip(".") + ".")
    lines.append(view_words[0].upper() + view_words[1:].rstrip(".") + ", standing upright.")
    if skeleton:
        lines.append(f"Match the body position of the pose skeleton in image {len(roles)}; do not draw the skeleton.")
    lines += [t + "." for t in targets(doc, view, hex_codes, expression)]
    if extra:
        lines.append(extra.strip().rstrip(".") + ".")
    lines.append("Background: " + background.rstrip(".") + ".")
    lines.append("Do not include: text, logos, labels, other people, a second view, cast shadows.")
    return " ".join(lines)


def arm_facts(doc, view: str = "front", conf: float = 0.3) -> dict:
    """Pose facts for a rig skeleton from the brief's pose role on VIEW: each arm's angle below
    horizontal, shoulder to wrist, as `l_arm_angle` / `r_arm_angle` (refrig.pose_rotations). Empty
    when the brief has no confident arm points for that view."""
    import math

    import refpose

    for r in doc.get("roles") or []:
        if r.get("role") != "pose" or r.get("status") == "rejected" or r.get("view") not in (view, None):
            continue
        pts = (((doc.get("targets") or {}).get(r["id"]) or {}).get("values") or {}).get("points")
        if not pts:
            continue
        out = {}
        for s in "lr":
            a, w = pts[refpose.BODY[f"{s}_shoulder"]], pts[refpose.BODY[f"{s}_wrist"]]
            if min(a[2], w[2]) >= conf and abs(w[0] - a[0]) + abs(w[1] - a[1]) > 0:
                out[f"{s}_arm_angle"] = round(math.degrees(math.atan2(w[1] - a[1], abs(w[0] - a[0]))), 1)
        return out
    return {}


def hand_crops(doc, home: Path, out: Path, view: str = "front", conf: float = 0.3) -> dict:
    """{side: square crop of that hand in the brief's pose source} for a close-up hand pass: 0.22 of
    the figure height, centred just past the wrist along the forearm (refset.hand_patches)."""
    import numpy as np
    from PIL import Image

    import refbrief_image as ri
    import refpose

    for r in doc.get("roles") or []:
        if r.get("role") != "pose" or r.get("status") == "rejected" or r.get("view") not in (view, None):
            continue
        pts = (((doc.get("targets") or {}).get(r["id"]) or {}).get("values") or {}).get("points")
        path, _ = _view_file(doc, home, r["ref"], r.get("view"))
        if not pts or path is None:
            continue
        with Image.open(path) as im:
            src = im.convert("RGBA")
        box = ri.bbox(np.asarray(src)[..., 3] >= 128)
        if box is None:
            continue
        hgt = box[3] - box[1]
        flat = Image.new("RGB", src.size, (255, 255, 255))
        flat.paste(src, mask=src.getchannel("A"))
        res = {}
        for s in "lr":
            el, wr = pts[refpose.BODY[f"{s}_elbow"]], pts[refpose.BODY[f"{s}_wrist"]]
            if min(el[2], wr[2]) < conf:
                continue
            e, w = np.asarray(el[:2], float), np.asarray(wr[:2], float)
            c = w + 0.035 * hgt * (w - e) / max(1e-6, float(np.linalg.norm(w - e)))
            half = 0.11 * hgt
            crop = flat.crop(tuple(int(round(v)) for v in (c[0] - half, c[1] - half, c[0] + half, c[1] + half)))
            out.mkdir(parents=True, exist_ok=True)
            res[s] = out / f"brief_hand_{s}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(res[s])
        return res
    return {}


def load(path):
    """(doc, home) for a brief folder or brief.json path."""
    return refbrief.load(path), refbrief.brief_path(path).parent
