"""Reference-image sets for 3D character modelling: the spec, style definitions and per-image jobs.

The spec (`workflows/artpipe/refset/modelsheet.json`) says WHAT each image shows: camera, pose,
expression, outfit, lighting, background, what must be visible and which consistency group it
belongs to. A style definition (`workflows/artpipe/refset/styles/*.json`) says how it should look:
engine, prompt facts, shading rules and optional LoRAs. Both are data; a new image or a new
style is a new JSON entry or file, not code.

This module turns (spec image, style, character facts) into a plain Artpipe visual job, renders
the whole-body control skeleton from refrig, and post-processes outputs onto the shared scale.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import refrig

ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = ROOT / "workflows/artpipe/refset/modelsheet.json"
STYLE_DIR = ROOT / "workflows/artpipe/refset/styles"
SPEC_SCHEMA = "artpipe.refset.v1"
STYLE_SCHEMA = "artpipe.refstyle.v1"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
STYLE_KEYS = {"schema", "name", "summary", "engine", "steps", "loras", "view_lora", "sheet_lora", "convert", "facts",
              "shading", "avoid", "proportions", "checks"}
FRAMINGS = ("full_body", "head", "hand", "foot", "item", "swatch")
# Which generated image each framing draws its identity from (the canonical front comes first).
SOURCE = {"full_body": "body_front", "head": "head_front", "hand": "body_front", "foot": "body_front",
          "item": "body_front", "swatch": "body_front"}


# The style words describe an anime face. Without a description the edit model also made dark skin light, old people young, and
# a robot and a fox human. A general sentence ("skin colour, age and material stay") changed nothing, and one that named dark
# skin as an example gave everyone dark skin. Words that fit the one picture kept all 14 characters.
DESCRIBE = ("Describe who or what this character is, for an artist who must draw the same one from another side. One plain "
            "sentence of at most 40 words: kind of being (person, robot, puppet, animal, creature), apparent age, body "
            "build, exact skin, fur or surface colour, hair and facial hair with colour, head and face shape, markings. "
            "Say only what is visible. Leave out clothes, carried things, pose, background and art style.")


def _json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_spec(path=None) -> dict:
    spec = _json(path or SPEC_PATH)
    if spec.get("schema") != SPEC_SCHEMA:
        raise ValueError(f"refset spec must have schema {SPEC_SCHEMA}")
    seen = set()
    for image in spec["images"]:
        name = image["name"]
        if name in seen:
            raise ValueError(f"duplicate refset image {name}")
        seen.add(name)
        if image["camera"]["framing"] not in FRAMINGS:
            raise ValueError(f"{name}: framing must be one of {FRAMINGS}")
        group = image.get("consistency")
        if group is not None and group not in spec["consistency"]:
            raise ValueError(f"{name}: unknown consistency group {group}")
    return spec


def load_style(style) -> dict:
    """A style file path, a bare style name from the styles folder, or an inline dict."""
    if isinstance(style, dict):
        doc = dict(style)
    else:
        path = Path(style)
        if not path.suffix and not path.exists():
            path = STYLE_DIR / f"{style}.json"
            if not path.is_file():
                raise ValueError(f"style {style!r} is unknown, use one of {', '.join(sorted(p.stem for p in STYLE_DIR.glob('*.json')))}")
        doc = _json(path)
    if doc.get("schema") != STYLE_SCHEMA:
        raise ValueError(f"style must have schema {STYLE_SCHEMA}")
    extra = set(doc) - STYLE_KEYS
    if extra:
        raise ValueError(f"unknown style fields {sorted(extra)}")
    for key in ("name", "engine", "facts"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            raise ValueError(f"style needs {key}")
    if doc["engine"] not in ("qwenedit", "klein"):
        raise ValueError("refset styles use an edit engine: qwenedit or klein")
    for item in doc.get("loras", []):
        if set(item) != {"file", "weight"}:
            raise ValueError("style loras need file and weight")
    refrig.proportions(doc.get("proportions"))
    return doc


def expand(spec: dict, *, items=(), layers=(), materials=()) -> list[dict]:
    """Concrete images: per-item, per-layer and per-material templates filled from caller lists."""
    lists = {"items": list(items), "layers": list(layers), "materials": list(materials)}
    for key, values in lists.items():
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} entries must be nonempty strings")
    out, generated = [], []
    used = {image["name"] for image in spec["images"] if not image.get("per")}
    for image in spec["images"]:
        per = image.get("per")
        if not per:
            out.append(image)
            continue
        for index, value in enumerate(lists[per]):
            slug = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:24] or f"n{index}"
            name = image["name"].format(item=slug, layer=slug, material=slug, index=index)
            entry = {k: v for k, v in image.items() if k != "per"}
            entry.update(name=name, subject=value)
            if per == "layers":
                entry["layers"] = lists["layers"][:index + 1]
            out.append(entry)
            generated.append(entry)
    reserved = {entry["name"] for entry in out}
    for entry in generated:
        base = name = entry["name"]
        if name in used:
            number = 2
            name = f"{base}_{number}"
            while name in used or name in reserved:
                number += 1
                name = f"{base}_{number}"
            entry["name"] = name
        used.add(name)
    return out


def select(images: list[dict], selectors=None) -> list[dict]:
    """Pick images by name, `group:NAME` or `tag:NAME`. The canonical sources are added first."""
    if not selectors:
        chosen = [i for i in images if "core" in i.get("tags", [])]
    else:
        chosen = []
        for sel in selectors:
            if sel.startswith("group:"):
                hits = [i for i in images if i["group"] == sel[6:]]
            elif sel.startswith("tag:"):
                hits = [i for i in images if sel[4:] in i.get("tags", [])]
            else:
                hits = [i for i in images if i["name"] == sel]
            if not hits:
                raise ValueError(f"refset selector {sel!r} matches no image")
            chosen += [h for h in hits if h not in chosen]
    by_name = {i["name"]: i for i in images}
    needed = []
    for image in chosen:
        src = SOURCE[image["camera"]["framing"]]
        chain = ["body_front"] + (["head_front"] if src == "head_front" else [])
        for name in chain:
            if name != image["name"] and by_name[name] not in chosen and by_name[name] not in needed:
                needed.append(by_name[name])
    ordered = needed + chosen
    rank = {"body_front": 0, "head_front": 1}
    return sorted(ordered, key=lambda i: rank.get(i["name"], 2))


def size_of(image: dict, spec: dict) -> tuple[int, int]:
    cam = image["camera"]
    w, h = cam.get("size") or spec["defaults"]["sizes"][cam["framing"]]
    return int(w), int(h)


def pose_of(image: dict, spec: dict):
    pose = image.get("pose", spec["defaults"]["pose"])
    return pose


def control(image: dict, spec: dict, props: dict | None = None):
    """(HxWx3 skeleton image, keypoint record) for images with a body or hand pose, else (None, None)."""
    pose = pose_of(image, spec)
    if pose is None or image["camera"]["framing"] in ("item", "swatch"):
        return None, None
    cam = image["camera"]
    size = size_of(image, spec)
    if "hand" in pose:
        world = refrig.hand_world(pose["hand"], pose["side"], props)
        record = refrig.project_hand(world, pose["side"], cam["yaw"], cam.get("pitch", 0.0), size=size)
    else:
        facts = pose.get("facts") or pose["skeleton"]
        world = refrig.solve(facts, props)
        focus = {"full_body": None, "head": "head", "foot": cam.get("subject", "l_foot")}[cam["framing"]]
        record = refrig.project(world, cam["yaw"], cam.get("pitch", 0.0), size=size,
                                figure_scale=spec["defaults"]["figure_scale"],
                                ground_ratio=spec["defaults"]["ground_ratio"], focus=focus,
                                margin=0.22 if focus == "head" else 0.12)
        if focus == "head":
            record = {k: v for k, v in record.items() if k not in ("l_hand", "r_hand", "foot")}
        if focus in ("l_foot", "r_foot"):
            record = {"foot": record["foot"], "body": record["body"], "size": record["size"],
                      "depth": record["depth"], "scale_px": record["scale_px"]}
    img = refrig.draw(record, size)
    return img, record


def _view_words(table: dict, yaw: float) -> str:
    key = str(int(round(yaw)) % 360)
    if key not in table:
        raise ValueError(f"no view words for yaw {yaw}")
    return table[key]


def prompt(image: dict, spec: dict, style: dict, *, roles: list[str], description: str = "",
           convert: bool = False) -> str:
    """Plain-language instruction from spec facts and style facts. `roles` name each input image."""
    facts = spec["facts"]
    cam = image["camera"]
    framing = cam["framing"]
    pose = pose_of(image, spec)
    lines = [" ".join(f"Image {i} is {role}." for i, role in enumerate(roles, 1))]
    if convert and style.get("convert"):
        lines.append(style["convert"])
    if framing == "item":
        lines.append(f"Draw only the {image['subject']} that the character in image 1 wears or carries, "
                     "removed from the character, at the same scale.")
    elif framing == "swatch":
        lines.append(f"Show only the material of the {image['subject']} from the character in image 1.")
    else:
        lines.append("Redraw the same character from image 1.")
    lines.append(facts["framing"][framing] + ".")
    if framing == "hand":
        side = "left" if pose["side"] == "l" else "right"
        lines.append(f"The character's {side} hand: {facts['hands'][pose['hand']]}, "
                     f"{_view_words(facts['hand_views'], cam['yaw'])}.")
    elif framing not in ("swatch",):
        lines.append(_view_words(facts["views"], cam["yaw"]).capitalize() + ".")
        if cam.get("pitch"):
            lines.append(facts["pitch"][str(int(cam["pitch"]))].capitalize() + ".")
    if framing == "full_body" and pose:
        name = pose.get("skeleton")
        if name in facts["poses"]:
            lines.append("Pose: " + facts["poses"][name] + ".")
    if "skeleton" in roles[-1]:
        lines.append(f"Match the body and finger positions of the pose skeleton in image {len(roles)} exactly; "
                     "do not draw the skeleton.")
    if framing not in ("item", "swatch", "hand", "foot"):
        outfit = image.get("outfit", spec["defaults"]["outfit"])
        text = facts["outfit"][outfit]
        if outfit == "layers":
            text = text.format(layers="; ".join(image["layers"]))
        lines.append(text[0].upper() + text[1:] + ".")
    if framing in ("head", "full_body"):
        expr = image.get("expression", spec["defaults"]["expression"])
        lines.append("Expression: " + facts["expressions"][expr] + ".")
    if description:
        lines.append("Character: " + description.strip().rstrip(".") + ".")
    if framing != "swatch":
        lines.append("Keep the same face, hair, outfit, colours, materials and accessories as image 1, "
                     "and keep every one-sided detail on the same side of the "
                     + ("picture as there." if "mirrored" in roles[0] else "body."))
    lines.append("Art style: " + style["facts"].rstrip(".") + ".")
    if style.get("shading"):
        lines.append("Shading: " + style["shading"].rstrip(".") + ".")
    lines.append("Lighting: " + facts["lighting"][image.get("lighting", spec["defaults"]["lighting"])] + ".")
    if framing != "swatch":
        lines.append("Background: " + facts["background"][image.get("background", spec["defaults"]["background"])] + ".")
    if style.get("avoid"):
        lines.append("Do not include: " + style["avoid"].rstrip(".") + ".")
    return " ".join(lines)


READ_SECONDS = 120     # an answer takes 1 to 2 seconds, and took 72 on a busy server
PLAN_SECONDS = 20      # for all pictures of one plan together


def reader() -> dict:
    """{"later"} with the endpoint that the run will ask, {} without a describe role, {"error", "fix"} when it cannot be used."""
    import art_config

    try:
        ep = art_config.resolve("describe")
        art_config.require_terms(ep)
    except art_config.ConfigProblem as exc:
        return {} if exc.code == "role_unset" else {"error": f"{exc.code}: {exc.fact}", "fix": exc.fix}
    except (OSError, ValueError, RuntimeError) as exc:
        return {"error": str(exc)[:200]}
    return {"later": f"{ep.get('name')} ({ep.get('model') or ep['type']})", "endpoint": ep}


def read_description(path, *, plan=False, wait=PLAN_SECONDS) -> dict:
    """What the configured describe role sees: {"text", "by"}. Empty when no role is set, {"error", "fix"} when it failed.

    The answer is kept by picture and endpoint, so the run uses the words that the plan showed. With `plan` the picture goes
    only to an endpoint recorded as free, and plan waits `wait` seconds. Otherwise {"later", "why"} names the endpoint that
    the run will ask."""
    import art_config
    import step_cache
    import vlm_client
    from paths import contained, runtime_home

    found = reader()
    if not found.get("later"):
        return found
    ep = found["endpoint"]
    try:
        by = ep.get("model") or ep["type"]
        # The address without user, password or query. The endpoint's key is not part of it either.
        url = urlsplit(ep.get("url") or "")
        where = [ep.get("name"), ep["type"], url.scheme, url.netloc.rpartition("@")[2].lower(), url.path.rstrip("/"), by]
        name = hashlib.sha256(json.dumps([step_cache.sha(Path(path)), where, DESCRIBE]).encode()).hexdigest()[:32]
        kept = contained(runtime_home, f"data/artpipe/cache/refset-description/{name}.json")
    except Exception as exc:      # the pictures can be made without it; plan and result say so
        return {"error": str(exc)[:200]}
    try:
        told = _json(kept)
        if isinstance(told, dict) and all(isinstance(told.get(key), str) and told[key] for key in ("text", "by")):
            return told
    except (OSError, ValueError):      # not read yet, or a broken file: read the picture
        pass
    if plan and (metered := art_config.metering(ep)["metered"]) is not False:
        why = "it is recorded as metered, so plan does not send the picture" if metered is True else (
            "whether it costs money per request is not recorded, so plan does not send the picture. If it is free, "
            f"./art config --set endpoints.{ep.get('name')}.metered=false --by caller lets plan show the sentence")
        return {"later": found["later"], "why": why}
    slow = {"later": found["later"], "why": f"it did not answer within the {PLAN_SECONDS} seconds that plan waits"}
    if plan and wait <= 0:
        return slow
    try:
        with vlm_client.use_role("describe", ep, within=wait if plan else None):
            text = " ".join(str(vlm_client.ask(DESCRIBE, [path], timeout=READ_SECONDS)).split())
    except Exception as exc:
        outcome = getattr(exc, "result", {}).get("outcome")
        if plan and outcome == "stalled":
            return {**slow, "unreachable": True}
        if plan and isinstance(exc, TimeoutError):
            return slow
        silent = outcome in ("request_failed", "stalled")
        return {"error": str(exc)[:200] or type(exc).__name__, **({"unreachable": True} if silent else {})}
    if not text:
        return {"error": "empty answer"}
    told = {"text": text[:600], "by": by}
    part = kept.with_name(f"{kept.name}.{os.getpid()}.part")
    try:
        kept.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(told), encoding="utf-8")
        os.replace(part, kept)
    except OSError:      # the words are not kept, and the run reads the picture again
        with contextlib.suppress(OSError):
            part.unlink()
    return told


def unread_note(told) -> str | None:
    """Why no words were read and what to do, or None when there are words or the run will read them."""
    if told.get("text") or told.get("later"):
        return None
    why = "no describe role is set"
    if told.get("error"):      # a configuration problem comes with its fix, and then nothing was asked
        why = f"the describe role {'cannot be used' if told.get('fix') else 'gave no answer'} ({told['error']})"
    fix = f", or {told['fix']}" if told.get("fix") else ""
    return (f"without description the edit model can change skin colour, age or the kind of being, and {why}. Put one sentence "
            f"in description, such as \"an elderly Black woman with white curly hair\"{fix}")


# Side views of 14 characters, lightness of 100. Right faces were at most 5 lighter and, from the shading, up to 13 darker than
# in the source. Wrong ones were 11 to 56 lighter or 27 darker.
SKIN_LIGHTER, SKIN_DARKER = 10, 20


def cheek_colour(image, detection) -> list[float] | None:
    """Median CIELAB colour of the cheeks between nose and ears, or None when the face is not seen."""
    import cv2
    import numpy as np

    body = detection.get("body", {})
    rgb = np.asarray(image.convert("RGB"))
    h, w = rgb.shape[:2]
    found = []
    for side in "lr":
        ear, eye, nose = body.get(f"{side}_ear"), body.get(f"{side}_eye"), body.get("nose")
        if not (ear and eye and nose):
            continue
        reach = math.hypot(ear[0] - nose[0], ear[1] - nose[1])
        # On a front view the cheek lies between nose and ear, a little below; the same point is on the cheek of a profile.
        x, y, radius = (ear[0] + nose[0]) / 2, (ear[1] + nose[1]) / 2 + .12 * reach, max(2.0, .12 * reach)
        disc = np.zeros((h, w), np.uint8)
        cv2.circle(disc, (round(x), round(y)), round(radius), 1, -1)
        if disc.any():
            found.append(rgb[disc > 0])
    if not found:
        return None
    lab = cv2.cvtColor(np.concatenate(found)[None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[0]
    return [round(float(v), 1) for v in np.median(lab, 0)]


def view_lora_prompt(style: dict, image: dict) -> str | None:
    """The view LoRA's own trigger words for this camera, if the style names a view LoRA table."""
    lora = style.get("view_lora")
    if not lora or "prompt" not in lora or image["camera"]["framing"] in ("item", "swatch", "hand"):
        return None
    cam = image["camera"]
    az = lora["azimuth"].get(str(int(round(cam["yaw"])) % 360))
    el = lora["elevation"].get(str(int(cam.get("pitch", 0))))
    dist = lora["distance"][cam["framing"]]
    if az is None or el is None:
        return None
    return lora["prompt"].format(azimuth=az, elevation=el, distance=dist)


def job(image: dict, spec: dict, style: dict, *, refs: list[tuple[str, str]], seed: int,
        description: str = "", use_view_lora: bool = False, convert: bool = False) -> dict:
    """A plain edit job for visual.visual. refs: [(path, role)], identity source first, skeleton last.

    `convert` leads with the style's conversion sentence: used where the input's own rendering
    must be replaced (the canonical front and head)."""
    text = prompt(image, spec, style, roles=[role for _, role in refs], description=description, convert=convert)
    loras = [dict(x) for x in style.get("loras", [])]
    trigger = view_lora_prompt(style, image) if use_view_lora else None
    if trigger:
        loras.append({"file": style["view_lora"]["file"], "weight": style["view_lora"]["weight"]})
        text = trigger + ". " + text
    j = {"kind": "edit", "engine": style["engine"], "input": refs[0][0], "_in_place": False,
         "prompt": text, "seed": int(seed), "size": list(size_of(image, spec))}
    if len(refs) > 1:
        j["references"] = [path for path, _ in refs[1:]]
    if style.get("steps"):
        j["steps"] = int(style["steps"])
    if loras:
        j["loras"] = loras
    return j


# ---------------------------------------------------------------------------
# Post-processing and derived files
# ---------------------------------------------------------------------------

def flat_background(rgba):
    """Set every border-connected background pixel to the single median border colour, so a
    cropped and re-planted figure carries no visible box of its original backdrop or shadow."""
    import numpy as np
    from checks import figure as fig

    arr = np.array(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return arr
    _, mask, bg = fig.extract_foreground(arr)
    if bg is None:
        return arr
    arr[~mask] = (*bg, 255)
    return arr


def trim_alpha(alpha):
    """Clear the faint matte tail (below-half alpha more than 1 px outside the solid figure); see
    transform.trim_alpha."""
    import transform
    return transform.trim_alpha(alpha, 128, 1)


def on_background(img, rgb):
    """Composite a cut-out RGBA image onto the flat spec background. Returns (opaque image, alpha)
    where alpha is the figure mask (None when the image carried no transparency)."""
    from PIL import Image

    img = img.convert("RGBA")
    # Matting leaves the interior at 254 and specks at 1-5: snap both, so only the true edge stays
    # soft (a near-opaque interior reads as an edge halo everywhere to the alpha checks).
    alpha = trim_alpha(img.getchannel("A").point(lambda v: 255 if v >= 250 else (0 if v <= 5 else v)))
    if alpha.getextrema()[0] >= 250:
        return img, None
    img.putalpha(alpha)
    flat = Image.new("RGBA", img.size, (*rgb, 255))
    flat.alpha_composite(img)
    return flat, alpha


def place_full_body(rgba, size, spec, *, scale: float | None = None):
    """Plant a full-body output on the shared canvas: ground line and centre axis, and the shared
    figure height for standing views. ROM poses pass the canonical front's raw-to-final `scale`
    so a crouch stays crouched. Returns (rgba, raw_info, final_info, scale_used)."""
    import design_views
    import transform

    rgba = flat_background(rgba)
    w, h = size
    fig_h = int(round(h * spec["defaults"]["figure_scale"]))
    ground = int(round(h * spec["defaults"]["ground_ratio"]))
    if scale is None:
        out, raw, final = design_views.normalize_figure(rgba, (w, h), figure_height_px=fig_h,
                                                        ground_y_px=ground, center_x_px=w // 2)
        used = fig_h / raw["height_px"] if raw.get("height_px") else 1.0
        return out, raw, final, used
    cleaned, mask, bg = design_views.extract_foreground(rgba)
    raw = design_views.silhouette_info(mask)
    if raw["empty"]:
        return rgba, raw, raw, scale
    x0, y0, x1, y1 = (int(v) for v in raw["bbox"])
    nw, nh = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    if nw > w - 4 or nh > ground - 2:
        shrink = min((w - 4) / nw, (ground - 2) / nh)
        nw, nh, scale = max(1, round(nw * shrink)), max(1, round(nh * shrink)), scale * shrink
    out, _ = transform.fit_rgba(
        cleaned, (w, h), content=[x0, y0, x1, y1], size=[nw, nh], axis=float(raw["axis_x"]), at_x=w / 2,
        ground=float(ground), clamp=[0, None], background=[*map(int, bg), 255] if bg else "transparent",
        composite="replace" if bg else "over")
    _, fmask, _ = design_views.extract_foreground(out)
    return out, raw, design_views.silhouette_info(fmask), scale


def palette(rgba, k: int = 8, seed: int = 0) -> list[dict]:
    """Oklab k-means palette of the foreground: [{hex, share}] sorted by share."""
    import numpy as np

    import design_views

    _, mask, _ = design_views.extract_foreground(rgba)
    px = rgba[..., :3][mask].reshape(-1, 3)
    if len(px) == 0:
        return []
    rng = np.random.default_rng(seed)
    sample = px[rng.choice(len(px), size=min(len(px), 20000), replace=False)]
    lab = design_views.srgb_to_oklab(sample.reshape(-1, 1, 3)).reshape(-1, 3)
    k = min(k, len(lab))
    centres = lab[rng.choice(len(lab), size=k, replace=False)]
    for _ in range(25):
        labels = np.argmin(((lab[:, None] - centres[None]) ** 2).sum(-1), 1)
        centres = np.array([lab[labels == c].mean(0) if (labels == c).any() else centres[c] for c in range(k)])
    labels = np.argmin(((lab[:, None] - centres[None]) ** 2).sum(-1), 1)
    out = []
    for c in range(k):
        members = sample[labels == c]
        if len(members) == 0:
            continue
        rgb = np.median(members, 0).astype(int)
        out.append({"hex": "#%02x%02x%02x" % tuple(rgb), "share": round(len(members) / len(sample), 4)})
    return sorted(out, key=lambda r: -r["share"])


def palette_image(rows: list[dict], path: Path, width: int = 768, height: int = 96) -> Path:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height + 24), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    x = 0
    for row in rows:
        w = max(1, round(width * row["share"]))
        draw.rectangle([x, 0, x + w, height], fill=row["hex"])
        draw.text((x + 3, height + 6), row["hex"], fill=(20, 20, 20))
        x += w
    img.save(path)
    return path


def guide_sheet(items: list[tuple[str, Path]], guides: dict, size, spec, path: Path) -> Path:
    """Body views side by side with horizontal guide lines at the given fractions of figure height."""
    import compose

    return compose.guide_sheet(items, guides, size, spec, path)


def head_box(record: dict, size) -> list[int] | None:
    """Head crop box [x0, y0, x1, y1] in a full-body image from its requested keypoints."""
    body = record.get("body") if record else None
    if not body:
        return None
    w, h = size
    nose, neck = body[0], body[1]
    top = record.get("guides", {}).get("head_top")
    if top is None:
        return None
    head = (neck[1] - top)
    cx = (body[16][0] + body[17][0]) / 2 if body[16] and body[17] else nose[0]
    half = head * 0.85
    box = [cx - half, top - head * 0.25, cx + half, top - head * 0.25 + 2 * half]
    return [max(0, round(box[0])), max(0, round(box[1])), min(w, round(box[2])), min(h, round(box[3]))]


def is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def sheet_job(spec: dict, style: dict, *, ref: str, seed: int, description: str = "") -> dict:
    """One turnaround-sheet edit (front, side, back on one canvas) with the style's sheet LoRA."""
    sheet = style["sheet_lora"]
    facts = spec["facts"]
    text = " ".join([
        "Image 1 is the character reference.", sheet["prompt"],
        facts["outfit"]["reference"][0].upper() + facts["outfit"]["reference"][1:] + ".",
        "Expression: " + facts["expressions"]["neutral"] + ".",
        ("Character: " + description.strip().rstrip(".") + ".") if description else "",
        "Keep the same face, hair, outfit, colours, materials and accessories as image 1, and keep every "
        "one-sided detail on the same side of the body.",
        "Art style: " + style["facts"].rstrip(".") + ".",
        ("Shading: " + style["shading"].rstrip(".") + ".") if style.get("shading") else "",
        "Lighting: " + facts["lighting"]["flat_delit"] + ".",
        "Background: " + facts["background"]["plain"] + ".",
        ("Do not include: " + style["avoid"].rstrip(".") + ".") if style.get("avoid") else ""])
    j = {"kind": "edit", "engine": style["engine"], "input": ref, "_in_place": False,
         "prompt": " ".join(text.split()),
         "seed": int(seed), "size": list(sheet["size"]),
         "loras": [dict(x) for x in style.get("loras", [])] + [{"file": sheet["file"], "weight": sheet["weight"]}]}
    if style.get("steps"):
        j["steps"] = int(style["steps"])
    return j


def split_figures(rgba, expected: int = 3, min_share: float = 0.01):
    """Figures of a sheet, left to right, as RGBA crops on the sheet's background colour.

    Columns with no foreground separate figures; detached bits join the figure whose columns they
    overlap. Returns [] when the count differs from `expected`, so a broken sheet never becomes views.
    """
    import numpy as np

    import design_views

    cleaned, mask, bg = design_views.extract_foreground(rgba)
    cols = mask.any(0)
    runs, start = [], None
    for x, on in enumerate(list(cols) + [False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x))
            start = None
    total = mask.sum()
    runs = [r for r in runs if mask[:, r[0]:r[1]].sum() >= min_share * total]
    if len(runs) != expected:
        return []
    h = rgba.shape[0]
    out = []
    for x0, x1 in runs:
        pad = 8
        a, b = max(0, x0 - pad), min(rgba.shape[1], x1 + pad)
        crop = cleaned[:, a:b].copy()
        m = mask[:, a:b]
        fill = np.array([*(bg or (230, 230, 230)), 255], np.uint8)
        crop[~m] = fill
        out.append(crop)
    return out


BODY18 = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
FOOT6 = ("l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel")
ARM_JOINTS = ("shoulder", "elbow", "wrist")


def hand_patches(record: dict, height_px: float, side_px: int = 1024):
    """Crop boxes and masks for a close-up pass over each requested hand.

    The box is 0.22 of the figure height, centred just past the wrist along the forearm; the mask is
    a disc over the hand with room for the fingers. Returns {side: (box, mask bool side_px²)}."""
    import numpy as np
    from PIL import Image, ImageDraw

    body = {n: record["body"][i] for i, n in enumerate(BODY18)}
    out = {}
    for s in "lr":
        el, wr = np.asarray(body[f"{s}_elbow"][:2], float), np.asarray(body[f"{s}_wrist"][:2], float)
        d = (wr - el) / max(1e-6, float(np.linalg.norm(wr - el)))
        c, half = wr + 0.035 * height_px * d, 0.11 * height_px
        box = tuple(int(round(v)) for v in (c[0] - half, c[1] - half, c[0] + half, c[1] + half))
        k = side_px / (box[2] - box[0])
        hc = (wr + 0.035 * height_px * d - np.asarray(box[:2])) * k
        r = 0.06 * height_px * k   # the hand with room for open fingers; wider redraws the hair behind
        m = Image.new("L", (side_px, side_px), 0)
        ImageDraw.Draw(m).ellipse([hc[0] - r, hc[1] - r, hc[0] + r, hc[1] + r], fill=255)
        out[s] = (box, np.asarray(m) > 0)
    return out


def paste_patch(img, patch, box, mask, feather: int = 6):
    """Paste an edited close-up back into its box via unified `repaint.paste_patch`."""
    import repaint

    return repaint.paste_patch(img, patch, box, mask, feather=feather)


def arm_skin(rgb, body: dict, height_px: float, tolerance: float = 3.0, ref=None, min_sat: float = 0.5):
    """Pixels coloured like the figure's own upper arms (Oklab a,b ×100 within `tolerance`, and at least
    half as saturated, which keeps white and grey fabric out). `ref` gives the arm colour instead of
    sampling it from `rgb`. Returns (mask, arm colour), or None if the upper arms are not found."""
    import numpy as np
    from PIL import Image, ImageDraw

    import design_views

    lab = design_views.srgb_to_oklab(np.ascontiguousarray(rgb[..., :3]).reshape(-1, 1, 3)).reshape(
        rgb.shape[0], rgb.shape[1], 3)[..., 1:] * 100
    refs = [] if ref is None else [ref]
    for s in "lr":
        sh, el = body.get(f"{s}_shoulder"), body.get(f"{s}_elbow")
        if ref is None and sh and el:
            sh, el = np.asarray(sh, float), np.asarray(el, float)
            m = Image.new("L", (rgb.shape[1], rgb.shape[0]), 0)
            ImageDraw.Draw(m).line([tuple(sh + 0.25 * (el - sh)), tuple(sh + 0.85 * (el - sh))], fill=255,
                                   width=max(2, int(0.012 * height_px)))
            refs.append(np.median(lab[np.asarray(m) > 0], 0))
    if not refs:
        return None
    ref = np.median(refs, 0)
    return ((np.linalg.norm(lab - ref, axis=-1) <= tolerance) &
            (np.linalg.norm(lab, axis=-1) >= min_sat * np.linalg.norm(ref))), ref


def input_record(det: dict, record: dict):
    """Requested keypoints for a front taken as it is: every joint the detector found on the input,
    the rig's elsewhere."""
    body = det["body"]
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in record.items()}
    out["body"] = [[float(body[n][0]), float(body[n][1])] if n in body else list(p)
                   for n, p in zip(BODY18, record["body"])]
    if record.get("foot"):
        out["foot"] = [list(body[n]) if n in body else list(p) for n, p in zip(FOOT6, record["foot"])]
    out.pop("l_hand", None)
    out.pop("r_hand", None)
    out["kept_from_input"] = sorted(body)
    return out


def arms_edit_plan(det: dict, record: dict, size, height_px: float, rgb=None):
    """Mask and requested keypoints for re-posing only the arms of an approved front.

    `det` is the detection on the planted input ({"body": {name: (x, y)}}), `record` the rig's
    projected target pose. The mask covers the current and the target arms and hands; the
    requested pose takes the arms from the rig and everything else (head, hips, legs, feet) from
    the input, because the edit keeps those pixels. With the input's pixels (`rgb`), the current
    arms are masked by their own skin colour, lateral to the shoulders, instead of a wide band: a
    band over the torso and hair makes the edit redraw them with hard seams. Returns (mask, record,
    old-arms-only mask or None)."""
    import numpy as np
    from PIL import Image, ImageDraw
    from scipy import ndimage

    body = det["body"]
    W, H = size
    found = arm_skin(rgb, body, height_px) if rgb is not None else None
    skin, colour = found if found else (None, None)
    target = {n: record["body"][i] for i, n in enumerate(BODY18)}
    cur = Image.new("L", tuple(size), 0)      # where the current arms and hands can be
    hidden = Image.new("L", tuple(size), 0)   # where hidden hands can be
    tgt = Image.new("L", tuple(size), 0)      # where the new arms and hands go
    dc, dt = ImageDraw.Draw(cur), ImageDraw.Draw(tgt)
    shoulders = [body[f"{s}_shoulder"][0] for s in "lr" if body.get(f"{s}_shoulder")]
    centre = float(np.mean(shoulders)) if len(shoulders) == 2 else W / 2
    half = min(abs(x - centre) for x in shoulders) if len(shoulders) == 2 else 0.0
    # The arms lie outside the shoulders; the chest and neck between them stay.
    lateral = np.broadcast_to(np.abs(np.arange(W) - centre) > half - 0.015 * height_px, (H, W))
    for side in ("l", "r"):
        sh, el, wr = (body.get(f"{side}_{j}") for j in ARM_JOINTS)
        if wr is None and sh and el:
            # Hands hidden in folds or against the clothing: the detector cannot place them, so cover
            # the whole zone a hanging forearm and hand can occupy below the elbow.
            wr = (el[0] + 0.7 * (el[0] - sh[0]), el[1] + 0.7 * (el[1] - sh[1]))
            cx, cy = el[0] + 0.55 * (el[0] - sh[0]), el[1] + 0.55 * (el[1] - sh[1])
            r = int(0.085 * height_px)
            dc.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
            ImageDraw.Draw(hidden).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        pts = [tuple(map(float, p)) for p in (sh, el, wr) if p]
        if len(pts) >= 2:
            dc.line(pts, fill=255, width=max(4, int((0.08 if skin is not None else 0.06) * height_px)))
        if pts:
            x, y = pts[-1]
            r = int(0.05 * height_px)
            dc.ellipse([x - r, y - r, x + r, y + r], fill=255)
        tpts = [tuple(map(float, target[f"{side}_{j}"][:2])) for j in ARM_JOINTS]
        dt.line(tpts, fill=255, width=max(4, int((0.045 if skin is not None else 0.06) * height_px)))
        x, y = tpts[-1]
        r = int(0.05 * height_px)
        dt.ellipse([x - r, y - r, x + r, y + r], fill=255)
    cur_m = np.asarray(cur) > 0
    if skin is not None:
        # Hidden hands sit in shade and against the clothing: match them more loosely.
        loose, _ = arm_skin(rgb, body, height_px, tolerance=5.0, ref=colour, min_sat=0.3)
        cur_m = (cur_m & skin & lateral) | ((np.asarray(hidden) > 0) & loose & lateral)
    tgt_m = np.asarray(tgt) > 0
    mask = ndimage.binary_dilation(cur_m | tgt_m, iterations=6)
    # Where the old arms were and the new ones are not: skin left here after the edit is a ghost arm.
    old_only = cur_m & ~ndimage.binary_dilation(tgt_m, iterations=12) if skin is not None else None
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in record.items()}
    out["body"] = [list(p) for p in record["body"]]
    for i, n in enumerate(BODY18):
        if not any(n.endswith(j) for j in ARM_JOINTS) and n in body:
            out["body"][i] = [float(body[n][0]), float(body[n][1])]
    if record.get("foot"):
        out["foot"] = [list(body[n]) if n in body else list(p) for n, p in zip(FOOT6, record["foot"])]
    out.pop("l_hand", None)
    out.pop("r_hand", None)
    out["kept_from_input"] = sorted(n for n in body if not any(n.endswith(j) for j in ARM_JOINTS))
    out["arm_colour"] = None if colour is None else [float(v) for v in colour]
    return mask, out, old_only


def leftover_arms(rgb, old_only, colour, height_px: float):
    """Share of the old arms' area (outside the new arms) still coloured like the input's arms."""
    if old_only is None or not old_only.any() or colour is None:
        return None
    skin, _ = arm_skin(rgb, {}, height_px, ref=colour)
    return float(skin[old_only].mean())
