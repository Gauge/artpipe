"""Element discovery for layering: find scene elements and figure parts as soft visible masks.

One `segment.segment_batch` call per batch of images (one model load, one GPU lease) asks for the scene
vocabulary, the profile's part phrases and any caller elements together. Results are filtered (score,
size, duplicates), parts are assigned to the figure that contains them and split by side, and each
element gets a role, group and schema part.

Profiles:
- `coarse`: scene elements plus the main figure parts (hair, face, arms, legs; the rest of the figure is
  `body`).
- `rig`: the rig schema (`layerset.RIG_PARTS`) for every figure: hair back, side and front, face, ears,
  eyes, brows, mouth, neck, torso, arms split at the elbow, hands, legs, feet, clothing.

The default engine is SAM 3 (`segment.DEFAULT_ENGINE`); `ENGINES` lists the ones this module can drive.

Subjects outside the vocabulary (`fallback="auto"`): a salient foreground (the picture's own alpha, else a
whole-picture cutout) that the found elements leave largely unexplained, or no element at all, triggers a
second SAM 3 pass with generic phrases (`GENERIC`); foreground still unexplained becomes `subject` elements
from the saliency mask. `vision=True` first asks the configured vision endpoint for the picture's elements as
short nouns and adds them as phrases. Every row records its `source`: vocabulary, caller, vision, generic or
saliency.
"""

from __future__ import annotations

import re

from pathlib import Path

ENGINES = ("sam3",)
# Parts asked beside the caller's words when a thing is taken apart (`layer_parts`), kept here because planning has no OpenCV.
# What a part is called matters little: canvases that agree on a shape do.
PARTS = ("handle", "knob", "hinge", "door", "window", "glass pane", "lid", "wheel", "spoke", "hub", "roof", "frame", "cushion", "leg",
         "arm", "drawer", "shelf", "strap", "buckle", "clasp", "blade", "cloth", "lamp shade", "dial", "chimney", "awning", "sign", "plank")
BODY = ("head", "hair", "face", "eye", "eyebrow", "nose", "mouth", "ear", "neck", "torso", "arm", "sleeve", "hand", "leg", "foot", "paw",
        "tail", "whiskers", "wing", "beak", "horn", "hat", "glasses", "collar", "scarf", "coat", "shirt", "dress", "trousers", "skirt",
        "shoe", "glove", "belt", "bag", "strap")          # the same for a person or an animal
AT_ONCE = 4          # things in one job of the segmenter
PROFILES = ("coarse", "rig")
MIN_SHARE = 0.002        # elements smaller than this share of the canvas are dropped (false positives)
MIN_PART_SHARE = 0.0003  # parts may be small (an eye)
CERTAIN = 0.2             # least share of a found mask's area the segmenter must be sure of
CERTAIN_AROUND = 0.7      # the same for one that spans over AROUND of width and height; a room's walls had 0.55, things 0.9
AROUND = 0.9
SPLIT_JOIN = 2            # px: pieces of one scene element closer than twice this stay together
TOUCH_PX = 20             # unexplained salient pixels touching a figure before they join it
SHRED_SHARE = 0.15        # a piece of a part smaller than this share of its largest piece is a shred
TYPE_MARGIN = 0.3         # an animal word must beat the person word by this to type a figure as an animal. For robots it
#                           led by up to .14, while on real animals the person word was not found at all
# Part words meant for people, renamed on an animal figure (a dog's paws are not hands).
ANIMAL_PARTS = {"hand": "paw", "arm": "foreleg", "hair": "fur", "foot": "hind_paw"}
SAME_IOU = 0.6           # two vocabulary words claiming the same pixels: keep the higher score
GROUP_INSIDE = 0.8       # a candidate holding two or more others (each this much inside it) ...
GROUP_COVER = 0.6        # ... that cover this share of it is a merged group of them: dropped
INSIDE = 0.6             # share of a part that must lie in a figure to belong to it
FALLBACKS = ("auto", "off")
UNEXPLAINED = 0.35       # share of the salient foreground no element covers that triggers the fallback
UNEXPLAINED_MIN = 0.02   # ... when it is also at least this share of the canvas
SALIENT_ENGINE = "feynobg"
GENERIC = {"subject": ["main subject"], "object": ["object", "foreground object"]}
TILE_OVERLAP = 0.25      # tiles (2x2) overlap by this share of a tile
TILE_MAX = 0.25          # a tile row covering more of its tile is a large thing: the full view keeps it
TILE_EDGE = 3            # px: a tile row touching an inner tile edge is cut off there and dropped
TILE_SAME = 0.5          # IoU at which a tile row is the same thing as another row
SOURCES = {"s.": "vocabulary", "p.": "vocabulary", "c.": "caller", "v.": "vision", "t.": "prompt", "g.": "generic"}
# Words in a generation prompt that describe the picture, not a thing in it (`prompt_nouns`).
PROMPT_STOP = {"style", "view", "background", "lighting", "light", "outline", "outlines", "colour", "colours",
               "color", "colors", "shading", "subject", "centred", "centered", "isolated", "render", "quality",
               "detailed", "detail", "shot", "photo", "photograph", "painting", "illustration", "art", "anime",
               "vector", "cel", "realistic", "photoreal", "masterpiece", "resolution", "composition", "focus",
               "palette", "texture", "brushwork", "lines", "line", "sharp", "soft", "plain", "whole", "single",
               "full", "body", "frame", "scene", "atmosphere", "mood", "daylight", "sunlight", "depth", "field",
               "top", "bottom", "side", "front", "back", "left", "right", "middle", "centre", "center", "corner"}
PROMPT_SPLIT = r"\b(?:and|with|holding|carrying|wearing|beside|behind|near|under|over|on|in|at|from|of|by|next to|" \
               r"in front of|sitting|standing|walking|running|lying|leaning|looking)\b"
VISION_PROMPT = ("List the separate things in this picture that an artist could cut out onto their own layers "
                 "(people, animals, plants, objects). Leave out sky, ground, floor, walls and the background. "
                 "For each say stratum front if it covers another thing, back if covered, or none if neither, both, or unclear. "
                 "Give part and parent only if known. Return JSON "
                 '{"parts":[{"name":"short noun","stratum":"front|back|none","part":null,"parent":null}]}.')
MAX_NOUNS = 12

# Scene vocabulary: element name -> (role, phrases). Sky, ground and walls stay in the background layer.
SCENE = {
    "figure": ("figure", ["person", "character", "human figure"]),
    "animal": ("figure", ["animal", "creature"]),
    "tree": ("element", ["tree"]),
    "building": ("element", ["building", "house"]),
    "plant": ("element", ["potted plant", "plant", "bush"]),
    "lamp": ("element", ["lantern", "lamp", "street lamp"]),
    "furniture": ("element", ["chair", "table", "bench"]),
    "vehicle": ("element", ["car", "vehicle", "boat", "cart"]),
    "rock": ("element", ["rock", "boulder"]),
    "sign": ("element", ["sign", "signboard"]),
    "container": ("element", ["box", "barrel", "crate", "basket"]),
    "fence": ("element", ["fence"]),
}
SHADOW = ("shadow", ["shadow on the ground", "cast shadow"])

# Coarse figure parts: name -> (phrases, split by side).
COARSE_PARTS = {
    "hair": (["hair"], False),
    "face": (["face"], False),
    "arm": (["arm"], True),
    "hand": (["hand"], True),
    "leg": (["leg"], False),
}
# Rig parts: schema id (or side-less stem) -> phrases. Sided stems are split into _l / _r.
RIG_PHRASES = {
    "hair_back": ["back hair", "long hair behind the body"],
    "hair_front": ["bangs", "front hair fringe"],
    "hair_side": ["side hair lock"],
    "face_base": ["face"],
    "ear": ["ear"],
    "eye_white": ["white of the eye", "sclera"],
    "iris": ["iris", "pupil"],
    "brow": ["eyebrow"],
    "lid_upper": ["upper eyelid", "eyelashes"],
    "mouth_inside": ["open mouth"],
    "nose": ["nose"],
    "neck": ["neck"],
    "torso": ["torso"],
    "top": ["shirt", "jacket", "top"],
    "bottom": ["skirt", "trousers", "shorts"],
    "upper_arm": ["upper arm"],
    "forearm": ["forearm"],
    "hand": ["hand"],
    "leg": ["leg"],
    "foot": ["foot", "shoe", "boot"],
    "accessory": ["hat", "bag", "necklace"],
}
SIDED = {"ear", "eye_white", "iris", "brow", "lid_upper", "upper_arm", "forearm", "hand", "leg", "foot", "hair_side",
         "arm"}


def _layer_name(text, fallback):
    """Caller text as a layer and file name."""
    from paths import layer_label

    return layer_label(text, "-")[:48] or fallback


def vocabulary(profile="coarse", elements=None, shadows=True, *, explicit_roles=None) -> dict:
    """{key: {"phrases": [...]}} for one segment entry, plus a parallel {key: (kind, name, role)} map."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    parts, kinds = {}, {}
    for name, (role, phrases) in SCENE.items():
        parts[f"s.{name}"] = {"phrases": phrases}
        kinds[f"s.{name}"] = ("scene", name, role)
    if shadows:
        parts["s.cast_shadow"] = {"phrases": SHADOW[1]}
        kinds["s.cast_shadow"] = ("scene", "cast_shadow", "shadow")
    table = {k: v[0] for k, v in COARSE_PARTS.items()} if profile == "coarse" else RIG_PHRASES
    for name, phrases in table.items():
        parts[f"p.{name}"] = {"phrases": phrases}
        kinds[f"p.{name}"] = ("part", name, "part")
    for i, el in enumerate(elements or []):
        spec = {"prompt": el} if isinstance(el, str) else dict(el)
        name = _layer_name(spec.pop("name", None) or spec.get("prompt") or "", f"element_{i}")
        if f"c.{name}" in parts:
            name = f"{name}_{i}"
        if explicit_roles is not None and spec.get("role"):
            explicit_roles.add(f"c.{name}")
        parts[f"c.{name}"] = spec
        kinds[f"c.{name}"] = ("scene", name, spec.pop("role", "element") if isinstance(spec, dict) else "element")
    return parts, kinds


def _components_by_side(mask, figure_box):
    """Split a part mask into the figure's own left and right (image right is the figure's left)."""
    import numpy as np
    from scipy import ndimage

    labels, n = ndimage.label(mask > 0.5)
    cx = (figure_box[0] + figure_box[2]) / 2
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)
    for i in range(1, n + 1):
        comp = labels == i
        xs = np.nonzero(comp)[1]
        target = left if xs.mean() >= cx else right
        grown = ndimage.binary_dilation(comp, iterations=2)
        target[grown] = np.maximum(target[grown], mask[grown])
    return {"l": left, "r": right}


def _leg_pair(legs, figure_box):
    """Use the relative upper ends when two substantial legs fall on the same side of the figure box."""
    import numpy as np
    from scipy import ndimage

    if len(legs) == 1:
        index, mask = legs[0]
        labels, count = ndimage.label(mask > 0.5)
        if count != 2:
            return {}
        legs = [(index, np.where(ndimage.binary_dilation(labels == k, iterations=2) & ((labels == 0) | (labels == k)),
                                 mask, 0)) for k in (1, 2)]
    if len(legs) != 2:
        return {}
    (first, a), (second, b) = legs
    if _iou(a, b) > 0.2:
        return {}
    ay, ax = np.nonzero(a > 0.5)
    by, bx = np.nonzero(b > 0.5)
    if min(len(ax), len(bx)) < 0.35 * max(len(ax), len(bx)) or not len(ax) or not len(bx):
        return {}
    x0, y0, x1, y1 = figure_box
    middle = (x0 + x1) / 2
    if (ax.mean() >= middle) != (bx.mean() >= middle) or abs(int(ay.min()) - int(by.min())) > 0.25 * (y1 - y0):
        return {}

    def upper_x(x, y):
        return float(x[y <= y.min() + 0.2 * np.ptp(y)].mean())

    difference = upper_x(ax, ay) - upper_x(bx, by)
    if abs(difference) < 0.04 * (x1 - x0):
        return {}
    sides = ("leg_l", "leg_r") if difference > 0 else ("leg_r", "leg_l")
    pieces = {first: {sides[0]: a}}
    pieces.setdefault(second, {})[sides[1]] = b
    return pieces


def _box(mask):
    import numpy as np

    m = mask > 0.5
    ys = np.flatnonzero(m.any(axis=1))
    if not len(ys):
        return None
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    xs = np.flatnonzero(m[y0:y1].any(axis=0))
    return [int(xs[0]), y0, int(xs[-1]) + 1, y1]


def assemble(doc, masks, kinds, *, profile="coarse", size, instances=None, explicit_roles=()):
    """Turn one segment result into element rows: {name, role, kind, part, side, score, mask (float HxW), figure}.

    `instances` ({key: [(float mask, score)]}, from segment's separate instances) turns a word or part found as two
    or more things into one candidate per thing, so four chairs are four rows and each figure's hands go to that
    figure; each keeps its own detection score."""
    import numpy as np
    import layerset

    w, h = size
    total = float(w * h)
    found = []
    for p in doc["parts"]:
        key = p["name"]
        if not p.get("found") or key not in masks or key not in kinds:
            continue
        kind, name, role = kinds[key]
        many = (instances or {}).get(key) or []
        word = float(p.get("confidence") or 0.0)
        for m, score in (many if len(many) >= 2 else [(masks[key], word)]):
            share = float((m > 0.5).sum()) / total
            if share < (MIN_PART_SHARE if kind == "part" else MIN_SHARE):
                continue
            found.append({"key": key, "kind": kind, "name": name, "role": role, "mask": m,
                          "role_source": "caller" if key in explicit_roles else "word" if key[:2] in ("s.", "p.") else "default",
                          "score": word if score is None else float(score), "segment_layer": p.get("layer"),
                          **{k: p[k] for k in ("stratum", "part", "parent") if p.get(k) is not None}})
    # Duplicates keep the more confident outline within each role source.
    scene = sorted((f for f in found if f["kind"] == "scene"), key=lambda f: -f["score"])
    kept = []
    for f in scene:
        same = [k for k in kept if _iou(f["mask"], k["mask"]) >= SAME_IOU]
        if not same:
            kept.append({**f, "_words": {f["key"]: f["score"]}})
        else:
            same[0]["_words"].setdefault(f["key"], f["score"])
            if f["role_source"] == "caller" and same[0]["role_source"] != "caller":
                same[0].update(f)
    kept = [f for f in kept if not _is_group(f, kept)]
    for f in kept:      # typed per thing, after merged groups are gone
        words = f.pop("_words")
        if f["role"] == "figure":
            f["figure_type"] = figure_type(words)
            if f["figure_type"] == "person" and f["key"] == "s.animal":
                f["name"] = "figure"    # a robot that the word "animal" fits a little better is no animal_body
    figures = [f for f in kept if f["role"] == "figure"]
    # A cast shadow is kept only where it lies on the ground around a figure's feet, outside the figure.
    for f in [f for f in kept if f["role"] == "shadow"]:
        zone = np.zeros(f["mask"].shape, bool)
        for fig in figures:
            box = _box(fig["mask"])
            if box is None:
                continue
            fh, fw = box[3] - box[1], box[2] - box[0]
            y0, y1 = int(box[3] - 0.12 * fh), int(min(h, box[3] + 0.12 * fh))
            x0, x1 = int(max(0, box[0] - 0.4 * fw)), int(min(w, box[2] + 0.4 * fw))
            zone[y0:y1, x0:x1] = True
            zone &= ~(fig["mask"] > 0.5)
        f["mask"] = f["mask"] * zone
        if float((f["mask"] > 0.5).sum()) / total < MIN_SHARE:
            kept = [k for k in kept if k is not f]      # by identity: rows of one word compare equal up to the mask
    rows = []
    for i, f in enumerate(kept):
        name = f["name"] if sum(1 for k in kept if k["name"] == f["name"]) == 1 else f"{f['name']}_{i}"
        f["name"] = name
        rows.append({**f, "figure": None, "part": f.get("part"), "side": None, "box": _box(f["mask"])})
    # Parts belong to the figure holding most of them; a figure with parts gets a `body` remainder.
    parts, human_legs = [], {}
    for f in [f for f in found if f["kind"] == "part"]:
        best, share = None, 0.0
        area = float((f["mask"] > 0.5).sum())
        for fig in figures:
            inside = float(((f["mask"] > 0.5) & (fig["mask"] > 0.5)).sum()) / max(area, 1.0)
            if inside > share:
                best, share = fig, inside
        if best is None or share < INSIDE:
            continue
        clipped = np.minimum(f["mask"], np.clip(best["mask"] * 1.5, 0, 1))
        stem = f["name"]
        if best.get("figure_type") == "animal":
            stem = ANIMAL_PARTS.get(stem, stem)
        if stem == "leg" and best.get("figure_type") == "person":
            human_legs.setdefault(best["name"], []).append((len(parts), clipped))
        parts.append((f, best, stem, clipped))
    paired = {}
    for figure in figures:
        if legs := human_legs.get(figure["name"]):
            paired.update(_leg_pair(legs, _box(figure["mask"])))
    human_sides = {}
    for i, (f, best, stem, clipped) in enumerate(parts):
        pieces = paired.get(i)
        if pieces is None:
            pieces = ({f"{stem}_{s}": m for s, m in _components_by_side(clipped, _box(best["mask"])).items()}
                      if stem in SIDED or f["name"] in SIDED else {stem: clipped})
        for pname, m in pieces.items():
            m, shred = _drop_shreds(m)
            if float((m > 0.5).sum()) / total < MIN_PART_SHARE:
                continue
            pid = layerset.schema_part(pname)
            if profile == "coarse" and stem == "face":
                pid = "face_base"
            full = pname if len(figures) == 1 else f"{best['name']}.{pname}"
            rows.append({"key": f["key"], "kind": "part", "name": full.replace(".", "_"), "role": "part", "role_source": "word",
                         "mask": m, "score": f["score"], "figure": best["name"], "part": f.get("part") or pid, "rank": layerset.schema_rank(stem),
                         "parent": f.get("parent") or best["name"], "stratum": f.get("stratum", "none"),
                         "side": pname[-1] if pname[-2:] in ("_l", "_r") else None, "box": _box(m),
                         "segment_layer": f["segment_layer"], **({"shreds": shred} if shred else {})})
            if best.get("figure_type") == "person" and stem in SIDED:
                human_sides.setdefault((best["name"], pname), []).append(rows[-1])
    # Two masks can both lie to one side of the body centre. If the attachments
    # did not resolve them, neither has a reliable claim to that rig slot.
    for matches in human_sides.values():
        if len(matches) > 1:
            for row in matches:
                row.update(name=row["name"][:-2] + "_side_unsure", side=None, part=None)
    # Several finds can land on one name, such as the front and hind left leg of an animal. Layer names are unique.
    taken = {r["name"] for r in rows}
    seen = set()
    for r in rows:
        name, n = r["name"], 2
        if name in seen:
            while f"{name}_{n}" in taken:
                n += 1
            r.update(name=f"{name}_{n}", was=name)  # layer_build reports it
            taken.add(r["name"])
        seen.add(r["name"])
    return rows


def _is_group(f, rows):
    """True when `f` holds two or more other rows of its role (one word found the things merged, another apart)."""
    import numpy as np

    m = f["mask"] > 0.5
    fb = _box(f["mask"])
    if fb is None:
        return False
    fx0, fy0, fx1, fy1 = fb
    m_crop = m[fy0:fy1, fx0:fx1]
    area = int(m_crop.sum())
    members = []
    for r in rows:
        if r is f or r["role"] != f["role"]:
            continue
        rb = r.get("box") or _box(r["mask"])
        if rb is None or rb[2] <= fx0 or fx1 <= rb[0] or rb[3] <= fy0 or fy1 <= rb[1]:
            continue
        o = r["mask"] > 0.5
        n = int(o[rb[1]:rb[3], rb[0]:rb[2]].sum())
        if not (0 < n < GROUP_INSIDE * area):
            continue
        ox0, oy0, ox1, oy1 = max(fx0, rb[0]), max(fy0, rb[1]), min(fx1, rb[2]), min(fy1, rb[3])
        if int((o[oy0:oy1, ox0:ox1] & m[oy0:oy1, ox0:ox1]).sum()) >= GROUP_INSIDE * n:
            members.append(o[fy0:fy1, fx0:fx1])
    return len(members) >= 2 and int((np.any(members, axis=0) & m_crop).sum()) >= GROUP_COVER * area


def _drop_uncertain(rows):
    """A word that fits nothing in the picture still gets a faint, torn mask, which would fall apart into ragged
    layers. Such a scene element stays in the background, unless the caller asked for it. One that reaches round the whole
    picture, like the walls of a room found as "building", is the background and has to be surer. Returns [{"name", "certain"}]."""
    import numpy as np

    keep, facts = [], []
    for r in rows:
        if r["role"] == "element" and r.get("kind") == "scene" and r.get("source") != "caller":
            certain = float((r["mask"] > .8).sum()) / max(1, int((r["mask"] > .2).sum()))
            ys, xs = np.nonzero(r["mask"] > .5)
            around = len(xs) > 0 and min(np.ptp(xs) / r["mask"].shape[1], np.ptp(ys) / r["mask"].shape[0]) > AROUND
            if certain < (CERTAIN_AROUND if around else CERTAIN):
                facts.append({"name": r["name"], "certain": round(certain, 3), "score": r.get("score")})
                continue
        keep.append(r)
    rows[:] = keep
    return facts


def _drop_shreds(mask):
    """Keep the pieces of a part mask of at least SHRED_SHARE of its largest piece; the shreds fall back to the
    figure's body. Returns (mask, {"pieces", "px"} dropped or None)."""
    import numpy as np
    from scipy import ndimage

    hard = mask > 0.5
    labels, n = ndimage.label(hard, structure=np.ones((3, 3)))
    if n < 2:
        return mask, None
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    small = [k + 1 for k in range(n) if sizes[k] < SHRED_SHARE * sizes.max()]
    if not small:
        return mask, None
    drop = np.isin(labels, small)
    zone = ndimage.binary_dilation(drop, iterations=2) & ~ndimage.binary_dilation(hard & ~drop, iterations=1)
    return np.where(zone, 0, mask).astype(np.float32), {"pieces": len(small), "px": int(drop.sum())}


def figure_type(words):
    """`person` or `animal` from the scene words that found one figure ({key: score}): animal only when an
    animal word beats every person word by TYPE_MARGIN, since SAM 3 also calls robots, chibi and cat-eared people animals."""
    person = max((v for k, v in words.items() if k == "s.figure"), default=0.0)
    animal = max((v for k, v in words.items() if k == "s.animal"), default=0.0)
    return "animal" if animal > person + TYPE_MARGIN else "person"


def _iou(a, b):
    import numpy as np

    a, b = a > 0.5, b > 0.5
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / union if union else 0.0


def discover(images, *, profile="coarse", elements=None, shadows=True, out_root, engine="sam3", priority=1,
             predictor=None, fallback="auto", vision=False, salient=None, nouns=None, instances=False,
             prompts=None, image_elements=None, tiles=False):
    """Discover elements in each image (list of paths). Returns [{"elements": rows, "segment": doc,
    "discovery": facts}] per image. `instances` asks the segmenter for separate things of one word (`assemble`).
    `prompts` (one text or None per image: the picture's own generation prompt) adds its nouns as source `prompt`
    (`prompt_nouns`); `image_elements` (one list per image) adds caller elements for that image only.

    All images share one model load per pass. Masks are float arrays in [0, 1] (the engine's soft probability).
    `salient(images) -> [mask]` and `nouns(images) -> [(nouns, fact)]` replace the cutout and vision calls (tests).
    `tiles` adds a second pass on 2x2 overlapping tiles, each enlarged to the picture's size, for small and
    crowded things (`merge_tiles`).
    """
    import numpy as np

    if engine not in ENGINES:
        raise ValueError(f"discovery engine must be one of {ENGINES}")
    if fallback not in FALLBACKS:
        raise ValueError(f"fallback must be one of {FALLBACKS}")
    out_root = Path(out_root)
    facts = [{"fallback": {"mode": fallback}} for _ in images]
    per_parts, per_kinds, per_explicit = [], [], []
    listed = (nouns or vision_nouns)(images) if vision else [([], None)] * len(images)
    for i, (found_nouns, fact) in enumerate(listed):
        own = list(image_elements[i] or []) if image_elements else []
        explicit = set()
        parts, kinds = vocabulary(profile, list(elements or []) + own, shadows, explicit_roles=explicit)
        per_explicit.append(explicit)
        extra_p, extra_k = _noun_entries(found_nouns, parts)
        text = prompts[i] if prompts else None
        said = prompt_nouns(text) if text else []
        prompt_p, prompt_k = _noun_entries(said, {**parts, **extra_p}, prefix="t.")
        per_parts.append({**parts, **extra_p, **prompt_p})
        per_kinds.append({**kinds, **extra_k, **prompt_k})
        if vision:
            facts[i]["vision"] = {"nouns": list(extra_k and [k[1] for k in extra_k.values()]), **(fact or {})}
        if text:
            facts[i]["prompt"] = {"nouns": said, "new": [k[1] for k in prompt_k.values()]}
    docs = _segment_pass(images, per_parts, out_root, engine=engine, priority=priority, predictor=predictor,
                         instances=instances)
    results = []
    for i, (doc, masks, *inst) in enumerate(docs):
        rows = assemble(doc, masks, per_kinds[i], profile=profile, size=tuple(doc["size"]),
                        instances=inst[0] if inst else None, explicit_roles=per_explicit[i])
        for row in rows:
            row["source"] = SOURCES.get(row["key"][:2], "vocabulary")
        if unsure := _drop_uncertain(rows):
            facts[i]["uncertain"] = {"rule": f"sure on less than {CERTAIN:.0%} of its area ({CERTAIN_AROUND:.0%} for what surrounds the "
                                              "whole picture): left in the background", "dropped": unsure}
        shreds = [{"part": r["name"], **r.pop("shreds")} for r in rows if r.get("shreds")]
        if shreds:
            facts[i]["shreds"] = {"rule": f"pieces under {SHRED_SHARE:.0%} of the part's largest piece join the body",
                                  "dropped": shreds}
        results.append({"elements": rows, "segment": doc, "discovery": facts[i]})
    if fallback != "off":
        _fallback(results, images, out_root, engine=engine, priority=priority, predictor=predictor,
                  instances=instances, profile=profile, salient=salient)
    if tiles:
        _tile_pass(results, images, out_root, profile=profile, elements=elements, shadows=shadows, engine=engine,
                   priority=priority, predictor=predictor, fallback=fallback, salient=salient,
                   instances=instances, image_elements=image_elements)
    return results


def tile_boxes(w, h, overlap=TILE_OVERLAP):
    """Four (x0, y0, x1, y1) tiles of a w x h picture, 2x2, neighbours overlapping by `overlap` of a tile."""
    tw, th = round(w / (2 - overlap)), round(h / (2 - overlap))
    return [(x, y, x + tw, y + th) for y in (0, h - th) for x in (0, w - tw)]


def merge_tiles(rows, tile_results, boxes, size):
    """Add small things found on tiles to the full view's rows; returns the names added.

    Tile element and figure rows go back to canvas size. A row touching an inner tile edge (cut off) or covering
    over TILE_MAX of its tile (a large thing the full view keeps) is dropped; rows from overlapping tiles that are
    one thing (IoU >= TILE_SAME) keep the more confident; a row the full view already has (IoU >= TILE_SAME) is
    not added. Added rows keep their role and get source `tile:<source>`."""
    import numpy as np
    from PIL import Image

    w, h = size
    kept = []
    for (x0, y0, x1, y1), res in zip(boxes, tile_results):
        tw, th = x1 - x0, y1 - y0
        inner = np.zeros((th, tw), bool)
        if x0 > 0:
            inner[:, :TILE_EDGE] = True
        if x1 < w:
            inner[:, -TILE_EDGE:] = True
        if y0 > 0:
            inner[:TILE_EDGE, :] = True
        if y1 < h:
            inner[-TILE_EDGE:, :] = True
        for r in res["elements"]:
            if r.get("role") not in ("element", "figure"):
                continue
            small = np.asarray(Image.fromarray(np.asarray(r["mask"], np.float32)).resize((tw, th), Image.BOX))
            b = small > 0.5
            if not b.any() or (b & inner).any() or b.sum() > TILE_MAX * tw * th:
                continue
            mask = np.zeros((h, w), np.float32)
            mask[y0:y1, x0:x1] = small
            kept.append({**r, "mask": mask, "box": _box(mask), "source": f"tile:{r.get('source', 'vocabulary')}",
                         "figure": None, "parent": None})
    merged = []
    for r in sorted(kept, key=lambda r: -(r.get("instance_score") or r.get("score") or 0.0)):
        if not any(_iou(r["mask"], m["mask"]) >= TILE_SAME for m in merged):
            merged.append(r)
    added = []
    for r in merged:
        if any(o.get("role") in ("element", "figure") and _iou(r["mask"], o["mask"]) >= TILE_SAME for o in rows):
            continue
        rows.append(r)
        added.append(r)
    _unique_names(rows)
    return [r["name"] for r in added]


def _tile_pass(results, images, out_root, **kw):
    from PIL import Image

    tile_dir = Path(out_root) / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    paths, where = [], []
    for i, image in enumerate(images):
        with Image.open(image) as im:
            im = im.convert("RGBA") if im.mode in ("RGBA", "LA") else im.convert("RGB")
            boxes = tile_boxes(*im.size)
            for k, box in enumerate(boxes):
                p = tile_dir / f"{i:03d}_t{k}.png"
                im.crop(box).resize(im.size, Image.LANCZOS).save(p)
                paths.append(str(p))
            where.append((boxes, im.size))
    own = kw.pop("image_elements")
    found = discover(paths, out_root=tile_dir / "find", image_elements=[e for e in (own or []) for _ in range(4)] or None,
                     **kw)
    for i, (res, (boxes, size)) in enumerate(zip(results, where)):
        added = merge_tiles(res["elements"], found[4 * i:4 * i + 4], boxes, size)
        res["discovery"]["tiles"] = {"boxes": boxes, "added": added}


def _fallback(results, images, out_root, *, engine, priority, predictor, instances, profile, salient):
    fgs = (salient or _salient)(images, out_root / "salient", priority=priority)
    need = []
    for i, (res, fg) in enumerate(zip(results, fgs)):
        split = _split_instances(res["elements"])
        done = _complete_figures(res["elements"], fg)
        if split:
            res["discovery"]["split"] = split
            _unique_names(res["elements"])
        if done:
            res["discovery"]["completed"] = done
        share, unexplained = _unexplained(res["elements"], fg)
        fb = res["discovery"]["fallback"]
        fb.update(foreground=round(float((fg > 0.5).mean()), 4), unexplained=round(share, 3))
        empty = not any(r["role"] in ("figure", "element") for r in res["elements"])
        if empty or (share > UNEXPLAINED and float(unexplained.mean()) >= UNEXPLAINED_MIN):
            fb["reason"] = "no element found" if empty else "salient foreground unexplained"
            need.append(i)
    if need:
        gparts = {f"g.{k}": {"phrases": v} for k, v in GENERIC.items()}
        gkinds = {f"g.{k}": ("scene", k, "element") for k in GENERIC}
        second = _segment_pass([images[i] for i in need], [gparts] * len(need), out_root / "generic",
                               engine=engine, priority=priority, predictor=predictor, instances=instances)
        for i, (doc, masks, *inst) in zip(need, second):
            res, fg = results[i], fgs[i]
            _, unexplained = _unexplained(res["elements"], fg)
            added = []
            for cand in assemble(doc, masks, gkinds, profile=profile, size=tuple(doc["size"]),
                                 instances=inst[0] if inst else None):
                m = cand["mask"] > 0.5
                inside = float((m & unexplained).sum()) / max(1, int(m.sum()))
                if inside < 0.5 or any(_iou(cand["mask"], r["mask"]) >= SAME_IOU for r in res["elements"]):
                    continue
                cand["source"] = "generic"
                res["elements"].append(cand)
                unexplained = unexplained & ~m
                added.append(cand["name"])
            # What generic phrases still miss: connected salient regions become subject elements.
            added += _saliency_rows(res["elements"], fg, unexplained)
            share, _ = _unexplained(res["elements"], fg)
            _unique_names(res["elements"])
            res["discovery"]["fallback"].update(added=added, unexplained_after=round(share, 3))


def _segment_pass(images, per_parts, out_root, *, engine, priority, predictor, instances=False):
    """One segment_batch per alpha kind; returns [(doc, {key: float mask}, {key: [(float mask, score)]})] in
    image order (instance lists only for keys found as two or more things, and only with `instances`)."""
    import numpy as np
    from PIL import Image
    import segment

    batch = []
    for i, image in enumerate(images):
        with Image.open(image) as im:
            has_alpha = im.mode in ("RGBA", "LA") and im.getextrema()[-1][0] < 255
        batch.append({"image": str(image), "out": str(Path(out_root) / f"{i:03d}"), "parts": per_parts[i],
                      "_clip": "alpha" if has_alpha else "none"})
    results = [None] * len(images)
    # Opaque and transparent inputs need different foreground handling; run each kind as one batch.
    for clip in ("none", "alpha"):
        group = [b for b in batch if b["_clip"] == clip]
        if not group:
            continue
        docs = segment.segment_batch([{k: v for k, v in b.items() if k != "_clip"} for b in group], engine=engine,
                                     mask_mode="soft", overlap="allow", clip_foreground=clip, priority=priority,
                                     predictor=predictor, **({"instances": True} if instances else {}))
        for b, doc in zip(group, docs):
            masks, inst = {}, {}
            for p in doc["parts"]:
                if p.get("found") and p.get("mask"):
                    with Image.open(Path(b["out"]) / p["mask"]) as im:
                        masks[p["name"]] = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
                    if len(p.get("instances") or []) >= 2:
                        inst[p["name"]] = []
                        for row in p["instances"]:
                            with Image.open(Path(b["out"]) / row["mask"]) as im:
                                inst[p["name"]].append((np.asarray(im.convert("L"), dtype=np.float32) / 255.0,
                                                        row.get("score")))
            results[batch.index(b)] = (doc, masks, inst)
    return results


def _salient(images, workdir, *, priority=1, engine=SALIENT_ENGINE):
    """Foreground probability per image: its own alpha when it has transparency, else a whole-picture cutout."""
    import numpy as np
    from PIL import Image
    import cutout

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out, items, where = [None] * len(images), [], []
    for i, image in enumerate(images):
        with Image.open(image) as im:
            if im.mode in ("RGBA", "LA") and im.getextrema()[-1][0] < 255:
                out[i] = np.asarray(im.getchannel("A"), dtype=np.float32) / 255.0
                continue
        items.append({"input": str(image), "out_mask": str(workdir / f"{i:03d}.mask.png"), "despill": False})
        where.append(i)
    if items:
        cutout.extract_batch(items, engine=engine, priority=priority)
        for item, i in zip(items, where):
            with Image.open(item["out_mask"]) as im:
                out[i] = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return out


def _unexplained(rows, fg):
    """(share of the salient foreground no figure or element covers, bool mask of those pixels)."""
    import numpy as np

    fgb = fg > 0.5
    cover = np.zeros_like(fgb)
    for r in rows:
        if r["role"] in ("figure", "element", "part"):
            cover |= r["mask"] > 0.5
    left = fgb & ~cover
    return float(left.sum()) / max(1, int(fgb.sum())), left


def _split_instances(rows):
    """A vocabulary word can cover several separate objects (every plant in the picture): split a scene element
    into its separate pieces. Pieces joined through a figure stay one object (a tree the figure stands in front
    of). Returns [{"name", "pieces"}]."""
    import numpy as np
    from scipy import ndimage

    figures = [r["mask"] > 0.5 for r in rows if r["role"] == "figure"]
    bridge = np.any(figures, axis=0) if figures else None
    out, facts = [], []
    for r in rows:
        if r["role"] != "element" or r.get("kind") != "scene":
            out.append(r)
            continue
        m = r["mask"] > 0.5
        joined = m | ndimage.binary_dilation(bridge & ndimage.binary_dilation(m, iterations=3), iterations=3) \
            if bridge is not None else m
        labels, n = ndimage.label(ndimage.binary_dilation(joined, iterations=SPLIT_JOIN), structure=np.ones((3, 3)))
        pieces = [labels == k for k in range(1, n + 1)]
        pieces = [p & m for p in pieces if float((p & m).sum()) / m.size >= MIN_SHARE]
        if len(pieces) < 2:
            out.append(r)
            continue
        pieces.sort(key=lambda p: np.nonzero(p)[1].mean())
        for k, piece in enumerate(pieces, 1):
            soft = np.where(ndimage.binary_dilation(piece, iterations=SPLIT_JOIN + 1), r["mask"], 0).astype(np.float32)
            out.append({**r, "name": f"{r['name']}_{k}", "mask": soft, "box": _box(soft), "instance": k})
        facts.append({"name": r["name"], "pieces": len(pieces)})
    rows[:] = out
    return facts


def _complete_figures(rows, fg):
    """A figure phrase can leave out a tail, a held object or a sleeve. Salient pixels no row explains that touch
    a figure join it. Returns [{"figure", "px"}]."""
    import numpy as np
    from scipy import ndimage

    _, left = _unexplained(rows, fg)
    labels, n = ndimage.label(ndimage.binary_opening(left, iterations=2))
    facts = []
    for f in [r for r in rows if r["role"] == "figure"]:
        ring = ndimage.binary_dilation(f["mask"] > 0.5, iterations=2)
        for k in range(1, n + 1):
            comp = labels == k
            if (comp & ring).sum() < TOUCH_PX or comp.sum() < MIN_SHARE * comp.size:
                continue
            f["mask"] = np.maximum(f["mask"], (fg * ndimage.binary_dilation(comp, iterations=2)).astype(np.float32))
            labels[comp] = 0
            facts.append({"figure": f["name"], "px": int(comp.sum())})
        if any(x["figure"] == f["name"] for x in facts):
            f["box"] = _box(f["mask"])
    return facts


def _saliency_rows(rows, fg, unexplained):
    """Add each connected unexplained salient region of at least MIN_SHARE as a `subject` element."""
    import numpy as np
    from scipy import ndimage

    labels, n = ndimage.label(ndimage.binary_opening(unexplained, iterations=2))
    total = float(unexplained.size)
    added = []
    for k in range(1, n + 1):
        comp = labels == k
        if comp.sum() / total < max(MIN_SHARE, UNEXPLAINED_MIN / 2):
            continue
        grown = ndimage.binary_dilation(comp, iterations=3)
        mask = (fg * grown).astype(np.float32)
        rows.append({"key": "sal", "kind": "scene", "name": "subject", "role": "element", "mask": mask,
                     "score": float(fg[comp].mean()), "segment_layer": None, "figure": None, "part": None,
                     "side": None, "box": _box(mask), "source": "saliency", "role_source": "default"})
        added.append("subject")
    return added


def _unique_names(rows):
    seen = {}
    for r in rows:
        base = r["name"]
        seen[base] = seen.get(base, 0) + 1
        if seen[base] > 1:
            r["name"] = f"{base}_{seen[base]}"


def _noun_entries(found, parts, prefix="v."):
    """Segment entries and kinds for listed nouns not already in the vocabulary (`v.` vision, `t.` prompt)."""
    known = {ph.lower(): key for key, spec in parts.items() for ph in spec.get("phrases", [])}
    known.update({k.split(".")[-1].replace("_", " "): k for k in parts})
    entries, kinds = {}, {}
    for item in found:
        noun = item["name"] if isinstance(item, dict) else item
        key = prefix + _layer_name(noun, "object")
        fields = {k: item[k] for k in ("stratum", "part", "parent") if item.get(k) is not None} if isinstance(item, dict) else {}
        if noun in known:
            for field, value in fields.items():
                parts[known[noun]].setdefault(field, value)
            continue
        if key in entries:
            continue
        entries[key] = {"phrases": [noun], **fields}
        kinds[key] = ("scene", _layer_name(noun, "object"), "element")
    return entries, kinds


def prompt_nouns(text):
    """Things named in a generation prompt: comma pieces cut at joining words (and, with, holding, in ...), each
    without articles and of at most three words; pieces about style, view or lighting (`PROMPT_STOP`) are left
    out. "a knight holding a sword in a meadow, cel anime style" gives knight, sword, meadow. The joining words are English:
    a sentence of another language gives only its short comma pieces, so its caller lists the things as `elements`."""
    from layer_own import letters

    out = []
    for chunk in re.split(r"[,;.\n(){}\[\]、。，；・（）]+", str(text or "").casefold()):
        for raw in re.split(PROMPT_SPLIT, chunk):
            words = [w for w in letters(raw, " ").split() if not w.isnumeric() and w not in ("a", "an", "the", "some", "two", "three")]
            if not words or len(words) > 3 or set(words) & PROMPT_STOP:
                continue
            noun = " ".join(words)
            if noun not in out:
                out.append(noun)
    return out[:MAX_NOUNS]


def parse_nouns(text):
    """Short nouns from a vision reply: comma or line separated, at most three words, letters only."""
    from layer_own import letters

    out = []
    for raw in re.split(r"[,\n;、，；]+", str(text or "")):
        noun = re.sub(r"^[\s\-*\d.)]+", "", raw).strip().strip(".。").casefold()
        noun = re.sub(r"^(a|an|the|some)\s+", "", noun)
        if noun and len(noun) <= 31 and letters(noun, "?", " ") == noun and not any(c.isnumeric() for c in noun) and len(noun.split()) <= 3 and noun not in out:
            out.append(noun)
    return out[:MAX_NOUNS]


def vision_nouns(images):
    """[(nouns, fact)] per image from the configured vision endpoint; without one, a fact says so."""
    import vlm_client

    if not vlm_client.configured("vision"):
        return [([], {"status": "unavailable", "reason": "no vision endpoint configured (./art config --explain roles.vision)"})
                for _ in images]
    out = []
    for image in images:
        try:
            with vlm_client.use_role("vision"):
                reply = vlm_client.ask_json(VISION_PROMPT, [str(image)], max_tokens=500, temperature=0.0)
            if not isinstance(reply, dict) or not isinstance(reply.get("parts"), list):
                out.append(([], {"status": "failed", "reason": "vision returned no part list"}))
                continue
            parts = []
            for part in reply["parts"]:
                names = parse_nouns(part["name"]) if isinstance(part, dict) and isinstance(part.get("name"), str) else []
                if len(names) == 1:
                    parts.append({"name": names[0], "stratum": part["stratum"] if part.get("stratum") in ("front", "back") else "none",
                                  **{k: _layer_name(part[k], "") for k in ("part", "parent") if isinstance(part.get(k), str) and part[k].strip()}})
            out.append((parts[:MAX_NOUNS], {"status": "ok"}))
        except Exception as exc:  # noqa: BLE001 - listing is optional; discovery continues without it
            out.append(([], {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"[:200]}))
    return out


# -- the proposal: everything in the picture, each pixel with one owner ------------------------------
# Asked beside the caller's words. On 15 pictures of all styles SCENE alone found under a third of what a person names
# there, these words four fifths, a caller's own words nine tenths, both together a little more.
THINGS = ("person", "animal", "bird", "tree", "bush", "plant", "potted plant", "flower", "grass", "reeds",
          "building", "house", "tower", "window", "door", "door frame", "roof", "chimney", "stairs", "pillar", "arch", "bridge", "fence", "railing",
          "wheel", "windmill", "lamp", "lantern", "street lamp", "chair", "armchair", "sofa", "table", "bench", "bed",
          "cabinet", "bookshelf", "books", "picture frame", "mirror", "curtain", "carpet", "doormat", "cushion", "vehicle", "car", "train",
          "cart", "boat", "bicycle", "rock", "stone ledge", "sign", "box", "crate", "barrel", "basket", "bag", "trash can",
          "bottle", "jug", "vase", "bowl", "plate", "cup", "fruit", "bread", "candle", "candlestick", "book", "coat", "shoes",
          "hat", "cloth", "tool", "weapon", "machine", "toy", "flag", "awning", "market stall", "umbrella", "cloud", "smoke",
          "fire", "waterfall")
SURFACES = ("sky", "ground", "floor", "road", "path", "lawn", "field", "hill", "mountain", "forest", "water", "river", "lake",
            "sand", "snow", "wall", "ceiling", "cliff", "platform")
CAST = {"shadow on the ground": "shadow", "shadow on the wall": "shadow", "shadow on the floor": "shadow", "reflection in water": "reflection"}
LIVING = ("person", "animal", "bird", "character", "human figure", "creature")
STEP = 8             # words a step of the segmenter: it keeps the masks of eight steps in memory at once
QUESTIONS = 12       # the most a caller is asked about one picture


def _decode_mask(image):
    """Read byte alpha without filling the empty canvas with a dense float array."""
    import numpy as np
    from layer_own import nonzero_window, place

    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    win = nonzero_window(gray)
    return place(gray[win].astype(np.float32) / 255, gray.shape, win)


def once(word):
    """How the segmenter is asked for a word: as it stands, then shortened; the made-up name of the entry is no word to look for."""
    from segment import candidate_phrases

    return {"phrases": candidate_phrases(word) or [word], "expand_phrases": False}


def look_for(source, words, workdir, *, priority=1, segment=None):
    """Finds for `layer_own`: one per separate thing. `words` is [{"word", "source", "role"}]; one model load."""
    return look_for_all([(source, words, workdir)], priority=priority, segment=segment)[0]


def look_for_all(asks, *, priority=1, segment=None):
    """What `look_for` gives for each (source, words, workdir) of `asks`, all with one model load. No ask changes another's finds."""
    from PIL import Image

    if segment is None:
        from segment import segment_batch as segment

    def _part_spec(w, seen_phrases):
        spec = once(w["word"])
        primary = spec["phrases"][0]
        phrases = [primary, *(p for p in spec["phrases"][1:] if p not in seen_phrases)]
        seen_phrases.update(phrases)
        return {"phrases": phrases, "expand_phrases": False, "stratum": w.get("stratum") or "none",
                **{f: w[f] for f in ("part", "parent") if f in w}}

    batch, of = [], []
    for n_ask, (source, words, workdir) in enumerate(asks):
        seen_phrases = set()
        for k in range(0, len(words), STEP):
            batch.append({"image": str(source), "out": str(Path(workdir) / f"{k // STEP:03d}"),
                          "parts": {f"w{k + n:03d}": _part_spec(w, seen_phrases) for n, w in enumerate(words[k:k + STEP])}})
            of.append(n_ask)
    found = [[] for _ in asks]
    if not batch:
        return found
    for n_ask, step, doc in zip(of, batch, segment(batch, engine="sam3", mask_mode="soft", overlap="allow", clip_foreground="none",
                                                   instances=True, priority=priority)):
        for part in doc["parts"]:
            if not part.get("found"):
                continue
            word = asks[n_ask][1][int(part["name"][1:])]
            for row in part.get("instances") or [{"mask": part["mask"], "score": part.get("confidence")}]:
                with Image.open(Path(step["out"]) / row["mask"]) as im:
                    if side := word.get("side"):        # it only answers a question, so a small copy will do
                        im = im.convert("L")
                        im.thumbnail((side, side))
                    found[n_ask].append({**word, "score": float(row.get("score") or 0),
                                         "mask": _decode_mask(im)})
    return found


def asked(words=None, vision=None, prompt=None, only=False):
    """Every word to look for once, the caller's first: [{"word", "source", "role", ...}]. The word lists guess a role where the
    caller gives none; what they do not know, `layer_own` measures. Entries of the caller's with one word but another name, box or
    place stay apart as its `requests` ({"name", "place", "aim", "stratum", "part", "parent", "beneath_say", "role"}): one search, an answer
    to each. `beneath_say` is the garment that the caller names beneath it (`over`)."""
    rows, seen = [], {}
    own = ("name", "place", "aim")

    def add(word, source, role=None, **more):
        word = " ".join(str(word).lower().split())
        default_role = CAST.get(word) or ("reflection" if source == "caller" and re.search(r"\breflections?\b", word) else
                                          "scene" if word in SURFACES else "character" if word in LIVING else
                                          "object" if source == "vocabulary" else None)     # layer_own learns it
        first = seen.get(word)
        if first and source == "caller" and any(k in more or k in first for k in own) or first and "requests" in first:
            if source == "caller":
                if "requests" not in first:
                    first_req = {k: first.pop(k) for k in (*own, "stratum", "part", "parent", "beneath_say") if k in first}
                    if first.get("role") is not None:
                        first_req["role"] = first["role"]
                        first_req["role_source"] = first["role_source"]
                    first["role"] = default_role
                    first["role_source"] = "word"
                    first["requests"] = [first_req]
                first["requests"].append({**more, **({"role": role, "role_source": "caller"} if role else {})})
        elif first:
            if role and first.get("role_source") != "caller":
                first.update(role=role, role_source="caller")
            for key in ("stratum", "part", "parent", "beneath_say"):
                if key in more:
                    first.setdefault(key, more[key])
        elif word:
            seen[word] = {"word": word, "source": source, "role": role or default_role,
                          "role_source": "caller" if role else "word" if default_role else None, **more}
            rows.append(seen[word])

    for item in words or ():
        if isinstance(item, str):
            add(item, "caller")
        else:
            said = item.get("say") or item.get("prompt") or item.get("name")
            # `aim` is the box the caller means; `at` is where a find's canvas lay
            add(said, "caller", item.get("role"), **{key: item[field] for key, field in (("aim", "at"), ("beneath_say", "over"), *((k, k) for k in ("name", "place", "stratum", "part", "parent")))
                                                     if item.get(field) is not None})
    if only:                            # the caller's own words and nothing beside them
        return rows
    for source, nouns in (("prompt", prompt_nouns(prompt) if prompt else ()), ("vision", vision or ()),
                          ("vocabulary", (*THINGS, *SURFACES, *CAST))):
        for noun in nouns:
            if isinstance(noun, dict):
                add(noun["name"], source, **{k: noun[k] for k in ("stratum", "part", "parent") if k in noun})
            else:
                add(noun, source)
    return rows


def _cutout(rgba):
    """(the picture on a backdrop it stands out from, its empty canvas or None, the window its paint fills with a margin)."""
    import numpy as np
    from PIL import Image

    alpha = np.asarray(rgba.getchannel("A"))
    paint = alpha > 0
    if not paint.any():
        raise ValueError("The picture is empty: every pixel is transparent")
    colours = np.asarray(rgba.convert("RGB"))[alpha > 127] if (alpha > 127).any() else np.asarray(rgba.convert("RGB"))[paint]
    colours = colours[::max(1, len(colours)//20000)].astype(np.int32)
    grey = max((255, 128, 0), key=lambda g: float(np.percentile(np.abs(colours-g).max(1), 10)))
    picture = Image.alpha_composite(Image.new("RGBA", rgba.size, (grey,)*3+(255,)), rgba)
    ys, xs = np.flatnonzero(paint.any(1)), np.flatnonzero(paint.any(0))
    pad = max(4, (max(ys[-1]-ys[0], xs[-1]-xs[0])+1)//20)
    view = (max(0, int(xs[0])-pad), max(0, int(ys[0])-pad), min(rgba.width, int(xs[-1])+pad+1), min(rgba.height, int(ys[-1])+pad+1))
    return picture, None if paint.all() else ~paint, view


def _laid(values, view, shape):
    """What was measured on a window of the picture, on the whole of it."""
    import numpy as np

    if view == (0, 0, shape[1], shape[0]):
        return values
    out = np.zeros(shape, np.asarray(values).dtype)
    out[view[1]:view[3], view[0]:view[2]] = values
    return out


def _laid_back(finds, view, shape):
    x, y = view[:2]
    return [{**f, "mask": _laid(f["mask"], view, shape),
             **({"at": (f["at"][0]+x, f["at"][1]+y, f["at"][2]+x, f["at"][3]+y)} if "at" in f else {})} for f in finds]


def _rest(finds, shape):
    """The picture without the finds, as one surface: with the caller's words alone, all else is nobody's business."""
    import numpy as np
    from layer_own import nonzero_window

    out = np.ones(shape, np.float32)
    for f in finds:
        if f.get("role") in ("shadow", "reflection"):
            continue
        win = nonzero_window(f["mask"])
        out[win][f["mask"][win] > .5] = 0
    return {"word": "rest", "source": "vocabulary", "role": "scene", "role_source": "geometry", "score": .5, "mask": out}


_WET_SURFACE = re.compile(r"\b(water|river|lake|sea|ocean|pool|pond|puddle)\b", re.I)
_GLOSS_SURFACE = re.compile(
    r"\b(mirror|wet\s+(?:street|road|pavement|floor|ground|asphalt|sidewalk)|"
    r"polished\s+(?:floor|marble|stone|tile|wood|table|surface))\b",
    re.I,
)


def is_reflective_surface(row):
    """True for water surfaces, or a caller-named mirror, wet street, or polished floor."""
    words = [str(w) for w in (row.get("word"), row.get("name"), *(row.get("words") or ())) if w]
    is_caller = row.get("source") == "caller"
    if (row.get("role") == "scene" or is_caller) and any(_WET_SURFACE.search(w) for w in words):
        return True
    if is_caller and any(_GLOSS_SURFACE.search(w) for w in words):
        return True
    return False


def reflection_on_water(row, solid):
    """The built-in water-reflection query needs a water or caller-named reflective surface at the same place."""
    import numpy as np

    if row.get("role") != "reflection" or row.get("source") == "caller" or row.get("word") != "reflection in water":
        return True
    mask = np.asarray(row["mask"]) > .5
    return any(
        is_reflective_surface(r) and np.count_nonzero(mask & (np.asarray(r["mask"]) > .5)) > .5 * mask.sum()
        for r in solid
    )


def _opened(source):
    """(the picture upright, in 8 bit and without its empty canvas's colours, that canvas or None, the window of its paint, whether this differs from the file)."""
    from PIL import Image, ImageOps
    from depth_map import eight_bit

    with Image.open(source) as im:
        oriented = ImageOps.exif_transpose(im)
        picture = eight_bit(oriented)
        stage = im.getexif().get(274, 1) != 1 or picture is not oriented
        empty, view = None, (0, 0, *picture.size)
        if "A" in picture.getbands() or "transparency" in picture.info:
            rgba = picture.convert("RGBA")
            if rgba.getchannel("A").getextrema()[0] < 255:
                picture, empty, view = _cutout(rgba)
                stage = True
        return picture.convert("RGB"), empty, view, stage


def depth_of(source):
    """The picture's depth map, larger nearer. A cutout is measured on the window of its paint, its empty canvas is 0."""
    import tempfile
    import numpy as np
    import layer_depth

    picture, empty, view, stage = _opened(source)
    with tempfile.TemporaryDirectory(prefix="layerdepth-") as tmp:
        path = source
        if stage:
            path = Path(tmp) / "picture.png"
            picture.crop(view).save(path)
        depth = _laid(np.asarray(layer_depth.estimate([path], device="cpu")[0], np.float32), view, picture.size[::-1])
    return depth if empty is None else np.where(empty, 0, depth)


def signs_of(source, beneath=(), workdir=None):
    """What `layer_signs` asks of the picture at `source`, when nothing else is looked for in it. `beneath`: garments a caller names."""
    import tempfile
    import layer_signs

    picture, _, view, _ = _opened(source)
    with tempfile.TemporaryDirectory(prefix="layersigns-", dir=workdir) as tmp:
        path = Path(tmp) / "picture.png"
        picture.crop(view).save(path)
        finds, = look_for_all([(path, layer_signs.asked([], beneath), tmp)])
    return layer_signs.laid(layer_signs.split(finds, beneath)[1], view, picture.size[::-1])


def propose(source, *, words=None, vision=None, prompt=None, workdir=None, finds=None, depth=None, priority=1, apart=None, found=None, closer=None,
            only=False, tiles=False, take=(), give_to=None, review_rest=False, name_pieces=(), small_size=.06, small_count=6):
    """Everything in the picture at `source` as rows and tree: every pixel owned but the empty canvas of a cutout, pieces of one thing joined, places in
    order, doubts as questions with crops, each thing in words, and for each word of the caller's what came of it.

    `words` are the caller's (text, or {"say", "name", "role"}), `vision` nouns of a vision model, `prompt` the picture's
    own prompt. `finds` and `depth` replace the segmenter and the depth map. `apart` ({thing: words for its parts}) takes things
    apart alone and enlarged (`layer_parts`); `found` is the elements.json of an earlier proposal to do that on, without a new
    search, or to `take` some of its offers (their ids, as "S1" or "J1"). `tiles` looks a second time in the picture's enlarged
    quarters (`layer_again.look`); `small_size` and `small_count` say when small loose things stay with their ground (`strewn`); `closer` are given finds of that kind. With `only` nothing but `words` is looked for, and all
    else is one row, `rest`. Returns (rows, tree); an offer to split still holds its pieces as `label`, a map of numbers."""
    import tempfile
    import numpy as np
    import layer_again
    import layer_build
    import layer_fields
    import layer_ground
    import layer_order
    import layer_own
    import layer_parts
    import layer_sets
    import layer_signs
    import lease_ram

    layer_own.empty_pages()
    picture, empty, view, stage = _opened(source)
    rgb = np.asarray(picture)
    if found and not (take or apart) and (review_rest or give_to or name_pieces):
        rows, before = proposed(found)
        if (before["width"], before["height"]) != rgb.shape[1::-1]:
            raise ValueError("Earlier proposal does not match the picture size")
        return _review_rest(rgb[..., :3], rows, before, depth, give_to, name_pieces, workdir, priority, review_rest)
    if closer is None and (finds is not None or found is not None or not tiles):
        closer = ()
    if depth is None:
        depth = depth_of(source)
    signs, beneath, looked = [], layer_signs.said_beneath(words), finds is None and found is None
    if finds is None and found is None:
        ask = asked(words, vision, prompt, only)
        with tempfile.TemporaryDirectory(prefix="layerfind-", dir=workdir) as tmp:
            image_path = source
            if stage:
                image_path = Path(tmp) / "picture.png"
                picture.crop(view).save(image_path)
            finds, signs = layer_signs.split(look_for(image_path, layer_signs.asked(ask, beneath), tmp, priority=priority), beneath)
        signs, finds = layer_signs.laid(signs, view, rgb.shape[:2]), _laid_back(finds, view, rgb.shape[:2])
    elif finds:
        finds, signs = layer_signs.split(finds, beneath)
        signs = layer_signs.laid(signs, (0, 0, *rgb.shape[1::-1]), rgb.shape[:2])
    depth = np.asarray(depth)
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"Depth shape {depth.shape} does not match picture {rgb.shape[:2]}")
    parts_seen, outlines, backdrop, seams, loose = {}, [], [], [], []
    if empty is not None:
        depth = np.where(empty, 0, depth)
    if found is None:
        if only:
            finds = layer_own.placed_only(finds, rgb.shape[:2])
            finds = [*finds, _rest(finds, rgb.shape[:2])]
        if empty is not None:
            finds, backdrop = layer_own.on_paint(finds, empty)
        rows, doubts, dropped = layer_own.settle(rgb, finds, depth, empty)
        lease_ram.trim_host_ram()
        lost = _lost(words, rows)
        if closer is None:
            closer = _laid_back(layer_again.look(picture.crop(view), asked(words, vision, prompt, only), workdir, priority=priority), view, rgb.shape[:2])
        if empty is not None:
            closer = layer_own.on_paint(closer, empty)[0]
        if nearer := layer_again.fresh(layer_own.placed_only(closer, rgb.shape[:2]) if only else closer, rows, lost):
            rows, doubts, dropped = layer_own.settle(rgb, [*finds, *nearer], depth, empty)
        seams = layer_again.seams(closer, rows)
        loose = layer_again.strewn(rows, depth, small_size, small_count)
        dropped += backdrop
        dropped, parts_seen = _handed_on(dropped, rows)
        outlines += _outlines(dropped)
        for r in rows:
            r["holds"] = layer_parts.holds(r, rows)
        finds = nearer = closer = None
        lease_ram.trim_host_ram()
        before = {}
    else:
        rows, before = proposed(found)
        if (before["width"], before["height"]) != rgb.shape[1::-1]:
            raise ValueError("Earlier proposal does not match the picture size")
        layer_again.taken(rows, before, depth, take)
        doubts, dropped = [], []
    raster_names = {r["name"] for r in rows}
    roots = {p["name"]: p for p in before.get("parts", ()) if p["name"] not in raster_names}
    answers = {}
    wanted = {}
    for thing, parts in (apart or {}).items():
        names = [r["name"] for r in rows if r["name"] == thing] or [r["name"] for r in rows if r["word"] == thing]
        wanted.update(dict.fromkeys(names, parts))
        if not names:
            answers[thing] = [{"word": thing, "rows": [], "why": "no such thing here"}]
    finds = layer_parts.search(rgb, rows, wanted, workdir, priority=priority)
    for name in parts_seen:                 # nobody asked, but the search of the picture saw parts of it
        wanted.setdefault(name, ())
        finds.setdefault(name, [])
    masks = {n: layer_parts.group(rows, n) for n in wanted if any(r["name"] == n for r in rows)}
    finds = layer_parts.pooled(rgb, finds, masks)
    for name, mask in masks.items():
        finds[name] = [*finds[name], *parts_seen.get(name, ())]
    retired, carriers = {}, []
    for name, parts in wanted.items():
        if any(r["name"] == name for r in rows):
            previous = rows
            rows, told = layer_parts.take_apart(rgb, rows, name, parts, depth, finds[name], reserved=roots.keys() | retired.keys())
            outlines += _outlines(told)
            dropped += _worth_telling(told, name)
            remaining = {r["name"] for r in rows}
            for r in previous:
                if r["name"] not in remaining:
                    retired[r["name"]] = {k: r[k] for k in ("name", "parent", "of", "role", "depth") if k in r}
                    carriers.append({k: r[k] for k in ("name", "word", "words")})
            answers[name] = heard([w["say"] if isinstance(w, dict) else w for w in parts], [r for r in rows if r.get("of") == name], told, name)
    if give_to:
        rows = _apply_give_to(rgb, rows, before, depth, give_to)
    # Parts and cast shadows can still refer to a thing whose pixels now belong to its separate pieces.
    linked = [r.get(key) for r in (*rows, *roots.values()) for key in ("parent", "of")]
    while linked:
        name = linked.pop()
        if name in retired and name not in roots:
            roots[name] = retired[name]
            linked.extend(roots[name].get(key) for key in ("parent", "of"))
    lying = [r for r in rows if r["role"] in ("shadow", "reflection")]
    height, width = rgb.shape[:2]
    tree = {"schema": "artpipe.parttree/1", "width": width, "height": height, "parts": list(roots.values()), "questions": []}
    solid = [r for r in rows if r["role"] not in ("shadow", "reflection")]
    lying = [r for r in lying if reflection_on_water(r, solid)]
    for r in solid:
        if not r["role"]:
            r.update(role="object", role_source="default")
    tree["orders"] = [o for o in before.get("orders", ()) if o.get("by") == "caller"]
    solid, tree = layer_order.resolve(rgb, solid, tree, depth)
    layer_again.whole_shadows(rgb, lying, solid)
    for r in solid:                     # what was measured is measured again in the next round, what was given is not
        if r.get("stratum") and not r.get("stratum_of"):
            r["stratum_given"] = True
    rows = layer_fields.strata(solid + lying, [(p["front"], p["behind"]) for p in tree["orders"]
                                              if p["sure"] >= layer_order.RIGHT["likely"]])
    solid, lying = rows[:len(solid)], rows[len(solid):]     # the rows are copies now
    names = {r["name"] for r in rows}
    for r in lying:                     # what threw it may have been divided
        r["of"] = next((n for n in (r["of"], f"{r['of']}_front") if n in names), r["of"])
        r["on"] = max(solid, key=lambda s: np.count_nonzero(s["mask"] & r["mask"]))["name"]
        tree["parts"].append({"name": r["name"], "parent": None, "of": r["of"], "on": r["on"], "depth": r["depth"], "over": []})
    part = {p["name"]: p for p in tree["parts"]}
    for r in rows:
        r["say"] = in_words(r, rows, tree, (width, height))
        part[r["name"]].update(say=r["say"], role=r["role"], box=[int(v) for v in r["box"]], area=int(r["area"]), found=r["source"],
                               **({"word": r["word"]} if r["source"] == "caller" and r.get("word") else {}),     # what the caller calls it is told to the model
                               **{k: r[k] for k in ("of", "open", "holds", "moves_with", "rest_of", "person", "worn", "beneath", "beneath_say", "hand", "gripped") if r.get(k)},
                               **{k: r[k] for k in ("stratum", "stratum_given", "part", "parent") if r.get(k) is not None})
    ground = layer_ground.planes(solid, depth)
    for name, plane in ground.items():
        part[name].update(plane=plane["plane"], size=plane["size"])
    if light := layer_ground.light(rows, ground):
        tree["light"] = light
    for p in part.values():
        p.setdefault("role", "object")
    for d in dropped:                   # a shadow nobody casts stays in the paint of what it lies on, and that is said
        if d.get("why") == "touches no thing":
            _open_shadow(part, solid, d["box"])
    tree["questions"] += [q for q in before.get("questions", ()) if q["why"] != "order" and all(n in names for n in q["about"])]
    tree["offers"] = before.get("offers") or [] if before else layer_again.offers(solid, doubts, seams, loose)
    if not before:
        valid_joins = sum(1 for d in doubts if all(n in names for n in d["about"]))
        if valid_joins > layer_again.JOIN_MOST:
            tree["more_joins"] = valid_joins - layer_again.JOIN_MOST
    tree["look_again"] = layer_again.worth_a_look(solid, tree["offers"])
    if signs:
        layer_signs.note(rgb, solid, tree, signs)
    elif before.get("signs") or looked:
        tree["signs"] = True
    tree["questions"] = _questions(rows if not before else [], tree, doubts, (width, height)) + layer_signs.questions(solid, tree)
    tree["dropped"] = [*before.get("dropped", ()), *dropped]
    tree["words"] = before.get("words") or _answers(words, [*(c for c in carriers if c["name"] in part), *rows], dropped)
    if answers:
        tree["apart"] = answers
    if give_to and "give_to" in before:
        tree["give_to"] = before["give_to"]
    tree["round"] = layer_build.first(solid, tree)
    layer_sets.regroup(tree["parts"], before.get("within", {}))
    for made in layer_sets.groups(solid, tree["parts"], outlines):
        for heard_ in tree["words"]:            # the caller's thing that others hold whole is their container
            if heard_["word"] == made["word"] and heard_.get("why") == "others hold all of it":
                heard_.update(rows=[made["name"]])
                heard_.pop("why")
    return rows, tree


def _lost(words, rows):
    """The caller's words that name no row: they may be parts of a thing, too small for the picture as a whole."""
    return [w["word"] for w in asked(words) if w["source"] == "caller" and not any(w["word"] in (r["word"], *r["words"]) for r in rows)]


def _handed_on(dropped, rows):
    """(what stays dropped, {thing: finds of its parts}): a find in a thing goes to the smallest one that holds it."""
    import numpy as np
    from layer_own import INSIDE, PART

    kept, parts = [], {}
    for d in dropped:
        if d["why"] != PART:
            kept.append(d)
            continue
        hard = d["soft"] > .5
        size = np.count_nonzero(hard)
        # A lump nobody named has no parts either: a name for one of them would be a name for a piece of nothing.
        on = [r for r in rows if r.get("role") not in ("scene", "shadow", "reflection") and r["source"] != "unnamed" and r["area"] > size
              and np.count_nonzero(r["whole"] & hard) >= INSIDE*size]
        if on:
            parts.setdefault(min(on, key=lambda r: r["area"])["name"], []).append(
                dict(word=d["word"], source=d["source"], score=d["score"], mask=d["soft"], canvas="whole picture", cut=False))
        else:
            kept.append({k: v for k, v in d.items() if k not in ("soft", "score", "source")})
    return kept, parts


def _worth_telling(told, thing):
    """What was dropped or merged as `thing` was taken apart, each once. A built-in word that found the thing itself, a cut
    piece or something beside it says nothing about a part; the caller's own words are always told."""
    out = []
    for t in told:
        if t.get("source") != "caller" and t["why"] in ("cut by a tile", "not on the thing", "the thing itself", "too small"):
            continue
        row = dict({k: v for k, v in t.items() if k != "source"}, within=thing)
        if row not in out:
            out.append(row)
    return out


def _outlines(told):
    """The outlines among what was dropped: each was found as one thing, and others hold its pixels. Takes the masks out."""
    out = [dict(d, score=float(d.get("score") or 0)) for d in told if d.get("mask") is not None]
    for d in told:
        for key in ("mask", "score", "called"):
            d.pop(key, None)
    return out


def proposed(path):
    """Rows and tree of an earlier proposal, read back from its folder."""
    import json
    import numpy as np
    from PIL import Image
    from layer_own import box, nonzero_window, place

    path = Path(path)
    if not (path.parent / "tree.json").is_file():
        raise ValueError("apart needs a proposal: the elements.json of a layerfind without profile, beside its tree.json")
    tree = json.loads((path.parent / "tree.json").read_text(encoding="utf-8"))
    parts, rows = {p["name"]: p for p in tree["parts"]}, []
    # Rows lie on things, not on groups. What was in which group is put back when all is done (`layer_sets.regroup`).
    groups = {n: p for n, p in parts.items() if p.get("found") == "group"}
    for part in tree["parts"]:
        if part["name"] in groups:
            continue
        for key in ("parent", "of"):
            if part.get(key) in groups:
                tree.setdefault("within", {}).setdefault(part["name"], {})[key] = part[key]
            while part.get(key) in groups:
                part[key] = groups[part[key]].get(key)
        mw = part.get("moves_with")
        mw_to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
        if mw_to in groups:
            while mw_to in groups:
                mw_to = groups[mw_to].get("parent")
            part["moves_with"] = (None if not mw_to or mw_to == part["name"]
                                  else ({**mw, "to": mw_to} if isinstance(mw, dict) else mw_to))
    for offer in tree.get("offers") or ():
        if isinstance(offer.get("label"), str):
            with Image.open(path.parent / offer["label"]) as im:
                offer["label"] = np.asarray(im.convert("L"))
    elements, doc = load_elements(path)
    if (tree.get("width"), tree.get("height")) != (doc["width"], doc["height"]):
        raise ValueError("Earlier proposal tree and elements have different canvas sizes")
    for r in elements:
        if r["name"] not in parts:
            raise ValueError(f"Earlier proposal tree has no row for {r['name']}")
        part, soft = parts[r["name"]], r["mask"]
        win = nonzero_window(soft)
        hard = soft[win] > .5
        area = int(hard.sum())
        if not area:
            raise ValueError(f"Earlier proposal has no owned pixels for {r['name']}")
        mask = place(hard, soft.shape, win)
        x0, y0, x1, y1 = box(hard)
        row = {"depth": [0, 1],
               **{k: part[k] for k in ("role", "parent", "of", "open", "depth", "holds", "part", "moves_with", "rest_of", "person", "worn", "beneath", "hand", "gripped") if part.get(k) is not None}, "name": r["name"], "role_source": r.get("role_source"),
               "parent": part.get("parent"), "word": r.get("word") or r["name"].replace("_", " "), "source": r.get("source") or "caller",
               "words": r["words"] if r.get("words") is not None else {r.get("word") or r["name"].replace("_", " "): r.get("score") or 0},
               "score": r.get("score") or 0, "mask": mask, "whole": mask, "soft": soft,
               "area": area, "box": [x0+win[1].start, y0+win[0].start, x1+win[1].start, y1+win[0].start],
               **{k: part[k] for k in ("stratum", "stratum_of", "stratum_given") if part.get(k) and (part.get("stratum_of") or part.get("stratum_given"))}}
        lid = r.get("id") or part.get("id")
        if lid:
            row["id"] = str(lid)
        rows.append(row)
    return rows, tree


def _review_rest(rgb, rows, tree, depth, moves, naming, workdir, priority, prepare=False):
    """Change only the selected ownership, keeping the earlier orders and unrelated rows. Things that meet only now get an order too."""
    import layer_leftovers
    import layer_order
    import numpy as np

    if prepare:
        rows, tree, _ = layer_leftovers.prepare(rows, tree, depth, rgb)
    ledger, last = layer_leftovers.ledger(rgb, rows, tree)
    if moves:
        earlier, was = rows, {r["name"]: r["mask"] for r in rows}
        rows = layer_leftovers.place(rgb, rows, tree, depth, ledger, moves)
        if depth is not None:                           # the paint that lay between two things is theirs now, so they meet here first
            tree["orders"] = [*tree.get("orders", ()), *layer_order.newly_met(
                rgb, rows, tree, depth, {r["name"] for r in rows if not np.array_equal(r["mask"], was.get(r["name"]))}, earlier)]
    if naming:
        rows, tree["named_pieces"] = layer_leftovers.name_pieces(
            rgb, rows, tree, depth, ledger, naming, workdir, priority)
    parts = {p["name"]: p for p in tree["parts"]}
    for r in rows:
        part = parts.setdefault(r["name"], {"name": r["name"], "over": []})
        part.update({k: r[k] for k in ("parent", "of", "rest_of", "moves_with", "role", "depth", "area", "box") if k in r})
        r["say"] = part.setdefault("say", r.get("say") or r["name"].replace("_", " "))
        if r.get("source") == "caller" and r.get("word"):
            part.setdefault("word", r["word"])          # an earlier find may not have written it down
    tree["parts"] = list(parts.values())
    if moves:
        from layer_tree import problems
        new_problems = [p for p in problems(tree) if p.startswith("moves_with") or "moves_with" in p]
        if new_problems:
            raise ValueError(new_problems[0])
    tree.setdefault("questions", [])
    tree.setdefault("words", [])
    tree["round"] = [n for n in tree.get("round", ()) if n in parts]
    tree["leftovers"] = {"pieces": ledger, "last_piece": last}
    return rows, tree


def _apply_give_to(rgb, rows, before, depth, give_to, *, selected=None):
    """Apply `give_to` moves to solid proposal rows via shared `layer_own.give_to_owners`, keeping the rest exact."""
    import numpy as np
    import layer_own
    from layer_leftovers import _updated

    solid = [r for r in rows if r.get("role") not in ("shadow", "reflection")]
    lying = [r for r in rows if r.get("role") in ("shadow", "reflection")]
    if not solid:
        return rows
    h, w = rgb.shape[:2]
    owner = np.full((h, w), -1, np.int32)
    names = [r["name"] for r in solid]
    pieces = {}
    has_ids = any(r.get("id") for r in solid)
    for idx, r in enumerate(solid):
        owner[r["mask"]] = idx
        if not r["mask"].any():
            continue
        pieces[r["name"]] = r["mask"]
        lid = r.get("id")
        if lid:
            pieces[str(lid)] = r["mask"]
            if str(lid).upper().startswith("L") and str(lid)[1:].isdigit():
                pieces[int(str(lid)[1:])] = r["mask"]
        elif not has_ids:
            pieces[idx + 1] = r["mask"]
            pieces[f"L{idx + 1}"] = r["mask"]

    pieces.update(selected or {})
    scene = {r["name"] for r in solid if r.get("role") in ("scene", "background")}
    new_owner, give_report = layer_own.give_to_owners(rgb, owner, names, give_to, pieces=pieces, scene=scene)
    if isinstance(before, dict):
        before["give_to"] = give_report
    kept_solid = []
    emptied_to = {}
    for idx, r in enumerate(solid):
        m = layer_own.lean(new_owner == idx)
        if not m.any():
            # Record the dominant new owner of this emptied row so dangling links can re-attach cleanly.
            was = owner == idx
            vals = new_owner[was]
            vals = vals[vals >= 0]
            if len(vals):
                emptied_to[r["name"]] = names[int(np.bincount(vals).argmax())]
            continue
        if not np.array_equal(m, r["mask"]):
            old_soft = r.get("soft")
            if old_soft is None:
                soft = m.astype(np.float32)
            else:
                soft = np.where(m, np.maximum(old_soft, 0.51), np.where(layer_own.grow(m, 1), np.minimum(old_soft, 0.49), 0)).astype(np.float32)
            r = _updated(dict(r, soft=layer_own.lean(soft, np.float32)), m, depth)
        kept_solid.append(r)

    give_report["emptied"] = emptied_to
    if emptied_to:
        kept_names = {r["name"] for r in kept_solid}
        replacements = {n: next((r.get("rest_of") for r in solid if r["name"] == n), None) or to
                        for n, to in emptied_to.items()}
        def _remap_mw(item):
            mw = item.get("moves_with")
            if isinstance(mw, str) and mw in emptied_to:
                target = replacements[mw]
                item["moves_with"] = None if target == item["name"] else target
            elif isinstance(mw, dict) and mw.get("to") in emptied_to:
                target = replacements[mw["to"]]
                item["moves_with"] = None if target == item["name"] else {**mw, "to": target}
        for r in kept_solid + lying:
            for key in ("parent", "of"):
                if r.get(key) in emptied_to:
                    target = replacements[r[key]]
                    r[key] = None if target == r["name"] else target
            _remap_mw(r)
        if isinstance(before, dict):
            if before.get("parts"):
                before["parts"] = [p for p in before["parts"] if p["name"] not in emptied_to]
                for p in before["parts"]:
                    for key in ("parent", "of", "on"):
                        if p.get(key) in emptied_to:
                            target = replacements[p[key]]
                            p[key] = None if target == p["name"] else target
                    _remap_mw(p)
            if before.get("offers"):
                before["offers"] = [o for o in before["offers"] if all(n in kept_names for n in o.get("about") or ())]
            if before.get("within"):
                for gone in emptied_to:
                    before["within"].pop(gone, None)
    kept = {r["name"]: r for r in kept_solid + lying}
    return [kept[r["name"]] for r in rows if r["name"] in kept]


LONG_SAY = 4
LONG_SAY_NOTE = "one or two words plus place or at find it better"


def _answers(words, rows, dropped):
    """`heard` for the caller's words, with an answer of its own for each request that says where its thing is or shares its word."""
    out = []
    for w in asked(words, only=True):
        asks = w.get("requests") or [w]
        long_word = len(w["word"].split()) > LONG_SAY
        for n, ask in enumerate(asks):
            row, = heard([w["word"]], rows, dropped)
            if len(asks) > 1 or ask.get("aim") or ask.get("place"):
                mine = [r["name"] for r in rows if r.get("request") == (w["word"], n)]
                if row["rows"] and not mine:
                    row["why"] = "nothing found at that place" if ask.get("aim") or ask.get("place") else "others were asked for by the same word"
                row = {**row, **{k: ask[k] for k in ("name", "place") if ask.get(k)}, "rows": mine}
            elif long_word and ask.get("name"):
                row = {**row, "name": ask["name"]}
            if long_word:
                row = {**row, "note": LONG_SAY_NOTE}
            out.append(row)
    return out


def heard(words, rows, dropped, thing=None):
    """What came of each of the caller's words: [{"word", "rows"}], and a `why` where no row bears it. `thing` is what was
    taken apart: a word that found it whole, like the leaf of a door found as the leaf, is answered by it."""
    out = []
    for word in words:
        held = any(d["word"] == word and d["why"] == "others hold all of it" for d in dropped)       # by its parts, not by what it was mistaken for
        names = [r["name"] for r in rows if r["word"] == word] or not held and [r["name"] for r in rows if word in r["words"]] \
            or not held and [r["name"] for r in rows if f" {r['word']}".endswith(f" {word}")]
        out.append({"word": word, "rows": names or []})
        if not names:
            lost = next((d for d in sorted(dropped, key=lambda d: d["why"] != "the thing itself") if d["word"] == word), None)
            out[-1]["why"] = lost["why"] if lost else "nothing found"
            if thing and lost and lost["why"] == "the thing itself":
                out[-1]["rows"] = [thing]
            if lost and lost.get("of"):
                out[-1]["rows"] = list(lost["of"])
    return out


def _open_shadow(part, rows, at):
    """Note on the row that holds most of the box `at` that a shadow there could not be told apart."""
    import numpy as np

    x0, y0, x1, y1 = (int(v) for v in at)
    under = max(rows, key=lambda r: np.count_nonzero(r["mask"][y0:y1, x0:x1]))
    part[under["name"]].setdefault("open", []).append(
        {"check": "shadow", "at": [x0, y0, x1, y1], "tried": 1,
         "say": "a shadow here has no thing that casts it, so it stays in the paint"})


def in_words(row, rows, tree, size):
    """One sentence on a thing for a caller that cannot see the picture."""
    width, height = size
    x0, y0, x1, y1 = row["box"]
    cx, cy = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
    place = " ".join(w for w in ("top" if cy < 1 / 3 else "bottom" if cy > 2 / 3 else "",
                                 "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "") if w) or "middle"
    middle = sum(row["depth"]) / 2
    share = row["area"] / (width * height)
    thing = "something no word was found for" if row["source"] == "unnamed" else row["word"]
    text = f"{thing}, {place}, {share:.1%} of the picture, {'near' if middle > .6 else 'far' if middle < .25 else 'middle distance'}"
    if row["role"] in ("shadow", "reflection"):
        return f"{text}, {row['role']} of {row['of']}"
    if row.get("of"):
        text += f", part of {row['of']}"
    names = {r["name"] for r in rows}
    over = sorted({o["front"] for o in tree["orders"] if o["behind"] == row["name"]} & names)
    if row.get("parent"):
        text += f", in or on {row['parent']}"
    if row.get("stratum") in ("front", "back") and row.get("stratum_of"):
        text += f", the {row['stratum']} part of {row['stratum_of']}"
    cut = [side for side, hit in (("left", x0 <= 1), ("top", y0 <= 1), ("right", x1 >= width - 1), ("bottom", y1 >= height - 1)) if hit]
    if cut and row["role"] != "scene":
        text += ", cut off at the " + " and ".join(cut)
    return text + (f", partly covered by {', '.join(over[:4])}{' and others' if len(over) > 4 else ''}" if over else ", nothing in front of it")


def _questions(rows, tree, doubts, size):
    """What the caller should settle, the largest doubt first; each works without an answer (`took`).

    Every unsure order pair stays in the list (matching `order_questions.png`) so none are silently dropped."""
    by_name = {r["name"]: r for r in rows}
    total = size[0] * size[1]
    order_qs = []
    other = []
    for r in rows:
        if r["source"] == "unnamed" and r["area"] > .01 * total:
            other.append((r["area"], {"about": [r["name"]], "why": "name", "ask": f"What is {r['name']}? {r['say']}.", "choices": None,
                                      "at": r["box"], "took": "a thing of its own"}))
    for d in doubts:
        pair = [by_name[n] for n in d["about"] if n in by_name]
        if len(pair) == 2 and min(p["area"] for p in pair) > .002 * total:
            at = [min(p["box"][0] for p in pair), min(p["box"][1] for p in pair), max(p["box"][2] for p in pair), max(p["box"][3] for p in pair)]
            other.append((min(p["area"] for p in pair), {"about": d["about"], "why": "one or two", "at": at, "took": "two things",
                                                         "ask": f"Are {d['about'][0]} and {d['about'][1]} one thing behind what covers them, or two? One: `take` the offer to join them.",
                                                         "choices": ["one thing", "two things"]}))
    for q in tree["questions"]:
        x0, y0, x1, y1 = q["at"]
        if q.get("why") == "order":
            order_qs.append(dict(q, at=[int(v) for v in q["at"]]))
        else:
            other.append((max(x1 - x0, y1 - y0) ** 2, q))
    kept_other = [dict(q, at=[int(v) for v in q["at"]]) for _, q in sorted(other, key=lambda o: -o[0])[:QUESTIONS]]
    return kept_other + order_qs


ELEMENTS_SCHEMA = "artpipe.layerelements/1"
_ROW_FIELDS = ("name", "role", "kind", "part", "side", "figure", "box", "score", "segment_layer", "source", "parent", "stratum",
               "instance", "clipped", "area", "figure_type", "instance_score")
_OPTIONAL_FIELDS = ("id", "say", "of", "on", "order", "depth", "caster", "receiver", "contact", "mask_kind", "was", "carried_mask", "word", "words", "rank", "role_source",
                    "stratum_of", "held_by", "moves_with")


def role_report(rows, words=None):
    roles = {r["name"]: {"role": r["role"], "source": r.get("role_source")} for r in rows}
    guesses = [f"{n} ({r['role']})" for n, r in roles.items() if r["source"] == "word"
               and r["role"] in ("character", "figure", "shadow", "reflection", "effect", "scene", "background")]
    note = ["Roles guessed from words for " + ", ".join(guesses) + ". Set elements[].role to specify them."] if guesses else []
    long_say = [w.get("name") or w["word"] for w in (words or ()) if w.get("note") == LONG_SAY_NOTE]
    if long_say:
        note.append(f"{', '.join(long_say)}: {LONG_SAY_NOTE}.")
    return {"roles": roles, **({"warnings": note} if note else {})}


def save_elements(rows, dest, *, size, source=None, extra=None):
    """Write element rows as `elements.json` plus 8-bit masks (`masks/NNN_name.png`, and `alpha/NNN_name.png`
    for matted rows). Coordinates are canvas pixels, top-left origin, y down; boxes are half-open."""
    import json
    import numpy as np
    from PIL import Image

    dest = Path(dest)
    (dest / "masks").mkdir(parents=True, exist_ok=True)
    items = []
    for i, r in enumerate(rows):
        if np.shape(r["mask"]) != (size[1], size[0]):
            raise ValueError(f"Element {r['name']} mask must match the canvas size {size}")
        if not np.any(r["mask"] > 0.5 / 255):
            raise ValueError(f"Element {r['name']} has an empty mask")
        stem = f"{i:03d}_{r['name']}"
        item = {k: r.get(k) for k in _ROW_FIELDS}
        item["stratum"] = item["stratum"] or "none"
        item.update({key: r[key] for key in _OPTIONAL_FIELDS if key in r})
        import layer_saves

        item["mask"] = f"masks/{stem}.png"
        layer_saves.save_image(np.rint(np.clip(r["mask"], 0, 1) * 255).astype(np.uint8), dest / item["mask"])
        if r.get("alpha") is not None:
            (dest / "alpha").mkdir(exist_ok=True)
            item["alpha"] = f"alpha/{stem}.png"
            layer_saves.save_image(np.rint(np.clip(r["alpha"], 0, 1) * 255).astype(np.uint8), dest / item["alpha"])
        if r.get("matte"):
            item["matte"] = r["matte"]
        items.append(item)
    extra_out = dict(extra or {})
    if "source_sha256" not in extra_out and isinstance(source, str) and source:
        sp = dest / source
        if sp.is_file():
            import hashlib
            extra_out["source_sha256"] = hashlib.sha256(sp.read_bytes()).hexdigest()
    doc = {"schema": ELEMENTS_SCHEMA, "width": int(size[0]), "height": int(size[1]), "source": source,
           "elements": items, **extra_out}
    path = dest / "elements.json"
    import layer_saves

    return layer_saves.save_json(doc, path, indent=1, trailing_newline=True)


def load_elements(path, *, size=None):
    """Read `elements.json` (`artpipe.layerelements/1`) or `segment`'s `parts.json` (`artpipe.segment/1`) back into
    rows with float masks in [0, 1]. Returns (rows, doc)."""
    import json
    import numpy as np
    from PIL import Image

    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or doc.get("schema") not in (ELEMENTS_SCHEMA, "artpipe.segment/1"):
        raise ValueError(f"{path} is not an {ELEMENTS_SCHEMA} or artpipe.segment/1 document")
    schema = doc.get("schema")
    dimensions = doc.get("size") if schema == "artpipe.segment/1" else (doc.get("width"), doc.get("height"))
    if not isinstance(dimensions, (list, tuple)) or len(dimensions) != 2 or any(
            type(side) is not int or side <= 0 for side in dimensions):
        raise ValueError("Elements must declare a positive integer canvas size")
    width, height = dimensions
    if size is not None and (width, height) != tuple(size):
        raise ValueError(f"Elements and input must share the source canvas ({size[0]}x{size[1]})")
    if schema == "artpipe.segment/1":
        from paths import contained

        parts = doc.get("parts")
        if not isinstance(parts, list) or not all(isinstance(item, dict) for item in parts):
            raise ValueError("Segment parts must be a list of objects")
        rows, names = [], set()
        for item in parts:
            if not item.get("found"):
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ValueError(f"Segment parts contain an empty or duplicate name: {name!r}")
            names.add(name)
            leaf = item.get("mask")
            if not isinstance(leaf, str) or not leaf or Path(leaf).is_absolute() or ".." in Path(leaf).parts:
                raise ValueError(f"Segment part {name!r} needs a relative mask path")
            with Image.open(contained(path.parent.resolve(), leaf)) as im:
                if im.size != (width, height):
                    raise ValueError(f"{leaf} is not {width}x{height}")
                mask = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
            if not mask.any():
                continue
            rows.append({
                "name": name, "role": item.get("role") or "element", "kind": "scene",
                "part": item.get("part"), "parent": item.get("parent"), "source": "segment",
                "side": {"left": "l", "right": "r", "l": "l", "r": "r"}.get(item.get("side")),
                "box": item.get("box") or _box(mask), "score": float(item.get("confidence") or 0),
                "segment_layer": item.get("layer"), "stratum": item.get("stratum") or "none",
                "area": item.get("area_px", float(mask.sum())), "mask": mask,
            })
        return rows, {**doc, "width": width, "height": height, "source": doc.get("image")}
    rows = []
    for item in doc["elements"]:
        row = {k: item.get(k) for k in _ROW_FIELDS}
        row.update({key: item[key] for key in _OPTIONAL_FIELDS if key in item})
        for key in ("mask", "alpha"):
            if item.get(key):
                with Image.open(path.parent / item[key]) as im:
                    if im.size != (doc["width"], doc["height"]):
                        raise ValueError(f"{item[key]} is not {doc['width']}x{doc['height']}")
                    row[key] = _decode_mask(im)
        if item.get("matte"):
            row["matte"] = item["matte"]
        rows.append(row)
    return rows, doc
