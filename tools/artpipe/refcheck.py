"""Measured checks and deterministic fixes for multi-view character reference sets.

A reference set is several orthographic turntable views of one figure (shared scale, shared
ground line, rotation about a vertical axis) plus an inventory of named elements with a mask
per view (schema artpipe.char3d.inventory/1). Every check measures the written pixels and
reports the view, the element, a number, its limit and a highlight mask. Matching the
reference beats realism: nothing here pulls proportions toward real anatomy.

Checks: framing, rows, mirror, hull, pairs, palette, counts, faults.
Fixes (deterministic): reframe a view to the shared crown and ground lines, clear specks,
recolour an element inside its mask to its canonical palette, mirror the passing side of a
symmetric pair. Everything else is listed with a repair mask for a masked repair pass.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from paths import distinct_entry_names

CHECKS = ("framing", "rows", "mirror", "hull", "pairs", "palette", "counts", "faults")

# Limits come from the measured spread on good sets (docs/artpipe/REFCHECK.md). Lengths are
# fractions of figure height unless the name ends in _px. Never loosen one to pass a set.
TOLERANCES = {
    "edge_margin_px": 2,          # figure pixels this close to the frame edge count as cropped
    "max_edge_px": 0,
    "max_line_dev": 0.006,        # crown, sole and element top/bottom against the other views
    "max_mirror_xor": 0.06,       # back silhouette vs flipped front, XOR / union
    "max_hull_blob": 0.0035,      # unexplained silhouette blob area / figure area
    "max_label_blob": 0.35,       # unexplained element blob area / element area
    "min_label_blob": 0.0008,     # ... and at least this fraction of figure area
    "max_pair_area": 0.12,        # |area L - area R| / max
    "max_pair_length": 0.012,     # vertical extent difference
    "max_pair_profile": 0.25,     # mean |width L - width R| / mean width
    "max_pair_de": 6.0,           # CIEDE2000 between paired dominant colours
    "max_palette_de": 6.0,        # CIEDE2000 drift of an element's dominant colours
    "max_count_delta": 0,
    "max_speck_px": 0,
    "max_halo": 0.04,             # Oklab distance from background just outside the outline
    "max_background": 0.03,       # 99th percentile Oklab distance of background from its colour
    "min_blur_ratio": 0.45,       # Laplacian variance against the element's median view
    "max_banding": 0.05,          # fraction of an element covered by posterised ramps
    "max_seam": 0.13,             # straight paste seam: hot pixels on one line / image side (good sets reach 0.124)
}
TOLERANCE_KEYS = frozenset(TOLERANCES)
YAW_WORDS = (("back_three_quarter", 135), ("backthreequarter", 135), ("q-back", 135), ("three_quarter_back", 135),
             ("three_quarter", 45), ("threequarter", 45), ("q-front", 45), ("side", 90), ("back", 180), ("front", 0))
MAX_BORDER_TOUCH = 0.05  # above this the figure is a close crop and backdrop faults are not measured
UNUSABLE = ("wrong", "merged")  # inventory mask grades that no element check may use
WORK_ROWS = 304
MIN_PART_PX = 12
PALETTE_MIN_PX = 300    # at 832x1216; pixel minimums scale with the image area
REF_AREA = 832 * 1216
SPECK_DISTANCE = 0.06   # Oklab distance from the background that counts as paint
LABEL_EDGE = 2          # working pixels next to a label boundary carry no label
LABEL_MAX_ANGLE = 180   # carry labels only between views this close in yaw
BG_TOL_MIN, BG_TOL_MAX = 0.012, 0.06   # Oklab background tolerance bounds
SHADOW_CHROMA, SHADOW_DEPTH, SHADOW_BAND = 0.02, 0.25, 0.08
SPECK_REACH = 24        # figure outline closed over gaps this wide before looking for specks
FRINGE_PX = 2           # unlabelled figure rim this thin joins the nearest element
SPECK_GAP = 6           # specks lie at least this far from the figure


def yaw_for(name):
    low = name.lower()
    for word, yaw in YAW_WORDS:
        if word in low:
            return float(yaw)
    match = re.search(r"(?:yaw|deg)_?(\d+)", low)
    if match:
        return float(match.group(1))
    raise ValueError(f"cannot tell the turntable yaw of view {name!r}; give yaw in the inventory")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class View:
    name: str
    yaw: float
    rgba: object                 # H x W x 4 uint8
    path: str = ""
    fg: object = None            # figure mask, specks removed
    raw: object = None           # every pixel that differs from the background
    bg: tuple | None = None      # flat background colour, None for transparent images
    landmarks: dict = field(default_factory=dict)


@dataclass
class Element:
    name: str
    type: str = ""
    side: str = "center"
    pair: str | None = None
    pair_differs: str | None = None
    layer: int = 0
    canonical: str = ""
    masks: dict = field(default_factory=dict)      # view -> H x W bool
    removed: dict = field(default_factory=dict)    # view -> image path (character without it)
    count: dict = field(default_factory=dict)      # view -> expected part count


@dataclass
class RefSet:
    views: list
    elements: list
    source: str = ""

    def view(self, name):
        return next(v for v in self.views if v.name == name)

    @property
    def size(self):
        h, w = self.views[0].rgba.shape[:2]
        return w, h


def read_rgba(path):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGBA"), dtype=np.uint8).copy()


def read_mask(path, size):
    import numpy as np
    from PIL import Image
    from depth_map import eight_bit

    with Image.open(path) as source:
        img = eight_bit(source)
        if "A" in img.getbands() and img.mode != "LA":
            m = np.asarray(img.getchannel("A")) >= 128
        else:
            m = np.asarray(img.convert("L")) >= 128
    if m.shape[::-1] != tuple(size):
        raise ValueError(f"mask {path} is {m.shape[1]}x{m.shape[0]}, expected {size[0]}x{size[1]}")
    return m


def figure(view):
    """Fill fg, raw and bg from the pixels via shared checks.figure primitives."""
    from checks import figure as fig

    res = fig.inspect_figure(
        view.rgba,
        bg_tol_min=BG_TOL_MIN,
        bg_tol_max=BG_TOL_MAX,
        shadow_chroma=SHADOW_CHROMA,
        shadow_depth=SHADOW_DEPTH,
        shadow_band=SHADOW_BAND,
        speck_distance=SPECK_DISTANCE,
        speck_reach=SPECK_REACH,
    )
    view.fg = res["fg"]
    view.raw = res["raw"]
    view.bg = res["bg"]
    view.envelope = res["envelope"]
    view.shade = res["shade"]
    return view


def _envelope(fg, r=8):
    """The figure outline closed over gaps up to about 2r pixels, holes filled."""
    from checks import figure as fig

    return fig.envelope(fg, radius=r)


def _resolve(base, raw, resolve=None):
    if raw is None:
        return None
    if resolve is not None and str(raw).startswith("@"):
        return Path(resolve(raw))
    p = Path(raw)
    if p.is_absolute():
        return p
    for root in (base, *base.parents):
        if (root / p).exists():
            return root / p
    return base / p


def load_inventory(
    path,
    resolve=None,
    views=None,
    removal=None,
    *,
    masks=None,
    mask_threshold=0.5,
    mask_min_threshold=0.15,
    mask_out=None,
    priority=1,
    device="auto",
    predictor=None,
):
    """Load an artpipe.char3d.inventory/1 document. `views` overrides its view images.

    `masks` selects the element-mask source:
    - None (default): use existing mask files when the inventory has them; otherwise generate
      masks automatically with the default backend ("sam3").
    - "inventory": strictly use only mask files already listed in the inventory JSON.
    - "sam3" / "vlmsam": generate (or replace) per-view element masks using that backend into
      `mask_out` without modifying the input folder.

    `removal` is a path pattern with {view} and {element} for images of the character with one
    element removed, filled in where the inventory gives none. A view entry may carry a
    "grade"; masks graded "wrong" or "merged" still count as figure but no element check uses
    them, and their sheet cells say why.
    """
    import element_masks

    if masks is not None and masks not in element_masks.INVENTORY_BACKENDS:
        raise ValueError(f"masks must be one of {list(element_masks.INVENTORY_BACKENDS)}, got {masks!r}")
    if not (0.0 < float(mask_threshold) <= 1.0):
        raise ValueError("mask_threshold must be in (0, 1]")
    if not (0.0 <= float(mask_min_threshold) <= float(mask_threshold)):
        raise ValueError("mask_min_threshold must be in [0, mask_threshold]")

    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(doc, dict) or not isinstance(doc.get("elements"), list):
        raise ValueError(f"{path.name}: expected an inventory object with elements")
    base = path.parent
    specs = views or doc.get("views") or []
    if not specs:
        raise ValueError(f"{path.name}: no views")
    distinct_entry_names((raw.get("id") or raw.get("element") or raw.get("name") for raw in doc["elements"]), "element")
    view_names = [spec.get("id") or spec.get("name") for spec in specs]
    distinct_entry_names(view_names, "view")
    loaded = []
    for spec, name in zip(specs, view_names):
        image = _resolve(base, spec.get("image"), resolve)
        if not name or image is None or not image.is_file():
            raise ValueError(f"view {name!r}: image {spec.get('image')!r} not found")
        yaw = float(spec["yaw"]) if spec.get("yaw") is not None else yaw_for(name)
        v = View(name=name, yaw=yaw % 360, rgba=read_rgba(image), path=str(image),
                 landmarks={k: float(y) for k, y in (spec.get("landmarks") or {}).items()})
        loaded.append(figure(v))
    size = loaded[0].rgba.shape[1::-1]
    if any(v.rgba.shape[1::-1] != size for v in loaded):
        raise ValueError("every view must have the same size")
    names = {v.name for v in loaded}

    has_existing_masks = False
    for raw in doc["elements"]:
        for vname, vs in (raw.get("views") or {}).items():
            if vname in names and isinstance(vs, dict):
                mp = _resolve(base, vs.get("mask"), resolve)
                if mp is not None and mp.is_file():
                    has_existing_masks = True
                    break
        if has_existing_masks:
            break

    generated: dict[str, dict[str, Path]] = {}
    used_backend = "inventory"
    if masks in element_masks.BACKENDS or (masks is None and not has_existing_masks and doc["elements"]):
        import tempfile

        used_backend = masks if masks in element_masks.BACKENDS else element_masks.DEFAULT_BACKEND
        work_dir = Path(mask_out) if mask_out is not None else Path(tempfile.mkdtemp(prefix="artpipe_refcheck_masks_"))
        norm_doc = dict(doc, views=[{"id": v.name, "image": v.path, "yaw": v.yaw} for v in loaded])
        generated = element_masks.mask_inventory_views(
            norm_doc,
            base,
            work_dir,
            backend=used_backend,
            threshold=float(mask_threshold),
            min_threshold=float(mask_min_threshold),
            device=device,
            priority=priority,
            resolve=resolve,
            predictor=predictor,
        )

    elements, extra, dropped = [], {}, []
    explicit_layers = any({"layer", "rank"} & raw.keys() or raw.get("stratum") in ("front", "back")
                          for raw in doc["elements"])
    for raw in doc["elements"]:
        name = raw.get("id") or raw.get("element") or raw.get("name")
        desc = raw.get("canonical") or raw.get("name") or name
        typ = element_masks.infer_type(desc, raw.get("type", "")) if not raw.get("type") else raw.get("type", "")
        lay = int(raw["layer"]) if "layer" in raw else element_masks.base_layer(
            name, typ, desc, stratum=raw.get("stratum"), rank=raw.get("rank"))
        e = Element(name=name, type=typ, side=raw.get("side", "center"),
                    pair=raw.get("pair"), pair_differs=raw.get("pair_differs"), layer=lay,
                    canonical=raw.get("canonical", ""))
        raw_views = raw.get("views") or {}
        for v in loaded:
            vname = v.name
            vs = raw_views.get(vname) if isinstance(raw_views, dict) else None
            gen_mp = generated.get(vname, {}).get(name) or generated.get(vname, {}).get(str(name).lower())
            if used_backend in element_masks.BACKENDS and masks in element_masks.BACKENDS:
                mp = gen_mp
                grade = None
            else:
                mp = (_resolve(base, vs.get("mask"), resolve) if isinstance(vs, dict) else None) or gen_mp
                grade = vs.get("grade") if isinstance(vs, dict) else None
            if mp is not None and mp.is_file():
                m = read_mask(mp, size)
                if grade in UNUSABLE:
                    extra[vname] = extra[vname] | m if vname in extra else m
                    dropped.append({"view": vname, "element": name, "why": f"mask graded {grade}"})
                else:
                    e.masks[vname] = m
            if isinstance(vs, dict):
                rp = _resolve(base, vs.get("removed"), resolve)
                if rp is not None:
                    e.removed[vname] = str(rp)
                if isinstance(vs.get("count"), int):
                    e.count[vname] = vs["count"]
        if isinstance(raw.get("count"), int):
            e.count = {v: raw["count"] for v in names} | e.count
        if removal:
            for vname in names:
                e.removed.setdefault(vname, str(_resolve(base, removal.format(view=vname, element=name), resolve)))
        elements.append(e)
    if not explicit_layers or len({e.layer for e in elements}) <= 1:
        lay_recs = [{"id": e.name, "layer": e.layer} for e in elements]
        m_by_v = {v.name: {e.name: e.masks[v.name] for e in elements if v.name in e.masks} for v in loaded}
        element_masks.refine_layers_by_containment(lay_recs, m_by_v)
        by_n = {r["id"]: r["layer"] for r in lay_recs}
        for e in elements:
            e.layer = by_n[e.name]
    _infer_pairs(elements)
    shared = _unshare(elements, [v.name for v in loaded])
    rs = RefSet(views=loaded, elements=elements, source=str(path))
    rs.masks_backend = used_backend
    rs.shared = shared
    rs.extra_figure = extra
    rs.dropped = dropped
    for v in loaded:
        refresh(rs, v)
    return rs


def refresh(rs, view):
    """Measure the figure again; every inventory mask counts as figure (white clothing on a
    white backdrop cannot be told apart from it by colour)."""
    import numpy as np

    figure(view)
    view._labels = None
    union = getattr(rs, "extra_figure", {}).get(view.name, np.zeros_like(view.fg)).copy()
    for e in rs.elements:
        m = e.masks.get(view.name)
        if m is not None:
            union |= m
    if union.any():
        view.fg = view.fg | union
        view.raw = view.raw | union
        view.envelope = view.envelope | _envelope(view.fg, SPECK_REACH) if hasattr(view, "envelope") else _envelope(view.fg, SPECK_REACH)
    return view


def _unshare(elements, views):
    """Where several elements carry the identical mask in a view, the mask is their union, not
    any one of them. Keep it for the element with the largest median area across the views
    where its mask is its own, drop it for the others, and return what was dropped."""
    import hashlib
    import numpy as np

    dropped = []
    for view in views:
        groups = {}
        for e in elements:
            m = e.masks.get(view)
            if m is not None and m.any():
                groups.setdefault(hashlib.sha1(np.packbits(m).tobytes()).hexdigest(), []).append(e)
        for members in groups.values():
            if len(members) < 2:
                continue

            def own(e):
                areas = [int(m.sum()) for v, m in e.masks.items() if v != view and m.any()
                         and not any(o is not e and o.masks.get(v) is not None and np.array_equal(o.masks[v], m) for o in elements)]
                return float(np.median(areas)) if areas else 0.0

            host = max(members, key=own)
            for e in members:
                if e is not host:
                    del e.masks[view]
                    dropped.append({"view": view, "element": e.name, "host": host.name})
    return dropped


def _infer_pairs(elements):
    by = {e.name: e for e in elements}
    for e in elements:
        if e.pair or not re.search(r"(^|_)(left|right)($|_)", e.name):
            continue
        other = re.sub(r"(^|_)(left|right)($|_)", lambda m: m.group(1) + ("right" if m.group(2) == "left" else "left") + m.group(3), e.name)
        if other in by:
            e.pair = other


# ---------------------------------------------------------------------------
# Shared measures
# ---------------------------------------------------------------------------

def extent(mask):
    import numpy as np

    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def axis_of(view):
    from design_views import silhouette_info

    return float(silhouette_info(view.fg)["axis_x"])


def flip(mask, axis):
    """Mirror a mask about the column axis (pixel-centre coordinates)."""
    import numpy as np

    w = mask.shape[1]
    cols = np.rint(2 * axis - 1 - np.arange(w)).astype(int)
    ok = (cols >= 0) & (cols < w)
    out = np.zeros_like(mask)
    out[:, ok] = mask[:, cols[ok]]
    return out


def labels(refset, view):
    """Label image: 0 background, -1 figure with no element, k+1 element k (highest layer wins).

    Figure pixels within FRINGE_PX of an element take the nearest element's label, so the
    anti-aliased rim between masks does not read as an unknown part. Cached until refresh.
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt

    cached = getattr(view, "_labels", None)
    if cached is not None:
        return cached
    lab = np.where(view.fg, -1, 0).astype(np.int16)
    order = sorted(range(len(refset.elements)), key=lambda k: refset.elements[k].layer)
    for k in order:
        m = refset.elements[k].masks.get(view.name)
        if m is not None:
            lab[m] = k + 1
    gap = lab == -1
    if gap.any() and (lab > 0).any():
        dist, (iy, ix) = distance_transform_edt(lab <= 0, return_indices=True)
        fill = gap & (dist <= FRINGE_PX)
        lab[fill] = lab[iy[fill], ix[fill]]
    view._labels = lab
    return lab


def blobs(mask, min_area):
    """Connected parts with at least min_area pixels, as (area, bool mask) largest first."""
    import cv2
    import numpy as np

    if not mask.any():
        return []
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = [(int(stats[i, cv2.CC_STAT_AREA]), lab == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return sorted(out, key=lambda t: -t[0])


def open_mask(mask, r=1):
    import cv2
    import numpy as np

    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)


def grow(mask, r):
    import cv2
    import numpy as np

    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def shrink(mask, r):
    import cv2
    import numpy as np

    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(mask.astype(np.uint8), k).astype(bool)


def to_lab(rgb):
    import numpy as np
    from checks import colour

    return colour.srgb_to_lab(np.asarray(rgb, np.float64).reshape(-1, 3), scale="byte")


def de2000(a, b):
    from checks import colour

    # kL=2 halves the weight of lightness: shading changes between views move lightness,
    # a recolour moves hue and chroma.
    return colour.delta_e(a, b, kL=2.0)


def dominant(rgba, mask, k=3, seed=0):
    """Dominant colours inside a mask: (Lab centres, weights) by weight, edges excluded."""
    import numpy as np

    inner = shrink(mask, 2)
    if inner.sum() < 30:
        inner = mask
    px = rgba[:, :, :3][inner]
    if len(px) < 8:
        return np.zeros((0, 3)), np.zeros(0)
    rng = np.random.default_rng(seed)
    if len(px) > 4000:
        px = px[rng.choice(len(px), 4000, replace=False)]
    lab = to_lab(px)
    k = min(k, len(np.unique(px, axis=0)))
    centres = lab[np.linspace(0, len(lab) - 1, k).astype(int)][np.argsort(lab[np.linspace(0, len(lab) - 1, k).astype(int)][:, 0])]
    # Lloyd iterations seeded by lightness quantiles keep the result deterministic.
    order = np.argsort(lab[:, 0])
    centres = np.stack([lab[order[int((i + 0.5) * len(lab) / k)]] for i in range(k)])
    for _ in range(12):
        d = ((lab[:, None, :] - centres[None]) ** 2).sum(-1)
        assign = d.argmin(1)
        centres = np.stack([lab[assign == i].mean(0) if (assign == i).any() else centres[i] for i in range(k)])
    weights = np.bincount(assign, minlength=k) / len(lab)
    keep = weights > 0.05
    idx = np.argsort(-weights[keep])
    return centres[keep][idx], weights[keep][idx]


def palette_gap(a, b):
    """Weighted symmetric nearest-colour CIEDE2000 between two dominant palettes."""
    import numpy as np

    (ca, wa), (cb, wb) = a, b
    if not len(ca) or not len(cb):
        return float("nan")
    d = de2000(ca[:, None, :], cb[None, :, :])
    return float(max((d.min(1) * wa).sum() / wa.sum(), (d.min(0) * wb).sum() / wb.sum()))


def _plain(x):
    if hasattr(x, "item") and not isinstance(x, (list, dict)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_plain(y) for y in x]
    return x


def _finding(check, view, element, metric, value, limit, ok, mask=None, **detail):
    detail = {k: _plain(v) for k, v in detail.items()}
    return {"check": check, "view": view, "element": element, "metric": metric,
            "value": None if value is None or (isinstance(value, float) and math.isnan(value)) else round(float(value), 4),
            "limit": limit, "ok": bool(ok), "mask": mask, **detail}


# ---------------------------------------------------------------------------
# 1. Framing and scale
# ---------------------------------------------------------------------------

def _median_others(values, name):
    import numpy as np

    others = [v for k, v in values.items() if k != name and v is not None]
    return float(np.median(others)) if others else None


def check_framing(rs, tol):
    import numpy as np

    out = []
    w, h = rs.size
    m = tol["edge_margin_px"]
    lines = {}
    for v in rs.views:
        ex = extent(v.fg)
        if ex is None:
            out.append(_finding("framing", v.name, "", "figure_px", 0, ">0", False))
            continue
        edge = np.zeros_like(v.fg)
        edge[:m, :] = edge[-m:, :] = True
        edge[:, :m] = edge[:, -m:] = True
        cut = v.fg & edge
        out.append(_finding("framing", v.name, "", "edge_px", int(cut.sum()), tol["max_edge_px"],
                            cut.sum() <= tol["max_edge_px"], grow(cut, 6) if cut.any() else None))
        lines[v.name] = {"crown": ex[0], "sole": ex[1], "axis": axis_of(v)}
    if len(lines) < 2:
        return out, {"lines": lines}
    height = float(np.median([l["sole"] - l["crown"] + 1 for l in lines.values()]))
    for name, l in lines.items():
        for key, limit in (("crown", "max_line_dev"), ("sole", "max_line_dev")):
            ref = _median_others({k: x[key] for k, x in lines.items()}, name)
            dev = (l[key] - ref) / height
            band = None
            if abs(dev) > tol[limit]:
                band = np.zeros((h, w), bool)
                a, b = sorted((int(ref), int(l[key])))
                band[max(0, a - 2):b + 3, :] = True
            out.append(_finding("framing", name, "", f"{key}_dev", dev, tol[limit], abs(dev) <= tol[limit], band,
                                px=round(l[key] - ref, 1), expected=round(ref, 1)))
    return out, {"lines": lines, "height": height}


# ---------------------------------------------------------------------------
# 2. Row alignment
# ---------------------------------------------------------------------------

def _exposed(mask, lab, which, k, over):
    """True when the element's top (or bottom) row is a real end, not where something drawn
    over it cuts it off.

    The columns that reach the extreme row must end in background or in an element drawn
    under this one. Every other column that ends in an element drawn over it (or unlabelled
    figure) must have that cover stop short of the extreme row, so no hidden part can reach
    past it.
    """
    import numpy as np

    cols = np.flatnonzero(mask.any(axis=0))
    if not len(cols):
        return False
    h = mask.shape[0]
    sub = mask[:, cols]
    if which == "top":
        end = sub.argmax(axis=0)
        step = -1
        extreme = end.min()
        near = end <= extreme + 2
    else:
        end = h - 1 - sub[::-1].argmax(axis=0)
        step = 1
        extreme = end.max()
        near = end >= extreme - 2
    safe = np.maximum(lab, 0)
    cover = ((lab > 0) & over[safe, k + 1]) | (lab == -1)
    rim = (lab == k + 1) & ~mask  # the fringe fill gave these to this element: look past them
    for i, c in enumerate(cols):
        r = end[i] + step
        for _ in range(FRINGE_PX):
            if 0 <= r < h and rim[r, c]:
                r += step
        if not 0 <= r < h:
            return False
        if not cover[r, c]:
            continue
        if near[i]:
            return False
        # Follow the cover past the end; it must stop before the extreme row.
        run = cover[r::step, c] if step > 0 else cover[r::-1, c]
        length = int(run.argmin()) if not run.all() else len(run)
        stop = r + step * (length - 1)
        if length == len(run) or (stop >= extreme if step > 0 else stop <= extreme):
            return False
    return True


def _layers(rs):
    import numpy as np

    return np.array([-1e9] + [e.layer for e in rs.elements], dtype=float)


def _layer_order(rs):
    """over[a, b]: label a draws over label b, from the inventory's layer numbers."""
    layer = _layers(rs)
    return layer[:, None] > layer[None, :]


def occlusion(rs, hull, labs, min_px=6, eps=1.0):
    """Per-view draw order from the labelled hull surface.

    Each view's labelled surface points are carried into every other view. Where points of
    two elements land on the same pixel, the nearer one draws over the farther one in that
    view. Pairs that never overlap keep the inventory's layer order.
    """
    import numpy as np

    n = len(rs.elements) + 1
    small = {v.name: _downscale_labels(labs[v.name], hull.s) for v in rs.views}
    zb = {v.name: hull.zbuf(hull.full, v.name) for v in rs.views}
    rows = np.arange(hull.hc)[:, None].repeat(hull.wc, 1)
    out = {}
    for v in rs.views:
        near = np.full((n, hull.hc, hull.wc), -np.inf, np.float32)
        gv = hull.geom[v.name]
        for u in rs.views:
            gu = hull.geom[u.name]
            ok = np.isfinite(zb[u.name]) & (small[u.name] > 0)
            if u.name == v.name or not ok.any():
                continue
            r, j = rows[ok], np.nonzero(ok)[1]
            z = zb[u.name][ok]
            jj = j + 0.5 - gu["ax"]
            X = jj * math.cos(gu["t"]) + z * math.sin(gu["t"])
            Y = jj * math.sin(gu["t"]) - z * math.cos(gu["t"])
            col = np.floor(gv["ax"] + X * math.cos(gv["t"]) + Y * math.sin(gv["t"])).astype(int)
            dep = (X * math.sin(gv["t"]) - Y * math.cos(gv["t"])).astype(np.float32)
            keep = (col >= 0) & (col < hull.wc)
            np.maximum.at(near, (small[u.name][ok][keep], r[keep], col[keep]), dep[keep])
        order = _layer_order(rs)
        present = np.isfinite(near).reshape(n, -1)
        flat = near.reshape(n, -1)
        for a in range(1, n):
            for b in range(a + 1, n):
                both = present[a] & present[b]
                if both.sum() < min_px:
                    continue
                da, db = flat[a, both], flat[b, both]
                a_over = int((da > db + eps).sum())
                b_over = int((db > da + eps).sum())
                if a_over + b_over >= min_px and a_over != b_over:
                    order[a, b] = a_over > b_over
                    order[b, a] = b_over > a_over
        out[v.name] = order
    return out


def check_rows(rs, tol, height, order=None):
    import numpy as np

    out = []
    w, h = rs.size
    labs = {v.name: labels(rs, v) for v in rs.views}
    order = order or {v.name: _layer_order(rs) for v in rs.views}
    limit = tol["max_line_dev"]
    for k, e in enumerate(rs.elements):
        ends = {}
        for v in rs.views:
            m = e.masks.get(v.name)
            if m is None or m.sum() < MIN_PART_PX:
                continue
            ex = extent(m)
            ends[v.name] = {"top": ex[0], "bottom": ex[1],
                            "top_exposed": _exposed(m, labs[v.name], "top", k, order[v.name]),
                            "bottom_exposed": _exposed(m, labs[v.name], "bottom", k, order[v.name])}
        biggest = max([int(e.masks[n].sum()) for n in ends] or [0])
        ends = {n: x for n, x in ends.items() if e.masks[n].sum() >= 0.5 * biggest}
        for name, x in ends.items():
            for which in ("top", "bottom"):
                refs = [o[which] for n, o in ends.items() if n != name and o[f"{which}_exposed"]]
                if not refs:
                    continue
                ref = float(np.median(refs))
                dev = (x[which] - ref) / height
                exposed = x[f"{which}_exposed"]
                # Occlusion can only hide an end: an occluded bottom reads high, an occluded top low.
                if exposed:
                    ok = abs(dev) <= limit
                else:
                    ok = dev <= limit if which == "bottom" else dev >= -limit
                band = None
                if not ok:
                    a, b = sorted((int(ref), x[which]))
                    band = np.zeros((h, w), bool)
                    cols = np.flatnonzero(e.masks[name].any(axis=0))
                    band[max(0, a - 3):b + 4, max(0, cols[0] - 6):cols[-1] + 7] = True
                out.append(_finding("rows", name, e.name, f"{which}_dev", dev, limit, ok, band,
                                    px=x[which] - ref, expected=round(ref, 1), exposed=exposed))
    # Landmarks given per view (for example from pose keypoints).
    names = sorted({n for v in rs.views for n in v.landmarks})
    for lm in names:
        values = {v.name: v.landmarks.get(lm) for v in rs.views}
        for name, y in values.items():
            if y is None:
                continue
            ref = _median_others(values, name)
            if ref is None:
                continue
            dev = (y - ref) / height
            band = None
            if abs(dev) > limit:
                band = np.zeros((h, w), bool)
                a, b = sorted((int(ref), int(y)))
                band[max(0, a - 2):b + 3, :] = True
            out.append(_finding("rows", name, f"landmark:{lm}", "line_dev", dev, limit, abs(dev) <= limit, band,
                                px=y - ref, expected=round(ref, 1)))
    return out


# ---------------------------------------------------------------------------
# 3. Front and back mirror
# ---------------------------------------------------------------------------

def _pair_view(rs, yaw):
    return next((v for v in rs.views if abs(((v.yaw - yaw + 180) % 360) - 180) < 1), None)


def check_mirror(rs, tol, axis):
    """Back silhouette against the flipped front one; the XOR is attributed to elements."""
    import numpy as np

    out = []
    front, back = _pair_view(rs, 0), _pair_view(rs, 180)
    if front is None or back is None:
        return out, None
    # The flipped front, moved to fit the back best: a turntable keeps front and back
    # centres symmetric about the rotation axis, so only the residual shape is a defect.
    fa = axis[front.name]
    shift = int(round(axis[back.name] - fa))
    flipped = np.roll(flip(front.fg, fa), shift, axis=1)
    union = flipped | back.fg
    xor = open_mask(flipped ^ back.fg, 1)
    ratio = xor.sum() / max(1, union.sum())
    out.append(_finding("mirror", back.name, "", "xor_ratio", ratio, tol["max_mirror_xor"], ratio <= tol["max_mirror_xor"],
                        xor if ratio > tol["max_mirror_xor"] else None, against=front.name))
    fig = max(1, int(back.fg.sum()))
    # Flipping the front onto the back keeps each side's name: the character's left lands
    # where the back view shows the left.
    labs_b, labs_f = labels(rs, back), np.roll(flip(labels(rs, front), fa), shift, axis=1)
    for k, e in enumerate(rs.elements):
        own = xor & ((labs_b == k + 1) | (labs_f == k + 1))
        area = own.sum() / fig
        if not own.any():
            continue
        parts = blobs(own, max(MIN_PART_PX, int(tol["max_hull_blob"] * fig)))
        bad = bool(parts)
        out.append(_finding("mirror", back.name, e.name, "xor_area", area, tol["max_hull_blob"], not bad,
                            own if bad else None, against=front.name))
    return out, xor


def flip_labels(rs, lab, axis):
    """Mirror a label image and swap left/right pairs so names stay on the character's side."""
    import numpy as np

    out = np.zeros_like(lab)
    w = lab.shape[1]
    cols = np.rint(2 * axis - 1 - np.arange(w)).astype(int)
    ok = (cols >= 0) & (cols < w)
    out[:, ok] = lab[:, cols[ok]]
    index = {e.name: k for k, e in enumerate(rs.elements)}
    swap = np.arange(len(rs.elements) + 2) - 1
    for k, e in enumerate(rs.elements):
        if e.pair in index:
            swap[k + 1] = index[e.pair] + 1
    remap = out.copy()
    pos = out > 0
    remap[pos] = swap[out[pos]]
    return remap


# ---------------------------------------------------------------------------
# 4. Visual hull
# ---------------------------------------------------------------------------

def _downscale_bool(mask, s):
    import cv2
    import numpy as np

    h, w = mask.shape
    return cv2.resize(mask.astype(np.float32), (math.ceil(w / s), math.ceil(h / s)), interpolation=cv2.INTER_AREA) >= 0.5


def _downscale_labels(lab, s):
    import cv2

    h, w = lab.shape
    return cv2.resize(lab, (math.ceil(w / s), math.ceil(h / s)), interpolation=cv2.INTER_NEAREST)


def _upscale(mask, size):
    import cv2
    import numpy as np

    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)


class Hull:
    """Per-row carving with orthographic turntable cameras at working scale.

    Voxel (x, y) in a row projects to column axis + x cos(yaw) + y sin(yaw); its nearness to
    the camera is x sin(yaw) - y cos(yaw). Yaw 90 shows the figure's left side.
    """

    def __init__(self, rs, axis, scale):
        import numpy as np

        self.s = scale
        w, h = rs.size
        self.wc, self.hc = math.ceil(w / scale), math.ceil(h / scale)
        # The grid only needs to reach as far from the axis as any silhouette does.
        reach = 2
        for v in rs.views:
            cols = np.flatnonzero(v.fg.any(axis=0))
            if len(cols):
                a = axis[v.name]
                reach = max(reach, abs(cols[0] - a), abs(cols[-1] + 1 - a))
        n = min(self.wc, 2 * math.ceil(reach / scale) + 4)
        c = (np.arange(n) - n / 2 + 0.5)
        self.x, self.y = [a.ravel() for a in np.meshgrid(c, c, indexing="ij")]
        self.views = [v.name for v in rs.views]
        self.geom = {}
        for v in rs.views:
            t = math.radians(v.yaw)
            ax = axis[v.name] / scale
            col = ax + self.x * math.cos(t) + self.y * math.sin(t)
            ci = np.floor(col).astype(int)
            valid = (ci >= 0) & (ci < self.wc)
            order = np.flatnonzero(valid)[np.argsort(ci[valid], kind="stable")]
            cols, starts = np.unique(ci[order], return_index=True)
            self.geom[v.name] = dict(t=t, ax=ax, ci=np.where(valid, ci, -1), depth=self.x * math.sin(t) - self.y * math.cos(t),
                                     order=order, cols=cols, starts=starts)
        self.sil = {v.name: _downscale_bool(v.fg, scale) for v in rs.views}
        rows = np.flatnonzero(np.any([m.any(axis=1) for m in self.sil.values()], axis=0))
        self.rows = np.arange(rows[0], rows[-1] + 1) if len(rows) else np.arange(0)
        self.inside = {k: self.gather(self.sil[k], k, outside=True) for k in self.views}
        self.count = sum(m.astype(np.int8) for m in self.inside.values())
        self.full = self.count == len(self.views)

    def gather(self, img, view, outside=False):
        import numpy as np

        g = self.geom[view]
        ci = g["ci"]
        sub = img[self.rows][:, np.maximum(ci, 0)]
        # A view says nothing about points outside its frame (outside=True keeps them).
        sub[:, ci < 0] = outside
        return sub

    def ray(self, values, view, func, empty):
        """Reduce voxel values along each pixel's ray: (rows, P) -> (hc, wc)."""
        import numpy as np

        g = self.geom[view]
        out = np.full((self.hc, self.wc), empty, dtype=values.dtype)
        if len(g["order"]):
            out[np.ix_(self.rows, g["cols"])] = func.reduceat(values[:, g["order"]], g["starts"], axis=1)
        return out

    def zbuf(self, solid, view):
        import numpy as np

        key = (id(solid), view)
        memo = self.__dict__.setdefault("_zmemo", {})
        if key in memo and memo[key][0] is solid:
            return memo[key][1]
        memo[key] = (solid, self._zbuf(solid, view))
        return memo[key][1]

    def _zbuf(self, solid, view):
        import numpy as np

        d = np.where(solid, self.geom[view]["depth"][None, :].astype(np.float32), np.float32(-np.inf))
        return self.ray(d, view, np.maximum, np.float32(-np.inf))

    def transfer(self, z_v, v, u, z_u, eps=1.5):
        """For each pixel of v with a surface depth, the column in u where that surface point
        lands and whether u sees it. Returns (cols int, visible bool), shaped like z_v."""
        import numpy as np

        gv, gu = self.geom[v], self.geom[u]
        jj = np.arange(self.wc)[None, :] + 0.5 - gv["ax"]
        has = np.isfinite(z_v)
        z_v = np.where(has, z_v, 0)
        X = jj * math.cos(gv["t"]) + z_v * math.sin(gv["t"])
        Y = jj * math.sin(gv["t"]) - z_v * math.cos(gv["t"])
        col = gu["ax"] + X * math.cos(gu["t"]) + Y * math.sin(gu["t"])
        dep = X * math.sin(gu["t"]) - Y * math.cos(gu["t"])
        ok = has
        ci = np.where(ok, np.floor(np.where(ok, col, 0)), -1).astype(int)
        ok &= (ci >= 0) & (ci < self.wc)
        rows = np.arange(self.hc)[:, None].repeat(self.wc, 1)
        front = np.where(ok, z_u[rows, np.clip(ci, 0, self.wc - 1)], np.inf)
        vis = ok & (dep >= front - eps)
        return np.where(ok, ci, -1), vis


def check_hull(rs, tol, axis, hull=None):
    """Silhouette votes per voxel; a view is blamed where it alone disagrees with all others."""
    import numpy as np

    out = []
    n = len(rs.views)
    if n < 3:
        return out, None
    w, h = rs.size
    hull = hull or Hull(rs, axis, max(1, round(h / WORK_ROWS)))
    full = hull.full
    near = hull.count >= n - 1
    fig = {v.name: max(1, int(v.fg.sum())) for v in rs.views}
    missing = {v.name: np.zeros((hull.hc, hull.wc), bool) for v in rs.views}
    extra = {}
    # Voxels that every view but one contains and that lie on rays the consensus hull leaves
    # unexplained, seen so from at least two directions (front and back share one).
    seen_from = {}
    for v in rs.views:
        sil = hull.sil[v.name]
        explained = hull.ray(full, v.name, np.logical_or, False)
        loose = hull.ray(near, v.name, np.logical_or, False)
        extra[v.name] = sil & ~loose
        unexplained = sil & ~explained & loose
        if unexplained.any():
            key = round(v.yaw % 180)
            seen_from[key] = seen_from.get(key, False) | hull.gather(unexplained, v.name)
    if seen_from:
        directions = sum(m.astype(np.int8) for m in seen_from.values())
        suspect = (directions >= 2) & (hull.count == n - 1)
        for d in rs.views:
            blame = suspect & ~hull.inside[d.name]
            if blame.any():
                missing[d.name] |= hull.ray(blame, d.name, np.logical_or, False) & ~hull.sil[d.name]
    labs = {v.name: labels(rs, v) for v in rs.views}
    for v in rs.views:
        for kind, region in (("extra", extra[v.name]), ("missing", missing[v.name])):
            region = open_mask(region, 1)
            big = _upscale(region, (w, h))
            parts = blobs(big, max(MIN_PART_PX, int(tol["max_hull_blob"] * fig[v.name])))
            area = sum(a for a, _ in parts) / fig[v.name]
            if not parts:
                out.append(_finding("hull", v.name, "", f"{kind}_area", area, tol["max_hull_blob"], True))
                continue
            for a, part in parts:
                name = _attribute(rs, labs, v.name, part, kind, hull)
                out.append(_finding("hull", v.name, name, f"{kind}_area", a / fig[v.name], tol["max_hull_blob"], False,
                                    grow(part, 3)))
    out += _label_transfer(rs, tol, hull, full, labs, fig)
    return out, hull


def _attribute(rs, labs, view, part, kind, hull):
    """Element name under an extra blob, or the element just inside a missing blob."""
    import numpy as np

    lab = labs[view]
    vals = lab[part]
    if kind == "missing" or not (vals > 0).any():
        ring = grow(part, 6) & ~part
        vals = lab[ring]
    vals = vals[vals > 0]
    if not len(vals):
        return ""
    return rs.elements[int(np.bincount(vals).argmax()) - 1].name


def _interior_labels(lab, r):
    """Mark pixels within r of a label boundary unknown (-1): the hull surface is only
    approximately the true surface, so boundaries land a few pixels apart between views."""
    import cv2
    import numpy as np

    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    lo = cv2.erode(lab.astype(np.float32), k)
    hi = cv2.dilate(lab.astype(np.float32), k)
    return np.where(lo == hi, lab, -1).astype(lab.dtype)


def _label_transfer(rs, tol, hull, solid, labs, fig):
    """Carry element labels between views across the shared hull surface.

    Where the other views that see a surface point all name one element and this view names
    another, this view has that element missing (or the other one extra) there.
    """
    import numpy as np

    out = []
    w, h = rs.size
    small = {v.name: _interior_labels(_downscale_labels(labs[v.name], hull.s), LABEL_EDGE) for v in rs.views}
    zb = {v.name: hull.zbuf(solid, v.name) for v in rs.views}
    ne = len(rs.elements)
    for v in rs.views:
        lv = small[v.name]
        votes = np.zeros((ne + 1, hull.hc, hull.wc), np.int16)
        seen = np.zeros((hull.hc, hull.wc), np.int16)
        rows = np.arange(hull.hc)[:, None].repeat(hull.wc, 1)
        for u in rs.views:
            if u.name == v.name or abs((u.yaw - v.yaw + 180) % 360 - 180) > LABEL_MAX_ANGLE:
                continue
            ci, vis = hull.transfer(zb[v.name], v.name, u.name, zb[u.name])
            lu = np.where(vis, small[u.name][rows, np.clip(ci, 0, hull.wc - 1)], -1)
            known = vis & (lu >= 0)
            seen += known
            for k in np.unique(lu[known]):
                votes[k] += (lu == k) & known
        claim = votes.argmax(0)
        top = votes.max(0)
        agreed = (seen >= 1) & (top == seen) & (lv >= 0)
        for k, e in enumerate(rs.elements):
            code = k + 1
            area = int((labs[v.name] == code).sum())
            limit = max(MIN_PART_PX, tol["min_label_blob"] * fig[v.name], tol["max_label_blob"] * area)
            for kind, region in (("label_missing", agreed & (claim == code) & (lv != code)),
                                 ("label_extra", agreed & (claim != code) & (lv == code))):
                if not region.any():
                    continue
                big = _upscale(open_mask(region, 2), (w, h)) & (labs[v.name] >= 0)
                if kind == "label_extra":
                    big &= labs[v.name] == code
                parts = blobs(big, int(limit))
                if not parts:
                    continue
                total = sum(a for a, _ in parts)
                ref = max(area, total)
                mask = np.zeros((h, w), bool)
                for _, p in parts:
                    mask |= p
                out.append(_finding("hull", v.name, e.name, f"{kind}_area", total / ref, tol["max_label_blob"], False,
                                    grow(mask, 3), px=total))
    return out


# ---------------------------------------------------------------------------
# 5. Left/right pairs
# ---------------------------------------------------------------------------

def check_pairs(rs, tol, axis, height, order=None):
    import numpy as np

    out = []
    by = {e.name: e for e in rs.elements}
    done = set()
    for e in rs.elements:
        o = by.get(e.pair or "")
        if o is None or (o.name, e.name) in done:
            continue
        done.add((e.name, o.name))
        left, right = (e, o) if e.side == "left" or "left" in e.name else (o, e)
        if e.pair_differs or o.pair_differs:
            out.append(_finding("pairs", "", left.name, "pair_differs", None, None, True, other=right.name,
                                note=str(e.pair_differs or o.pair_differs)))
            continue
        for v in rs.views:
            ml, mr = left.masks.get(v.name), right.masks.get(v.name)
            selfmirror = abs(((v.yaw + 180) % 180)) < 1 or abs(v.yaw % 180) < 1
            if not selfmirror or ml is None or mr is None or ml.sum() < MIN_PART_PX or mr.sum() < MIN_PART_PX:
                continue
            a = axis[v.name]
            # Compare only where neither side is covered by a higher layer in either image.
            lab = labels(rs, v)
            ov = (order or {}).get(v.name)
            if ov is None:
                ov = _layer_order(rs)
            idx = {x.name: i + 1 for i, x in enumerate(rs.elements)}
            li, ri = idx[left.name], idx[right.name]
            safe = np.maximum(lab, 0)
            over = ((lab > 0) & (lab != li) & (lab != ri) & (ov[safe, li] | ov[safe, ri])) | (lab == -1)
            valid = ~(over | flip(over, a))
            ml, mr = ml & valid, mr & valid
            if ml.sum() < MIN_PART_PX or mr.sum() < MIN_PART_PX:
                continue
            fr = flip(mr, a)
            al, ar = int(ml.sum()), int(mr.sum())
            el, er = extent(ml), extent(mr)
            area = abs(al - ar) / max(al, ar)
            length = abs((el[1] - el[0]) - (er[1] - er[0])) / height
            rows = np.arange(min(el[0], er[0]), max(el[1], er[1]) + 1)
            wl, wr = ml[rows].sum(1), fr[rows].sum(1)
            profile = np.abs(wl - wr).mean() / max(1.0, np.maximum(wl, wr)[np.maximum(wl, wr) > 0].mean())
            de = palette_gap(dominant(v.rgba, ml), dominant(v.rgba, mr))
            diff = (ml ^ fr) & valid
            for metric, value, key in (("area_gap", area, "max_pair_area"), ("length_gap", length, "max_pair_length"),
                                       ("profile_gap", profile, "max_pair_profile"), ("palette_de", de, "max_pair_de")):
                ok = not (value > tol[key])
                out.append(_finding("pairs", v.name, left.name, metric, value, tol[key], ok,
                                    None if ok else grow(diff if metric != "palette_de" else (ml | mr), 2), other=right.name))
    return out


# ---------------------------------------------------------------------------
# 6. Palette, 7. Counts
# ---------------------------------------------------------------------------

def area_scale(rs):
    w, h = rs.size
    return w * h / REF_AREA


def palettes(rs):
    """Dominant colours per element per view, skipping slivers (under a quarter of the
    element's largest view or under the minimum size)."""
    least = max(20, PALETTE_MIN_PX * area_scale(rs))
    out = {}
    for e in rs.elements:
        areas = {n: int(m.sum()) for n, m in e.masks.items()}
        top = max(areas.values() or [0])
        out[e.name] = {v.name: dominant(v.rgba, e.masks[v.name]) for v in rs.views
                       if areas.get(v.name, 0) >= max(least, 0.25 * top)}
    return out


def check_palette(rs, tol, pals):
    import numpy as np

    out = []
    for e in rs.elements:
        p = pals[e.name]
        if len(p) < 3:
            continue
        names = list(p)
        gap = np.array([[0.0 if a == b else palette_gap(p[a], p[b]) for b in names] for a in names])
        # The medoid view (closest to all others) stands for the element's palette; one
        # recoloured view then differs from it without dragging the others along.
        medoid = names[int(np.nansum(gap, axis=1).argmin())]
        for i, name in enumerate(names):
            drift = float(np.nanmin(np.delete(gap[i], i))) if name == medoid else float(gap[i, names.index(medoid)])
            ok = drift <= tol["max_palette_de"]
            out.append(_finding("palette", name, e.name, "de2000", drift, tol["max_palette_de"], ok,
                                None if ok else e.masks[name],
                                colours=["#%02x%02x%02x" % tuple(int(c) for c in lab_to_rgb(x)) for x in p[name][0]]))
    return out


def lab_to_rgb(lab):
    import numpy as np
    from checks import colour

    return colour.lab_to_srgb(np.asarray(lab, float).reshape(3)).astype(np.float64)


def parts(mask):
    area = int(mask.sum())
    return blobs(open_mask(mask, 1), max(MIN_PART_PX, int(0.02 * area)))


def check_counts(rs, tol):
    from collections import Counter

    out = []
    for e in rs.elements:
        counts, areas = {}, {}
        for v in rs.views:
            m = e.masks.get(v.name)
            if m is None or m.sum() < MIN_PART_PX:
                continue
            counts[v.name] = len(parts(m))
            areas[v.name] = int(m.sum())
        if not counts:
            continue
        big = {k for k, a in areas.items() if a >= 0.85 * max(areas.values())}
        for name, c in counts.items():
            want = e.count.get(name)
            if want is None:
                if name not in big or len(big) < 3:
                    continue
                others = [counts[k] for k in big if k != name]
                common, freq = Counter(others).most_common(1)[0]
                if freq < 2:
                    continue
                want = common
            ok = abs(c - want) <= tol["max_count_delta"]
            out.append(_finding("counts", name, e.name, "parts", c, want, ok, None if ok else grow(e.masks[name], 2)))
    return out


# ---------------------------------------------------------------------------
# 8. Image faults
# ---------------------------------------------------------------------------

def specks(view):
    """Small marks apart from the figure that clearly differ from the background."""
    import numpy as np

    env = getattr(view, "envelope", None)
    loose = view.raw & ~grow(view.fg if env is None else env | view.fg, SPECK_GAP) & ~getattr(view, "shade", np.zeros_like(view.fg))
    limit = max(64, int(0.0005 * view.fg.sum()))
    out = np.zeros_like(loose)
    for area, part in blobs(loose, 1):
        if area <= limit:
            out |= part
    return out


def border_touch(fg):
    """Share of the frame's border pixels that belong to the figure."""
    import numpy as np

    edge = np.concatenate([fg[0], fg[-1], fg[1:-1, 0], fg[1:-1, -1]])
    return float(edge.mean()) if edge.size else 0.0


def check_faults(rs, tol):
    import cv2
    import numpy as np
    from design_views import srgb_to_oklab

    out = []
    rs.unmeasured = []
    for v in rs.views:
        touch = border_touch(v.fg)
        if touch > MAX_BORDER_TOUCH:
            # A close crop: the backdrop does not frame the figure, so pale parts that reach the
            # edge cannot be told from it. Framing reports the crop; these stay unmeasured.
            rs.unmeasured.append({"view": v.name, "metrics": ["speck_px", "background_p99", "halo"],
                                  "why": f"figure covers {touch:.0%} of the frame border"})
            continue
        sp = specks(v)
        n = int(sp.sum())
        out.append(_finding("faults", v.name, "", "speck_px", n, tol["max_speck_px"], n <= tol["max_speck_px"],
                            grow(sp, 6) if n > tol["max_speck_px"] else None))
        if v.bg is not None:
            lab = srgb_to_oklab(v.rgba[:, :, :3])
            dist = np.linalg.norm(lab - srgb_to_oklab(np.array([[v.bg]], np.uint8))[0, 0], axis=-1)
            back = ~grow(v.raw, 4)
            p99 = float(np.percentile(dist[back], 99)) if back.any() else 0.0
            bad = back & (dist > tol["max_background"])
            out.append(_finding("faults", v.name, "", "background_p99", p99, tol["max_background"], p99 <= tol["max_background"],
                                bad if p99 > tol["max_background"] else None))
            ring = grow(v.fg, 3) & ~grow(v.fg, 1)
            halo = float(dist[ring].mean()) if ring.any() else 0.0
            out.append(_finding("faults", v.name, "", "halo", halo, tol["max_halo"], halo <= tol["max_halo"],
                                ring if halo > tol["max_halo"] else None))
        else:
            a = v.rgba[:, :, 3]
            ring = (a > 0) & (a < 128) & ~grow(v.fg, 1)
            frac = ring.sum() / max(1, (grow(v.fg, 2) & ~v.fg).sum())
            out.append(_finding("faults", v.name, "", "halo", frac, tol["max_halo"], frac <= tol["max_halo"],
                                ring if frac > tol["max_halo"] else None))
    for v in rs.views:
        score, line = seam(v.rgba, _label_edges(rs, v) if rs.elements else None, tol["max_seam"])
        out.append(_finding("faults", v.name, "", "seam", score, tol["max_seam"], score <= tol["max_seam"],
                            line if score > tol["max_seam"] else None))
    lum = {v.name: cv2.cvtColor(v.rgba[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32) for v in rs.views}
    grad = {k: np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)) for k, x in lum.items()}
    for e in rs.elements:
        sharp = {}
        for v in rs.views:
            m = e.masks.get(v.name)
            if m is None or m.sum() < max(40, 200 * area_scale(rs)):
                continue
            value = _sharpness(lum[v.name], grad[v.name], m, v.fg)
            if value is not None:
                sharp[v.name] = value
            band = _banding(lum[v.name], shrink(m, 3))
            if band is not None:
                out.append(_finding("faults", v.name, e.name, "banding", band, tol["max_banding"], band <= tol["max_banding"],
                                    None if band <= tol["max_banding"] else m))
        if len(sharp) >= 3:
            for name, s in sharp.items():
                ref = float(np.median([x for k, x in sharp.items() if k != name]))
                ratio = s / ref if ref > 0 else 1.0
                ok = ratio >= tol["min_blur_ratio"]
                out.append(_finding("faults", name, e.name, "blur_ratio", ratio, tol["min_blur_ratio"], ok,
                                    None if ok else e.masks[name]))
    return out


def _label_edges(rs, view, r=2):
    """Pixels within r of a boundary between two inventory labels (drawn element edges)."""
    import numpy as np

    lab = labels(rs, view)
    edge = np.zeros(lab.shape, bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    return grow(edge, r)


def seam(rgba, ignore=None, limit=None, k=2.5, floor=6.0, reach=10):
    """Straight paste seams: a column (or row) whose colour step to its neighbour is far above
    the steps of the columns around it, at many pixels along it. Content edges curve; the
    border of a pasted patch runs straight. Pixels in `ignore` (known element boundaries,
    which may legitimately run straight) do not count. Returns (hot pixels on the worst line /
    image side, highlight mask of that line, plus every other line scoring above `limit`)."""
    import cv2
    import numpy as np

    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    best, mask = 0.0, None
    for axis in (1, 0):
        d = np.abs(np.diff(lab, axis=axis)).sum(-1)
        if axis == 0:
            d = d.T                       # rows become columns: always look for vertical lines
        side = d.shape[0]
        hot = d > k * np.maximum(cv2.blur(d, (7, 1)), 1.0) + floor
        if ignore is not None:
            skip = (ignore[:, 1:] | ignore[:, :-1]) if axis == 1 else (ignore[1:, :] | ignore[:-1, :]).T
            hot &= ~skip
        count = hot.sum(axis=0).astype(np.float32)
        around = np.array([np.median(np.r_[count[max(0, x - reach):max(0, x - 2)], count[x + 3:x + reach + 1]] if len(count) > 5 else [0])
                           for x in range(len(count))])
        excess = (count - 3 * np.maximum(around, 1)) / side
        x = int(excess.argmax())
        lines = [x] if excess[x] > 0 else []
        if limit is not None:
            lines += [c for c in np.flatnonzero(excess > limit)
                      if excess[c] >= excess[max(0, c - 3):c + 4].max() and c != x]
        m = np.zeros((side, d.shape[1] + 1), bool)
        for c in lines:
            rows = np.flatnonzero(hot[:, c])
            m[rows[0]:rows[-1] + 1, max(0, c - 2):c + 4] = True
        if lines:
            mask = (m if axis == 1 else m.T) | (mask if mask is not None else False)
            best = max(best, float(excess[x]))
    return max(0.0, best), mask


def _sharpness(lum, grad, mask, fg):
    """Edge steepness where the element meets the background: the peak gradient across the
    outline over the brightness step it makes. A blurred view spreads the step and scores low."""
    import numpy as np

    edge = mask & ~shrink(mask, 1) & grow(~fg, 2)
    if edge.sum() < 60:
        return None
    near = grow(edge, 2)
    inside = shrink(mask, 3)
    outside = ~grow(fg, 3) & grow(edge, 6)
    if inside.sum() < 20 or outside.sum() < 20:
        return None
    step = abs(float(np.median(lum[inside & grow(edge, 6)] if (inside & grow(edge, 6)).any() else lum[inside])) - float(np.median(lum[outside])))
    if step < 12:
        return None
    return float(np.percentile(grad[near], 90)) / step


def _banding(lum, inner):
    """Fraction of the element covered by posterised ramps: six or more steps of 2 to 6
    levels within 25 pixels, with flat runs between and no larger edge. One anti-aliased cel
    edge makes at most two steps; noise leaves no flat runs; 8-bit ramps step by 1."""
    import cv2
    import numpy as np

    if inner.sum() < 100:
        return None
    f = lum.astype(np.float32)
    hits = np.zeros(f.shape, bool)
    for axis in (0, 1):
        g = np.abs(np.diff(f, axis=axis, append=np.take(f, [-1], axis=axis)))
        small = ((g >= 2) & (g <= 6)).astype(np.float32)
        big = (g > 6).astype(np.float32)
        zero = (g == 0).astype(np.float32)
        k = (1, 25) if axis == 1 else (25, 1)
        n_small = cv2.boxFilter(small, -1, k, normalize=False)
        n_big = cv2.boxFilter(big, -1, k, normalize=False)
        n_zero = cv2.boxFilter(zero, -1, k, normalize=False)
        hits |= (n_small >= 6) & (n_big == 0) & (n_zero >= 14)
    return float(hits[inner].mean())


# ---------------------------------------------------------------------------
# Run every check
# ---------------------------------------------------------------------------

def tolerances(overrides=None):
    tol = dict(TOLERANCES)
    for k, v in (overrides or {}).items():
        if k not in TOLERANCE_KEYS:
            raise ValueError(f"unknown tolerance {k!r}; known {sorted(TOLERANCE_KEYS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise ValueError(f"tolerance {k} must be a number >= 0")
        tol[k] = v
    return tol


def check_all(rs, tol=None, checks=CHECKS, accept=()):
    """Run the checks. Returns (findings, facts). Accepted keys ELEMENT:CHECK:VIEW stay listed."""
    tol = tolerances(tol)
    unknown = set(checks) - set(CHECKS)
    if unknown:
        raise ValueError(f"unknown checks {sorted(unknown)}")
    findings = []
    framing, facts = check_framing(rs, tol)
    if "framing" in checks:
        findings += framing
    height = facts.get("height") or rs.size[1]
    axis = {v.name: axis_of(v) for v in rs.views}
    _common_axis(rs, axis)
    hull = order = None
    if len(rs.views) >= 3:
        hull = Hull(rs, axis, max(1, round(rs.size[1] / WORK_ROWS)))
        if rs.elements:
            order = occlusion(rs, hull, {v.name: labels(rs, v) for v in rs.views})
    if "rows" in checks:
        findings += check_rows(rs, tol, height, order)
    if "mirror" in checks:
        findings += check_mirror(rs, tol, axis)[0]
    if "hull" in checks:
        findings += check_hull(rs, tol, axis, hull)[0]
    if "pairs" in checks:
        findings += check_pairs(rs, tol, axis, height, order)
    pals = palettes(rs) if ("palette" in checks) else {}
    if "palette" in checks:
        findings += check_palette(rs, tol, pals)
    if "counts" in checks:
        findings += check_counts(rs, tol)
    if "faults" in checks:
        findings += check_faults(rs, tol)
    accepted = set(accept or ())
    for f in findings:
        key = f"{f['element']}:{f['check']}:{f['view']}"
        if not f["ok"] and key in accepted:
            f["accepted"] = True
    facts.update(height=height, axis=axis, tolerances=tol, unmeasured=getattr(rs, "unmeasured", []))
    return findings, facts


def rotation_axis(front, back, reach=0.1):
    """Rotation axis column from a front and back view: the back is the front mirrored about
    the axis, so the shift that best fits the flipped front onto the back gives it."""
    import numpy as np

    w = front.shape[1]
    a, b = front[::2, ::-1], back[::2]
    best, score = 0, -1.0
    for step, centre, span in ((4, 0, int(reach * w)), (1, None, 4)):
        c = best if centre is None else centre
        for sh in range(c - span, c + span + 1, step):
            r = np.roll(a, sh, axis=1)
            iou = (r & b).sum() / max(1, (r | b).sum())
            if iou > score:
                best, score = sh, iou
    return (w + best) / 2.0


def _common_axis(rs, axis):
    """Turntable views share one rotation axis, taken from front and back when both exist,
    else from the front (or first) view's centre."""
    front, back = _pair_view(rs, 0), _pair_view(rs, 180)
    if front is not None and back is not None:
        ref = rotation_axis(front.fg, back.fg)
    else:
        ref = axis[(front or rs.views[0]).name]
    for v in rs.views:
        axis[v.name] = ref


def failing(findings):
    return [f for f in findings if not f["ok"] and not f.get("accepted")]


def summary(findings):
    out = {}
    for f in findings:
        c = out.setdefault(f["check"], {"measured": 0, "failing": 0, "accepted": 0})
        c["measured"] += 1
        c["failing"] += (not f["ok"]) and not f.get("accepted")
        c["accepted"] += bool(f.get("accepted"))
    return out


# ---------------------------------------------------------------------------
# Deterministic fixes
# ---------------------------------------------------------------------------

def _warp(img, matrix, size, fill, nearest=False):
    import cv2

    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LANCZOS4
    return cv2.warpAffine(img, matrix, size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


def _chosen(findings, only):
    return [f for f in failing(findings) if only is None or only(f)]


def fix_framing(rs, facts, findings, tol, only=None):
    """Scale and move a view whose crown or sole is off onto the median lines of the other
    views (the same reference the check uses, so one bad view cannot drag the target)."""
    import numpy as np

    bad = {f["view"] for f in _chosen(findings, only) if f["check"] == "framing" and f["metric"] in ("crown_dev", "sole_dev", "axis_dev")}
    lines = facts.get("lines") or {}
    if not bad or len(lines) < 3:
        return []
    acts = []
    w, h = rs.size
    for v in rs.views:
        if v.name not in bad:
            continue
        l = lines[v.name]
        crown = _median_others({k: x["crown"] for k, x in lines.items()}, v.name)
        sole = _median_others({k: x["sole"] for k, x in lines.items()}, v.name)
        a = facts["axis"][v.name]
        scale = (sole - crown) / max(1.0, l["sole"] - l["crown"])
        tx = a - scale * a
        ty = sole - scale * l["sole"]
        mat = np.array([[scale, 0, tx], [0, scale, ty]], np.float64)
        fill = (*v.bg, 255) if v.bg is not None else (0, 0, 0, 0)
        v.rgba = _warp(v.rgba, mat, (w, h), fill)
        for e in rs.elements:
            if v.name in e.masks:
                e.masks[v.name] = _warp(e.masks[v.name].astype(np.uint8) * 255, mat, (w, h), 0) >= 128
        refresh(rs, v)
        acts.append({"fix": "reframe", "view": v.name, "scale": round(scale, 5), "dx": round(tx, 2), "dy": round(ty, 2)})
    return acts


def fix_specks(rs, findings, only=None):
    acts = []
    for f in _chosen(findings, only):
        if f["check"] != "faults" or f["metric"] != "speck_px":
            continue
        v = rs.view(f["view"])
        sp = grow(specks(v), 1) & ~grow(v.fg, SPECK_GAP - 1)
        if v.bg is not None:
            v.rgba[sp] = (*v.bg, 255)
        else:
            v.rgba[sp] = 0
        refresh(rs, v)
        acts.append({"fix": "clear_specks", "view": v.name, "pixels": int(sp.sum())})
    return acts


def fix_palette(rs, findings, pals, tol, only=None):
    """Shift each dominant colour of the element to the matching canonical colour, in Lab,
    inside the element mask only. Shading inside each colour is kept."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    import recolour as rc

    acts = []
    for f in _chosen(findings, only):
        if f["check"] != "palette":
            continue
        e = next(x for x in rs.elements if x.name == f["element"])
        v = rs.view(f["view"])
        good = [pals[e.name][k] for k in pals[e.name] if k != v.name and
                not any(g["check"] == "palette" and g["element"] == e.name and g["view"] == k and not g["ok"] for g in findings)]
        if len(good) < 2:
            continue
        canon = _canonical(good)
        mine_c, mine_w = pals[e.name][v.name]
        if not len(mine_c) or not len(canon[0]):
            continue
        cost = np.abs(mine_w[:, None] - canon[1][None, :]) * 100 + np.abs(mine_c[:, None, 0] - canon[0][None, :, 0])
        ri, ci = linear_sum_assignment(cost)
        mask = e.masks[v.name]
        shift = np.zeros_like(mine_c)
        for r, c in zip(ri, ci):
            shift[r] = canon[0][c] - mine_c[r]
        v.rgba[:, :, :3][mask] = rc.shift_clusters_lab(v.rgba[:, :, :3][mask], mine_c, None, shifts_lab=shift)
        refresh(rs, v)
        acts.append({"fix": "recolour", "view": v.name, "element": e.name, "pixels": int(mask.sum()),
                     "to": ["#%02x%02x%02x" % tuple(int(c) for c in lab_to_rgb(x)) for x in canon[0]]})
    return acts


def _canonical(pals):
    """Average matched palettes of the passing views, ordered by weight."""
    import numpy as np

    ref_c, ref_w = max(pals, key=lambda p: len(p[0]))
    acc_c, acc_w = [ref_c.copy()], [ref_w.copy()]
    for c, w in pals:
        if c is ref_c or not len(c):
            continue
        d = de2000(ref_c[:, None, :], c[None, :, :])
        idx = d.argmin(1)
        acc_c.append(c[idx])
        acc_w.append(w[idx])
    return np.mean(acc_c, axis=0), np.mean(acc_w, axis=0)


def fix_pairs(rs, findings, axis, only=None):
    """Mirror the passing side of a symmetric pair over the failing side in front or back views.

    The passing side is the one with fewer failing findings in the other checks. Ties stay for
    the owner.
    """
    import numpy as np

    acts = []
    by = {e.name: e for e in rs.elements}
    bad = _chosen(findings, only)
    done = set()
    for f in bad:
        if f["check"] != "pairs" or (f["view"], f["element"]) in done:
            continue
        done.add((f["view"], f["element"]))
        left, right = by[f["element"]], by[f["other"]]
        # The passing side is the one that agrees better with the other views: its rows
        # deviation and its share of the front/back mirror difference.
        score = {x.name: sum(abs(g["value"] or 0) for g in findings if g["element"] == x.name and g["view"] in (f["view"], "")
                             and (g["check"] == "rows" or (g["check"] == "mirror" and g["metric"] == "xor_area")))
                 + sum(abs(g["value"] or 0) for g in findings if g["element"] == x.name and g["check"] == "mirror")
                 for x in (left, right)}
        if abs(score[left.name] - score[right.name]) < 1e-6:
            continue
        good, worse = (left, right) if score[left.name] < score[right.name] else (right, left)
        v = rs.view(f["view"])
        a = axis[v.name]
        region = grow(worse.masks[v.name] | flip(good.masks[v.name], a), 2)
        cols = np.rint(2 * a - 1 - np.arange(v.rgba.shape[1])).astype(int)
        ok = (cols >= 0) & (cols < v.rgba.shape[1])
        mirrored = np.zeros_like(v.rgba)
        mirrored[:, ok] = v.rgba[:, cols[ok]]
        v.rgba[region] = mirrored[region]
        worse.masks[v.name] = flip(good.masks[v.name], a)
        for e in rs.elements:
            if e not in (good, worse) and v.name in e.masks:
                e.masks[v.name] = (e.masks[v.name] & ~region) | (flip(by[e.pair].masks[v.name] if e.pair in by and v.name in by[e.pair].masks else e.masks[v.name], a) & region)
        refresh(rs, v)
        acts.append({"fix": "mirror_pair", "view": v.name, "from": good.name, "to": worse.name, "pixels": int(region.sum())})
    return acts


def repair_jobs(rs, findings, folder, grow_px=12):
    """Masked repair requests for what the deterministic fixes cannot change."""
    import numpy as np
    from PIL import Image

    jobs = []
    by = {e.name: e for e in rs.elements}
    per = {}
    for f in failing(findings):
        if f["mask"] is None or f["check"] in ("framing",) or (f["check"] == "faults" and f["metric"] == "speck_px"):
            continue
        per.setdefault(f["view"], []).append(f)
    for view, fs in per.items():
        mask = np.zeros(fs[0]["mask"].shape, bool)
        for f in fs:
            mask |= f["mask"]
        mask = grow(mask, grow_px)
        path = Path(folder) / "repair" / f"{view}_mask.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask.astype(np.uint8) * 255).save(path)
        names = sorted({f["element"] for f in fs if f["element"] and not f["element"].startswith("landmark:")})
        words = "; ".join(f"{n}: {by[n].canonical}" for n in names if by[n].canonical)
        seams = any(f["metric"] == "seam" for f in fs)
        consistency = any(f["check"] != "faults" for f in fs)
        ask = ([f"{view} view. Match the other views exactly."] if consistency else [f"{view}."]) + \
              (["Blend away the straight seam lines; keep the drawing unchanged."] if seams else [])
        jobs.append({"view": view, "mask": str(path), "elements": names, "findings": len(fs),
                     "metrics": sorted({f["metric"] for f in fs}),
                     "prompt": " ".join(ask + ([words] if words else []))})
    return jobs


FIXABLE = (("framing", ("crown_dev", "sole_dev", "axis_dev")), ("faults", ("speck_px",)), ("palette", None), ("pairs", None))


def _fix_units(findings):
    """One unit per deterministic fix: a framing or speck fix per view, a recolour per element
    and view, a mirror per pair and view. Framing goes first since it moves every line."""
    units = []
    for check, metrics in FIXABLE:
        for f in failing(findings):
            if f["check"] != check or (metrics and f["metric"] not in metrics):
                continue
            key = (check, f["view"], "" if check in ("framing", "faults") else f["element"])
            if key not in units:
                units.append(key)
    return units


def _apply_unit(rs, unit, findings, facts, tol):
    check, view, element = unit

    def only(f):
        return f["check"] == check and f["view"] == view and (not element or f["element"] == element)

    if check == "framing":
        return fix_framing(rs, facts, findings, tol, only)
    if check == "faults":
        return fix_specks(rs, findings, only)
    if check == "palette":
        return fix_palette(rs, findings, palettes(rs), tol, only)
    return fix_pairs(rs, findings, facts["axis"], only)


def _snapshot(rs):
    return {v.name: v.rgba.copy() for v in rs.views}, [dict((k, m.copy()) for k, m in e.masks.items()) for e in rs.elements]


def _restore(rs, snap):
    images, masks = snap
    for e, m in zip(rs.elements, masks):
        e.masks = m
    for v in rs.views:
        v.rgba = images[v.name]
        refresh(rs, v)


def _key(f):
    return (f["check"], f["view"], f["element"], f["metric"])


def _keys(findings):
    return {_key(f) for f in failing(findings)}


def worsened(before, after):
    """Keys failing both before and after whose value moved by more than half the limit (or by
    more than 1 for a zero limit): a known failure made clearly worse."""
    old = {_key(f): f for f in before}
    out = set()
    for f in failing(after):
        g = old.get(_key(f))
        if g is None or g["ok"] or not isinstance(f["value"], (int, float)) or not isinstance(g["value"], (int, float)):
            continue
        limit = abs(f["limit"]) if isinstance(f["limit"], (int, float)) else 0
        if abs(f["value"]) > abs(g["value"]) and abs(f["value"] - g["value"]) > (0.5 * limit if limit else 1):
            out.add(_key(f))
    return out


def fix_pass(rs, findings, facts, tol, checks=CHECKS, accept=()):
    """Try each deterministic fix on its own and keep it only when measuring again shows fewer
    failures, no new one and no known failure made clearly worse. Returns (actions, findings, facts); rejected actions are listed
    with kept=false and the failures they would have added."""
    tol = tolerances(tol)
    acts = []
    for unit in _fix_units(findings):
        if unit not in _fix_units(findings):
            continue  # an earlier kept fix already cleared it
        snap = _snapshot(rs)
        done = _apply_unit(rs, unit, findings, facts, tol)
        if not done:
            continue
        after, after_facts = check_all(rs, tol, checks, accept)
        before_keys, after_keys = _keys(findings), _keys(after)
        added = sorted((after_keys - before_keys) | worsened(findings, after))
        if not added and len(after_keys) < len(before_keys):
            acts += [{**a, "kept": True} for a in done]
            findings, facts = after, after_facts
        else:
            _restore(rs, snap)
            acts += [{**a, "kept": False, "would_add": [list(k) for k in added[:8]],
                      "failing_before": len(before_keys), "failing_after": len(after_keys)} for a in done]
    return acts, findings, facts


# ---------------------------------------------------------------------------
# Writing passes and breakdown sheets
# ---------------------------------------------------------------------------

def highlight(rgba, masks, bg=(255, 255, 255)):
    """Dim the view and paint each mask red with an outline."""
    import numpy as np

    base = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3:4].astype(np.float32) / 255
    base = base * a + np.array(bg, np.float32) * (1 - a)
    out = base * 0.45 + 255 * 0.55
    any_mask = np.zeros(rgba.shape[:2], bool)
    for m in masks:
        if m is not None:
            any_mask |= m
    out[any_mask] = out[any_mask] * 0.35 + np.array([235, 30, 50]) * 0.65
    edge = grow(any_mask, 2) & ~any_mask
    out[edge] = (200, 0, 30)
    return out.clip(0, 255).astype(np.uint8)


def cutout(rgba, mask, bg):
    import numpy as np

    out = np.zeros_like(rgba)
    out[mask] = rgba[mask]
    out[mask, 3] = 255
    return out


def _save_mask(mask, path):
    from PIL import Image

    Image.fromarray(mask).convert("1").save(path, optimize=False)


def write_pass(rs, findings, facts, folder, actions=(), number=0):
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    distinct_entry_names((v.name for v in rs.views), "view")
    distinct_entry_names((e.name for e in rs.elements), "element")
    for sub in ("views", "masks", "elements", "highlights"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    for v in rs.views:
        Image.fromarray(v.rgba).save(folder / "views" / f"{v.name}.png", compress_level=1)
        bad = [f["mask"] for f in failing(findings) if f["view"] == v.name and f["mask"] is not None]
        Image.fromarray(highlight(v.rgba, bad)).save(folder / "highlights" / f"{v.name}.png", compress_level=1)
        for e in rs.elements:
            m = e.masks.get(v.name)
            if m is None:
                continue
            d = folder / "masks" / v.name
            d.mkdir(exist_ok=True)
            _save_mask(m, d / f"{e.name}.png")
            if m.any():
                d = folder / "elements" / v.name
                d.mkdir(exist_ok=True)
                Image.fromarray(cutout(v.rgba, m, v.bg)).save(d / f"{e.name}.png", compress_level=1)
    rows = []
    for f in findings:
        row = {k: x for k, x in f.items() if k != "mask"}
        if f["mask"] is not None and not f["ok"]:
            d = folder / "highlights" / f["check"]
            d.mkdir(exist_ok=True)
            name = f"{f['view'] or 'all'}__{f['element'] or 'figure'}__{f['metric']}.png".replace(":", "-").replace("/", "-")
            _save_mask(f["mask"], d / name)
            row["highlight"] = str((d / name).relative_to(folder))
        rows.append(row)
    report = {"pass": number, "ok": not failing(findings), "summary": summary(findings),
              "failing": len(failing(findings)), "actions": list(actions),
              "tolerances": facts.get("tolerances"), "height_px": facts.get("height"), "unmeasured": facts.get("unmeasured", []),
              "views": [{"name": v.name, "yaw": v.yaw, "image": f"views/{v.name}.png"} for v in rs.views],
              "elements": [e.name for e in rs.elements], "findings": rows}
    (folder / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def letters(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _caption(fs, names=False):
    bad = [f for f in fs if not f["ok"]]
    if not fs:
        return "", False
    if not bad:
        return f"pass ({len(fs)} measure{'' if len(fs) == 1 else 's'})", False
    parts = []
    for f in bad[:4]:
        val = f["value"]
        who = f"{f['element']} " if names and f["element"] else ""
        parts.append(f"FAIL {who}{f['check']} {f['metric']} {val if val is not None else ''}"
                     f"{' (accepted)' if f.get('accepted') else ''} > {f['limit']}")
    if len(bad) > 4:
        parts.append(f"+{len(bad) - 4} more")
    return "\n".join(parts), not all(f.get("accepted") for f in bad)


LOCATOR_W = 240      # width of the full-figure locator strip beside each element crop
MIN_SHORT = 512      # a zoomed crop is at least this many px on its short side
MARGIN = 0.25        # margin around the element's mask bounds, each side
MAX_ASPECT = 2.3     # crops are widened until they are no longer and thinner than this
SHEET_ELEMENTS = 4   # element rows pairs per element sheet; more elements split into more sheets
MIN_CELL = 768
MAX_CELL = 2048     # ./art sheet's largest cell height; taller images are shown scaled


def sheet_inset():
    import sheet

    return sheet.INSET


def crop_window(mask, size):
    """Window (x, y, w, h) around the mask bounds plus a margin, in a (width, height) image.

    The short side grows so the window is at most MAX_ASPECT times longer than wide, so zooming
    to MIN_SHORT never makes it taller than the sheet cells. Kept inside the image.
    """
    box = extent(mask)
    if box is None:
        return None
    r0, r1, c0, c1 = box
    iw, ih = size
    w, h = (c1 - c0 + 1) * (1 + 2 * MARGIN), (r1 - r0 + 1) * (1 + 2 * MARGIN)
    w, h = max(w, 16), max(h, 16)
    w, h = max(w, max(w, h) / MAX_ASPECT), max(h, max(w, h) / MAX_ASPECT)
    w, h = min(int(round(w)), iw), min(int(round(h)), ih)
    x = min(max(int(round((c0 + c1 + 1) / 2 - w / 2)), 0), iw - w)
    y = min(max(int(round((r0 + r1 + 1) / 2 - h / 2)), 0), ih - h)
    return x, y, w, h


def zoom_for(w, h):
    return max(1.0, MIN_SHORT / min(w, h))


def _flat(img):
    from PIL import Image

    img = img.convert("RGBA")
    page = Image.new("RGBA", img.size, (255, 255, 255, 255))
    page.alpha_composite(img)
    return page.convert("RGB")


def zoom_crop(image, window, locator, scale=1.0):
    """Crop `window` (in the reference frame) out of an RGB(A) image, zoom it, and add the locator strip.

    `scale` maps the reference frame to this image when it has another size. The locator is the whole
    reference view with the window drawn on it, on a strip right of the crop.
    """
    from PIL import Image, ImageDraw

    x, y, w, h = window
    z = zoom_for(w, h)
    box = tuple(round(v * scale) for v in (x, y, x + w, y + h))
    crop = _flat(image).crop(box)
    crop = crop.resize((max(1, round(w * z)), max(1, round(h * z))), Image.LANCZOS)
    out = Image.new("RGB", (crop.width + LOCATOR_W, crop.height), (255, 255, 255))
    out.paste(crop, (0, 0))
    thumb = locator.copy()
    k = min((LOCATOR_W - 16) / thumb.width, (crop.height - 16) / thumb.height)
    thumb = thumb.resize((max(1, round(thumb.width * k)), max(1, round(thumb.height * k))), Image.LANCZOS)
    draw = ImageDraw.Draw(thumb)
    draw.rectangle([round(x * k), round(y * k), round((x + w) * k) - 1, round((y + h) * k) - 1], outline=(208, 24, 48), width=5)
    ox = crop.width + (LOCATOR_W - thumb.width) // 2
    out.paste(thumb, (ox, 8))
    ImageDraw.Draw(out).line([(crop.width, 0), (crop.width, crop.height)], fill=(176, 182, 192), width=2)
    return out, z


def breakdown_layouts(rs, report, folder, title=""):
    """Sheet layouts of one pass: an overview at native size, then element sheets.

    The overview ("breakdown") holds the full reference and the check highlights, every view at its
    native size. Elements go on sheets of at most SHEET_ELEMENTS elements of one type: each element
    has an "alone" and a "removed" row, both zoomed to the same crop window around the element's mask
    (see crop_window), with a locator strip showing where the window sits in the figure. Columns are
    views, captions carry the check results, failing cells get a red border.

    Returns [(sheet name, layout)] and the cell of every failing finding, with its sheet name.
    """
    import numpy as np
    from PIL import Image

    folder = Path(folder)
    findings = report["findings"]
    cols = [v.name for v in rs.views]
    full_w, full_h = rs.size
    name = title or f"Reference breakdown, pass {report['pass']}"
    subtitle = f"{report['failing']} failing measures; " + ", ".join(
        f"{k} {v['failing']}/{v['measured']}" for k, v in report["summary"].items())

    def at(view, element=None, figure_only=False):
        return [f for f in findings if f["view"] == view and (
            (figure_only and not f["element"]) or (element is not None and f["element"] == element))]

    def cell(image, fs, empty="", names=False, note=""):
        text, red = _caption(fs, names)
        c = {"image": image, "caption": "\n".join(x for x in (note, text) if x)}
        if empty:
            c["empty"] = empty
        if red:
            c["border"] = "#d01830"
        return c

    base = {"base": str(folder.resolve()), "columns": cols, "coordinates": True, "min_cell_width": 260,
            "label_width": 300, "subtitle": subtitle}
    layouts, where, place = [], [], {}
    overview = [
        {"label": "Full reference", "cells": [cell(f"views/{n}.png", at(n, figure_only=True)) for n in cols]},
        {"label": "Check highlights\n(red = failing)",
         "cells": [cell(f"highlights/{n}.png", [f for f in findings if f["view"] == n], names=True) for n in cols]}]
    layouts.append(("breakdown", dict(base, title=name, rows=overview, cell_height=min(MAX_CELL, max(MIN_CELL, full_h)),
                                      max_cell_width=min(4096, max(1280, full_w + 40)), show_size=True)))
    why_empty = {(d["view"], d["element"]): f"inventory mask is the same as {d['host']}" for d in getattr(rs, "shared", [])}
    why_empty |= {(d["view"], d["element"]): d["why"] for d in getattr(rs, "dropped", [])}
    views = {v.name: v for v in rs.views}
    locator = {n: _flat(Image.fromarray(v.rgba)) for n, v in views.items()}
    types = {}
    for e in rs.elements:
        types.setdefault(e.type or "other", []).append(e)
    for kind, group in types.items():
        chunks = [group[i:i + SHEET_ELEMENTS] for i in range(0, len(group), SHEET_ELEMENTS)]
        for n, chunk in enumerate(chunks):
            slug = f"{kind}-{n + 1}" if len(chunks) > 1 else kind
            slug = re.sub(r"[^A-Za-z0-9_-]+", "-", slug)
            rows, tall = [], MIN_CELL
            for e in chunk:
                line, gone = [], []
                for v in cols:
                    fs = at(v, e.name)
                    mask = e.masks.get(v)
                    win = crop_window(mask, rs.size) if mask is not None and mask.any() else None
                    alone = folder / "elements" / v / f"{e.name}.png"
                    if win is None or not alone.is_file():
                        line.append(cell("", fs, why_empty.get((v, e.name), "no mask in this view")))
                        gone.append({"empty": "removal image not built yet" if win is not None else "no mask in this view"})
                        continue
                    (folder / "crops" / v).mkdir(parents=True, exist_ok=True)
                    with Image.open(alone) as img:
                        crop, z = zoom_crop(img, win, locator[v])
                    tall = max(tall, crop.height)
                    path = f"crops/{v}/{e.name}__alone.png"
                    crop.save(folder / path, compress_level=1)
                    note = f"crop {win[2]}x{win[3]} at {win[0]},{win[1]} of {full_w}x{full_h}, zoom {z:.1f}x"
                    line.append(cell(path, fs, note=note))
                    rem = e.removed.get(v)
                    if rem and Path(rem).is_file():
                        with Image.open(rem) as img:
                            crop, _ = zoom_crop(img, win, locator[v], img.width / full_w)
                        path = f"crops/{v}/{e.name}__removed.png"
                        crop.save(folder / path, compress_level=1)
                        gone.append({"image": path, "caption": note + "\nsame window as the row above"})
                    else:
                        gone.append({"empty": "removal image not built yet"})
                place[e.name] = (f"breakdown-{slug}", len(rows))
                rows.append({"label": f"{e.name}\nalone", "cells": line})
                rows.append({"label": f"{e.name}\nremoved", "cells": gone})
            layouts.append((f"breakdown-{slug}", dict(
                base, title=f"{name}: {kind}" + (f" {n + 1} of {len(chunks)}" if len(chunks) > 1 else ""), rows=rows,
                cell_height=min(MAX_CELL, int(tall) + 2 * sheet_inset()), max_cell_width=1700, show_size=True)))
    for f in findings:
        if f["ok"]:
            continue
        if f["element"] in place:
            sheet_name, r = place[f["element"]]
        elif not f["element"] or f["element"].startswith("landmark:"):
            sheet_name, r = "breakdown", 0
        else:
            sheet_name, r = "breakdown", 1
        c = cols.index(f["view"]) if f["view"] in cols else 0
        where.append({"sheet": sheet_name, "cell": f"{letters(c)}{r + 1}", "check": f["check"], "view": f["view"],
                      "element": f["element"], "metric": f["metric"], "value": f["value"], "limit": f["limit"],
                      "accepted": bool(f.get("accepted"))})
    return layouts, where


def run(rs, out, tol=None, passes=0, checks=CHECKS, accept=(), title="", sheets=True):
    """Check, then fix in up to `passes` passes, writing pass-0, pass-1 ... under out.

    Each pass folder holds its views, masks, element cutouts, highlights, report.json,
    failing.json (findings with their sheet and cell) and, per sheet, a layout (an ./art sheet
    layout) and, with sheets, its PNG with the cell map: breakdown.png (full views and highlights at
    native size) plus breakdown-<type>[-n].png (zoomed element crops), see breakdown_layouts.
    """
    global SHEETS
    SHEETS = sheets
    out = Path(out)
    for old in out.glob("pass-*"):
        if (old / "report.json").is_file():  # only folders this function wrote
            shutil.rmtree(old)
    history = []
    findings, facts = check_all(rs, tol, checks, accept)
    report = write_pass(rs, findings, facts, out / "pass-0", number=0)
    history.append(_finish(rs, report, out / "pass-0", title))
    for n in range(1, passes + 1):
        if report["ok"]:
            break
        acts, findings, facts = fix_pass(rs, findings, facts, tol, checks, accept)
        if not any(a["kept"] for a in acts):
            history[-1]["rejected"] = acts
            break
        report = write_pass(rs, findings, facts, out / f"pass-{n}", acts, n)
        history.append(_finish(rs, report, out / f"pass-{n}", title))
    folder = out / f"pass-{history[-1]['pass']}"
    history[-1]["repairs"] = repair_jobs(rs, findings, folder) if failing(findings) else []
    result = {"ok": report["ok"], "passes": history, "final": str(folder), "failing": report["failing"]}
    (out / "refcheck.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    return result


SHEETS = True


def _finish(rs, report, folder, title):
    layouts, where = breakdown_layouts(rs, report, folder, title)
    sheets, notes = [], []
    for name, layout in layouts:
        (folder / f"{name}-layout.json").write_text(json.dumps(layout, indent=1, ensure_ascii=False) + "\n")
        sheets.append(str(folder / f"{name}-layout.json"))
        if SHEETS:
            import sheet

            notes += sheet.build(layout, folder / f"{name}.png", folder)["warnings"]
    (folder / "failing.json").write_text(json.dumps(where, indent=1, ensure_ascii=False) + "\n")
    return {"pass": report["pass"], "ok": report["ok"], "failing": report["failing"], "summary": report["summary"],
            "actions": report["actions"], "sheet": sheets[0], "sheets": sheets, "cells": where,
            **({"warnings": list(dict.fromkeys(notes))} if notes else {})}
