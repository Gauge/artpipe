"""Humanoid multi-view character inventory adapter over the generic `segment` building block.

All generic segmentation, SAM 3 / VLM+SAM 2 / SAM 2 execution, phrase matching, foreground flood-fill,
over/under separation, containment layer refinement, and GPU broker leasing live in `segment.py`.
This module keeps only humanoid inventory typing (`TYPE_RANK`, `infer_type`, `base_layer`, `VIEW_WORDS`)
and backward-compatible thin entry points (`run_sam3_batch`, `mask_inventory_views`).
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import sys

# Load the block by path: a bare `import segment` can resolve to another segment.py earlier on sys.path.
_SEG_PATH = Path(__file__).resolve().with_name("segment.py")
_loaded = sys.modules.get("segment")
if _loaded is not None and Path(getattr(_loaded, "__file__", "") or "").resolve() == _SEG_PATH:
    segment = _loaded
elif "_artpipe_core_segment" in sys.modules:
    segment = sys.modules["_artpipe_core_segment"]
else:
    _spec = importlib.util.spec_from_file_location("_artpipe_core_segment", _SEG_PATH)
    segment = importlib.util.module_from_spec(_spec)
    sys.modules["_artpipe_core_segment"] = segment
    _spec.loader.exec_module(segment)

BACKENDS = ("sam3", "vlmsam", "grounded_sam2", "florence2_sam2")
INVENTORY_BACKENDS = ("inventory", *BACKENDS)
DEFAULT_BACKEND = "sam3"
DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_THRESHOLD = 0.15
DEFAULT_PRIORITY = 1
SAM3_VRAM_MIB = segment.SAM3_VRAM_MIB

VIEW_WORDS = {
    0: "front",
    45: "front three-quarter (turned toward the viewer's right, showing the character's left side)",
    90: "side, showing the character's left side",
    135: "back three-quarter",
    180: "back",
    225: "back three-quarter (showing the character's right side)",
    270: "side, showing the character's right side",
    315: "front three-quarter (turned toward the viewer's left, showing the character's right side)",
}

TYPE_RANK = {"body": 0, "face": 1, "footwear": 2, "garment": 3, "hair": 5, "accessory": 6, "prop": 7}
STRATUM_OFFSET = {"back": -1, "front": 1}

# Re-export generic helpers from `segment.py` for existing callers.
clean_description = segment.clean_description
candidate_phrases = segment.candidate_phrases
figure_mask = segment.figure_mask
geo_side = segment.geo_side
separate_over_under = segment.separate_over_under
refine_layers_by_containment = segment.refine_layers_by_containment
find_sam3_weights = segment.find_sam3_weights
find_sam3_code = segment.find_sam3_code
comfy_python = segment.ml_python
_install_sam3_shims = segment.install_sam3_shims
_make_room = segment.make_gpu_room
leased_segment = segment.leased_segment


def select_instances(
    candidate_outputs: list,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    side: str = "center",
    fg=None,
    yaw: float = 0.0,
    singular: bool = False,
):
    return segment.select_instances(
        candidate_outputs,
        threshold=threshold,
        min_threshold=min_threshold,
        side=side,
        fg=fg,
        yaw=yaw,
        singular=singular,
        return_soft=False,
    )


def infer_type(name: str, declared: str | None = None) -> str:
    """Return explicit caller `declared` type (lowercase), or 'element' when unset. Never guesses from English words."""
    low_decl = (declared or "").strip().lower()
    return low_decl or "element"


def base_layer(element_id: str, element_type: str, description: str = "", *, stratum: str | None = None, rank: int | None = None) -> int:
    """Draw-order layer from explicit `rank`, or `TYPE_RANK[type] * 10 + STRATUM_OFFSET[stratum]`."""
    if rank is not None:
        return int(rank)
    typ = infer_type(description or element_id, element_type)
    base = TYPE_RANK.get(typ, 4) * 10
    return base + STRATUM_OFFSET.get(str(stratum or "").strip().lower(), 0)


def _prepare_legacy_batch(batch: list[dict]) -> list[dict]:
    prepared = []
    for entry in batch:
        els = []
        for el in entry.get("elements") or []:
            eid = el["id"]
            desc = el.get("desc") or el.get("name") or eid
            typ = infer_type(desc, el.get("type"))
            sing = bool(el["singular"]) if "singular" in el else False
            els.append({**el, "id": eid, "desc": desc, "type": typ, "singular": sing})
        prepared.append({**entry, "elements": els})
    return prepared


def segment_elements_with_predictor(
    batch: list[dict],
    *,
    predictor,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    carve_overlaps: bool = False,
) -> list[dict]:
    return segment.segment_batch(
        _prepare_legacy_batch(batch),
        engine="sam3",
        threshold=threshold,
        min_threshold=min_threshold,
        legacy_format=True,
        carve_overlaps=carve_overlaps,
        predictor=predictor,
    )


def run_sam3_batch(
    batch: list[dict],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    device: str = "auto",
    priority: int = DEFAULT_PRIORITY,
    weights: str | Path | None = None,
    code_dir: str | Path | None = None,
    carve_overlaps: bool = False,
    predictor=None,
) -> list[dict]:
    """Segment `batch` through the unified `segment` block using engine `sam3`."""
    wpath = str(find_sam3_weights(weights)) if predictor is None else None
    cdir = str(find_sam3_code(code_dir)) if predictor is None else None
    return segment.segment_batch(
        _prepare_legacy_batch(batch),
        engine="sam3",
        threshold=threshold,
        min_threshold=min_threshold,
        device=device,
        priority=priority,
        sam3_weights=wpath,
        sam3_code=cdir,
        legacy_format=True,
        carve_overlaps=carve_overlaps,
        predictor=predictor,
    )


def mask_inventory_views(
    doc: dict,
    base_dir: Path,
    out_dir: Path,
    *,
    backend: str = DEFAULT_BACKEND,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    device: str = "auto",
    priority: int = DEFAULT_PRIORITY,
    weights: str | Path | None = None,
    code_dir: str | Path | None = None,
    resolve=None,
    predictor=None,
) -> dict[str, dict[str, Path]]:
    """Generate per-view masks `{view_id: {element_id: mask_path}}` through `segment`."""
    if backend not in BACKENDS:
        raise ValueError(f"masks backend must be one of {list(BACKENDS)}, got {backend!r}")

    def _res(raw):
        if raw is None:
            return None
        if resolve is not None and str(raw).startswith("@"):
            return Path(resolve(raw))
        p = Path(raw)
        if p.is_absolute():
            return p
        for root in (base_dir, *base_dir.parents):
            if (root / p).exists():
                return root / p
        return base_dir / p

    views = []
    for spec in doc.get("views") or []:
        vid = spec.get("id") or spec.get("name")
        img = _res(spec.get("image"))
        yaw = float(spec.get("yaw", 0.0))
        views.append({"id": vid, "image": str(img), "yaw": yaw})

    elements = doc.get("elements") or []
    seg_dir = out_dir / "segment"
    seg_dir.mkdir(parents=True, exist_ok=True)

    batch = []
    for v in views:
        els = []
        levels = {e["layer"] for e in elements if type(e.get("layer")) is int}
        for raw in elements:
            eid = raw.get("id") or raw.get("element") or raw.get("name")
            vmap = raw.get("views") or {}
            vrec = vmap.get(v["id"])
            if isinstance(vrec, dict) and vrec.get("visible") is False:
                continue
            if isinstance(vrec, str) and vrec.lower().startswith(("absent", "hidden")):
                continue
            yaws = raw.get("visible_yaws")
            if yaws is not None and not any(abs(((v["yaw"] - a + 180) % 360) - 180) <= 22.5 for a in yaws):
                continue
            desc = raw.get("canonical") or raw.get("name") or eid
            if isinstance(vrec, dict) and vrec.get("shows") and not str(vrec["shows"]).lower().startswith("same"):
                desc = vrec["shows"]
            elif isinstance(vrec, str) and vrec and not vrec.lower().startswith("same"):
                desc = vrec
            level = raw.get("layer")
            item = {
                "id": eid,
                "type": raw.get("type", ""),
                "side": raw.get("side", "center"),
                "desc": desc,
                "stratum": raw.get("stratum") or ("front" if len(levels) > 1 and level == max(levels)
                                                  else "back" if len(levels) > 1 and level == min(levels) else "none"),
            }
            for opt in ("part", "parent", "singular", "rank"):
                if raw.get(opt) is not None:
                    item[opt] = raw[opt]
            els.append(item)
        batch.append({
            "image": v["image"],
            "view": VIEW_WORDS.get(int(v["yaw"]) % 360, str(int(v["yaw"]))),
            "yaw": v["yaw"],
            "out": str(seg_dir),
            "stem": v["id"],
            "elements": els,
        })

    segment.segment_batch(
        _prepare_legacy_batch(batch),
        engine=backend,
        threshold=threshold,
        min_threshold=min_threshold,
        device=device,
        priority=priority,
        sam3_weights=str(find_sam3_weights(weights)) if (backend == "sam3" and predictor is None) else None,
        sam3_code=str(find_sam3_code(code_dir)) if (backend == "sam3" and predictor is None) else None,
        sam2_variant="small" if backend == "vlmsam" else "large",
        legacy_format=True,
        carve_overlaps=(backend == "vlmsam"),
        predictor=predictor,
    )

    mapped: dict[str, dict[str, Path]] = {}
    for v in views:
        inv_file = seg_dir / f"{v['id']}_inventory.json"
        if not inv_file.is_file():
            continue
        vdoc = json.loads(inv_file.read_text())
        vmap: dict[str, Path] = {}
        for el in vdoc.get("elements") or []:
            ename = str(el.get("name") or "").split(" (")[0].strip()
            mrel = el.get("mask")
            if ename and mrel and (seg_dir / mrel).is_file():
                vmap[ename] = seg_dir / mrel
                vmap[ename.lower()] = seg_dir / mrel
        mapped[v["id"]] = vmap
    return mapped
