"""Unified 2D part and region segmentation building block (block 4: `segment`).

Finds named parts or regions (from caller-supplied text prompts or vocabulary), geometric prompts
(boxes, positive/negative points, or combined text + geometry), uncovered foreground regions, and
frame-tracked part masks. Returns one soft or hard mask per part, per-part calibrated confidence,
and inferred or explicit back-to-front 2D layer order.

Safety & generality invariants:
- Stdlib-only at import time so CLI discovery and `./art check` need no ML packages.
- All weight loads run inside isolated `python -I` workers using `.safetensors` files only
  (pickle `.pt`/`.pth`/`.bin`/`.ckpt` checkpoints are rejected outright).
- Zero character-specific or style-specific vocabulary in this module; callers supply their own
  part names or vocabulary.
"""

from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types


def _runtime_home() -> Path:
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from paths import runtime_home
    return Path(runtime_home)


ENGINES = (
    "sam3",
    "grounded_sam2",
    "florence2_sam2",
    "florence2",
    "vlmsam",
    "clipseg",
    "sam2",
)
DEFAULT_ENGINE = "sam3"
DEFAULT_THRESHOLD = 0.45
DEFAULT_MIN_THRESHOLD = 0.15
DEFAULT_MASK_THRESHOLD = 0.5
DEFAULT_PRIORITY = 1

# Declared SAM 3 need, from measurement. Peak torch allocation of the worker: 4757 MiB on
# an 8 GB card and 4796 MiB on a 16 GB card over the 976-item segment bench (39 MiB apart), 4253 MiB
# for six 832x1216 views with twelve prompts each. The process also holds a CUDA context of about 450 MiB
# (nvidia-smi 4987 MiB against 4253 allocated plus 314 for ComfyUI). The margin covers that context, the
# 543 MiB spread seen between workloads and about 200 MiB spare; the old 8500 came from a pre-`segment`
# implementation that no longer reproduces. An out-of-memory error still frees the server and retries once.
SAM3_PEAK_MIB = 4800
SAM3_MARGIN_MIB = 1200
SAM3_VRAM_MIB = SAM3_PEAK_MIB + SAM3_MARGIN_MIB
SAM3_RAM_MIB = 6144   # what a plan says: lease_ram's figure for a usual search; the lease itself goes by picture size and names

_SEGMENT_ENGINES = json.loads(
    Path(__file__).with_name("capabilities").joinpath("segment", "manifest.json").read_text(encoding="utf-8")
)["engines"]

# Machine-readable engine capability table (N = native, E = emulated, U = unsupported).
ENGINE_CAPABILITIES: dict[str, dict] = {
    "sam3": {
        "text": "native",
        "box": "native",
        "points": "native",
        "text_and_geometry": "native",
        "soft_mask": "native",
        "tracking": "emulated",
        "tracking_method": "sam3 frame-0 grounding into sam2.1 video memory",
        "vram_mib": SAM3_VRAM_MIB,
        "license": "SAM License (commercial allowed with trade-control and notice terms)",
        "commercial": "conditional",
    },
    "grounded_sam2": {
        "text": "native",
        "box": "native",
        "points": "native",
        "text_and_geometry": "native",
        "soft_mask": "native",
        "tracking": "emulated",
        "tracking_method": "grounding-dino frame-0 boxes into sam2.1 video memory",
        "vram_mib": _SEGMENT_ENGINES["grounded_sam2"]["vram_mib"],
        "license": "Apache-2.0 (MM-Grounding-DINO / GroundingDINO + SAM 2.1)",
        "commercial": "yes",
    },
    "florence2_sam2": {
        "text": "native",
        "box": "native",
        "points": "native",
        "text_and_geometry": "native",
        "soft_mask": "native",
        "tracking": "emulated",
        "tracking_method": "florence-2 frame-0 boxes into sam2.1 video memory",
        "vram_mib": _SEGMENT_ENGINES["florence2_sam2"]["vram_mib"],
        "license": "MIT (Florence-2-large-ft) + Apache-2.0 (SAM 2.1)",
        "commercial": "yes",
    },
    "florence2": {
        "text": "native",
        "box": "unsupported",
        "points": "unsupported",
        "text_and_geometry": "unsupported",
        "soft_mask": "emulated",
        "soft_mask_method": "8x supersampled anti-aliased polygon rasterisation",
        "tracking": "unsupported",
        "vram_mib": _SEGMENT_ENGINES["florence2"]["vram_mib"],
        "license": "MIT (Florence-2-large-ft)",
        "commercial": "yes",
    },
    "vlmsam": {
        "text": "native",
        "box": "native",
        "points": "native",
        "text_and_geometry": "native",
        "soft_mask": "native",
        "tracking": "emulated",
        "tracking_method": "qwen3-vl-4b frame-0 grounding into sam2.1 video memory",
        "vram_mib": _SEGMENT_ENGINES["vlmsam"]["vram_mib"],
        "license": "Apache-2.0 (Qwen3-VL-4B-Instruct + SAM 2.1)",
        "commercial": "yes",
    },
    "clipseg": {
        "text": "native",
        "box": "emulated",
        "box_method": "crop/window gating on dense CLIPSeg probability map",
        "points": "unsupported",
        "text_and_geometry": "emulated",
        "soft_mask": "native",
        "tracking": "unsupported",
        "vram_mib": _SEGMENT_ENGINES["clipseg"]["vram_mib"],
        "license": "Apache-2.0 (CLIPSeg RD64 Refined)",
        "commercial": "yes",
    },
    "sam2": {
        "text": "unsupported",
        "box": "native",
        "points": "native",
        "text_and_geometry": "unsupported",
        "soft_mask": "native",
        "tracking": "native",
        "vram_mib": _SEGMENT_ENGINES["sam2"]["vram_mib"],
        "license": "Apache-2.0 (SAM 2.1 Hiera Tiny / Small / Large)",
        "commercial": "yes",
    },
}

MASK_MODES = ("hard", "soft")
OVERLAP_MODES = ("over_under", "disjoint", "allow")
FOREGROUND_MODES = ("auto", "alpha", "flat", "none")
SAM2_VARIANTS = ("large", "small", "tiny")
DINO_VARIANTS = ("mm_large", "base")

STRATA = ("front", "back", "none")


def _stratum_of(spec: dict) -> str:
    return str(spec.get("stratum") or "").strip().lower()


# ---------------------------------------------------------------------------
# 1. Planning validation & normalized part / capability reporting
# ---------------------------------------------------------------------------

def _alternatives_for(capability_key: str) -> list[dict]:
    out = []
    for eng, caps in ENGINE_CAPABILITIES.items():
        sup = caps.get(capability_key)
        if sup in ("native", "emulated"):
            out.append({"engine": eng, "support": sup, "license": caps["license"]})
    return out


def check_engine_support(
    engine: str,
    parts: list[dict],
    *,
    has_vocabulary: bool = False,
    tracking: bool = False,
    mask_mode: str = "hard",
) -> dict:
    """Verify engine capability support at plan time before any GPU work.

    Returns `{"ok": True, "applied": {...}}` or `{"ok": False, "unsupported": ..., "facts": ..., "alternatives": [...]}`.
    """
    if engine not in ENGINE_CAPABILITIES:
        raise ValueError(f"unknown segment engine {engine!r}; choose from {list(ENGINES)}")
    caps = ENGINE_CAPABILITIES[engine]
    applied: dict[str, dict] = {}

    if tracking:
        sup = caps["tracking"]
        if sup == "unsupported":
            return {
                "ok": False,
                "unsupported": {"engine": engine, "field": "tracking"},
                "facts": f"engine {engine!r} does not support multi-frame tracking",
                "alternatives": _alternatives_for("tracking"),
            }
        applied["tracking"] = {"support": sup, **({"method": caps["tracking_method"]} if "tracking_method" in caps else {})}

    if engine != "sam3" and any(p.get("within") for p in parts):
        return {"ok": False, "unsupported": {"engine": engine, "field": "within"},
                "facts": f"engine {engine!r} does not look in a part of the picture alone",
                "alternatives": [{"engine": "sam3", "support": "native", "license": ENGINE_CAPABILITIES["sam3"]["license"]}]}

    need_text = bool(has_vocabulary)
    need_box = False
    need_points = False
    need_combo = False
    for p in parts:
        if p.get("mask") is not None:
            continue
        has_t = bool(p.get("phrases"))
        has_b = p.get("box") is not None or bool(p.get("negative_boxes"))
        has_pt = bool(p.get("points")) or bool(p.get("negative_points"))
        if has_t and (has_b or has_pt):
            need_combo = True
        if has_t and not (has_b or has_pt):
            need_text = True
        if has_b and not has_t:
            need_box = True
        if has_pt:
            need_points = True

    checks = [
        ("text", need_text, "text prompts or vocabulary"),
        ("points", need_points, "point prompts"),
        ("box", need_box and not need_points, "box prompts without text"),
        ("text_and_geometry", need_combo and caps["text_and_geometry"] == "unsupported" and caps["box"] == "unsupported",
         "combined text and geometric prompts"),
    ]
    for cap_key, active, label in checks:
        if not active:
            continue
        sup = caps[cap_key]
        if sup == "unsupported":
            return {
                "ok": False,
                "unsupported": {"engine": engine, "field": cap_key},
                "facts": f"engine {engine!r} does not support {label}",
                "alternatives": _alternatives_for(cap_key),
            }
        rec = {"support": sup}
        if f"{cap_key}_method" in caps:
            rec["method"] = caps[f"{cap_key}_method"]
        applied[cap_key] = rec

    if mask_mode == "soft":
        sup = caps["soft_mask"]
        rec = {"support": sup}
        if "soft_mask_method" in caps:
            rec["method"] = caps["soft_mask_method"]
        applied["soft_mask"] = rec
    else:
        applied["hard_mask"] = {"support": "native"}

    return {"ok": True, "engine": engine, "license": caps["license"], "commercial": caps["commercial"], "applied": applied}


def clean_description(desc: str) -> str:
    """Strip parenthetical audit annotations from a caller part description."""
    s = re.sub(r"\([^)]*\)|~y\d+", "", re.sub(r"^[A-Z][A-Z ]+\b:?\s*", "", str(desc or "")))
    return re.sub(r"\s+", " ", s).strip(" ;,.")


def read_boxes(answer: str) -> list[dict]:
    """Rows of a vision model's JSON answer. Each row is read alone: one bad bracket or a cut end costs only that value."""
    rows = []
    for raw in re.findall(r"\{[^{}]*(?:\}|$)", answer):
        try:
            rows.append(json.loads(raw))
            continue
        except json.JSONDecodeError:
            pass
        name = re.search(r'"name"\s*:\s*"([^"]*)"', raw)
        row = {"name": name[1]} if name else {}
        for key, count in (("bbox_2d", 4), ("point_2d", 2)):
            m = re.search(rf'"{key}"\s*:\s*\[([-\d.,\s]*)[\])}}]', raw)
            numbers = re.findall(r"-?\d+(?:\.\d+)?", m[1]) if m else []
            if len(numbers) == count:
                row[key] = [float(v) for v in numbers]
        rows.append(row)
    return rows


def is_singular_phrase(desc: str = "", part_id: str = "", side: str = "center", *, singular: bool | None = None) -> bool:
    """Return explicit caller `singular` flag (default False = multi-instance; never guessed from English grammar)."""
    return bool(singular) if singular is not None else False


def candidate_phrases(desc: str, part_id: str = "") -> list[str]:
    """Ordered short text phrases from a caller part description (most specific first)."""
    s = clean_description(desc)
    cands: list[str] = []
    if s:
        cands.append(s)
        no_art = re.sub(r"^(?:a|an|the|two|three|four|one|\d+|pair\s+of)\s+", "", s, flags=re.I).strip()
        if no_art and no_art not in cands:
            cands.append(no_art)
        before_comma = no_art.split(",", 1)[0].strip(" ;.")
        if before_comma and before_comma not in cands:
            cands.append(before_comma)
        for base_str in (before_comma, no_art):
            head = re.split(
                r"\s+(?:that|which|split\s+open|worn\s+over|covering|below|with|at\s+the\s+\w+\s+of|at\s+the|at\s+|over\s+the|around\s+the|along\s+the|on\s+the|on\s+|in\s+the|in\s+front\s+of|near\s+the|behind\s+the|under\s+the|under\s+|beneath\s+the)\b",
                base_str,
                maxsplit=1,
                flags=re.I,
            )[0].strip(" ,;.")
            if head and head not in cands:
                cands.append(head)
            dehyph = head.replace("-", " ")
            if dehyph and dehyph not in cands:
                cands.append(dehyph)
    if part_id:
        clean_id = re.sub(r"(?:^|[_-])(?:left|right|front|back|center)(?:$|[_-])", " ", str(part_id), flags=re.I)
        clean_id = re.sub(r"\s+", " ", clean_id.replace("_", " ").replace("-", " ")).strip()
        if clean_id and len(clean_id.split()) <= 4 and clean_id.lower() not in {c.lower() for c in cands}:
            cands.append(clean_id)
    return cands


def _valid_box(b) -> list[float]:
    if (
        not isinstance(b, (list, tuple))
        or len(b) != 4
        or any(type(x) not in (int, float) or isinstance(x, bool) or not math.isfinite(x) for x in b)
    ):
        raise ValueError(f"box must be [x0, y0, x1, y1] numbers, got {b!r}")
    x0, y0, x1, y1 = (float(v) for v in b)
    if not (0.0 <= x0 < x1 and 0.0 <= y0 < y1):
        raise ValueError(f"box requires 0 <= x0 < x1 and 0 <= y0 < y1, got {b!r}")
    return [x0, y0, x1, y1]


def _valid_points(pts, label: str = "points") -> list[list[float]]:
    if not isinstance(pts, (list, tuple)) or not pts:
        raise ValueError(f"{label} must be a non-empty list of [x, y] pairs")
    out = []
    for pt in pts:
        if (
            not isinstance(pt, (list, tuple))
            or len(pt) != 2
            or any(type(x) not in (int, float) or isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in pt)
        ):
            raise ValueError(f"{label} entry must be [x, y] non-negative numbers, got {pt!r}")
        out.append([float(pt[0]), float(pt[1])])
    return out


# What a part made of several named things may say itself. Everything about finding belongs on the thing.
_JOINED_KEYS = ("layer", "stratum", "part", "parent")
JOINED_STILL = "`things` and `without` join outlines on a still image. For frames track each thing as its own part."


def _thing_specs(pid: str, spec: dict) -> list[tuple[str, dict, dict]]:
    """[(id, spec, membership)] for each thing of a part that joins several named `things` and leaves others out (`without`)."""
    if extra := sorted(set(spec) - {"things", "without", "within", *_JOINED_KEYS}):
        raise ValueError(f"part {pid!r} joins several things, so put {', '.join(extra)} on one of its things, "
                         'such as {"prompt": "anchor", "box": [240, 910, 405, 1125]}')
    if not spec.get("things"):
        raise ValueError(f"part {pid!r} needs `things`: a list of everything that belongs to it")
    within = _valid_box(spec["within"]) if spec.get("within") is not None else None
    own = {k: spec[k] for k in _JOINED_KEYS if spec.get(k) is not None}
    if type(own.get("layer", 0)) is not int:
        raise ValueError(f"part {pid!r} layer must be an integer, got {own['layer']!r}")
    out, said = [], set()
    for role in ("things", "without"):
        rows = spec.get(role)
        if not isinstance(rows, (list, tuple, type(None))):
            raise ValueError(f"part {pid!r} {role} must be a list with one entry for each thing")
        for n, thing in enumerate(rows or (), 1):
            thing = {"prompt": thing} if isinstance(thing, str) else thing
            if not isinstance(thing, dict) or "things" in thing or "without" in thing:
                raise ValueError(f"part {pid!r} {role} entries must be words or an object with prompt, phrases, box or points")
            if within is not None and thing.keys() & {"prompt", "phrases"} and not thing.keys() & {"box", "points", "within"}:
                thing = {**thing, "within": within}
            front = thing.get("in_front")
            if front is not None and (role == "things" or type(front) is not bool):
                raise ValueError(f"part {pid!r} in_front is true or false on an entry of `without`: it lies in front of the things")
            words = thing.get("prompt") or next(iter(thing.get("phrases") or ()), None)
            words = str(words or f"{role} {n}").strip()
            if words.lower() in said:
                raise ValueError(f"part {pid!r} names {words!r} twice. One entry finds every one of its kind")
            said.add(words.lower())
            out.append((f"{pid}: {words}", thing, {"of": pid, "words": words, "left_out": role == "without", "in_front": bool(front), "own": own}))
    if within is not None and not any(t.keys() & {"prompt", "phrases"} for _, t, _ in out):
        raise ValueError(f"part {pid!r} within is for things looked up by words")
    return out


def normalize_parts(parts=None, vocabulary=None) -> list[dict]:
    """Normalize caller `parts` (dict or list) and/or `vocabulary` (list of strings/dicts) into part specs.

    A part with `things` gives one spec for each thing, marked with `member`; `_join_things` makes one part of them again."""
    out: list[dict] = []
    seen_ids: set[str] = set()

    def _add(raw_id: str, spec, *, id_is_words=True):
        pid = str(raw_id or "").strip()
        if not pid:
            raise ValueError("part id must be a non-empty string")
        if pid in seen_ids:
            raise ValueError(f"duplicate part id {pid!r}")
        if isinstance(spec, dict) and (spec.get("things") is not None or spec.get("without") is not None):
            seen_ids.add(pid)
            for tid, thing, member in _thing_specs(pid, spec):
                _add(tid, thing, id_is_words=False)
                out[-1]["member"] = member
                if "stratum" in member["own"]:      # checked and spelled like that of any other part
                    out[-1]["stratum"] = member["own"]["stratum"] = _stratum_of(member["own"])
                    if out[-1]["stratum"] not in STRATA:
                        raise ValueError(f"part {pid!r} stratum must be one of {', '.join(STRATA)}")
            return
        seen_ids.add(pid)
        if isinstance(spec, str):
            spec = {"prompt": spec}
        elif isinstance(spec, (list, tuple)):
            if not spec:
                raise ValueError(f"part {pid!r} phrases must be a non-empty list of strings")
            spec = {"phrases": list(spec)}
        elif not isinstance(spec, dict):
            raise ValueError(f"part {pid!r} specification must be an object, string or phrase list")

        phrases_raw = spec.get("phrases")
        prompt_raw = spec.get("prompt") if spec.get("prompt") is not None else spec.get("desc")
        expand = bool(spec.get("expand_phrases", True))
        phrases: list[str] = []
        if phrases_raw is not None:
            if not isinstance(phrases_raw, (list, tuple)):
                raise ValueError(f"part {pid!r} phrases must be a non-empty list of strings")
            for ph in phrases_raw:
                if not isinstance(ph, str) or not ph.strip():
                    raise ValueError(f"part {pid!r} phrases must be non-empty strings")
                if expand:
                    for c in candidate_phrases(ph, part_id="" if len(phrases_raw) > 1 or not id_is_words else pid):
                        if c not in phrases:
                            phrases.append(c)
                elif ph.strip() not in phrases:
                    phrases.append(ph.strip())
        if not phrases and prompt_raw is not None:
            if not isinstance(prompt_raw, str) or not prompt_raw.strip():
                raise ValueError(f"part {pid!r} prompt must be a non-empty string")
            if expand:
                phrases = candidate_phrases(prompt_raw, part_id=pid if id_is_words else "")
            else:
                phrases = [prompt_raw.strip()]

        box = _valid_box(spec["box"]) if spec.get("box") is not None else None
        within = _valid_box(spec["within"]) if spec.get("within") is not None else None
        if within and not phrases:
            raise ValueError(f"part {pid!r} within is for things looked up by words")
        raw_neg_boxes = spec.get("negative_boxes")
        if raw_neg_boxes is not None and not isinstance(raw_neg_boxes, (list, tuple)):
            raise ValueError("negative_boxes must be a list of [x0, y0, x1, y1] boxes")
        neg_boxes = [_valid_box(b) for b in (raw_neg_boxes or [])]
        pos_pts: list[list[float]] = []
        neg_pts: list[list[float]] = []
        mask_ref = spec.get("mask")
        raw_points = spec.get("points")
        if raw_points is not None:
            if isinstance(raw_points, (list, tuple)) and len(raw_points) == 0 and (phrases or box is not None or mask_ref is not None):
                raw_pts = []
            else:
                raw_pts = _valid_points(raw_points, "points")
            labels = spec.get("point_labels")
            if labels is not None:
                if not isinstance(labels, (list, tuple)) or len(labels) != len(raw_pts) or any(v not in (0, 1) for v in labels):
                    raise ValueError(f"part {pid!r} point_labels must match points length with 0/1 values")
                for pt, lb in zip(raw_pts, labels):
                    (pos_pts if lb == 1 else neg_pts).append(pt)
            else:
                pos_pts = raw_pts
        raw_neg_points = spec.get("negative_points")
        if raw_neg_points is not None:
            if not (isinstance(raw_neg_points, (list, tuple)) and len(raw_neg_points) == 0):
                neg_pts.extend(_valid_points(raw_neg_points, "negative_points"))

        if phrases_raw is not None and len(phrases_raw) == 0 and not phrases and box is None and not pos_pts and mask_ref is None:
            raise ValueError(f"part {pid!r} phrases must be a non-empty list of strings")
        if not phrases and box is None and not pos_pts and mask_ref is None:
            # Default: use the part id itself as the text phrase when nothing else was supplied.
            default_ph = re.sub(r"\s+", " ", pid.replace("_", " ").replace("-", " ")).strip()
            phrases = [default_ph]

        layer = spec.get("layer")
        if layer is not None and (type(layer) is not int or isinstance(layer, bool)):
            raise ValueError(f"part {pid!r} layer must be an integer, got {layer!r}")

        side = str(spec.get("side", "center")).lower()
        if side not in ("left", "right", "center"):
            raise ValueError(f"part {pid!r} side must be 'left', 'right' or 'center'")

        desc_text = str(prompt_raw or (phrases[0] if phrases else pid))
        singular = bool(spec["singular"]) if "singular" in spec and spec["singular"] is not None else False
        stratum = _stratum_of(spec)
        if stratum and stratum not in STRATA:
            raise ValueError(f"part {pid!r} stratum must be one of {', '.join(STRATA)}")
        out.append({
            "id": pid,
            "desc": desc_text,
            "phrases": phrases,
            "box": box,
            **({"within": within} if within else {}),
            "negative_boxes": neg_boxes,
            "points": pos_pts,
            "negative_points": neg_pts,
            "mask": mask_ref,
            "layer": layer,
            "side": side,
            **({"stratum": stratum} if stratum else {}),
            **{k: spec[k] for k in ("part", "parent") if spec.get(k) is not None},
            "singular": singular,
            "type": str(spec.get("type", "")),
            "group": spec.get("group"),
            "family": spec.get("family"),
            "min_share": spec.get("min_share"),
            "max_share": spec.get("max_share"),
            "from_vocabulary": bool(spec.get("_from_vocabulary", False)),
        })

    if parts is not None:
        if isinstance(parts, dict):
            for k, v in parts.items():
                _add(k, v)
        elif isinstance(parts, (list, tuple)):
            for idx, entry in enumerate(parts):
                if isinstance(entry, str):
                    _add(entry, {"prompt": entry})
                elif isinstance(entry, dict):
                    pid = entry.get("id") or entry.get("name") or entry.get("element") or f"part_{idx + 1}"
                    _add(str(pid), entry)
                else:
                    raise ValueError("parts list entries must be strings or objects")
        else:
            raise ValueError("parts must be an object or a list")

    if vocabulary is not None:
        if not isinstance(vocabulary, (list, tuple)) or not vocabulary:
            raise ValueError("vocabulary must be a non-empty list of part names or part specs")
        for entry in vocabulary:
            if isinstance(entry, str):
                name = entry.strip()
                if not name:
                    raise ValueError("vocabulary strings must be non-empty")
                if name not in seen_ids:
                    _add(name, {"phrases": [name], "expand_phrases": False, "_from_vocabulary": True})
            elif isinstance(entry, dict):
                name = str(entry.get("id") or entry.get("name") or "").strip()
                if not name:
                    raise ValueError("vocabulary object entries require 'name' or 'id'")
                if name not in seen_ids:
                    e = dict(entry)
                    e.setdefault("phrases", [e.get("prompt") or name])
                    e.setdefault("expand_phrases", False)
                    e["_from_vocabulary"] = True
                    _add(name, e)
            else:
                raise ValueError("vocabulary entries must be strings or objects")

    if not out:
        raise ValueError("specify at least one part in 'parts' or 'vocabulary'")
    return out


# ---------------------------------------------------------------------------
# 2. Model paths, `.safetensors` safety checks, ML Python, and GPU broker lease
# ---------------------------------------------------------------------------

FORBIDDEN_CHECKPOINT_SUFFIXES = (".pt", ".pth", ".bin", ".ckpt", ".pkl")


def _model_roots() -> list[Path]:
    """Model folders to search: launcher-provided ARTPIPE_EXTRA_MODELS first, then the runtime home."""
    roots = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep) if p]
    if os.environ.get("ARTPIPE_HOME"):
        roots.append(Path(os.environ["ARTPIPE_HOME"]) / "models")
    roots.append(_runtime_home() / "models")
    return roots


def ml_python() -> Path:
    """Return the ML Python interpreter for isolated `python -I` model subprocesses.

    ARTPIPE_ML_PYTHON overrides it; development launchers set it to a locally staged copy."""
    override = os.environ.get("ARTPIPE_ML_PYTHON")
    if override and Path(override).is_file():
        return Path(override)
    cands = []
    if os.environ.get("ARTPIPE_HOME"):
        cands.append(Path(os.environ["ARTPIPE_HOME"]) / "comfyui/.venv/bin/python")
    cands.append(_runtime_home() / "comfyui/.venv/bin/python")
    for c in cands:
        if c.is_file():
            return c
    return Path(sys.executable)


def _package_roots() -> list[Path]:
    """Package folders to search: launcher-provided ARTPIPE_EXTRA_PACKAGES first, then the runtime home."""
    roots = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_PACKAGES", "").split(os.pathsep) if p]
    if os.environ.get("ARTPIPE_HOME"):
        roots.append(Path(os.environ["ARTPIPE_HOME"]) / "packages")
    roots.append(_runtime_home() / "packages")
    return roots


def find_sam3_weights(explicit: str | Path | None = None) -> Path:
    """Locate `sam3.safetensors`. Rejects `.pt`/`.pth`/`.bin`/`.ckpt` pickle checkpoints outright."""
    if explicit is not None:
        p = Path(explicit)
        if p.suffix.lower() in FORBIDDEN_CHECKPOINT_SUFFIXES:
            raise ValueError(f"refusing pickle checkpoint {p.name}; segment loads .safetensors only")
        if p.is_dir():
            p = p / "sam3.safetensors"
        if p.suffix.lower() != ".safetensors":
            raise ValueError(f"expected a .safetensors weight file, got {p}")
        if not p.is_file():
            raise FileNotFoundError(f"SAM 3 weights not found at {p}")
        return p

    roots = [r / "sam3" for r in _model_roots()]

    for r in roots:
        if r.is_dir():
            for path in sorted(r.glob("*/sam3.safetensors")) + sorted(r.glob("sam3.safetensors")):
                if path.is_file():
                    return path
    raise FileNotFoundError("sam3.safetensors not found under $ARTPIPE_EXTRA_MODELS/sam3 or $ARTPIPE_HOME/models/sam3")


def find_sam3_code(explicit: str | Path | None = None) -> Path:
    """Locate the extracted official `facebookresearch/sam3` directory."""
    if explicit is not None:
        p = Path(explicit)
        if (p / "sam3/model_builder.py").is_file():
            return p
        raise FileNotFoundError(f"facebookresearch/sam3 package not found under {p}")

    cands = [r / "sam3" for r in _package_roots()]

    for c in cands:
        if (c / "sam3/model_builder.py").is_file():
            return c
    raise FileNotFoundError("facebookresearch/sam3 code not found under packages/sam3 (or ARTPIPE_EXTRA_PACKAGES)")


def without_card():
    """SAM 3's code makes tables on device="cuda" and pins memory whatever device was asked for, which fails on a
    machine without a card. Inside this context both stay in main memory."""
    import torch
    from torch.overrides import TorchFunctionMode

    class OnCpu(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = dict(kwargs or {})
            if func is torch.Tensor.pin_memory:
                return args[0]
            if str(kwargs.get("device", "")).startswith("cuda"):
                kwargs["device"] = "cpu"
            return func(*args, **kwargs)

    return OnCpu()


RANDOM_START = frozenset(("uniform_", "normal_", "trunc_normal_", "kaiming_uniform_", "kaiming_normal_", "xavier_uniform_",
                          "xavier_normal_", "orthogonal_"))
_skip_shim_trunc_normal: ContextVar[bool] = ContextVar("_skip_shim_trunc_normal", default=False)


def without_random_start():
    """A new model fills itself with random numbers, for SAM 3 8 of 10 seconds on the card's time, and the weight file replaces every one of them.
    Inside this context they are left out. Only for a model whose file has all of its weights."""
    import torch
    from torch.overrides import TorchFunctionMode

    _direct_draws = (torch.Tensor.uniform_, torch.Tensor.normal_)
    _direct_init_callers = ("_no_grad_uniform_", "_no_grad_normal_")

    class Unfilled(TorchFunctionMode):
        def __init__(self):
            self._shim_token = None

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            # Bypass whole initializers and the single-draw helpers (`_no_grad_uniform_` / `_no_grad_normal_`
            # used by `xavier_uniform_` / `xavier_normal_`). Never bypass draws inside `_no_grad_trunc_normal_`,
            # whose rejection-sampling `while True` loop would spin forever if its draws became no-ops.
            if getattr(func, "__module__", None) == "torch.nn.init" and func.__name__ in RANDOM_START:
                return args[0] if args else kwargs["tensor"]
            if func in _direct_draws:
                frame = sys._getframe(1)
                if (
                    frame.f_code.co_name in _direct_init_callers
                    and frame.f_globals.get("__name__") == "torch.nn.init"
                ):
                    return args[0]
            return func(*args, **kwargs)

        def __enter__(self):
            self._shim_token = _skip_shim_trunc_normal.set(True)
            try:
                return super().__enter__()
            except BaseException:
                _skip_shim_trunc_normal.reset(self._shim_token)
                self._shim_token = None
                raise

        def __exit__(self, exc_type, exc_val, exc_tb):
            try:
                return super().__exit__(exc_type, exc_val, exc_tb)
            finally:
                if self._shim_token is not None:
                    _skip_shim_trunc_normal.reset(self._shim_token)
                    self._shim_token = None

    return Unfilled()


def find_model_dir(folder_name: str, explicit: str | Path | None = None) -> Path:
    """Locate a verified `.safetensors`-only HuggingFace model directory in staged or runtime home."""
    if explicit is not None:
        p = Path(explicit)
        if p.suffix.lower() in FORBIDDEN_CHECKPOINT_SUFFIXES:
            raise ValueError(f"refusing pickle checkpoint {p.name}; segment loads .safetensors only")
        cands = [p]
    else:
        cands = [r / folder_name for r in _model_roots()]

    for d in cands:
        if not d.is_dir():
            continue
        # Reject folders that hold unverified pickle checkpoints without safetensors.
        index = d / "model.safetensors.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all((d / s).is_file() and s.endswith(".safetensors") for s in shards):
                return d
        elif (d / "model.safetensors").is_file():
            return d
    raise FileNotFoundError(f"no complete .safetensors model directory found for {folder_name!r}")


def sam2_folder_name(variant: str = "large") -> str:
    v = str(variant or "large").lower()
    if v in ("large", "sam2.1-hiera-large"):
        return "sam2.1-hiera-large"
    if v in ("small", "sam2.1-hiera-small"):
        return "sam2.1-hiera-small"
    if v in ("tiny", "sam2.1-hiera-tiny"):
        return "sam2.1-hiera-tiny"
    raise ValueError(f"unknown SAM 2.1 variant {variant!r}; choose from {list(SAM2_VARIANTS)}")


def dino_folder_name(variant: str = "mm_large") -> str:
    v = str(variant or "mm_large").lower()
    if v in ("mm_large", "mm-grounding-dino-large-all", "mm_grounding_dino_large_all"):
        return "mm-grounding-dino-large-all"
    if v in ("base", "grounding-dino-base"):
        return "grounding-dino-base"
    raise ValueError(f"unknown GroundingDINO variant {variant!r}; choose from {list(DINO_VARIANTS)}")


def engine_weights(engine, sam2_variant, dino_variant):
    """Model folder names used by the Python engine (SAM 3 uses a single file)."""
    folders = {
        "sam3": ("sam3",),
        "grounded_sam2": (),
        "florence2": ("florence-2-large-ft",),
        "florence2_sam2": ("florence-2-large-ft",),
        "vlmsam": ("qwen3-vl-4b-instruct",),
        "clipseg": ("clipseg-rd64-refined",),
        "sam2": (),
    }[engine]
    if engine == "grounded_sam2":
        folders = (dino_folder_name(dino_variant),)
    if engine in ("grounded_sam2", "florence2_sam2", "vlmsam", "sam2"):
        folders += (sam2_folder_name(sam2_variant),)
    return folders


def install_sam3_shims(code_dir: Path) -> None:
    """Provide minimal stdlib/PyTorch shims for optional training/packaging imports unused by inference."""
    import unicodedata
    import torch.nn as nn

    q2d = next((r / "quality2d" for r in _package_roots() if (r / "quality2d").is_dir()), None)
    for extra in ((q2d,) if q2d else ()) + (code_dir,):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    def _stub(name: str, **attrs):
        if name in sys.modules:
            return sys.modules[name]
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                mod = types.ModuleType(sub)
                sys.modules[sub] = mod
                if i > 1:
                    setattr(sys.modules[".".join(parts[: i - 1])], parts[i - 1], mod)
        for k, v in attrs.items():
            setattr(sys.modules[name], k, v)
        return sys.modules[name]

    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*pkg_resources.*")
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        _stub("pkg_resources", resource_filename=lambda pkg, rel: str(code_dir / pkg / rel))

    try:
        import ftfy  # noqa: F401
    except ImportError:
        _stub("ftfy", fix_text=lambda s: unicodedata.normalize("NFC", str(s)))

    try:
        import iopath  # noqa: F401
    except ImportError:
        class _PathMgr:
            open = staticmethod(builtins.open)
            exists = staticmethod(lambda p: Path(p).exists())
        _stub("iopath.common.file_io", g_pathmgr=_PathMgr(), PathManager=_PathMgr)

    try:
        import timm  # noqa: F401
    except ImportError:
        class DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
                super().__init__()
                self.drop_prob = float(drop_prob)
                self.scale_by_keep = scale_by_keep

            def forward(self, x):
                if self.drop_prob == 0.0 or not self.training:
                    return x
                keep = 1.0 - self.drop_prob
                shape = (x.shape[0],) + (1,) * (x.ndim - 1)
                mask = x.new_empty(shape).bernoulli_(keep)
                if keep > 0.0 and self.scale_by_keep:
                    mask.div_(keep)
                return x * mask

        def _shim_trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0, generator=None):
            # Thread-local skip inside `without_random_start()` avoids torch's
            # slow rejection-sampling loop during SAM 3 construction without mutating torch.nn.init.
            if _skip_shim_trunc_normal.get():
                return tensor
            return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b, generator=generator)

        _stub("timm.layers", DropPath=DropPath, trunc_normal_=_shim_trunc_normal_)
        _stub("timm.models.layers", DropPath=DropPath, trunc_normal_=_shim_trunc_normal_)

    for opt in (
        "pycocotools.mask",
        "pycocotools.coco",
        "pycocotools.cocoeval",
        "decord",
        "hydra",
        "hydra.utils",
        "hydra.core.global_hydra",
    ):
        try:
            __import__(opt)
        except ImportError:
            _stub(
                opt,
                COCO=object,
                COCOeval=object,
                VideoReader=object,
                cpu=None,
                compose=None,
                initialize_config_module=None,
                instantiate=None,
                get_class=None,
                GlobalHydra=object,
            )


def leased_segment(*, lease, make_room, build, segment, release, is_oom, prepare=None, ahead=None, work=nullcontext,
                   vram_mib: int = SAM3_VRAM_MIB):
    """Prepare on CPU, take the broker grant, place the model, and run `segment`.
    `ahead` prepares only when the turn is near and says whether it did. Without that, `prepare` runs after the grant,
    so that a worker holds no model while it waits for the card.
    A CUDA OOM frees ComfyUI's cached models once more and retries once."""
    if ahead is not None:
        if ahead():
            prepare = None
    elif prepare is not None:
        prepare()
        prepare = None
    with lease() as acquired, work():
        if prepare is not None:
            prepare()
        shared = bool(acquired and acquired[0]["usage"].get("shared_gpu"))
        if not shared:
            make_room(vram_mib)
        model = build()
        try:
            try:
                return segment(model)
            except Exception as exc:
                if shared or not is_oom(exc):
                    raise
            make_room(vram_mib)
            return segment(model)
        finally:
            release(model)


RAM_REST_MIB = 6144         # stays free for everybody else beside what this worker is about to load
RAM_WAIT_SECONDS = 300
RAM_AHEAD_MIB = 12288       # with less than this a worker takes its place in the queue before it loads
RAM_WAIT_ON_CARD = 60       # the broker has counted main memory before the grant, and a held card shall not stand idle for long
RAM_TURN = "\0artpipe-segment-ram"
RAM_STILL_SECONDS, RAM_GROWN_MIB = 30, 200      # no more memory than this in that time: nobody is giving any back


def search_seconds(batch, on_gpu):
    """How long a worker may go without finishing a picture. The first one includes up to 60 s for main memory and a cold load.
    On a card a picture with eight names takes 1 to 2 s; the whole batch has no limit, real ones took 480 s and more."""
    names = max((sum(len([*(p.get("phrases") or ()), *(p.get("things") or ()), *(p.get("without") or ())]) or 1
                     if isinstance(p, dict) else len(p) if isinstance(p, list) else 1 for p in
                     (parts.values() if isinstance(parts, dict) else parts))
                 for e in batch for parts in [e.get("parts") or e.get("elements") or []]), default=0)
    names += max((len(e.get("vocabulary") or ()) for e in batch), default=0)
    seconds = 150 + names
    return seconds if on_gpu else 12 * seconds


@contextmanager
def ram_turn(need_mib: int, limit: float = RAM_WAIT_SECONDS):
    """Wait until main memory holds this worker and the rest. The turn is kept for the block: SAM 3 on the card reads its weights in it, so two of
    these never count the same free memory. Every other engine, and work without a card, loads later and only has the check.
    After `limit` seconds it goes on anyway, on a small machine that has room for the worker already when nothing more becomes free.
    Yields the facts for the result, empty without a wait."""
    import socket
    from host_info import _physical_ram_mib

    total = _physical_ram_mib()
    want = need_mib + min(RAM_REST_MIB, (total or 0) // 4)          # a small machine never has 6 GB to spare
    small = (total or 0) // 4 < RAM_REST_MIB
    facts, began = {}, time.monotonic()
    most, grew = None, began
    with socket.socket(getattr(socket, "AF_UNIX", socket.AF_INET), socket.SOCK_STREAM) as turn:
        mine = not sys.platform.startswith("linux")                 # only Linux has names that vanish with their process
        while True:
            if not mine:
                try:
                    turn.bind(RAM_TURN)
                    mine = True
                except OSError:
                    pass
            free = _physical_ram_mib(available=True)
            if mine and (free is None or free >= want):
                break
            now = time.monotonic()
            waited = now - began
            if not mine or free is None or most is None or free >= most + RAM_GROWN_MIB:
                most, grew = free, now
            still = small and mine and free is not None and free >= need_mib + 1024 and now - grew >= RAM_STILL_SECONDS
            if waited >= limit or still:
                facts["memory_note"] = (f"Went on after {waited:.0f} s without enough free memory: {'unknown' if free is None else free} MiB available, "
                                        f"{want} MiB wanted ({need_mib} for this worker).")
                print(f"segment: {facts['memory_note']}", file=sys.stderr, flush=True)
                break
            time.sleep(1)
        if (waited := time.monotonic() - began) >= 1:
            facts["memory_wait_seconds"] = round(waited, 1)
        yield facts


def ram_need_mib(weights) -> int:
    """What a worker holds in main memory: its weights and about 1 GB of libraries. SAM 3 measured 3.7 GB."""
    files = [f for w in map(Path, weights) for f in (w.rglob("*.safetensors") if w.is_dir() else [w] if w.is_file() else [])]
    return sum(f.stat().st_size for f in files) // 2**20 + 1024


_own_process = False    # True in the worker process, which uses the card for nothing after its last prediction


def close_card() -> bool:
    """Give back everything this process holds on the card. An emptied cache still leaves about 600 MiB of CUDA itself,
    which would stay without a lease while the masks are finished on the processor. Torch cannot use the card after it."""
    import ctypes
    import gc
    import torch

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    device = ctypes.c_int()
    try:
        cuda = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        if cuda.cuCtxGetDevice(ctypes.byref(device)) == 0:
            return cuda.cuDevicePrimaryCtxReset_v2(device) == 0
    except (OSError, AttributeError):
        pass
    return False


def make_gpu_room(need_mib: int, timeout: int = 90) -> None:
    import gc
    import urllib.request
    import torch
    import art_config

    gc.collect()
    torch.cuda.empty_cache()
    deadline = time.monotonic() + timeout
    asked = False
    while torch.cuda.mem_get_info()[0] // 2**20 < need_mib:
        if not asked:
            info = art_config.comfy()
            if info["local"]:
                busy = False
                try:
                    qdoc = json.loads(urllib.request.urlopen(info["url"] + "/queue", timeout=5).read().decode())
                    busy = bool(qdoc.get("queue_running") or qdoc.get("queue_pending"))
                except OSError:
                    busy = False
                if not busy:
                    art_config.free_local_comfy(timeout=15)
                    asked = True
            else:
                asked = True
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] // 2**20 >= need_mib:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {torch.cuda.mem_get_info()[0] // 2**20} MiB free, need {need_mib}")
        time.sleep(2)


# ---------------------------------------------------------------------------
# 3. Foreground detection, prompt selection, soft masks & confidence
# ---------------------------------------------------------------------------

def figure_mask(image_arr, fill_holes: bool = False):
    """Foreground mask for transparent RGBA or flat-backdrop RGB, via the shared checks.figure primitive.

    The default (`fill_holes=False`, enclosed backdrop-coloured pockets removed) is main's shared rule
    for the legacy callers re-exported through element_masks. The block's own clipping fills holes:
    a part's interior that matches the backdrop (glass, white fabric) must not be cut from its mask
    (measured on the objects row: lantern IoU 0.98 with holes filled, 0.65 without).
    """
    from checks import figure as fig

    return fig.figure_mask(image_arr, fill_holes=fill_holes)


def resolve_foreground_mask(rgba_arr, mode: str = "auto", *, fill_holes: bool = False):
    """Return `(fg_bool_or_none, alpha_float_or_none)` according to `clip_foreground` mode.

    - `"none"`: `(None, None)` — no foreground clipping (full-frame scenes keep border regions).
    - `"alpha"`: clips only when the image carries real RGBA transparency.
    - `"flat"`: always uses `figure_mask` (alpha if transparent, else flat-border flood-fill).
    - `"auto"`: uses alpha when transparent; on opaque images, clips to flat studio backdrop ONLY
      when all 4 frame borders share a single uniform backdrop colour (so scene skies/grounds are
      never mistaken for studio backdrops).
    """
    import numpy as np

    if mode not in FOREGROUND_MODES:
        raise ValueError(f"clip_foreground must be one of {list(FOREGROUND_MODES)}, got {mode!r}")
    if mode == "none":
        return None, None
    arr = np.asarray(rgba_arr)
    has_alpha = arr.ndim == 3 and arr.shape[2] == 4 and int(arr[:, :, 3].min()) < 250 and bool((arr[:, :, 3] > 0).any())
    if has_alpha:
        alpha_f = arr[:, :, 3].astype(np.float32) / 255.0
        fg = arr[:, :, 3] >= 128
        if not fg.any():
            fg = arr[:, :, 3] > 0
        return fg, alpha_f
    if mode == "alpha":
        return None, None
    if mode == "flat":
        return figure_mask(arr, fill_holes=fill_holes), None
    # mode == "auto" on opaque image: check whether all 4 borders share one studio backdrop colour.
    rgb = arr[:, :, :3].astype(np.float32)
    h, w = rgb.shape[:2]
    pad = max(1, min(4, h // 16, w // 16))
    edges = [
        rgb[:pad].reshape(-1, 3),
        rgb[-pad:].reshape(-1, 3),
        rgb[:, :pad].reshape(-1, 3),
        rgb[:, -pad:].reshape(-1, 3),
    ]
    all_border = np.concatenate(edges, axis=0)
    bg = np.median(all_border, axis=0)
    side_medians = [np.median(e, axis=0) for e in edges]
    sides_close = all(float(np.abs(sm - bg).max()) <= 28.0 for sm in side_medians)
    sides_smooth = sum(
        float((np.abs(e - sm).max(-1) <= 24.0).mean()) >= 0.68
        for e, sm in zip(edges, side_medians)
    )
    if sides_close and sides_smooth == 4:
        fg = figure_mask(arr, fill_holes=fill_holes)
        share = float(fg.mean())
        if 0.01 <= share <= 0.92:
            return fg, None
    return None, None


def geo_side(mask, fg, yaw: float, fallback: str | None = None, dead: float = 0.06) -> str | None:
    """Lateral side (`'left'`, `'right'`, `'center'`) from mask centroid vs foreground bounds and yaw."""
    import numpy as np

    a = abs(((float(yaw) + 180.0) % 360.0) - 180.0)
    if 60.0 < a < 120.0:
        return fallback
    ref = fg if fg is not None and np.asarray(fg).any() else np.ones_like(mask, dtype=bool)
    xs = np.nonzero(ref)[1]
    if not len(xs) or not np.asarray(mask).any():
        return fallback
    centre, width = (xs.min() + xs.max()) / 2.0, max(xs.max() - xs.min(), 1)
    d = (np.nonzero(mask)[1].mean() - centre) / width
    if abs(d) < dead:
        return "center"
    left_is_right_of_image = a <= 60.0
    return "left" if (d > 0) == left_is_right_of_image else "right"


def select_instances(
    candidate_outputs: list[tuple],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    side: str = "center",
    fg=None,
    yaw: float = 0.0,
    singular: bool = False,
    return_soft: bool = False,
    collect: list | None = None,
):
    """Choose and merge instance masks across ordered candidate phrases.

    `candidate_outputs` entries are `(phrase, scores, masks)` or `(phrase, scores, masks, soft_probs)`.
    Returns `(mask_bool | None, matched_phrase | None, kept_scores)` by default, or
    `(mask_bool | None, soft_prob | None, matched_phrase | None, kept_scores)` when `return_soft=True`.
    `collect` receives the merged detections one by one as `(score, mask_bool, soft_prob | None)`.
    """
    import numpy as np

    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    if not (0.0 <= min_threshold <= threshold):
        raise ValueError(f"min_threshold must be in [0, {threshold}], got {min_threshold}")

    def _unpack(entry):
        if len(entry) >= 4 and entry[3] is not None:
            return entry[0], entry[1], entry[2], entry[3]
        return entry[0], entry[1], entry[2], [None] * len(entry[1])

    chosen_phrase = None
    kept_triples: list[tuple[float, object, object]] = []

    for entry in candidate_outputs:
        phrase, scores, masks, probs = _unpack(entry)
        triples = sorted(zip(scores, masks, probs), key=lambda t: -float(t[0]))
        above = [
            (float(s), np.asarray(m, dtype=bool), (np.asarray(pr, dtype=np.float32) if pr is not None else None))
            for s, m, pr in triples
            if float(s) >= threshold and np.asarray(m).any()
        ]
        if above:
            chosen_phrase = phrase
            kept_triples = above
            break

    if not kept_triples:
        best_top = -1.0
        best_phrase = None
        best_triples = []
        for entry in candidate_outputs:
            phrase, scores, masks, probs = _unpack(entry)
            triples = sorted(zip(scores, masks, probs), key=lambda t: -float(t[0]))
            nonempty = [
                (float(s), np.asarray(m, dtype=bool), (np.asarray(pr, dtype=np.float32) if pr is not None else None))
                for s, m, pr in triples
                if np.asarray(m).any()
            ]
            if nonempty and nonempty[0][0] >= min_threshold and nonempty[0][0] > best_top:
                best_top = nonempty[0][0]
                best_phrase = phrase
                floor = max(min_threshold, 0.80 * best_top)
                best_triples = [t for t in nonempty if t[0] >= floor]
        if best_triples:
            chosen_phrase = best_phrase
            kept_triples = best_triples

    if not kept_triples:
        return (None, None, None, []) if return_soft else (None, None, [])

    # Drop coarse superset duplicates enclosing a higher-scoring sub-part.
    filtered: list[tuple[float, object, object]] = []
    for sc, m, pr in kept_triples:
        m_sum = int(m.sum())
        is_superset_dup = False
        for _, prev, _ in filtered:
            p_sum = int(prev.sum())
            if p_sum > 0 and m_sum >= 2.5 * p_sum and int((m & prev).sum()) >= 0.80 * p_sum:
                is_superset_dup = True
                break
        if not is_superset_dup:
            filtered.append((sc, m, pr))

    want_side = str(side or "center").lower()
    a_yaw = abs(((float(yaw) + 180.0) % 360.0) - 180.0)
    if want_side in ("left", "right") and len(filtered) > 1 and not (60.0 < a_yaw < 120.0):
        on_side = [t for t in filtered if fg is not None and geo_side(t[1], fg, yaw, None) == want_side]
        if on_side:
            filtered = on_side
        else:
            left_is_right_of_image = a_yaw <= 60.0
            pick_max_x = (want_side == "left") == left_is_right_of_image
            ranked = sorted(filtered, key=lambda t: float(np.nonzero(t[1])[1].mean()), reverse=pick_max_x)
            filtered = [ranked[0]]

    if singular and len(filtered) > 1:
        filtered = [filtered[0]]

    if collect is not None:
        collect.extend(filtered)
    union = np.any([t[1] for t in filtered], axis=0)
    soft = np.zeros(union.shape, dtype=np.float32)
    for _, m, pr in filtered:
        if pr is not None:
            soft = np.maximum(soft, np.clip(pr, 0.0, 1.0))
        else:
            soft = np.maximum(soft, m.astype(np.float32))

    # Clip to foreground unless the mask intentionally targets the exterior background (>60% outside fg).
    if fg is not None:
        if union.shape != fg.shape:
            raise ValueError(f"Unexpected mask size {union.shape}, expected {fg.shape}")
        trimmed = union & fg
        if trimmed.any() and int(trimmed.sum()) >= 0.40 * int(union.sum()):
            union = trimmed
            soft = soft * fg.astype(np.float32)

    kept_scores = [round(t[0], 4) for t in filtered]
    if return_soft:
        return union, soft, chosen_phrase, kept_scores
    return union, chosen_phrase, kept_scores


INSTANCE_INSIDE = 0.8     # share of a detection inside another that makes it the same thing
INSTANCE_GROUP = 0.6      # share of a detection covered by two or more others that makes it a group
INSTANCE_MIN_PX = 6


_PHRASE_CACHE_RAM_LIMIT = 64 * 1024 * 1024
_SOFT_CROP_RAM_LIMIT = 128 * 1024 * 1024  # cap cumulative per-instance float32 soft crops in RAM; spill above this


class _PackedCrop:
    """Tight-bbox packed bool mask: O(bbox_area/8) bytes and O(1) disjoint-bbox reject."""

    __slots__ = ("shape", "box", "area", "sum_x", "bits")

    def __init__(self, mask_bool):
        import numpy as np

        arr = np.asarray(mask_bool, dtype=bool)
        self.shape = arr.shape
        bb = _mask_bbox_yx(arr)
        if bb is None:
            self.area = 0
            self.box = (0, 0, 0, 0)
            self.sum_x = 0.0
            self.bits = None
        else:
            y0, y1, x0, x1 = bb
            sub = np.ascontiguousarray(arr[y0:y1, x0:x1])
            col_counts = sub.sum(axis=0, dtype=np.int64)
            self.area = int(col_counts.sum())
            self.box = (x0, y0, x1, y1)
            self.sum_x = float(np.dot(col_counts, np.arange(x0, x1, dtype=np.int64)))
            self.bits = np.packbits(sub)

    @classmethod
    def from_crop(cls, shape, box, crop_bool):
        import numpy as np

        obj = cls.__new__(cls)
        obj.shape = shape
        arr = np.asarray(crop_bool, dtype=bool)
        ys, xs = np.nonzero(arr)
        obj.area = int(len(xs))
        if obj.area == 0:
            obj.box = (0, 0, 0, 0)
            obj.sum_x = 0.0
            obj.bits = None
        else:
            bx0, by0 = box[0], box[1]
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            obj.box = (bx0 + x0, by0 + y0, bx0 + x1, by0 + y1)
            obj.sum_x = float(xs.sum()) + float(bx0) * obj.area
            obj.bits = np.packbits(np.ascontiguousarray(arr[y0:y1, x0:x1]))
        return obj

    @property
    def mean_x(self) -> float:
        return self.sum_x / self.area if self.area else 0.0

    def unpack_crop(self):
        import numpy as np

        if self.bits is None:
            return np.zeros((0, 0), dtype=bool)
        x0, y0, x1, y1 = self.box
        bh, bw = y1 - y0, x1 - x0
        return np.unpackbits(self.bits, count=bh * bw).reshape((bh, bw)).astype(bool)

    def unpack_full(self):
        import numpy as np

        out = np.zeros(self.shape, dtype=bool)
        if self.bits is not None:
            x0, y0, x1, y1 = self.box
            out[y0:y1, x0:x1] = self.unpack_crop()
        return out

    def intersection_area(self, other: "_PackedCrop") -> int:
        ax0, ay0, ax1, ay1 = self.box
        bx0, by0, bx1, by1 = other.box
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        if ix0 >= ix1 or iy0 >= iy1:
            return 0
        ac = self.unpack_crop()[iy0 - ay0:iy1 - ay0, ix0 - ax0:ix1 - ax0]
        bc = other.unpack_crop()[iy0 - by0:iy1 - by0, ix0 - bx0:ix1 - bx0]
        return int((ac & bc).sum())


class _SoftCrop:
    """Padded-bbox float32 soft probability slice, optionally spilled to disk for dense 4K masks."""

    __slots__ = ("shape", "box", "data", "path", "nbytes")

    def __init__(self, prob, hard_box, pad=8, spill_path=None):
        import numpy as np

        h, w = prob.shape
        self.shape = (h, w)
        x0, y0, x1, y1 = hard_box
        sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
        sx1, sy1 = min(w, x1 + pad), min(h, y1 + pad)
        self.box = (sx0, sy0, sx1, sy1)
        crop = np.array(prob[sy0:sy1, sx0:sx1], dtype=np.float32, copy=True)
        self.nbytes = int(crop.nbytes)
        if spill_path is not None:
            np.save(spill_path, crop)
            self.data = None
            self.path = spill_path
        else:
            self.data = crop
            self.path = None

    def load_crop(self):
        import numpy as np

        return np.load(self.path) if self.path is not None else self.data

    def unpack_full(self):
        import numpy as np

        out = np.zeros(self.shape, dtype=np.float32)
        sx0, sy0, sx1, sy1 = self.box
        if sx1 > sx0 and sy1 > sy0:
            out[sy0:sy1, sx0:sx1] = self.load_crop()
        return out

    def unlink(self):
        if self.path is not None:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass
            self.path = None


def _chunk_parts_by_phrases(parts_list: list[dict], limit: int) -> list[list[dict]]:
    """Group parts into chunks of at most `limit` total phrases (a part with >limit phrases goes alone)."""
    chunks, cur, cur_phrases = [], [], 0
    for p in parts_list:
        n_ph = max(1, len(p.get("phrases") or ()))
        if cur and cur_phrases + n_ph > limit:
            chunks.append(cur)
            cur, cur_phrases = [], 0
        cur.append(p)
        cur_phrases += n_ph
    if cur:
        chunks.append(cur)
    return chunks or [[]]


def _iter_separate_instances(part_mask, detections):
    """Streaming O(1*H*W) instance separation; returns `(facts, iterator_of_instances)`."""
    import numpy as np

    part = np.asarray(part_mask, dtype=bool)
    h, w = part.shape
    facts = {"overlap_px": 0, "unassigned_px": 0, "dropped": []}
    drop = lambda row, reason: facts["dropped"].append({"score": round(float(row[0]), 4), "reason": reason})  # noqa: E731
    rows = []
    for score, mask, soft in sorted(detections, key=lambda t: -float(t[0])):
        if isinstance(mask, _PackedCrop):
            x0, y0, x1, y1 = mask.box
            if x1 > x0 and y1 > y0:
                pc = _PackedCrop.from_crop((h, w), mask.box, mask.unpack_crop() & part[y0:y1, x0:x1])
            else:
                pc = _PackedCrop.from_crop((h, w), (0, 0, 0, 0), np.zeros((0, 0), dtype=bool))
        else:
            pc = _PackedCrop(np.asarray(mask, dtype=bool) & part)
        if pc.area >= INSTANCE_MIN_PX:
            rows.append((float(score), pc, soft))
        else:
            drop((score,), "empty")
    areas = [r[1].area for r in rows]
    inside = lambda i, j: rows[i][1].intersection_area(rows[j][1]) >= INSTANCE_INSIDE * areas[i]  # noqa: E731
    alive = []
    for j, row in enumerate(rows):
        members = [i for i in range(len(rows)) if i != j and areas[i] < INSTANCE_INSIDE * areas[j] and inside(i, j)]
        # Members that repeat each other are one thing, so they do not make a group.
        apart = [i for n, i in enumerate(members) if not any(inside(i, k) or inside(k, i) for k in members[:n])]
        if len(apart) >= 2:
            jx0, jy0, jx1, jy1 = row[1].box
            union_j = np.zeros((jy1 - jy0, jx1 - jx0), dtype=bool)
            for i in apart:
                ix0, iy0, ix1, iy1 = rows[i][1].box
                ox0, oy0 = max(jx0, ix0), max(jy0, iy0)
                ox1, oy1 = min(jx1, ix1), min(jy1, iy1)
                if ox0 < ox1 and oy0 < oy1:
                    union_j[oy0 - jy0:oy1 - jy0, ox0 - jx0:ox1 - jx0] |= rows[i][1].unpack_crop()[
                        oy0 - iy0:oy1 - iy0, ox0 - ix0:ox1 - ix0
                    ]
            if int(union_j.sum()) >= INSTANCE_GROUP * areas[j]:
                drop(row, "group")
                continue
        alive.append(j)
    kept_idx = []
    for i in sorted(alive, key=lambda i: (-areas[i], i)):
        twin = next((n for n, k in enumerate(kept_idx) if inside(i, k)), None)
        if twin is None:
            kept_idx.append(i)
            continue
        same_size = areas[i] >= INSTANCE_INSIDE * areas[kept_idx[twin]]
        lose = kept_idx[twin] if same_size and rows[i][0] > rows[kept_idx[twin]][0] else i
        kept_idx[twin] = i if lose != i else kept_idx[twin]
        drop(rows[lose], "repeat")
    kept = [rows[i] for i in sorted(kept_idx)]
    del rows, areas, alive, kept_idx
    if not kept:
        facts["unassigned_px"] = int(part.sum())
        return facts, iter(())

    # Stream pixel ownership on the union bbox of kept instances (O(bbox_area) instead of O(H * W)).
    ux0 = min(pc.box[0] for _, pc, _ in kept)
    uy0 = min(pc.box[1] for _, pc, _ in kept)
    ux1 = max(pc.box[2] for _, pc, _ in kept)
    uy1 = max(pc.box[3] for _, pc, _ in kept)
    uh, uw = uy1 - uy0, ux1 - ux0
    claim_count = np.zeros((uh, uw), dtype=np.uint8)
    best_weight = np.full((uh, uw), -1.0, dtype=np.float32)
    owner = np.full((uh, uw), -1, dtype=np.int32)
    for k, (score, pc, soft) in enumerate(kept):
        x0, y0, x1, y1 = pc.box
        rx0, ry0, rx1, ry1 = x0 - ux0, y0 - uy0, x1 - ux0, y1 - uy0
        m_crop = pc.unpack_crop()
        cc = claim_count[ry0:ry1, rx0:rx1]
        cc[:] = np.minimum(2, cc + m_crop)
        bw = best_weight[ry0:ry1, rx0:rx1]
        ow = owner[ry0:ry1, rx0:rx1]
        if soft is None:
            better = m_crop & ((ow < 0) | (1.0 > bw))
            bw[better] = 1.0
        else:
            if isinstance(soft, _SoftCrop):
                sx0, sy0, sx1, sy1 = soft.box
                if sx0 <= x0 and sy0 <= y0 and sx1 >= x1 and sy1 >= y1:
                    s_crop = soft.load_crop()[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0]
                else:
                    s_crop = np.zeros(m_crop.shape, dtype=np.float32)
                    ax0, ay0, ax1, ay1 = max(x0, sx0), max(y0, sy0), min(x1, sx1), min(y1, sy1)
                    if ax0 < ax1 and ay0 < ay1:
                        s_crop[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = soft.load_crop()[
                            ay0 - sy0:ay1 - sy0, ax0 - sx0:ax1 - sx0
                        ]
            else:
                s_crop = np.asarray(soft, dtype=np.float32)[y0:y1, x0:x1]
            better = m_crop & ((ow < 0) | (s_crop > bw))
            bw[better] = s_crop[better]
        ow[better] = k
    facts["overlap_px"] = int((claim_count > 1).sum())
    facts["unassigned_px"] = int(part.sum()) - int((claim_count > 0).sum())
    del claim_count, best_weight

    # Rank kept instances left-to-right using tight bbox slices only.
    ranked = []
    for k, (score, pc, soft) in enumerate(kept):
        x0, y0, x1, y1 = pc.box
        own_crop = owner[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0] == k
        col_counts = own_crop.sum(axis=0, dtype=np.int64)
        area_k = int(col_counts.sum())
        if area_k < INSTANCE_MIN_PX:
            drop((score,), "empty")
            continue
        mean_x = float(np.dot(col_counts, np.arange(x0, x1, dtype=np.int64))) / float(area_k)
        ranked.append((mean_x, k))
    ranked.sort(key=lambda item: item[0])

    def _gen():
        for _, k in ranked:
            score, pc, soft = kept[k]
            x0, y0, x1, y1 = pc.box
            own = np.zeros((h, w), dtype=bool)
            own[y0:y1, x0:x1] = owner[y0 - uy0:y1 - uy0, x0 - ux0:x1 - ux0] == k
            if soft is None:
                soft_out = None
            elif isinstance(soft, _SoftCrop):
                sx0, sy0, sx1, sy1 = soft.box
                crop_s = soft.load_crop()
                ox0, oy0 = max(sx0, ux0), max(sy0, uy0)
                ox1, oy1 = min(sx1, ux1), min(sy1, uy1)
                if ox0 < ox1 and oy0 < oy1:
                    crop_s = np.array(crop_s, dtype=np.float32, copy=True)
                    ow_sub = owner[oy0 - uy0:oy1 - uy0, ox0 - ux0:ox1 - ux0]
                    sub_s = crop_s[oy0 - sy0:oy1 - sy0, ox0 - sx0:ox1 - sx0]
                    sub_s[(ow_sub >= 0) & (ow_sub != k)] = 0.0
                soft_out = _SoftCrop.__new__(_SoftCrop)
                soft_out.shape = (h, w)
                soft_out.box = (sx0, sy0, sx1, sy1)
                soft_out.data = crop_s
                soft_out.path = None
                soft_out.nbytes = int(crop_s.nbytes)
            else:
                soft_arr = np.asarray(soft, dtype=np.float32)
                soft_out = soft_arr.copy()
                ow_sub = owner
                sub_s = soft_out[uy0:uy1, ux0:ux1]
                sub_s[(ow_sub >= 0) & (ow_sub != k)] = 0.0
            yield {"score": round(score, 4), "mask": own, "soft": soft_out}

    return facts, _gen()


def close_cracks(mask, parts):
    """`mask` with the crack between two of its found `parts`, as between a cuff and a hand, closed."""
    import cv2
    import numpy as np
    from scipy import ndimage

    ys, xs = np.nonzero(mask)
    if len(parts) < 2 or not len(ys):
        return mask
    reach = max(3, round(max(mask.shape) / 300))
    win = tuple(slice(max(0, at.min() - reach - 1), at.max() + reach + 2) for at in (ys, xs))      # a crack is no further from the parts
    distinct = []
    for part in parts:
        sub = part[win]
        area = int(sub.sum())
        if not area:
            continue
        hit = [i for i, (seen, seen_area) in enumerate(distinct) if int((sub & seen).sum()) >= 0.8 * min(area, seen_area)]
        if not hit:
            distinct.append((sub.copy(), area))
            continue
        merged = sub.copy()
        for i in reversed(hit):
            merged |= distinct.pop(i)[0]
        distinct.append((merged, int(merged.sum())))
    if len(distinct) < 2:
        return mask
    d1 = np.full(mask[win].shape, np.inf, np.float32)
    d2 = d1.copy()
    for sub, _ in distinct:
        dist = ndimage.distance_transform_edt(~sub).astype(np.float32, copy=False)
        closer = dist < d1
        d2 = np.where(closer, d1, np.minimum(d2, dist))
        d1 = np.where(closer, dist, d1)
    closed = cv2.morphologyEx(np.pad(mask[win], 2*reach + 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((2*reach + 1,) * 2, np.uint8))
    out = mask.copy()
    out[win] |= (d1 + d2 <= reach + 1) & (closed[2*reach + 1:-2*reach - 1, 2*reach + 1:-2*reach - 1] > 0)
    return out


def _without_slivers(mask, closed):
    """`mask` with the thin holes filled that a crack leaves beside the pixels that `closed` it."""
    import numpy as np
    from scipy import ndimage

    if not closed.any():
        return mask
    ys, xs = np.nonzero(mask)
    win = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    inside, reach = mask[win], max(3, round(max(mask.shape) / 300))
    holes, count = ndimage.label(ndimage.binary_fill_holes(inside) & ~inside, np.ones((3, 3)))
    if not count:
        return mask
    names = np.arange(1, count + 1)
    wide = ndimage.maximum(ndimage.distance_transform_edt(~inside), holes, names) > reach
    beside = np.isin(names, holes[ndimage.binary_dilation(closed[win], np.ones((3, 3)))])
    out = mask.copy()
    out[win] |= np.isin(holes, names[beside & ~wide])
    return out


def _without_scraps(mask, taken):
    """`mask` without the thin remains round what was `taken` from it: the rim that two outlines of one thing leave of each other."""
    import numpy as np
    from scipy import ndimage

    if not taken.any() or not mask.any():
        return mask
    parts, count = ndimage.label(mask, np.ones((3, 3)))
    names, reach = np.arange(1, count + 1), max(3, round(max(mask.shape) / 300))
    slim = ndimage.maximum(ndimage.distance_transform_edt(mask), parts, names) <= reach
    beside = np.isin(names, parts[ndimage.binary_dilation(taken, np.ones((3, 3)))])
    return mask & ~np.isin(parts, names[slim & beside])


def _join_things(resolved: list, records: list, *, grid=None, detections=None):
    """One part of each group of `member` things: (resolved triples, records), with every thing's own finding on the joined record.

    Where a thing and one that is to be left out both claim pixels, the smaller of the two lies in front and has them:
    a necklace goes from the woman, a cup stays though the table is named under `without`. What would take more than half
    of a thing is that thing under a second name, as "the soldier behind" that finds every soldier, and takes nothing.
    What the caller marks `in_front` has all of its pixels, whatever its size."""
    import numpy as np

    def cut_by(m):                                          # the masks of what takes its pixels out of thing `m`
        mine = found[id(m)]
        return [found[id(o)] for o in outside if id(o) in found and (o["member"].get("in_front") or (
            area[id(o)] <= area[id(m)] and 2 * int((mine & found[id(o)]).sum()) <= area[id(m)]))]

    if not any(rec.get("member") for rec in records):
        return resolved, records
    masks = {id(rec): (hard, soft) for rec, hard, soft in resolved}
    where = {id(rec): i for i, (rec, _, _) in enumerate(resolved)}
    out_records, groups = [], {}
    for rec in records:
        member = rec.get("member")
        if not member:
            out_records.append(rec)
            continue
        if member["of"] not in groups:
            own = member["own"]
            groups[member["of"]] = joined = {
                **rec, "name": member["of"], "id": member["of"], "desc": member["of"], "phrase": None, "scores": [],
                "layer": own.get("layer"), "members": []}
            for key in ("member", "stratum", "part", "parent"):
                joined.pop(key, None)
            joined.update({k: own[k] for k in ("stratum", "part", "parent") if k in own})
            out_records.append(joined)
        groups[member["of"]]["members"].append(rec)
    made = []
    for rec in groups.values():
        members = rec.pop("members")
        inside = [m for m in members if not m["member"]["left_out"]]
        outside = [m for m in members if m["member"]["left_out"]]
        found = {id(m): masks[id(m)][0] for m in members if id(m) in masks}
        area = {key: int(mask.sum()) for key, mask in found.items()}
        kept = {}
        for m in inside:
            if id(m) not in found:
                continue
            mask = found[id(m)] & ~np.any([np.zeros_like(found[id(m)]), *cut_by(m)], axis=0)
            kept[id(m)] = _without_scraps(mask, found[id(m)] & ~mask)
        union = np.any(list(kept.values()), axis=0) if kept else None
        if len(kept) > 1:
            out_of_it = np.any([np.zeros_like(union), *(found[id(o)] for o in outside if id(o) in found)], axis=0)
            closed = close_cracks(union, list(kept.values()))
            union |= _without_slivers(closed, closed & ~union) & ~out_of_it
        rows = []
        for m in members:
            mask, box = found.get(id(m)), None
            if mask is not None:
                y0, y1, x0, x1 = _mask_bbox_yx(mask)
                box = [x0, y0, x1, y1]
            row = {"thing": m["member"]["words"], "belongs": not m["member"]["left_out"], "found": mask is not None,
                   "phrase": m["phrase"], "score": max(m["scores"], default=0.0), "box": box, "area_px": area.get(id(m), 0)}
            if m["member"]["left_out"] and mask is not None:
                before = np.any([found[id(i)] for i in inside if id(i) in found], axis=0) if kept else np.zeros_like(mask)
                row["taken_px"] = int((before & ~union & mask).sum()) if kept else 0
                if m["member"].get("in_front"):
                    pass
                elif behind := [i["member"]["words"] for i in inside if id(i) in found
                              and 2 * int((found[id(i)] & mask).sum()) > area[id(i)]]:
                    row["behind"] = behind
                elif not row["taken_px"] and (larger := [i["member"]["words"] for i in inside if id(i) in found
                                                         and area[id(m)] > area[id(i)] and (found[id(i)] & mask).any()]):
                    row["larger_than"] = larger
            rows.append(row)
        rec["things"] = rows
        rec["_thing_masks"] = [kept.get(id(m), found.get(id(m))) for m in members]
        rec["scores"] = [min(row["score"] for row in rows if row["belongs"] and row["found"])] if kept else []
        if union is None or not union.any():
            rec.update(found=False, mask=None, confidence=0.0, area_px=0, area_share=0.0, fg_share=0.0, box=None)
            continue
        if grid:
            union = _snap_mask_to_grid(union, grid)
        soft = None
        for m in inside:
            if id(m) in kept and (one := masks[id(m)][1]) is not None:
                one = np.load(one) if isinstance(one, Path) else one.unpack_full() if isinstance(one, _SoftCrop) else np.asarray(one, np.float32)
                if taken := cut_by(m):
                    one = np.where(np.any(taken, axis=0), 0.0, one)
                soft = one if soft is None else np.maximum(soft, one)
        rec["found"] = True
        if detections is not None:
            detections[id(rec)] = [(rec["scores"][0], union, None)]         # what the caller joined is one thing
        made.append((min(where[id(m)] for m in members if id(m) in where), (rec, union, soft)))
    alone = [(where[id(row[0])], row) for row in resolved if not row[0].get("member")]
    return [row for _, row in sorted([*alone, *made], key=lambda pair: pair[0])], out_records


def separate_instances(part_mask, detections):
    """Disjoint instances of one part from its detections `(score, mask_bool, soft_prob | None)`.

    Rule: detections are clipped to the part's final mask. One that covers two or more others is a group and is
    dropped; one that lies inside another repeats it and is dropped (the larger stays; of two equals the better
    score). A pixel that several remaining detections claim goes to the one with the highest probability there, then
    to the better score. Returns (instances, facts): instances left to right as {"score", "mask", "soft"}; facts:
    {"overlap_px", "unassigned_px", "dropped": [{"score", "reason"}]}, where `unassigned_px` counts pixels of the
    part that no instance owns.
    """
    facts, gen = _iter_separate_instances(part_mask, detections)
    out = []
    for row in gen:
        if isinstance(row.get("soft"), _SoftCrop):
            row["soft"] = row["soft"].unpack_full()
        out.append(row)
    return out, facts


def calibrate_confidence(
    raw_scores: list[float],
    soft_prob=None,
    hard_mask=None,
    *,
    engine: str = "sam3",
) -> float:
    """Compute a calibrated `[0.0, 1.0]` per-part confidence estimate predicting expected IoU quality.

    Combines top detector/prompt grounding score with interior mask probability sharpness so
    uncertain/diffuse masks never claim near-1.0 confidence and raw SAM IoU predictions (>1.0)
    stay strictly calibrated inside `[0.0, 1.0]`.
    """
    import numpy as np

    if hard_mask is None:
        return 0.0
    hm = np.asarray(hard_mask, dtype=bool)
    bb = _mask_bbox_yx(hm)
    if bb is None:
        return 0.0
    top = float(max(raw_scores)) if raw_scores else 0.5
    top = max(0.0, min(1.0, top))

    sharpness = top
    if soft_prob is not None:
        y0, y1, x0, x1 = bb
        hm_sub = hm[y0:y1, x0:x1]
        if isinstance(soft_prob, _SoftCrop):
            sx0, sy0, sx1, sy1 = soft_prob.box
            if sx0 <= x0 and sy0 <= y0 and sx1 >= x1 and sy1 >= y1:
                sp_sub = np.clip(soft_prob.load_crop()[y0 - sy0:y1 - sy0, x0 - sx0:x1 - sx0], 0.0, 1.0)
            else:
                sp_sub = np.clip(soft_prob.unpack_full()[y0:y1, x0:x1], 0.0, 1.0)
        else:
            sp_sub = np.clip(np.asarray(soft_prob, dtype=np.float32)[y0:y1, x0:x1], 0.0, 1.0)
        interior_mean = float(sp_sub[hm_sub].mean())
        sharpness = max(0.0, min(1.0, (interior_mean - 0.5) * 2.0 * 0.35 + interior_mean * 0.65))

    if engine == "sam3":
        # SAM 3 raw score is presence_prob * query_prob (product of two probabilities); sqrt restores geometric-mean scale.
        conf = 0.52 * math.sqrt(top) + 0.48 * sharpness
    elif engine in ("grounded_sam2", "florence2_sam2", "vlmsam"):
        conf = 0.65 * top + 0.35 * sharpness
    elif engine == "sam2":
        conf = 0.80 * top + 0.20 * sharpness
    else:
        conf = 0.60 * top + 0.40 * sharpness
    return round(float(max(0.01, min(1.0, conf))), 4)


def finalize_mask_u8(hard_mask, soft_prob, *, mask_mode: str = "hard", alpha_float=None, feather: int = 0):
    """Convert `(hard_mask, soft_prob)` into a `uint8` `[0..255]` grayscale mask (`hard` or `soft`)."""
    import numpy as np

    hm = np.asarray(hard_mask, dtype=bool)
    bb = _mask_bbox_yx(hm)
    if bb is None:
        return np.zeros(hm.shape, dtype=np.uint8)
    y0, y1, x0, x1 = bb
    h, w = hm.shape
    out = np.zeros((h, w), dtype=np.uint8)
    if mask_mode == "hard":
        out[y0:y1, x0:x1] = hm[y0:y1, x0:x1].astype(np.uint8) * 255
        return out

    # Soft mode: evaluate morphology and distance transform strictly on the padded tight bbox (bit-exact with full canvas).
    from scipy.ndimage import binary_dilation, distance_transform_edt

    pad = max(3, int(feather) + 4)
    sy0, sy1 = max(0, y0 - pad), min(h, y1 + pad)
    sx0, sx1 = max(0, x0 - pad), min(w, x1 + pad)
    hm_sub = hm[sy0:sy1, sx0:sx1]

    if soft_prob is not None:
        if isinstance(soft_prob, _SoftCrop):
            cx0, cy0, cx1, cy1 = soft_prob.box
            if cx0 <= sx0 and cy0 <= sy0 and cx1 >= sx1 and cy1 >= sy1:
                sp_raw = soft_prob.load_crop()[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0]
            else:
                sp_raw = np.zeros((sy1 - sy0, sx1 - sx0), dtype=np.float32)
                ix0, iy0 = max(sx0, cx0), max(sy0, cy0)
                ix1, iy1 = min(sx1, cx1), min(sy1, cy1)
                if ix0 < ix1 and iy0 < iy1:
                    sp_raw[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = soft_prob.load_crop()[
                        iy0 - cy0:iy1 - cy0, ix0 - cx0:ix1 - cx0
                    ]
        else:
            sp_raw = np.asarray(soft_prob, dtype=np.float32)[sy0:sy1, sx0:sx1]
        sp = np.clip(sp_raw, 0.0, 1.0)
        # Normalize interior sigmoid plateau (> 0.5) to reach 1.0 while anchoring the 0.5 contour boundary.
        hi = max(0.58, float(np.percentile(sp[hm_sub], 85)))
        above = sp >= 0.5
        sp = np.where(above, 0.5 + 0.5 * np.clip((sp - 0.5) / max(0.08, hi - 0.5), 0.0, 1.0), sp)
        band = binary_dilation(hm_sub, iterations=pad)
        sp = np.where(band, sp, 0.0)
        sp = np.where(sp < (2.0 / 255.0), 0.0, sp)
    else:
        sp = hm_sub.astype(np.float32)

    if feather and feather > 0:
        dist_in = distance_transform_edt(hm_sub).astype(np.float32)
        t = np.clip(dist_in / float(feather + 1.0), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        sp = np.minimum(sp, smooth)

    if alpha_float is not None:
        # Preserve soft source alpha edges when the source image carries translucent matting.
        af = np.clip(np.asarray(alpha_float, dtype=np.float32)[sy0:sy1, sx0:sx1], 0.0, 1.0)
        if float(af[hm_sub].mean()) > 0.05:
            sp = np.minimum(sp, af)

    out[sy0:sy1, sx0:sx1] = np.rint(np.clip(sp, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


LABEL_PREVIEW_PALETTE = (
    (230, 57, 70),
    (42, 157, 143),
    (58, 134, 255),
    (255, 190, 11),
    (255, 0, 110),
    (131, 56, 236),
    (251, 86, 7),
    (6, 214, 160),
    (17, 138, 178),
    (239, 71, 111),
    (138, 201, 38),
    (255, 133, 161),
)


def render_label_preview(label_img, source_rgb=None):
    """Render a human-visible RGB overlay for a raw `uint8` label map (`0` = background, `1..255` = parts)."""
    import numpy as np
    from PIL import Image

    labels = np.asarray(label_img, dtype=np.uint8)
    table = np.zeros((256, 3), np.float32)
    for idx in range(1, 256):
        table[idx] = (LABEL_PREVIEW_PALETTE[idx - 1] if idx <= len(LABEL_PREVIEW_PALETTE) else
                      ((idx * 97 + 43) % 215 + 40, (idx * 53 + 113) % 215 + 40, (idx * 131 + 19) % 215 + 40))
    out = np.empty((*labels.shape[:2], 3), np.uint8)
    for c in range(3):              # one channel at a time: a large picture needs little memory
        base = (np.asarray(source_rgb)[..., c].astype(np.float32) * 0.45 + 140.0 * 0.55 if source_rgb is not None
                else np.full(labels.shape[:2], 32.0, np.float32))
        out[..., c] = np.clip(np.rint(np.where(labels > 0, base * 0.35 + table[labels, c] * 0.65, base)), 0, 255)
    return Image.fromarray(out, mode="RGB")


# ---------------------------------------------------------------------------
# 4. General 2D layer-order inference (over / under) & overlap resolution
# ---------------------------------------------------------------------------

def image_facts(rgba_arr, fg=None, *, grid_step: int = 1) -> dict:
    """Measured input facts a caller can use to choose prompts (no presets are applied from them).

    `ink_paper_share`: share of foreground pixels that are neutral (RGB channel spread <= 24) and
    either light (all channels >= 200) or dark (all <= 70), i.e. ink on paper. Near 1.0 means parts
    differ only by outlines, where text-only grounding is least reliable while box and point prompts
    are not affected (segment bench: outline-only cases score >= 0.8, coloured cases mostly < 0.5).
    `pixel_grid`: detected nearest-neighbour cell size (1 when none; hard masks snap to it).
    """
    import numpy as np

    arr = np.asarray(rgba_arr)
    rgb = arr[..., :3].astype(np.int16)
    neutral = (rgb.max(-1) - rgb.min(-1)) <= 24
    ink_paper = neutral & ((rgb.min(-1) >= 200) | (rgb.max(-1) <= 70))
    sel = np.asarray(fg, dtype=bool) if fg is not None and np.asarray(fg).any() else np.ones(neutral.shape, bool)
    if arr.shape[-1] == 4 and (sel & (arr[..., 3] >= 128)).any():
        sel = sel & (arr[..., 3] >= 128)
    return {"ink_paper_share": round(float(ink_paper[sel].mean()), 4), "pixel_grid": int(grid_step)}


def _snap_mask_to_grid(mask_bool, style):
    """Majority-snap a boolean mask onto the measured cells of a pixel-art picture without erasing small parts."""
    import numpy as np
    import pixel_layers

    m = np.asarray(mask_bool, dtype=bool)
    if not style or not m.any():
        return m
    snapped = pixel_layers.Cells(style, m.shape).most(m)
    return snapped if snapped.any() else m


def _mask_bbox_yx(mask_bool) -> tuple[int, int, int, int] | None:
    """Fast 1D-projected `(y0, y1, x0, x1)` half-open bounding box without allocating 2D `nonzero` arrays."""
    import numpy as np

    rows = np.flatnonzero(np.any(mask_bool, axis=1))
    if len(rows) == 0:
        return None
    cols = np.flatnonzero(np.any(mask_bool, axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _fast_box_closing(mask_bool, radius: int):
    """Exact separable 1D box morphological closing (`O(N)` independent of `radius`, bit-identical to 2D square closing)."""
    import numpy as np
    from scipy.ndimage import maximum_filter, minimum_filter

    r = int(radius)
    if r <= 0:
        return mask_bool
    k = 2 * r + 1
    padded = np.pad(mask_bool, r, mode="constant", constant_values=False)
    dil = maximum_filter(padded, size=k, mode="constant", cval=False)
    return minimum_filter(dil, size=k, mode="constant", cval=False)[r:-r, r:-r]


def _convex_hull_mask(mask_bool):
    """Fast 2D binary convex hull of `mask_bool` via boundary contour points."""
    import numpy as np
    from scipy.ndimage import binary_erosion

    edge = mask_bool & ~binary_erosion(mask_bool)
    ys, xs = np.nonzero(edge if edge.any() else mask_bool)
    if len(xs) < 3:
        return mask_bool.copy()
    try:
        import cv2
        pts = np.stack([xs, ys], axis=1).astype(np.int32)
        hull = cv2.convexHull(pts)
        out = np.zeros(mask_bool.shape, dtype=np.uint8)
        cv2.fillConvexPoly(out, hull, 1)
        return out.astype(bool)
    except ImportError:
        out = np.zeros_like(mask_bool)
        out[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] = True
        return out


def infer_pairwise_occlusion(
    mask_a,
    mask_b,
    *,
    spec_a: dict | None = None,
    spec_b: dict | None = None,
    rgb=None,
    grad_full=None,
    other_mask=None,
    filled_a=None,
    filled_b=None,
    bbox_a: tuple[int, int, int, int] | None = None,
    bbox_b: tuple[int, int, int, int] | None = None,
) -> tuple[float, str]:
    """Score whether part B lies OVER part A (`score > 0` => B over A; `score < 0` => A over B).

    Uses domain-free 2D occlusion geometry and image boundary/appearance evidence:
    1. Explicit caller `layer` integers (authoritative).
    2. Generic linguistic `over*`/`outer *` vs `under*`/`inner *` modifiers.
    3. Raw and hole-filled containment (`fill_holes(A)` encloses `B` => `B` sits on/over `A`).
    4. Visible interior boundary gradient (`edge(B) & interior(A)` vs `edge(A) & interior(B)`)
       and local overlap pixel appearance ownership when raw predicted masks overlap.
    5. Thickness-normalized multi-scale T-junction continuation (`U_win(M)[triple] / base_free_edge(M)`),
       invariant to part width so thin rods, poles, straps and fronds are not outvoted by wide bodies.
    6. Local-scale separable box-closing dent asymmetry (amodal completion of concave bites).
    7. Full-frame top-border and 3-edge bottom-plane backdrop priors.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, sobel, uniform_filter

    sa_spec = spec_a or {}
    sb_spec = spec_b or {}
    la = sa_spec.get("layer")
    lb = sb_spec.get("layer")
    if la is not None and lb is not None and la != lb:
        return (10.0 if lb > la else -10.0), "explicit_layer"

    ma_full = np.asarray(mask_a, dtype=bool)
    mb_full = np.asarray(mask_b, dtype=bool)
    ba = bbox_a if bbox_a is not None else _mask_bbox_yx(ma_full)
    bb = bbox_b if bbox_b is not None else _mask_bbox_yx(mb_full)
    if ba is None or bb is None:
        return 0.0, "empty"
    ay0, ay1, ax0, ax1 = ba
    by0, by1, bx0, bx1 = bb
    area_a = int(ma_full[ay0:ay1, ax0:ax1].sum())
    area_b = int(mb_full[by0:by1, bx0:bx1].sum())
    if area_a == 0 or area_b == 0:
        return 0.0, "empty"

    full_h, full_w = ma_full.shape
    pb_y = max(4, min(12, full_h // 36))
    pb_x = max(4, min(12, full_w // 36))
    a_top_cov = float(ma_full[:pb_y, :].any(axis=0).mean())
    b_top_cov = float(mb_full[:pb_y, :].any(axis=0).mean())
    a_bot_cov = float(ma_full[-pb_y:, :].any(axis=0).mean())
    b_bot_cov = float(mb_full[-pb_y:, :].any(axis=0).mean())
    a_left_cov = float(ma_full[:, :pb_x].any(axis=1).mean())
    b_left_cov = float(mb_full[:, :pb_x].any(axis=1).mean())
    a_right_cov = float(ma_full[:, -pb_x:].any(axis=1).mean())
    b_right_cov = float(mb_full[:, -pb_x:].any(axis=1).mean())
    a_top = a_top_cov >= 0.45 and a_bot_cov < 0.05
    b_top = b_top_cov >= 0.45 and b_bot_cov < 0.05
    a_bot_plane = a_bot_cov >= 0.75 and a_left_cov >= 0.12 and a_right_cov >= 0.12 and not a_top
    b_bot_plane = b_bot_cov >= 0.75 and b_left_cov >= 0.12 and b_right_cov >= 0.12 and not b_top

    cues: list[tuple[float, str]] = []

    # Scale proximity and overlap pixel gates with the longer canvas side (tuned at 1024 px).
    sc = max(1.0, max(full_h, full_w) / 1024.0)
    near_px = round(3 * sc)
    # Fast 1D bbox proximity reject before touching 2D arrays.
    boxes_near = (ay0 - near_px < by1) and (by0 - near_px < ay1) and (ax0 - near_px < bx1) and (bx0 - near_px < ax1)
    iy0, iy1 = max(ay0, by0), min(ay1, by1)
    ix0, ix1 = max(ax0, bx0), min(ax1, bx1)
    raw_ov = int((ma_full[iy0:iy1, ix0:ix1] & mb_full[iy0:iy1, ix0:ix1]).sum()) if (iy0 < iy1 and ix0 < ix1) else 0

    # Cue 1: explicit caller stratum field ("front" or "back"), never English prefixes.
    sa_s, sb_s = _stratum_of(sa_spec), _stratum_of(sb_spec)
    a_over, a_under = sa_s == "front", sa_s == "back"
    b_over, b_under = sb_s == "front", sb_s == "back"
    if (b_over and a_under) or (b_over and not a_over and raw_ov > 0):
        cues.append((3.0 if a_under else 1.2, "stratum"))
    elif (a_over and b_under) or (a_over and not b_over and raw_ov > 0):
        cues.append((-3.0 if b_under else -1.2, "stratum"))

    if not boxes_near:
        return sum(w for w, _ in cues), (cues[0][1] if cues else "disjoint")

    # Crop to padded union bbox so local parts on 2K canvases evaluate in sub-millisecond time.
    pad = round(24 * sc)
    cy0, cy1 = max(0, min(ay0, by0) - pad), min(full_h, max(ay1, by1) + pad)
    cx0, cx1 = max(0, min(ax0, bx0) - pad), min(full_w, max(ax1, bx1) + pad)
    ma = ma_full[cy0:cy1, cx0:cx1]
    mb = mb_full[cy0:cy1, cx0:cx1]

    # Check if A and B overlap or touch within scaled margin (3 px at 1024 px).
    if raw_ov == 0:
        da = binary_dilation(ma, iterations=near_px)
        db = binary_dilation(mb, iterations=near_px)
        if not (da & db).any():
            return sum(w for w, _ in cues), (cues[0][1] if cues else "disjoint")

    # Cue 2: closed-hole & per-connected-component open-pocket convex-hull containment.
    from scipy.ndimage import label as _cc_label

    lbl_a, num_a = _cc_label(ma)
    if num_a <= 1:
        touch_a = ma
    else:
        t_ids_a = np.unique(lbl_a[binary_dilation(mb, iterations=4)])
        t_ids_a = t_ids_a[t_ids_a > 0]
        touch_a = np.isin(lbl_a, t_ids_a) if len(t_ids_a) else np.zeros_like(ma)
    touch_area_a = int(touch_a.sum())

    lbl_b, num_b = _cc_label(mb)
    if num_b <= 1:
        touch_b = mb
    else:
        t_ids_b = np.unique(lbl_b[binary_dilation(ma, iterations=4)])
        t_ids_b = t_ids_b[t_ids_b > 0]
        touch_b = np.isin(lbl_b, t_ids_b) if len(t_ids_b) else np.zeros_like(mb)
    touch_area_b = int(touch_b.sum())

    fa = filled_a[cy0:cy1, cx0:cx1] if filled_a is not None else binary_fill_holes(ma)
    fb = filled_b[cy0:cy1, cx0:cx1] if filled_b is not None else binary_fill_holes(mb)
    enc_b_in_a = float((fa & mb).sum()) / float(area_b) if touch_area_a > 1.20 * area_b else 0.0
    enc_a_in_b = float((fb & ma).sum()) / float(area_a) if touch_area_b > 1.20 * area_a else 0.0
    ha_touch = _convex_hull_mask(touch_a) if (enc_b_in_a < 0.65 and touch_area_a > 0 and not b_top and not b_bot_plane) else None
    hb_touch = _convex_hull_mask(touch_b) if (enc_a_in_b < 0.65 and touch_area_b > 0 and not a_top and not a_bot_plane) else None
    henc_b = float((ha_touch & mb).sum()) / float(area_b) if ha_touch is not None else 0.0
    henc_a = float((hb_touch & ma).sum()) / float(area_a) if hb_touch is not None else 0.0
    hull_touch_a = int(ha_touch.sum()) if ha_touch is not None else touch_area_a
    hull_touch_b = int(hb_touch.sum()) if hb_touch is not None else touch_area_b

    if enc_b_in_a < 0.65 and ha_touch is not None:
        if (touch_area_a >= 2.0 * area_b and henc_b >= 0.80) or (hull_touch_a >= 1.20 * area_b and henc_b >= 0.82 and henc_b > henc_a + 0.45):
            enc_b_in_a = max(enc_b_in_a, 0.88 * henc_b)
    if enc_a_in_b < 0.65 and hb_touch is not None:
        if (touch_area_b >= 2.0 * area_a and henc_a >= 0.80) or (hull_touch_b >= 1.20 * area_a and henc_a >= 0.82 and henc_a > henc_b + 0.45):
            enc_a_in_b = max(enc_a_in_b, 0.88 * henc_a)

    has_containment = False
    if enc_b_in_a >= 0.60 and max(touch_area_a, hull_touch_a) > 1.20 * area_b and enc_b_in_a > enc_a_in_b + 0.20:
        cues.append((3.6 * (enc_b_in_a - enc_a_in_b), "containment"))
        has_containment = True
    elif enc_a_in_b >= 0.60 and max(touch_area_b, hull_touch_b) > 1.20 * area_a and enc_a_in_b > enc_b_in_a + 0.20:
        cues.append((-3.6 * (enc_a_in_b - enc_b_in_a), "containment"))
        has_containment = True

    # Cue 3: Image-level visible boundary gradient & overlap appearance ownership on genuine interior overlaps
    has_interior_overlap = False
    min_ov = round(16 * sc * sc)
    if rgb is not None and raw_ov >= min_ov:
        inter_crop = ma & mb
        if other_mask is not None:
            inter_vis = inter_crop & ~other_mask[cy0:cy1, cx0:cx1]
        else:
            inter_vis = inter_crop
        inter_perim = int((inter_crop & ~binary_erosion(inter_crop, iterations=1)).sum())
        avg_thick = float(raw_ov) / float(max(1, inter_perim))
        inter_inner = binary_erosion(inter_vis, iterations=1)
        if int(inter_inner.sum()) >= round(8 * sc * sc) and avg_thick >= 1.45 * sc:
            occ_other = other_mask[cy0:cy1, cx0:cx1] if other_mask is not None else np.zeros_like(ma)
            only_a_crop = ma & ~binary_dilation(mb, iterations=1) & ~occ_other
            only_b_crop = mb & ~binary_dilation(ma, iterations=1) & ~occ_other
            rgb_crop = np.asarray(rgb[cy0:cy1, cx0:cx1], dtype=np.float32)
            distinct_colour = False
            med_a = med_b = None
            if int(only_a_crop.sum()) >= 12 and int(only_b_crop.sum()) >= 12:
                ring = binary_dilation(inter_crop, iterations=round(12 * sc))
                ca_pts = rgb_crop[only_a_crop & ring] if int((only_a_crop & ring).sum()) >= 8 else rgb_crop[only_a_crop]
                cb_pts = rgb_crop[only_b_crop & ring] if int((only_b_crop & ring).sum()) >= 8 else rgb_crop[only_b_crop]
                med_a = np.median(ca_pts, axis=0)
                med_b = np.median(cb_pts, axis=0)
                distinct_colour = float(np.linalg.norm(med_a - med_b)) >= 14.0

            if distinct_colour:
                has_interior_overlap = True
                if grad_full is not None:
                    grad_crop = grad_full[cy0:cy1, cx0:cx1]
                else:
                    gy0, gy1 = max(0, cy0 - 1), min(full_h, cy1 + 1)
                    gx0, gx1 = max(0, cx0 - 1), min(full_w, cx1 + 1)
                    rgb_pad = np.asarray(rgb[gy0:gy1, gx0:gx1], dtype=np.float32)
                    gx = np.max(np.abs(sobel(rgb_pad, axis=1)), axis=-1)
                    gy = np.max(np.abs(sobel(rgb_pad, axis=0)), axis=-1)
                    grad_crop = np.hypot(gx, gy)[cy0 - gy0 : cy1 - gy0, cx0 - gx0 : cx1 - gx0]

                ea_in_b = (ma & ~binary_erosion(ma)) & binary_erosion(mb, iterations=1) & ~occ_other
                eb_in_a = (mb & ~binary_erosion(mb)) & binary_erosion(ma, iterations=1) & ~occ_other
                if int(ea_in_b.sum()) >= 3 and int(eb_in_a.sum()) >= 3:
                    ga = float(grad_crop[binary_dilation(ea_in_b, iterations=1)].mean())
                    gb = float(grad_crop[binary_dilation(eb_in_a, iterations=1)].mean())
                    denom = max(8.0, ga + gb)
                    if abs(gb - ga) / denom >= 0.04:
                        cues.append((5.0 * (gb - ga) / denom, "visible_boundary"))

                ci_pts = rgb_crop[inter_inner]
                da_c = float(np.median(np.linalg.norm(ci_pts - med_a, axis=-1)))
                db_c = float(np.median(np.linalg.norm(ci_pts - med_b, axis=-1)))
                if abs(da_c - db_c) / max(12.0, da_c + db_c) >= 0.04:
                    cues.append((6.0 * (da_c - db_c) / max(12.0, da_c + db_c), "overlap_appearance"))

    # Optional integer stride when BOTH parts are large on a >384 px crop (keeps tiny parts at 1:1 full resolution).
    ch, cw = ma.shape
    stride = 1
    if max(ch, cw) > 384 and min(area_a, area_b) >= 600:
        stride = (max(ch, cw) + 383) // 384
        ma_w = ma[::stride, ::stride]
        mb_w = mb[::stride, ::stride]
    else:
        ma_w = ma
        mb_w = mb

    area_aw = max(1, int(ma_w.sum()))
    area_bw = max(1, int(mb_w.sum()))
    inter = ma_w & mb_w
    core_a = ma_w & ~mb_w if int((ma_w & ~mb_w).sum()) >= 0.12 * area_aw else ma_w
    core_b = mb_w & ~ma_w if int((mb_w & ~ma_w).sum()) >= 0.12 * area_bw else mb_w

    # Cue 4: Locally thickness-normalized multi-scale T-junction continuation (only when not enclosed or overlapping internally).
    h, w = ma_w.shape
    ext = ~(core_a | core_b | inter)
    tj_contact = binary_dilation(core_a, iterations=2) & binary_dilation(core_b, iterations=2)
    tj_ext = binary_dilation(ext, iterations=2)
    triple = tj_contact & tj_ext
    b_margin = max(1, 3 // stride)
    if cy0 == 0 and h > b_margin * 2:
        triple[:b_margin, :] = False
    if cy1 == full_h and h > b_margin * 2:
        triple[-b_margin:, :] = False
    if cx0 == 0 and w > b_margin * 2:
        triple[:, :b_margin] = False
    if cx1 == full_w and w > b_margin * 2:
        triple[:, -b_margin:] = False

    not_backdrop = not (a_top or a_bot_plane or b_top or b_bot_plane)
    ha_c = _convex_hull_mask(core_a) if not_backdrop else None
    hb_c = _convex_hull_mask(core_b) if not_backdrop else None
    sol_a = float(core_a.sum()) / max(1.0, float(ha_c.sum())) if ha_c is not None else 1.0
    sol_b = float(core_b.sum()) / max(1.0, float(hb_c.sum())) if hb_c is not None else 1.0

    if int(triple.sum()) >= 3 and not has_containment and not has_interior_overlap:
        local_zone = binary_dilation(tj_contact, iterations=max(8, 22 // stride))
        edge_a_free = (core_a & ~binary_erosion(core_a)) & ~binary_dilation(core_b, iterations=4)
        edge_b_free = (core_b & ~binary_erosion(core_b)) & ~binary_dilation(core_a, iterations=4)
        ea_loc = edge_a_free & local_zone
        eb_loc = edge_b_free & local_zone
        ea_ref = ea_loc if int(ea_loc.sum()) >= 6 else edge_a_free
        eb_ref = eb_loc if int(eb_loc.sum()) >= 6 else edge_b_free
        fa_f = core_a.astype(np.float32)
        fb_f = core_b.astype(np.float32)
        fe_f = ext.astype(np.float32)
        diffs = []
        for win in (7, 13, 21):
            if min(h, w) <= win:
                continue
            ua = uniform_filter(fa_f, size=win, mode="nearest")
            ub = uniform_filter(fb_f, size=win, mode="nearest")
            ue = uniform_filter(fe_f, size=win, mode="nearest")
            base_a = float(np.median(ua[ea_ref])) if int(ea_ref.sum()) >= 6 else 0.48
            base_b = float(np.median(ub[eb_ref])) if int(eb_ref.sum()) >= 6 else 0.48
            base_a = max(0.08, min(0.55, base_a))
            base_b = max(0.08, min(0.55, base_b))
            valid = triple & (ue >= 0.08)
            if valid.any():
                ra = np.clip(ua[valid] / base_a, 0.0, 1.3)
                rb = np.clip(ub[valid] / base_b, 0.0, 1.3)
                diffs.append(float((rb - ra).mean()))
        if diffs:
            tj_diff = float(sum(diffs) / len(diffs))
            perim_a = float((core_a & ~binary_erosion(core_a)).sum())
            perim_b = float((core_b & ~binary_erosion(core_b)).sum())
            iso_a = (perim_a * perim_a) / float(max(1.0, 4.0 * math.pi * int(core_a.sum())))
            iso_b = (perim_b * perim_b) / float(max(1.0, 4.0 * math.pi * int(core_b.sum())))
            if min(sol_a, sol_b) < 0.60 and max(iso_a, iso_b) > 4.0:
                serration_damp = 0.0
            else:
                serration_damp = 1.0 / (1.0 + max(0.0, max(iso_a, iso_b) - 3.2) / 2.2)
            if abs(tj_diff) >= 0.02 and serration_damp > 0.0:
                cues.append((tj_diff * 4.5 * serration_damp, "t_junction"))

    # Cue 4b: Border contour complexity ownership (the front object owns the shared occlusion contour).
    if not_backdrop and not has_containment:
        ea_1 = core_a & ~binary_erosion(core_a)
        eb_1 = core_b & ~binary_erosion(core_b)
        shared_a = ea_1 & binary_dilation(core_b, iterations=2)
        shared_b = eb_1 & binary_dilation(core_a, iterations=2)
        free_a = ea_1 & ~binary_dilation(core_b, iterations=5)
        free_b = eb_1 & ~binary_dilation(core_a, iterations=5)
        if int(free_a.sum()) >= 25 and int(free_b.sum()) >= 25 and int(shared_a.sum()) >= 15 and int(shared_b.sum()) >= 15:
            da_dens = uniform_filter(ea_1.astype(np.float32), size=11, mode="nearest")
            db_dens = uniform_filter(eb_1.astype(np.float32), size=11, mode="nearest")
            fa_d = float(np.mean(da_dens[free_a]))
            fb_d = float(np.mean(db_dens[free_b]))
            if abs(fa_d - fb_d) >= 0.014:
                d_sh = 0.5 * (float(np.mean(da_dens[shared_a])) + float(np.mean(db_dens[shared_b])))
                own_diff = abs(d_sh - fa_d) - abs(d_sh - fb_d)
                if abs(own_diff) >= 0.004:
                    cues.append((own_diff * 24.0, "border_ownership"))

    # Cue 5: Local-scale separable box-closing + solid convex-hull silhouette dent intrusion.
    min_area = float(max(1, min(int(core_a.sum()), int(core_b.sum()))))
    r_close = max(3, min(11, int(round(0.08 * math.sqrt(min_area)))))
    ca = _fast_box_closing(core_a, r_close)
    cb = _fast_box_closing(core_b, r_close)
    close_b_into_a = float(((ca & ~core_a) & core_b).sum()) / min_area
    close_a_into_b = float(((cb & ~core_b) & core_a).sum()) / min_area
    dent_asym = close_b_into_a - close_a_into_b
    if not_backdrop and ha_c is not None and hb_c is not None:
        if min(sol_a, sol_b) >= 0.60:
            hb_in_a = float(((ha_c & ~core_a) & core_b).sum()) / min_area
            ha_in_b = float(((hb_c & ~core_b) & core_a).sum()) / min_area
            dent_asym = 0.45 * dent_asym + 0.55 * (hb_in_a - ha_in_b)
        elif min(sol_a, sol_b) < 0.58:
            dent_asym *= 0.25
    if abs(dent_asym) >= 0.015:
        cues.append((dent_asym * 3.4, "amodal_dent"))

    # Cue 6: Frame-spanning top-sky and 3-edge bottom-plane backdrop priors.
    if a_top and not b_top:
        cues.append((2.4, "top_backdrop"))
    elif b_top and not a_top:
        cues.append((-2.4, "top_backdrop"))
    if a_bot_plane and not b_bot_plane and not b_top:
        cues.append((2.2, "bottom_backdrop"))
    elif b_bot_plane and not a_bot_plane and not a_top:
        cues.append((-2.2, "bottom_backdrop"))

    score = float(sum(w for w, _ in cues))
    same_sign = [t for t in cues if t[0] * score > 0]
    dominant = max(same_sign or cues, key=lambda t: abs(t[0]))[1] if cues else "tie_area"
    if abs(score) < 1e-4 and area_a != area_b:
        # Mild deterministic tie-break: smaller detail draws over larger background mass.
        score = 0.05 if area_b < area_a else -0.05
        dominant = "tie_smaller_over_larger"
    return score, dominant


def infer_layer_order(items: list[tuple[dict, object]], *, rgb=None) -> tuple[dict[str, int], list[dict]]:
    """Assign back-to-front integer layers `0..N-1` (`0` = backmost/under, higher = frontmost/over).

    Returns `(layer_by_id, overlap_relations)` where `overlap_relations` lists pairwise
    `{"over": id_hi, "under": id_lo, "overlap_px": int, "contact_px": int, "score": float, "cue": str}`.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_fill_holes, sobel

    n = len(items)
    if n == 0:
        return {}, []
    if n == 1:
        pid = items[0][0]["id"]
        exp = items[0][0].get("layer")
        return {pid: int(exp) if exp is not None else 0}, []
    ids = [spec["id"] for spec, _ in items]
    masks = [np.asarray(m, dtype=bool) for _, m in items]
    specs = [spec for spec, _ in items]
    # Sobel gradient is computed lazily on the 1-px padded pair crop inside infer_pairwise_occlusion
    # (bit-identical to full-image sobel, skipping 100% of sobel work for non-overlapping pairs).
    grad_full = None

    # Build weighted pairwise preference graph: edge u -> v means u (under) < v (over).
    net_win = {pid: 0.0 for pid in ids}
    edges: list[tuple[float, str, str, dict]] = []
    bboxes = [_mask_bbox_yx(m) for m in masks]
    # Compute filled and dilated masks lazily only for masks that have at least one nearby partner.
    filled: list[object] = [None] * n
    dilated: list[object] = [None] * n

    def _get_filled_dilated(idx: int):
        if filled[idx] is not None:
            return filled[idx], dilated[idx]
        m = masks[idx]
        b = bboxes[idx]
        if b is None:
            filled[idx] = m
            dilated[idx] = m
        else:
            fh, fw = m.shape
            py0, py1 = max(0, b[0] - 3), min(fh, b[1] + 3)
            px0, px1 = max(0, b[2] - 3), min(fw, b[3] + 3)
            fm = np.zeros_like(m)
            dm = np.zeros_like(m)
            sub = m[py0:py1, px0:px1]
            fm[py0:py1, px0:px1] = binary_fill_holes(sub)
            dm[py0:py1, px0:px1] = binary_dilation(sub, iterations=2)
            filled[idx] = fm
            dilated[idx] = dm
        return filled[idx], dilated[idx]

    for i in range(n):
        bi = bboxes[i]
        for j in range(i + 1, n):
            bj = bboxes[j]
            has_explicit = specs[i].get("layer") is not None and specs[j].get("layer") is not None
            if bi is None or bj is None:
                continue
            iy0, iy1 = max(bi[0], bj[0]), min(bi[1], bj[1])
            ix0, ix1 = max(bi[2], bj[2]), min(bi[3], bj[3])
            near = (bi[0] - 3 < bj[1]) and (bj[0] - 3 < bi[1]) and (bi[2] - 3 < bj[3]) and (bj[2] - 3 < bi[3])
            if not near and not has_explicit:
                continue
            ov_px = int((masks[i][iy0:iy1, ix0:ix1] & masks[j][iy0:iy1, ix0:ix1]).sum()) if (iy0 < iy1 and ix0 < ix1) else 0
            cy0, cy1 = max(0, iy0 - 3), min(masks[i].shape[0], iy1 + 3)
            cx0, cx1 = max(0, ix0 - 3), min(masks[i].shape[1], ix1 + 3)
            fi, di = _get_filled_dilated(i)
            fj, dj = _get_filled_dilated(j)
            ct_px = int((di[cy0:cy1, cx0:cx1] & dj[cy0:cy1, cx0:cx1]).sum()) if (cy0 < cy1 and cx0 < cx1) else 0
            if ct_px == 0 and not has_explicit:
                continue
            other_m = None
            if ov_px >= 16 and n >= 3:
                other_m = np.zeros_like(masks[i])
                for k_idx in range(n):
                    if k_idx != i and k_idx != j and bboxes[k_idx] is not None:
                        other_m[iy0:iy1, ix0:ix1] |= masks[k_idx][iy0:iy1, ix0:ix1]
            sc, cue = infer_pairwise_occlusion(
                masks[i],
                masks[j],
                spec_a=specs[i],
                spec_b=specs[j],
                rgb=rgb,
                grad_full=grad_full,
                other_mask=other_m,
                filled_a=fi,
                filled_b=fj,
                bbox_a=bi,
                bbox_b=bj,
            )
            if abs(sc) < 1e-9:
                continue
            if sc > 0:
                under_id, over_id, weight = ids[i], ids[j], sc
            else:
                under_id, over_id, weight = ids[j], ids[i], -sc
            net_win[over_id] += weight
            net_win[under_id] -= weight
            rec = {
                "over": over_id,
                "under": under_id,
                "overlap_px": ov_px,
                "contact_px": ct_px,
                "score": round(weight, 4),
                "cue": cue,
            }
            edges.append((weight, under_id, over_id, rec))

    # Greedy maximum-weight DAG (feedback arc removal: accept strongest edges first, skip cycle-creating ones).
    edges.sort(key=lambda e: -e[0])
    adj: dict[str, set[str]] = {pid: set() for pid in ids}
    kept_relations: list[dict] = []

    def _reachable(src: str, dst: str) -> bool:
        stack = [src]
        vis = set()
        while stack:
            cur = stack.pop()
            if cur == dst:
                return True
            for nxt in adj[cur]:
                if nxt not in vis:
                    vis.add(nxt)
                    stack.append(nxt)
        return False

    for weight, u, v, rec in edges:
        if not _reachable(v, u):
            adj[u].add(v)
            kept_relations.append(rec)

    # Topological level assignment honouring explicit `layer` anchors where supplied.
    explicit_layers = {s["id"]: s["layer"] for s in specs if s.get("layer") is not None}
    area_by_id = {ids[i]: int(masks[i].sum()) for i in range(n)}
    in_deg = {pid: 0 for pid in ids}
    for u in ids:
        for v in adj[u]:
            in_deg[v] += 1

    ready = [pid for pid, deg in in_deg.items() if deg == 0]
    topo: list[str] = []
    while ready:
        ready.sort(key=lambda pid: (explicit_layers.get(pid, 0), net_win[pid], -area_by_id[pid]))
        cur = ready.pop(0)
        topo.append(cur)
        for nxt in adj[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
    for pid in ids:
        if pid not in topo:
            topo.append(pid)

    layers: dict[str, int] = {}
    for rank_idx, pid in enumerate(topo):
        base = explicit_layers[pid] if pid in explicit_layers else rank_idx
        for prev in ids:
            if pid in adj[prev] and prev in layers:
                base = max(base, layers[prev] + 1)
        layers[pid] = int(base)

    # Ensure distinct back-to-front total ordering when tied parts overlap/touch.
    ordered_ids = sorted(ids, key=lambda pid: (layers[pid], net_win[pid], -area_by_id[pid]))
    if not explicit_layers:
        layers = {pid: idx for idx, pid in enumerate(ordered_ids)}

    kept_relations.sort(key=lambda r: (-r["overlap_px"], -r["contact_px"], r["under"], r["over"]))
    return layers, kept_relations


def separate_over_under(items: list[tuple[dict, object]]) -> list[tuple[dict, object]]:
    """Enforce visible-pixel disjointness between explicit front and back stratum parts."""
    import numpy as np

    overs = [i for i, (el, _) in enumerate(items) if _stratum_of(el) == "front"]
    unders = [i for i, (el, _) in enumerate(items) if _stratum_of(el) == "back"]
    if not overs or not unders:
        return items

    masks = [np.asarray(m, dtype=bool) if m is not None else None for _, m in items]
    for oi in overs:
        mo = masks[oi]
        if mo is None or not mo.any():
            continue
        updated = mo.copy()
        for ui in unders:
            mu = masks[ui]
            if mu is None or not mu.any():
                continue
            inter = int((updated & mu).sum())
            rem = int((updated & ~mu).sum())
            if inter >= 0.50 * int(mu.sum()) and rem >= 0.15 * int(updated.sum()):
                updated = updated & ~mu
        masks[oi] = updated
    return [(items[i][0], masks[i]) for i in range(len(items))]


def measure_strata(items, rgb, depth=None, *, coincident=()):
    """Use the layer line's votes on still-shared pixels. Keep unresolved masks and ask once per pair."""
    import numpy as np
    from layer_build import RING, region_votes
    from layer_own import box

    masks = [np.asarray(m, dtype=bool) for _, m in items]
    if not masks:
        return [], []
    count = None
    if len(masks) > 2:
        # Only whether fewer than three parts claim a pixel matters.
        count = np.zeros(masks[0].shape, np.uint8)
        for mask in masks:
            count += mask & (count < 3)
    out, questions = list(masks), []
    remaining = [np.count_nonzero(m) for m in masks]
    bounds = [box(m) for m in masks]
    identifiers = [{s.get("name"), s.get("id")} - {None} for s, _ in items]
    for i, (a, _) in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j][0]
            if a.get("parent") in identifiers[j] or b.get("parent") in identifiers[i]:
                continue
            x0, y0 = (max(bounds[i][k], bounds[j][k]) for k in (0, 1))
            x1, y1 = (min(bounds[i][k], bounds[j][k]) for k in (2, 3))
            if x0 >= x1 or y0 >= y1:
                continue
            at = np.s_[y0:y1, x0:x1]
            shared = out[i][at] & out[j][at]
            if not shared.any():
                continue
            if i not in coincident and j not in coincident and not np.array_equal(masks[i], masks[j]):
                win = np.s_[max(0, y0-RING):y1+RING, max(0, x0-RING):x1+RING]
                one, two = masks[i][win], masks[j][win]
                candidates = region_votes(rgb[win], one, two, cue="edge")
                if depth is not None:
                    other = region_votes(rgb[win], one, two, depth=depth[win], cue="colour")
                    candidates = [{**e, "front": None if e["front"] and d["front"] and e["front"] != d["front"]
                                   else e["front"] or d["front"]} for e, d in zip(candidates, other)]
                for v in candidates:
                    if v["front"] is None:
                        continue
                    k = j if v["front"] == "a" else i
                    cut = v["mask"] & out[k][win]
                    if count is not None:
                        cut &= count[win] == 2
                    area = np.count_nonzero(cut)
                    if 0 < area < remaining[k]:
                        if out[k] is masks[k]:
                            out[k] = masks[k].copy()
                        out[k][win] &= ~cut
                        remaining[k] -= area
            unresolved = out[i][at] & out[j][at]
            if unresolved.any():
                xx, yy, xx1, yy1 = box(unresolved)
                names = [a.get("name") or a["id"], b.get("name") or b["id"]]
                titles = [f"{r['desc']} ({name})" if r.get("desc") and r["desc"] != name else name
                          for r, name in zip((a, b), names)]
                questions.append({"about": names, "why": "order", "at": [x0+xx, y0+yy, x0+xx1, y0+yy1],
                                  "ask": f"Which is in front here, {titles[0]} or {titles[1]}? Give their stratum fields.",
                                  "choices": names, "took": "kept both masks"})
    return out, questions


def resolve_overlaps(
    items: list[tuple[dict, object, object]],
    layers: dict[str, int],
    *,
    mode: str = "over_under",
    rgb=None,
    depth=None,
    questions=None,
) -> list[tuple[dict, object, object]]:
    """Apply `overlap` mode (`'allow'`, `'over_under'`, or `'disjoint'`) to `(spec, hard_mask, soft_prob)` triples."""
    import numpy as np

    if mode not in OVERLAP_MODES:
        raise ValueError(f"overlap must be one of {list(OVERLAP_MODES)}, got {mode!r}")
    if mode == "allow" or len(items) <= 1:
        return items

    if mode == "over_under":
        paired = separate_over_under([(spec, hm) for spec, hm, _ in items])
        if rgb is not None:
            from layer_own import box

            # A declared cut can change one of two initially identical masks.
            # Such a cut does not supply new image evidence for either label.
            bounds = [box(hm) for _, hm, _ in items]
            coincident = set()
            for i, (_, one, _) in enumerate(items):
                for j in range(i + 1, len(items)):
                    if bounds[i] == bounds[j] and np.array_equal(one, items[j][1]):
                        coincident.update((i, j))
            masks, unanswered = measure_strata(paired, rgb, depth, coincident=coincident)
            if questions is not None:
                questions.extend(unanswered)
            paired = zip((spec for spec, _ in paired), masks)
        out = []
        for (_, hm_new), (spec, hm_old, sp) in zip(paired, items):
            if sp is not None and not np.array_equal(hm_new, hm_old):
                if isinstance(sp, Path):
                    np.save(sp, np.load(sp) * hm_new.astype(np.float32))
                elif isinstance(sp, _SoftCrop):
                    sp = sp.unpack_full() * hm_new.astype(np.float32)
                else:
                    sp = sp * hm_new.astype(np.float32)
            out.append((spec, hm_new, sp))
        return out

    # mode == "disjoint": higher-layer parts occlude lower-layer parts (front-to-back carving).
    order = sorted(
        range(len(items)),
        key=lambda k: (layers.get(items[k][0]["id"], 0), -int(np.asarray(items[k][1]).sum())),
        reverse=True,
    )
    claimed = np.zeros_like(np.asarray(items[0][1], dtype=bool))
    hard_out = [None] * len(items)
    soft_out = [None] * len(items)
    for k in order:
        spec, hm, sp = items[k]
        hm_b = np.asarray(hm, dtype=bool)
        own = hm_b & ~claimed
        if int(own.sum()) < 0.15 * max(1, int(hm_b.sum())):
            # Completely enclosed composite parent: mark overlapped and preserve mask rather than zeroing it.
            spec["overlapped"] = True
            own = hm_b
        else:
            claimed |= own
        hard_out[k] = own
        if sp is not None:
            keep_mask = np.where(own | ~claimed, np.float32(1.0), np.float32(0.0))
            if isinstance(sp, Path):
                np.save(sp, np.load(sp) * keep_mask)
                soft_out[k] = sp
            elif isinstance(sp, _SoftCrop):
                soft_out[k] = sp.unpack_full() * keep_mask
            else:
                soft_out[k] = np.asarray(sp, dtype=np.float32) * keep_mask
        else:
            soft_out[k] = None
    return [(items[k][0], hard_out[k], soft_out[k]) for k in range(len(items))]


def refine_layers_by_containment(elements: list[dict], masks_by_view: dict[str, dict[str, object]]) -> None:
    """Ensure sub-parts draw over composite parents that enclose >=80% of their pixels across views."""
    ids = [e["id"] for e in elements]
    by_id = {e["id"]: e for e in elements}
    edges: list[tuple[str, str]] = []
    for a in ids:
        for b in ids:
            if a == b:
                continue
            ratios = []
            larger = 0
            for vmasks in masks_by_view.values():
                ma, mb = vmasks.get(a), vmasks.get(b)
                if ma is None or mb is None:
                    continue
                sa, sb = int(ma.sum()), int(mb.sum())
                if sa <= 0 or sb <= 0:
                    continue
                ratios.append(int((ma & mb).sum()) / sb)
                if sa > 1.25 * sb:
                    larger += 1
            if ratios and larger == len(ratios) and (sum(ratios) / len(ratios)) >= 0.80:
                edges.append((a, b))
    for _ in range(len(ids)):
        changed = False
        for parent, child in edges:
            if by_id[child]["layer"] <= by_id[parent]["layer"]:
                by_id[child]["layer"] = by_id[parent]["layer"] + 1
                changed = True
        if not changed:
            break


# ---------------------------------------------------------------------------
# 5. Caller-vocabulary sweep & uncovered foreground region discovery
# ---------------------------------------------------------------------------

def _dominant_lab(rgb, mask):
    """Dominant CIE Lab swatch inside `mask` using shared `checks/colour.py`."""
    import numpy as np
    from checks import colour

    pts = rgb[mask]
    if len(pts) == 0:
        return None
    if len(pts) > 4096:
        step = max(1, len(pts) // 4096)
        pts = pts[::step]
    # 4-bit quantized dominant perceptual bin mean (deterministic, fast, no k-means randomness).
    bins = (pts.astype(np.int32) >> 4)
    keys = (bins[:, 0] << 8) | (bins[:, 1] << 4) | bins[:, 2]
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    best_idx = int(counts.argmax())
    mean_rgb = pts[inv == best_idx].mean(axis=0).round().astype(np.uint8)
    lab = colour.srgb_to_lab(mean_rgb[None, :])[0]
    hex_str = f"#{int(mean_rgb[0]):02x}{int(mean_rgb[1]):02x}{int(mean_rgb[2]):02x}"
    return lab, hex_str


def sweep_vocabulary(
    found: dict,
    scores: dict,
    fg_pixels: int,
    *,
    vocabulary: tuple[str, ...] | list[str],
    rgb=None,
    height: int | None = None,
    min_score: float = 0.4,
    min_share: float = 0.003,
    min_share_by_name: dict[str, float] | None = None,
    max_share: float = 0.6,
    same_item_iou: float = 0.6,
    part_inside: float = 0.7,
    same_colour_de: float = 12.0,
    families: dict[str, tuple[str, ...]] | None = None,
    superset_exclusions: list[tuple[str, tuple[str, ...], tuple[str, ...]]] | None = None,
    merged_renames: list[tuple[str, float, str, str]] | None = None,
    swatch_fn=None,
) -> dict:
    """Filter and deduplicate a caller-supplied vocabulary sweep over predicted masks.

    Domain-agnostic: all vocabulary words, family groupings, share floors, and optional
    superset/merge rules are passed by the caller (`refbrief_intake` passes its outfit/accessory
    rules; object/scene callers pass their own component/region vocabularies).
    """
    import numpy as np
    from checks import colour

    vocab_tuple = tuple(vocabulary)
    vocab_set = set(vocab_tuple)
    fams = families or {}
    share_map = min_share_by_name or {}

    def _fam(name):
        return next((f for f, names in fams.items() if name in names), None)

    def _colour_lab(m):
        if rgb is None:
            return None
        if swatch_fn is not None:
            sw = swatch_fn(rgb, m)
            return sw if sw is not None else None
        got = _dominant_lab(rgb, m)
        return got[0] if got is not None else None

    def _same_colour(a, b):
        return a is not None and b is not None and float(colour.delta_e(a, b)) < same_colour_de

    cand = []
    dropped: dict[str, str] = {}
    for name, m in found.items():
        if name not in vocab_set:
            continue
        m_b = np.asarray(m, dtype=bool)
        share = float(m_b.sum()) / max(1, int(fg_pixels))
        s = float(scores.get(name, 0.0))
        floor_share = float(share_map.get(name, min_share))
        if s < min_score:
            dropped[name] = f"score {s:.2f}"
        elif share < floor_share:
            dropped[name] = f"share {share:.4f}"
        elif share > max_share:
            dropped[name] = f"covers {share:.0%} of the figure"
        else:
            cand.append((s, name, m_b))

    cand.sort(key=lambda c: -c[0])
    names_in = {c[1] for c in cand}
    for whole_name, req_a, req_b, reason in (superset_exclusions or []):
        if whole_name in names_in and (names_in & set(req_a)) and (names_in & set(req_b)):
            cand = [c for c in cand if c[1] != whole_name]
            dropped[whole_name] = reason

    kept = []  # [score, name, mask, lab, merged_names]
    for s, name, m in cand:
        lab = _colour_lab(m)
        same = next((k for k in kept if int((m & k[2]).sum()) / max(1, int((m | k[2]).sum())) >= same_item_iou), None)
        if same:
            dropped[name] = f"same as {same[1]}"
            continue
        fam = _fam(name)
        part = next(
            (
                k for k in kept
                if int((m & k[2]).sum()) / max(1, int(m.sum())) >= part_inside
                and _same_colour(lab, k[3])
                and not (fam and _fam(k[1]) and fam != _fam(k[1]))
            ),
            None,
        )
        if part:
            dropped[name] = f"part of {part[1]} (same colour)"
            continue
        if fam and rgb is not None:
            from scipy.ndimage import binary_dilation
            grow = max(2, int(0.01 * (height or m.shape[0])))
            struct = np.ones((2 * grow + 1, 2 * grow + 1), dtype=bool)
            near = binary_dilation(m, structure=struct)
            join = next((k for k in kept if _fam(k[1]) == fam and bool((near & k[2]).any()) and _same_colour(lab, k[3])), None)
            if join:
                join[2] = join[2] | m
                join[4].append(name)
                dropped[name] = f"merged into {join[1]} (touching, same colour)"
                continue
        kept.append([s, name, m, lab, [name]])

    for fam_name, min_h_ratio, target_name, reason in (merged_renames or []):
        for k in kept:
            if _fam(k[1]) == fam_name and len(k[4]) > 1 and height:
                ys = np.nonzero(k[2])[0]
                if ys.size and (ys.max() - ys.min()) / height >= min_h_ratio and k[1] != target_name:
                    dropped[k[1]] = reason
                    k[1] = target_name

    names = {k[1] for k in kept}
    ordered = [n for n in vocab_tuple if n in names]
    masks_out = {k[1]: k[2] for k in kept if k[1] in names}
    return {
        "kept": ordered,
        "scores": {k[1]: round(k[0], 2) for k in kept if k[1] in names},
        "merged": {k[1]: k[4] for k in kept if len(k[4]) > 1},
        "dropped": dropped,
        "masks": masks_out,
    }


def unnamed_regions(
    fg,
    claimed,
    rgb=None,
    *,
    anchor_points=(),
    candidates: dict | None = None,
    limit: int = 3,
    background=None,
    min_share: float = 0.01,
    enclosed_de: float = 6.0,
    zones: tuple[tuple[float, str], ...] | None = None,
    swatch_fn=None,
) -> list[dict]:
    """Find connected foreground regions covered by no claimed part mask, largest first.

    Generic across subjects: vertical `zones` (`((upper_bound, label), ...)`) and `anchor_points`
    are optional caller inputs. Uses `checks.colour.srgb_to_lab` for enclosed-backdrop checks.
    """
    import numpy as np
    from scipy.ndimage import binary_opening, label as cc_label
    from checks import colour

    fg_b = np.asarray(fg, dtype=bool)
    ys = np.nonzero(fg_b)[0]
    if not ys.size:
        return []
    top, height = int(ys.min()), int(ys.max() - ys.min() + 1)
    free = fg_b.copy()
    for m in claimed:
        if m is not None:
            free &= ~np.asarray(m, dtype=bool)
    k = max(3, int(0.008 * height)) | 1
    free = binary_opening(free, structure=np.ones((k, k), dtype=bool))
    lbl, n = cc_label(free, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return []

    areas = np.bincount(lbl.ravel())
    total = max(1, int(fg_b.sum()))
    zone_bands = zones or ((0.25, "top"), (0.75, "middle"), (1.01, "bottom"))
    out = []
    for comp_id in sorted(range(1, n + 1), key=lambda idx: -int(areas[idx])):
        area = int(areas[comp_id])
        if area / total < min_share or len(out) >= limit:
            break
        reg = lbl == comp_id
        ry, rx = np.nonzero(reg)
        x0, y0, x1, y1 = int(rx.min()), int(ry.min()), int(rx.max()) + 1, int(ry.max()) + 1
        w, h = x1 - x0, y1 - y0
        cy = ((y0 + h / 2.0) - top) / height
        where = next((zname for bound, zname in zone_bands if cy < bound), zone_bands[-1][1])
        pad = 0.05 * height
        at_anchor = any(x0 - pad <= px <= x1 + pad and y0 - pad <= py <= y1 + pad for px, py in anchor_points)

        rec: dict = {"box": [x0, y0, x1, y1], "share": round(area / total, 3), "where": where}
        if anchor_points or zones is not None:
            rec["at_hand"] = at_anchor

        sw_lab, sw_hex = None, None
        if rgb is not None:
            if swatch_fn is not None:
                sw = swatch_fn(rgb, reg)
                if sw:
                    sw_lab, sw_hex = sw[0]["lab"], sw[0]["hex"]
            else:
                got = _dominant_lab(rgb, reg)
                if got:
                    sw_lab, sw_hex = got
        if sw_hex:
            rec["colour"] = sw_hex

        maybe = sorted(
            (
                (int((np.asarray(m, dtype=bool) & reg).sum()) / area, name)
                for name, m in (candidates or {}).items()
                if m is not None and np.asarray(m).shape == reg.shape
            ),
            reverse=True,
        )
        rec["maybe"] = [name for frac, name in maybe if frac >= 0.5][:3]
        if sw_lab is not None and isinstance(background, (list, tuple)) and len(background) == 3:
            bg_lab = colour.srgb_to_lab(np.array([background], dtype=np.uint8))[0]
            if float(np.linalg.norm(np.asarray(sw_lab, dtype=np.float64) - bg_lab)) <= enclosed_de:
                rec["maybe"] = ["enclosed background"] + rec["maybe"]
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# 6. Known-answer segmentation evaluation metrics
# ---------------------------------------------------------------------------

def mask_iou(pred, truth) -> float:
    """Intersection-over-Union supporting both binary masks and continuous `[0..1]`/`uint8` soft masks."""
    import numpy as np

    pa = np.asarray(pred)
    ta = np.asarray(truth)
    if pa.dtype == bool and ta.dtype == bool:
        inter = int((pa & ta).sum())
        union = int((pa | ta).sum())
        return 1.0 if union == 0 else float(inter / union)
    pf = pa.astype(np.float32) / (255.0 if pa.dtype == np.uint8 else 1.0)
    tf = ta.astype(np.float32) / (255.0 if ta.dtype == np.uint8 else 1.0)
    pf = np.clip(pf, 0.0, 1.0)
    tf = np.clip(tf, 0.0, 1.0)
    inter = float(np.minimum(pf, tf).sum())
    union = float(np.maximum(pf, tf).sum())
    return 1.0 if union <= 1e-9 else float(inter / union)


def boundary_f_score(pred, truth, tol: int = 2) -> float:
    """Contour F1 score within `tol` pixels between binary (or `>= 0.5` thresholded) masks."""
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion

    pa = np.asarray(pred)
    ta = np.asarray(truth)
    a = pa if pa.dtype == bool else (pa >= (128 if pa.dtype == np.uint8 else 0.5))
    b = ta if ta.dtype == bool else (ta >= (128 if ta.dtype == np.uint8 else 0.5))
    ea = a & ~binary_erosion(a)
    eb = b & ~binary_erosion(b)
    if not ea.any() and not eb.any():
        return 1.0
    if not ea.any() or not eb.any():
        return 0.0
    da = binary_dilation(ea, iterations=max(1, int(tol)))
    db = binary_dilation(eb, iterations=max(1, int(tol)))
    p = float((eb & da).sum()) / float(eb.sum())
    r = float((ea & db).sum()) / float(ea.sum())
    return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


boundary_f = boundary_f_score


def layer_order_accuracy(pred_layers: dict[str, int], truth_pairs: list[tuple[str, str]]) -> dict:
    """Evaluate predicted `pred_layers` (`{part_id: z}`) against ground-truth `(under_id, over_id)` pairs."""
    if not truth_pairs:
        return {"pairs": 0, "correct": 0, "accuracy": 1.0, "wrong": []}
    correct = 0
    evaluated = 0
    wrong = []
    for under_id, over_id in truth_pairs:
        if under_id not in pred_layers or over_id not in pred_layers:
            wrong.append({"under": under_id, "over": over_id, "reason": "missing_part"})
            evaluated += 1
            continue
        evaluated += 1
        if pred_layers[over_id] > pred_layers[under_id]:
            correct += 1
        else:
            wrong.append({
                "under": under_id,
                "over": over_id,
                "pred_under": pred_layers[under_id],
                "pred_over": pred_layers[over_id],
            })
    return {
        "pairs": evaluated,
        "correct": correct,
        "accuracy": round(correct / max(1, evaluated), 4),
        "wrong": wrong,
    }


def calibration_metrics(confidences: list[float], ious: list[float], *, bins: int = 5) -> dict:
    """Expected Calibration Error (ECE) and mean absolute error between per-part confidence and true IoU."""
    if not confidences or len(confidences) != len(ious):
        return {"n": 0, "ece": 0.0, "mae": 0.0}
    n = len(confidences)
    cs = [max(0.0, min(1.0, float(c))) for c in confidences]
    ys = [max(0.0, min(1.0, float(y))) for y in ious]
    mae = sum(abs(c - y) for c, y in zip(cs, ys)) / n
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idx = [i for i, c in enumerate(cs) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if idx:
            avg_c = sum(cs[i] for i in idx) / len(idx)
            avg_y = sum(ys[i] for i in idx) / len(idx)
            ece += (len(idx) / n) * abs(avg_c - avg_y)
    return {"n": n, "ece": round(ece, 4), "mae": round(mae, 4)}


# ---------------------------------------------------------------------------
# 7. Multi-engine inference core (runs inside isolated `python -I`)
# ---------------------------------------------------------------------------

def _rgba_to_composited_rgb(im_rgba):
    """Composite transparent RGBA onto neutral white for vision encoders while preserving RGB."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(im_rgba)
    if int(arr[..., 3].min()) >= 250:
        return im_rgba.convert("RGB")
    a = arr[..., 3:4].astype(np.float32) / 255.0
    comp = (arr[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)).round().astype(np.uint8)
    return Image.fromarray(comp, "RGB")


def _box_iou_xyxy(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / max(1e-6, ua + ub - inter))


def _lies_in(box, within) -> bool:
    """Whether most of a detection lies inside the part of the picture where the caller looks for it."""
    x0, y0, x1, y1 = (f(a, b) for f, a, b in zip((max, max, min, min), box, within))
    return max(0, x1 - x0) * max(0, y1 - y0) >= 0.7 * max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))


def _pick_sam_candidate(logits_3hw, ious_3, *, box=None, pos_pts=None, neg_pts=None):
    """Select the best `(hard_mask, soft_prob, score)` among SAM's 3 multimask candidates."""
    import numpy as np

    best_idx = int(np.argmax(ious_3))
    best_rank = -1e9
    h, w = logits_3hw.shape[1:]
    for idx in range(logits_3hw.shape[0]):
        hm = logits_3hw[idx] > 0.0
        if not hm.any():
            continue
        penalty = 0.0
        if pos_pts:
            for px, py in pos_pts:
                ix, iy = min(w - 1, max(0, int(round(px)))), min(h - 1, max(0, int(round(py))))
                if not hm[iy, ix]:
                    penalty += 0.35
        if neg_pts:
            for nx, ny in neg_pts:
                ix, iy = min(w - 1, max(0, int(round(nx)))), min(h - 1, max(0, int(round(ny))))
                if hm[iy, ix]:
                    penalty += 0.35
        bfit = 0.0
        if box is not None:
            mb_yx = _mask_bbox_yx(hm)
            if mb_yx is not None:
                mb = [float(mb_yx[2]), float(mb_yx[0]), float(mb_yx[3]), float(mb_yx[1])]
                biou = _box_iou_xyxy(mb, box)
                b_area = max(1.0, float(box[2] - box[0]) * float(box[3] - box[1]))
                fill_r = float(hm.sum()) / b_area
                bfit = 0.25 * biou + 0.16 * min(1.0, fill_r / 0.35)
        rank = float(ious_3[idx]) + bfit - penalty
        if rank > best_rank:
            best_rank = rank
            best_idx = idx
    chosen_logits = logits_3hw[best_idx].astype(np.float32)
    soft = 1.0 / (1.0 + np.exp(-np.clip(chosen_logits, -20.0, 20.0)))
    hard = chosen_logits > 0.0
    if hard.any() and box is not None:
        from scipy.ndimage import binary_fill_holes

        hard_px = int(hard.sum())
        b_area = max(1.0, float(box[2] - box[0]) * float(box[3] - box[1]))
        if float(hard_px) / b_area < 0.55:
            filled = binary_fill_holes(hard)
            filled_px = int(filled.sum())
            if filled_px >= max(hard_px + 24, int(1.30 * hard_px)):
                bx0 = max(0, int(math.floor(box[0])) - 4)
                by0 = max(0, int(math.floor(box[1])) - 4)
                bx1 = min(w, int(math.ceil(box[2])) + 4)
                by1 = min(h, int(math.ceil(box[3])) + 4)
                in_box_px = int(filled[by0:by1, bx0:bx1].sum())
                hole_only = filled & ~hard
                neg_in_hole = any(
                    hole_only[min(h - 1, max(0, int(round(ny)))), min(w - 1, max(0, int(round(nx))))]
                    for nx, ny in (neg_pts or [])
                )
                if not neg_in_hole and in_box_px >= 0.90 * filled_px:
                    hard = filled
                    soft = np.maximum(soft, filled.astype(np.float32) * 0.88)
    score = float(max(0.0, min(1.0, float(ious_3[best_idx]))))
    return hard, soft, score


def _build_sam3_img_fast_cache(model, proc, state: dict) -> dict | None:
    """Precompute image-only SAM 3 prompt/encoder work once per image.

    Caches the dummy `geometry_encoder` (3-layer transformer) and encoder layer-0
    image self-attention (5184x5184), which depend only on image features and are
    otherwise recomputed identically for every text prompt on the same image.
    Returns None if the model does not expose the expected SAM 3 structure.
    """
    import torch

    if not (
        hasattr(model, "_get_img_feats")
        and hasattr(model, "_get_dummy_prompt")
        and hasattr(model, "geometry_encoder")
        and hasattr(model, "transformer")
        and hasattr(model.transformer, "encoder")
    ):
        return None
    backbone_out = state["backbone_out"]
    vis_ref = backbone_out.get("vision_features")
    cached = state.get("_fast_img_cache")
    if (
        cached is not None
        and cached.get("model_id") == id(model)
        and cached.get("vis_ref") is vis_ref
    ):
        return cached
    bb_out, img_feats, img_pos, vis_sizes = model._get_img_feats(backbone_out, proc.find_stage.img_ids)
    dummy_geo = model._get_dummy_prompt()
    geo_feats, geo_masks = model.geometry_encoder(
        geo_prompt=dummy_geo,
        img_feats=img_feats,
        img_sizes=vis_sizes,
        img_pos_embeds=img_pos,
    )
    vis_p_emb = torch.zeros((0, *geo_feats.shape[1:]), device=geo_feats.device)
    vis_p_mask = torch.zeros((*geo_masks.shape[:-1], 0), device=geo_masks.device, dtype=geo_masks.dtype)
    enc = model.transformer.encoder
    layers = getattr(enc, "layers", ())
    can_enc0 = (
        not getattr(enc, "training", True)
        and not getattr(enc, "add_pooled_text_to_img_feat", True)
        and len(layers) >= 1
        and getattr(layers[0], "pre_norm", False)
        and not getattr(layers[0], "pos_enc_at_cross_attn_keys", True)
        and getattr(enc, "num_feature_levels", 0) == len(img_feats)
    )
    enc0_data = None
    if can_enc0:
        bs = img_feats[0].shape[1]
        src4 = [x.reshape(fh, fw, bs, -1).permute(2, 3, 0, 1) for x, (fh, fw) in zip(img_feats, vis_sizes)]
        pos4 = [x.reshape(fh, fw, bs, -1).permute(2, 3, 0, 1) for x, (fh, fw) in zip(img_pos, vis_sizes)]
        (
            src_flat,
            kpm_flat,
            lvl_pos,
            lvl_start,
            valid_ratios,
            spatial_shapes,
        ) = enc._prepare_multilevel_features(src4, [None] * len(src4), pos4)
        lay0 = layers[0]
        t2 = lay0.norm1(src_flat)
        q_sa = t2 + lvl_pos if lay0.pos_enc_at_attn else t2
        t2 = lay0.self_attn(q_sa, q_sa, value=t2, attn_mask=None, key_padding_mask=kpm_flat)[0]
        after_sa = src_flat + lay0.dropout1(t2)
        n2 = lay0.norm2(after_sa)
        q_cross = n2 + lvl_pos if lay0.pos_enc_at_cross_attn_queries else n2
        enc0_data = (
            after_sa,
            q_cross,
            kpm_flat,
            lvl_pos,
            lvl_pos.transpose(0, 1),
            kpm_flat.transpose(0, 1) if kpm_flat is not None else None,
            lvl_start,
            valid_ratios,
            spatial_shapes,
        )
    entry = {
        "model_id": id(model),
        "vis_ref": vis_ref,
        "bb_out": bb_out,
        "vis_sizes": vis_sizes,
        "geo_feats": geo_feats,
        "geo_masks": geo_masks,
        "vis_p_emb": vis_p_emb,
        "vis_p_mask": vis_p_mask,
        "enc0": enc0_data,
    }
    state["_fast_img_cache"] = entry
    return entry


def _run_sam3_fast_encoder(model, proc, img_fast: dict, txt_out: dict):
    """Run SAM 3 text-prompt encoding + transformer encoder reusing cached image-only layers."""
    import torch

    txt_ids = proc.find_stage.text_ids
    txt_feats = txt_out["language_features"][:, txt_ids]
    txt_masks = txt_out["language_mask"][txt_ids]
    bb_out = img_fast["bb_out"]
    prompt_t = torch.cat([txt_feats, img_fast["geo_feats"], img_fast["vis_p_emb"]], dim=0)
    prompt_mask = torch.cat([txt_masks, img_fast["geo_masks"], img_fast["vis_p_mask"]], dim=1)
    enc0 = img_fast["enc0"]
    if enc0 is not None:
        (
            after_sa,
            q_cross,
            kpm_flat,
            lvl_pos,
            pos_seq,
            kpm_seq,
            lvl_start,
            valid_ratios,
            spatial_shapes,
        ) = enc0
        enc = model.transformer.encoder
        lay0 = enc.layers[0]
        mem_prompt = prompt_t.transpose(0, 1)
        t2 = lay0.cross_attn_image(
            query=q_cross,
            key=mem_prompt,
            value=mem_prompt,
            attn_mask=None,
            key_padding_mask=prompt_mask,
        )[0]
        out_enc = after_sa + lay0.dropout2(t2)
        t2 = lay0.norm3(out_enc)
        t2 = lay0.linear2(lay0.dropout(lay0.activation(lay0.linear1(t2))))
        out_enc = out_enc + lay0.dropout3(t2)
        for layer in enc.layers[1:]:
            out_enc = layer(
                tgt=out_enc,
                memory=mem_prompt,
                tgt_key_padding_mask=kpm_flat,
                memory_key_padding_mask=prompt_mask,
                query_pos=lvl_pos,
            )
        enc_out = {
            "encoder_hidden_states": out_enc.transpose(0, 1),
            "pos_embed": pos_seq,
            "padding_mask": kpm_seq,
            "level_start_index": lvl_start,
            "spatial_shapes": spatial_shapes,
            "valid_ratios": valid_ratios,
            "vis_feat_sizes": img_fast["vis_sizes"],
            "prompt_before_enc": prompt_t,
            "prompt_after_enc": prompt_t,
            "prompt_mask": prompt_mask,
        }
    else:
        bb_out, enc_out, _ = model._run_encoder(bb_out, proc.find_stage, prompt_t, prompt_mask)
    return prompt_t, prompt_mask, bb_out, enc_out


def _load_sam3_checkpoint(model, state):
    """Use direct assignment only if it preserves the model's parameter types."""
    import torch

    if not isinstance(getattr(torch.nn, "Module", None), type) or not isinstance(model, torch.nn.Module):
        return model.load_state_dict(state, strict=False)[0]
    compatible = all(value.dtype == state[key].dtype for key, value in model.state_dict().items() if key in state)
    return model.load_state_dict(state, strict=False, assign=compatible)[0]


class _InsideWorkerEngine:
    """Holds one loaded engine in memory inside `python -I` so grouped runs never swap weights."""

    def __init__(
        self,
        engine: str,
        *,
        device: str = "auto",
        sam2_variant: str = "large",
        dino_variant: str = "mm_large",
        sam3_weights: str | None = None,
        sam3_code: str | None = None,
    ):
        import torch

        self.engine = engine
        self.sam2_variant = sam2_variant
        self.dino_variant = dino_variant
        import host_info

        self.device = host_info.worker_card(torch, device)
        self.on_gpu = self.device == "cuda"
        self._sam3_weights = sam3_weights
        self._sam3_code = sam3_code
        self.models: dict = {}
        self.load_seconds = 0.0
        self._sam3_weights_cpu = None
        self._sam3_checkpoint_seconds = 0.0
        from collections import OrderedDict

        self._cached_key = None
        self._cached_data = None
        self._text_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
        self._text_cache_backbone = None
        self.keep_instances = False
        self.stays = False              # in a helper that stays: between two questions the model waits in main memory
        self._parked = None

    _TEXT_CACHE_MAX = 512

    def _sam3_text_outputs(self, model, phrase: str, amp_device: str) -> dict:
        """LRU-cached text encoder output for SAM 3 (`~64 KB` per phrase; bit-exact with `forward_text`)."""
        backbone = model.backbone
        if self._text_cache_backbone is not backbone:
            self._text_cache.clear()
            self._text_cache_backbone = backbone
        key = (phrase, amp_device)
        cached = self._text_cache.get(key)
        if cached is not None:
            self._text_cache.move_to_end(key)
            first = next(iter(cached.values()))
            if str(first.device) != str(self.device):
                cached = {k: v.to(self.device) for k, v in cached.items()}
                self._text_cache[key] = cached
            return dict(cached)
        out = backbone.forward_text([phrase], device=self.device)
        self._text_cache[key] = dict(out)
        while len(self._text_cache) > self._TEXT_CACHE_MAX:
            self._text_cache.popitem(last=False)
        return out

    def vram_need_mib(self) -> int:
        return int(ENGINE_CAPABILITIES[self.engine]["vram_mib"])

    @staticmethod
    def _sam3_state(wpath):
        from safetensors.torch import load_file

        raw = load_file(str(wpath), device="cpu")
        sd = {k[len("detector."):]: v for k, v in raw.items() if k.startswith("detector.")}
        sd.update({
            "inst_interactive_predictor.model." + k[len("tracker."):]: v
            for k, v in raw.items()
            if k.startswith("tracker.")
        })
        return sd

    def prepare_sam3(self, weights: bool = True) -> None:
        """Import what needs no card and materialize the mmap-backed tensors before queuing for CUDA. Without `weights` only the import."""
        from host_info import _physical_ram_mib
        from weight_cache import MIB, REST_MIB

        # pkg_resources and torchvision (through triton) read the metadata of every installed library. On a busy hard
        # drive that took 10 to 30 s. The import of sam3 itself asks for the card, so it stays under the lease.
        install_sam3_shims(find_sam3_code(self._sam3_code))
        import torchvision  # noqa: F401
        if not weights:
            return
        path = find_sam3_weights(self._sam3_weights)
        if path.stat().st_size > ((_physical_ram_mib(available=True) or 0) - REST_MIB) * MIB:
            return
        started = time.perf_counter()
        self._sam3_weights_cpu = {key: tensor.clone() for key, tensor in self._sam3_state(path).items()}
        self._sam3_checkpoint_seconds = time.perf_counter() - started

    def load(self) -> None:
        import torch
        t0 = time.perf_counter()
        if self._parked is not None:
            self._parked.up(self.device)
            self.load_seconds = round(time.perf_counter() - t0, 4)
            return
        folders = engine_weights(self.engine, self.sam2_variant, self.dino_variant)

        if self.engine == "sam3":
            cdir = find_sam3_code(self._sam3_code)
            install_sam3_shims(cdir)
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            bpe = cdir / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
            if str(self.device) == "cpu":
                without_card().__enter__()       # for the rest of this worker: finding asks for the card as well
            sd = self._sam3_weights_cpu
            self._sam3_weights_cpu = None
            if sd is None:
                sd = self._sam3_state(find_sam3_weights(self._sam3_weights))

            def filled(start):
                with start():
                    empty = build_sam3_image_model(
                        bpe_path=str(bpe), device="cpu", eval_mode=True, checkpoint_path=None,
                        load_from_HF=False, enable_inst_interactivity=True,
                    )
                return empty, _load_sam3_checkpoint(empty, sd)

            model, missing = filled(without_random_start)
            if missing:                                  # another file without some of the weights: those need their start
                model, missing = filled(nullcontext)
            det_missing = [k for k in missing if not k.startswith("inst_interactive_predictor.")]
            if det_missing:
                raise RuntimeError(f"sam3.safetensors missing detector keys: {det_missing[:10]}")
            del sd
            if self.stays:
                from warm_worker import Parked
                self._parked = Parked(model)
                self._parked.up(self.device)
            model = model.to(self.device).eval()
            proc = Sam3Processor(model, device=self.device, confidence_threshold=0.03)
            self.models["sam3_model"] = model
            self.models["sam3_proc"] = proc

        elif self.engine == "grounded_sam2":
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor

            dino_dir, sam_dir = map(find_model_dir, folders)
            self.models["dino_proc"] = AutoProcessor.from_pretrained(dino_dir, local_files_only=True)
            self.models["dino_model"] = AutoModelForZeroShotObjectDetection.from_pretrained(
                dino_dir, local_files_only=True
            ).to(self.device).eval()
            self.models["sam2_proc"] = Sam2Processor.from_pretrained(sam_dir, local_files_only=True)
            self.models["sam2_model"] = Sam2Model.from_pretrained(sam_dir, local_files_only=True).to(self.device).eval()

        elif self.engine in ("florence2_sam2", "florence2"):
            from transformers import Florence2ForConditionalGeneration, Florence2Processor

            fl_dir = find_model_dir(folders[0])
            dtype = torch.bfloat16 if self.on_gpu else torch.float32
            self.models["fl_proc"] = Florence2Processor.from_pretrained(fl_dir, local_files_only=True)
            self.models["fl_model"] = Florence2ForConditionalGeneration.from_pretrained(
                fl_dir, local_files_only=True, dtype=dtype
            ).to(self.device).eval()
            self.models["fl_dtype"] = dtype
            if self.engine == "florence2_sam2":
                from transformers import Sam2Model, Sam2Processor
                sam_dir = find_model_dir(folders[1])
                self.models["sam2_proc"] = Sam2Processor.from_pretrained(sam_dir, local_files_only=True)
                self.models["sam2_model"] = Sam2Model.from_pretrained(
                    sam_dir, local_files_only=True
                ).to(self.device).eval()

        elif self.engine == "vlmsam":
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Sam2Model, Sam2Processor

            vlm_dir, sam_dir = map(find_model_dir, folders)
            dtype = torch.bfloat16 if self.on_gpu else torch.float32
            self.models["vlm_proc"] = AutoProcessor.from_pretrained(vlm_dir, local_files_only=True)
            self.models["vlm_model"] = Qwen3VLForConditionalGeneration.from_pretrained(
                vlm_dir, local_files_only=True, dtype=dtype
            ).to(self.device).eval()
            self.models["sam2_proc"] = Sam2Processor.from_pretrained(sam_dir, local_files_only=True)
            self.models["sam2_model"] = Sam2Model.from_pretrained(sam_dir, local_files_only=True).to(self.device).eval()

        elif self.engine == "clipseg":
            from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

            cs_dir = find_model_dir(folders[0])
            self.models["cs_proc"] = CLIPSegProcessor.from_pretrained(cs_dir, local_files_only=True)
            self.models["cs_model"] = CLIPSegForImageSegmentation.from_pretrained(
                cs_dir, local_files_only=True
            ).to(self.device).eval()

        elif self.engine == "sam2":
            from transformers import Sam2Model, Sam2Processor

            sam_dir = find_model_dir(folders[0])
            self.models["sam2_proc"] = Sam2Processor.from_pretrained(sam_dir, local_files_only=True)
            self.models["sam2_model"] = Sam2Model.from_pretrained(sam_dir, local_files_only=True).to(self.device).eval()

        else:
            raise ValueError(f"unsupported engine {self.engine!r}")

        self.load_seconds = round(self._sam3_checkpoint_seconds + time.perf_counter() - t0, 4)
        if self.engine == "sam3":
            _trim_host_ram()

    def close(self) -> None:
        import torch

        self._cached_key = None
        self._cached_data = None
        self._sam3_weights_cpu = None
        if self._parked is not None:
            self._parked.down()
            # Keep cached text embeddings on CPU across warm calls (0 VRAM held while parked).
            for key, entry in list(self._text_cache.items()):
                first = next(iter(entry.values()), None)
                if first is not None and first.device.type != "cpu":
                    self._text_cache[key] = {k: v.detach().to("cpu") for k, v in entry.items()}
        else:
            self._text_cache.clear()
            self._text_cache_backbone = None
            self.models.clear()
        if self.on_gpu:
            torch.cuda.empty_cache()

    def _sam2_embed(self, pil_rgb, image_key: str | None = None):
        import torch

        if image_key and self._cached_key == ("sam2", image_key) and self._cached_data is not None:
            return self._cached_data
        sp = self.models["sam2_proc"]
        sm = self.models["sam2_model"]
        inp = sp(images=pil_rgb, return_tensors="pt").to(self.device)
        amp_dev = "cuda" if self.on_gpu else "cpu"
        with torch.inference_mode(), torch.autocast(amp_dev, dtype=torch.bfloat16):
            emb = sm.get_image_embeddings(inp["pixel_values"])
        res = (emb, inp["original_sizes"].cpu())
        if image_key:
            self._cached_key = ("sam2", image_key)
            self._cached_data = res
        return res

    def _sam2_predict_one(self, pil_rgb, emb, orig_sizes, *, box=None, pos_pts=None, neg_pts=None):
        import numpy as np
        import torch

        sp = self.models["sam2_proc"]
        sm = self.models["sam2_model"]
        kw: dict = {}
        if box is not None:
            kw["input_boxes"] = [[[float(v) for v in box]]]
        all_pts = list(pos_pts or []) + list(neg_pts or [])
        all_lbls = [1] * len(pos_pts or []) + [0] * len(neg_pts or [])
        if all_pts:
            kw["input_points"] = [[all_pts]]
            kw["input_labels"] = [[all_lbls]]
        inp = sp(images=pil_rgb, return_tensors="pt", **kw)
        fwd_kw: dict = {"image_embeddings": emb, "multimask_output": True}
        if "input_boxes" in inp and box is not None:
            fwd_kw["input_boxes"] = inp["input_boxes"].to(self.device)
        if "input_points" in inp and all_pts:
            fwd_kw["input_points"] = inp["input_points"].to(self.device)
            fwd_kw["input_labels"] = inp["input_labels"].to(self.device)
        amp_dev = "cuda" if self.on_gpu else "cpu"
        with torch.inference_mode(), torch.autocast(amp_dev, dtype=torch.bfloat16):
            out = sm(**fwd_kw)
        raw_logits = sp.post_process_masks(out.pred_masks.cpu(), orig_sizes, binarize=False)[0]
        logits_np = raw_logits[0].float().numpy()  # (3, H, W)
        ious_np = out.iou_scores.detach().cpu().float().numpy().reshape(-1)[: logits_np.shape[0]]
        return _pick_sam_candidate(logits_np, ious_np, box=box, pos_pts=pos_pts, neg_pts=neg_pts)

    def predict_image(
        self,
        pil_rgb,
        parts: list[dict],
        *,
        image_key: str | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        min_threshold: float = DEFAULT_MIN_THRESHOLD,
        mask_threshold: float = DEFAULT_MASK_THRESHOLD,
        fg=None,
        yaw: float = 0.0,
        feather: int = 0,
        spill_dir: Path | None = None,
    ) -> list[dict]:
        """Predict `(hard_mask, soft_prob, phrase, scores, method)` for every part on `pil_rgb`."""
        import numpy as np
        import torch

        w, h = pil_rgb.size
        out_rows: list[dict] = []

        if self.engine == "sam3":
            model = self.models["sam3_model"]
            proc = self.models["sam3_proc"]
            low_floor = min(0.05, max(0.01, float(min_threshold)))
            proc.confidence_threshold = low_floor
            amp_device = "cuda" if self.on_gpu else "cpu"
            soft_pad = max(4, int(feather) + 5)
            spill_seq = 0
            with torch.inference_mode(), torch.autocast(amp_device, dtype=torch.bfloat16):
                # Cache ONLY GPU image backbone features across calls; never pin CPU phrase_cache masks.
                if image_key and self._cached_key == ("sam3", image_key) and self._cached_data is not None:
                    state = self._cached_data
                    proc.reset_all_prompts(state)
                else:
                    state = proc.set_image(pil_rgb)
                    if image_key:
                        self._cached_key = ("sam3", image_key)
                        self._cached_data = state

                # Share a single memory budget between repeated phrases in this chunk.
                local_uses: dict[str, int] = {}
                for p in parts:
                    if p.get("mask") is None and p["phrases"]:
                        for ph in set(p["phrases"]):
                            local_uses[ph] = local_uses.get(ph, 0) + 1
                phrase_cache: dict[str, tuple] = {}
                cache_bytes = 0

                use_fast_sam3 = (
                    type(proc).__name__ == "Sam3Processor"
                    and hasattr(model, "backbone")
                    and hasattr(model, "_encode_prompt")
                    and hasattr(model, "_run_encoder")
                    and hasattr(model, "_run_decoder")
                    and hasattr(model, "_get_dummy_prompt")
                    and getattr(model, "segmentation_head", None) is not None
                    and not getattr(proc, "_force_slow_sam3", False)
                )
                _img_fast = None
                if use_fast_sam3:
                    from sam3.model import box_ops as _sam3_box_ops
                    from sam3.model.data_misc import interpolate as _sam3_interpolate
                    _scale_fct = torch.tensor([w, h, w, h], device=self.device)
                    _img_fast = _build_sam3_img_fast_cache(model, proc, state)
                from worker_run import progress as _worker_progress

                def _slice_prob(logits_t, raw_i: int):
                    arr = logits_t[raw_i, 0].detach().float().cpu().numpy()
                    if arr.ndim == 3:
                        arr = arr[raw_i]
                    return np.asarray(arr, dtype=np.float32)

                def _next_spill_path() -> Path | None:
                    nonlocal spill_seq
                    if spill_dir is None:
                        return None
                    spill_seq += 1
                    return spill_dir / f".cand_{spill_seq:06d}.npy"

                def _cleanup_result(res):
                    if res is None:
                        return
                    for _, _, sc_obj in (res[5] or ()):
                        if isinstance(sc_obj, _SoftCrop):
                            sc_obj.unlink()

                def _release_part_phrases(p: dict):
                    nonlocal cache_bytes
                    for ph in set(p["phrases"]):
                        rem = local_uses.get(ph, 0) - 1
                        if rem <= 0:
                            local_uses.pop(ph, None)
                            cached = phrase_cache.pop(ph, None)
                            if cached is not None:
                                cache_bytes -= len(cached[0]) * h * w * 4
                        else:
                            local_uses[ph] = rem

                def _build_cand_pairs(p: dict, sc_arr, dboxes_arr, *, has_b: bool):
                    if len(sc_arr) and p.get("within"):
                        sc_arr = np.where([_lies_in(b, p["within"]) for b in dboxes_arr.tolist()], sc_arr, -1.0)
                        if sc_arr.max() < 0:
                            return []
                    if len(sc_arr) == 0:
                        return []
                    if has_b:
                        f_sc, f_idx = [], []
                        for raw_i in np.argsort(-sc_arr):
                            s_i = float(sc_arr[raw_i])
                            b_i = dboxes_arr[raw_i].tolist()
                            if p["negative_boxes"] and any(_box_iou_xyxy(b_i, nb) >= 0.35 for nb in p["negative_boxes"]):
                                continue
                            if p["box"] is not None:
                                biou = _box_iou_xyxy(b_i, p["box"])
                                if biou < 0.25:
                                    continue
                                s_i = s_i * (0.55 + 0.45 * biou)
                            f_sc.append(s_i)
                            f_idx.append(int(raw_i))
                        if not f_sc:
                            return []
                        ord_b = np.argsort(-np.asarray(f_sc, dtype=np.float32))
                        return sorted(((f_sc[k], f_idx[k]) for k in ord_b), key=lambda pair: -pair[0])
                    ord_i = np.argsort(-sc_arr)
                    return [(float(sc_arr[int(i)]), int(i)) for i in ord_i]

                def _stream_part_phrases(p: dict, *, has_b: bool, has_pt: bool):
                    """Stream aliases for one part, keeping only the best fallback and breaking on first >= threshold."""
                    nonlocal cache_bytes
                    want_side = str(p["side"] or "center").lower()
                    a_yaw = abs(((float(yaw) + 180.0) % 360.0) - 180.0)
                    need_side = want_side in ("left", "right") and not (60.0 < a_yaw < 120.0)
                    singular = True if (has_b and p["box"] is not None) else p["singular"]

                    winner = None      # (top_score, phrase, union, soft, kept_scores, compact_instances)
                    best = None        # best fallback below threshold so far

                    for ph in p["phrases"]:
                        cached = phrase_cache.get(ph)
                        st = None
                        get_prob = None
                        logits_t = None
                        cand_pairs = None
                        best_top = best[0] if best is not None else -1.0
                        try:
                            if cached is not None:
                                sc_arr, dboxes_arr, probs_cached = cached
                                get_prob = lambda idx, _pc=probs_cached: _pc[idx]  # noqa: E731
                                cand_pairs = _build_cand_pairs(p, sc_arr, dboxes_arr, has_b=has_b)
                                if not cand_pairs:
                                    continue
                                top_possible = cand_pairs[0][0]
                                if top_possible < min_threshold:
                                    continue
                                if top_possible < threshold and top_possible <= best_top:
                                    continue
                            elif use_fast_sam3:
                                txt_out = self._sam3_text_outputs(model, ph, amp_device)
                                if _img_fast is not None:
                                    prompt_t, prompt_mask, bb_out, enc_out = _run_sam3_fast_encoder(
                                        model, proc, _img_fast, txt_out
                                    )
                                else:
                                    proc.reset_all_prompts(state)
                                    state["backbone_out"].update(txt_out)
                                    if "geometric_prompt" not in state:
                                        state["geometric_prompt"] = model._get_dummy_prompt()
                                    prompt_t, prompt_mask, bb_out = model._encode_prompt(
                                        state["backbone_out"], proc.find_stage, state["geometric_prompt"]
                                    )
                                    bb_out, enc_out, _ = model._run_encoder(
                                        bb_out, proc.find_stage, prompt_t, prompt_mask
                                    )
                                out_dec = {
                                    "encoder_hidden_states": enc_out["encoder_hidden_states"],
                                    "prev_encoder_out": {"encoder_out": enc_out, "backbone_out": bb_out},
                                }
                                out_dec, hs = model._run_decoder(
                                    memory=out_dec["encoder_hidden_states"],
                                    pos_embed=enc_out["pos_embed"],
                                    src_mask=enc_out["padding_mask"],
                                    out=out_dec,
                                    prompt=prompt_t,
                                    prompt_mask=prompt_mask,
                                    encoder_out=enc_out,
                                )
                                out_probs = (
                                    out_dec["pred_logits"].sigmoid()
                                    * out_dec["presence_logit_dec"].sigmoid().unsqueeze(1)
                                ).squeeze(-1)
                                keep = out_probs > low_floor
                                kept_probs_t = out_probs[keep]
                                _worker_progress.get()()
                                if kept_probs_t.numel() == 0:
                                    if _img_fast is None:
                                        proc.reset_all_prompts(state)
                                    continue
                                out_bbox_k = out_dec["pred_boxes"][keep]
                                boxes_t = _sam3_box_ops.box_cxcywh_to_xyxy(out_bbox_k) * _scale_fct[None, :]
                                sc_arr = np.asarray(kept_probs_t.detach().float().cpu().numpy(), dtype=np.float32)
                                dboxes_arr = np.asarray(boxes_t.detach().float().cpu().numpy(), dtype=np.float32)
                                cand_pairs = _build_cand_pairs(p, sc_arr, dboxes_arr, has_b=has_b)
                                top_possible = cand_pairs[0][0] if cand_pairs else -1.0
                                need_cache = (
                                    local_uses.get(ph, 0) > 1
                                    and float(sc_arr.max()) >= min_threshold
                                    and cache_bytes + len(sc_arr) * h * w * 4 <= _PHRASE_CACHE_RAM_LIMIT
                                )
                                skip_this = (
                                    not cand_pairs
                                    or top_possible < min_threshold
                                    or (top_possible < threshold and top_possible <= best_top)
                                )
                                if skip_this and not need_cache:
                                    if _img_fast is None:
                                        proc.reset_all_prompts(state)
                                    continue
                                # Run segmentation head only for prompts that actually survive score gating.
                                seg_head = model.segmentation_head
                                seg_img_ids = proc.find_stage.img_ids
                                if "id_mapping" in bb_out and bb_out["id_mapping"] is not None:
                                    seg_img_ids = bb_out["id_mapping"][seg_img_ids]
                                enc_hs = out_dec["encoder_hidden_states"]
                                if seg_head.cross_attend_prompt is not None:
                                    tgt2 = seg_head.cross_attn_norm(enc_hs)
                                    tgt2 = seg_head.cross_attend_prompt(
                                        query=tgt2, key=prompt_t, value=prompt_t, key_padding_mask=prompt_mask
                                    )[0]
                                    enc_hs = tgt2 + enc_hs
                                pixel_embed = seg_head._embed_pixels(
                                    backbone_feats=bb_out["backbone_fpn"],
                                    image_ids=seg_img_ids,
                                    encoder_hidden_states=enc_hs,
                                )
                                instance_embeds = seg_head.instance_seg_head(pixel_embed)
                                num_o2o = hs.size(2)
                                pred_masks = seg_head.mask_predictor(hs[-1][:, :num_o2o], instance_embeds)
                                kept_masks = pred_masks[keep]
                                del out_dec, hs, enc_out, enc_hs, pixel_embed, instance_embeds, pred_masks
                                if need_cache:
                                    logits_t = _sam3_interpolate(
                                        kept_masks.unsqueeze(1), (h, w), mode="bilinear", align_corners=False
                                    ).sigmoid()
                                    probs_cached = [_slice_prob(logits_t, i) for i in range(len(sc_arr))]
                                    phrase_cache[ph] = (sc_arr, dboxes_arr, probs_cached)
                                    cache_bytes += len(sc_arr) * h * w * 4
                                    proc.reset_all_prompts(state)
                                    del logits_t, kept_masks
                                    logits_t = None
                                    if skip_this:
                                        continue
                                    get_prob = lambda idx, _pc=probs_cached: _pc[idx]  # noqa: E731
                                else:
                                    if has_pt and not has_b:
                                        need_raw = list(range(len(sc_arr)))
                                    else:
                                        need_raw = [raw_i for s_i, raw_i in cand_pairs if s_i >= min_threshold]
                                    idx_t = torch.tensor(need_raw, device=kept_masks.device, dtype=torch.long)
                                    sub_masks = kept_masks.index_select(0, idx_t)
                                    del kept_masks, idx_t
                                    logits_t = _sam3_interpolate(
                                        sub_masks.unsqueeze(1), (h, w), mode="bilinear", align_corners=False
                                    ).sigmoid()
                                    del sub_masks
                                    pos_map = {raw_i: pos for pos, raw_i in enumerate(need_raw)}
                                    if len(need_raw) <= 4 and not singular:
                                        arr_batch = logits_t[:, 0].detach().float().cpu().numpy()
                                        del logits_t
                                        logits_t = None
                                        proc.reset_all_prompts(state)
                                        get_prob = lambda idx, _ab=arr_batch, _pm=pos_map: np.asarray(_ab[_pm[idx]], dtype=np.float32)  # noqa: E731
                                    else:
                                        st = state
                                        get_prob = lambda idx, _lt=logits_t, _pm=pos_map: _slice_prob(_lt, _pm[idx])  # noqa: E731
                            else:
                                proc.reset_all_prompts(state)
                                st = proc.set_text_prompt(ph, state)
                                _worker_progress.get()()
                                sc_arr = np.asarray(st["scores"].detach().float().cpu().numpy(), dtype=np.float32)
                                dboxes_arr = np.asarray(st["boxes"].detach().float().cpu().numpy(), dtype=np.float32)
                                logits_t = st["masks_logits"]
                                phrase_bytes = len(sc_arr) * h * w * 4
                                if local_uses.get(ph, 0) > 1 and cache_bytes + phrase_bytes <= _PHRASE_CACHE_RAM_LIMIT:
                                    probs_cached = [_slice_prob(logits_t, i) for i in range(len(sc_arr))]
                                    phrase_cache[ph] = (sc_arr, dboxes_arr, probs_cached)
                                    cache_bytes += phrase_bytes
                                    proc.reset_all_prompts(st)
                                    st = None
                                    get_prob = lambda idx, _pc=probs_cached: _pc[idx]  # noqa: E731
                                else:
                                    get_prob = lambda idx, _lt=logits_t: _slice_prob(_lt, idx)  # noqa: E731
                                cand_pairs = _build_cand_pairs(p, sc_arr, dboxes_arr, has_b=has_b)
                                if not cand_pairs:
                                    continue
                                top_possible = cand_pairs[0][0]
                                if top_possible < min_threshold:
                                    continue
                                if top_possible < threshold and top_possible <= best_top:
                                    continue

                            # Optional point-filter prepass (only when has_t and not has_b and has_pt).
                            eval_pairs = cand_pairs
                            if has_pt and not has_b:
                                pt_pairs = []
                                for s_i, raw_i in cand_pairs:
                                    pr_i = get_prob(raw_i)
                                    hm_i = pr_i > mask_threshold
                                    pos_ok = all(
                                        hm_i[min(h - 1, max(0, int(round(py)))), min(w - 1, max(0, int(round(px))))]
                                        for px, py in p["points"]
                                    )
                                    neg_ok = all(
                                        not hm_i[min(h - 1, max(0, int(round(ny)))), min(w - 1, max(0, int(round(nx))))]
                                        for nx, ny in p["negative_points"]
                                    )
                                    del pr_i, hm_i
                                    if pos_ok and neg_ok:
                                        pt_pairs.append((s_i, raw_i))
                                if pt_pairs:
                                    eval_pairs = pt_pairs
                                    if eval_pairs[0][0] < min_threshold:
                                        continue
                                    if eval_pairs[0][0] < threshold and eval_pairs[0][0] <= best_top:
                                        continue

                            # Stream masks of THIS phrase one at a time, applying Rule 1 (>= threshold)
                            # or Rule 2 (best > best_top with >= max(min_threshold, 0.80 * top)) + superset filter.
                            mode = None  # "above" or "fallback"
                            top_s = -1.0
                            floor_s = min_threshold
                            kept_pcs: list[tuple[float, _PackedCrop, _SoftCrop | None, int]] = []
                            union = None
                            soft = None
                            soft_bytes = 0
                            can_accumulate_live = not need_side

                            for s_i, raw_i in eval_pairs:
                                if mode == "above" and s_i < threshold:
                                    break
                                if mode == "fallback" and s_i < floor_s:
                                    break
                                if mode is None:
                                    if s_i < min_threshold:
                                        break
                                    if s_i < threshold and s_i <= best_top:
                                        break
                                pr_i = get_prob(raw_i)
                                hm_i = pr_i > mask_threshold
                                if not hm_i.any():
                                    del pr_i, hm_i
                                    continue
                                if mode is None:
                                    if s_i >= threshold:
                                        mode = "above"
                                    else:
                                        if s_i < min_threshold or s_i <= best_top:
                                            del pr_i, hm_i
                                            break
                                        mode = "fallback"
                                        top_s = s_i
                                        floor_s = max(min_threshold, 0.80 * top_s)
                                pc = _PackedCrop(hm_i)
                                del hm_i
                                # Drop coarse superset duplicates enclosing a higher-scoring sub-part.
                                is_sup = False
                                for _, prev_pc, _, _ in kept_pcs:
                                    if prev_pc.area > 0 and pc.area >= 2.5 * prev_pc.area and pc.intersection_area(prev_pc) >= 0.80 * prev_pc.area:
                                        is_sup = True
                                        break
                                if is_sup:
                                    del pr_i, pc
                                    continue

                                sc_obj = None
                                if self.keep_instances or not can_accumulate_live:
                                    pad_use = max(h, w) if not can_accumulate_live else soft_pad
                                    est_bytes = (min(w, pc.box[2] + pad_use) - max(0, pc.box[0] - pad_use)) * (
                                        min(h, pc.box[3] + pad_use) - max(0, pc.box[1] - pad_use)
                                    ) * 4
                                    sp_path = _next_spill_path() if (spill_dir is not None and soft_bytes + est_bytes > _SOFT_CROP_RAM_LIMIT) else None
                                    sc_obj = _SoftCrop(pr_i, pc.box, pad=pad_use, spill_path=sp_path)
                                    if sp_path is None:
                                        soft_bytes += sc_obj.nbytes
                                kept_pcs.append((s_i, pc, sc_obj, raw_i))

                                if can_accumulate_live:
                                    if union is None:
                                        union = pc.unpack_full()
                                        soft = np.clip(pr_i, 0.0, 1.0)
                                    else:
                                        x0, y0, x1, y1 = pc.box
                                        union[y0:y1, x0:x1] |= pc.unpack_crop()
                                        np.maximum(soft, np.clip(pr_i, 0.0, 1.0), out=soft)
                                del pr_i

                                if singular and can_accumulate_live:
                                    break

                            if not kept_pcs:
                                continue

                            # Apply side filter if needed (multi-instance left/right disambiguation), then singular.
                            if need_side and len(kept_pcs) > 1:
                                on_side = [t for t in kept_pcs if fg is not None and geo_side(t[1].unpack_full(), fg, yaw, None) == want_side]
                                if on_side:
                                    kept_set = {id(t) for t in on_side}
                                    for t in kept_pcs:
                                        if id(t) not in kept_set and isinstance(t[2], _SoftCrop):
                                            t[2].unlink()
                                    kept_pcs = on_side
                                else:
                                    left_is_right_of_image = a_yaw <= 60.0
                                    pick_max_x = (want_side == "left") == left_is_right_of_image
                                    chosen_t = max(kept_pcs, key=lambda t: t[1].mean_x) if pick_max_x else min(kept_pcs, key=lambda t: t[1].mean_x)
                                    for t in kept_pcs:
                                        if t is not chosen_t and isinstance(t[2], _SoftCrop):
                                            t[2].unlink()
                                    kept_pcs = [chosen_t]
                            if singular and len(kept_pcs) > 1:
                                for t in kept_pcs[1:]:
                                    if isinstance(t[2], _SoftCrop):
                                        t[2].unlink()
                                kept_pcs = [kept_pcs[0]]

                            if not can_accumulate_live:
                                union = np.zeros((h, w), dtype=bool)
                                soft = np.zeros((h, w), dtype=np.float32)
                                for _, pc, sc_obj, _ in kept_pcs:
                                    x0, y0, x1, y1 = pc.box
                                    union[y0:y1, x0:x1] |= pc.unpack_crop()
                                    if sc_obj is not None:
                                        np.maximum(soft, np.clip(sc_obj.unpack_full(), 0.0, 1.0), out=soft)
                                    else:
                                        soft[y0:y1, x0:x1] = np.maximum(soft[y0:y1, x0:x1], pc.unpack_crop().astype(np.float32))
                                if not self.keep_instances:
                                    for _, _, sc_obj, _ in kept_pcs:
                                        if isinstance(sc_obj, _SoftCrop):
                                            sc_obj.unlink()

                            single_out = [(s_k, pc_k, sc_k) for s_k, pc_k, sc_k, _ in kept_pcs] if self.keep_instances else None
                            kept_scores = [round(t[0], 4) for t in kept_pcs]
                            res_tuple = (top_s, ph, union, soft, kept_scores, single_out)

                            if mode == "above":
                                _cleanup_result(best)
                                best = None
                                winner = res_tuple
                                break
                            else:
                                _cleanup_result(best)
                                best = res_tuple
                        finally:
                            if st is not None:
                                proc.reset_all_prompts(st)
                                st = None
                            get_prob = None
                            logits_t = None

                    picked = winner if winner is not None else best
                    if picked is None:
                        return None, None, None, [], ([] if self.keep_instances else None)
                    _, chosen_ph, union, soft, kept_scores, single_out = picked
                    # Clip to foreground unless the mask intentionally targets the exterior background (>60% outside fg).
                    if fg is not None:
                        if union.shape != fg.shape:
                            raise ValueError(f"Unexpected mask size {union.shape}, expected {fg.shape}")
                        trimmed = union & fg
                        if trimmed.any() and int(trimmed.sum()) >= 0.40 * int(union.sum()):
                            union = trimmed
                            soft = soft * fg.astype(np.float32)
                    return union, soft, chosen_ph, kept_scores, single_out

                for p in parts:
                    if p.get("mask") is not None:
                        out_rows.append({"part": p, "supplied": True})
                        continue
                    has_t = bool(p["phrases"])
                    has_b = p["box"] is not None or bool(p["negative_boxes"])
                    has_pt = bool(p["points"]) or bool(p["negative_points"])

                    if has_t and not has_b:
                        hm, sp, chosen, scores, single = _stream_part_phrases(p, has_b=False, has_pt=has_pt)
                        _release_part_phrases(p)
                        if (hm is None or not hm.any()) and has_pt:
                            # Fallback to interactive point predictor if text missed.
                            pts = np.array(p["points"] + p["negative_points"], dtype=np.float32)
                            lbls = np.array([1] * len(p["points"]) + [0] * len(p["negative_points"]), dtype=np.int32)
                            logits_3, ious_3, _ = model.predict_inst(
                                state, point_coords=pts, point_labels=lbls, multimask_output=True, return_logits=True
                            )
                            hm, sp, sc_val = _pick_sam_candidate(
                                logits_3, ious_3, pos_pts=p["points"], neg_pts=p["negative_points"]
                            )
                            if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                                hm = hm & fg
                                sp = sp * fg.astype(np.float32)
                            out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sc_val, 4)], "method": "sam3_points"})
                        else:
                            out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "sam3_text", "instances": single})

                    elif has_t and has_b:
                        hm, sp, chosen, scores, single = _stream_part_phrases(p, has_b=True, has_pt=has_pt)
                        _release_part_phrases(p)
                        if hm is None or not hm.any():
                            # Fallback to interactive geometric predictor when text alone missed the boxed region.
                            box_np = np.array(p["box"], dtype=np.float32) if p["box"] is not None else None
                            pts_all = p["points"] + p["negative_points"]
                            pts_np = np.array(pts_all, dtype=np.float32) if pts_all else None
                            lbl_np = np.array([1] * len(p["points"]) + [0] * len(p["negative_points"]), dtype=np.int32) if pts_all else None
                            logits_3, ious_3, _ = model.predict_inst(
                                state, point_coords=pts_np, point_labels=lbl_np, box=box_np,
                                multimask_output=True, return_logits=True,
                            )
                            hm, sp, sc_val = _pick_sam_candidate(
                                logits_3, ious_3, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                            )
                            scores = [round(sc_val, 4)]
                            chosen = p["phrases"][0]
                        out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "sam3_text_box", "instances": single})

                    else:
                        # Pure geometric prompt (box, points, or box + points) via SAM 3 interactive predictor.
                        box_np = np.array(p["box"], dtype=np.float32) if p["box"] is not None else None
                        pts_all = p["points"] + p["negative_points"]
                        pts_np = np.array(pts_all, dtype=np.float32) if pts_all else None
                        lbl_np = np.array([1] * len(p["points"]) + [0] * len(p["negative_points"]), dtype=np.int32) if pts_all else None
                        logits_3, ious_3, _ = model.predict_inst(
                            state, point_coords=pts_np, point_labels=lbl_np, box=box_np,
                            multimask_output=True, return_logits=True,
                        )
                        hm, sp, sc_val = _pick_sam_candidate(
                            logits_3, ious_3, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                        )
                        if mask_threshold != 0.5:
                            hm = sp > mask_threshold
                        if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                            hm = hm & fg
                            sp = sp * fg.astype(np.float32)
                        mname = "sam3_box_points" if (box_np is not None and pts_np is not None) else ("sam3_box" if box_np is not None else "sam3_points")
                        out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sc_val, 4)], "method": mname})
            return out_rows

        if self.engine == "grounded_sam2":
            emb, orig_sizes = self._sam2_embed(pil_rgb, image_key=image_key)
            unique_phrases: list[str] = []
            for p in parts:
                if p.get("mask") is None and p["phrases"]:
                    for ph in p["phrases"]:
                        if ph.lower() not in {u.lower() for u in unique_phrases}:
                            unique_phrases.append(ph)

            det_cache_key = ("dino", image_key, tuple(p.lower() for p in unique_phrases)) if image_key else None
            if det_cache_key and getattr(self, "_dino_cache_key", None) == det_cache_key:
                det_by_phrase = getattr(self, "_dino_cache_val")
            else:
                det_by_phrase = {ph.lower(): [] for ph in unique_phrases}
                if unique_phrases:
                    gp = self.models["dino_proc"]
                    gm = self.models["dino_model"]
                    # Chunk into groups of 16 phrases so GroundingDINO's 256-token BERT limit never truncates large sweeps.
                    det_floor = 0.08
                    amp_dev = "cuda" if self.on_gpu else "cpu"
                    for start in range(0, len(unique_phrases), 16):
                        chunk = unique_phrases[start:start + 16]
                        ginp = gp(images=pil_rgb, text=[[c.lower() for c in chunk]], return_tensors="pt").to(self.device)
                        with torch.inference_mode(), torch.autocast(amp_dev, dtype=torch.bfloat16):
                            gout = gm(**ginp)
                        gres = gp.post_process_grounded_object_detection(
                            gout, ginp.input_ids, threshold=det_floor, text_threshold=det_floor, target_sizes=[(h, w)]
                        )[0]
                        del ginp, gout
                        tlabels = gres.get("text_labels") or gres.get("labels") or []
                        for box_t, sc_t, lbl in zip(gres["boxes"].cpu().tolist(), gres["scores"].cpu().tolist(), tlabels):
                            lbl_low = str(lbl).strip().lower()
                            if not lbl_low:
                                continue
                            for c in chunk:
                                cl = c.lower()
                                if lbl_low == cl or lbl_low in cl or cl in lbl_low:
                                    det_by_phrase.setdefault(cl, []).append((float(sc_t), [float(v) for v in box_t]))
                if det_cache_key:
                    self._dino_cache_key = det_cache_key
                    self._dino_cache_val = det_by_phrase

            for p in parts:
                if p.get("mask") is not None:
                    out_rows.append({"part": p, "supplied": True})
                    continue
                if p["phrases"]:
                    cand_outs = []
                    for ph in p["phrases"]:
                        dets = sorted(det_by_phrase.get(ph.lower(), []), key=lambda t: -t[0])[:6]
                        if p["box"] is not None:
                            matched = [
                                (s * (0.40 + 0.60 * _box_iou_xyxy(b, p["box"])), b)
                                for s, b in dets
                                if _box_iou_xyxy(b, p["box"]) >= 0.50
                            ]
                            matched.sort(key=lambda t: -t[0])
                            dets = matched[:1] if matched else [(0.55, p["box"])]
                        sc_l, mk_l, pr_l = [], [], []
                        for det_sc, det_box in dets:
                            hm_i, sp_i, sam_sc = self._sam2_predict_one(
                                pil_rgb, emb, orig_sizes, box=det_box, pos_pts=p["points"], neg_pts=p["negative_points"]
                            )
                            if mask_threshold != 0.5:
                                hm_i = sp_i > mask_threshold
                            comb_sc = float(math.sqrt(max(0.0, det_sc) * max(0.0, sam_sc)))
                            sc_l.append(comb_sc)
                            mk_l.append(hm_i)
                            pr_l.append(sp_i)
                        cand_outs.append((ph, sc_l, mk_l, pr_l))
                    # GroundingDINO detection probabilities are lower-magnitude than SAM3 presence logits; scale threshold smoothly.
                    eff_th = min(threshold, 0.35)
                    eff_min = min(min_threshold, 0.12)
                    single = [] if self.keep_instances else None
                    hm, sp, chosen, scores = select_instances(
                        cand_outs, collect=single, threshold=eff_th, min_threshold=eff_min,
                        side=p["side"], fg=fg, yaw=yaw,
                        singular=True if p["box"] is not None else p["singular"],
                        return_soft=True,
                    )
                    out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "grounded_sam2_text", "instances": single})
                else:
                    hm, sp, sam_sc = self._sam2_predict_one(
                        pil_rgb, emb, orig_sizes, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                    )
                    if mask_threshold != 0.5:
                        hm = sp > mask_threshold
                    if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                        hm = hm & fg
                        sp = sp * fg.astype(np.float32)
                    out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sam_sc, 4)], "method": "sam2_geometry"})
            return out_rows

        if self.engine in ("florence2_sam2", "florence2"):
            from PIL import Image, ImageDraw

            fp = self.models["fl_proc"]
            fm = self.models["fl_model"]
            fdtype = self.models["fl_dtype"]
            emb, orig_sizes = (self._sam2_embed(pil_rgb, image_key=image_key) if self.engine == "florence2_sam2" else (None, None))

            def _florence_boxes(phrase: str) -> list[list[float]]:
                task = "<OPEN_VOCABULARY_DETECTION>"
                finp = fp(text=f"{task}{phrase}", images=pil_rgb, return_tensors="pt")
                inp_ids = finp["input_ids"].to(self.device)
                pix = finp["pixel_values"].to(self.device, dtype=fdtype)
                with torch.inference_mode():
                    gen = fm.generate(input_ids=inp_ids, pixel_values=pix, max_new_tokens=256, do_sample=False, num_beams=1)
                txt = fp.batch_decode(gen, skip_special_tokens=False)[0]
                parsed = fp.post_process_generation(txt, task=task, image_size=(w, h)).get(task) or {}
                boxes = []
                for b in parsed.get("bboxes") or []:
                    if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                        boxes.append([float(v) for v in b])
                for poly in parsed.get("polygons") or []:
                    for ring in (poly if poly and isinstance(poly[0], (list, tuple)) else [poly]):
                        if len(ring) >= 6:
                            xs_p, ys_p = ring[0::2], ring[1::2]
                            if max(xs_p) > min(xs_p) and max(ys_p) > min(ys_p):
                                boxes.append([float(min(xs_p)), float(min(ys_p)), float(max(xs_p)), float(max(ys_p))])
                return boxes

            def _florence_poly_mask(phrase: str):
                task = "<REFERRING_EXPRESSION_SEGMENTATION>"
                finp = fp(text=f"{task}{phrase}", images=pil_rgb, return_tensors="pt")
                inp_ids = finp["input_ids"].to(self.device)
                pix = finp["pixel_values"].to(self.device, dtype=fdtype)
                with torch.inference_mode():
                    gen = fm.generate(input_ids=inp_ids, pixel_values=pix, max_new_tokens=512, do_sample=False, num_beams=1)
                txt = fp.batch_decode(gen, skip_special_tokens=False)[0]
                parsed = fp.post_process_generation(txt, task=task, image_size=(w, h)).get(task) or {}
                polys = parsed.get("polygons") or []
                # 4x supersampled rasterisation for smooth soft anti-aliased edges.
                ss = 4
                canvas = Image.new("L", (w * ss, h * ss), 0)
                draw = ImageDraw.Draw(canvas)
                drew = False
                for poly_group in polys:
                    rings = poly_group if (poly_group and isinstance(poly_group[0], (list, tuple))) else [poly_group]
                    for ring in rings:
                        if len(ring) >= 6:
                            pts_ss = [(float(ring[k]) * ss, float(ring[k + 1]) * ss) for k in range(0, len(ring) - 1, 2)]
                            if len(pts_ss) >= 3:
                                draw.polygon(pts_ss, fill=255)
                                drew = True
                if not drew:
                    return None, None
                aa = canvas.resize((w, h), Image.Resampling.BILINEAR)
                sp = np.asarray(aa, dtype=np.float32) / 255.0
                hm = sp > mask_threshold
                return (hm if hm.any() else None), sp

            phrase_box_cache: dict[str, list[list[float]]] = {}
            phrase_poly_cache: dict[str, tuple] = {}
            for p in parts:
                if p.get("mask") is not None:
                    out_rows.append({"part": p, "supplied": True})
                    continue
                if self.engine == "florence2":
                    hm, sp, chosen, scores = None, None, None, []
                    for ph in p["phrases"]:
                        if ph not in phrase_poly_cache:
                            phrase_poly_cache[ph] = _florence_poly_mask(ph)
                        hm_i, sp_i = phrase_poly_cache[ph]
                        if hm_i is not None and hm_i.any():
                            hm, sp, chosen, scores = hm_i, sp_i, ph, [0.75]
                            break
                    if hm is not None and fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                        hm = hm & fg
                        sp = sp * fg.astype(np.float32)
                    out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "florence2_polygon"})
                else:
                    if p["phrases"]:
                        cand_outs = []
                        for ph in p["phrases"]:
                            if ph not in phrase_box_cache:
                                boxes = _florence_boxes(ph)
                                if not boxes:
                                    hm_p, _ = _florence_poly_mask(ph)
                                    if hm_p is not None and hm_p.any():
                                        ys_p, xs_p = np.nonzero(hm_p)
                                        boxes = [[float(xs_p.min()), float(ys_p.min()), float(xs_p.max() + 1), float(ys_p.max() + 1)]]
                                phrase_box_cache[ph] = boxes
                            boxes = phrase_box_cache[ph][:6]
                            if p["box"] is not None:
                                boxes = [b for b in boxes if _box_iou_xyxy(b, p["box"]) >= 0.15] or [p["box"]]
                            sc_l, mk_l, pr_l = [], [], []
                            for b in boxes:
                                hm_i, sp_i, sam_sc = self._sam2_predict_one(
                                    pil_rgb, emb, orig_sizes, box=b, pos_pts=p["points"], neg_pts=p["negative_points"]
                                )
                                if mask_threshold != 0.5:
                                    hm_i = sp_i > mask_threshold
                                sc_l.append(float(sam_sc * 0.88))
                                mk_l.append(hm_i)
                                pr_l.append(sp_i)
                            cand_outs.append((ph, sc_l, mk_l, pr_l))
                        single = [] if self.keep_instances else None
                        hm, sp, chosen, scores = select_instances(
                            cand_outs, collect=single, threshold=min(threshold, 0.45), min_threshold=min_threshold,
                            side=p["side"], fg=fg, yaw=yaw, singular=p["singular"], return_soft=True,
                        )
                        out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "florence2_sam2_text", "instances": single})
                    else:
                        hm, sp, sam_sc = self._sam2_predict_one(
                            pil_rgb, emb, orig_sizes, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                        )
                        if mask_threshold != 0.5:
                            hm = sp > mask_threshold
                        if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                            hm = hm & fg
                            sp = sp * fg.astype(np.float32)
                        out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sam_sc, 4)], "method": "sam2_geometry"})
            return out_rows

        if self.engine == "vlmsam":
            emb, orig_sizes = self._sam2_embed(pil_rgb, image_key=image_key)
            vp = self.models["vlm_proc"]
            vm = self.models["vlm_model"]
            text_parts = [p for p in parts if p.get("mask") is None and p["phrases"]]
            vlm_grounded: dict[str, list[tuple[list[float], list[float] | None]]] = {}
            # A joined thing goes by a plain number: its own id is made of two names and a model repeats only one.
            called = {id(p): f"thing {n}" if "member" in p else p["id"] for n, p in enumerate(text_parts, 1)}
            if text_parts:
                lines = "\n".join(f"- {called[id(p)]}: {p['phrases'][0]}" for p in text_parts)
                prompt = (
                    "Locate each of the following visible parts or regions in this image:\n"
                    f"{lines}\n"
                    "Return JSON list only: [{\"name\": exact id, \"bbox_2d\": [x1, y1, x2, y2], \"point_2d\": [x, y]}] "
                    "using 0-1000 image coordinates. Omit parts that are not present."
                )
                messages = [{"role": "user", "content": [{"type": "image", "image": pil_rgb}, {"type": "text", "text": prompt}]}]
                batch_in = vp.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                ).to(self.device)
                max_tok = max(600, 200 * len(text_parts))  # one row per visible piece
                with torch.inference_mode():
                    gen = vm.generate(**batch_in, max_new_tokens=max_tok, do_sample=False)
                ans = vp.decode(gen[0, batch_in["input_ids"].shape[1]:], skip_special_tokens=True)
                for d in read_boxes(ans):
                    nm = str(d.get("name") or "").strip()
                    b = d.get("bbox_2d")
                    if nm and isinstance(b, list) and len(b) == 4 and all(isinstance(x, (int, float)) for x in b):
                        x1, y1, x2, y2 = b[0] * w / 1000.0, b[1] * h / 1000.0, b[2] * w / 1000.0, b[3] * h / 1000.0
                        bx = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
                        if bx[2] > bx[0] + 1 and bx[3] > bx[1] + 1:
                            pt = d.get("point_2d")
                            pt_px = None
                            if isinstance(pt, list) and len(pt) == 2 and all(isinstance(x, (int, float)) for x in pt):
                                px, py = pt[0] * w / 1000.0, pt[1] * h / 1000.0
                                if bx[0] <= px <= bx[2] and bx[1] <= py <= bx[3]:
                                    pt_px = [px, py]
                            vlm_grounded.setdefault(nm, []).append((bx, pt_px))

            for p in parts:
                if p.get("mask") is not None:
                    out_rows.append({"part": p, "supplied": True})
                    continue
                if p["phrases"]:
                    g = vlm_grounded.get(called[id(p)])
                    if g is None:
                        out_rows.append({"part": p, "hard": None, "soft": None, "phrase": None, "scores": [], "method": "vlmsam_text"})
                        continue
                    if p["box"] is not None or p["points"] or p["singular"]:
                        g = g[:1]
                    tries = [
                        self._sam2_predict_one(
                            pil_rgb, emb, orig_sizes, box=p["box"] if p["box"] is not None else bx,
                            pos_pts=p["points"] or ([pt_px] if pt_px is not None else []), neg_pts=p["negative_points"]
                        )
                        for bx, pt_px in g
                    ]
                    hm = np.logical_or.reduce([t[0] for t in tries])
                    sp = np.maximum.reduce([t[1] for t in tries])
                    sam_sc = min(t[2] for t in tries)
                    if mask_threshold != 0.5:
                        hm = sp > mask_threshold
                    if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                        hm = hm & fg
                        sp = sp * fg.astype(np.float32)
                    out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": p["phrases"][0], "scores": [round(sam_sc * 0.90, 4)], "method": "vlmsam_text"})
                else:
                    hm, sp, sam_sc = self._sam2_predict_one(
                        pil_rgb, emb, orig_sizes, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                    )
                    if mask_threshold != 0.5:
                        hm = sp > mask_threshold
                    if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                        hm = hm & fg
                        sp = sp * fg.astype(np.float32)
                    out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sam_sc, 4)], "method": "sam2_geometry"})
            return out_rows

        if self.engine == "clipseg":
            import torch.nn.functional as F

            cp = self.models["cs_proc"]
            cm = self.models["cs_model"]
            unique_phrases = []
            for p in parts:
                if p.get("mask") is None and p["phrases"]:
                    for ph in p["phrases"]:
                        if ph not in unique_phrases:
                            unique_phrases.append(ph)
            prob_by_phrase: dict[str, object] = {}
            if unique_phrases:
                for start in range(0, len(unique_phrases), 16):
                    chunk = unique_phrases[start:start + 16]
                    cinp = cp(text=chunk, images=[pil_rgb] * len(chunk), padding=True, return_tensors="pt").to(self.device)
                    with torch.inference_mode():
                        cout = cm(**cinp)
                    logits = cout.logits
                    if logits.ndim == 2:
                        logits = logits.unsqueeze(0)
                    up = F.interpolate(logits.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
                    probs = torch.sigmoid(up).detach().cpu().float().numpy()
                    for ph, pr in zip(chunk, probs):
                        prob_by_phrase[ph] = pr

            for p in parts:
                if p.get("mask") is not None:
                    out_rows.append({"part": p, "supplied": True})
                    continue
                best_ph, best_hm, best_sp, best_sc = None, None, None, 0.0
                for ph in p["phrases"]:
                    pr = prob_by_phrase.get(ph)
                    if pr is None:
                        continue
                    pr = pr.copy()
                    if p["box"] is not None:
                        bx0, by0, bx1, by1 = (int(round(v)) for v in p["box"])
                        win = np.zeros_like(pr)
                        win[max(0, by0):min(h, by1), max(0, bx0):min(w, bx1)] = 1.0
                        pr *= win
                    hm_i = pr >= max(0.35, float(mask_threshold) * 0.85)
                    if hm_i.any():
                        sc_i = float(np.percentile(pr[hm_i], 90))
                        if sc_i >= min_threshold and sc_i > best_sc:
                            best_sc, best_ph, best_hm, best_sp = sc_i, ph, hm_i, pr
                if best_hm is not None and fg is not None and (best_hm & fg).any() and int((best_hm & fg).sum()) >= 0.4 * int(best_hm.sum()):
                    best_hm = best_hm & fg
                    best_sp = best_sp * fg.astype(np.float32)
                out_rows.append({
                    "part": p,
                    "hard": best_hm,
                    "soft": best_sp,
                    "phrase": best_ph,
                    "scores": [round(best_sc, 4)] if best_hm is not None else [],
                    "method": "clipseg_text",
                })
            return out_rows

        if self.engine == "sam2":
            emb, orig_sizes = self._sam2_embed(pil_rgb, image_key=image_key)
            for p in parts:
                if p.get("mask") is not None:
                    out_rows.append({"part": p, "supplied": True})
                    continue
                hm, sp, sam_sc = self._sam2_predict_one(
                    pil_rgb, emb, orig_sizes, box=p["box"], pos_pts=p["points"], neg_pts=p["negative_points"]
                )
                if mask_threshold != 0.5:
                    hm = sp > mask_threshold
                if fg is not None and (hm & fg).any() and int((hm & fg).sum()) >= 0.4 * int(hm.sum()):
                    hm = hm & fg
                    sp = sp * fg.astype(np.float32)
                mname = "sam2_box_points" if (p["box"] is not None and (p["points"] or p["negative_points"])) else ("sam2_box" if p["box"] is not None else "sam2_points")
                out_rows.append({"part": p, "hard": hm, "soft": sp, "phrase": None, "scores": [round(sam_sc, 4)], "method": mname})
            return out_rows

        raise ValueError(f"unsupported engine {self.engine!r}")


def load_rgba8(path) -> "np.ndarray":
    """8-bit straight-alpha RGBA array of an input image in stored pixel order (EXIF orientation ignored).

    Uses the transform block's loader so 16-bit images are scaled to 8 bits instead of saturating
    (Pillow's convert("RGBA") turns 16-bit greyscale nearly all white) and palettes keep transparency.
    """
    import numpy as np
    import transform

    r = transform.load(path, exif="ignore")
    if r.mode == "P":
        r = transform._expand_palette(r)
    px = r.px
    if r.bits == 16:
        px = ((px.astype(np.uint32) + 128) // 257).astype(np.uint8)
    px = np.asarray(px, np.uint8)
    if r.mode == "L":
        return np.dstack([px[..., 0]] * 3 + [np.full(px.shape[:2], 255, np.uint8)])
    if r.mode == "LA":
        return np.dstack([px[..., 0]] * 3 + [px[..., 1]])
    if r.mode == "RGB":
        return np.dstack([px, np.full(px.shape[:2], 255, np.uint8)])
    return np.ascontiguousarray(px[..., :4])


def _load_supplied_mask(mask_spec, size: tuple[int, int]):
    import numpy as np
    from PIL import Image

    w, h = size
    if isinstance(mask_spec, np.ndarray):
        arr = mask_spec
        if arr.dtype == bool:
            u8 = arr.astype(np.uint8) * 255
        else:
            u8 = np.asarray(arr, dtype=np.uint8)
        if u8.shape[:2] != (h, w):
            u8 = np.asarray(Image.fromarray(u8).resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8)
    else:
        with Image.open(mask_spec) as im:
            m_im = im.convert("L")
            if m_im.size != (w, h):
                m_im = m_im.resize((w, h), Image.Resampling.NEAREST)
            u8 = np.asarray(m_im, dtype=np.uint8)
    return u8 >= 128, u8.astype(np.float32) / 255.0


def _prepare_entry(entry, clip_foreground, legacy_format, mask_mode):
    import numpy as np
    import pixel_layers
    from PIL import Image

    rgba = load_rgba8(entry["image"])
    clip = "flat" if legacy_format and clip_foreground == "auto" else clip_foreground
    foreground, alpha = resolve_foreground_mask(rgba, mode=clip, fill_holes=not legacy_format)
    share_mask = foreground
    if share_mask is None:
        share_mask = (np.ones(rgba.shape[:2], dtype=bool) if clip == "none"
                      else figure_mask(rgba, fill_holes=not legacy_format))
    grid = pixel_layers.measured(rgba[..., :3]) if (not legacy_format and mask_mode == "hard") else None
    rgb = _rgba_to_composited_rgb(Image.fromarray(rgba, "RGBA"))
    parts = normalize_parts(entry.get("parts", entry.get("elements")), entry.get("vocabulary"))
    return rgba, clip, foreground, alpha, share_mask, grid, rgb, parts


OPEN_ENTRIES = 8        # so many pictures at most wait for their second half
SAM3_PROMPT_CHUNK = 16  # max parts queried before flushing SAM 3 masks to disk / packed bools
_DEFERRED_SOFT_RAM_LIMIT = 32 * 1024 * 1024  # cap cumulative in-RAM soft crops across entries waiting off-card
LOAD_DEADLINE_SECONDS = 90
_kept: dict | None = None      # a helper that stays keeps its one loaded engine here; None in every other process


def _trim_glibc_only() -> None:
    """Return freed glibc heap arenas without a full Python GC sweep (sub-millisecond)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _trim_host_ram() -> None:
    """Release freed Python objects and glibc heap arenas back to the OS (best-effort)."""
    import gc

    gc.collect()
    _trim_glibc_only()


def _pack_bool(mask):
    import numpy as np
    arr = np.asarray(mask, dtype=bool)
    return (np.packbits(arr.ravel()), arr.shape)


def _unpack_bool(packed):
    import numpy as np
    bits, shape = packed
    return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)


def _engine(engine, **how):
    """The loaded engine of this helper when it fits the question, else a new one."""
    key = json.dumps([engine, how], sort_keys=True)
    if _kept is None or engine != "sam3":
        return _InsideWorkerEngine(engine, **how)
    if key not in _kept:
        _kept.clear()
        made = _InsideWorkerEngine(engine, **how)
        made.stays = made.on_gpu
        _kept[key] = made
    return _kept[key]


def _process_entry(entry: dict, **how) -> dict:
    """One entry in one go."""
    steps = _entry_steps(entry, **how)
    next(steps)
    return _finished(steps)


def _finished(steps) -> dict:
    """The second half of an entry: the masks are put in order and written, without the card."""
    try:
        next(steps)
    except StopIteration as end:
        return end.value
    raise RuntimeError("an entry has two halves")


def _entry_steps(
    entry: dict,
    *,
    runner: _InsideWorkerEngine | None = None,
    predictor=None,
    engine: str = DEFAULT_ENGINE,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
    mask_mode: str = "hard",
    overlap: str = "over_under",
    clip_foreground: str = "auto",
    feather: int = 0,
    find_unnamed: bool = False,
    min_unnamed_share: float = 0.01,
    legacy_format: bool = False,
    carve_overlaps: bool = False,
    instances: bool = False,
    prepared=None,
    defer_postprocess: bool = False,
    deferred_ram: list | None = None,
    image_facts_cache: dict | None = None,
    image_facts_key=None,
):
    """One entry in two halves: up to the `yield` it needs the model, after it only the processor. Returns the report."""
    import numpy as np
    from PIL import Image

    t0 = time.perf_counter()
    rgba_np, eff_clip, fg, alpha_f, fg_for_share, grid, pil_rgb, parts = (
        prepared if prepared is not None else _prepare_entry(entry, clip_foreground, legacy_format, mask_mode))
    h, w = rgba_np.shape[:2]
    total_px = max(1, h * w)

    fg_px = max(1, int(fg_for_share.sum()))
    yaw = float(entry.get("yaw", 0.0))

    out_dir = Path(entry["out"])
    sweep_cfg = entry.get("sweep") or {}
    spill_dir: Path | None = None
    staged_files: list[Path] = []
    entry_ram_bytes = 0

    def _ensure_spill_dir() -> Path:
        nonlocal spill_dir
        if spill_dir is None:
            out_dir.mkdir(parents=True, exist_ok=True)
            spill_dir = Path(tempfile.mkdtemp(prefix=".seg-spill-", dir=str(out_dir)))
        return spill_dir

    if predictor is not None:
        all_phrases: list[str] = []
        for p in parts:
            for ph in p["phrases"]:
                if ph not in all_phrases:
                    all_phrases.append(ph)
        pred_list = predictor(pil_rgb, all_phrases) if all_phrases else []
        raw_map = dict(zip(all_phrases, pred_list))
        predicted = []
        for p in parts:
            if p.get("mask") is not None:
                predicted.append({"part": p, "supplied": True})
                continue
            cand_outs = [(ph, *raw_map[ph]) for ph in p["phrases"] if ph in raw_map]
            if p.get("within"):
                cand_outs = [(ph, [s if (at := _mask_bbox_yx(np.asarray(m, bool))) and _lies_in((at[2], at[0], at[3], at[1]), p["within"]) else -1.0
                                   for s, m in zip(scores, masks)], masks, *rest) for ph, scores, masks, *rest in cand_outs]
            single = [] if instances else None
            hm, sp, chosen, scores = select_instances(
                cand_outs,
                collect=single,
                threshold=threshold,
                min_threshold=min_threshold,
                side=p["side"],
                fg=fg,
                yaw=yaw,
                singular=p["singular"],
                return_soft=True,
            )
            predicted.append({"part": p, "hard": hm, "soft": sp, "phrase": chosen, "scores": scores, "method": "predictor", "instances": single})
    else:
        assert runner is not None
        runner.keep_instances = instances
        from worker_run import gpu_work, progress

        if runner.engine == "sam3":
            chunk_size = max(1, int(SAM3_PROMPT_CHUNK))
            chunks = _chunk_parts_by_phrases(parts, chunk_size)
            direct_stream = (
                not defer_postprocess
                and overlap == "allow"
                and not legacy_format
                and not (entry.get("vocabulary") is not None and sweep_cfg.get("filter", True))
                and not any("member" in p for p in parts)
            )
            if direct_stream:
                out_dir.mkdir(parents=True, exist_ok=True)
                spill_dir = Path(tempfile.mkdtemp(prefix=".seg-spill-", dir=out_dir))
                (out_dir / "masks").mkdir(parents=True, exist_ok=True)
                if instances:
                    (out_dir / "instances").mkdir(exist_ok=True)
            elif not defer_postprocess and (len(chunks) > 1 or h * w > 2_000_000):
                out_dir.mkdir(parents=True, exist_ok=True)
                spill_dir = Path(tempfile.mkdtemp(prefix=".seg-spill-", dir=str(out_dir)))

            soft_pad_defer = max(4, int(feather) + 5) if mask_mode == "soft" else 0
            has_vocab_family = bool(entry.get("vocabulary") is not None and sweep_cfg.get("filter", True))
            predicted = []
            part_idx = 0
            try:
                for ch in chunks:
                    with gpu_work():
                        ch_rows = runner.predict_image(
                            pil_rgb,
                            ch,
                            image_key=str(entry["image"]),
                            threshold=threshold,
                            min_threshold=min_threshold,
                            mask_threshold=mask_threshold,
                            fg=fg,
                            yaw=yaw,
                            feather=feather,
                            spill_dir=spill_dir,
                        )
                    for row in ch_rows:
                        part_idx += 1
                        if row.get("supplied"):
                            predicted.append(row)
                            continue
                        hm, sp = row["hard"], row["soft"]
                        for mask in (hm, sp):
                            if mask is not None and np.shape(mask) != (h, w):
                                raise ValueError(f"Unexpected mask size for {row['part']['id']}: {np.shape(mask)}, expected {(h, w)}")
                        if hm is None or not np.asarray(hm).any():
                            row["hard"], row["soft"], row["instances"] = None, None, None
                            predicted.append(row)
                            continue
                        hm_b = np.asarray(hm, dtype=bool)
                        if grid:
                            hm_b = _snap_mask_to_grid(hm_b, grid)
                        if defer_postprocess:
                            # Keep GPU phase free of CPU finalize/dilation/PNG work while bounding RAM tightly.
                            pc_hm = _PackedCrop(hm_b)
                            row["hard"] = pc_hm
                            row["_packed"] = True
                            if sp is not None:
                                need_full_sp = bool(has_vocab_family and row["part"].get("from_vocabulary") and row["part"].get("family"))
                                if need_full_sp:
                                    sp_path = _ensure_spill_dir() / f"sp_{part_idx:04d}.npy"
                                    np.save(sp_path, np.asarray(sp, dtype=np.float32))
                                    row["soft"] = sp_path
                                else:
                                    sx0 = max(0, pc_hm.box[0] - soft_pad_defer)
                                    sy0 = max(0, pc_hm.box[1] - soft_pad_defer)
                                    sx1 = min(w, pc_hm.box[2] + soft_pad_defer)
                                    sy1 = min(h, pc_hm.box[3] + soft_pad_defer)
                                    est = (sx1 - sx0) * (sy1 - sy0) * 4
                                    over_cap = deferred_ram is not None and (deferred_ram[0] + est > _DEFERRED_SOFT_RAM_LIMIT)
                                    sp_path = (_ensure_spill_dir() / f"sp_{part_idx:04d}.npy") if over_cap else None
                                    sc = _SoftCrop(sp, pc_hm.box, pad=soft_pad_defer, spill_path=sp_path)
                                    if sp_path is None and deferred_ram is not None:
                                        deferred_ram[0] += sc.nbytes
                                        entry_ram_bytes += sc.nbytes
                                    row["soft"] = sc
                            if instances and row.get("instances"):
                                packed_inst = []
                                for n_i, (s_i, m_i, p_i) in enumerate(row["instances"], 1):
                                    m_pc = m_i if isinstance(m_i, _PackedCrop) else _PackedCrop(m_i)
                                    if isinstance(p_i, _SoftCrop):
                                        if p_i.path is None and p_i.data is not None:
                                            if deferred_ram is not None and deferred_ram[0] + p_i.nbytes > _DEFERRED_SOFT_RAM_LIMIT:
                                                p_ref = _ensure_spill_dir() / f"isp_{part_idx:04d}_{n_i:02d}.npy"
                                                np.save(p_ref, p_i.data)
                                                p_i.data = None
                                                p_i.path = p_ref
                                            elif deferred_ram is not None:
                                                deferred_ram[0] += p_i.nbytes
                                                entry_ram_bytes += p_i.nbytes
                                        packed_inst.append((s_i, m_pc, p_i))
                                    elif p_i is not None:
                                        p_ref = _ensure_spill_dir() / f"isp_{part_idx:04d}_{n_i:02d}.npy"
                                        np.save(p_ref, np.asarray(p_i, dtype=np.float32))
                                        packed_inst.append((s_i, m_pc, p_ref))
                                    else:
                                        packed_inst.append((s_i, m_pc, None))
                                row["instances"] = packed_inst
                                row["_spilled_instances"] = True
                            del hm_b
                        elif direct_stream:
                            u8 = finalize_mask_u8(hm_b, sp, mask_mode=mask_mode, alpha_float=alpha_f, feather=feather)
                            stage_png = spill_dir / f".stage_{part_idx:04d}.png"
                            Image.fromarray(u8).save(stage_png)
                            staged_files.append(stage_png)
                            active = u8 >= (128 if mask_mode == "hard" else 16)
                            ys_a, xs_a = np.nonzero(active)
                            bbox = [int(xs_a.min()), int(ys_a.min()), int(xs_a.max()) + 1, int(ys_a.max()) + 1] if len(xs_a) else None
                            area_px = int((u8 > 127).sum()) if mask_mode == "hard" else round(float(u8.astype(np.float32).sum() / 255.0), 2)
                            conf = calibrate_confidence(row["scores"], sp, hm_b, engine=engine)
                            stage_inst = None
                            inst_facts = None
                            if instances:
                                raw_det = row.get("instances") or [(max(row["scores"] or [0.0]), hm_b, sp)]
                                inst_facts, i_gen = _iter_separate_instances(hm_b, raw_det)
                                stage_inst = []
                                for n_i, i_row in enumerate(i_gen, 1):
                                    iu8 = np.minimum(
                                        finalize_mask_u8(i_row["mask"], i_row["soft"], mask_mode=mask_mode,
                                                         alpha_float=alpha_f, feather=feather),
                                        u8,
                                    )
                                    ipng = spill_dir / f".stage_{part_idx:04d}_i{n_i:02d}.png"
                                    Image.fromarray(iu8).save(ipng)
                                    staged_files.append(ipng)
                                    ys_i, xs_i = np.nonzero(i_row["mask"])
                                    stage_inst.append({
                                        "stage_png": ipng,
                                        "score": i_row["score"],
                                        "area_px": len(xs_i),
                                        "box": [int(xs_i.min()), int(ys_i.min()), int(xs_i.max()) + 1, int(ys_i.max()) + 1],
                                    })
                                    del iu8, i_row
                                for det in raw_det:
                                    if len(det) >= 3 and isinstance(det[2], _SoftCrop):
                                        det[2].unlink()
                            row["hard"] = _pack_bool(hm_b)
                            row["soft"] = None
                            row["instances"] = None
                            row["_packed"] = True
                            row["_staged"] = {
                                "stage_png": stage_png,
                                "found": bool(len(xs_a) > 0),
                                "box": bbox,
                                "area_px": area_px,
                                "confidence": conf,
                                "instances": stage_inst,
                                "instance_facts": inst_facts,
                            }
                            del u8, hm_b
                        elif spill_dir is not None:
                            row["hard"] = _pack_bool(hm_b)
                            row["_packed"] = True
                            if sp is not None:
                                sp_path = spill_dir / f"sp_{part_idx:04d}.npy"
                                np.save(sp_path, np.asarray(sp, dtype=np.float32))
                                row["soft"] = sp_path
                            if instances and row.get("instances"):
                                spilled_inst = []
                                for n_i, (s_i, m_i, p_i) in enumerate(row["instances"], 1):
                                    m_pc = m_i if isinstance(m_i, _PackedCrop) else _PackedCrop(m_i)
                                    if isinstance(p_i, _SoftCrop):
                                        if p_i.path is None and p_i.data is not None:
                                            p_ref = spill_dir / f"isp_{part_idx:04d}_{n_i:02d}.npy"
                                            np.save(p_ref, p_i.data)
                                            p_i.data = None
                                            p_i.path = p_ref
                                        spilled_inst.append((s_i, m_pc, p_i))
                                    else:
                                        p_ref = None
                                        if p_i is not None:
                                            p_ref = spill_dir / f"isp_{part_idx:04d}_{n_i:02d}.npy"
                                            np.save(p_ref, np.asarray(p_i, dtype=np.float32))
                                        spilled_inst.append((s_i, m_pc, p_ref))
                                row["instances"] = spilled_inst
                                row["_spilled_instances"] = True
                            del hm_b
                        predicted.append(row)
                    del ch_rows
                    _trim_glibc_only()
                    progress.get()()
            except BaseException:
                import shutil
                if deferred_ram is not None and entry_ram_bytes:
                    deferred_ram[0] = max(0, deferred_ram[0] - entry_ram_bytes)
                    entry_ram_bytes = 0
                for sf in staged_files:
                    try:
                        sf.unlink(missing_ok=True)
                    except OSError:
                        pass
                if spill_dir is not None:
                    shutil.rmtree(spill_dir, ignore_errors=True)
                raise
        else:
            with gpu_work():
                predicted = runner.predict_image(
                    pil_rgb,
                    parts,
                    image_key=str(entry["image"]),
                    threshold=threshold,
                    min_threshold=min_threshold,
                    mask_threshold=mask_threshold,
                    fg=fg,
                    yaw=yaw,
                )
    # Resolve supplied masks and optionally sweep vocabulary entries.
    import shutil
    try:
        yield
        resolved_triples: list[tuple[dict, object, object]] = []
        all_records: list[dict] = []
        vocab_found: dict[str, object] = {}
        vocab_scores: dict[str, float] = {}
        detections: dict[int, list] = {}
        spilled_det: set[int] = set()

        def _load_sp(sp_val):
            return np.load(sp_val) if isinstance(sp_val, Path) else sp_val

        def _load_detections(rec, fallback_hard, fallback_sp):
            raw = detections.get(id(rec))
            if raw is None:
                return [(max(rec["scores"] or [0.0]), fallback_hard, fallback_sp)]
            if id(rec) not in spilled_det:
                return raw
            out_det = []
            for s_i, m_p, p_ref in raw:
                m_val = m_p if isinstance(m_p, _PackedCrop) else _unpack_bool(m_p)
                p_val = p_ref if isinstance(p_ref, _SoftCrop) else (_load_sp(p_ref) if p_ref is not None else None)
                out_det.append((s_i, m_val, p_val))
            return out_det

        def write_instances(rec, final_hard, final_u8, folder, stem_name, fallback_sp=None):
            """Save the part's separate instances beside its mask; every instance stays within the part's own mask."""
            facts, i_gen = _iter_separate_instances(final_hard, _load_detections(rec, final_hard, fallback_sp))
            written = []
            for n, row in enumerate(i_gen, 1):
                u8 = np.minimum(finalize_mask_u8(row["mask"], row["soft"], mask_mode=mask_mode, alpha_float=alpha_f,
                                                 feather=feather), final_u8)
                leaf = f"{folder}{stem_name}_i{n:02d}.png"
                Image.fromarray(u8).save(out_dir / leaf)
                bb_i = _mask_bbox_yx(row["mask"])
                if bb_i is not None:
                    iy0, iy1, ix0, ix1 = bb_i
                    area_i = int(row["mask"][iy0:iy1, ix0:ix1].sum())
                    box_i = [ix0, iy0, ix1, iy1]
                else:
                    area_i = 0
                    box_i = [0, 0, 0, 0]
                written.append({"mask": leaf, "score": row["score"], "area_px": area_i, "box": box_i})
                del u8, row
            rec["instances"], rec["instance_facts"] = written, facts

        for row in predicted:
            p = row["part"]
            if row.get("supplied"):
                hm, sp = _load_supplied_mask(p["mask"], (w, h))
                phrase, scores, method = None, [1.0], "supplied"
                packed = False
            else:
                hm, sp = row["hard"], row["soft"]
                packed = bool(row.get("_packed"))
                if not packed:
                    for mask in (hm, sp):
                        if mask is not None and not isinstance(mask, Path) and np.shape(mask) != (h, w):
                            raise ValueError(f"Unexpected mask size for {p['id']}: {np.shape(mask)}, expected {(h, w)}")
                phrase, scores, method = row["phrase"], row["scores"], row["method"]
            rec = {
                "name": p["id"],
                "id": p["id"],
                "type": p.get("type", ""),
                "side": p["side"],
                **({"stratum": p["stratum"]} if "stratum" in p else {}),
                **{k: p[k] for k in ("part", "parent") if k in p},
                "desc": p["desc"],
                "phrase": phrase,
                "scores": scores,
                "method": method,
                "layer": p["layer"],
                "from_vocabulary": p["from_vocabulary"],
                **({"member": p["member"]} if "member" in p else {}),
                "_pure_text": bool(
                    not p["from_vocabulary"]
                    and "member" not in p
                    and p.get("box") is None
                    and not p.get("points")
                    and p.get("mask") is None
                ),
            }
            if "_staged" in row:
                rec["_staged"] = row["_staged"]
            if isinstance(hm, _PackedCrop):
                hm_b = hm.unpack_full()
            elif packed and hm is not None:
                hm_b = _unpack_bool(hm)
            else:
                hm_b = np.asarray(hm, dtype=bool) if hm is not None else None
            if hm_b is not None and hm_b.any():
                if not packed and grid:
                    hm_b = _snap_mask_to_grid(hm_b, grid)
                if p["from_vocabulary"]:
                    vocab_found[p["id"]] = hm_b
                    vocab_scores[p["id"]] = float(max(scores)) if scores else 0.5
                resolved_triples.append((rec, hm_b, sp))
                if instances and "_staged" not in rec:       # engines that answer with one mask have one instance: the part itself
                    if row.get("_spilled_instances"):
                        detections[id(rec)] = row["instances"]
                        spilled_det.add(id(rec))
                    elif row.get("instances"):
                        detections[id(rec)] = row["instances"]
                    elif not isinstance(sp, Path):
                        detections[id(rec)] = [(max(scores or [0.0]), hm_b, sp)]
            else:
                rec["found"] = False
                rec["mask"] = None
                rec["confidence"] = 0.0
                rec["area_px"] = 0
                rec["area_share"] = 0.0
                rec["fg_share"] = 0.0
                rec["box"] = None
            all_records.append(rec)

        # If vocabulary sweep rules were requested, filter vocabulary candidates cleanly.
        if vocab_found and entry.get("vocabulary") is not None and sweep_cfg.get("filter", True):
            vocab_names = [p["id"] for p in parts if p["from_vocabulary"]]
            share_overrides = {p["id"]: float(p["min_share"]) for p in parts if p["from_vocabulary"] and p.get("min_share") is not None}
            fams: dict[str, list[str]] = {}
            for p in parts:
                if p["from_vocabulary"] and p.get("family"):
                    fams.setdefault(str(p["family"]), []).append(p["id"])
            sw = sweep_vocabulary(
                vocab_found,
                vocab_scores,
                fg_px,
                vocabulary=vocab_names,
                rgb=rgba_np[..., :3],
                height=h,
                min_score=float(sweep_cfg.get("min_score", min(threshold, max(min_threshold, 0.18)))),
                min_share=float(sweep_cfg.get("min_share", 0.001)),
                min_share_by_name=share_overrides,
                max_share=float(sweep_cfg.get("max_share", 1.0)),
                same_item_iou=float(sweep_cfg.get("same_item_iou", 0.65)),
                part_inside=float(sweep_cfg.get("part_inside", 0.7 if fams else 1.01)),
                families={k: tuple(v) for k, v in fams.items()},
            )
            kept_vocab = set(sw["kept"])
            next_triples = []
            for rec, hm_b, sp in resolved_triples:
                if rec["from_vocabulary"] and rec["name"] not in kept_vocab:
                    rec["found"] = False
                    rec["mask"] = None
                    rec["dropped"] = sw["dropped"].get(rec["name"], "filtered")
                    continue
                if rec["from_vocabulary"] and rec["name"] in sw["masks"]:
                    hm_b = sw["masks"][rec["name"]]
                next_triples.append((rec, hm_b, sp))
            resolved_triples = next_triples

        # Suppress sub-threshold pure-text fallback detections that merely duplicate an already-confident part.
        if not legacy_format and len(resolved_triples) >= 2:
            dedup_triples = []
            for idx_t, (rec, hm_b, sp) in enumerate(resolved_triples):
                sc_cur = float(max(rec["scores"])) if rec.get("scores") else 0.0
                if rec.get("_pure_text") and sc_cur < threshold:
                    dup_of = None
                    for idx_o, (rec_o, hm_o, _) in enumerate(resolved_triples):
                        if idx_o == idx_t:
                            continue
                        sc_o = float(max(rec_o["scores"])) if rec_o.get("scores") else 0.0
                        if sc_o >= max(threshold, 0.45) and sc_cur < 0.48 * sc_o:
                            if mask_iou(hm_b, hm_o) >= 0.72:
                                dup_of = rec_o["name"]
                                break
                    if dup_of is not None:
                        rec["found"] = False
                        rec["mask"] = None
                        rec["confidence"] = 0.0
                        rec["area_px"] = 0
                        rec["area_share"] = 0.0
                        rec["fg_share"] = 0.0
                        rec["box"] = None
                        rec["dropped"] = f"subthreshold duplicate of {dup_of}"
                        continue
                dedup_triples.append((rec, hm_b, sp))
            resolved_triples = dedup_triples
        for rec in all_records:
            rec.pop("_pure_text", None)
        resolved_triples, all_records = _join_things(resolved_triples, all_records, grid=grid, detections=detections if instances else None)

        # Infer layer order on the raw masks BEFORE carving overlaps (so containment, visible boundaries and T-junctions see full shapes).
        layers_map, overlap_relations = infer_layer_order(
            [(rec, hm_b) for rec, hm_b, _ in resolved_triples],
            rgb=rgba_np[..., :3],
        )

        # Legacy callers carve by area into the label image below (their historical rule), so no pre-carve here.
        questions = []
        depth = entry.get("depth_map")
        if overlap == "over_under" and entry.get("depth"):
            with Image.open(entry["depth"]) as image:
                if image.size != (rgba_np.shape[1], rgba_np.shape[0]) or image.mode not in ("L", "I", "I;16"):
                    raise ValueError("segment depth must be an 8-bit or 16-bit grayscale image the same size as the source")
                depth = np.asarray(image, dtype=np.float32) / (255 if image.mode == "L" else 65535)
        resolved_triples = resolve_overlaps(resolved_triples, layers_map, mode=overlap, rgb=rgba_np[..., :3],
                                            depth=depth, questions=questions)
        stratum_check = {"stratum_check": {"status": "not checked", "reason": "Supply front and back stratum fields.",
                                          "questions": questions}} if questions else {}

        out_dir.mkdir(parents=True, exist_ok=True)

        if legacy_format:
            # Backward-compatible file layout for `element_masks` callers (`<stem>_maskNN.png`, `<stem>_labels.png`, `<stem>_inventory.json`).
            stem = entry.get("stem") or Path(entry["image"]).stem
            fg_legacy = fg if fg is not None else np.ones((h, w), dtype=bool)
            label_img = np.zeros((h, w), dtype=np.uint8)
            order = sorted(range(len(resolved_triples)), key=lambda k: int(resolved_triples[k][1].sum()), reverse=True)
            for k in order:
                label_img[resolved_triples[k][1] & fg_legacy] = k + 1
            for k, (rec, hm_b, sp) in enumerate(resolved_triples):
                sp_arr = _load_sp(sp)
                rec["id"] = k + 1
                rec["mask"] = f"{stem}_mask{k + 1:02d}.png"
                rec["layer"] = layers_map.get(rec["name"], k)
                rec["confidence"] = calibrate_confidence(rec["scores"], sp_arr, hm_b, engine=engine)
                if carve_overlaps:
                    own = label_img == (k + 1)
                    if int(own.sum()) < 0.15 * max(int((hm_b & fg_legacy).sum()), 1):
                        own, rec["overlapped"] = hm_b & fg_legacy, True
                else:
                    own = (hm_b & fg_legacy) if (hm_b & fg_legacy).any() else hm_b
                u8 = finalize_mask_u8(own, sp_arr, mask_mode=mask_mode, alpha_float=alpha_f, feather=feather)
                Image.fromarray(u8).save(out_dir / rec["mask"])
                if instances:
                    write_instances(rec, own, u8, "", f"{stem}_mask{k + 1:02d}", fallback_sp=sp_arr)
                del sp_arr
            Image.fromarray(label_img).save(out_dir / f"{stem}_labels.png")
            doc = {
                "image": str(entry["image"]),
                "view": entry.get("view", str(int(yaw))),
                "backend": engine,
                "threshold": threshold,
                "min_threshold": min_threshold,
                **stratum_check,
                "elements": [
                    {
                        "id": r["id"],
                        "name": r["name"],
                        "type": r["type"],
                        "side": r["side"],
                        **({"stratum": r["stratum"]} if "stratum" in r else {}),
                        **{k: r[k] for k in ("part", "parent") if k in r},
                        "desc": r["desc"],
                        "phrase": r["phrase"],
                        "scores": r["scores"],
                        "confidence": r["confidence"],
                        "layer": r["layer"],
                        "mask": r["mask"],
                        **({"things": r["things"]} if "things" in r else {}),
                        **({"overlapped": True} if r.get("overlapped") else {}),
                        **({k: r[k] for k in ("instances", "instance_facts")} if "instances" in r else {}),
                    }
                    for r in all_records
                    if r.get("mask")
                ],
            }
            (out_dir / f"{stem}_inventory.json").write_text(json.dumps(doc, indent=1) + "\n")
            return doc

        # Block 4 standard layout: `masks/<safe_name>.png`, `labels.png`, `parts.json`.
        masks_dir = out_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        label_img = np.zeros((h, w), dtype=np.uint8)
        draw_order = sorted(
            range(len(resolved_triples)),
            key=lambda k: (layers_map.get(resolved_triples[k][0]["name"], 0), -int(resolved_triples[k][1].sum())),
        )
        used_filenames: set[str] = set()
        for idx_k, (rec, hm_b, sp) in enumerate(resolved_triples):
            safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", rec["name"]).strip("_") or f"part_{idx_k + 1}"
            fname = f"{safe}.png"
            if fname in used_filenames:
                fname = f"{safe}_{idx_k + 1}.png"
            used_filenames.add(fname)
            rel_mask = f"masks/{fname}"
            staged = rec.pop("_staged", None)
            if staged is not None:
                os.replace(staged["stage_png"], out_dir / rel_mask)
                if instances and staged["instances"] is not None:
                    (out_dir / "instances").mkdir(exist_ok=True)
                    written = []
                    for n_i, i_meta in enumerate(staged["instances"], 1):
                        leaf = f"instances/{fname[:-4]}_i{n_i:02d}.png"
                        os.replace(i_meta["stage_png"], out_dir / leaf)
                        written.append({"mask": leaf, "score": i_meta["score"], "area_px": i_meta["area_px"], "box": i_meta["box"]})
                    rec["instances"], rec["instance_facts"] = written, staged["instance_facts"]
                rec["found"] = staged["found"]
                rec["mask"] = rel_mask
                rec["box"] = staged["box"]
                rec["area_px"] = staged["area_px"]
                rec["area_share"] = round(float(staged["area_px"]) / total_px, 6)
                rec["fg_share"] = round(float(staged["area_px"]) / fg_px, 6)
                rec["layer"] = int(layers_map.get(rec["name"], idx_k))
                rec["confidence"] = staged["confidence"]
            else:
                sp_arr = _load_sp(sp)
                u8 = finalize_mask_u8(hm_b, sp_arr, mask_mode=mask_mode, alpha_float=alpha_f, feather=feather)
                Image.fromarray(u8).save(out_dir / rel_mask)
                if instances:
                    (out_dir / "instances").mkdir(exist_ok=True)
                    write_instances(rec, hm_b, u8, "instances/", fname[:-4], fallback_sp=sp_arr)

                active = u8 >= (128 if mask_mode == "hard" else 16)
                bb_a = _mask_bbox_yx(active)
                bbox = [bb_a[2], bb_a[0], bb_a[3], bb_a[1]] if bb_a is not None else None
                if mask_mode == "hard":
                    area_px = int((u8[bb_a[0]:bb_a[1], bb_a[2]:bb_a[3]] > 127).sum()) if bb_a is not None else 0
                else:
                    area_px = round(float(u8.astype(np.float32).sum() / 255.0), 2)
                rec["found"] = bb_a is not None
                rec["mask"] = rel_mask
                rec["box"] = bbox
                rec["area_px"] = area_px
                rec["area_share"] = round(float(area_px) / total_px, 6)
                rec["fg_share"] = round(float(area_px) / fg_px, 6)
                rec["layer"] = int(layers_map.get(rec["name"], idx_k))
                rec["confidence"] = calibrate_confidence(rec["scores"], sp_arr, hm_b, engine=engine)
                del sp_arr
            for n, (row, one) in enumerate(zip(rec.get("things", ()), rec.pop("_thing_masks", ())), 1):
                if one is not None:             # the outline of each named thing, beside the one they make together
                    (out_dir / "things").mkdir(exist_ok=True)
                    row["mask"] = f"things/{fname[:-4]}_{n:02d}.png"
                    Image.fromarray(one.astype(np.uint8) * 255).save(out_dir / row["mask"])

        for label_val, k in enumerate(draw_order, start=1):
            if label_val <= 255:
                label_img[resolved_triples[k][1]] = label_val
        Image.fromarray(label_img).save(out_dir / "labels.png")
        render_label_preview(label_img, rgba_np[..., :3]).save(out_dir / "preview.png")

        unnamed_list = []
        if find_unnamed:
            claimed_masks = [hm_b for _, hm_b, _ in resolved_triples]
            unnamed_list = unnamed_regions(
                fg_for_share,
                claimed_masks,
                rgba_np[..., :3],
                min_share=min_unnamed_share,
            )

        found_parts = [r for r in all_records if r.get("found")]
        layer_order_names = [r["name"] for r in sorted(found_parts, key=lambda r: (r["layer"], -float(r["area_px"])))]

        parts_out = []
        for r in all_records:
            row_out = {
                "name": r["name"],
                "side": r.get("side", "center"),
                **({"stratum": r["stratum"]} if "stratum" in r else {}),
                **{k: r[k] for k in ("part", "parent") if k in r},
                "found": bool(r.get("found", False)),
                "mask": r.get("mask"),
                "box": r.get("box"),
                "area_px": r.get("area_px", 0),
                "area_share": r.get("area_share", 0.0),
                "fg_share": r.get("fg_share", 0.0),
                "layer": r.get("layer"),
                "confidence": r.get("confidence", 0.0),
                "scores": r.get("scores", []),
                "phrase": r.get("phrase"),
                "method": r.get("method"),
            }
            if r.get("overlapped"):
                row_out["overlapped"] = True
            if r.get("dropped"):
                row_out["dropped"] = r["dropped"]
            if "things" in r:
                row_out["things"] = r["things"]
            if "instances" in r:
                row_out.update(instances=r["instances"], instance_facts=r["instance_facts"])
            parts_out.append(row_out)

        if image_facts_cache is not None and image_facts_key is not None:
            if image_facts_key not in image_facts_cache:
                image_facts_cache[image_facts_key] = image_facts(rgba_np, fg_for_share, grid_step=grid["grid_size"] if grid else 1)
            img_facts = dict(image_facts_cache[image_facts_key])
        else:
            img_facts = image_facts(rgba_np, fg_for_share, grid_step=grid["grid_size"] if grid else 1)

        elapsed = round(time.perf_counter() - t0, 4)
        report = {
            "schema": "artpipe.segment/1",
            "image": str(entry["image"]),
            "size": [w, h],
            "engine": engine,
            "mask_mode": mask_mode,
            "overlap": overlap,
            "clip_foreground": eff_clip,
            "threshold": threshold,
            "min_threshold": min_threshold,
            "parts_requested": len(all_records),
            "parts_found": len(found_parts),
            "layer_order": layer_order_names,
            "overlaps": overlap_relations,
            **stratum_check,
            "parts": parts_out,
            "unnamed": unnamed_list,
            "image_facts": img_facts,
            "seconds": elapsed,
        }
        (out_dir / "parts.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    finally:
        if deferred_ram is not None and entry_ram_bytes:
            deferred_ram[0] = max(0, deferred_ram[0] - entry_ram_bytes)
            entry_ram_bytes = 0
        for sf in staged_files:
            try:
                sf.unlink(missing_ok=True)
            except OSError:
                pass
        if spill_dir is not None:
            shutil.rmtree(spill_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. Frame sequence tracking (consolidating `maskparts`' SAM 2.1 video path)
# ---------------------------------------------------------------------------

def track_frames_in_process(
    frame_inputs: list,
    boxes: list[list[int | float]],
    *,
    segmenter: str = "small",
    device: str = "cpu",
    verify_locks: list[dict] | None = None,
) -> list[list]:
    """Track first-frame `boxes` across `frame_inputs` (paths or PIL Images) with `Sam2VideoModel`."""
    import numpy as np
    import torch
    from PIL import Image
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    if verify_locks:
        from paths import runtime_path
        from weight_pins import file_digest
        last_path = None
        for row in verify_locks:
            cand = runtime_path(row["path"])
            rel = Path(row["path"])
            if not cand.is_file() and rel.parts[:1] == ("models",):
                cand = next((r / Path(*rel.parts[1:]) for r in _model_roots() if (r / Path(*rel.parts[1:])).is_file()), cand)
            actual, size = file_digest(_runtime_home(), cand, expected=row["sha256"])
            if actual != row["sha256"] or size != row.get("bytes", size):
                raise ValueError("SAM model digest mismatch: " + row["path"])
            last_path = cand
        model_dir_path = last_path.parent
    else:
        model_dir_path = find_model_dir(sam2_folder_name(segmenter))

    frames = []
    for item in frame_inputs:
        if isinstance(item, Image.Image):
            frames.append(item.convert("RGB"))
        else:
            with Image.open(item) as im:
                frames.append(im.convert("RGB"))
    if not frames:
        return []

    import host_info

    eff_dev = host_info.worker_card(torch, device)
    from render_lock import render_lock

    lease = render_lock(vram_mib=ENGINE_CAPABILITIES["sam2"]["vram_mib"],
                        warm_weights=(model_dir_path,)) if eff_dev == "cuda" else nullcontext()
    out_frames = []
    with lease, torch.inference_mode():
        processor = Sam2VideoProcessor.from_pretrained(model_dir_path, local_files_only=True)
        model = Sam2VideoModel.from_pretrained(model_dir_path, local_files_only=True).to(eff_dev).eval()
        session = processor.init_video_session(video=frames, inference_device=eff_dev)
        processor.add_inputs_to_inference_session(
            session, frame_idx=0, obj_ids=list(range(1, len(boxes) + 1)), input_boxes=[boxes]
        )
        for result in model.propagate_in_video_iterator(session, start_frame_idx=0):
            masks = processor.post_process_masks([result.pred_masks.cpu()], [frames[0].size[::-1]])[0]
            out_frames.append([Image.fromarray(mask[0].numpy().astype(np.uint8) * 255) for mask in masks])
        del session, model
        if eff_dev == "cuda":
            torch.cuda.empty_cache()
    return out_frames


# ---------------------------------------------------------------------------
# 9. Public Python API & isolated `python -I` batch / streaming worker
# ---------------------------------------------------------------------------

def _worker_env() -> dict[str, str]:
    home = os.environ.get("ARTPIPE_HOME") or str(_runtime_home())
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update(
        ARTPIPE_HOME=str(home),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _ensure_ml_sys_path() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


def _rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:") or line.startswith("VmRSS:"):
                    if line.startswith("VmHWM:"):
                        return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _search_job(engine, batch, vram_mib, *, find_unnamed=False, instances=False):
    import lease_ram

    task = hashlib.sha256(json.dumps([engine, batch], sort_keys=True, default=str).encode()).hexdigest()[:16]
    resources = {"vram_mib": vram_mib, "source": "segment_engine_budget", "hard_limit": True}
    paths, max_prompts, max_parts, heavy = [], 0, 0, bool(find_unnamed)
    for entry in batch or ():
        if not isinstance(entry, dict):
            continue
        if img := entry.get("image"):
            paths.append(img)
        parts = entry.get("parts", entry.get("elements"))
        vocab = entry.get("vocabulary")
        norm = normalize_parts(parts, vocab) if parts or vocab else []
        part_count = len(norm)
        phrase_count = sum(max(1, len(p.get("phrases") or ())) for p in norm)
        max_parts = max(max_parts, part_count)
        max_prompts = max(max_prompts, phrase_count)
        if vocab or entry.get("find_unnamed") or (entry.get("instances", instances) and phrase_count > 12):
            heavy = True
    job = {"model": engine, "transient": True, "any_server": True,
           "task": f"segment:{engine}:{task}", "resources": resources}
    hint = lease_ram.ram_hint(paths, prompts=max_prompts or None, parts=max_parts or None,
                              heavy=heavy, sam3_chunked=engine == "sam3")
    if hint:
        job["ram_hint"] = hint
    return job


def segment_batch(
    batch: list[dict],
    *,
    engine: str = DEFAULT_ENGINE,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
    mask_mode: str = "hard",
    overlap: str = "over_under",
    clip_foreground: str = "auto",
    feather: int = 0,
    find_unnamed: bool = False,
    min_unnamed_share: float = 0.01,
    device: str = "auto",
    priority: int = DEFAULT_PRIORITY,
    sam2_variant: str = "large",
    dino_variant: str = "mm_large",
    sam3_weights: str | Path | None = None,
    sam3_code: str | Path | None = None,
    legacy_format: bool = False,
    carve_overlaps: bool = False,
    instances: bool = False,
    predictor=None,
    return_metrics: bool = False,
    ticket: str | None = None,
):
    """Segment a batch of images under a single engine load with zero mid-batch swaps.

    `instances=True` also writes every separate instance of a part (`separate_instances` states the overlap rule) and
    adds `instances` and `instance_facts` to its row. Off, files and reports are the same as without the option.

    Spawns an isolated `python -I` worker whenever loading real model weights.
    """
    if not batch:
        return ([], {"load_seconds": 0.0, "vram_peak_mib": 0.0, "rss_peak_mib": 0.0}) if return_metrics else []

    if predictor is not None:
        docs = [
            _process_entry(
                entry,
                predictor=predictor,
                engine=engine,
                threshold=threshold,
                min_threshold=min_threshold,
                mask_threshold=mask_threshold,
                mask_mode=mask_mode,
                overlap=overlap,
                clip_foreground=clip_foreground,
                feather=feather,
                find_unnamed=find_unnamed,
                min_unnamed_share=min_unnamed_share,
                legacy_format=legacy_format,
                carve_overlaps=carve_overlaps,
                instances=instances,
            )
            for entry in batch
        ]
        return (docs, {"load_seconds": 0.0, "vram_peak_mib": 0.0, "rss_peak_mib": 0.0}) if return_metrics else docs

    # Pre-validate weight files before spawning the subprocess so missing-file errors surface cleanly.
    if engine == "sam3":
        sam3_weights = str(find_sam3_weights(sam3_weights))
        sam3_code = str(find_sam3_code(sam3_code))
    elif engine == "grounded_sam2":
        find_model_dir(dino_folder_name(dino_variant))
        find_model_dir(sam2_folder_name(sam2_variant))
    elif engine == "florence2_sam2":
        find_model_dir("florence-2-large-ft")
        find_model_dir(sam2_folder_name(sam2_variant))
    elif engine == "florence2":
        find_model_dir("florence-2-large-ft")
    elif engine == "vlmsam":
        find_model_dir("qwen3-vl-4b-instruct")
        find_model_dir(sam2_folder_name(sam2_variant))
    elif engine == "clipseg":
        find_model_dir("clipseg-rd64-refined")
    elif engine == "sam2":
        find_model_dir(sam2_folder_name(sam2_variant))
    else:
        raise ValueError(f"unknown engine {engine!r}")

    spec_payload = {
        "batch": batch,
        "engine": engine,
        "threshold": threshold,
        "min_threshold": min_threshold,
        "mask_threshold": mask_threshold,
        "mask_mode": mask_mode,
        "overlap": overlap,
        "clip_foreground": clip_foreground,
        "feather": feather,
        "find_unnamed": find_unnamed,
        "min_unnamed_share": min_unnamed_share,
        "device": device,
        "priority": priority,
        "sam2_variant": sam2_variant,
        "dino_variant": dino_variant,
        "sam3_weights": str(sam3_weights) if sam3_weights else None,
        "sam3_code": str(sam3_code) if sam3_code else None,
        "legacy_format": legacy_format,
        "carve_overlaps": carve_overlaps,
        "instances": instances,
    }

    if not sys.flags.isolated:
        import gpu_cards
        import warm_worker
        from broker_runner import worker_ticket

        env = gpu_cards.small_card_env(_worker_env(), device=device)
        eff_device = "cpu" if env.get("ARTPIPE_GPU_DEVICE") == "cpu" else device
        use_helper = engine == "sam3" and eff_device != "cpu" and warm_worker.usable(env)
        job = _search_job(engine, batch, ENGINE_CAPABILITIES[engine]["vram_mib"],
                          find_unnamed=find_unnamed, instances=instances)
        ticket_device = env.get("ARTPIPE_GPU_DEVICE")
        admission = (worker_ticket(dict(job, require_available_ram=True), priority, device=ticket_device)
                     if ticket_device and ticket_device != os.environ.get("ARTPIPE_GPU_DEVICE")
                     else worker_ticket(dict(job, require_available_ram=True), priority)) if use_helper else nullcontext()
        with admission as queued:
            if queued:
                spec_payload["ticket"] = queued
            payload = warm_worker.ask("segment", spec_payload, env, f"segment {engine}") if queued else None
        if payload is None:
            spec_payload.pop("ticket", None)
            py = ml_python()
            with tempfile.TemporaryDirectory() as tmp:
                job_file = Path(tmp) / "segment_job.json"
                out_file = Path(tmp) / "segment_out.json"
                job_file.write_text(json.dumps(spec_payload))
                import worker_run

                worker_run.run(
                    [str(py), "-I", str(Path(__file__).resolve()), "--worker-job", str(job_file), "--worker-out", str(out_file)],
                    env, f"segment {engine}",
                )
                payload = json.loads(out_file.read_text())
        return (payload["results"], payload["metrics"]) if return_metrics else payload["results"]

    _ensure_ml_sys_path()
    import torch
    from broker_runner import gpu

    runner = _engine(
        engine,
        device=device,
        sam2_variant=sam2_variant,
        dino_variant=dino_variant,
        sam3_weights=str(sam3_weights) if sam3_weights else None,
        sam3_code=str(sam3_code) if sam3_code else None,
    )
    if not runner.on_gpu and device != "cpu":
        if _kept is not None or os.environ.get("ARTPIPE_BROKER_HELD") == "1":
            raise RuntimeError(f"segment {engine} expected CUDA for this GPU worker, but PyTorch resolved to CPU")
        print(f"segment {engine}: using CPU (no CUDA device was selected)", file=sys.stderr, flush=True)
    warm = getattr(runner, "_parked", None) is not None and engine == "sam3" and _kept is not None
    need_mib = runner.vram_need_mib()
    lease_job = _search_job(engine, batch, need_mib, find_unnamed=find_unnamed, instances=instances)
    hint = lease_job.get("ram_hint") or {}
    # Large mask sets and multi-step instance batches are written before opening the next picture
    # so a batch cannot retain eight oversized sets of masks under one picture's budget.
    total_batch_phrases = sum(
        sum(max(1, len(p.get("phrases") or ())) for p in normalize_parts(e.get("parts", e.get("elements")), e.get("vocabulary")))
        if isinstance(e, dict) and (e.get("parts") or e.get("elements") or e.get("vocabulary")) else 0
        for e in batch
    )
    open_entries = (
        1 if (hint.get("size") == "vlarge" or hint.get("prompts") == "heavy" or instances or total_batch_phrases > SAM3_PROMPT_CHUNK)
        else OPEN_ENTRIES
    )
    on_gpu = runner.on_gpu
    metrics = {"engine": engine, "device": runner.device, "load_seconds": 0.0, "vram_peak_mib": 0.0, "rss_peak_mib": 0.0}

    def _ahead():
        """Load before the grant only when nobody has or wants the card and main memory is plentiful. On a busy card it saves no time on
        the card (5.1 to 6.8 s against 5.4 s) and holds 3.7 GB instead of 0.4 GB while it waits."""
        import broker
        from host_info import _physical_ram_mib

        if ticket and on_gpu:
            return True  # RAM admission is checked with the ticket. Never make a warm helper wait for the RAM turn.
        if warm or not on_gpu:
            _prepare()
            return True
        free = _physical_ram_mib(available=True)
        if not broker.wanted() and (free is None or free >= RAM_AHEAD_MIB) and _prepare(lambda: not broker.wanted()):
            return True
        if engine == "sam3":
            runner.prepare_sam3(weights=False)
        return False

    def _after_grant():
        """The model is built straight from the weight file, which the wait has put into the file cache: a copy of its own would double the memory."""
        metrics["loaded_after_grant"] = True
        with ram_turn(_need(), RAM_WAIT_ON_CARD) as facts:
            metrics.update(facts)

    def _need():
        return ram_need_mib((find_sam3_weights(runner._sam3_weights),) if engine == "sam3" else
                            tuple(find_model_dir(name) for name in engine_weights(engine, sam2_variant, dino_variant)))

    def _prepare(still=None):
        """Read the weights. `still` asks once more when the turn for main memory has come; then too little memory is a reason to leave it."""
        if warm:
            return True
        with ram_turn(_need()) as facts:
            if still and ("memory_note" in facts or not still()):
                return False
            metrics.update(facts)
            if on_gpu and engine == "sam3":
                runner.prepare_sam3()
                metrics["checkpoint_read_seconds"] = round(runner._sam3_checkpoint_seconds, 4)
        return True

    operation = ExitStack()
    heartbeat = cancelled = None
    released = False

    @contextmanager
    def _lease():
        nonlocal heartbeat, cancelled
        from gpu_admission import physical_sample

        if sample := physical_sample():   # torch would open a CUDA context while this waits
            lease_job["device_capacity"] = sample
        if engine == "sam3":
            weights = (find_sam3_weights(runner._sam3_weights),) if runner._sam3_weights_cpu is None and not warm else ()
        else:
            weights = tuple(find_model_dir(name) for name in engine_weights(engine, sam2_variant, dino_variant))
        with operation:
            acquired = operation.enter_context(
                gpu(lease_job, int(priority), None, shareable=engine == "sam3", warm_weights=weights,
                    ticket=ticket, step_aside=bool(ticket and _kept is not None)))
            if acquired[0]["usage"].get("shared_gpu"):
                _, heartbeat, cancelled, _ = acquired
            yield acquired

    def _check_cancelled():
        if heartbeat is not None:
            heartbeat({})
            if cancelled.is_set():
                raise RuntimeError("GPU job cancelled")

    def _room(need):
        if on_gpu:
            torch.cuda.empty_cache()
            make_gpu_room(need)

    def _build():
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
        load_guard = (
            deadline(LOAD_DEADLINE_SECONDS, f"segment {engine} load")
            if on_gpu and (_own_process or _kept is not None)
            else nullcontext()
        )
        with load_guard:
            runner.load()
            progress.get()()
        metrics["load_seconds"] = runner.load_seconds
        return runner

    def _run(r: _InsideWorkerEngine):
        import queue
        import threading

        last_img_key = None
        last_img_data = None
        facts_cache: dict = {}
        defer_cpu = on_gpu and engine == "sam3" and open_entries == 1

        def _entry_img_key(entry, e_clip, e_mode):
            if not isinstance(entry, dict) or not entry.get("image"):
                return None
            if not (entry.get("parts") or entry.get("elements") or entry.get("vocabulary")):
                return None
            return (str(entry["image"]), e_clip, legacy_format, e_mode)

        if defer_cpu:
            res: list = [None] * len(batch)
            work_q: queue.Queue = queue.Queue()
            cpu_err: list = []
            deferred_ram = [0]
            beat_fn = progress.get()

            def _cpu_worker():
                while True:
                    item = work_q.get()
                    if item is None:
                        return
                    idx_i, gen_i = item
                    if cpu_err:
                        gen_i.close()
                        continue
                    try:
                        res[idx_i] = _finished(gen_i)
                        beat_fn()
                    except BaseException as exc:
                        gen_i.close()
                        cpu_err.append(exc)

            worker_t = threading.Thread(target=_cpu_worker, daemon=True)
            worker_t.start()
            try:
                for index, entry in enumerate(batch):
                    if cpu_err:
                        raise cpu_err[0]
                    _check_cancelled()
                    e_clip = str(entry.get("clip_foreground", clip_foreground))
                    e_mode = str(entry.get("mask_mode", mask_mode))
                    img_key = _entry_img_key(entry, e_clip, e_mode)
                    prep = None
                    if img_key is not None and img_key == last_img_key and last_img_data is not None:
                        prep = (*last_img_data, normalize_parts(entry.get("parts", entry.get("elements")), entry.get("vocabulary")))
                    elif img_key is not None and index + 1 < len(batch) and batch[index + 1].get("image") == entry.get("image"):
                        prep = _prepare_entry(entry, e_clip, legacy_format, e_mode)
                        last_img_key = img_key
                        last_img_data = prep[:-1]
                    else:
                        last_img_key = None
                        last_img_data = None
                    steps_gen = _entry_steps(
                        entry,
                        runner=r,
                        engine=engine,
                        threshold=float(entry.get("threshold", threshold)),
                        min_threshold=float(entry.get("min_threshold", min_threshold)),
                        mask_threshold=float(entry.get("mask_threshold", mask_threshold)),
                        mask_mode=e_mode,
                        overlap=str(entry.get("overlap", overlap)),
                        clip_foreground=e_clip,
                        feather=int(entry.get("feather", feather)),
                        find_unnamed=bool(entry.get("find_unnamed", find_unnamed)),
                        min_unnamed_share=float(entry.get("min_unnamed_share", min_unnamed_share)),
                        legacy_format=legacy_format,
                        carve_overlaps=carve_overlaps,
                        instances=bool(entry.get("instances", instances)),
                        defer_postprocess=True,
                        deferred_ram=deferred_ram,
                        image_facts_cache=facts_cache,
                        image_facts_key=img_key,
                        **({"prepared": prep} if prep is not None else {}),
                    )
                    next(steps_gen)
                    progress.get()()
                    work_q.put((index, steps_gen))
                    if index == len(batch) - 1:
                        _finish_gpu()                                # give the card back as soon as GPU work ends
                work_q.put(None)
                worker_t.join()
                if cpu_err:
                    raise cpu_err[0]
            except BaseException:
                work_q.put(None)
                worker_t.join()
                raise
            metrics["rss_peak_mib"] = _rss_mib()
            return res

        res, half = [], []
        for index, entry in enumerate(batch):
            _check_cancelled()
            e_clip = str(entry.get("clip_foreground", clip_foreground))
            e_mode = str(entry.get("mask_mode", mask_mode))
            img_key = _entry_img_key(entry, e_clip, e_mode)
            prep = None
            if img_key is not None and img_key == last_img_key and last_img_data is not None:
                prep = (*last_img_data, normalize_parts(entry.get("parts", entry.get("elements")), entry.get("vocabulary")))
            elif img_key is not None and index + 1 < len(batch) and batch[index + 1].get("image") == entry.get("image"):
                prep = _prepare_entry(entry, e_clip, legacy_format, e_mode)
                last_img_key = img_key
                last_img_data = prep[:-1]
            else:
                last_img_key = None
                last_img_data = None
            half.append(
                _entry_steps(
                    entry,
                    runner=r,
                    engine=engine,
                    threshold=float(entry.get("threshold", threshold)),
                    min_threshold=float(entry.get("min_threshold", min_threshold)),
                    mask_threshold=float(entry.get("mask_threshold", mask_threshold)),
                    mask_mode=e_mode,
                    overlap=str(entry.get("overlap", overlap)),
                    clip_foreground=e_clip,
                    feather=int(entry.get("feather", feather)),
                    find_unnamed=bool(entry.get("find_unnamed", find_unnamed)),
                    min_unnamed_share=float(entry.get("min_unnamed_share", min_unnamed_share)),
                    legacy_format=legacy_format,
                    carve_overlaps=carve_overlaps,
                    instances=bool(entry.get("instances", instances)),
                    **({"defer_postprocess": True} if (on_gpu and engine == "sam3") else {}),
                    **({"image_facts_cache": facts_cache, "image_facts_key": img_key} if img_key is not None else {}),
                    **({"prepared": prep} if prep is not None else {}),
                )
            )
            next(half[-1])
            progress.get()()
            if on_gpu and index == len(batch) - 1:
                _finish_gpu()                                        # the masks are finished without the card
            elif len(half) >= open_entries:
                res.append(_finished(half.pop(0)))
                progress.get()()
        for steps in half:
            res.append(_finished(steps))
            progress.get()()
        metrics["rss_peak_mib"] = _rss_mib()
        return res

    def _release(r: _InsideWorkerEngine):
        nonlocal released
        if not released:
            r.close()
            released = True

    def _finish_gpu():
        from step_measure import peak, process_peak

        _check_cancelled()
        metrics["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / float(2**20), 1)
        peak(process_peak(torch))
        _release(runner)
        if _own_process and not close_card():
            # Let the outer lease cover remaining CPU work if the CUDA context is still live.
            return
        operation.close()

    from worker_run import deadline, gpu_busy, progress

    results = leased_segment(
        lease=_lease if on_gpu else nullcontext,
        prepare=_after_grant,
        ahead=_ahead,
        work=(lambda: deadline(search_seconds(batch, on_gpu), f"segment {engine}",
                               active=gpu_busy if on_gpu else None))
        if _own_process or _kept is not None else nullcontext,
        make_room=_room,
        build=_build,
        segment=_run,
        release=_release,
        is_oom=lambda exc: isinstance(exc, torch.cuda.OutOfMemoryError),
        vram_mib=need_mib,
    )
    if return_metrics:
        return results, metrics
    return results


def segment_image(
    image: str | Path,
    out_dir: str | Path,
    *,
    parts=None,
    vocabulary=None,
    engine: str = DEFAULT_ENGINE,
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
    mask_threshold: float = DEFAULT_MASK_THRESHOLD,
    mask_mode: str = "hard",
    overlap: str = "over_under",
    clip_foreground: str = "auto",
    feather: int = 0,
    find_unnamed: bool = False,
    unnamed: bool | None = None,
    min_unnamed_share: float = 0.01,
    yaw: float = 0.0,
    device: str = "auto",
    priority: int = DEFAULT_PRIORITY,
    sam2_variant: str = "large",
    dino_variant: str = "mm_large",
    instances: bool = False,
    predictor=None,
) -> dict:
    """Convenience single-image entry point returning `parts.json` report dict."""
    if unnamed is not None:
        find_unnamed = bool(unnamed)
    entry: dict = {"image": str(image), "out": str(out_dir), "yaw": yaw}
    if parts is not None:
        entry["parts"] = parts
    if vocabulary is not None:
        entry["vocabulary"] = vocabulary
    docs = segment_batch(
        [entry],
        engine=engine,
        threshold=threshold,
        min_threshold=min_threshold,
        mask_threshold=mask_threshold,
        mask_mode=mask_mode,
        overlap=overlap,
        clip_foreground=clip_foreground,
        feather=feather,
        find_unnamed=find_unnamed,
        min_unnamed_share=min_unnamed_share,
        device=device,
        priority=priority,
        sam2_variant=sam2_variant,
        dino_variant=dino_variant,
        instances=instances,
        predictor=predictor,
    )
    return docs[0]


def segment_phrase_map(
    jobs: dict,
    out_path_fn,
    *,
    engine: str = DEFAULT_ENGINE,
    predictor=None,
    scores: dict | None = None,
    priority: int = DEFAULT_PRIORITY,
    device: str = "auto",
    threshold: float = DEFAULT_THRESHOLD,
    min_threshold: float = DEFAULT_MIN_THRESHOLD,
) -> dict:
    """Shared multi-image phrase-map runner consolidating `refbrief_steps.run_masks` and `refbrief_check.sam3_masks`.

    `jobs`: `{key: (image_path, {part_name: [phrase1, phrase2, ...]})}`.
    `out_path_fn(key)`: directory `Path` where that view's masks are written.
    Returns `{key: {part_name: bool_ndarray}}` and optionally fills `scores[key][part_name]`.
    """
    import numpy as np
    from PIL import Image

    batch, keys = [], []
    for key, (image, elements) in jobs.items():
        els = [
            {"id": f"{name}~{k}", "desc": ph, "side": "center"}
            for name, phs in elements.items()
            for k, ph in enumerate(phs)
        ]
        if not els:
            continue
        view_name = key[1] if isinstance(key, tuple) and len(key) > 1 else "front"
        batch.append({
            "image": str(image),
            "view": str(view_name),
            "yaw": 0,
            "out": str(out_path_fn(key)),
            "stem": "el",
            "elements": els,
        })
        keys.append(key)
    if not batch:
        return {}
    docs = segment_batch(
        batch,
        engine=engine,
        threshold=threshold,
        min_threshold=min_threshold,
        predictor=predictor,
        priority=priority,
        device=device,
        legacy_format=True,
    )
    out = {}
    for key, entry, res in zip(keys, batch, docs):
        found = {}
        for e in res["elements"]:
            name = e["name"].rsplit("~", 1)[0]
            m = np.asarray(Image.open(Path(entry["out"]) / e["mask"])) > 0
            found[name] = found.get(name, np.zeros_like(m)) | m
            if scores is not None:
                best = max((float(x) for x in e.get("scores") or []), default=0.0)
                sk = scores.setdefault(key, {})
                sk[name] = max(sk.get(name, 0.0), best)
        out[key] = found
    return out


def segment_element_mask(
    image: str | Path,
    element: str | dict,
    out_dir: str | Path,
    *,
    engine: str = DEFAULT_ENGINE,
    priority: int = DEFAULT_PRIORITY,
    predictor=None,
) -> Path:
    """Resolve a single named part/element specification into a saved mask PNG path (for `element_crop` / `repaint`)."""
    spec = {"prompt": element} if isinstance(element, str) else dict(element)
    name = str(spec.get("id") or spec.get("name") or (element if isinstance(element, str) else "element"))
    rep = segment_image(
        image,
        out_dir,
        parts={name: spec},
        engine=engine,
        priority=priority,
        predictor=predictor,
    )
    for p in rep["parts"]:
        if p["found"] and p.get("mask"):
            return Path(out_dir) / p["mask"]
    raise ValueError(f"segment found no mask for element {name!r} in {image}")


def _from_spec(spec: dict) -> dict:
    results, metrics = segment_batch(
        spec["batch"],
        engine=spec["engine"],
        threshold=float(spec["threshold"]),
        min_threshold=float(spec["min_threshold"]),
        mask_threshold=float(spec.get("mask_threshold", DEFAULT_MASK_THRESHOLD)),
        mask_mode=spec.get("mask_mode", "hard"),
        overlap=spec.get("overlap", "over_under"),
        clip_foreground=spec.get("clip_foreground", "auto"),
        feather=int(spec.get("feather", 0)),
        find_unnamed=bool(spec.get("find_unnamed", False)),
        min_unnamed_share=float(spec.get("min_unnamed_share", 0.01)),
        device=spec["device"],
        priority=int(spec["priority"]),
        sam2_variant=spec.get("sam2_variant", "large"),
        dino_variant=spec.get("dino_variant", "mm_large"),
        sam3_weights=spec.get("sam3_weights"),
        sam3_code=spec.get("sam3_code"),
        legacy_format=bool(spec.get("legacy_format", False)),
        carve_overlaps=bool(spec.get("carve_overlaps", False)),
        instances=bool(spec.get("instances", False)),
        return_metrics=True,
        ticket=spec.get("ticket"),
    )
    return {"results": results, "metrics": metrics}


def give_back() -> None:
    """The helper of warm_worker.py lets its loaded engine go and stays for the next question."""
    if _kept:
        for kept in _kept.values():
            kept.close()
        _kept.clear()


def worker_answer(spec: dict) -> dict:
    """One question to the helper of warm_worker.py, whose engine stays loaded."""
    global _kept
    if _kept is None:
        _kept = {}
    return _from_spec(spec)


def _worker_cli() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-job", required=True)
    ap.add_argument("--worker-out", required=True)
    args = ap.parse_args()
    global _own_process
    _own_process = True
    Path(args.worker_out).write_text(json.dumps(_from_spec(json.loads(Path(args.worker_job).read_text()))))
    return 0


if __name__ == "__main__":
    sys.exit(_worker_cli())
