"""Measure comparable takes, with optional vision findings, and write a review report."""

import json
import math
from pathlib import Path
import sys

import depth_map
import glbcheck
import step_cache
import vid2sheet
import wavcheck


REQUIRED = "media takes"
FIELDS = REQUIRED + " checks finishing_check vision_mode alpha_threshold anchor loop bpm beats_per_bar"
INPUT_TYPES = {"image": "image", "frames": "directory", "audio": "audio", "glb": "glb"}
_IMAGE = ("seam", "alpha_coverage", "halo", "edge_coverage", "clipped_rgb", "stddev")
_TOPOLOGY = ("nonmanifold_edges", "open_edges", "degenerate_triangles")
_METRICS = {
    "image": _IMAGE,
    "frames": (*_IMAGE, "jitter_px"),
    "audio": ("clipped_samples", "peak", "rms", "seconds", "mono_to_stereo_ratio", "boundary_jump", "drift_ms"),
    "glb": ("triangles", "action_ready", *_TOPOLOGY),
}
_OPTIONS = {
    "image": ("alpha_threshold", "finishing_check", "vision_mode"),
    "frames": ("alpha_threshold", "anchor"),
    "audio": ("loop", "bpm", "beats_per_bar"),
    "glb": (),
}
_DEFAULTS = {"alpha_threshold": 0, "anchor": "centroid", "loop": False, "beats_per_bar": 4}
_ANCHORS = ("centroid", "bottom-center")
_CEILINGS = dict.fromkeys((*_IMAGE, "peak", "rms", "mono_to_stereo_ratio", "action_ready"), 1)
_CEILINGS["boundary_jump"] = 2


def describe():
    from visual_review import GATE, MODES

    return {
        "takes": "Map IDs to paths, $slots or @references of one media type. Use PNG directories for frames.",
        "metrics": _METRICS,
        "options": _OPTIONS,
        "vision_mode": [*MODES, GATE],
        "anchors": _ANCHORS,
        "defaults": {"checks": {}, **_DEFAULTS},
        "checks": {"per_metric": "min and/or max inclusive", "weight": 1, "hard": False},
    }


def _number(value):
    return type(value) in (float, int) and abs(value) <= sys.float_info.max


def validate(job):
    """Check option names and units offline. The runner resolves paths and references."""
    if not isinstance(job, dict):
        raise ValueError("qacheck needs a step object")
    media = job.get("media")
    if not isinstance(media, str) or media not in INPUT_TYPES:
        raise ValueError(f"choose media from {list(INPUT_TYPES)}")
    extra = set(job) - {"id", "kind", "seed", "media", "takes", "checks", *_OPTIONS[media]}
    if extra:
        raise ValueError(f"unsupported {media} options {sorted(extra)}")
    takes = job.get("takes")
    if not isinstance(takes, dict) or not takes or not all(
        isinstance(v, str) and v.strip() for pair in takes.items() for v in pair
    ):
        raise ValueError("takes must map nonempty take IDs to paths")
    threshold = job.get("alpha_threshold", _DEFAULTS["alpha_threshold"])
    if not _number(threshold) or not 0 <= threshold <= 1:
        raise ValueError("alpha_threshold must be in 0..1")
    if job.get("anchor", _DEFAULTS["anchor"]) not in _ANCHORS:
        raise ValueError(f"choose anchor from {list(_ANCHORS)}")
    if media == "audio":
        wavcheck.validate({key: job[key] for key in _OPTIONS[media] if key in job})
        if "beats_per_bar" in job and "bpm" not in job:
            raise ValueError("beats_per_bar requires bpm")

    if "finishing_check" in job and job["finishing_check"] not in ("alpha_specks", "skin_rim"):
        raise ValueError("finishing_check must be alpha_specks or skin_rim")

    if "vision_mode" in job:
        from visual_review import validate_mode

        validate_mode(job["vision_mode"])
    checks = job.get("checks", {})
    if not isinstance(checks, dict):
        raise ValueError("checks must map metrics to limits")
    for name, rule in checks.items():
        if name not in _METRICS[media]:
            raise ValueError(f"unknown {media} metric {name!r}, see ./art describe qacheck")
        if name == "drift_ms" and "bpm" not in job:
            raise ValueError("drift_ms requires bpm")
        if name == "boundary_jump" and not job.get("loop"):
            raise ValueError("boundary_jump requires loop=true")
        if (not isinstance(rule, dict) or not {"min", "max"} & rule.keys()
                or set(rule) - {"min", "max", "weight", "hard"}):
            raise ValueError(f"{name} needs min and/or max, optional weight and hard")
        weight = rule.get("weight", 1)
        if not _number(weight) or weight <= 0 or type(rule.get("hard", False)) is not bool:
            raise ValueError(f"{name} needs a positive weight and boolean hard")
        ceiling = _CEILINGS.get(name, math.inf)
        low, high = rule.get("min", 0), rule.get("max", ceiling)
        if not _number(low) or ("max" in rule and not _number(high)) or not 0 <= low <= high <= ceiling:
            raise ValueError(f"{name} needs finite, ordered limits in 0..{ceiling}")


def _halo(pixels):
    """Mean straight RGB jump across 4-connected changes in nonzero alpha."""
    import numpy as np

    total = count = 0
    for top in range(0, len(pixels), 256):
        band = pixels[top : top + 257]   # one shared row, so no vertical pair is lost between bands
        for a, b in ((band[:-1], band[1:]), (band[:256, :-1], band[:256, 1:])):
            x, y = a[..., 3], b[..., 3]
            edge = (x != y) & (x > 0) & (y > 0)
            delta = a[edge, :3].astype(np.int16) - b[edge, :3]
            total += int(np.abs(delta).sum())
            count += delta.size
    return total / (255 * count) if count else 0.0


def _anchor(alpha, visible, mode):
    import numpy as np

    if not visible.any():
        return None
    if mode == "bottom-center":
        xs = np.flatnonzero(visible.any(axis=0))
        ys = np.flatnonzero(visible.any(axis=1))
        return (int(xs[0] + xs[-1]) + 1) / 2, int(ys[-1]) + 1
    weights = alpha * visible
    return tuple(float(np.average(np.arange(len(w)) + 0.5, weights=w))
                 for w in (weights.sum(axis=0), weights.sum(axis=1)))


def _image(path, options):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        return image_metrics(depth_map.eight_bit(ImageOps.exif_transpose(source)).convert("RGBA"), options)


def image_metrics(image, options):
    """Measure an already decoded RGBA image."""
    import numpy as np
    from PIL import ImageStat

    pixels = np.asarray(image)
    alpha = pixels[..., 3]
    visible = alpha > options["alpha_threshold"] * 255
    r, g, b = (pixels[..., i] for i in range(3))
    clipped = (r == 0) | (g == 0) | (b == 0) | (r == 255) | (g == 255) | (b == 255)
    interior = visible[1:-1, 1:-1]
    count = int(visible.sum())
    # Premultiplication hides arbitrary RGB stored under fully transparent pixels.
    import transform

    premult = image.convert("RGBa")
    rgba = np.asarray(premult)
    seam_val = max(transform.wrap_edge_steps(rgba, peak_channel=True)) / 255

    metrics = {
        "seam": seam_val,
        "alpha_coverage": count / visible.size,
        "halo": _halo(pixels) if alpha.min() != alpha.max() else 0.0,
        "edge_coverage": (count - int(interior.sum())) / (visible.size - interior.size),
        "clipped_rgb": int((clipped & visible).sum()) / count if count else 0.0,
        "stddev": max(ImageStat.Stat(premult).stddev) / 255,
    }
    if options.get("uniform"):
        # Exact equal-neighbour ratio in premultiplied space includes blank areas.
        packed = rgba.view(np.uint32).reshape(visible.shape)
        pairs = packed[:-1].size + packed[:, :-1].size
        equal = np.count_nonzero(packed[:-1] == packed[1:]) + np.count_nonzero(packed[:, :-1] == packed[:, 1:])
        metrics["uniform_ratio"] = equal / pairs if pairs else 1.0
    anchor = _anchor(alpha, visible, options["anchor"]) if "anchor" in options else None
    return metrics, anchor, image.size


def _frames(directory, options, resolve):
    paths = vid2sheet.png_sequence(directory)
    if not paths:
        raise ValueError("no PNG frames")
    ranges = {}
    previous = size = None
    jitter = 0.0
    for path in paths:
        # Register each frame digest with the runner, not only the directory.
        values, anchor, frame_size = _image(resolve(path), options)
        if size is not None and frame_size != size:
            raise ValueError(f"{path.name} has a different frame size")
        if anchor is None:
            jitter = None
        elif previous is not None and jitter is not None:
            jitter = max(jitter, math.dist(previous, anchor))
        previous, size = anchor, frame_size
        for key, value in values.items():
            bounds = ranges.setdefault(key, {"min": value, "max": value})
            bounds["min"] = min(bounds["min"], value)
            bounds["max"] = max(bounds["max"], value)
    return {"metrics": {**ranges, "jitter_px": jitter if len(paths) > 1 else None}, "frames": len(paths)}


def _audio(path, options):
    report = wavcheck.analyze_pcm(*wavcheck.read_wav16(path), **options)
    metrics = {k: report[k] for k in ("clipped_samples", "peak", "rms", "seconds")}
    metrics["mono_to_stereo_ratio"] = (report["mono_downmix"] or {}).get("mono_to_stereo_ratio")
    if report["loop"]:
        metrics["boundary_jump"] = report["loop"]["boundary_jump"]
    if report["tempo_grid"]:
        metrics["drift_ms"] = abs(report["tempo_grid"]["drift_ms"])
    return {"metrics": metrics, "inspector_warnings": report["warnings"]}


def _glb(path):
    # Report topology defects for scoring. Malformed containers still fail inspection.
    report = glbcheck.inspect_glb(path, check_quality=False)
    metrics = glb_metrics(report)
    return {"metrics": metrics, "inspector_warnings": report["warnings"], "limitations": report["limitations"]}


def glb_metrics(report):
    geometry = report["geometry"]
    topology = geometry["topology"]
    complete = (topology["checked_primitives"] == geometry["primitives"] - geometry["non_triangle_primitives"]
                and not geometry["sparse_accessors"])
    # A skipped primitive cannot certify a zero-defect topology.
    metrics = {key: topology[key] if complete else None for key in _TOPOLOGY}
    metrics.update(triangles=report["budget"]["effective_triangles"],
                   action_ready=int(report["action_readiness"]["ready"]))
    return metrics


def _measure(media, path, options, resolve):
    if media == "audio":
        return _audio(path, options)
    if media == "glb":
        return _glb(path)
    if media == "frames":
        return _frames(path, options, resolve)
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = depth_map.eight_bit(ImageOps.exif_transpose(source)).convert("RGBA")
    row = {"metrics": image_metrics(image, options)[0]}
    if mode := options.get("finishing_check"):
        from pose_edits import finishing_defects

        row["fixable_pixels"] = finishing_defects(image, mode)
    if mode := options.get("vision_mode"):
        from visual_review import review_image

        try:
            row["vision"] = review_image(path, mode)
        except Exception as exc:      # the measures stand, whatever happens to the hint
            row["vision"] = {"ok": False, "pass": None, "mode": mode, "why": str(exc) or type(exc).__name__}
        if not row["vision"]["ok"]:
            row["vision"]["pass"] = None      # nobody looked
    return row


def _score(row, checks):
    if "error" in row:
        return dict(row, score=0.0, issues=[], hard_failures=["invalid_input"])
    issues, failures = [], []
    # Scale before summing so even very large finite weights stay comparable.
    scale = max((rule.get("weight", 1) for rule in checks.values()), default=1)
    weights, points = [], []
    for name, rule in checks.items():
        value = row["metrics"][name]
        if value is None:
            distance = math.inf
        else:
            low, high = (value["min"], value["max"]) if isinstance(value, dict) else (value, value)
            distance = max(0, rule.get("min", low) - low, high - rule.get("max", high))
        if distance > 0:
            issues.append(name)
            if rule.get("hard", False):
                failures.append(name)
        weight = rule.get("weight", 1) / scale
        weights.append(weight)
        points.append(weight / (1 + distance))
    score = math.fsum(points) / math.fsum(weights) if weights else 1.0
    return dict(row, score=score, issues=issues, hard_failures=failures)


def rank_takes(measurements, checks):
    """Pure ranking hook. Additional judges can supply named scalar metrics alongside these measurements."""
    takes = {key: _score(row, checks) for key, row in measurements.items()}
    eligible = [key for key, row in takes.items() if not row["hard_failures"]]
    ranking = sorted(eligible, key=lambda key: (-takes[key]["score"], key))
    failed = len(takes) - len(ranking)
    flagged = sum(bool(takes[key]["issues"]) for key in ranking)
    warnings = []
    if failed or flagged:
        warnings.append(f"qacheck: {failed} excluded, {flagged} ranked with issues. See qacheck.json")
    return {"takes": takes, "ranking": ranking, "warnings": warnings}


def _hints(rows):
    """What the vision model said about the takes and whether it looked at all. It changes no score, rank or result."""
    from picture_gate import HINT

    looks = {key: row.get("vision") or {"ok": False, "why": row.get("error") or "the take was not read"} for key, row in rows.items()}
    missed = {key: look.get("why") or "no answer" for key, look in looks.items() if not look["ok"]}
    said = []
    for key, why in missed.items():
        reason = why.rstrip()
        stop = "" if reason.endswith((".", "!", "?")) else "."
        said.append(f"qacheck: the vision review of {key} was not done: {reason}{stop} "
                    "The measured checks stand; look at the picture yourself.")
    said += [f"qacheck: the vision model remarks on {key}: {look.get('why') or 'see qacheck.json'}. {HINT}"
             for key, look in looks.items() if look["ok"] and not look["pass"]]
    return {"done": not missed, **({"not_done": missed} if missed else {}), "hint": HINT}, said


def hints(dest):
    """The lines of qacheck.json about the vision review, for the report of the run."""
    path = Path(dest) / "qacheck.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return [line for line in doc.get("warnings", ()) if "vision" in line] if "vision_review" in doc else []


def qacheck(job, dest, resolve, render):
    """Write only a report. Bad media in one take does not discard other results."""
    validate(job)
    media = job["media"]
    settings = {**_DEFAULTS, **job}
    options = {key: settings[key] for key in _OPTIONS[media] if key in settings}
    checks = job.get("checks", {})
    rows = {}
    for key, source in job["takes"].items():
        path = resolve(source)
        try:
            row = _measure(media, path, options, resolve)
        except (OSError, ValueError, SyntaxError) as exc:
            row = {"metrics": {}, "error": str(exc)}
        rows[key] = {"input": source, **row}
        if "finishing_check" in options and path.is_file():
            rows[key]["sha256"] = step_cache.sha(path)      # the clean-up trusts a report from a file by this
    report = {"media": media, "options": options, "checks": checks, **rank_takes(rows, checks)}
    if "vision_mode" in options:
        report["vision_review"], said = _hints(rows)
        report["warnings"] += said
    out = Path(dest) / "qacheck.json"
    out.write_text(json.dumps(report, allow_nan=False, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
