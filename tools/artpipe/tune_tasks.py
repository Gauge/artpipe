"""Block checks that score tuning candidates for a task (`./art tune TARGET --task BLOCK`).

Each task maps a building block to measured checks on one rendered image. The checks are the block's own
(`checks.figure`, `hand_check`); this module only turns their output into `tune_metrics`-style check rows
(`name`, `value`, `op`, `limit`, `pass`). A task adds rows to the generic render-health and DINOv3 rows;
a cell passes only when every row passes. Rows with `"judged": false` could not be measured and never fail a cell.
Brief checks and the reference-free style match stay advisory (docs/dev/design/TUNING.md) and are not tasks here.
Top-level imports are stdlib-only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

FIGURE_LIMITS = {"fg_share_min": 0.03, "fg_share_max": 0.85, "border_touch_max": 0.02, "stray_max": 0.02}


def _row(name: str, value: float, op: str, limit: float, unit: str = "") -> dict[str, Any]:
    ok = value >= limit if op == ">=" else value <= limit
    return {"name": name, "value": round(float(value), 5), "op": op, "limit": limit, "unit": unit, "pass": bool(ok), "judged": True}


def figure_checks(image_path: str | Path) -> list[dict[str, Any]]:
    """`cutout` block: the render separates into one figure on a flat ground by the block's own estimator."""
    import numpy as np
    from PIL import Image
    from checks import figure

    arr = np.asarray(Image.open(image_path).convert("RGBA"))
    parts = figure.inspect_figure(arr)
    fg, raw = parts["fg"], parts["raw"]
    area = float(fg.size)
    share = float(fg.sum()) / area
    ring = np.zeros_like(fg)
    pad = max(1, min(fg.shape) // 64)
    ring[:pad], ring[-pad:], ring[:, :pad], ring[:, -pad:] = True, True, True, True
    touch = float((fg & ring).sum()) / max(1.0, float(ring.sum()))
    stray = float((raw & ~parts["envelope"]).sum()) / area
    L = FIGURE_LIMITS
    return [
        _row("figure_share_min", share, ">=", L["fg_share_min"], "area"),
        _row("figure_share_max", share, "<=", L["fg_share_max"], "area"),
        _row("figure_border_touch_max", touch, "<=", L["border_touch_max"], "ring"),
        _row("figure_stray_max", stray, "<=", L["stray_max"], "area"),
    ]


def hand_checks(image_path: str | Path) -> list[dict[str, Any]]:
    """`hands` block: finger count and proportion checks; a render with no judgeable hand is `judged: false`."""
    from PIL import Image
    import hand_check

    res = hand_check.measure(Image.open(image_path).convert("RGB"))
    if res.get("cannot_judge"):
        return [{"name": "hand_anatomy", "value": 0.0, "op": "==", "limit": 1.0, "unit": res.get("cannot_judge_reason", "cannot_judge"),
                 "pass": True, "judged": False}]
    return [{"name": "hand_anatomy", "value": 1.0 if res["ok"] else 0.0, "op": "==", "limit": 1.0,
             "unit": ",".join(res.get("failed") or []) or "ok", "pass": bool(res["ok"]), "judged": True}]


TASKS: dict[str, Callable[[str | Path], list[dict[str, Any]]]] = {
    "cutout": figure_checks,
    "hands": hand_checks,
}


def known() -> list[str]:
    return sorted(TASKS)


def score(task: str, image_path: str | Path) -> list[dict[str, Any]]:
    if task not in TASKS:
        raise ValueError(f"Unknown --task {task!r}; scored blocks: {known()}")
    return TASKS[task](image_path)
