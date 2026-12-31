"""Build `part_touch`: the same drawing with its repeated parts apart and touching, counts known by construction.

`part_keys` counts instances by the gaps in the true mask, so it cannot show what happens when two instances touch.
Here every instance is drawn and saved alone. Five subjects, four styles, two spacings; a thin outline keeps
touching instances countable by eye. CC0, procedural.

    "$PY" eval/artpipe/blocks/partsplit/build_touch.py [--root DIR]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "layers"), str(HERE.parents[3] / "tools/artpipe")]

import build_cases  # noqa: E402
import layer_scenes as ls  # noqa: E402

SET = "part_touch"
SIZE = (640, 480)
STYLES = {"flat": "flat_vector", "cel": "cel_anime", "soft": "toon_3d", "textured": "painterly"}
GAP = {"apart": 0.6, "touching": 0.0}     # gap between instances, share of an instance's width


def row(n, width, cx, gap):
    """Centres of `n` instances of `width` in a row around `cx`."""
    step = width * (1 + gap)
    return [cx + (i - (n - 1) / 2) * step for i in range(n)]


def scenes(gap):
    """subject -> (group, parent, body shapes [(rgb, draw)], part name, part rgb, instance draws, shapes on top)."""
    e, p, r, limb, u = ls._ellipse, ls._poly, ls._rect, ls._limb, ls._union
    return {
        "truck": ("objects", "truck", [((190, 60, 50), r(90, 170, 420, 350)), ((90, 130, 180), r(425, 220, 550, 350))],
                  "wheel", (50, 50, 58), [e(x, 360, 44, 44) for x in row(3, 88, 270, gap)], []),
        "house": ("scenery", "house", [((225, 200, 150), r(110, 190, 530, 430)),
                                       ((150, 70, 50), p([(80, 195), (320, 60), (560, 195)]))],
                  "window", (110, 170, 215), [r(x - 32, 250, x + 32, 340) for x in row(4, 64, 320, gap)], []),
        "coat": ("clothing", "coat", [((70, 90, 140), p([(230, 70), (410, 70), (470, 440), (170, 440)])),
                                      ((60, 80, 125), u(limb(225, 100, 140, 300, 32), limb(415, 100, 500, 300, 32)))],
                 "button", (235, 200, 90), [e(320, y - 15, 21, 21) for y in row(4, 42, 270, gap)], []),
        "cat": ("animals", "cat", [((205, 150, 95), e(320, 300, 150, 95)), ((215, 160, 105), e(320, 170, 88, 78)),
                                   ((150, 90, 70), u(p([(245, 130), (255, 55), (305, 100)]),
                                                     p([(335, 100), (385, 55), (395, 130)])))],
                "paw", (245, 235, 220), [e(x, 395, 36, 24) for x in row(2, 72, 320, gap)],
                [((40, 60, 40), u(e(290, 165, 11, 14), e(350, 165, 11, 14)))]),
        "robot": ("faces", "robot_face", [((170, 180, 190), r(170, 90, 470, 400))],
                  "eye", (250, 225, 90), [e(x, 200, 42, 42) for x in row(2, 84, 320, gap)],
                  [((60, 60, 70), r(250, 320, 390, 345))]),
    }


def cases():
    for spacing, gap in GAP.items():
        for i, (subject, (group, parent, body, part, rgb, draws, top)) in enumerate(scenes(gap).items()):
            for j, (style, label) in enumerate(STYLES.items()):
                rng = np.random.default_rng(100 * i + j)
                picture = ls._background(SIZE, "gradient", rng, ((205, 225, 215), (238, 238, 228)))[..., :3].astype(np.float32)
                whole, single = np.zeros(SIZE[::-1], np.float32), []
                for kind, colour, draw in ([("body", c, d) for c, d in body] + [("part", rgb, d) for d in draws]
                                           + [("top", c, d) for c, d in top]):
                    rgba = ls._paint(ls._alpha(SIZE, draw), colour, style, rng, outline=True)
                    a = rgba[..., 3].astype(np.float32) / 255
                    picture = picture * (1 - a[..., None]) + rgba[..., :3] * a[..., None]
                    single = [m * (1 - a) for m in single]
                    if kind == "part":
                        single.append(a)
                    whole = np.maximum(whole, a)
                yield {"id": f"{subject}_{spacing}_{style}", "group": group, "style": label, "spacing": spacing,
                       "image": np.rint(picture).astype(np.uint8), "parent": parent, "parent_mask": whole,
                       "masks": {part: np.max(single, 0)}, "single": {part: single}, "licence": build_cases.CC0.replace(
                           "build_cases", "build_touch"), "source": {"kind": "procedural"}}


def main(argv=None):
    import harness

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path)
    folder = (ap.parse_args(argv).root or harness.validation_root()) / SET
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    todo = list(cases())
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(build_cases.write, todo, [folder] * len(todo)))
    (folder / "manifest.json").write_text(json.dumps(
        {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["partsplit"],
         "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "builder": "eval/artpipe/blocks/partsplit/build_touch.py", "cases": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "cases": len(rows), "manifest": str(folder / "manifest.json")}))


if __name__ == "__main__":
    main()
