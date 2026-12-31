"""Build the `light_scenes` answer-key set for the light-split bench.

Writes `<validation root>/light_scenes/manifest.json` (schema `artpipe.block_cases/1`, joins only the
`lightsplit` bench) and one lit stack with its answer key per case under `cases/`: every albedo style of
`light_scenes.STYLES` with every shading mode, once as a scene and once as a character, backgrounds and
edges rotating. Procedural, CC0, deterministic.

    "$PY" eval/artpipe/blocks/lightsplit/build_cases.py [--root DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import light_scenes  # noqa: E402

SET = "light_scenes"
BACKGROUNDS = ("flat", "gradient", "noise", "stripes")
EDGES = ("antialiased", "hard", "hair", "antialiased")


def plan_cases():
    out, seed, i = [], 300, 0
    for style in light_scenes.STYLES:
        for shading in light_scenes.SHADING:
            for kind in ("scene", "character"):
                out.append((seed, {"kind": kind, "style": style, "shading": shading,
                                   "background": BACKGROUNDS[i % 4], "edge": EDGES[(i // 2) % 4]}))
                seed += 1
                i += 1
    return out


def build(root: Path) -> Path:
    set_dir = root / SET
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = [light_scenes.write_case(light_scenes.lit_case(seed, **kw), set_dir) for seed, kw in plan_cases()]
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["lightsplit"],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "builder": "eval/artpipe/blocks/lightsplit/build_cases.py", "cases": rows}
    path = set_dir / "manifest.json"
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, help="validation root (default: the harness's)")
    args = ap.parse_args(argv)
    if args.root:
        root = args.root
    else:
        import harness
        root = harness.validation_root()
    path = build(root)
    print(json.dumps({"ok": True, "manifest": str(path), "cases": len(json.loads(path.read_text())["cases"])}))


if __name__ == "__main__":
    main()
