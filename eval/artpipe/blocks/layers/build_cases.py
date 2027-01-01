"""Build the `layer_scenes` answer-key set for the layering bench.

Writes `<validation root>/layer_scenes/manifest.json` (schema `artpipe.block_cases/1`, joins only the
`layers` bench) and one PNG stack per case under `cases/`. Procedural, CC0, deterministic: every style
gets four scenes (one per background, edges rotating) and two characters (rig part schema).

    "$PY" eval/artpipe/blocks/layers/build_cases.py [--root DIR]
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

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import layer_scenes  # noqa: E402

SET = "layer_scenes"


def plan_cases():
    """(builder, seed, kwargs) for every case, in a fixed order."""
    out = []
    seed = 100
    for si, style in enumerate(layer_scenes.STYLES):
        for bi, bg in enumerate(layer_scenes.BACKGROUNDS):
            edge = layer_scenes.EDGES[(si + bi) % len(layer_scenes.EDGES)]
            out.append(("scene", seed, {"style": style, "background": bg, "edge": edge,
                                        "occlusion": (0.2, 0.4, 0.6, 0.8)[(si + bi) % 4]}))
            seed += 1
        for ci in range(2):
            edge = layer_scenes.EDGES[(si + 2 * ci + 1) % len(layer_scenes.EDGES)]
            bg = layer_scenes.BACKGROUNDS[(si + ci) % len(layer_scenes.BACKGROUNDS)]
            out.append(("character", seed, {"style": style, "background": bg, "edge": edge}))
            seed += 1
    return out


def build(root: Path) -> Path:
    set_dir = root / SET
    if (set_dir / "cases").exists():
        shutil.rmtree(set_dir / "cases")
    set_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, seed, kw in plan_cases():
        fn = layer_scenes.scene_case if kind == "scene" else layer_scenes.character_case
        rows.append(layer_scenes.write_case(fn(seed, **kw), set_dir))
    doc = {"schema": "artpipe.block_cases/1", "set": SET, "blocks": ["layers", "layerfill"],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "builder": "eval/artpipe/blocks/layers/build_cases.py", "cases": rows}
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
