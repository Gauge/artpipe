"""Build and verify the `layer_soft` exact answer-key set for soft and difficult edges.

Writes `<root>/layer_soft/manifest.json` (`artpipe.block_cases/1`), canonical trimmed element parts under
`layer_soft/elements/<id>/`, full-canvas `LayerSet` PNG stacks and individual parts under
`layer_soft/cases/<case_id>/`, `verification.json`, `contact_sheet.png`, and `edge_crops_1to1.png`.

Resumable: existing cases that pass `layer_soft.verify_case` are reused unless `--fresh` is passed, and
`manifest.json` is written atomically via `.manifest.json.tmp` -> `os.replace`.

    "$PY" eval/artpipe/blocks/layers/build_soft.py --root DIR [--assets-home DIR] [--limit-elements N]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (HERE, HERE.parent, ROOT / "tools/artpipe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import layer_soft  # noqa: E402
import soft_blender  # noqa: E402


def _atomic_write_json(path: Path, doc: dict):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def select_specs(limit_elements: int | None = None, procedural_only: bool = False) -> list[layer_soft.ElementSpec]:
    specs = list(layer_soft.ELEMENT_SPECS)
    if procedural_only:
        specs = [s for s in specs if s.source_kind == "procedural"]
    if limit_elements is not None:
        specs = specs[:limit_elements]
    return specs


def build(root: Path, *, assets_home: Path | None = None, cache_dir: Path | None = None,
          limit_elements: int | None = None, procedural_only: bool = False,
          fresh: bool = False, contact_sheet: bool = True) -> dict:
    root = Path(root)
    set_dir = root / layer_soft.SET
    if fresh and set_dir.exists():
        shutil.rmtree(set_dir)
    set_dir.mkdir(parents=True, exist_ok=True)
    cache_3d = Path(cache_dir) if cache_dir else (set_dir / "_cache_3d")

    specs = select_specs(limit_elements=limit_elements, procedural_only=procedural_only)

    # Load previously verified rows when resuming
    existing_rows: dict[str, dict] = {}
    manifest_path = set_dir / "manifest.json"
    if manifest_path.is_file() and not fresh:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in prev.get("cases", []):
                if layer_soft.verify_case(row, set_dir)["ok"]:
                    existing_rows[row["id"]] = row
        except Exception:
            existing_rows = {}

    # Batch all needed 3D Blender renders in ONE persistent headless Blender run
    need_3d = []
    for sp in specs:
        if sp.source_kind == "render_3d":
            all_cached = all(f"{sp.id}_{bk}" in existing_rows for bk in layer_soft.BACKGROUNDS)
            if not all_cached or fresh:
                need_3d.append({"id": sp.id, "kind": sp.builder, "seed": sp.seed,
                                "harden_binary": "harden_binary" in sp.params})
    rendered_3d = (soft_blender.render_3d_batch(need_3d, cache_3d, assets_home=assets_home, fresh=fresh)
                   if need_3d else {})

    rows: list[dict] = []
    element_metas: list[dict] = []
    for idx, sp in enumerate(specs, 1):
        case_ids = [f"{sp.id}_{bk}" for bk in layer_soft.BACKGROUNDS]
        emeta_path = set_dir / "elements" / sp.id / "element.json"
        if not fresh and emeta_path.is_file() and all(cid in existing_rows for cid in case_ids):
            element_metas.append(json.loads(emeta_path.read_text(encoding="utf-8")))
            rows.extend(existing_rows[cid] for cid in case_ids)
            continue

        elem_fg, elem_alpha = layer_soft.generate_element(
            sp, cache_3d=cache_3d, assets_home=assets_home, rendered_3d=rendered_3d
        )
        emeta = layer_soft.save_element_master(sp, elem_fg, elem_alpha, set_dir)
        element_metas.append(emeta)
        for bi, bk in enumerate(layer_soft.BACKGROUNDS):
            row = layer_soft.write_soft_case(sp, bk, bi, elem_fg, elem_alpha, set_dir, assets_home=assets_home)
            rows.append(row)

        # Checkpoint manifest periodically during long builds for power-loss resilience
        if idx % 10 == 0:
            _atomic_write_json(manifest_path, {
                "schema": "artpipe.block_cases/1",
                "set": layer_soft.SET,
                "blocks": layer_soft.BLOCKS,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "builder": "eval/artpipe/blocks/layers/build_soft.py",
                "elements": element_metas,
                "cases": rows,
            })

    doc = {
        "schema": "artpipe.block_cases/1",
        "set": layer_soft.SET,
        "blocks": layer_soft.BLOCKS,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "eval/artpipe/blocks/layers/build_soft.py",
        "elements": element_metas,
        "cases": rows,
    }
    _atomic_write_json(manifest_path, doc)

    verification = layer_soft.verify_manifest(manifest_path)
    _atomic_write_json(root / "verification.json", verification)
    if not verification["ok"]:
        raise RuntimeError(f"layer_soft verification failed: {json.dumps(verification['failed'][:3], indent=1)}")

    sheets = layer_soft.write_contact_sheets(manifest_path, root) if contact_sheet else {}
    return {
        "ok": verification["ok"],
        "manifest": str(manifest_path),
        "elements": verification["elements"],
        "cases": verification["cases"],
        "holdout_cases": verification["holdout_cases"],
        "holdout_share": verification["holdout_share"],
        "planted_caught": f"{verification['planted_proof']['caught']}/{verification['planted_proof']['planted']}",
        **sheets,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="output folder under which layer_soft/ is written")
    ap.add_argument("--assets-home", type=Path, default=None,
                    help="staged assets home holding data/artpipe/answer_keys, corpus/sources, packages/resvg-py-0.5.0")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Local cache directory for 3D renders")
    ap.add_argument("--limit-elements", type=int, default=None, help="build only the first N elements")
    ap.add_argument("--procedural-only", action="store_true", help="run procedural 2D elements only")
    ap.add_argument("--fresh", action="store_true", help="rebuild from scratch instead of resuming")
    ap.add_argument("--no-contact-sheet", action="store_true", help="skip writing contact sheets")
    args = ap.parse_args(argv)

    assets_home = args.assets_home or (Path(os.environ["ARTPIPE_ASSETS_HOME"]) if os.environ.get("ARTPIPE_ASSETS_HOME") else None)
    res = build(
        args.root,
        assets_home=assets_home,
        cache_dir=args.cache_dir,
        limit_elements=args.limit_elements,
        procedural_only=args.procedural_only,
        fresh=args.fresh,
        contact_sheet=not args.no_contact_sheet,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
