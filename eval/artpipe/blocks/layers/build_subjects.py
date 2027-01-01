"""Build, verify, and benchmark the `layer_subjects` exact multi-subject layered answer-key set.

Writes `<root>/layer_subjects/manifest.json` (`artpipe.block_cases/1`), full-canvas amodal `LayerSet`
PNG stacks, visible/completed masks, 2D submesh part masks, and `objects.json` metadata under
`layer_subjects/cases/<scene_id>/`, plus `subjects_verification.json`, `subjects_contact_sheet.png`,
`subjects_amodal_1to1.png`, and optional `subjects_cpu_baselines.json`.

Resumable: existing cases passing `layer_subjects.verify_case` are reused unless `--fresh` is passed,
and all JSON outputs are written atomically via temp file + `os.replace`.

    "$PY" eval/artpipe/blocks/layers/build_subjects.py --root DIR [--subjects-dir DIR] [--assets-home DIR]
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
for p in (HERE, HERE.parent, ROOT / "tools/artpipe", ROOT / "eval/artpipe/blocks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import layer_subjects  # noqa: E402
import subject_assets  # noqa: E402
import subject_blender  # noqa: E402


def _atomic_write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build(
    root: Path,
    *,
    subjects_dir: Path | None = None,
    assets_home: Path | None = None,
    cache_dir: Path | None = None,
    limit_scenes: int | None = None,
    synthetic_fallback: bool = False,
    fresh: bool = False,
    contact_sheet: bool = True,
    run_baselines: bool = False,
    threads: int = 12,
) -> dict:
    subject_assets.validate_roster_invariants()
    root = Path(root)
    set_dir = root / layer_subjects.SET
    if fresh and set_dir.exists():
        shutil.rmtree(set_dir)
    set_dir.mkdir(parents=True, exist_ok=True)
    cache_3d = Path(cache_dir) if cache_dir else (root / "_cache_subjects_3d")

    specs = list(subject_assets.SCENE_SPECS)
    if limit_scenes is not None:
        specs = specs[:limit_scenes]

    existing_rows: dict[str, dict] = {}
    manifest_path = set_dir / "manifest.json"
    if manifest_path.is_file() and not fresh:
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            for row in prev.get("cases", []):
                if layer_subjects.verify_case(row, set_dir)["ok"]:
                    existing_rows[row["id"]] = row
        except Exception:
            existing_rows = {}

    need_render = [sp for sp in specs if fresh or sp.id not in existing_rows]
    npz_map = (
        subject_blender.render_scenes_batch(
            need_render,
            cache_3d,
            subjects_dir=subjects_dir,
            assets_home=assets_home,
            synthetic_fallback=synthetic_fallback,
            fresh=fresh,
            threads=threads,
        )
        if need_render
        else {}
    )

    rows: list[dict] = []
    for idx, sp in enumerate(specs, start=1):
        if not fresh and sp.id in existing_rows:
            rows.append(existing_rows[sp.id])
            continue
        npz_path = npz_map.get(sp.id) or (cache_3d / f"{sp.id}.npz")
        row = layer_subjects.write_subject_case(sp, npz_path, set_dir)
        rows.append(row)

        if idx % 5 == 0:
            _atomic_write_json(manifest_path, {
                "schema": "artpipe.block_cases/1",
                "set": layer_subjects.SET,
                "blocks": layer_subjects.BLOCKS,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "builder": "eval/artpipe/blocks/layers/build_subjects.py",
                "cases": rows,
            })

    doc = {
        "schema": "artpipe.block_cases/1",
        "set": layer_subjects.SET,
        "blocks": layer_subjects.BLOCKS,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "builder": "eval/artpipe/blocks/layers/build_subjects.py",
        "cases": rows,
    }
    _atomic_write_json(manifest_path, doc)

    verification = layer_subjects.verify_manifest(manifest_path)
    _atomic_write_json(root / "subjects_verification.json", verification)
    if not verification["ok"]:
        raise RuntimeError(
            f"layer_subjects verification failed: "
            f"failed={verification['failed'][:3]} leak={verification['subject_leak']} "
            f"planted={verification['planted_proof']['ok']}"
        )

    sheets = layer_subjects.write_contact_sheets(manifest_path, root) if contact_sheet else {}
    baselines = {}
    if run_baselines:
        b_res = layer_subjects.run_cpu_baselines(manifest_path)
        b_path = root / "subjects_cpu_baselines.json"
        _atomic_write_json(b_path, b_res)
        baselines = {
            "cpu_baselines": str(b_path),
            "layerfind_pass_rate": b_res["layerfind_cpu_flat_saliency"]["scene_pass_rate"],
            "layerorder_pass_rate": b_res["layerorder_cpu_segment_order"]["scene_pass_rate"],
            "layerfill_given_auto_pass_rate": b_res["layerfill_cpu"]["given_auto"]["scene_pass_rate"],
        }

    return {
        "ok": verification["ok"],
        "manifest": str(manifest_path),
        "cases": verification["cases"],
        "holdout_cases": verification["holdout_cases"],
        "holdout_case_share": verification["holdout_case_share"],
        "unique_subjects": verification["unique_subjects"],
        "holdout_subjects": verification["holdout_subjects"],
        "holdout_subject_share": verification["holdout_subject_share"],
        "planted_caught": f"{verification['planted_proof']['caught']}/{verification['planted_proof']['planted']}",
        **sheets,
        **baselines,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="output folder under which layer_subjects/ is written")
    ap.add_argument("--subjects-dir", type=Path, default=None, help="staged CC0/CC-BY 3D models folder")
    ap.add_argument("--assets-home", type=Path, default=None, help="staged corpus/sources home (HDRIs, Knight, Mage)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Local cache folder for multi-pass 3D .npz renders")
    ap.add_argument("--limit-scenes", type=int, default=None, help="build only the first N scenes")
    ap.add_argument("--synthetic-fallback", action="store_true", help="allow procedural 3D fallback (offline tests)")
    ap.add_argument("--fresh", action="store_true", help="rebuild from scratch instead of resuming")
    ap.add_argument("--no-contact-sheet", action="store_true", help="skip writing contact sheets")
    ap.add_argument("--run-baselines", action="store_true", help="run CPU layerfind/layerorder/layerfill baselines")
    ap.add_argument("--threads", type=int, default=12, help="Blender Cycles CPU render threads (capped <=12, <=8 night)")
    args = ap.parse_args(argv)

    subjects_dir = args.subjects_dir or (
        Path(os.environ["ARTPIPE_SUBJECTS_DIR"]) if os.environ.get("ARTPIPE_SUBJECTS_DIR") else None
    )
    assets_home = args.assets_home or (
        Path(os.environ["ARTPIPE_ASSETS_HOME"]) if os.environ.get("ARTPIPE_ASSETS_HOME") else None
    )
    res = build(
        args.root,
        subjects_dir=subjects_dir,
        assets_home=assets_home,
        cache_dir=args.cache_dir,
        limit_scenes=args.limit_scenes,
        synthetic_fallback=args.synthetic_fallback,
        fresh=args.fresh,
        contact_sheet=not args.no_contact_sheet,
        run_baselines=args.run_baselines,
        threads=args.threads,
    )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
