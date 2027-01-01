"""One-command helper for one-shot 3D meshes: score, choose, correct, fuse, guide.

    python oneshot.py score MODEL.glb CUTOUT.png [--depth PRIOR.npz]
    python oneshot.py choose CUTOUT.png TRY1.glb TRY2.glb ... --out DIR [--depth PRIOR.npz]
    python oneshot.py correct MODEL.glb VIEWS.json --out DIR [--sizes-mm X,Y,Z] [--round] [--no-colour]
    python oneshot.py fuse VIEWS.json VIEW1=M1.glb VIEW2=M2.glb ... --out DIR [--mode carved|best_angle|median|all]
    python oneshot.py guide MODEL.glb --out guide.json [--agreement agreement.npz] [--sizes-mm X,Y,Z]

See docs/artpipe/ONESHOT-3D.md. Prints one short JSON answer with the next step.
"""
import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS", "TBB_NUM_THREADS"):
    os.environ[_var] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

from workbench.output_paths import empty_folder, unused


def _parse_sizes(text: str | None) -> list[float] | None:
    if not text:
        return None
    vals = [float(x) for x in text.split(",")]
    if len(vals) != 3 or any(not math.isfinite(v) or v <= 0 for v in vals):
        raise ValueError("--sizes-mm needs three positive numbers: X,Y,Z")
    return vals


def _command(script, *args):
    return shlex.join([sys.executable, str(Path(__file__).with_name(script)), *map(str, args)])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("score", help="Score one try against the input cutout")
    p_sc.add_argument("model")
    p_sc.add_argument("cutout")
    p_sc.add_argument("--depth", default=None, help="Optional depth/normal .npz prior from the input picture")

    p_ch = sub.add_parser("choose", help="Score several tries, pick the best, and build an agreement map")
    p_ch.add_argument("cutout")
    p_ch.add_argument("models", nargs="+")
    p_ch.add_argument("--out", required=True)
    p_ch.add_argument("--depth", default=None)

    p_co = sub.add_parser("correct", help="Align to views/sizes, round where evidenced, bend outlines, project colour")
    p_co.add_argument("model")
    p_co.add_argument("views")
    p_co.add_argument("--out", required=True)
    p_co.add_argument("--sizes-mm", default=None)
    p_co.add_argument("--round", action="store_true", dest="force_round")
    p_co.add_argument("--no-colour", action="store_true")
    p_co.add_argument("--tex-size", type=int, default=1024)

    p_gd = sub.add_parser("guide", help="Write a plain size and cross-section guide with confidence 0..1")
    p_gd.add_argument("model")
    p_gd.add_argument("--out", required=True)
    p_gd.add_argument("--agreement", default=None)
    p_gd.add_argument("--sizes-mm", default=None)
    p_gd.add_argument("--stations", type=int, default=11)

    p_fs = sub.add_parser("fuse", help="Fuse multi-angle single-shot meshes using known cameras and sheet outlines")
    p_fs.add_argument("views")
    p_fs.add_argument("meshes", nargs="+", help="VIEW_NAME=PATH pairs")
    p_fs.add_argument("--out", required=True)
    p_fs.add_argument("--mode", choices=["carved", "best_angle", "median", "all"], default="carved")
    p_fs.add_argument("--sizes-mm", default=None)
    p_fs.add_argument("--grid-res", type=int, default=144)

    args = ap.parse_args(argv)
    try:
        out = _dispatch(args)
    except (OSError, ValueError, KeyError, TypeError) as err:
        out = {"ok": False, "status": "rejected", "error": str(err)}
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0 if out["ok"] else 1


def _dispatch(args):
    if args.cmd == "guide":
        unused(args.out)
    elif args.cmd != "score":
        empty_folder(args.out)
    if args.cmd == "score":
        from workbench import oneshot_score

        res = oneshot_score.score_try(Path(args.model), Path(args.cutout), Path(args.depth) if args.depth else None)
        out = {
            "ok": True,
            "status": "scored",
            "blind_score": res["blind_score"],
            "outline_iou_err_pct": res["view"]["outline_iou_err_pct"],
            "watertight": res["topology"]["watertight"],
            "pieces": res["topology"]["pieces"],
            "issues": res["issues"],
            "camera": res["camera"],
            "next": _command("oneshot.py", "correct", args.model, "views.json", "--out", "corrected"),
        }
    elif args.cmd == "choose":
        from workbench import oneshot_score

        res = oneshot_score.choose_best(
            Path(args.cutout), [Path(p) for p in args.models], Path(args.out),
            Path(args.depth) if args.depth else None,
        )
        ag_file = res["agreement"].get("agreement_file")
        out = {
            "ok": True,
            "status": "ranked",
            "chosen": res["chosen"],
            "blind_score": res["blind_score"],
            "issues": res["issues"],
            "agreement_p50_pct": res["agreement"].get("disagree_p50_pct"),
            "rejected": res["rejected"],
            "report": str(Path(args.out) / "choice.json"),
            "next": (
                _command("oneshot.py", "guide", res["chosen"], "--agreement", ag_file, "--out", Path(args.out) / "guide.json")
                if ag_file else _command("oneshot.py", "correct", res["chosen"], "views.json", "--out", Path(args.out) / "corrected")
            ),
        }
    elif args.cmd == "correct":
        from workbench import oneshot_correct

        res = oneshot_correct.correct_mesh(
            Path(args.model), Path(args.views), Path(args.out),
            sizes_mm=_parse_sizes(args.sizes_mm), force_round=args.force_round,
            project_colour=not args.no_colour, tex_size=args.tex_size,
        )
        out = {
            "ok": res["ok"],
            "accepted": res["accepted"],
            "status": res["status"],
            "model": res["final_glb"],
            "rounded": res["rounding"]["applied"],
            "outline_before_pct": res["bending"]["init_worst_iou_err_pct"],
            "outline_after_pct": res["bending"]["final_worst_iou_err_pct"],
            "colour_projected": res["fromviews"]["projected"],
            "appearance": res["appearance"],
            "warnings": res["warnings"],
            "report": str(Path(args.out) / "correction_report.json"),
            "next": (_command("printprep.py", "check", res["final_glb"], "--wall-mm", "0.45")
                     if res["status"] == "ready" else "Review the reference-view errors in the correction report."),
        }
    elif args.cmd == "fuse":
        from workbench import oneshot_fuse

        specs = []
        for item in args.meshes:
            if "=" not in item:
                raise ValueError(f"expected VIEW_NAME=PATH, got {item!r}")
            vn, gp = item.split("=", 1)
            specs.append((vn, Path(gp)))
        rep = oneshot_fuse.fuse_meshes(
            Path(args.views), specs, Path(args.out),
            mode=args.mode, sizes_mm=_parse_sizes(args.sizes_mm), grid_res=args.grid_res,
        )
        primary = rep["outputs"]["best_angle" if args.mode == "all" else args.mode]
        out = {
            "ok": primary["status"] != "rejected",
            "accepted": primary["accepted"],
            "status": primary["status"],
            "model": primary.get("glb"),
            "watertight": primary.get("watertight"),
            "pieces": primary.get("pieces"),
            "pre_join_fit": rep["pre_join_pairwise_fit"],
            "warnings": rep["warnings"] + primary.get("reasons", []),
            "report": str(Path(args.out) / "fusion_report.json"),
            "next": (_command("oneshot.py", "correct", primary["glb"], args.views, "--out", Path(args.out) / "coloured")
                     if primary["status"] == "ready" else "Review the mode results in the fusion report."),
        }
    else:
        from workbench import oneshot_guide

        guide = oneshot_guide.build_guide(
            Path(args.model), Path(args.out),
            Path(args.agreement) if args.agreement else None,
            sizes_mm=_parse_sizes(args.sizes_mm), stations=args.stations,
        )
        out = {
            "ok": True,
            "guide": str(args.out),
            "outer_size_mm": guide["outer_size_mm"],
            "primary_axis": guide["primary_axis"],
            "stations": len(guide["sections_along_height_y"]),
            "next": "use outer_size_mm and sections_along_* as starting proportions; check low-confidence stations against views",
        }
    return out


if __name__ == "__main__":
    sys.exit(main())
