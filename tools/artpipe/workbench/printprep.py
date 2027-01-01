"""Prepare named, static GLB parts for printing. See docs/artpipe/PRINT-PREP.md."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# Set these before importing numeric libraries, including when called from the shell.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                 "BLIS_NUM_THREADS", "TBB_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "IGL_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

PRUSA = "https://help.prusa3d.com/article/modeling-with-3d-printing-in-mind_164135"
LAYERS = "https://help.prusa3d.com/article/layers-and-perimeters_1748"
FORM = "https://formlabs.com/white-papers/form-4-design-guide/"
HOLLOW_EXAMPLE = "https://formlabs.com/blog/how-to-hollow-out-3d-models/"

RANGES = {
    "fff_0.4_mm": {
        "wall_mm": {"range": [0.45, 1.35], "basis": "One to three 0.45 mm extrusion widths; "
                    "confirm exact slicer perimeter spacing", "source": PRUSA},
        "detail_mm": {"range": [0.45, 0.90], "basis": "One to two extrusion widths as a design "
                      "starting range for lateral features", "source": PRUSA},
        "layer_mm": {"range": [0.10, 0.32], "basis": "Common lower target and 80% nozzle ceiling", "source": LAYERS},
        "starting_clearance_mm": {"range": [0.20, 0.40], "basis": "Published accuracy and initial moving-part "
                                  "clearance inform this coupon trial range", "source": PRUSA},
    },
    "resin_form_4_example": {
        "wall_mm": {"range": [0.20, 0.60], "basis": "Form 4 minimum to a sturdier trial wall; "
                    "0.6 mm is a starting suggestion for handling", "source": FORM},
        "detail_mm": {"range": [0.10, 0.20], "basis": "Embossed to engraved detail recommendations", "source": FORM},
        "trial_clearance_mm": {"range": [0.20, 0.40], "basis": "Start with 0.40 mm opposing-surface clearance "
                                "for co-printed mating geometry; measure fit of separate parts with a coupon", "source": FORM},
        "drain_mm": {"range": [0.75, 3.0], "basis": "Form 4 minimum to a larger working hole "
                     "for washing; choose using resin flow and area", "source": FORM},
        "trial_hollow_wall_mm": {"range": [1.5, 3.0], "basis": "Trial range around the illustrated 2 mm sample; "
                                  "validate under print and post-process loads", "source": HOLLOW_EXAMPLE},
    },
}


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("enter a finite number above zero")
    return number


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("enter a finite number")
    return number


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_settings(path):
    data = read_json(path)
    if not isinstance(data, dict) or data.get("technology") not in ("fff", "resin"):
        raise ValueError("settings need technology fff or resin")
    required = ["min_wall_mm", "min_detail_mm", "layer_mm", "overhang_degrees"]
    required += ["nozzle_mm"] if data["technology"] == "fff" else ["min_drain_mm"]
    for key in required:
        val = data.get(key)
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"settings need a positive {key}")
    if data["overhang_degrees"] >= 90:
        raise ValueError("overhang_degrees is an angle from vertical strictly between 0 and 90")
    return data


def write_json(path, data):
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, allow_nan=False) + "\n")


def parser():
    main = argparse.ArgumentParser(description=__doc__)
    sub = main.add_subparsers(dest="step", required=True)
    sub.add_parser("ranges", help="show sourced printer starting ranges")
    report = sub.add_parser("repair", help="report input geometry and printer feature risks")
    close = sub.add_parser("solidify", help="repair bounded topology defects and union shells")
    for stage in (report, close):
        stage.add_argument("glb", type=Path)
        stage.add_argument("--height-mm", required=True, type=positive)
        stage.add_argument("--settings", required=True, type=Path)
        stage.add_argument("--out", required=True, type=Path)
    close.add_argument("--distance-mm", required=True, type=positive, help="assembly surface tolerance in mm")
    close.add_argument("--repair-mm", type=positive, help="limit for folded-surface repair; defaults to --distance-mm")
    close.add_argument("--crossing-python", type=Path, help="opt in to a separate Python with libigl/CGAL")
    close.add_argument("--patch-holes-mm", type=positive, default=0, help="allow triangle/quad caps up to this span")
    close.add_argument("--groups", type=Path, help="JSON object mapping piece names to lists of input part names")
    warning = sub.add_parser("check", help="locate crossings, contacts and thin walls for builders")
    warning.add_argument("glb", type=Path)
    warning.add_argument("--wall-mm", required=True, type=positive)
    warning.add_argument("--height-mm", type=positive, help="normalize to this height before checking")
    cut = sub.add_parser("split", help="cut a named joint or a single plane and key it")
    cut.add_argument("bundle", type=Path)
    cut.add_argument("--piece")
    cut.add_argument("--out", required=True, type=Path)
    line = cut.add_mutually_exclusive_group()
    line.add_argument("--joint", nargs=2, metavar=("PART_A", "PART_B"))
    line.add_argument("--normal", nargs=3, type=finite, metavar=("NX", "NY", "NZ"))
    line.add_argument("--max-z-mm", type=positive, help="plan as many keyed cuts as the build height needs")
    cut.add_argument("--bed-mm", nargs=2, type=positive, metavar=("X", "Y"), help="also fit pieces within this bed")
    cut.add_argument("--gap-mm", type=positive, default=5.0, help="reserve this export gap when fitting a bed")
    cut.add_argument("--offset-mm", type=finite, help="signed plane offset along unit normal in normalized mm")
    cut.add_argument("--anchor-mm", nargs=3, type=finite, metavar=("X", "Y", "Z"), help="peg centre, projected onto plane")
    cut.add_argument("--radius-mm", required=True, type=positive, help="scale of the asymmetric peg profile")
    cut.add_argument("--depth-mm", required=True, type=positive)
    cut.add_argument("--play-mm", required=True, type=positive, help="per-side socket offset, also used at peg tip")
    shell = sub.add_parser("hollow", help="offset an inner wall and connect it to outside through bores")
    shell.add_argument("bundle", type=Path)
    shell.add_argument("--piece")
    shell.add_argument("--out", required=True, type=Path)
    shell.add_argument("--wall-mm", required=True, type=positive)
    shell.add_argument("--grid-mm", required=True, type=positive, help="level-set resolution for cavity")
    drain = shell.add_mutually_exclusive_group(required=True)
    drain.add_argument("--drains", type=Path, help="JSON list of drain from_mm, to_mm, diameter_mm")
    drain.add_argument("--auto-drain-mm", type=positive, help="propose two separated bores from the base")
    turn = sub.add_parser("orient", help="measure candidate build orientations")
    turn.add_argument("bundle", type=Path)
    turn.add_argument("--out", required=True, type=Path)
    write = sub.add_parser("export", help="verify and export the printable plate, mesh files and proof sheet")
    write.add_argument("bundle", type=Path)
    write.add_argument("--out", required=True, type=Path)
    write.add_argument("--gap-mm", type=positive, default=5.0, help="gap between pieces; half also borders the plate")
    write.add_argument("--multiple-plates", action="store_true", help="start another plate when one fills")
    for stage in (turn, write):
        stage.add_argument("--bed-mm", nargs=2, type=positive, metavar=("X", "Y"), help="usable bed width and depth")
        stage.add_argument("--max-z-mm", type=positive, help="usable printer height")
    return main


def repair_report(meshes, settings):
    from workbench.printprep_geometry import creases, intersections, ray_features, shell_meshes, topology
    rows = {}
    indexed, owners = {}, {}
    for name, mesh in meshes.items():
        rows[name] = {**topology(mesh), **ray_features(mesh, settings["min_wall_mm"], settings["min_detail_mm"]),
                      "close_creases": creases(mesh, settings["min_detail_mm"])}
        for index, shell in enumerate(shell_meshes(mesh), 1):
            key = str(len(indexed))
            indexed[key] = shell
            owners[key] = {"part": name, "shell": index}
    contacts = intersections(indexed) if indexed else []
    connected = {key for row in contacts if row["parts"][0] != row["parts"][1] for key in row["parts"]}
    for row in contacts:
        row["shells"] = [owners[key] for key in row["parts"]]
        row["parts"] = [owner["part"] for owner in row["shells"]]
    return {"parts": rows, "intersections": contacts,
            "shells_without_detected_surface_contact": [owners[key] for key in indexed if key not in connected]
            if len(indexed) > 1 else [],
            "limits": ["Shell volume sign reports winding; nested negative shells may be cavity walls.",
                       "Crossings require mutual straddle. Surface overlaps include coplanar overlap and finite T junctions.",
                       "Contact candidates omit containment. Solidify confirms separate connected material bodies.",
                       "Wall and gap rays and close crease pairs are sampling screens. Review indicated regions and the slicer."]}


def execute(args):
    if args.step == "ranges":
        return RANGES
    from workbench.printprep_geometry import load_glb
    from workbench.printprep_ops import Job, hollow, solidify, split

    if args.step == "check":
        from workbench.printprep_geometry import intersections, ray_features

        meshes, scale = load_glb(args.glb, args.height_mm)
        warnings = intersections(meshes)
        walls = {}
        for name, mesh in meshes.items():
            row = ray_features(mesh, args.wall_mm, args.wall_mm)["walls"]
            if row["below_threshold_samples"]:
                walls[name] = row
        return {"units": "millimeter", "normalization": scale, "wall_threshold_mm": args.wall_mm,
                "intersections": warnings, "thin_walls": walls}
    if args.step in ("repair", "solidify"):
        settings = load_settings(args.settings)
        meshes, scale = load_glb(args.glb, args.height_mm)
        digest = hashlib.sha256()
        with args.glb.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        scale["source_glb_sha256"] = digest.hexdigest()
        if args.step == "repair":
            data = repair_report(meshes, settings)
            write_json(args.out, {"units": "millimeter", "settings": settings, "normalization": scale, **data})
            return {"report": str(args.out), "part_names": list(meshes)}
        groups = read_json(args.groups) if args.groups else None
        if groups is not None and (not isinstance(groups, dict) or any(
            not key.strip() or not isinstance(value, list) or any(not isinstance(p, str) for p in value)
            for key, value in groups.items()
        )):
            raise ValueError("groups must map distinct piece names to lists of source part names")
        job = solidify(meshes, scale, settings, groups=groups, patch_mm=args.patch_holes_mm,
                       distance_mm=args.distance_mm, name=args.glb.stem, repair_mm=args.repair_mm,
                       crossing_python=args.crossing_python)
    else:
        job = Job.load(args.bundle)
        if args.step == "split":
            if (args.normal is None) != (args.offset_mm is None):
                raise ValueError("provide --normal and --offset-mm together")
            if args.max_z_mm:
                if args.piece or args.anchor_mm:
                    raise ValueError("build-size planning selects pieces and anchors automatically")
                from workbench.printprep_fit import split_to_fit

                job = split_to_fit(job, max_z=args.max_z_mm, bed=args.bed_mm, gap=args.gap_mm,
                                   radius=args.radius_mm, depth=args.depth_mm, play=args.play_mm)
            else:
                if args.bed_mm:
                    raise ValueError("provide --max-z-mm to split to a build volume")
                job = split(job, piece=args.piece, mode="plane" if args.normal else "auto", joint=args.joint,
                            normal=args.normal, offset=args.offset_mm, radius=args.radius_mm,
                            depth=args.depth_mm, play=args.play_mm, anchor=args.anchor_mm)
        elif args.step == "hollow":
            drains = read_json(args.drains) if args.drains else None
            if args.drains and (not isinstance(drains, list) or any(not isinstance(row, dict) for row in drains)):
                raise ValueError("drains must be a JSON list of bore descriptions")
            job = hollow(job, piece=args.piece, wall=args.wall_mm, step=args.grid_mm,
                         drains=drains, diameter=args.auto_drain_mm)
        else:
            from workbench.printprep_export import export, orientations
            if args.step == "orient":
                data = orientations(job, args.bed_mm, args.max_z_mm)
                write_json(args.out, {"units": "millimeter", "settings": job.settings, "pieces": data})
                return {"report": str(args.out), "pieces": list(job.pieces)}
            checks = export(job, args.out, args.gap_mm, args.bed_mm, args.max_z_mm, args.multiple_plates)
            return {"folder": str(args.out), "pieces": list(job.pieces), "status": checks["status"]}
    job.save(args.out)
    result = {"bundle": str(args.out), "pieces": list(job.pieces),
              "joints": job.joints, "hollows": job.hollows}
    if args.step == "solidify":
        result["crossing_repairs"] = {
            name: [{"shell": row["shell"], "operation": row["operation"], "surface_bound_mm": row["surface_bound_mm"]}
                   for row in part["crossing_repairs"]]
            for name, part in job.history["repairs"].items() if part["crossing_repairs"]
        }
    return result


def main():
    args = parser().parse_args()
    try:
        if getattr(args, "out", None) and any(
            Path(path).resolve() == args.out.resolve()
            for key in ("bundle", "glb", "settings", "groups", "drains")
            if (path := getattr(args, key, None))
        ):
            raise ValueError("choose an output path separate from the input files")
        result = execute(args)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, ImportError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps({"ok": True, **result}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
