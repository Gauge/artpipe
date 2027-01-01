"""CLI contracts for the 3D workbench. This module imports no numerical packages."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import json
import math
import re
import shlex
import subprocess
import sys

from paths import code_root, find_command, runtime_home, runtime_path
import printprep_runtime

WORKBENCH = Path(__file__).parent / "workbench"
GUIDE = "docs/artpipe/3D-JOBS.md"
GUIDES = {
    "photosheet": "3D-FROM-PICTURE", "build3d": "3D-FROM-PICTURE", "finish3d": "FITVIEWS",
    "check3d": "WORKBENCH-CHECKS", "partedit": "PART-EDIT", "verify3d": "VERIFY-3D-EDIT",
    "separate3d": "PARTS-3D", "complete3d": "PARTS-3D", "joints3d": "3D-JOINTS",
    "scenepeel": "3D-SCENE-PEEL", "printprep": "PRINT-PREP", "measure3d": "MEASURE",
    "delivery3d": "3D-DELIVERY",
}
GEOMETRY = "numpy scipy trimesh PIL"
VISION = GEOMETRY + " cv2 skimage"
FIT_RENDERER = {"mitsuba": "mitsuba==3.10.0", "drjit": "drjit==1.6.0",
                "nanobind_backend": "nanobind-backend==1.0.0"}
RELIEF_TEXT_PACKAGE = "matplotlib"


def relief_text_install_command(home=runtime_home):
    """Install vector text support in the interpreter running the workbench."""
    pin = next(line for line in (code_root / "comfyui.requirements.txt").read_text(encoding="utf-8").splitlines()
               if line.startswith(RELIEF_TEXT_PACKAGE + "=="))
    args = ["uv", "--cache-dir", str(home / "data/artpipe/cache/uv"), "pip", "install",
            "--python", sys.executable, "--only-binary=:all:", pin]
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)


def relief_features(document):
    return document.get("features", [document])


def relief_kind(feature):
    return feature.get("kind", "ornament").lower()


def relief_packages(step, resolve):
    if step["kind"] != "partedit" or mode(step) != "relief":
        return []
    spec = field_values(step).get("spec")
    if not isinstance(spec, str) or not (path := resolve(spec)):
        return []
    try:
        document = read_json(path)
    except (OSError, ValueError):
        return []  # Input diagnostics own unreadable or invalid JSON.
    features = relief_features(document) if isinstance(document, dict) else None
    if isinstance(features, list) and any(isinstance(feature, dict) and isinstance(feature.get("kind", ""), str)
                                          and relief_kind(feature) == "text" for feature in features):
        return [RELIEF_TEXT_PACKAGE]
    return []


def fit_install_command(*, torch_backend=None, workbench_job=False):
    """Install optional fit packages into the Python that runs the Workbench."""
    args = [find_command("uv") or "uv", "--cache-dir", str(runtime_path("packages/fitviews/cache")),
            "pip", "install", "--python", sys.executable, "--only-binary=:all:"]
    if torch_backend is None:
        library = runtime_path("packages/fitviews/lib")
        if str(library) in sys.path or (workbench_job and library.is_dir()):
            # Mitsuba and Dr.Jit native libraries must be installed beside each other.
            args.extend(["--target", str(library), "--reinstall"])
        args.extend(FIT_RENDERER.values())
    else:
        index = "cpu" if torch_backend == "llvm" else "cu128"
        args.extend(["--index", f"https://download.pytorch.org/whl/{index}", "torch==2.11.0"])
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)


def search(request):
    """Choose one first operation for an explicit 3D request."""
    if not isinstance(request, str):
        return None
    text = " ".join(re.findall(r"[a-z0-9]+", request.casefold()[:256]))
    model = bool(re.search(r"\b(?:3d|model|mesh|glb)\b", text))
    photo = bool(re.search(r"\b(?:photos?|photographs?|pictures?)\b", text))
    flat = photo or bool(re.search(r"\b(?:2d|images?|drawings?)\b", text))
    surface = not flat and bool(re.search(r"\bsurface\b", text) and re.search(r"\b(?:part|joint)\b", text))
    if (model or surface) and re.search(r"\b(?:fill|complete|restore)\b.*\b(?:hidden|unseen|underneath|holes?)\b", text):
        return "complete3d", {}
    if re.search(r"\bfrom\b", text) and not re.search(r"\b(?:remove|replace|split|separate)\b", text):
        if (model and re.search(r"\b(?:photos|photographs|pictures)\b", text)
                or photo and re.search(r"\bregistered sheet\b", text)):
            return "photosheet", {}
        if model and re.search(r"\b(?:sheet|form)\b", text):
            field = "form" if "form" in text else "sheet"
            return "build3d", {field: "$" + field}
    if re.search(r"\b(?:remove|take)\b.*\bpart\b", text) and (model or not flat and text.endswith(" off")):
        return "partedit", {}
    if model and re.search(r"\b(?:change|replace|set)\b.*\b(?:material|finish)\b.*\bpart\b", text):
        return "partedit", {"mode": "material", "part": "<part name>", "spec": "$material"}
    if model and re.search(r"\b(?:print|printing|printable)\b", text):
        return "printprep", {}
    if (model or not flat) and re.search(r"\b(?:peel|separate|split)\b.*\b(?:scene|objects)\b", text):
        return "scenepeel", {}
    if model and re.search(r"\b(?:join|combine)\b.*\b(?:parts|nodes)\b", text):
        return "joints3d", {}
    skin = not flat and re.search(r"\b(?:single skin|one skin)\b", text)
    if ((model or skin) and re.search(r"\b(?:split|separate|divide)\b.*\b(?:named parts|single skin|one skin)\b", text)):
        return "separate3d", {}
    if model and re.search(r"\b(?:split|separate)\b", text):
        return "partedit", {"mode": "split"}
    if model and re.search(r"\b(?:verify|preserve)\b.*\b(?:edit|parts?)\b", text):
        return "verify3d", {}
    if model and re.search(r"\b(?:check|compare)\b.*\b(?:outline|photos?|views?|sheet)\b", text):
        return "check3d", {}
    if model and re.search(r"\b(?:bake|finish(?:ed)?|retexture)\b", text):
        return "finish3d", {"mode": "project", "model": "$model", "views": "$views"} if photo else {}
    return None


def route_example(request, kind, example):
    if not (matched := search(request)) or matched[0] != kind or not matched[1]:
        return example
    patch = matched[1]
    if kind == "partedit":
        return {"kind": kind, "id": example["id"], "seed": example["seed"],
                "model": example["model"], **patch}
    if kind == "finish3d":
        return {"kind": kind, "id": example["id"], "seed": example["seed"], **patch}
    return {**{key: value for key, value in example.items() if key != "sheet"}, **patch}


def brief(kind):
    return {
        "photosheet": {"use": "Keep camera and zoom fixed. Fill defaults to 0.", "then": "build3d with sheet"},
        "build3d": {"use": "sheet proposes. form builds."},
        "partedit": {"use": "Split defaults to loose pieces. For a plane, use by=cut with spec."},
        "separate3d": {"use": "Review the numbered patches before cutting."},
        "complete3d": {"use": "Review open rims before filling. without names parts to remove."},
    }.get(kind, {})


@dataclass(frozen=True)
class Verdict:
    """Native completion evidence. A review finding may also set ok=false or exit nonzero."""
    field: str = "ok"
    statuses: tuple = ()
    codes: tuple = (0,)
    finding: str = ""

    def completed(self, record, code):
        if code not in self.codes or record.get("error") or record.get("done") is False:
            return False
        if "ok" in record and record["ok"] is not True and not (self.finding and record.get(self.finding)):
            return False
        if self.statuses and record.get("status") not in self.statuses:
            return False
        return not self.field or record.get(self.field) is not None


CHECK = Verdict("status", ("pass", "fail", "not checked"), (0, 1, 2))
EDIT = Verdict("status", ("ok", "review"), (0, 2))
VERIFIED = Verdict("status", ("pass",))


def build_files(order):
    if order.get("parts"):
        return ["data/part.glb"]
    files = ["data/high.glb", "data/low.glb", "data/parts.jpg", "data/report.json"]
    if order.get("to", "shape") != "shape":
        files.append("data/model.glb")
    if order.get("to") == "compare":
        files.append("data/differences/differences.json")
    return files


def script_files(order, record, dest):
    # The closed runner caps its list of new files and excludes its log and staged script.
    staged = {Path(order.get("script", "")).name, "log.txt"}
    names = {Path(row["file"]).as_posix() for row in record["files"]}
    if extra := record.get("more_files"):
        data = dest / "data"
        found = {path.relative_to(data).as_posix() for path in data.rglob("*") if path.is_file()}
        if len(found - staged - names) != extra:
            raise ValueError("The script folder does not contain every reported file")
        names.update(found)
    files = sorted(names - staged - {"order.json"})
    files = [name for name in files if not name.endswith(".log")]
    if not files:
        raise ValueError("The script reported no products. Write the requested files in the job folder")
    return ["data/" + name for name in files]


def view_files(dest, index):
    rows = read_json(dest / "data" / index)["views"]
    files = [(Path("data") / Path(index).parent / row["image"]).as_posix() for row in rows]
    if not files or len(set(files)) != len(files) or any(not path.endswith(".png") for path in files):
        raise ValueError(f"{index} needs a distinct image for each view")
    return files


def sheet_files(order, record, dest):
    yield from view_files(dest, "cameras.json")
    yield from view_files(dest, "sheet_views.json")
    if order.get("spec"):
        for variant in read_json(Path(order["spec"])).get("off", {}):
            yield f"data/{variant}/sheet.png"
            yield f"data/{variant}/sheet_views.json"
            yield from view_files(dest, f"{variant}/sheet_views.json")


def render_files(order, record, dest):
    files = view_files(dest, "views.json")
    if len(files) != record["views"]:
        raise ValueError("views.json does not list every rendered view")
    if order.get("views"):
        cameras = read_json(Path(order["views"]))["views"]
        if len(cameras) != len(files):
            raise ValueError("The render did not cover every requested camera")
        if any("image" in camera for camera in cameras):
            files.append("data/compare.png")
        if any("image" not in camera for camera in cameras):
            files.append("data/contact.png")
    else:
        files.append("data/contact.png")
    return files


def finish_maps(order, record, dest):
    if order.get("mesh_only") or not read_json(dest / "data/finish.json").get("bake", True):
        return []
    return ["data/color.png", "data/normal.png", "data/orm.png"]


def level_files(order, record, dest):
    levels = record["levels"]
    requested = order.get("triangles")
    count = len(requested) if isinstance(requested, list) else 1
    if not count or len(levels) != count or len(set(levels)) != count:
        raise ValueError("The delivery did not produce every requested level")
    if any(Path(path).suffix != ".glb" for path in levels):
        raise ValueError("The delivery needs a GLB for each level")
    return ["data/" + Path(path).relative_to(dest / "data").as_posix() for path in levels]


def print_files(order, record, dest):
    report = read_json(dest / "data/print.json")
    if not report["plates"] or not report["pieces"]:
        raise ValueError("The print report lists no plates or pieces")
    return ["data/" + name for name in report["plates"]] + [
        "data/" + row["stl"] for row in report["pieces"].values()]


def piece_files(order, record, dest):
    # The original proposal carries the node selection into the local cut order.
    if read_json(dest / "data/order.json").get("nodes") is None:
        yield "data/parts.png"
    if not order.get("pieces"):
        return
    if not record.get("pieces") or len(record["pieces"]) != len(record["parts"]):
        raise ValueError("The split did not produce every requested piece")
    for name in record["pieces"]:
        yield "data/" + name


def scene_files(order, record, dest):
    return ["data/" + row["file"] for row in read_json(dest / "data/recipe.json")["assets"]]


@dataclass(frozen=True)
class Mode:
    script: str
    required: str = ""
    optional: str = ""
    args: str = ""
    flags: str = ""
    outputs: str = ""
    packages: str = GEOMETRY
    tools: str = ""
    next: str = "Read the evidence."
    verdict: Verdict = Verdict()
    require: Callable | None = None
    dynamic: Callable | None = None


# Args are positionals. A colon in a flag maps an order field to the tool's spelling.
# Each output is path:type. A leading ? marks a conditional companion. Directories
# group files for delivery. Their contents, not the directory itself, prove completion.
MODES = {
    "photosheet": {
        "sheet": Mode("photosheet", optional="photos spec cutouts longest known fill px threads",
                      outputs="data:directory data/sheet_views.json:json data/cameras.json:json data/sheet.png:image "
                              "data/check.png:image data/report.json:json ?data/start/job.json:json",
                      packages=VISION, next="Check alignment before giving the sheet to build3d.",
                      require=lambda order: ["data/start/job.json"] if order.get("photos") else [],
                      dynamic=sheet_files),
    },
    "build3d": {
        "propose": Mode("form_propose", "sheet", "questions answers", "sheet", outputs="form.json:json "
                        "form.questions.json:json ?form.questions.jpg:image", packages=VISION, tools="manifold",
                        next="Review parts and answer questions before building."),
        "build": Mode("form_build", "form", "sheet to parts", "form", "sheet to parts:only",
                      "data:directory ?data/high.glb:glb ?data/low.glb:glb ?data/part.glb:glb ?data/model.glb:glb "
                      "?data/look.jpg:image ?data/parts.jpg:image ?data/report.json:json "
                      "?data/differences/differences.json:json", VISION, "manifold",
                      "Inspect the model and fix the form at the reported part, view or field.", require=build_files),
        "fit": Mode("form_fit", "form", "sheet rounds part hold", "form", "sheet rounds part:only hold", "form.json:json",
                    VISION, "manifold", "Review the fit and build from the fitted form.", verdict=Verdict("form")),
        "script": Mode("closed", "script engine", "inputs", "engine script", "inputs", "data:directory",
                       packages="", next="Inspect the script outputs and its log.", dynamic=script_files),
        "carved": Mode("carved", "sheet", "evidence", "sheet", "evidence",
                       "data:directory data/mesh.obj:obj data/report.json:json", VISION),
        "refine": Mode("carved_refine", "sheet seed_mesh", "evidence restore_outline holdout", "sheet",
                       "seed_mesh:seed evidence restore_outline holdout",
                       "data:directory data/mesh.obj:obj data/report.json:json", VISION),
        "track": Mode("carved_track", "sheet views", "evidence outward spacing_mm", "sheet", "evidence views outward spacing_mm",
                      "tracks.json:json", VISION),
    },
    "finish3d": {
        "bake": Mode("finish", "settings low high", "size samples mesh_only", "settings",
                     "low high size samples mesh_only", "data:directory data/model.glb:glb data/mesh.json:json",
                     GEOMETRY, "blender workarea", "Inspect the baked model and its material maps.", dynamic=finish_maps),
        "photos": Mode("frompicture", "model views", "look rounds despite_misfit", "model views", "look rounds despite_misfit",
                       "data:directory data/model.glb:glb data/views.json:json", VISION, "blender workarea",
                       "Inspect the fitted views and any continued colour."),
        "project": Mode("fromviews", "model views", "size max_shift max_local no_delight registered_diffuse repair_jumps",
                        "model views", "size max_shift max_local no_delight registered_diffuse repair_jumps",
                        "data:directory data/model.glb:glb", VISION,
                        next="Review projected colour and unseen areas."),
        "lights": Mode("fitviews", "model views", "fit_px eval_px map_px detail_px epochs spp eval_spp qualification all_views",
                       "model views", "fit_px eval_px map_px detail_px epochs spp eval_spp qualification all_views",
                       "data:directory data/model.glb:glb data/report.json:json", VISION, "fitviews",
                       next="Review the reserved-camera evidence and the fitted maps.", verdict=Verdict("delivered")),
        "direction": Mode("fitviews_directions", "model views spec", "calibrate_highlights",
                          "model views", "spec:proof calibrate_highlights",
                          "data:directory data/model.glb:glb data/report.json:json", VISION,
                          "blender workarea", verdict=Verdict("edited_texels")),
        "render": Mode("photograph", "model", "views light size samples extra", "model !data", "views light size samples extra",
                       "data:directory data/views.json:json", GEOMETRY, "blender workarea", dynamic=render_files),
    },
    "check3d": {
        "outline": Mode("outline_check", "model views", "limit section_limit parts", "model views",
                        "limit section_limit parts", packages=VISION, next="Inspect the reported view or section and fix the outline.",
                        verdict=CHECK),
        "fit": Mode("fit_check", "model views", "cameras most least", "model views",
                    "cameras most least", "fit.png:directory", VISION, next="Fix the shape or camera at the reported place.",
                    verdict=CHECK, dynamic=lambda order, record, dest: [
                        "fit.png/" + row["view"] + ".png" for row in record.get("views", [])]),
        "thin": Mode("thin_check", "model", "sharp share", "model", "sharp share",
                     next="Repair the sliver or explicitly mark an intended sharp part.", verdict=CHECK),
        "repeat": Mode("repeat_check", "model", "names", "model", "names:parts", "data:directory", VISION,
                       next="Review the repeated material on the reported part.", verdict=CHECK,
                       dynamic=lambda order, record, dest: ["data/" + part + ".png" for part in record.get("parts", {})]),
        "motion": Mode("match", "model views", "parts motion", "model views", "parts motion", packages=VISION,
                       next="Set a requirement before accepting the measured motion."),
        "apart": Mode("apart_check", "model spec", "tolerance_mm pose", "model spec", "tolerance_mm pose", "?pose.glb:glb",
                     next="Review the named moving and fixed parts and adjust the clearance or path.", verdict=CHECK,
                     require=lambda order: ["pose.glb"] if order.get("pose") else []),
        "finish": Mode("finish_check", "model views", "size colour_limit", "model views", "size colour_limit",
                      packages=VISION, next="Inspect the reported view and its material or lighting.", verdict=CHECK),
        "detail": Mode("detail_check", "model views spec", args="model views spec", packages=VISION,
                      next="Inspect the named witness; correct relief or supply a registered mark.", verdict=CHECK),
        "agreement": Mode("agree", "views", args="views", packages=VISION,
                          next="Correct the registered masks, cameras or conflicting measurements."),
        "contact": Mode("touch", "model", "root gap", "model", "root gap",
                        next="Review the disconnected part and its nearest expected support.", verdict=Verdict(finding="free")),
        "difference": Mode("difference", "model views", "top names", "model views", "top names:view",
                           "data:directory data/differences.json:json ?data/overview.jpg:image", VISION,
                           next="Inspect the ranked differences and choose which to correct."),
        "preview": Mode("sides", "model", "views near close crop dressed registered grey_reference turn px",
                        "model !preview.png", "views near close crop dressed registered grey_reference turn px",
                        "preview.png:image", VISION),
    },
    "partedit": {
        "remove": Mode("part_edit", "model part", "spec apart", "model !model.glb", "part spec apart", "model.glb:glb",
                       next="Inspect the exposed surface and use verify3d to check preserved parts.", verdict=EDIT),
        "add": Mode("part_edit", "model donor", "part spec apart donor_part parent joint at axis scale",
                    "model donor !model.glb", "part spec apart donor_part parent joint at axis scale", "model.glb:glb", verdict=EDIT),
        "replace": Mode("part_edit", "model donor part", "spec apart donor_part parent joint at axis scale fit_bounds",
                        "model donor !model.glb", "part spec apart donor_part parent joint at axis scale fit_bounds", "model.glb:glb", verdict=EDIT),
        "material": Mode("part_edit", "model part spec", args="model !model.glb", flags="part spec",
                         outputs="model.glb:glb", verdict=EDIT),
        "split": Mode("part_edit", "model", "part by spec apart seam angle planar_mm",
                      "model !model.glb", "part by spec apart seam angle planar_mm", "model.glb:glb",
                      next="Inspect the new pieces and cut surfaces, then verify retained geometry.", verdict=EDIT),
        "suggest": Mode("part_edit", "model", "part by angle planar_mm", "model", "part by angle planar_mm",
                        next="Choose a seam for partedit split or provide a cut.", verdict=Verdict("status", ("proposed",))),
        "relief": Mode("relief", "model spec", "views detail step_mm", "model spec", "views detail step_mm",
                       "data:directory data/master.glb:glb data/light.glb:glb data/report.json:json", VISION),
        "carved_relief": Mode("carved_relief", "views model spec", "evidence", "views model spec", "evidence",
                              "data:directory data/mesh.glb:glb data/relief.json:json", VISION),
    },
    "verify3d": {
        "verify": Mode("verify_edit", "before after parts", "regions position_tolerance_mm",
                       next="Inspect the reported triangle or region and correct the edit or mapping.", verdict=CHECK),
        "proof": Mode("verify_edit", "spec", next="Inspect the reported triangle or region and correct the edit or mapping.", verdict=CHECK),
    },
    "separate3d": {
        "propose": Mode("separate", "model", "parts rest nodes views closer loose",
                        outputs="data:directory data/proposal.json:json data/proposal.png:image data/views.json:json ?data/proposal.npz:npz",
                        packages=VISION,
                        next="Resolve patch names before cutting from data.", require=lambda order: ["data/proposal.npz"] if order.get("parts") else []),
        "cut": Mode("separate", "proposal", "changes answers unsure pieces",
                    outputs="data:directory data/parts.glb:glb ?data/parts.png:image data/parts.json:json "
                            "data/source_triangles.npz:npz data/inferred_triangles.npz:npz data/verify.json:json",
                    next="Verify the split with data/verify.", dynamic=piece_files),
    },
    "complete3d": {
        "propose": Mode("complete", "model", "without parts holes cut_out widen_mm repaint",
                        outputs="data:directory data/holes.json:json ?data/holes.png:image", packages=VISION,
                        next="Inspect the rims before choosing which to fill."),
        "fill": Mode("complete", "model", "without parts holes cut_out widen_mm repaint colour words pictures",
                     outputs="data:directory data/complete.glb:glb data/complete.png:image data/complete.json:json "
                             "?data/colours.png:image data/verify.json:json", packages=VISION,
                     next="Use data/verify to check what the fill preserved.", verdict=Verdict(codes=(0, 1), finding="crossings")),
    },
    "joints3d": {
        "join": Mode("joints", "model parts name", outputs="data:directory data/joined.glb:glb data/original.glb:glb data/bundle.json:json",
                     next="Check the rest pose and retain the bundle for recovery.", verdict=VERIFIED),
        "restore": Mode("joints", "bundle", outputs="data:directory data/restored.glb:glb", verdict=VERIFIED),
        "recover": Mode("joints", "model bundle", outputs="data:directory data/recovered.glb:glb", verdict=VERIFIED),
        "separate": Mode("joints", "model moving joint", outputs="data:directory data/assembly.glb:glb "
                         "data/fixed.glb:glb data/moving.glb:glb data/joint.json:json",
                         next="Provide a frame or supported witness, or review the separated groups.", verdict=VERIFIED),
    },
    "scenepeel": {
        "peel": Mode("scene_peel", "model cameras", "objects marks", outputs="data:directory data/recipe.json:json data/rebuilt.glb:glb",
                     next="Review object ownership and the per-camera exposure evidence.", verdict=Verdict("rebuilt", CHECK.statuses, CHECK.codes), dynamic=scene_files),
        "rebuild": Mode("scene_peel", "recipe", outputs="rebuilt.glb:glb", verdict=VERIFIED),
    },
    "printprep": {
        "check": Mode("printprep", "model wall_mm", "height_mm", "model", "wall_mm height_mm",
                      next="Inspect the thin wall or contact and correct the model."),
        "repair": Mode("printprep", "model height_mm settings", args="model", flags="height_mm settings",
                       outputs="print.json:json", next="Review the reported feature risks before solidifying."),
        "solidify": Mode("printprep", "model height_mm settings distance_mm", "repair_mm patch_holes_mm groups crossing_python",
                         "model", "height_mm settings distance_mm repair_mm patch_holes_mm groups crossing_python", "bundle.npz:npz"),
        "split": Mode("printprep", "bundle radius_mm depth_mm play_mm",
                      "piece joint normal offset_mm anchor_mm max_z_mm bed_mm gap_mm", "bundle",
                      "radius_mm depth_mm play_mm piece joint normal offset_mm anchor_mm max_z_mm bed_mm gap_mm", "bundle.npz:npz"),
        "hollow": Mode("printprep", "bundle wall_mm grid_mm", "piece drains auto_drain_mm", "bundle",
                       "wall_mm grid_mm piece drains auto_drain_mm", "bundle.npz:npz"),
        "orient": Mode("printprep", "bundle", "bed_mm max_z_mm", "bundle", "bed_mm max_z_mm", "print.json:json"),
        "export": Mode("printprep", "bundle", "bed_mm max_z_mm gap_mm multiple_plates", "bundle",
                       "bed_mm max_z_mm gap_mm multiple_plates", "data:directory data/print.json:json "
                       "?data/plate.3mf:three_mf data/pieces.png:image", dynamic=print_files),
        "ranges": Mode("printprep", packages="", next="Choose printer settings and inspect the intended print size."),
    },
    "measure3d": {
        "picture": Mode("measure", "picture", "cutout marks lens", "picture", "cutout marks lens",
                        "data:directory data/measured.json:json data/marked.png:image", VISION, verdict=Verdict("schema")),
        "intake": Mode("measurement_intake", "spec", args="spec", outputs="measure.json:json", verdict=Verdict("")),
        "solve": Mode("sight", "spec", args="spec", outputs="data:directory data/views.json:json data/solved.json:json data/marks.png:image", packages=VISION),
        "join": Mode("sight", "views more_views", args="views more_views", outputs="views.json:json", packages=VISION),
        "meet": Mode("sight", "views points", args="views points", packages=VISION),
        "lift": Mode("sight", "views points", "model view plane part", "views points", "model view plane part", packages=VISION),
        "profile": Mode("sight", "views axis", "view step oval", "views", "view axis step oval", packages=VISION),
        "zoom": Mode("sight", "picture crop", "times", "picture crop", "times", "zoom.png:image", VISION),
        "placement": Mode("place", "views spec", args="views spec", packages=VISION),
    },
    "delivery3d": {
        "reduce": Mode("delivery", "model triangles", "keep sharp pivot", "model", "triangles keep sharp pivot",
                       "data:directory data/report.json:json", GEOMETRY, "blender workarea", dynamic=level_files),
        "pack": Mode("delivery", "model", "texture_size padding chart packing", "model", "texture_size padding chart packing",
                     "data:directory data/report.json:json data/uv.json:json", GEOMETRY, "blender workarea", dynamic=level_files),
        "bake": Mode("delivery", "model low", "settings packed appearance texture_size padding chart packing samples cage",
                     "model", "low settings packed appearance texture_size padding chart packing samples cage",
                     "data:directory data/report.json:json data/bake.json:json", GEOMETRY, "blender workarea", dynamic=level_files),
        "lod": Mode("delivery", "model triangles distances", "keep sharp pivot settings texture_size padding chart packing geometry_only focus apart",
                    "model", "triangles distances keep sharp pivot settings texture_size padding chart packing geometry_only focus apart",
                    "data:directory data/report.json:json", GEOMETRY + " cv2", "blender workarea", dynamic=level_files),
        "qualify": Mode("delivery", "model levels distances", "settings focus apart", "model", "levels:level distances settings focus apart",
                        "data:directory data/report.json:json", GEOMETRY + " cv2", "blender workarea"),
    },
}

THREADED = {"apart_check", "closed", "delivery", "difference", "finish", "finish_check", "fitviews", "form_build",
            "frompicture", "part_edit", "photograph", "photosheet"}
REPEATED = {"answer", "keep", "part", "only", "seam", "view", "close", "holdout", "hold"}
TOP = {"kind", "id", "seed", "mode", "options", "integrity", "health"}
OUTPUT = {"answer.json": {"type": "json", "deliver": True}, "evidence.json": {"type": "json", "deliver": True}}
PROPOSAL_FILES = ("order.json", "proposal.json", "proposal.npz")


def mode(step):
    name = step.get("mode")
    if name is None and step["kind"] == "build3d" and "form" in step:
        name = "build"
    if name is None and step["kind"] == "verify3d" and "spec" in step:
        name = "proof"
    return name or next(iter(MODES[step["kind"]]))


def rule(step):
    return MODES[step["kind"]][mode(step)]


def field_values(step):
    return {**{key: value for key, value in step.items() if key not in TOP}, **step.get("options", {})}


def description(kind):
    return {name: item.required + (" / optional " + item.optional if item.optional else "")
            for name, item in MODES[kind].items()}


def short_description(kind, spec):
    information = {"brief": {"goal": kind, **spec["example"]}}
    if kind == "photosheet":
        information["inputs"] = "photos[] or spec; optional cutouts[], longest or known, fill, px, threads"
    else:
        information["modes"] = {name: item.required for name, item in MODES[kind].items()}
    if kind in {"separate3d", "complete3d"}:
        information["default_mode"] = "propose"
    if hint := brief(kind).get("use"):
        information["use"] = hint
    return information


workbench = True


def accept_directory(role, path):
    return role in {"bundle", "inputs", "proposal"} and path.is_dir()


def completion_inputs(step):
    for value in step.get("holes", {}).values():
        if isinstance(value, dict) and "file" in value:
            yield value, "file", "model"
    pictures = step.get("pictures", {})
    for number in pictures:
        yield pictures, number, "model"


def completion_input_types(step, field, role):
    return {"image"} if role == "model" and field not in {"model", "file"} else None


def accept_file(role, path):
    if role in {"script", "crossing_python", "seed_mesh", "bundle"}:
        suffixes = {"script": {".py"}, "seed_mesh": {".obj"}, "bundle": {".npz"}}
        if role in suffixes and path.suffix.lower() not in suffixes[role]:
            raise ValueError(f"{role} needs {', '.join(sorted(suffixes[role]))}")
        return path.is_file()
    return False


def validate(step):
    import registry

    name = mode(step)
    item = rule(step)
    allowed = (item.required + " " + item.optional).split()
    values = field_values(step)
    if missing := [key for key in item.required.split() if key not in values]:
        raise ValueError(f"{name} needs {', '.join(missing)}")
    if unknown := sorted(values.keys() - set(allowed)):
        raise ValueError(f"{name} does not use {', '.join(unknown)}")
    inputs = registry.PLUGINS[step["kind"]]["inputs"]
    for key, value in step.get("options", {}).items():
        if key in step or key in TOP or key in inputs:
            raise ValueError(f"Move {key} out of options or supply it only once")
        validate_option(key, value)
    if step["kind"] == "photosheet":
        if ("photos" in values) == ("spec" in values):
            raise ValueError("Supply photos or spec")
        if "photos" in values and len(values["photos"]) < 2:
            raise ValueError("Supply at least two photos of the same object")
        if "spec" in values and (values.keys() & {"longest", "known", "cutouts"}):
            raise ValueError("Put longest, known or cutouts in the photo spec")
        one_of(values, "longest", "known")
        if "cutouts" in values and len(values["cutouts"]) != len(values["photos"]):
            raise ValueError("Supply one cutout per photo in the same order")
    if step["kind"] == "partedit" and name in {"split", "suggest"}:
        by = values.get("by", "loose" if name == "split" else "material")
        if by not in ({"loose", "cut", "sharp", "material"} if name == "split" else {"sharp", "material"}):
            raise ValueError(f"Choose a supported by method for {name}")
        if name == "split" and by == "cut" and "spec" not in values:
            raise ValueError("A cut needs a spec with its plane or cutter")
        if name == "split" and by in {"sharp", "material"} and "seam" not in values:
            raise ValueError("Choose a seam from partedit suggest and give its number in options.seam")
    if step["kind"] == "scenepeel" and name == "peel":
        one_of(values, "objects", "marks", required=True)
    if step["kind"] == "printprep":
        if "bed_mm" in values:
            size = values["bed_mm"]
            if not isinstance(size, list) or len(size) != 2 or any(
                    type(side) not in (float, int) or not math.isfinite(side) or side <= 0 for side in size):
                raise ValueError("bed_mm needs two positive dimensions in millimetres")
        if name == "hollow":
            one_of(values, "drains", "auto_drain_mm", required=True)
        if name == "split":
            one_of(values, "joint", "normal", "max_z_mm")
            if ("normal" in values) != ("offset_mm" in values):
                raise ValueError("Give options.normal and options.offset_mm together")
            if "bed_mm" in values and "max_z_mm" not in values:
                raise ValueError("A bed size for split needs max_z_mm")
    if step["kind"] == "delivery3d" and name in {"reduce", "lod"}:
        budget = values["triangles"]
        if name == "reduce" and type(budget) is not int:
            raise ValueError("reduce needs one integer triangles budget")
        if name == "lod" and isinstance(budget, list) and (
                any(type(x) is not int or x <= 0 for x in budget)
                or any(a <= b for a, b in zip(budget, budget[1:]))):
            raise ValueError("lod needs positive, decreasing triangles budgets")
    if step["kind"] == "build3d" and name == "propose" and ("questions" in values) != ("answers" in values):
        raise ValueError("Supply questions and answers together to revise a proposed form")
    if step["kind"] == "check3d" and name == "preview" and values.get("registered") and "views" not in values:
        raise ValueError("A registered preview needs views")
    if step["kind"] == "measure3d" and name == "lift":
        one_of(values, "model", "plane", required=True)
    if step["kind"] == "complete3d" and values.get("widen_mm") and not values.get("without"):
        raise ValueError("Supply without when widening a removal")


def one_of(values, *names, required=False):
    count = sum(name in values for name in names)
    if count > 1 or required and not count:
        raise ValueError(f"Supply {'one of' if required else 'at most one of'} {', '.join(names)}")


def validate_option(key, value):
    if key in {"marks", "answers"} and isinstance(value, dict):
        return
    items = value if isinstance(value, list) else [value]
    if not items or any(type(x) not in (float, int, str, bool) or
                        isinstance(x, str) and not x.strip() or
                        type(x) in (float, int) and not math.isfinite(x) for x in items):
        raise ValueError(f"Invalid options.{key}")
    switches = {"despite_misfit", "mesh_only", "no_delight", "registered_diffuse", "repair_jumps", "all_views", "calibrate_highlights",
                "restore_outline", "registered", "dressed", "grey_reference", "multiple_plates", "geometry_only",
                "fit_bounds", "pose"}
    if (key in switches) != (type(value) is bool):
        raise ValueError(f"options.{key} needs {'true or false' if key in switches else 'a value other than a boolean'}")
    counts = {"axis": 2, "at": 3, "normal": 3, "anchor_mm": 3, "outward": 3, "bed_mm": 2, "crop": 4, "plane": 2}
    if key in counts and (not isinstance(value, list) or len(value) != counts[key]):
        # The part editor takes a numeric axis; sight takes two points.
        if key != "axis" or not isinstance(value, list) or len(value) != 3:
            raise ValueError(f"options.{key} needs {counts[key]} items")


def outputs(step):
    # Files below a published directory are named separately but bundled once.
    item = rule(step)
    required = item.require(field_values(step)) if item.require else ()
    files = {}
    for entry in item.outputs.split():
        path, medium = entry.removeprefix("?").split(":")
        optional = medium == "directory" or (entry.startswith("?") and path not in required)
        files[path] = {"type": medium, "deliver": not path.startswith("data/"), "optional": optional}
    files.update({name: {"type": "text", "deliver": False, "optional": True}
                  for name in ("workbench.log", "workbench.stderr.log")})
    if item.script in {"verify_edit", "joints", "scene_peel"} and mode(step) != "proof":
        files["order.json"] = {"type": "json", "deliver": False, "optional": True}
    return files


def tools_for(step):
    tools = set(rule(step).tools.split())
    values = field_values(step)
    if mode(step) == "script":
        tools.update((values.get("engine", "cad"), "workarea"))
    if step["kind"] == "build3d" and mode(step) == "build" and values.get("to", "shape") != "shape":
        tools.update(("blender", "workarea"))
    if step["kind"] == "partedit" and mode(step) == "split" and values.get("by", "loose") != "loose":
        tools.add("manifold")
    return tools


def packages_for(step):
    packages = rule(step).packages.split()
    if printprep_runtime.needs_geometry(step):
        return list(printprep_runtime.IMPORTS)
    if "fitviews" in tools_for(step) and not runtime_path("packages/fitviews/lib/mitsuba").is_dir():
        packages += ["mitsuba"]
    return packages


def needs(step):
    tools = tools_for(step)
    commands = ["bwrap"] if "workarea" in tools and sys.platform.startswith("linux") else []
    if "manifold" in tools:
        from capabilities.fracture import plan

        commands += plan.needs({})["commands"]
    # Print Prep owns its runtime probe and fix, separate from the main CLI packages.
    return {"packages": [] if step["kind"] == "printprep" else packages_for(step), "commands": commands,
            **({"blender": True} if "blender" in tools else {})}


def worker_python(step):
    if printprep_runtime.needs_geometry(step):
        return printprep_runtime.worker_python()
    return sys.executable


worker_fault = printprep_runtime.worker_fault


def child_briefs(step):
    """Describe model jobs a workbench tool submits without taking a card in the outer step."""
    if step["kind"] not in {"photosheet", "separate3d", "complete3d"}:
        return []
    values = field_values(step)
    if step["kind"] == "separate3d" and mode(step) == "propose" and values.get("parts"):
        return [{"goal": "segment", "input": "$view", "parts": {"part": "part"}}]
    if step["kind"] == "complete3d" and values.get("colour") == "picture":
        return [{"goal": "edit", "engine": "klein", "input": "$view", "mask": "$open",
                 "prompt": "Continue the visible surface across the masked area."}]
    if step["kind"] != "photosheet":
        return []
    if "photos" in values and "cutouts" not in values:
        cutout = [{"goal": "cutout", "input": "$photo"}]
    else:
        cutout = []
    if "photos" in values:
        cutout.append({"goal": "reconstruct", "input": "$subject", "material": "clay"})
    if values.get("fill", 0):
        cutout.append({"goal": "inpaint", "input": "$view", "mask": "$open",
                       "method": "fill", "prompt": "Continue the visible surface across the masked area."})
    return cutout


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def cad_python_fault(step):
    if "cad" in tools_for(step):
        from workbench.closed import cad_python

        if not cad_python().is_file():
            return "CAD Python is missing. See docs/artpipe/PRECISION-SOLIDS.md for the CAD environment."


def input_fault(step, resolve):
    item = rule(step)
    if not (WORKBENCH / (item.script + ".py")).is_file():
        return f"{item.script}.py is missing from this checkout. Use a checkout with this workbench block."
    if printprep_runtime.needs_geometry(step):
        if fault := worker_fault(worker_python(step)):
            return fault
    if fault := cad_python_fault(step):
        return fault
    values = field_values(step)
    for key in ("spec", "form", "sheet", "views", "before", "after", "model", "low", "high", "settings", "bundle", "recipe", "proposal"):
        if not isinstance(values.get(key), str) or not (path := resolve(values[key])):
            continue
        try:
            if key == "proposal":
                if not all((path / leaf).is_file() for leaf in PROPOSAL_FILES):
                    return "proposal: use the data directory from separate3d propose."
            elif key == "bundle" and path.is_dir():
                if not all((path / leaf).is_file() for leaf in ("bundle.json", "original.glb", "joined.glb")):
                    return "bundle: supply the join directory with bundle.json, original.glb and joined.glb."
            elif path.suffix.lower() == ".glb":
                with path.open("rb") as stream:
                    if stream.read(4) != b"glTF":
                        return f"{key}: supply a self-contained GLB."
            elif path.suffix.lower() == ".json":
                document = read_json(path)
                if item.script == "photosheet" and key == "spec":
                    check_photo_spec(document)
                if key in {"form", "sheet", "settings", "bundle", "recipe"} and not isinstance(document, dict):
                    return f"{key}: supply a JSON object."
                if key == "recipe" and (not isinstance(document.get("assets"), list) or not document["assets"]):
                    return "recipe: supply a scenepeel recipe with assets."
                if key == "sheet" and not (isinstance(document.get("views"), list) and document["views"]):
                    return "sheet: supply a registered sheet with views."
                if key in {"sheet", "views"} and isinstance(document, dict) and isinstance(document.get("views"), list):
                    for view in document["views"]:
                        if isinstance(view, dict) and isinstance(view.get("image"), str) and not (path.parent / view["image"]).is_file():
                            return f"{key}: missing image beside the views file: {view['image']}"
        except (OSError, UnicodeError, ValueError) as error:
            return f"{key}: {error}"


def check_photo_spec(document):
    from registry import safe_leaf

    if not isinstance(document, dict):
        raise ValueError("supply a photo spec object")
    off = document.get("off", {})
    if not isinstance(off, dict) or any(not safe_leaf(key) or "/" in key for key in off):
        raise ValueError("Each off variant needs a new, single folder name")
    if {"start", "photos", "tries"} & off.keys():
        raise ValueError("Name off variants other than start, photos or tries")
