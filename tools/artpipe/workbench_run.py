"""Run a 3D order and keep native evidence beside its short answer."""

import json
import os
from pathlib import Path
import re
from copy import deepcopy
import shutil
import subprocess
import sys

import registry
import workbench_jobs as jobs
from startup_env import REPORTING_OFF
from paths import code_root, runtime_path


SUBCOMMANDS = {"delivery", "part_edit", "printprep", "sight"}
OUT = {
    "photosheet": "data", "form_propose": "form.json", "form_fit": "form.json", "form_build": "data",
    "carved": "data", "carved_refine": "data", "carved_track": "tracks.json", "carved_relief": "data",
    "finish": "data", "frompicture": "data", "fromviews": "data", "fitviews": "data", "fitviews_directions": "data",
    "difference": "data",
    "relief": "data", "measure": "data", "measurement_intake": "measure.json", "delivery": "data",
    "fit_check": "fit.png", "repeat_check": "data",
}
PRINT_OUT = {"repair": "print.json", "orient": "print.json", "solidify": "bundle.npz",
             "split": "bundle.npz", "hollow": "bundle.npz", "export": "data"}
SIGHT_OUT = {"solve": "data", "join": "views.json", "zoom": "zoom.png"}
STATUSES = ("pass", "fail", "not checked")


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")


def sequence(value):
    return value if isinstance(value, list) else [value]


def argv_for(dest, order):
    name = jobs.mode(order)
    item = jobs.rule(order)
    script = item.script
    values = jobs.field_values(order)
    args = []
    if script in {"separate", "complete"}:
        return [name, str(parts_order(dest, script, name, values, order["seed"]))]
    if script in SUBCOMMANDS:
        args.append("assess" if script == "delivery" and name == "qualify" else name)
    if script in {"verify_edit", "joints", "scene_peel"}:
        if script == "verify_edit" and name == "proof":
            return [values["spec"]]
        return [str(native_order(dest, script, name, values))]
    if script == "photosheet":
        if "spec" in values:
            jobs.check_photo_spec(jobs.read_json(Path(values["spec"])))
        args.extend(values.get("photos", [values.get("spec")]))
        for flag in ("longest", "known", "cutouts", "fill", "px"):
            if flag in values:
                args.extend(["--" + flag, *map(str, sequence(values[flag]))])
        # The workbench orders nested jobs without taking a lease here.
        args.extend(["--out", str(dest / "data"), "--threads", str(values["threads"])])
        return args
    if script == "form_propose" and "questions" in values:
        shutil.copyfile(values["questions"], dest / "form.questions.json")
        for index, answer in values["answers"].items():
            args.extend(["--answer", f"{index}={answer}"])
    if script == "part_edit" and name in {"split", "suggest"}:
        values.setdefault("by", "loose" if name == "split" else "material")
    if script == "fitviews":
        calibration = Path(values["views"])
        if calibration.is_file():
            if calibration.name != "sheet_views.json":
                raise ValueError("Light fitting needs the sheet's sheet_views.json")
            values["views"] = str(calibration.parent)
    for key in item.args.split():
        if key.startswith("!"):
            args.append(str(dest / key[1:]))
        elif key == "crop" and script == "sight":
            args.append(",".join(map(str, values[key])))
        elif key in values:
            args.extend(map(str, sequence(values[key])))
    for entry in item.flags.split():
        key, _, flag = entry.partition(":")
        if key not in values:
            continue
        flag = flag or key.replace("_", "-")
        value = values[key]
        if script == "apart_check" and key == "pose" and value:
            args.extend(["--pose", str(dest / "pose.glb")])
            continue
        if key == "marks" and script == "measure":
            value = json.dumps(value, separators=(",", ":"))
        if isinstance(value, bool):
            if value:
                args.append("--" + flag)
        elif flag in jobs.REPEATED and (key != "view" or script != "sight"):
            for element in sequence(value):
                args.extend(["--" + flag, str(element)])
        else:
            args.extend(["--" + flag, *map(str, sequence(value))])
    if name == "lights" and script == "fitviews":
        args.extend(["--backend", "llvm"])
    if script == "closed":
        args.extend(["--job", str(dest / "data")])
    if output := OUT.get(script, PRINT_OUT.get(name) if script == "printprep" else
                         SIGHT_OUT.get(name) if script == "sight" else None):
        args.extend(["--out", str(dest / output)])
    if script in jobs.THREADED and not (script == "part_edit" and name == "suggest"):
        args.extend(["--threads", "1"])
    return args


def native_order(dest, script, name, values):
    data = {"version": 1, **values}
    if script == "verify_edit":
        data["parts"] = [{"id": part, "before": [part], "after": [part]} if isinstance(part, str) else part
                         for part in data["parts"]]
        data.setdefault("regions", [])
    else:
        if "model" in data:
            data["source"] = data.pop("model")
        data["out"] = "rebuilt.glb" if name == "rebuild" else "data"
        if script == "joints":
            data["operation"] = name
        elif name == "peel":
            data.setdefault("cameras", [])
    path = dest / "order.json"
    write(path, data)
    return path


def parts_order(dest, script, name, values, seed):
    out = dest / "data"
    out.mkdir()
    data = {"version": 1, **values, "out": str(out)}
    if script == "separate" and name == "cut":
        proposal = Path(data.pop("proposal"))
        original = jobs.read_json(proposal / "order.json")
        data = {**original, **data}
        for leaf in ("proposal.json", "proposal.npz"):
            shutil.copyfile(proposal / leaf, out / leaf)
    if script == "complete":
        data["seed"] = seed
    path = out / "order.json"
    write(path, data)
    return path


def result(stdout):
    text = stdout.read_text(encoding="utf-8", errors="replace")
    try:
        record = json.loads(text)
        if isinstance(record, dict):
            return record
    except ValueError:
        pass
    for line in reversed(text.splitlines()):
        if line.startswith("{"):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                return record
    return {}


def location(row):
    keys = ("part", "node", "view", "pixel", "triangle", "field", "channel", "step", "other",
            "name", "piece", "at_mm", "xyz_mm", "triangle_index", "triangle_mm", "reason", "what", "why")
    result = {key: row[key] for key in keys if key in row and isinstance(row[key], (str, int, float, list))}
    if isinstance(row.get("location"), dict):
        result.update(location(row["location"]))
    return result


def witness(record, *, failed=False):
    if isinstance(record, list):
        for row in record:
            if found := witness(row, failed=failed):
                return found
    elif isinstance(record, dict):
        status = record.get("status")
        if (status == "fail" or failed and status is None) and (found := location(record)):
            return found
        for key in ("first", "next", "issues", "slivers", "views", "places", "parts", "checks", "steps", "verification"):
            if found := witness(record.get(key), failed=status == "fail" and key in {"issues", "slivers"}):
                return found
    return {}


def completion_issue(step, record, code, dest):
    """Check the operation and ordered products before publishing the public answer."""
    item = jobs.rule(step)
    if not item.verdict.completed(record, code):
        return "The native operation did not complete.", False

    def products():
        answer = registry.primary(step)
        for leaf, rule in registry.outputs(step).items():
            if leaf != answer and not rule.get("optional"):
                yield leaf
        if item.dynamic:
            yield from item.dynamic(jobs.field_values(step), record, dest)

    try:
        for leaf in products():
            if not registry.safe_leaf(leaf) or not (dest / leaf).is_file() or not (dest / leaf).stat().st_size:
                return f"Missing or empty required output: {leaf}.", True
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return f"Could not verify the requested outputs: {error}.", True


def incomplete_answer(step, record, dest, problem, why, action, place):
    """Describe a refusal without suggesting the caller use a missing product."""
    issue, missing_product = problem
    script, mode = jobs.rule(step).script, jobs.mode(step)
    task = "Edit" if step["kind"] == "partedit" else f"{step['kind']} {mode}"
    if missing_product:
        why = issue
        action = "Check the output list and workbench.log, then rerun the step."
        if script == "photograph" and record.get("views") == 0:
            why = "No views were rendered."
            action = "List at least one camera in the views file or omit views for the standard angles."
    elif script == "delivery" and why == "--keep patterns must match named parts":
        action = "Use existing part names in options.keep or omit that option."
    if not isinstance(action, str) or not action:
        action = f"Correct the reported input and retry {step['kind']} {mode}."
    reason = str(why or issue)[:240].rstrip(".") + "."
    if script == "photosheet":
        task = "Registered sheet"
        start = dest / "data/start"
        cutouts = [p for p in (start / "cut").glob("*.png") if p.is_file() and p.stat().st_size]
        if cutouts and len(cutouts) == len(step.get("photos", [])):
            reason += " Cutouts are ready in data/start/cut."
        if (start / "start.json").is_file():
            reason += " The camera report is in data/start/start.json."
    return {"status": "fail", "done": False, "place": place or {"block": step["kind"], "mode": mode},
            "why": f"{task} not done. {reason}", "next": action}


def short_answer(step, record, code, detail, *, dest=None):
    item = jobs.rule(step)
    script = item.script
    status = record.get("status")
    place = witness(record)
    why = record.get("error") or record.get("why")
    if isinstance(why, dict):
        why = why.get("what") or why.get("text")
    install = ""
    if script == "fitviews" and code and isinstance(why, str) and why.startswith(
            ("fitviews: Surface fitting requires ", "fitviews: Fitting requires ")):
        why, _, install = why.partition(" Run ")
    if dest is not None and (problem := completion_issue(step, record, code, dest)):
        return incomplete_answer(step, record, dest, problem, why, install or record.get("next"), place)
    action = item.next
    if script == "separate" and record.get("ok"):
        cut = jobs.mode(step) == "cut"
        if cut and not record["every_triangle_unchanged"]:
            status = "fail"
            place = {"what": "split changed the stored triangle records"}
        elif missing := record.get("not_found"):
            status = "not checked"
            place = {"part": missing[0], "what": "part lacks supported surface",
                     "views": record.get("found_in_views", {}).get(missing[0], 0)}
            action = "Review the proposal and add point prompts from different views before cutting again."
        elif record.get("inspect_only"):
            status = "not checked"
            action = record["next"]
        elif record.get("unsure_share") or record.get("unsure_triangles"):
            status = "not checked"
            place = {"what": "some surface names are uncertain"}
        elif cut:
            status = "pass"
    if script == "complete":
        if crossings := record.get("crossings"):
            why, action = crossings["why"], crossings["next"]
            if first := crossings.get("witness"):
                place = {**location(first), "protected_location": location(first["protected_location"])}
        elif record.get("ok") and jobs.mode(step) == "fill":
            why = "The new surface is inferred. Check protected geometry and colour separately."
    if script == "part_edit" and status == "review":
        apart = record.get("apart", {})
        status = apart.get("status")
        place = witness(apart)
        why = apart.get("why")
        action = "Inspect the removal path in the evidence and correct the fit or the apart plan."
    if script == "touch" and "free" in record:
        status = "fail" if record["free"] else "pass"
        if record["free"]:
            place = location(record["free"][0])
    if script == "agree" and record.get("ok"):
        status = {"agree": "pass", "contradiction": "fail"}.get(record.get("verdict"), "not checked")
        action = record.get("next") or action
    if script == "form_build" and record.get("ok"):
        worst = record.get("outline_worst_pct")
        if (record.get("shape_status") == "fail" or record.get("parts_in_pieces")
                or record.get("parts_held") is False or record.get("slivers")
                or record.get("taken_apart") == "fail" or
                (worst is not None and worst > record.get("limit_pct", 3))):
            status = "fail"
            if not place and record.get("worst_view"):
                place = {"view": record["worst_view"]}
        else:
            checked = record.get("shape_status", detail.get("checks", {}).get("outline", {}).get("status"))
            status = "pass" if checked == "pass" and record.get("taken_apart") != "not checked" else "not checked"
            if status == "not checked":
                why = "The form produced meshes with incomplete outline or disassembly evidence."
                action = "Review the recorded checks and supply the missing witnesses."
        if record.get("next") and isinstance(record["next"], list):
            first = record["next"][0]
            place = location(first)
            action = first.get("change") or action
    if script == "printprep" and jobs.mode(step) == "check" and record.get("ok"):
        walls = record.get("thin_walls", {})
        crossing = next((row for row in record.get("intersections", []) if row.get("crossings")), None)
        status = "fail" if walls or crossing else "pass"
        if walls:
            place = {"part": next(iter(walls)), "what": "wall below threshold"}
        elif crossing:
            place = {"parts": crossing["parts"], "what": "surfaces cross",
                     "at_mm": crossing["locations_mm"][0]}
    if script == "printprep" and jobs.mode(step) == "export":
        if status == "geometry_checked":
            status = "pass"
        elif status == "review_thin_features":
            status = "fail"
            for piece, row in detail.get("pieces", {}).items():
                if (row["walls"]["below_threshold_samples"] or row["walls"]["below_detail_width_samples"]
                        or row["gaps"]["below_threshold_samples"] or row["close_creases"]["candidate_pairs"]):
                    place = {"piece": piece, "what": "print features need review"}
                    break
            action = "Inspect the feature in data/print.json and correct the piece before exporting again."
    if script == "printprep" and jobs.mode(step) in {"solidify", "split", "hollow"} and record.get("ok"):
        status = "pass"
    if status not in STATUSES:
        if code or record.get("ok") is False:
            status = "not checked"
        elif script in {"joints", "scene_peel", "verify_edit", "thin_check", "outline_check",
                        "fit_check", "repeat_check", "apart_check", "finish_check", "detail_check"}:
            status = "not checked"
        elif script == "part_edit" and status == "ok":
            fit = record.get("fit", {})
            if jobs.mode(step) == "replace":
                status = "not checked"
                why = fit.get("why", "The replacement was placed. Its mating geometry still needs a check.")
                action = "Inspect the joint for contact, gaps and overlap. Check clearance for moving parts."
            else:
                status = "pass"
                action = item.next
        elif script in {"finish", "closed"}:
            status = "pass"
        else:
            status = "not checked"
    if script == "photosheet" and record.get("ok"):
        if record.get("open"):
            why = "some regions have no observed coverage"
            place = {"view": next(iter(record["open"]))}
            action = "Provide another photo for open regions or correct the photo spec."
        if record.get("said"):
            why = str(record["said"][0])
    if script == "form_propose" and record.get("ok"):
        why = "The form is a proposal that needs review before building."
    if isinstance(record.get("first"), dict):
        place = location(record["first"])
        if allowed := record["first"].get("allowed"):
            action = str(allowed)
    if code and not record:
        why = "Workbench tool exited without a JSON report."
        action = "Open workbench.stderr.log and correct the input or missing dependency."
    if status == "pass" and (step["kind"] in {"check3d", "verify3d"}
                            or step["kind"] == "printprep" and jobs.mode(step) == "check"):
        action = "Read the evidence for the checks that ran."
    if script == "touch" and status == "pass":
        why = "Every part connects to the root through sampled contact or overlap."
        action = "For a mating fit, inspect the contacting surfaces and check clearance separately."
    if status != "pass" and not place:
        place = {"block": step["kind"], "mode": jobs.mode(step)}
    return {"status": status, **({"place": place} if place else {}),
            **({"why": str(why)[:240]} if why else {}), "next": install or action[:240]}


def run(step, dest, resolve, render):
    order = deepcopy(step)
    for owner, key, _ in registry.inputs(order):
        owner[key] = str(resolve(owner[key]))
    script = jobs.WORKBENCH / (jobs.rule(order).script + ".py")
    stdout = dest / "workbench.log"
    native = {}
    code = 1
    try:
        if not script.is_file():
            raise ValueError(f"{script.name} is missing from this checkout. Use a checkout with this workbench block.")
        python = jobs.worker_python(step)
        if python != sys.executable and (fault := jobs.worker_fault(python, tuple(jobs.packages_for(step)))):
            raise ValueError(fault)
        command = [python, "-B", str(script), *argv_for(dest, order)]
        env = dict(os.environ, **REPORTING_OFF)
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS",
                         "BLIS_NUM_THREADS", "TBB_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"):
            env[variable] = str(step.get("threads", 1))
        if script.stem == "fitviews":
            library = runtime_path("packages/fitviews/lib")
            if library.is_dir():
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(library), env.get("PYTHONPATH"))))
            env.setdefault("DRJIT_CACHE_DIR", str(runtime_path("packages/fitviews/cache")))
        # The child inherits the CLI runtime, project, and processor limits.
        stderr = dest / "workbench.stderr.log"
        with stdout.open("wb") as log, stderr.open("wb") as errors:
            code = subprocess.run(command, cwd=code_root, env=env, stdout=log, stderr=errors, check=False).returncode
        native = result(stdout)
        if code and not native:
            lines = stderr.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            if lines:
                native = {"status": "not checked", "error": lines[-1], "exit_code": code}
    except (OSError, ValueError) as error:
        native = {"error": str(error)}
    for log in (stdout, dest / "workbench.stderr.log"):
        if log.is_file() and log.stat().st_size == 0:
            log.unlink()
    detail = {}
    if script.stem == "form_build":
        detail_path = dest / "data/report.json"
    elif script.stem == "printprep" and jobs.mode(step) == "export":
        detail_path = dest / "data/print.json"
    else:
        detail_path = None
    if detail_path and detail_path.is_file():
        try:
            detail = jobs.read_json(detail_path)
        except (OSError, UnicodeError, ValueError):
            pass
    write(dest / "evidence.json", native)
    answer = short_answer(order, native, code, detail, dest=dest)
    write(dest / "answer.json", answer)
    return dest / "answer.json"


def answer(dest):
    return jobs.read_json(dest / "answer.json")
