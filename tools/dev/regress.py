"""Nightly regression cases. Always use the ordinary Artpipe runner and shared GPU lock."""
import copy
from datetime import datetime, timezone
from functools import partial
import json
import math
from pathlib import Path
import re
import secrets
import shutil
import sys
import time

from comfy_graphs import fresh_text
from paths import code_root, contained, runtime_home
from step_cache import content, digest, sha


CATALOG = "eval/artpipe/regress/cases.json"
BATTERY = "eval/artpipe/battery/battery.json"
BATTERY_PRIORITY = -1
HISTORY = Path("output/regress")
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,80}")
ENGINE_ONLY = {"enginepack"}


def add_parser(sub):
    parser = sub.add_parser("regress", help="run or review pinned real-render comparisons", allow_abbrev=False)
    parser.add_argument("--battery", action="store_true", help="use the style sample or name any battery row with --case")
    parser.add_argument("--list", action="store_true", help="show selected cases and estimated seconds without rendering")
    parser.add_argument("--case", action="extend", nargs="+", default=[], metavar="CASE")
    parser.add_argument("--kind", action="extend", nargs="+", default=[], metavar="KIND", help="match any step or goal")
    parser.add_argument("--changed", action="extend", nargs="+", default=[], metavar="FILE",
                        help="match affected cases by checkout-relative file names")
    parser.add_argument("--budget", "--budget-seconds", type=float, metavar="SECONDS",
                        help="soft wall-time cap excluding idle waits, never interrupt an active case")
    parser.add_argument("--when-idle", action="store_true", help="wait for 3 minutes below 10%% GPU and no queued work")
    parser.add_argument("--repeat", action="store_true", help="render twice even if already calibrated")
    parser.add_argument("--accept", metavar="CASE", help="accept the latest reviewed result or select --run ID")
    parser.add_argument("--run", metavar="ID", help="regression history ID for --accept")
    parser.add_argument("--reviewer", help="required reviewer name for --accept")
    parser.add_argument("--thresholds", metavar="JSON",
                        help="opt in when accepting variable renders: image_rmse, rms_db, spectral_tv")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    """Never expose half a report or replace the last baseline with a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix("." + secrets.token_hex(8) + ".tmp")
    with tmp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    tmp.replace(path)


def format_only(job):
    """Keep Artpipe formats, excluding engine validators and engine-only generators."""
    # A brief may use steps for the sampler count. Only lists contain jobs.
    steps = job.get("steps")
    for step in steps if isinstance(steps, list) else [job]:
        kind = step.get("kind", step.get("goal"))
        if kind in ENGINE_ONLY:
            return False
    return True


def catalog(routes, *, battery=False):
    """Load the selected catalog. Only the nightly suite adds checkout examples."""
    import model_profiles as profiles
    import registry
    import steer

    data = read(contained(code_root, BATTERY if battery else CATALOG))
    cases = {}
    covered = set()

    def add(row):
        name = row["id"]
        if not format_only(row["job"]):
            return
        if not ID.fullmatch(name) or name in cases:
            raise ValueError(f"Invalid or duplicate regression case {name}")
        seconds = row["seconds"]
        if not row["backend"] or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid backend or cost for {name}")
        job = row["job"]
        seed = steer.check_seed(job["seed"])
        steps = steer.expand(copy.deepcopy(job))["steps"]
        if not format_only({"steps": steps}):
            return
        raw_kinds = {step["kind"] for step in steps}
        kinds = sorted(raw_kinds | {profiles.ALIAS_OF[k] for k in raw_kinds if k in profiles.ALIAS_OF})
        covered.update(kinds)
        cases[name] = dict(row, seed=seed, kinds=kinds)

    for row in data["cases"]:
        add(row)
    if battery:
        return cases, data["fixtures"]
    for kind, spec in registry.PLUGINS.items():
        step = steer.example(kind)
        add({"id": "example-" + kind, "backend": steer.backend(step).split("/")[0],
             "seconds": spec["resources"]["seconds"] or 60, "job": {"seed": step["seed"], "steps": [step]},
             "bindings": data["bindings"].get(kind, {})})
    recipes = data["recipes"]
    paths = contained(code_root, "workflows/artpipe").glob("*.json")
    for path in sorted(paths, key=lambda p: (p.stem not in recipes, p.name)):
        if path.stem not in recipes and not routes.keys() - covered - ENGINE_ONLY:
            break
        if path.name.endswith(".lock.json") or path.name == "engines.json" or path.stem in ENGINE_ONLY:
            continue
        job = read(contained(code_root, path))
        if not format_only(job):
            continue
        steps = steer.expand(copy.deepcopy(job))["steps"]
        if path.stem not in recipes and all(step["kind"] in covered for step in steps):
            continue
        # A newly merged kind with a recipe enters the nightly immediately.
        groups = [steer.backend(step).split("/")[0] for step in steps]
        default = next((g for g in groups if g != "cpu"), "python")
        backend, seconds = recipes.get(path.stem, [default, 60])
        job.setdefault("seed", 17)
        add({"id": "recipe-" + path.stem, "backend": backend, "seconds": seconds,
             "job": job, "recipe": path.relative_to(code_root).as_posix(),
             "bindings": data["bindings"].get(path.stem, {})})
    if missing := routes.keys() - covered - ENGINE_ONLY:
        raise ValueError(f"Missing regression examples for {sorted(missing)}")
    return cases, data["fixtures"]


def prepare(case, fixtures):
    """Only copy pinned fixture inputs into a linked checkout. Never trust a runtime job."""
    import contract
    import steer

    job = steer.expand(copy.deepcopy(case["job"]))
    if not format_only(job):
        raise ValueError("Regression jobs may only produce Artpipe formats")
    for step in job["steps"]:
        for owner, field in contract.paths(step):
            value = owner[field]
            if value.startswith("$"):
                value = owner[field] = case.get("bindings", {})[value[1:]]
            if value not in fixtures:
                continue
            source = contained(runtime_home, value)
            expected = fixtures[value]
            if content(source) != expected:
                raise ValueError(f"Changed validation fixture {value}")
            if runtime_home == code_root:
                continue
            target = contained(code_root, Path("data/artpipe/tmp/regress") / expected / source.name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix("." + secrets.token_hex(6) + ".tmp")
                if source.is_dir():
                    shutil.copytree(source, tmp)
                else:
                    shutil.copyfile(source, tmp)
                tmp.replace(target)
            if content(target) != expected:
                raise ValueError(f"Changed regression copy of {value}")
            owner[field] = target.relative_to(code_root).as_posix()
    return job


def affected(case, paths, routes):
    """Match the owning adapter and all consumers. Shared runner changes affect every case."""
    kinds = set(case["kinds"])
    modules = {routes[k] for k in kinds} | kinds
    # Plugins can delegate to legacy adapters. Acceptance also inspects GLB and WAV outputs.
    for module, consumers in {
        "visual": {"cutout"}, "sound": {"voice"}, "spatial": {"lathe"},
        "glbcheck": {"lathe", "mesh", "meshprep", "parallax"},
        "wavcheck": {"voice", "audio", "sfx", "music"}, "sprites": {"dirsprite"},
    }.items():
        if kinds & consumers:
            modules.add(module)
    for path in paths:
        file = Path(path)
        if file.is_absolute() or ".." in file.parts:
            raise ValueError("--changed needs checkout-relative paths")
        if file.parts[:3] == ("tools", "artpipe", "capabilities"):
            if len(file.parts) < 4 or file.parts[3] in kinds:
                return True
        elif (
            file.parts[:2] == ("workflows", "artpipe")
            and not file.name.endswith(".lock.json")
            and file.name != "engines.json"
            and len(file.parts) == 3
        ):
            if file.as_posix() == case.get("recipe") or any(k in file.stem for k in kinds):
                return True
        elif file.parts[:2] in (("tools", "artpipe"), ("eval", "artpipe")):
            stem = file.stem.removeprefix("test_").removeprefix("capability_").removesuffix("_scene")
            if stem in modules or stem not in (routes.keys() | set(routes.values())):
                return True
        elif file.parts[:1] != ("docs",):
            return True
    return False


def select(args, cases, routes):
    unknown = set(args.case) - cases.keys()
    if unknown:
        raise ValueError(f"Unknown cases {sorted(unknown)}")
    kinds = set(args.kind)
    available = {k for c in cases.values() for k in c["kinds"] + [c["job"].get("goal")]}
    if kinds - available:
        raise ValueError(f"Unknown kinds or goals {sorted(kinds - available)}")
    if args.budget is not None and (not math.isfinite(args.budget) or args.budget <= 0):
        raise ValueError("--budget must be positive seconds")
    for name, case in cases.items():
        if args.case and name not in args.case:
            continue
        if kinds and not kinds.intersection(case["kinds"] + [case["job"].get("goal")]):
            continue
        if not args.changed or affected(case, args.changed, routes):
            yield case


def idle(api):
    """Nonblocking probes only. Never reconcile, submit, interrupt or clear from this path."""
    import contextlib
    import sqlite3
    import subprocess
    from http.client import HTTPException
    from render_lock import LOCK_PATH

    try:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOCK_PATH.open("a+b") as handle:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        database = LOCK_PATH.with_name("broker.sqlite3")
        if database.exists():
            with contextlib.closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                if db.execute("SELECT 1 FROM jobs WHERE state IN ('queued','leased','running','waiting') LIMIT 1").fetchone():
                    return False
        queue = api("/queue")
        if any(queue[key] != [] for key in ("queue_running", "queue_pending")):
            return False
        values = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=8).splitlines()
        return bool(values) and all(0 <= int(v) < 10 for v in values)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, sqlite3.Error, HTTPException,
            subprocess.SubprocessError) as exc:
        if not isinstance(exc, BlockingIOError):
            print(f"Idle probe unavailable: {exc}", file=sys.stderr, flush=True)
        return False


class IdleGate:
    def __init__(self, probe, *, clock=time.monotonic, sleep=time.sleep):
        self.probe, self.clock, self.sleep = probe, clock, sleep
        self.ready = False

    def wait(self):
        # Require a new quiet window at launch and after any interruption.
        start = None
        while True:
            if self.probe():
                if start is None:
                    start = self.clock()
                if self.ready or self.clock() - start >= 180:
                    self.ready = True
                    return
            else:
                self.ready, start = False, None
            self.sleep(15)


def unique_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + secrets.token_hex(4)


def relative(path):
    return path.relative_to(runtime_home).as_posix()


def evidence(run, api):
    """Audit server-side reuse as well as Artpipe's opt-in step cache."""
    prompts = []
    for row in run.done.values():
        if row.get("cache", {}).get("state") == "hit":
            raise ValueError("Regression steps cannot use cached outputs")
        for graph in row.get("graphs", []):
            key = graph["prompt_id"]
            history = api("/history/" + key)[key]
            cached = {node for event, info in history["status"]["messages"] if event == "execution_cached"
                      for node in info["nodes"]}
            nodes = read(run.verified(row["id"], graph["graph"]))
            reused = {nodes[k]["class_type"] for k in cached if k in nodes}
            saved = {value[0] for node in nodes.values() if "filename_prefix" in node["inputs"]
                     for value in node["inputs"].values() if isinstance(value, list) and len(value) == 2}
            if saved & cached or reused.intersection({"KSampler", "SamplerCustomAdvanced", "RemoveBackground",
                                                     "ImageUpscaleWithModel", "DA3Render"}):
                raise ValueError(f"Shared server reused render nodes in {key}: {sorted(reused)}")
            prompts.append({"prompt_id": key, "cached": sorted(reused)})
    return prompts


def render_once(case, fixtures, runner, api, record):
    from runs import Run
    from regress_metrics import measure

    start = time.monotonic()
    try:
        result = runner(prepare(case, fixtures), fresh=True)
        record.update(manifest=result.get("manifest"))
        if not result["ok"]:
            raise RuntimeError(result.get("error", "Render failed"))
        run = Run(code_root, result["manifest"], runtime_home)
        record.update(prompts=evidence(run, api), results=result["results"],
                      manifest_sha256=sha(run.folder / "manifest.json"))
        return measure(run)
    except Exception as exc:
        if hasattr(exc, "manifest"):
            record["manifest"] = exc.manifest
        raise
    finally:
        record["seconds"] = round(time.monotonic() - start, 3)


def execute_case(case, fixtures, runner, api, baseline_path, repeat, gate):
    from regress_metrics import compare

    name = case["id"]
    record = {"case": case, "renders": [], "status": "failed", "against": [], "bit_exact": None}
    try:
        baseline = read(baseline_path) if baseline_path else None
        if baseline_path:
            if baseline["id"] != name or not baseline.get("reviewer"):
                raise ValueError("Invalid regression baseline")
            record.update(baseline=baseline["run"], bit_exact=baseline["bit_exact"])
        for i in range(2 if repeat or not baseline else 1):
            if gate:
                gate.wait()
            attempt = {}
            record["renders"].append(attempt)
            current = render_once(case, fixtures, runner, api, attempt)
            if i == 0:
                record["signals"] = current
            else:
                pair = compare(record["signals"], current, {})
                record.update(pair=pair, bit_exact=pair["bit_exact"])
            if baseline:
                diff = compare(baseline["signals"], current, baseline["thresholds"], baseline["tolerant"])
                if baseline["definition"] != definition(case):
                    diff["failures"].append("Case definition changed")
                record["against"].append(diff)
        failures = [item for diff in record["against"] + [record.get("pair", {})]
                    for item in diff.get("failures", [])]
        if failures:
            record.update(status="regression", error=failures[0])
        elif not baseline:
            record.update(status="unreviewed")
        elif any(not diff["bit_exact"] for diff in record["against"]):
            record.update(status="within tolerance")
        else:
            record.update(status="pass")
    except Exception as exc:
        record.update(error=f"{type(exc).__name__}: {exc}"[:1000])
        print(f"Regression {name} failed: {exc}", file=sys.stderr, flush=True)
    record["seconds"] = round(sum(r["seconds"] for r in record["renders"]), 3)
    return record


def definition(case):
    return digest({k: case[k] for k in ("job", "bindings", "backend") if k in case})


def review_limits(pair, value):
    limits = {} if value is None else json.loads(value)
    if (not isinstance(limits, dict) or limits.keys() - {"image_rmse", "rms_db", "spectral_tv"}
            or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in limits.values())):
        raise ValueError("--thresholds requires nonnegative finite image_rmse, rms_db or spectral_tv limits")
    peaks = {}
    for measurements in pair["distances"].values():
        for metric, actual in measurements.items():
            peaks[metric] = max(peaks.get(metric, 0), actual)
    if peaks.keys() - limits.keys():
        raise ValueError(f"Variable renders require explicit --thresholds. Observed maxima {peaks}")
    if any(actual > limits[key] for key, actual in peaks.items()):
        raise ValueError(f"Repeat exceeds reviewer limits. Observed maxima {peaks}")
    return limits


def accept(root, case, reviewer, run_id, thresholds):
    from runs import Run
    from regress_metrics import compare, measure

    name = case["id"]
    history = contained(root, "history")
    if not reviewer or not reviewer.strip():
        raise ValueError("--accept requires --reviewer NAME")
    if run_id is None:
        candidates = sorted(history.glob("*/" + name + ".json"))
        if not candidates:
            raise ValueError(f"No results for {name}")
        run_id = candidates[-1].parent.name
    if not ID.fullmatch(run_id):
        raise ValueError("Invalid --run ID")
    source = contained(history, Path(run_id) / (name + ".json"))
    record = read(source)
    if record["case"]["id"] != name or definition(case) != definition(record["case"]):
        raise ValueError("Result does not match this case")
    if record["status"] == "failed" or record.get("pair", {}).get("failures"):
        raise ValueError("Cannot accept a failed render or unstable repeat")
    if not record.get("pair") and record["status"] == "regression":
        raise ValueError("Use --repeat before accepting a changed baseline")
    path = contained(root, Path("baselines") / (name + ".json"))
    previous = read(path) if path.exists() else None
    if not record.get("pair") and (not previous or record.get("baseline") != previous["run"]):
        raise ValueError("Run --repeat to calibrate the new baseline")
    pair = record.get("pair")
    if not pair and thresholds is not None:
        raise ValueError("Run --repeat before changing limits")
    limits = review_limits(pair, thresholds) if pair else previous["thresholds"]
    count = 2 if pair else 1
    if len(record["renders"]) != count or len({r["manifest"] for r in record["renders"]}) != count:
        raise ValueError("Incomplete regression evidence")
    for index, item in enumerate(record["renders"]):
        run = Run(code_root, item["manifest"], runtime_home)
        if sha(run.folder / "manifest.json") != item["manifest_sha256"]:
            raise ValueError("Changed render manifest")
        signals = measure(run)
        if index == 0 and digest(signals) != digest(record["signals"]):
            raise ValueError("Evidence no longer matches the render")
        if index == 1 and compare(record["signals"], signals, {}) != pair:
            raise ValueError("Invalid calibration evidence")
    varying = pair["varying"] if pair else previous["tolerant"]
    approval = {"id": name, "run": run_id, "reviewer": reviewer.strip(),
                "accepted": datetime.now(timezone.utc).isoformat(), "evidence": relative(source),
                "manifest": record["renders"][0]["manifest"], "bit_exact": not varying,
                "thresholds": limits, "tolerant": varying, "definition": definition(case)}
    write(contained(root, Path("reviews") / (unique_id() + ".json")), approval)
    write(path, {**approval, "signals": record["signals"]})
    return {"ok": True, **approval, "baseline": relative(path)}


FAILED = {"regression", "failed"}


def publish(folder, rows, skipped):
    groups = {"New failures": [], "Continuing failures": [], "Changes": [], "Passes": []}
    for row in rows:
        if row["status"] in FAILED:
            group = "New failures" if row["new_failure"] else "Continuing failures"
        else:
            group = "Passes" if row["status"] == "pass" else "Changes"
        groups[group].append(row)
    passed = sum(row["status"] in {"pass", "within tolerance"} for row in rows)
    failed = sum(row["status"] in FAILED for row in rows)
    compared = passed + failed
    slowest = sorted(rows, key=lambda row: -row["seconds"])[:3]
    summary = {"passed": passed, "failed": failed, "unreviewed": len(rows) - compared,
               "pass_rate": round(passed / compared, 4) if compared else None,
               "slowest": {r["id"]: r["seconds"] for r in slowest}}
    report = {"ok": not failed, "run": folder.name, "summary": summary,
              "report": relative(folder / "REPORT.md"), "seconds": round(sum(r["seconds"] for r in rows), 3),
              "skipped": skipped, "cases": [row for group in groups.values() for row in group]}
    md = [f"# Render regression {folder.name}", "",
          f"{len(rows)} cases · {report['seconds']} s · {len(skipped)} skipped for budget",
          f"{passed} passed · {failed} failed · {summary['unreviewed']} unreviewed"]
    if slowest:
        md.append("Slowest runs include " + ", ".join(f"{r['id']} ({r['seconds']} s)" for r in slowest) + ".")
    for title, group in groups.items():
        if group:
            md.extend(["", "## " + title, ""])
        for row in group:
            note = " ".join(row.get("error", "").split())[:150]
            exact = {True: "exact", False: "variable", None: "unknown"}[row["bit_exact"]]
            md.append(f"- [{row['id']}]({row['id']}.json) · {row['status']} · {exact} · {row['seconds']} s {note}".rstrip())
    (folder / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write(folder / "report.json", report)
    return report


def command(args, runner, api, routes):
    cases, fixtures = catalog(routes, battery=args.battery)
    root = contained(runtime_home, HISTORY)
    if args.accept is not None:
        if args.accept not in cases or args.list or args.case or args.kind or args.changed or args.repeat or args.when_idle or args.budget is not None:
            raise ValueError("Use --accept CASE with --reviewer NAME and optional --run ID")
        return accept(root, cases[args.accept], args.reviewer, args.run, args.thresholds)
    if any(x is not None for x in (args.run, args.reviewer, args.thresholds)):
        raise ValueError("--run, --reviewer and --thresholds require --accept")
    if args.battery and not args.case:
        cases = {name: row for name, row in cases.items() if row["sample"]}
    if args.battery and not args.list:
        runner = partial(runner, priority=BATTERY_PRIORITY)
    selected = list(select(args, cases, routes))
    folder = contained(root, Path("history") / unique_id())
    if not args.list:
        folder.mkdir(parents=True)
    gate = IdleGate(lambda: idle(api)) if args.when_idle else None
    rows, skipped = [], []
    spent = estimated = 0
    for case in selected:
        name = case["id"]
        path = contained(root, Path("baselines") / (name + ".json"))
        baseline = path if path.exists() else None
        count = 2 if args.repeat or not baseline else 1
        cost = case["seconds"] * count
        if args.budget is not None and max(spent, estimated) + cost > args.budget:
            skipped.append(name)
            continue
        estimated += cost
        brief = {k: case[k] for k in ("id", "kinds", "backend", "seed")}
        if args.list:
            rows.append({**brief, "seconds": cost, "renders": count})
            continue
        record = execute_case(case, fixtures, runner, api, baseline, args.repeat, gate)
        spent += record["seconds"]
        dest = contained(folder, name + ".json")
        write(dest, record)
        last = contained(root, Path("latest") / (name + ".json"))
        row = {**brief, "evidence": relative(dest), "manifests": [x.get("manifest") for x in record["renders"]],
               **{k: record[k] for k in ("seconds", "status", "bit_exact", "error") if k in record}}
        if row["status"] in FAILED:
            row["new_failure"] = not last.exists() or read(last)["status"] not in FAILED
        write(last, row)
        rows.append(row)
    if args.list:
        return {"ok": True, "cases": rows, "estimated_seconds": round(estimated, 2), "skipped": skipped}
    return publish(folder, rows, skipped)
