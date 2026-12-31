"""Plan and resume module-by-module mutation testing with the single-module runner."""

import ast
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
import signal
import tempfile
import time

import mutate


def add_options(name, parser):
    if name == "plan":
        parser.add_argument("--out", default="plan.json", help="write the plan to this path (default plan.json)")
        parser.add_argument("--module", action="append", help="plan this tracked source file (repeatable)")
        parser.add_argument("--seed", type=int, default=17)
        parser.add_argument("--max", type=int, default=150, help="maximum mutants per module")
        parser.add_argument("--budget", type=float, default=900, help="estimated worker-seconds per module")
        parser.add_argument("--jobs", type=int, default=mutate.MAX_JOBS, help="workers for the wall-time estimate")
        parser.add_argument("--timings", help="JSON mapping test paths or stems to clean seconds or timing records")
    elif name == "batch":
        parser.add_argument("plan", metavar="PLAN")
        parser.add_argument("--jobs", type=int, help="worker ceiling (default: schedule maximum or 8), up to 14")
        parser.add_argument("--jobs-schedule", default="", metavar="HH:MM=N[/NICE],...",
                            help="daily local-time worker limits and optional nice levels, applied between modules,"
                                 " for example 08:00=14,23:00=2/19")
        parser.add_argument("--timeout", type=float, help="explicit clean and mutant test timeout in seconds")
    else:
        parser.add_argument("plan", nargs="?", metavar="PLAN", default="plan.json")
        parser.add_argument("--out", help="report directory (default: the plan directory)")


def caller_path(path):
    return mutate.caller_dir() / Path(path).expanduser()


def output_path(root, path):
    dest, error = mutate.target(root, mutate.caller_dir(), path)
    if error:
        raise ValueError(error)
    return dest


def fingerprint(root, files):
    digest = hashlib.sha256()
    for file in files:
        path = root / file
        digest.update(file.as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        digest.update((path.stat().st_mode & 0o111).to_bytes(1))
    return digest.hexdigest()


def source_file(path):
    return (path == Path("art.py") or path.parts[:2] in (("tools", "artpipe"), ("tools", "dev"))
            and not path.name.startswith("test_"))


def test_file(path):
    return (path.name.startswith("test_") and
            (path.parts[0] == "eval" or path.parts[:3] == ("tools", "artpipe", "capabilities")))


def aliases(path):
    pieces = path.with_suffix("").parts
    if pieces[-1] == "__init__":
        pieces = pieces[:-1]
    names = {".".join(pieces)}
    if len(pieces) > 2 and pieces[:2] in (("tools", "artpipe"), ("tools", "dev")):
        names.add(".".join(pieces[2:]))
    elif pieces and pieces[0] == "eval":
        names.add(pieces[-1])
    return names


def imports(path, tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # Resolve relative imports in both the qualified and project import namespaces.
            bases = {node.module or ""}
            if node.level:
                levels = node.level - (path.stem == "__init__")
                bases = set()
                for name in aliases(path):
                    package = name.split(".")
                    if levels:
                        package = package[:-levels]
                    if node.module:
                        package.append(node.module)
                    bases.add(".".join(package))
            for base in bases:
                found.add(base)
                found.update(f"{base}.{item.name}" if base else item.name for item in node.names)
        elif isinstance(node, ast.Call) and node.args:
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            arg = node.args[0]
            if name in ("import_module", "__import__") and isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                found.add(arg.value)
    return found


def plugin_names(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "kind":
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                yield node.value.value
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant) and key.value == "kind"
                        and isinstance(value, ast.Constant) and isinstance(value.value, str)):
                    yield value.value


def test_map(modules, texts, tests):
    by_name, by_kind = defaultdict(set), defaultdict(set)
    for file in texts:
        for name in aliases(file):
            by_name[name].add(file)
        if file in modules and file.parts[:3] == ("tools", "artpipe", "capabilities") and len(file.parts) >= 5:
            by_kind[file.parts[3]].add(file)
    graph, direct, plugin, incidental = {}, defaultdict(set), defaultdict(set), defaultdict(set)
    specificity = {}
    for file, text in texts.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        deps = {dep for name in imports(file, tree) for dep in by_name.get(name, ())} - {file}
        graph[file] = deps
        if file in tests:
            specificity[file] = len(deps & modules)
            for dep in deps & modules:
                direct[dep].add(file)
            kinds = set(plugin_names(tree))
            if file.stem.startswith("test_capability_"):
                kinds.add(file.stem.removeprefix("test_capability_"))
            for kind in kinds:
                for dep in by_kind.get(kind, ()):
                    plugin[dep].add(file)
    for file in tests:
        for via in graph.get(file, ()):
            for dep in graph.get(via, set()) & modules:
                if file not in direct[dep]:
                    incidental[dep].add(file)
    return direct, plugin, incidental, specificity


GROUPS = ("plan", "run", "status", "config", "contract", "edit", "visual", "review", "rest", "dev tools")


def priority(path):
    stem = path.stem
    if path.parts[:2] == ("tools", "dev"):
        return 9
    if stem in {"plan", "main", "registry", "looklock", "steer"}:
        return 0
    if stem in {"run", "runs", "execution", "step_cache", "job_queue", "broker", "broker_runner"}:
        return 1
    if stem in {"health", "acceptance", "handoffs", "artifacts", "art_store", "residency", "capacity"}:
        return 2
    if stem in {"art_config", "paths", "installation", "model_profiles"} or stem.startswith("setup_"):
        return 3
    if stem == "contract":
        return 4
    if "edit" in stem:
        return 5
    if stem in {"visual", "inspect_checks", "image_inspect", "design_views"}:
        return 6
    return 7 if "review" in stem else 8


def sample(items, size, rng):
    """Allocate proportionally, with one per operator whenever the budget allows."""
    groups = defaultdict(list)
    for mutant in items:
        groups[mutant.operator].append(mutant)
    operators = sorted(groups)
    rng.shuffle(operators)
    quota = dict.fromkeys(operators, 0)
    if size >= len(operators):
        quota = dict.fromkeys(operators, 1)
    for _ in range(size - sum(quota.values())):
        eligible = [op for op in operators if quota[op] < len(groups[op])]
        op = max(eligible, key=lambda key: size * len(groups[key]) - quota[key] * len(items))
        quota[op] += 1
    chosen = [row for op in operators for row in rng.sample(groups[op], quota[op])]
    return sorted(chosen, key=lambda row: row.start)


class Schedule:
    """Daily local-time worker limits (and nice levels) from entries such as 08:00=14,23:00=2/19."""

    def __init__(self, text=""):
        self.entries = {}
        for entry in text.split(",") if text else ():
            match = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)=([1-9]\d*)(?:/(1?\d))?", entry.strip())
            if not match:
                raise ValueError("--jobs-schedule needs HH:MM=N or HH:MM=N/NICE entries (nice 0-19) separated by commas")
            hour, minute, limit = map(int, match.groups()[:3])
            at = hour * 60 + minute
            if at in self.entries or limit > mutate.BATCH_MAX_JOBS:
                raise ValueError(f"Schedule times must be unique and jobs at most {mutate.BATCH_MAX_JOBS}")
            self.entries[at] = (limit, int(match[4] or 0))
        self.changes = sorted(self.entries)

    def limits(self, jobs, start, seconds):
        """(workers, nice) for a module that starts at `start` and is expected to run `seconds`: the lowest
        limit and highest nice level in force at any local minute of that window (midnight and clock
        changes included), so a module never runs into a quieter period with more workers."""
        if not self.changes:
            return jobs, 0
        end = start + min(max(0.0, seconds), 86_400)
        cap, nice = jobs, 0
        for instant in [start, *range((int(start) // 60 + 1) * 60, int(end) + 1, 60)]:
            clock = time.localtime(instant)
            limit, level = self.entries[self.changes[bisect_right(self.changes, clock.tm_hour * 60 + clock.tm_min) - 1]]
            cap, nice = min(cap, limit), max(nice, level)
        return cap, nice


def module_seconds(row, jobs, timeout):
    """Expected wall time of one planned module with `jobs` workers, one test timeout included."""
    clean = row.get("test_seconds", 0)
    mutants = max(0.0, row.get("est_worker_seconds", clean) - clean)
    timeout = timeout or max(mutate.MIN_TIMEOUT, mutate.FACTOR * clean)
    return clean + mutants / max(1, min(jobs, len(row.get("ids", ())) or 1)) + timeout


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(args, root):
    if args.max < 1 or args.budget <= 0 or not math.isfinite(args.budget):
        raise ValueError("Max mutants and budget must be positive and finite")
    if not 1 <= args.jobs <= mutate.BATCH_MAX_JOBS:
        raise ValueError(f"Jobs must be between 1 and {mutate.BATCH_MAX_JOBS}")
    dest = output_path(root, args.out)
    files = mutate.listed(root)
    python_files = {file for file in files if file.suffix == ".py"}
    modules = {file for file in python_files if source_file(file)}
    requested = ({mutate.relative(root, mutate.caller_dir(), (name,), "module") for name in args.module}
                 if args.module else modules)
    if not requested <= modules:
        raise ValueError("Plan modules must be tracked Python sources under tools/artpipe or tools/dev, or art.py")
    tests = {file for file in python_files if test_file(file)}
    texts = {file: (root / file).read_text(encoding="utf-8") for file in sorted(python_files)}
    direct, plugin, incidental, specificity = test_map(modules, texts, tests)
    timings = read_json(caller_path(args.timings)) if args.timings else {}

    def duration(test):
        value = timings.get(test.as_posix(), timings.get(test.stem, 1.0))
        if isinstance(value, dict):
            value = value.get("seconds", 1.0) if value.get("code", 0) == 0 else 1.0
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid clean-run duration for {test}")
        return value

    rows = []
    for file in sorted(requested):
        rank = priority(file)
        row = {"module": file.as_posix(), "rank": rank, "group": GROUPS[rank],
               "lines": len(texts[file].splitlines()),
               "test_map": {"direct": sorted(p.as_posix() for p in direct[file]),
                            "plugin": sorted(p.as_posix() for p in plugin[file]),
                            "incidental": sorted(p.as_posix() for p in incidental[file])}}
        rows.append(row)
        candidates = direct[file] | plugin[file] or incidental[file]
        if not candidates:
            row["skip"] = "no tests in the static map"
            continue
        try:
            mutants = mutate.mutants(texts[file])
        except SyntaxError as exc:
            row["skip"] = f"source does not parse: {exc.msg}"
            continue
        if not mutants:
            row["skip"] = "no mutants"
            continue
        selected, seconds = [], 0.0
        key = file.parts[3] if len(file.parts) >= 5 and file.parts[2] == "capabilities" else file.stem
        ordered = sorted(candidates, key=lambda test: (test.stem not in {f"test_{key}", f"test_capability_{key}"},
                         test not in direct[file], specificity[test], duration(test), test))
        for test in ordered:
            if selected and (len(selected) >= 15 or seconds + duration(test) > (60 if rank <= 4 else 30)):
                continue
            selected.append(test.as_posix())
            seconds += duration(test)
        per_mutant = seconds + 0.35 + 0.03 * max(mutate.MIN_TIMEOUT, mutate.FACTOR * seconds)
        size = min(len(mutants), args.max, max(0, math.floor((args.budget - seconds) / per_mutant)))
        row.update(tests=selected, test_seconds=seconds, mutants_total=len(mutants),
                   operators=dict(Counter(mutant.operator for mutant in mutants)))
        if not size:
            row["skip"] = "budget too small for a clean run and one mutant"
            continue
        chosen = sample(mutants, size, random.Random(f"{args.seed}:{file.as_posix()}"))
        row.update(ids=[mutant.id for mutant in chosen],
                   sampled_operators=dict(Counter(mutant.operator for mutant in chosen)),
                   est_worker_seconds=round(seconds + size * per_mutant, 2),
                   est_wall_seconds=round(seconds + size * per_mutant / min(size, args.jobs), 2))
    rows.sort(key=lambda row: (row["rank"], -row["lines"], row["module"]))
    estimate = round(sum(row.get("est_wall_seconds", 0) for row in rows), 2)
    data = {"version": 1, "checkout": fingerprint(root, files), "seed": args.seed, "max": args.max,
            "budget": args.budget, "estimate_jobs": args.jobs, "est_wall_seconds": estimate, "modules": rows}
    mutate.write_json(dest, data)
    return {"ok": True, "plan": str(dest), "modules": len(rows), "runnable": sum("skip" not in row for row in rows),
            "sampled": sum(len(row.get("ids", ())) for row in rows), "est_wall_seconds": estimate}


def load_plan(path):
    data = read_json(path)
    if data.get("version") != 1 or not isinstance(data.get("modules"), list):
        raise ValueError("Unsupported mutation plan")
    seen = set()
    for row in data["modules"]:
        module = Path(row["module"])
        if (module.is_absolute() or ".." in module.parts or module.suffix != ".py"
                or not source_file(module) or module in seen):
            raise ValueError(f"Invalid or duplicate plan module: {module}")
        seen.add(module)
        if "skip" not in row and (not row.get("tests") or not row.get("ids")):
            raise ValueError(f"{module} needs planned tests and mutant IDs")
    key = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data, path.parent / "results" / key[:16]


def result_path(directory, row):
    return directory / (row["module"] + ".json")


def batch(args, root):
    import fcntl
    import os

    schedule = Schedule(args.jobs_schedule)
    jobs = args.jobs if args.jobs is not None else max((limit for limit, _ in schedule.entries.values()),
                                                       default=mutate.MAX_JOBS)
    if not 1 <= jobs <= mutate.BATCH_MAX_JOBS:
        raise ValueError(f"Jobs must be between 1 and {mutate.BATCH_MAX_JOBS}")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        raise ValueError("Timeout must be positive finite seconds")
    data, directory = load_plan(caller_path(args.plan))
    rows = [row for row in data["modules"] if "skip" not in row]
    paths = [output_path(root, result_path(directory, row)) for row in rows]
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    paused = False

    def pause(signum, frame):
        nonlocal paused
        if paused:
            raise KeyboardInterrupt
        paused = True

    previous = {}
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This mutation plan already has an active batch") from None
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, pause)
        files = mutate.listed(root)
        with tempfile.TemporaryDirectory(prefix="artpipe-mutate-snapshot-") as temp:
            snapshot = mutate.copy_tree(root, Path(temp), files)
            if fingerprint(snapshot, files) != data["checkout"]:
                raise ValueError("Tracked files differ from the plan. Restore them or make a new plan.")
            for row, path in zip(rows, paths):
                if paused:
                    break
                if path.exists():
                    continue
                # The schedule is read only here, between modules, so one module runs under one setting.
                # Fewer workers make the module longer, so narrow the limit until the window stops growing.
                now = time.time()
                cap, nice = schedule.limits(jobs, now, 0)
                while True:
                    fewer, nice = schedule.limits(jobs, now, module_seconds(row, cap, args.timeout))
                    if fewer == cap:
                        break
                    cap = fewer
                result = mutate.run_module(snapshot, files, Path(row["module"]), [Path(test) for test in row["tests"]],
                                           cap, args.timeout, ids=set(row["ids"]), nice=nice, boundary=True)
                if result.get("code") == "interrupted":
                    break
                mutate.write_json(path, result)
    except KeyboardInterrupt:
        paused = True
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(fd)
    done = [read_json(path) for path in paths if path.exists()]
    return {"ok": True, "results": str(directory), "completed": len(done), "pending": len(rows) - len(done),
            "paused": paused and len(done) < len(rows),
            "not_scorable": sum(result["score"] is None for result in done)}


def report(args, root):
    from mutate_report import generate

    path = caller_path(args.plan)
    data, directory = load_plan(path)
    dest = caller_path(args.out) if args.out else path.parent
    paths = {name: output_path(root, dest / name) for name in ("SURVIVORS.md", "triage_queue.json", "USEFULNESS.md")}
    results = [(row, read_json(result_path(directory, row))) for row in data["modules"]
               if "skip" not in row and result_path(directory, row).is_file()]
    if any(result["score"] is not None for _, result in results):
        if fingerprint(root, mutate.listed(root)) != data["checkout"]:
            raise ValueError("Tracked files differ from the plan. Restore them to generate the report.")
    return generate(root, data, results, paths)
