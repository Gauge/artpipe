"""Mutation testing for one module: run the named tests against copies that each hold one mutation."""

import ast
from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import NamedTuple

JOBS = 2
MAX_JOBS = 8
BATCH_MAX_JOBS = 14
MIN_TIMEOUT = 20.0
FACTOR = 3.0
CLEAN = 600.0  # the clean run has no measurement to scale from, so it gets a generous cap
# The runtime home keeps these beside the checkout; `.git`, `.venv` and caches are never source.
TOP = {"comfyui", "data", "input", "models", "output", "packages"}
ALWAYS = {".git", ".venv", "__pycache__"}
LOGGERS = {"log", "logger", "logging"}
# The operator text each node carries, and what the operator becomes when it is swapped.
NODE_OP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=",
           ast.In: "in", ast.NotIn: "not in", ast.Is: "is", ast.IsNot: "is not", ast.And: "and", ast.Or: "or"}
SWAP = {"==": "!=", "!=": "==", "<": "<=", "<=": "<", ">": ">=", ">=": ">", "in": "not in", "not in": "in",
        "is": "is not", "is not": "is", "and": "or", "or": "and", "+": "-", "-": "+", "*": "/", "/": "*"}
MATH = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
TESTS = "eval/artpipe"  # where the project keeps its test modules


def add_arguments(cmd):
    from mutate_campaign import add_options

    sub = cmd.add_subparsers(dest="action")
    for name, help_text in (("plan", "map tests and sample mutants"), ("batch", "run or resume a plan"),
                            ("report", "summarize completed results")):
        action = sub.add_parser(name, help=help_text, allow_abbrev=False)
        add_options(name, action)
    cmd.add_argument("--module", metavar="PATH", help="the module to mutate")
    cmd.add_argument("--tests", metavar="NAMES",
                     help="comma-separated test module names or paths, all in one directory")
    cmd.add_argument("--jobs", type=int, default=JOBS, metavar="N",
                     help=f"parallel workers (default {JOBS}, never more than {MAX_JOBS})")
    cmd.add_argument("--timeout", type=float, metavar="SECONDS",
                     help="per-mutant limit; the default is three times the clean run, at least 20 s")
    cmd.add_argument("--max", type=int, metavar="N", help="run only the first N mutants, for a quick pass")
    cmd.add_argument("--lines", metavar="A-B", help="only mutants on lines A to B")
    cmd.add_argument("--ids", metavar="M1,M2", help="run these mutant IDs")
    cmd.add_argument("--out", metavar="PATH",
                     help="write the JSON to PATH and the markdown summary to PATH.md")


class Mutant(NamedTuple):
    id: str
    line: int
    column: int
    operator: str
    original: str
    replacement: str
    start: int
    end: int

    def apply(self, source):
        return source[:self.start] + self.replacement + source[self.end:]


class _Source:
    """The module text with the offsets and operator tokens the mutants need."""

    def __init__(self, text):
        self.text = text
        self.lines = text.split("\n")
        self.starts = [0]
        for line in self.lines[:-1]:
            self.starts.append(self.starts[-1] + len(line) + 1)
        self.tokens = self._tokens()
        self.token_starts = [token[0] for token in self.tokens]

    def char(self, row, column):
        return self.starts[row - 1] + column

    def point(self, row, column):
        """Character offset of an ast position, which counts its column in UTF-8 bytes."""
        return self.starts[row - 1] + len(self.lines[row - 1].encode()[:column].decode("utf-8", "ignore"))

    def span(self, node):
        return self.point(node.lineno, node.col_offset), self.point(node.end_lineno, node.end_col_offset)

    def position(self, offset):
        index = bisect_right(self.starts, offset) - 1
        return index + 1, offset - self.starts[index] + 1

    def _tokens(self):
        import io
        import tokenize

        found = []
        for token in tokenize.generate_tokens(io.StringIO(self.text).readline):
            if token.type in (tokenize.OP, tokenize.NAME):
                found.append((self.char(*token.start), self.char(*token.end), token.string))
        return found

    def token(self, low, high, wanted):
        """The operator token between two operand spans, so a comment is never mistaken for it."""
        for index in range(bisect_left(self.token_starts, low), len(self.tokens)):
            start = self.tokens[index][0]
            if start >= high:
                return None
            if start < low:
                continue
            for last in range(index + 1, min(index + 3, len(self.tokens) + 1)):
                if self.tokens[last - 1][1] > high:
                    break
                if " ".join(item[2] for item in self.tokens[index:last]) == wanted:
                    return start, self.tokens[last - 1][1], wanted
        return None


def logged(call):
    name = call.func
    while isinstance(name, ast.Attribute):
        name = name.value
    return isinstance(name, ast.Name) and name.id in LOGGERS


def main_block(node):
    test = node.test
    return (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__"
            and len(test.ops) == 1 and isinstance(test.comparators[0], ast.Constant)
            and isinstance(test.comparators[0].value, str))


def skipped(tree, text):
    """Ranges no operator touches: docstrings, logging calls, annotations and the main block."""
    spans = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and logged(node):
            spans.append(text.span(node))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                spans.append(text.span(first))
        if isinstance(node, ast.If) and main_block(node):
            spans.append(text.span(node))
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            spans.append(text.span(node.annotation))
        if isinstance(node, ast.arg) and node.annotation is not None:
            spans.append(text.span(node.annotation))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            spans.append(text.span(node.returns))
    return spans


def edits(node, text, fstrings):
    """Yield (start, end, replacement, operator) for every mutation this node suggests."""
    if isinstance(node, ast.Compare):
        left = text.span(node.left)
        for index, op in enumerate(node.ops):
            right = text.span(node.comparators[index])
            found = text.token(left[1], right[0], NODE_OP[type(op)])
            if found:
                yield found[0], found[1], SWAP[found[2]], "compare"
            left = right
    elif isinstance(node, ast.BoolOp):
        left = text.span(node.values[0])
        for value in node.values[1:]:
            right = text.span(value)
            found = text.token(left[1], right[0], NODE_OP[type(node.op)])
            if found:
                yield found[0], found[1], SWAP[found[2]], "logic"
            left = right
    elif isinstance(node, ast.BinOp) and type(node.op) in MATH:
        found = text.token(text.span(node.left)[1], text.span(node.right)[0], MATH[type(node.op)])
        if found:
            yield found[0], found[1], SWAP[found[2]], "arithmetic"
    elif isinstance(node, (ast.If, ast.While)):
        low, high = text.span(node.test)
        yield low, high, f"not ({text.text[low:high]})", "negate"
    elif isinstance(node, ast.Constant):
        low, high = text.span(node)
        if isinstance(node.value, bool):
            yield low, high, "False" if node.value else "True", "boolean"
        elif isinstance(node.value, (int, float)) and abs(node.value) < float("inf"):
            yield low, high, repr(node.value + 1), "number"
        elif isinstance(node.value, str) and node.value and id(node) not in fstrings:
            yield low, high, '""', "string"
    elif isinstance(node, ast.Return) and node.value is not None:
        low, high = text.span(node.value)
        yield low, high, "None", "return"
    elif isinstance(node, ast.Raise):
        low, high = text.span(node)
        yield low, high, "pass", "raise"
    elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and not logged(node.value):
        low, high = text.span(node)
        yield low, high, "pass", "delete_call"
    elif isinstance(node, ast.Subscript):
        index = node.slice
        if isinstance(index, ast.Slice):
            if index.upper is not None:
                low, high = text.span(index.upper)
                yield low, high, f"{text.text[low:high]} - 1", "slice"
        elif isinstance(index, ast.Name):
            low, high = text.span(index)
            yield low, high, f"{index.id} + 1", "slice"


def mutants(source):
    """Every mutation the operators suggest, in line order, each as one edit of the source text."""
    tree = ast.parse(source)
    text = _Source(source)
    skip = skipped(tree, text)
    # An f-string literal part spans no delimiters of its own, so replacing it can cut the string in half.
    fstrings = {id(part) for joined in ast.walk(tree) if isinstance(joined, ast.JoinedStr)
                for part in joined.values if isinstance(part, ast.Constant)}
    found = {}
    for node in ast.walk(tree):
        for low, high, replacement, operator in edits(node, text, fstrings):
            if replacement != source[low:high] and not any(low < end and start < high for start, end in skip):
                found[(low, high, replacement)] = (low, high, replacement, operator)
    rows = []
    for index, (low, high, replacement, operator) in enumerate(
            sorted(found.values(), key=lambda edit: (edit[0], edit[3], edit[2])), 1):
        line, column = text.position(low)
        rows.append(Mutant(f"M{index}", line, column, operator, source[low:high], replacement, low, high))
    return rows


def listed(root):
    """Regular tracked files in this checkout, with runtime trees excluded."""
    top = subprocess.run(["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode or Path(top.stdout.strip()).resolve() != root:
        raise ValueError("Mutation testing requires the root of a Git checkout")
    names = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached"],
                           capture_output=True, check=True).stdout
    paths = {Path(name) for name in os.fsdecode(names).split("\0") if name}
    return sorted(path for path in paths if path.parts[0] not in TOP | ALWAYS
                  and (root / path).resolve() == root / path and (root / path).is_file())


def copy_tree(root, folder, files):
    """One throwaway copy of the tree the tests need, so the checkout is never written."""
    for name in files:
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, dest, follow_symlinks=False)
    return folder


def sandbox(root, folders, files):
    folder = Path(tempfile.mkdtemp(prefix="artpipe-mutate-")).resolve()
    folders.append(folder)
    return copy_tree(root, folder, files)


def write_mutant(folder, module, text):
    """Write into the copy only: a symlinked file or folder there must not carry the write back out."""
    dest = folder / module
    if not dest.parent.resolve().is_relative_to(folder):
        raise ValueError(f"{module} resolves outside the throwaway copy; refusing to write it")
    dest.unlink(missing_ok=True)
    dest.write_text(text, encoding="utf-8")


def runner_env(folder):
    """The copy as the whole project: imports, runtime home, scratch and Git discovery stay inside it."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(folder / part) for part in ("tools/artpipe", "tools/dev", "."))
    scratch = folder / "data/artpipe/tmp"
    scratch.mkdir(parents=True, exist_ok=True)
    # The launcher's ARTPIPE_HOME names the real runtime and its TMPDIR the real checkout's scratch;
    # a mutant must write neither, and Git must not find the checkout above a copy inside it.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR", "ARTPIPE_CALLER_CWD",
                "PYTHONPYCACHEPREFIX", "ARTPIPE_TEST_COMFY_PORT"):
        env.pop(key, None)
    env.update(ARTPIPE_HOME=str(folder), ARTPIPE_PYTHON=sys.executable, TMPDIR=str(scratch),
               TEMP=str(scratch), TMP=str(scratch), GIT_CEILING_DIRECTORIES=str(folder.parent),
               XDG_CACHE_HOME=str(scratch), HF_HOME=str(scratch), TORCH_HOME=str(scratch),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


class TestSlots:
    """At most `jobs` test processes at once, each at the given nice level."""

    def __init__(self, jobs, nice=0):
        self.jobs = jobs
        self.nice = nice
        self.live = set()
        self.condition = threading.Condition()
        self.stopped = False

    @contextmanager
    def start(self, argv, folder, env, timeout):
        with self.condition:
            while not self.stopped and len(self.live) >= self.jobs:
                self.condition.wait(timeout=1)
            if self.stopped:
                yield None
                return
            prefix = ["nice", "-n", str(self.nice)] if self.nice else []
            proc = subprocess.Popen([*prefix, *argv], cwd=folder, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            self.live.add(proc)
        try:
            with proc:
                yield proc
        finally:
            with self.condition:
                self.live.discard(proc)
                self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopped = True
            for proc in self.live:
                kill_group(proc)
            self.condition.notify_all()


# Use unittest's case identities, including inherited methods and subtests.
# Standard failure headings vary across Python versions and can include fixture failures.
UNITTEST = """
import json
import sys
import unittest

path = sys.argv.pop(1)
seen = set()

class Result(unittest.TextTestResult):
    def startTest(self, test):
        super().startTest(test)
        seen.add(test.id())

program = unittest.main(module=None, testRunner=unittest.TextTestRunner(resultclass=Result), exit=False)
result = program.result
failed = {getattr(test, "test_case", test).id() for test, _ in result.failures + result.errors}
failed.update(test.id() for test in result.unexpectedSuccesses)
skipped = {test.id() for test, _ in result.skipped}
# A failing setUpClass or setUpModule reports a holder, not a case: the tests saw the change there.
fixtures = {test.id() for test, _ in result.errors if isinstance(test, unittest.suite._ErrorHolder)}
with open(path, "w", encoding="utf-8") as stream:
    json.dump({"cases": sorted(seen - skipped), "failed": sorted(failed), "fixtures": sorted(fixtures)}, stream)
sys.exit(not result.wasSuccessful())
"""


def run_tests(python, names, folder, env, timeout, slots):
    """Run the tests in a process group of their own, so a timeout or Ctrl-C ends every process they start."""
    path = Path(env["TMPDIR"]) / "unittest-result.json"
    path.unlink(missing_ok=True)
    timed_out = False
    argv = [python, "-B", "-s", "-c", UNITTEST, str(path), *names]
    with slots.start(argv, folder, env, timeout) as proc:
        if proc is None:
            return None
        started = time.monotonic()
        try:
            try:
                output = proc.communicate(timeout=timeout)[0]
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_group(proc)
                try:
                    output = proc.communicate(timeout=5)[0]
                except subprocess.TimeoutExpired:  # a process that left the group still holds the pipe
                    output = b""
        except BaseException:
            kill_group(proc)
            raise
    result = dict(code=None if timed_out else proc.returncode, seconds=round(time.monotonic() - started, 3),
                  output=(output or b"").decode("utf-8", "replace"))
    if timed_out:
        result["timed_out"] = True
    elif path.is_file():
        result.update(json.loads(path.read_text(encoding="utf-8")))
    return result


def classify(result):
    """A mutant that never reached a test could not be judged, so it is an error, not a kill."""
    if result.get("timed_out"):
        return "timeout"
    if not result["code"] and result.get("cases"):
        return "survived"
    if any(test.startswith("unittest.loader._FailedTest.") for test in result.get("failed", ())):
        return "error"
    if set(result.get("cases", ())) & set(result.get("failed", ())) or result.get("fixtures"):
        return "killed"
    return "error"


def relative(root, caller, names, label):
    """The first named path that exists, read against the caller's directory and then the checkout."""
    for base in (caller, root):
        for name in names:
            candidate = base / Path(name).expanduser()
            if candidate.is_file():
                try:
                    return candidate.resolve().relative_to(root)
                except ValueError:
                    raise ValueError(f"{label} is outside the checkout: {candidate}") from None
    raise ValueError(f"No {label} named {names[0]} under {caller} or {root}")


def test_names(name):
    """A bare test name is a module in the test folder as well as a path the caller can name."""
    return (name,) if "/" in name or name.endswith(".py") else (name + ".py", f"{TESTS}/{name}.py")


def tracked(root, rel):
    return not subprocess.run(["git", "--literal-pathspecs", "-C", str(root), "ls-files", "--error-unmatch", "--", rel],
                              capture_output=True).returncode


def target(root, caller, path):
    """Where a report path lands, and why it may not be written there (None when it is safe)."""
    dest = Path(path).expanduser()
    dest = dest if dest.is_absolute() else caller / dest
    for name in (dest, Path(str(dest) + ".md")):
        for path in {Path(os.path.abspath(name)), name.resolve()}:
            if not path.is_relative_to(root):
                continue
            rel = path.relative_to(root).as_posix()
            if rel == "docs" or rel.startswith("docs/"):
                return name, (f"refusing to write the mutation report to {rel}: that is a page, not a report; "
                              "name a new file outside docs/")
            if rel == ".git" or rel.startswith(".git/") or tracked(root, rel):
                return name, f"refusing to write the mutation report to {rel}: choose a path outside Git files"
    return dest, None


def lines_spec(value):
    if not (found := re.fullmatch(r"(\d+)-(\d+)", value.strip())) or int(found[2]) < int(found[1]):
        raise ValueError("--lines needs A-B with B at or after A")
    return int(found[1]), int(found[2])


def summary(report):
    counts = report["counts"]
    text = [f"# Mutation report: {report['module']}", "",
            f"Tests: {', '.join(report['tests'])}. Clean run {report['clean_seconds']} s; per-mutant limit "
            f"{report['timeout_seconds']} s over {report['jobs']} workers.",
            f"{counts['total']} mutants: {counts['killed']} killed, {counts['survived']} survived, "
            f"{counts['timeout']} timed out and {counts['error']} failed to import. A timeout counts as a kill and "
            f"an import error is left out of both sides of the score.",
            f"Score {report['score']} = (killed + timeouts) / (total - errors).", ""]
    if report["survivors"]:
        text += ["## Survivors", ""]
        text += [f"- {row['id']} line {row['line']} column {row['column']} `{row['operator']}`: `{row['original']}` "
                 f"to `{row['replacement']}`" for row in report["survivors"]]
        text.append("")
    return "\n".join(text)


def caller_dir():
    return Path(os.environ.get("ARTPIPE_CALLER_CWD") or Path.cwd()).resolve()


def atomic_text(path, text):
    """Publish a completed file in one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, data):
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def command(args, root=None):
    if root is None:
        from paths import code_root

        root = code_root
    root = Path(root).resolve()
    if action := getattr(args, "action", None):
        from mutate_campaign import batch, plan, report

        return {"plan": plan, "batch": batch, "report": report}[action](args, root)
    if not args.module or not args.tests:
        raise ValueError("Single-module mutation needs --module and --tests")
    caller = caller_dir()
    if args.jobs < 1:
        raise ValueError("Jobs must be positive")
    if args.max is not None and args.max < 1:
        raise ValueError("Max mutants must be positive")
    module = relative(root, caller, (args.module,), "module")
    names = [name.strip() for name in args.tests.split(",") if name.strip()]
    if not names:
        raise ValueError("--tests needs at least one test module")
    tests = sorted({relative(root, caller, test_names(name), "test") for name in names})
    if len({path.parent for path in tests}) != 1:
        raise ValueError("Every test module must live in one directory")
    ids = getattr(args, "ids", None)
    if ids is not None:
        ids = {value.strip() for value in ids.split(",")}
    out = None
    if args.out:
        out, why = target(root, caller, args.out)
        if why:
            raise ValueError(why)
    result = run_module(root, listed(root), module, tests, min(args.jobs, MAX_JOBS), args.timeout,
                        ids=ids, lines=args.lines, maximum=args.max)
    if out is not None and result.get("code") != "interrupted":
        if result["ok"]:
            atomic_text(Path(str(out) + ".md"), summary(result))
        write_json(out, result)
        result["out"] = {"json": str(out)}
        if result["ok"]:
            result["out"]["markdown"] = str(out) + ".md"
    return result


def run_module(root, files, module, tests, jobs, timeout_limit=None, *, ids=None, lines=None,
               maximum=None, nice=0, boundary=False):
    if timeout_limit is not None and (not math.isfinite(timeout_limit) or timeout_limit <= 0):
        raise ValueError("Timeout must be positive finite seconds")
    available = set(files)
    if module not in available or not tests or any(test not in available for test in tests):
        raise ValueError("The module and tests must be regular tracked files")
    source = (root / module).read_text(encoding="utf-8")
    found = mutants(source)
    if ids is not None:
        if unknown := ids - {mutant.id for mutant in found}:
            raise ValueError("Unknown mutant IDs: " + ", ".join(sorted(unknown)))
        found = [mutant for mutant in found if mutant.id in ids]
    if lines:
        low, high = lines_spec(lines)
        found = [mutant for mutant in found if low <= mutant.line <= high]
    if maximum is not None:
        found = found[:maximum]
    workers = min(jobs, max(1, len(found)))
    slots = TestSlots(workers, nice)
    folders, groups = [], {}
    for test in tests:
        groups.setdefault(test.parent, []).append(test.stem)
    lock = threading.Lock()

    def execute(folder, timeout):
        env = runner_env(folder)
        for directory, names in groups.items():
            result = run_tests(sys.executable, names, folder / directory, env, timeout, slots)
            if result is None:
                return
            if directory != Path(TESTS):
                for key in ("cases", "failed", "fixtures"):
                    # Keep unittest loader identities recognizable when classifying import errors.
                    if key in result:
                        result[key] = [case if case.startswith("unittest.loader._FailedTest.") else
                                       f"{directory.as_posix()}:{case}" for case in result[key]]
            yield result

    def worker(batch):
        with lock:
            if slots.stopped:
                return
            folder = sandbox(root, folders, files)
        for mutant in batch:
            if slots.stopped:
                break
            write_mutant(folder, module, mutant.apply(source))
            runs = [(classify(run), run) for run in execute(folder, timeout)]
            if slots.stopped:
                break
            statuses = {status for status, _ in runs}
            status = next(name for name in ("killed", "timeout", "error", "survived") if name in statuses)
            killed_by = sorted({case for kind, run in runs if kind == "killed"
                                for case in set(run["failed"]) & set(run["cases"]) | set(run.get("fixtures", ()))})
            cases = {case for kind, run in runs if kind in ("killed", "survived") for case in run["cases"]}
            results.append((mutant, status, round(sum(run["seconds"] for _, run in runs), 3), killed_by, cases))

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    previous = (signal.signal(signal.SIGTERM, interrupt) if not boundary
                and threading.current_thread() is threading.main_thread() else None)
    report = {"module": module.as_posix(), "tests": [path.as_posix() for path in tests]}
    results = []
    try:
        clean_dir = sandbox(root, folders, files)
        clean_results = list(execute(clean_dir, timeout_limit or CLEAN))
        seconds = round(sum(run["seconds"] for run in clean_results), 3)
        bad = [run for run in clean_results if run["code"] != 0 or not run.get("cases")]
        if bad:
            return report | {"ok": False, "code": "clean_run_failed", "type": "urn:artpipe:clean_run_failed",
                             "title": "Clean run failed", "status": "not_scorable", "score": None,
                             "error": "The selected tests must pass and run cases in the tracked-only copy.",
                             "failed_cases": sorted({case for run in bad for case in run.get("failed", ())}),
                             "detail": "\n".join(run["output"][-2000:] for run in bad),
                             "clean_seconds": seconds}
        timeout = timeout_limit or max(MIN_TIMEOUT, round(FACTOR * seconds, 2))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(worker, found[index::workers]) for index in range(workers) if found]
            for future in futures:
                future.result()
        except BaseException:
            slots.stop()
            raise
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    except KeyboardInterrupt:
        return {"ok": False, "code": "interrupted", "type": "urn:artpipe:interrupted", "title": "Interrupted",
                "error": "The run was interrupted and its throwaway copies were removed.",
                "detail": f"{len(results)} of {len(found)} mutants had finished.", "module": module.as_posix()}
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
    results.sort(key=lambda row: int(row[0].id[1:]))
    rows = [{"id": mutant.id, "line": mutant.line, "column": mutant.column, "operator": mutant.operator,
             "original": mutant.original, "replacement": mutant.replacement, "status": status,
             "killed_by": killed_by, "seconds": elapsed} for mutant, status, elapsed, killed_by, _ in results]
    counts = {"total": len(rows)}
    counts.update({status: sum(row["status"] == status for row in rows)
                   for status in ("killed", "survived", "timeout", "error")})
    judged = counts["total"] - counts["error"]
    return report | {"ok": True, "status": "scored" if judged else "not_scorable",
                     "test_cases": sorted({case for *_, cases in results for case in cases}),
                     "clean_seconds": seconds, "timeout_seconds": timeout,
                     "jobs": workers, "nice": nice, "counts": counts,
                     "score": round((counts["killed"] + counts["timeout"]) / judged, 4) if judged else None,
                     "survivors": [{key: row[key] for key in ("id", "line", "column", "operator", "original", "replacement")}
                                   for row in rows if row["status"] == "survived"],
                     "mutants": rows}
