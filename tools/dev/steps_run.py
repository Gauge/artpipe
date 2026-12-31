#!/usr/bin/env python3
"""The long check of steps 2 to 4: one figure through all of them, and every test of basemesh and charbase that needs the body. At most three at a time.

  python tools/dev/steps_run.py --out DIR              run it for the commit that is checked out, write DIR/steps-HASH.json
  python tools/dev/steps_run.py --out DIR --gate BASE  may this commit go out? Reads which files changed since BASE and needs that file when a step is among them

The body archive comes from this checkout or from the installation in ARTPIPE_CANONICAL."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WATCHED = re.compile(r"^(tools/artpipe/capabilities/(greybody|undress|basemesh|charbase)/|tools/artpipe/six_steps\.py$|eval/artpipe/test_(steps_joined|capability_basemesh|charbase_outline|charbase_pieces)\.py$)")
LONGEST, SHARE = "test_steps_joined", 6
BODY = ("test_capability_basemesh", "test_charbase_outline", "test_charbase_pieces")

# one process of the check: runs the tests it is given and tells what became of them
CHILD = """
import json, sys, unittest
names = sys.argv[1:]
r = unittest.TextTestRunner(stream=sys.stderr).run(unittest.defaultTestLoader.loadTestsFromNames(names))
print("\\nRESULT " + json.dumps({"tests": r.testsRun, "failures": [[t.id(), why[-1500:]] if hasattr(t, "id") else [str(t), why[-1500:]] for t, why in r.failures + r.errors],
                                "skipped": [[t.id(), why] for t, why in r.skipped]}))
"""


def git(*words):
    return subprocess.run(["git", *words], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def touched(base):
    """the files of the steps that this commit changes against base"""
    return [p for p in git("diff", "--name-only", base, "HEAD").splitlines() if WATCHED.match(p)]


def gate(base, folder):
    head, files = git("rev-parse", "HEAD"), touched(base)
    if not files:
        return {"ok": True, "commit": head, "line": f"Steps 2 to 4: not touched since {base[:12]}, no long check needed."}
    path = folder / f"steps-{head}.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if done.get("ok") and done.get("commit") == head:
        return {"ok": True, "commit": head, "touched": files, "line": f"Steps 2 to 4: long check green on {head}, {done['tests']} tests in {done['seconds']} s."}
    why = f"{len(done['failures'])} tests failed there" if done.get("failures") else "it was not green" if done else "it has not run"
    return {"ok": False, "commit": head, "touched": files, "error": f"This commit changes steps 2 to 4 and the long check is missing for {head}: {why}.",
            "next": f"python tools/dev/steps_run.py --out {folder}"}


def parts():
    """the real run first, it is the longest; then the tests of the body in shares"""
    names, case = [], None
    for module in BODY:
        for line in (ROOT / f"eval/artpipe/{module}.py").read_text(encoding="utf-8").splitlines():
            if m := re.match(r"class (\w+)\(", line):
                case = m[1]
            elif m := re.match(r"    def (test_\w+)\(", line):
                names.append(f"{module}.{case}.{m[1]}")
    return [[LONGEST], *(names[i::SHARE] for i in range(SHARE))], 1 + len(names)


def one(names):
    tools = [str(ROOT / "eval/artpipe"), str(ROOT / "tools/artpipe")]
    env = {**os.environ, "ARTPIPE_TEST_STEPS": "1", "ARTPIPE_THREE_D": "1", "ARTPIPE_HOME": str(ROOT), "ARTPIPE_TESTS": str(ROOT), "PYTHONPATH": os.pathsep.join(tools), "CUDA_VISIBLE_DEVICES": "",
           **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")}
    begun = time.monotonic()
    done = subprocess.run([sys.executable, "-B", "-c", CHILD, *names], cwd=ROOT / "eval/artpipe", env=env, capture_output=True, text=True)
    said = done.stdout.rpartition("\nRESULT ")[2]
    out = json.loads(said) if done.returncode == 0 and said else {"tests": 0, "skipped": [], "failures": [[names[0], f"ended with {done.returncode}: {done.stderr[-1500:]}"]]}
    print(f"{names[0]}{f' and {len(names) - 1} more' if len(names) > 1 else ''}: {len(out['failures'])} failed, {time.monotonic() - begun:.0f} s", file=sys.stderr, flush=True)
    return out


def run(folder, jobs):
    if dirty := git("status", "--short"):
        raise SystemExit(f"Commit first, the result belongs to a commit:\n{dirty}")
    head, begun, (groups, count) = git("rev-parse", "HEAD"), time.monotonic(), parts()
    with ThreadPoolExecutor(min(3, max(1, jobs))) as pool:
        rows = list(pool.map(one, groups))
    out = {"commit": head, "tests": sum(r["tests"] for r in rows), "expected": count, "seconds": round(time.monotonic() - begun),
           "failures": [f for r in rows for f in r["failures"]], "skipped": [s for r in rows for s in r["skipped"]]}
    if (git("rev-parse", "HEAD"), git("status", "--short")) != (head, ""):
        out["failures"].append(["the checkout", "it changed while the check ran"])
    out["ok"] = not out["failures"] and not out["skipped"] and out["tests"] == count      # a skipped test is no passed test here
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"steps-{head}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="folder of the results")
    p.add_argument("--gate", metavar="BASE", help="only say whether this commit may go out")
    p.add_argument("--jobs", type=int, default=3, help="at most 3 at a time")
    args = p.parse_args()
    out = gate(args.gate, args.out) if args.gate else run(args.out, args.jobs)
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
