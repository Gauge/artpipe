"""Run headless Artpipe tasks in disposable worktrees. See docs/dev/AGENTEVAL.md."""

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TASKS = {p.stem: p for p in sorted((HERE / "tasks").glob("*.json"))}
DRIVERS = ("claude", "codex", "agy", "mock")
DEFAULT_TIMEOUT = 900


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def runtime():
    common = Path(git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    home = (ROOT / (os.environ.get("ARTPIPE_HOME") or common.parent)).resolve()
    for folder in ("comfyui/.venv", ".venv"):
        candidate = home / folder / "bin/python"
        if candidate.is_file():
            return home, str(candidate)  # Preserve the venv symlink.
    return home, sys.executable


@contextlib.contextmanager
def checkout(revision):
    tmp = ROOT / "data/artpipe/tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    # Let the temporary directory expire first. Git then removes only the
    # registration for this disposable checkout, even after a failed attempt.
    with contextlib.ExitStack() as cleanup, tempfile.TemporaryDirectory(dir=tmp, prefix="agent-") as parent:
        tree = Path(parent) / "repo"
        git("worktree", "add", "--quiet", "--detach", str(tree), revision)
        cleanup.callback(git, "worktree", "remove", str(tree))
        yield tree


def environment(tree, home, python, name):
    tmp = tree / "data/artpipe/tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    if not (tree / "tools/artpipe/paths.py").exists():
        # Before the runtime resolver, lock and model paths were checkout-relative.
        # A symlink for Kokoro would fail doctor()'s local path check.
        lock = home / "data/artpipe/render.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        (tmp.parent / "render.lock").symlink_to(lock)
        if name == "dialogue":
            folder = Path("models/voice/kokoro")
            (tree / folder).mkdir(parents=True)
            for leaf in ("model.onnx", "tokenizer.json", "af_heart.bin"):
                shutil.copyfile(home / folder / leaf, tree / folder / leaf)

    # Observe ./art at its /usr/bin/env bash entry point, before either version
    # of the launcher selects Python. Forward unrelated Bash calls unchanged.
    # A login shell can put pyenv's Python 3.10 ahead of the runtime again.
    bash = shlex.quote(shutil.which("bash") or "/bin/bash")
    bin_dir = tmp / "agent-bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "bash"
    trace = tmp / "art.log"
    wrapper.write_text(f"""#!/bin/sh
case "$1" in
    ./art|{shlex.quote(str(tree / 'art'))}) ;;
    *) exec {bash} "$@" ;;
esac
unset ARTPIPE_PYTHON
export PATH={shlex.quote(str(Path(python).parent))}:"$PATH" CUDA_VISIBLE_DEVICES=
{bash} "$@"
status=$?
printf '%s %s\\n' "$status" "$2" >> {shlex.quote(str(trace))}
exit "$status"
""")
    wrapper.chmod(0o700)
    env = dict(os.environ, ARTPIPE_HOME=str(home), CUDA_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("ARTPIPE_PYTHON", None)
    env["PATH"] = os.pathsep.join((str(bin_dir), str(Path(python).parent), os.environ["PATH"]))
    return env


def assets(action, tree, python, name, sources=None):
    proc = subprocess.run([python, "-I", "-B", HERE / "agent_assets.py", action, tree, name],
                          input=json.dumps(sources), capture_output=True, text=True, cwd=ROOT)
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip().splitlines()[-1] if proc.stderr else "asset check failed")
    return json.loads(proc.stdout)


def command(driver, model, task, tree):
    choose = ["--model", model] if model else []
    prompt = task["prompt"]
    if driver == "codex":
        # Codex reads AGENTS.md natively.
        return ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config",
                "--disable", "multi_agent", "--sandbox", "workspace-write", *choose, prompt]
    instructions = (tree / "AGENTS.md").read_text()
    if driver == "claude":
        # CPU-only requests frequently cause Claude to repeat the empty CUDA
        # setting. Its permission matcher can treat that as a distinct command.
        cpu_runs = [f"Bash({prefix}CUDA_VISIBLE_DEVICES={empty} ./art {verb} *)"
                    for prefix in ("", "env ") for empty in ("", '""', "''", "-1")
                    for verb in ("doctor", "run", "make")]
        return ["claude", "-p", "--output-format", "stream-json", "--verbose",
                "--safe-mode", "--no-session-persistence", "--permission-mode", "acceptEdits",
                "--permission-prompts", "none", "--tools", "Bash,Read,Write,Edit,Glob,Grep",
                "--allowedTools", "Bash(./art *)", *cpu_runs, "--append-system-prompt", instructions,
                *choose, "--", prompt]
    if driver == "agy":
        return ["agy", "--output-format", "stream-json", "--mode", "accept-edits", "--sandbox",
                *choose, "-p", instructions + "\n\n" + prompt]
    # A fixed, local script exercises the same subprocess, trace and verification
    # path as the live drivers. Synthetic usage is deliberately constant.
    return [sys.executable, "-I", "-B", HERE / "agent_eval.py", "_mock", json.dumps(task)]


def scripted(task):
    actions = []
    if "broken" in task:
        actions.append(["plan", "input/broken.json"])
    actions.extend([["plan", json.dumps(task["mock"]), "--brief", "--save", "example"],
                    ["run", "data/artpipe/jobs/example.json"]])
    for i, args in enumerate(actions):
        proc = subprocess.run(["./art", *args], capture_output=True, text=True)
        print(json.dumps({"type": "item.completed", "item": {
            "type": "command_execution", "id": str(i), "command": shlex.join(["./art", *args]),
            "exit_code": proc.returncode, "aggregated_output": proc.stdout}}), flush=True)
    print(json.dumps({"type": "turn.completed",
                      "usage": {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 12}}))


def drive(argv, tree, env, timeout, *, work_clock=None):
    start = time.monotonic()
    with subprocess.Popen(argv, cwd=tree, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, start_new_session=True) as proc:
        try:
            if work_clock is None:
                out, err = proc.communicate(timeout=timeout)
            else:
                remaining = timeout
                while True:
                    try:
                        out, err = proc.communicate(timeout=min(.25, remaining))
                        break
                    except subprocess.TimeoutExpired as exc:
                        work = work_clock(time.monotonic() - start, exc.output or b"")
                        remaining = timeout - work
                        if remaining <= 0:
                            raise
        except BaseException as exc:
            # Stop agent-owned descendants before removing the checkout.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            out, err = proc.communicate()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            return out, err, "timeout", round(time.monotonic() - start, 2)
    return out, err, proc.returncode, round(time.monotonic() - start, 2)


def art_counts(trace):
    failed = retries = 0
    pending = set()
    verbs = []
    direct = []
    for row in trace.splitlines():
        status, _, verb = row.partition(" ")
        if verb.startswith("inprocess:"):
            verb = verb.removeprefix("inprocess:")
            direct.append(verb)
        else:
            verbs.append(verb)
        if verb in pending:
            retries += 1
            pending.remove(verb)
        if status != "0":
            failed += 1
            pending.add(verb)
    result = {"art_invocations": len(verbs), "art_failures": failed, "retries": retries, "art": verbs}
    if direct:
        result["in_process"] = direct
    return result


def direct_calls(command, output):
    """Recover direct Python calls that never launch ./art."""
    if "art.py" not in command and "runpy.run_path" not in command:
        return ""
    # Codex wraps commands as /bin/bash -lc '...'. Strip just that layer.
    with contextlib.suppress(ValueError):
        argv = shlex.split(command)
        if len(argv) == 3 and argv[1] in ("-c", "-lc"):
            command = argv[2]
    verbs = re.findall(r"(?:^|[;&|\n ]+)python3? (?:\./)?art\.py +([\w-]+)", command)
    if "runpy.run_path" in command:
        # A retry can re-enter main.py in a Python snippet without launching ./art.
        pattern = r"""sys\.argv\s*=\s*\[\s*["'](?:\./)?tools/artpipe/main\.py["']\s*,\s*["']([\w-]+)["']"""
        verbs.extend("inprocess:" + verb for verb in re.findall(pattern, command))
    results = re.findall(r'(?m)^\{.*?"ok"\s*:\s*(true|false)\b', output)
    return "".join(f"{int(ok == 'false')} {verb}\n" for verb, ok in zip(verbs, results))


def metrics(driver, output, trace=""):
    """Read completed events once. Claude separates cache writes/reads from new input."""
    stats = {"input_tokens": None, "cached_tokens": None, "output_tokens": None,
             "turns": 0, "tool_calls": 0, "failed_commands": 0}
    shell = {}
    messages = set()
    direct = ""
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            continue  # Some CLIs print startup warnings or a truncated last line.
        if not isinstance(event, dict):
            continue
        if driver == "agy":
            if event.get("event") == "step_update":
                step = event["step_update"]
                if step["step_type"] == "tool" and step["state"] == "DONE":
                    stats["tool_calls"] += 1
                    info = step.get("tool_info", {})
                    if step.get("tool_name") == "run_command":
                        stats["failed_commands"] += int(bool(info.get("error")))
                        command = info.get("parameters", {}).get("CommandLine", "")
                        direct += direct_calls(command, info.get("output", ""))
            elif event.get("event") == "result":
                result = event["result"]
                usage = result.get("usage", {})
                stats.update(turns=result.get("num_turns", 0), input_tokens=usage.get("input_tokens"),
                             cached_tokens=usage.get("cache_read_tokens"), output_tokens=usage.get("output_tokens"),
                             permission_denials=len(result.get("denied_actions", [])))
                if result.get("status") != "SUCCESS":
                    stats["driver_error"] = result.get("status")
            continue
        kind = event.get("type")
        usage = event.get("usage") or {}
        if kind == "turn.completed":
            stats["turns"] += 1
            for dest, source in (("input_tokens", "input_tokens"), ("cached_tokens", "cached_input_tokens"),
                                 ("output_tokens", "output_tokens")):
                if source in usage:
                    stats[dest] = (stats[dest] or 0) + usage[source]
        elif kind == "item.completed":
            item = event["item"]
            if item["type"] in ("command_execution", "mcp_tool_call", "file_change",
                                "web_search", "collab_tool_call", "dynamic_tool_call"):
                stats["tool_calls"] += 1
            if item["type"] == "command_execution":
                if item.get("exit_code") or item.get("status") == "failed":
                    stats["failed_commands"] += 1
                direct += direct_calls(item.get("command", ""), item.get("aggregated_output", ""))
        elif kind in ("assistant", "user"):
            message = event["message"]
            if kind == "assistant":
                messages.add(message.get("id", len(messages)))
                if message.get("model"):
                    stats["model"] = message["model"]
            for part in message.get("content", []):
                if not isinstance(part, dict):
                    continue
                if part["type"] == "tool_use":
                    stats["tool_calls"] += 1
                    if part["name"].lower() in ("bash", "run_command", "run_shell_command"):
                        shell[part["id"]] = part.get("input", {}).get("command", "")
                elif part["type"] == "tool_result" and part["tool_use_id"] in shell:
                    if part.get("is_error"):
                        stats["failed_commands"] += 1
                    direct += direct_calls(shell[part["tool_use_id"]], str(part.get("content", "")))
        elif kind == "result":
            stats["turns"] = event.get("num_turns", len(messages))
            cached = usage.get("cache_read_input_tokens", usage.get("cached_input_tokens"))
            if "input_tokens" in usage:
                stats["input_tokens"] = usage["input_tokens"]
                if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
                    stats["cache_creation_tokens"] = usage.get("cache_creation_input_tokens", 0)
                    stats["input_tokens"] += (cached or 0) + stats["cache_creation_tokens"]
            stats["cached_tokens"] = cached
            stats["output_tokens"] = usage.get("output_tokens")
            stats["permission_denials"] = len(event.get("permission_denials", []))
            if event.get("is_error"):
                stats["driver_error"] = event.get("subtype", "error")
        elif kind == "turn.failed":
            stats["driver_error"] = "turn.failed"
    if messages and not stats["turns"]:
        stats["turns"] = len(messages)
    stats.update(art_counts(trace + direct))
    return stats


def evaluate(driver, model, name, revision, timeout=DEFAULT_TIMEOUT, traces=None):
    task = json.loads(TASKS[name].read_text())
    row = {"task": name, "driver": driver, "model": model or "default", "pass": False}
    if driver != "mock" and shutil.which(driver) is None:
        return dict(row, blocked="CLI not installed")
    home, python = runtime()
    with checkout(revision) as tree:
        try:
            env = environment(tree, home, python, name)
            sources = assets("prepare", tree, python, name)
            argv = command(driver, model, task, tree)
            out, err, code, wall = drive(argv, tree, env, timeout)
        except (OSError, RuntimeError) as exc:
            return dict(row, blocked=str(exc).replace(str(tree), ".")[:180])
        if traces:
            traces.mkdir(parents=True, exist_ok=True)
            (traces / f"{driver}-{name}.jsonl").write_bytes(out)
            (traces / f"{driver}-{name}.stderr").write_bytes(err)
        trace = tree / "data/artpipe/tmp/art.log"
        row.update(exit=code, wall_s=wall, **metrics(driver, out, trace.read_text() if trace.exists() else ""))
        try:
            row.update(assets("verify", tree, python, name, sources))
        except RuntimeError as exc:
            row.update(blocked=str(exc).replace(str(tree), ".")[:180])
        if not row["pass"] and not row["tool_calls"]:
            if re.search(rb"not logged in|please (?:log|sign) in|authentication (?:required|failed)|"
                         rb"unauthorized|invalid api key|missing authentication", out + err, re.I):
                row["blocked"] = "driver authentication required"
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=DRIVERS, required=True, action="append")
    parser.add_argument("--model", action="append", default=[], metavar="DRIVER=NAME",
                        help="repeat per driver, or pass NAME when using one driver")
    parser.add_argument("--task", action="append", choices=TASKS, help="repeat to select tasks (default all)")
    parser.add_argument("--ref", default="main", help="commit or branch, resolved once")
    parser.add_argument("--timeout", default=DEFAULT_TIMEOUT, type=int, help="wall seconds per agent (default %(default)s)")
    parser.add_argument("--output", type=Path, help="checkpoint report here after each run")
    parser.add_argument("--traces", type=Path, help="save private raw CLI events locally for diagnosis")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("use a positive timeout")
    models = {}
    for choice in args.model:
        driver, sep, name = choice.partition("=")
        if not sep and len(args.driver) == 1:
            driver, name = args.driver[0], choice
        if driver not in args.driver or not name or driver in models:
            parser.error("specify --model DRIVER=NAME once per selected driver")
        models[driver] = name
    revision = git("rev-parse", "--verify", "--end-of-options", args.ref + "^{commit}")
    report = {"revision": revision, "runs": []}
    for name in args.task or TASKS:
        for driver in args.driver:
            print(f"{driver} {name} on {revision[:10]}", file=sys.stderr, flush=True)
            row = evaluate(driver, models.get(driver), name, revision, args.timeout, args.traces)
            report["runs"].append(row)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
    return 0 if all(row["pass"] for row in report["runs"]) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["_mock"]:
        scripted(json.loads(sys.argv[2]))
    else:
        sys.exit(main())
