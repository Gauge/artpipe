#!/usr/bin/env python3
"""Exercise the planning CLI in a read-only installation view, one caller at a time."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}")
CAP = 10
MAX_DOC = 18000
POLICY = """You are the Artpipe caller. This is planning only, and installation and setup are already handled.
Your tools are action=route (omit goal for the full catalogue, or set goal and optionally way),
action=describe (kind and optionally field),
action=read (path to a guide, optional start and end line numbers), action=plan (job JSON object, save a unique short name),
and action=doctor (job saved by plan). Use file paths exactly as supplied.
You may also return {"action":"done","job":"saved-name","verdict":"now|here|never","deliverable":"what the job will produce"}
or {"action":"ask","question":"one plain question or explanation for the user"}.
For a multi-step job, use the least runnable verdict from doctor. Read doctor before declaring done.
The user has authorized planning, including saving the job. Never run, install, configure, start or stop servers.
Do not invent assets or treat another tool as one of the allowed tools. You have at most ten tool calls.
Reply with one JSON object, no other text. A saved draft alone is not done."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def object_reply(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        _, _, text = text.partition("\n")
        text = text[:-3].strip()
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def valid_name(value):
    return isinstance(value, str) and NAME.fullmatch(value) is not None


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)


class Scratch:
    def __init__(self, source, runtime, installation, card, case_id, files):
        self.source = source
        self.runtime = runtime
        self.case_id = case_id
        self.files = set(files)
        self.jobs = {}
        # Use the installed path inside this mount namespace so absolute venv
        # links and model folder mappings continue to resolve. Only the scratch
        # backing directory is writable.
        overlay = Path("data/artpipe/comfy/comfyui.lock.json")
        shipped = source / "comfyui.lock.json"
        shutil.copy2(shipped, runtime / shipped.name)
        if (installation / overlay).is_file():
            target = runtime / overlay
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(installation / overlay, target)
        scratch = runtime / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        self.env = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8",
                    "HOME": str(installation), "ARTPIPE_HOME": str(installation),
                    "ARTPIPE_PYTHON": str(installation / "packages/cli/bin/python"),
                    "ARTPIPE_GPU_DEVICE": card, "PYTHONDONTWRITEBYTECODE": "1"}
        self.launch = ["bwrap", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev",
                       "--proc", "/proc", "--ro-bind", "/sys", "/sys",
                       "--bind", str(runtime), str(installation),
                       "--bind", str(scratch), str(source / "data/artpipe/tmp")]
        for leaf in ("models", "packages", "comfyui", "data/artpipe/comfy/python"):
            if not (installation / leaf).is_dir():
                continue
            (runtime / leaf).mkdir(parents=True, exist_ok=True)
            self.launch += ["--ro-bind", str(installation / leaf), str(installation / leaf)]
        self.launch += ["--chdir", str(source), str(source / "art")]

    def cli(self, *args):
        try:
            proc = subprocess.run([*self.launch, *args], env=self.env, capture_output=True,
                                  text=True, timeout=25, check=False)
            result = object_reply(proc.stdout)
            if not result:
                return {"ok": False, "error": "No CLI reply", "status": proc.returncode}
            return result
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "CLI timed out"}

    def guide(self, action):
        path = action.get("path")
        if not isinstance(path, str):
            return {"ok": False, "error": "Give a guide path from route or describe."}
        path = Path(path)
        if path.is_absolute() or ".." in path.parts or path.suffix != ".md":
            return {"ok": False, "error": "Guide must be a project-relative Markdown path."}
        target = (self.source / path).resolve()
        if not any(target.is_relative_to(self.source / folder) for folder in (
                "docs/artpipe", "docs/dev/blocks", "tools/artpipe/capabilities")) or not target.is_file():
            return {"ok": False, "error": "Guide not found. Use the path printed by route or describe."}
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        start = action.get("start", 1)
        end = action.get("end", len(lines))
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            return {"ok": False, "error": "Use positive start and end line numbers."}
        return {"ok": True, "path": path.as_posix(), "text": "".join(lines[start-1:end])[:MAX_DOC]}

    def act(self, obj):
        action = obj.get("action")
        if action == "route":
            goal = obj.get("goal")
            way = obj.get("way")
            if goal is None and way is None:
                return self.cli("route", "--full")
            if isinstance(goal, str) and not goal.startswith("-") and 0 < len(goal) <= 140:
                if way is None:
                    return self.cli("route", goal)
                if type(way) is int and 1 <= way <= 100:
                    return self.cli("route", goal, "--way", str(way))
        if action == "describe" and valid_name(obj.get("kind")):
            field = obj.get("field")
            if field is None:
                return self.cli("describe", obj["kind"])
            if valid_name(field):
                return self.cli("describe", obj["kind"], "--field", field)
        if action == "read":
            return self.guide(obj)
        if action == "plan" and isinstance(obj.get("job"), dict) and valid_name(obj.get("save")):
            job, name = obj["job"], obj["save"]
            if name in self.jobs:
                return {"ok": False, "error": f"Job {name} already saved. Keep it or use another name."}
            for value in strings(job):
                if value.startswith(("/", "~/", "../", "file:", "http:", "https:")):
                    return {"ok": False, "error": "Use the supplied project-relative input paths."}
                if value.startswith("given/") and not any(
                        value == path or path.endswith("/") and value.startswith(path) and ".." not in Path(value).parts
                        for path in self.files):
                    return {"ok": False, "error": f"Input {value} was not supplied. Available: {sorted(self.files)}"}
            saved = "case-" + self.case_id + "-" + name
            if len(saved) > 63:
                return {"ok": False, "error": "Use a shorter save name, such as take1."}
            reply = self.cli("plan", encode(job), "--brief", "--save", saved)
            if reply.get("ok"):
                self.jobs[name] = saved
                file = self.runtime / "data/artpipe/jobs" / (saved + ".json")
                path = file.resolve()
                if path.is_relative_to(self.runtime) and file.is_file():
                    reply["job"] = name
                    if reply.get("next") == f"./art doctor --job {saved}":
                        reply["next"] = f"./art doctor --job {name}"
            return reply
        if action == "doctor" and valid_name(obj.get("job")):
            if saved := self.jobs.get(obj["job"]):
                return self.cli("doctor", "--job", saved)
            return {"ok": False, "error": "Use a job name saved successfully by plan in this conversation."}
        return {"ok": False, "refused": True, "error": "Allowed tools: route, describe, read, plan, doctor."}

    def expanded(self):
        results = {}
        for name, saved in self.jobs.items():
            path = self.runtime / "data/artpipe/jobs" / (saved + ".json")
            if path.is_file():
                results[name] = object_reply(path.read_text())
        return results


def conversation(vlm_client, shell, request, handbook, *, thinking=False):
    initial = (POLICY + "\n\nAGENTS.md:\n" + handbook + "\n\nUser: " + request +
               "\nFiles supplied: " + encode(sorted(shell.files)))
    story = []
    turns = []
    final = {}
    prompt_chars = 0
    refused = 0
    thinking_status = []
    while True:
        prompt = initial + "\n\n" + "\n".join(story) + (
            "\nTool budget spent. Reply done or ask." if len(turns) == CAP else
            f"\n{CAP-len(turns)} tool calls remain. Next JSON action:")
        prompt_chars += len(prompt)
        with vlm_client.use_role("vision"):
            answer = vlm_client.ask_result(prompt, images=(), max_tokens=2200, timeout=120,
                                           temperature=0, thinking=thinking, cache=False)
        thinking_status.append(answer.get("thinking_status"))
        text = answer.get("text", "")
        obj = object_reply(text)
        if not answer["ok"]:
            final = {"action": "client_error", "outcome": answer["outcome"]}
            break
        if obj.get("action") in ("ask", "done"):
            final = obj
            break
        if len(turns) == CAP:
            final = {"action": "limit", "last": obj}
            break
        reply = shell.act(obj)
        refused += bool(reply.get("refused"))
        turns.append({"sent": obj, "raw": text, "reply": reply})
        story.append("Caller: " + text + "\nTool: " + encode(reply))
    chars = len(initial) + sum(len(t["raw"]) + len(encode(t["reply"])) for t in turns) + len(encode(final))
    return {"turns": turns, "final": final, "jobs": shell.expanded(), "refused": refused,
            "calls": len(turns), "characters": chars, "prompt_characters": prompt_chars,
            "thinking": thinking, "thinking_status": thinking_status}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("installation", type=Path)
    parser.add_argument("cases", type=Path, help="ID|group|answer key|request|comma-separated assets")
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--card", default="cuda:0")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--handbook", type=Path, help="test copy of AGENTS.md")
    parser.add_argument("--thinking", action="store_true")
    args = parser.parse_args()
    source, installation = args.source.resolve(), args.installation.resolve()
    if source == installation or not (source / "art").is_file():
        parser.error("Use a separate writable scratch checkout for source.")
    # The launcher needs this directory even when the chosen runtime is elsewhere.
    (source / "data/artpipe/tmp").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(source / "tools/artpipe"))
    import vlm_client
    if vlm_client.endpoint("vision")[1] != "qwen4-swift":
        parser.error("The configured vision role must use qwen4-swift.")
    handbook = (args.handbook or source / "AGENTS.md").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in args.output.read_text().splitlines()} if args.output.exists() else set()
    with args.output.open("a", encoding="utf-8", buffering=1) as out:
        for row in args.cases.read_text().splitlines():
            ident, group, target, request, files = row.split("|")
            if ident in done or args.only and ident not in args.only:
                continue
            if not valid_name(ident):
                parser.error("Invalid fixture ID")
            runtime = args.output.parent.resolve() / f"{args.output.stem}-{ident}"
            runtime.mkdir(exist_ok=True)
            given = source / "given"
            given.mkdir(exist_ok=True)
            supplied = []
            for name in files.split(",") if files != "-" else ():
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    parser.error("Assets must be relative to the fixture folder.")
                src, dest = args.assets.resolve() / relative, given / relative
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    if src.is_dir():
                        shutil.copytree(src, dest)
                    else:
                        shutil.copy2(src, dest)
                supplied.append("given/" + name)
            scratch = Scratch(source, runtime, installation, args.card, ident, supplied)
            result = conversation(vlm_client, scratch, request, handbook, thinking=args.thinking)
            print(encode({"id": ident, "group": group, "target": target, "request": request, **result}), file=out)
            print(ident, result["final"].get("action"), result["calls"], result["characters"], flush=True)


if __name__ == "__main__":
    main()
