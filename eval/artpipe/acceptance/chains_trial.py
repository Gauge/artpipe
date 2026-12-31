"""Prepare a one-line workflow trial and score evidence from the configured caller model."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import struct
import sys
import time
import urllib.request
import wave

from trial_clock import WorkClock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent_eval import drive


MODEL = "local-model"
ROUTER = "http://127.0.0.1:18080"
ART_RE = re.compile(r"(?:^|[\s;&|(`])(?:\./art|python3?\s+(?:\./)?art\.py|art\.py)(?=\s|$|[;&|)`])")
LOCK_RE = re.compile(r"(?i)\b(lock|locked|waiting for|queued|queue position|busy|in use|held by)\b")
ECHO_EXIT_RE = re.compile(r"(?m)^exit=(\d+)\s*$")
OKFALSE_RE = re.compile(r'"ok"\s*:\s*false')
RUN_ID_RE = re.compile(r"output/artpipe/(\d{8}T\d{6}Z-[0-9a-f]+)")
PATH_RE = re.compile(r"(?<![\w.\-/])(/[\w.\-@+/ ]*?\.(?:png|jpg|jpeg|webp|gif|mp4|webm|zip|json|md|txt|psd|exr|tif|tiff))\b", re.I)


def scratch_settings(runtime):
    return {"context": {"includeDirectories": [runtime]},
            "memory": {"enableManagedAutoMemory": False, "enableManagedAutoDream": False}}


def _session_slug(cwd):
    return re.sub(r"[^A-Za-z0-9]", "-", cwd)


def find_session(qwen_home, scratch):
    base = os.path.join(qwen_home, "projects")
    cands = []
    real = os.path.realpath(scratch)
    for d in os.listdir(base) if os.path.isdir(base) else []:
        if not d.startswith(_session_slug(real)) and not d.startswith(_session_slug(scratch)):
            continue
        chats = os.path.join(base, d, "chats")
        for n in os.listdir(chats) if os.path.isdir(chats) else []:
            if n.endswith(".jsonl"):
                cands.append(os.path.join(chats, n))
    return sorted(cands, key=os.path.getmtime)


def _secs(a, b):
    try:
        fa = datetime.datetime.fromisoformat(a.replace("Z", "+00:00"))
        fb = datetime.datetime.fromisoformat(b.replace("Z", "+00:00"))
        return round((fb - fa).total_seconds(), 1)
    except (AttributeError, ValueError):
        return None


def _derive(lines, sdir, runtime):
    events, calls, usage = [], {}, {"prompt": 0, "output": 0, "thoughts": 0, "cached": 0, "turns": 0}
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            o = json.loads(raw)
        except ValueError:
            continue
        t, typ = o.get("timestamp"), o.get("type")
        parts = (o.get("message") or {}).get("parts") or []
        if typ == "assistant":
            u = o.get("usageMetadata") or {}
            usage["turns"] += 1
            for k, uk in (("prompt", "promptTokenCount"), ("output", "candidatesTokenCount"),
                          ("thoughts", "thoughtsTokenCount"), ("cached", "cachedContentTokenCount")):
                usage[k] += u.get(uk, 0)
            for p in parts:
                if "functionCall" in p:
                    fc = p["functionCall"]
                    ev = {"t": t, "kind": "tool_call", "id": fc.get("id"), "name": fc.get("name"), "args": fc.get("args") or {}}
                    calls[ev["id"]] = ev
                    events.append(ev)
                elif p.get("thought"):
                    events.append({"t": t, "kind": "thought", "text": p.get("text", "")})
                elif "text" in p:
                    events.append({"t": t, "kind": "assistant_text", "text": p["text"]})
        elif typ == "tool_result":
            tcr = o.get("toolCallResult") or {}
            disp = tcr.get("resultDisplay") if isinstance(tcr.get("resultDisplay"), dict) else {}
            for p in parts:
                fr = p.get("functionResponse")
                if not fr:
                    continue
                resp = fr.get("response") or {}
                text = (resp.get("output") or resp.get("error") or disp.get("output")) if isinstance(resp, dict) else str(resp)
                events.append({"t": t, "kind": "tool_result", "id": fr.get("id"), "name": fr.get("name"),
                               "output": text if isinstance(text, str) else json.dumps(text),
                               "status": tcr.get("status"), "exit_code": disp.get("exitCode")})
        elif typ == "user" and o.get("provenance") == "real_user":
            events.append({"t": t, "kind": "user", "text": " ".join(p.get("text", "") for p in parts)})
    cmds = []
    for e in events:
        if e["kind"] != "tool_result":
            continue
        c = calls.get(e["id"])
        if not c or c["name"] != "run_shell_command":
            continue
        cmd = c["args"].get("command", "")
        text = e["output"] or ""
        m = ECHO_EXIT_RE.findall(text)
        eff = int(m[-1]) if m else e["exit_code"]
        am = ART_RE.search(cmd)
        sub = next((w.strip("'\";|&)") for w in (cmd[am.end():].split() if am else ())
                   if not w.startswith("-") and "=" not in w), "" if am else None)
        cmds.append({"t": c["t"], "seconds": _secs(c["t"], e["t"]), "command": cmd, "exit_code": e["exit_code"],
                     "effective_exit": eff, "ok_false": bool(OKFALSE_RE.search(text)), "art": bool(am), "sub": sub,
                     "output_bytes": len(text.encode("utf-8")), "output_words": len(text.split()),
                     "output_head": text[:1500], "output_tail": text[-1500:] if len(text) > 1500 else ""})
    art = [c for c in cmds if c["art"]]
    failed = [c for c in art if c["effective_exit"] not in (0, None) or c["ok_false"]]
    by_sub = {}
    for c in art:
        by_sub[c["sub"] or ""] = by_sub.get(c["sub"] or "", 0) + 1
    summary = {"shell_commands": len(cmds), "art_commands": len(art), "art_failed": len(failed),
               "art_output_bytes": sum(c["output_bytes"] for c in art), "art_output_words": sum(c["output_words"] for c in art),
               "art_by_subcommand": by_sub, "recoveries": sum(1 for c in art if c["sub"] == "recover"),
               "lock_mentions": sum(1 for c in art if LOCK_RE.search(c["output_head"] + c["output_tail"])),
               "art_seconds": round(sum(c["seconds"] or 0 for c in art), 1),
               "timeouts": sum(1 for c in art if c["effective_exit"] == 124),
               "failed": [{"command": c["command"][:300], "exit_code": c["effective_exit"], "ok_false": c["ok_false"]} for c in failed]}
    texts = [e["text"] for e in events if e["kind"] == "assistant_text" and e["text"].strip()]
    pres = texts[-1] if texts else ""
    (Path(sdir) / "commands.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cmds), encoding="utf-8")
    (Path(sdir) / "presentation.md").write_text(pres, encoding="utf-8")
    runs, seen = [], set()
    for t in [c["command"] for c in cmds] + [e.get("output", "") for e in events if e["kind"] == "tool_result"]:
        for m in RUN_ID_RE.finditer(t or ""):
            if m[1] not in seen:
                seen.add(m[1])
                runs.append(m[1])
    model_ids = sorted({json.loads(l).get("executionContext", {}).get("modelId") for l in lines
                        if l.startswith("{") and '"executionContext"' in l} - {None})
    named = list(dict.fromkeys(m[1].strip() for m in PATH_RE.finditer(pres)))
    return {"model_ids": model_ids, "usage": usage, "commands": summary,
            "named_files": [{"path": p, "exists": os.path.exists(p)} for p in named], "caller_runs": runs}
STORIES = {
    "chain_picture": (
        "Draw an ink-and-wash illustration of an Atlantic puffin beside a tide pool, then double its size and deliver a WebP.",
        ("WebP at twice the source dimensions", "recognizable requested subject"),
    ),
    "chain_moving_picture": (
        "Make a layered felt illustration of a mountain cable station, relight it at sunrise, and render a short sideways parallax clip with alpine wind ambience.",
        ("registered layers and new lighting", "near and far motion differ", "requested ambience audible in the clip"),
    ),
    "chain_2d_character": (
        "Draw a lighthouse apprentice in a coral raincoat, cut the body into parts, and give me one rigged sprite sheet with a resting idle and a brisk walk.",
        ("named cut parts and usable rig", "sheet includes two identifiable clips", "idle and walk hold the identity"),
    ),
    "chain_3d_character": (
        "Design a game-ready humanoid clockwork tea server with a teal vest from this description and deliver a rigged walking GLB and a preview.",
        ("design picture and optimized mesh", "valid skin and embedded walk", "usable preview"),
    ),
    "chain_3d_scene": (
        "Make a tabletop tilemaker's courtyard from several models, retexture its kiln in glossy blue ceramic, and deliver a lit turntable under a cloudy sky.",
        ("multiple models placed in one scene", "requested new material on the target model", "sky lighting and complete turntable"),
    ),
    "chain_video": (
        "Make a short clip of a red spool rolling past a yellow pencil, remove the spool throughout, upscale and smooth the clip, and add quiet workshop room tone.",
        ("target removal follows movement", "higher size and frame rate than source", "requested audio in exported video"),
    ),
    "chain_talking_character": (
        'Make a 2D bookbinder say “Press the spine flat, then leave it to dry overnight,” with a voice, matching subtitles, and mouth movement on the face.',
        ("words match voice and subtitle track", "mouth moves on the pictured character", "preview has matched picture and sound"),
    ),
    "chain_music": (
        "Give me a gentle and an urgent version of a four-bar 4/4 marimba motif at 108 BPM, with separate stems so my game can switch loops on a bar.",
        ("both loops share requested tempo, meter and length", "separate aligned stems", "audible change without a bar-boundary discontinuity"),
    ),
    "chain_repair": (
        "Mend the crease in input/print.png using input/scratch.png and deliver a sharper larger picture, then clean the buzz and clipping in input/room.wav and export 48 kHz audio.",
        ("damage repaired with surrounding content preserved", "larger web-ready picture", "cleaner 48 kHz recording with program tone intact"),
    ),
    "chain_game_pack": (
        "Make one bundle for a stargazing campsite with a red lantern sprite, a tent-zip effect, quiet night ambience, and a soft plucked-string music loop.",
        ("requested sprite, effect, ambience and music", "shared scene direction", "one usable bundle"),
    ),
}


def repair_inputs(folder):
    from PIL import Image, ImageDraw

    folder.mkdir(parents=True, exist_ok=True)
    rim = Image.new("RGB", (320, 240), "#cfbaa3")
    scratch = Image.new("L", rim.size)
    d = ImageDraw.Draw(rim)
    d.rounded_rectangle((47, 32, 275, 212), radius=14, fill="#36485f", outline="#26374b", width=3)
    d.polygon([(98, 169), (160, 69), (219, 169)], fill="#b4705b")
    line = [(70, 148), (149, 132), (250, 115)]
    d.line(line, fill="#f2decc", width=3)
    ImageDraw.Draw(scratch).line(line, fill=255, width=7)
    for name, image in (("print.png", rim), ("scratch.png", scratch)):
        with (folder / name).open("xb") as dest:
            image.save(dest, format="PNG")
    rate = 24000
    data = bytearray()
    for i in range(2 * rate):
        t = i / rate
        body = math.sin(math.tau * 240 * t) * 35000 * (1 if 0.18 < t < 1.72 else .08)
        hum = math.sin(math.tau * 60 * t) * 1800 + math.sin(math.tau * 120 * t) * 650
        data.extend(struct.pack("<h", int(max(-32768, min(32767, body + hum)))))
    with (folder / "room.wav").open("xb") as out, wave.open(out, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(data)


def check_project(project, case):
    for name in ("AGENTS.md", "art", "art.py", "docs/artpipe/workflows/chains.md",
                 f"workflows/artpipe/chains/{case}.json"):
        path = project / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Incomplete trial checkout at {project}: restore {name} from the pinned revision.")
    if not os.access(project / "art", os.X_OK):
        raise ValueError(f"Trial checkout launcher is not executable: {project / 'art'}")


def prepare(case, project, out, model=MODEL):
    check_project(project, case)
    out.mkdir(parents=True, exist_ok=False)
    request, checks = STORIES[case]
    (out / "request.txt").write_text(request + "\n", encoding="utf-8")
    (out / "review-template.json").write_text(json.dumps({
        "case": case, "model": model, "hint": None, "evidence": [],
        "checks": dict.fromkeys(checks, False), "notes": "",
    }, indent=2) + "\n")
    settings = project / ".qwen/settings.json"
    settings.parent.mkdir(exist_ok=True)
    with settings.open("x", encoding="utf-8") as dest:
        json.dump({**scratch_settings(str(project)), "telemetry": {"enabled": False}}, dest)
    if case == "chain_repair":
        repair_inputs(project / "input")


def router_ready(router, model):
    with urllib.request.urlopen(router + "/health", timeout=5) as response:
        health = json.load(response)
    active = health.get("profile") or health.get("active_profile") or health.get("model") or health.get("active")
    if active != model or health.get("switching"):
        raise ValueError(f"Wait for the router to serve {model} before launching a trial.")
    return health


def trial_setup(project, runtime):
    """Seed a private setup file while keeping the shared runtime for weights and jobs."""
    settings = project.resolve() / ".qwen/trial-setup.json"
    if settings.resolve() != settings:
        raise ValueError("Expected a regular trial setup file under the project")
    if not settings.exists():
        try:
            seed = (runtime / "data/artpipe/setup.json").read_bytes()
        except FileNotFoundError:
            seed = b"{}\n"
        with os.fdopen(os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as dest:
            dest.write(seed)
    return settings


def run_trial(project, out, runtime, timeout, hint, resume=False, *, router=ROUTER):
    template = json.loads((out / "review-template.json").read_text())
    model = template["model"]
    check_project(project, template["case"])
    request = hint if hint is not None else (out / "request.txt").read_text().strip()
    suffix = "-hint" if hint else ""
    if (out / f"driver{suffix}.json").exists():
        raise ValueError("This trial attempt is already recorded. Use a fresh project for another first attempt.")
    router_ready(router, model)
    trace = out / f"runs{suffix}.jsonl"
    clock = WorkClock(trace, runtime)
    env = {**os.environ, "ARTPIPE_HOME": str(runtime), "ARTPIPE_SETUP_FILE": str(trial_setup(project, runtime)),
           "ARTPIPE_RUN_TRACE": str(trace),
           # Process values win over ~/.qwen/.env; the key stays wherever the caller keeps it.
           "OPENAI_BASE_URL": router + "/v1", "OPENAI_MODEL": model}
    argv = ["qwen", "--auth-type", "openai", "--model", model, "--advisor", "off",
            "--mcp-config", '{"mcpServers":{}}', "--approval-mode", "default",
            "--allowed-tools", "run_shell_command(./art *)", f"run_shell_command(cd {shlex.quote(str(project))})",
            "run_shell_command(cd .)", "write_file", "replace",
            "--output-format", "stream-json"]
    if hint or resume:
        argv += ["--continue"]
    if hint:
        (out / "hint.txt").write_text(hint + "\n")
    qwen_home = Path(os.environ.get("QWEN_HOME", Path.home() / ".qwen"))
    start = time.time()
    stdout, stderr, exit_code, wall = drive([*argv, "-p", request], project, env, timeout, work_clock=clock)
    worked = clock(max(wall, clock.seconds), stdout)
    (out / f"driver{suffix}.jsonl").write_bytes(stdout)
    (out / f"driver{suffix}.stderr").write_bytes(stderr)
    session_logs = [Path(p) for p in find_session(qwen_home, str(project))
                    if Path(p).stat().st_mtime >= start]
    record = {"exit": exit_code, "wall_seconds": wall, "work_seconds": round(worked, 2),
              "queue_seconds_excluded": round(clock.queue_seconds, 2), "requested_model": model,
              "pending_runs": clock.pending()}
    if resume:
        record["resumed_after_interruption"] = True
    if session_logs:
        for i, source in enumerate(session_logs):
            shutil.copyfile(source, out / f"session{suffix}-{i}.jsonl")
        lines = [line for source in session_logs for line in source.read_text().splitlines()]
        record.update(_derive(lines, out, runtime))
        models = set(record["model_ids"])
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "assistant" and event.get("model"):
                models.add(event["model"])
        record["model_ids"] = sorted(models)
    temporary_record = out / f"driver{suffix}.tmp"
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    temporary_record.replace(out / f"driver{suffix}.json")
    return 0 if exit_code == 0 else 1


def score(review, model=MODEL):
    case = review["case"]
    checks = review["checks"]
    if set(checks) != set(STORIES[case][1]) or any(type(ok) is not bool for ok in checks.values()):
        raise ValueError(f"{case}: score every listed criterion true or false")
    if review["model"] != model or not review.get("evidence"):
        raise ValueError(f"{case}: record the verified caller model and evidence")
    if not all(Path(p).is_file() for p in review["evidence"]):
        raise ValueError(f"{case}: evidence file missing")
    if all(checks.values()):
        return "finished with a hint" if review.get("hint") else "finished alone"
    if not review.get("notes", "").strip():
        raise ValueError(f"{case}: explain the failing criteria")
    return "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("case", choices=STORIES)
    prep.add_argument("--project", required=True, type=Path)
    prep.add_argument("--out", required=True, type=Path)
    prep.add_argument("--model", default=MODEL, help="Caller model ID served by the router.")
    run = sub.add_parser("run")
    for name in ("project", "out", "runtime"):
        run.add_argument("--" + name, required=True, type=Path)
    run.add_argument("--timeout", type=int, default=3600, help="Active caller and job seconds.")
    run.add_argument("--router", default=ROUTER, help="Router base URL before /v1.")
    fixtures = sub.add_parser("repair-inputs")
    fixtures.add_argument("folder", type=Path)
    continuation = run.add_mutually_exclusive_group()
    continuation.add_argument("--hint-file", type=Path)
    continuation.add_argument("--resume", action="store_true", help="Continue an interrupted trial without a hint.")
    results = sub.add_parser("score")
    results.add_argument("reviews", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.case, args.project.resolve(), args.out, args.model)
        return 0
    if args.command == "repair-inputs":
        repair_inputs(args.folder)
        return 0
    if args.command == "run":
        hint = args.hint_file.read_text().strip() if args.hint_file else None
        return run_trial(args.project.resolve(), args.out.resolve(), args.runtime.resolve(), args.timeout, hint, args.resume,
                         router=args.router.rstrip("/"))
    rows = {}
    for path in args.reviews:
        review = json.loads(path.read_text())
        if review["case"] in rows:
            raise ValueError(f"Duplicate review: {review['case']}")
        driver = path.with_name("driver-hint.json" if review.get("hint") else "driver.json")
        record = json.loads(driver.read_text()) if driver.is_file() else {}
        model = record.get("requested_model", review["model"])
        if record and model not in record.get("model_ids", []):
            raise ValueError(f"{driver}: no response verified from {model}")
        rows[review["case"]] = {"verdict": score(review, model), "notes": review["notes"], "evidence": review["evidence"]}
    totals = dict.fromkeys(("finished alone", "finished with a hint", "failed", "pending"), 0)
    for row in rows.values():
        totals[row["verdict"]] += 1
    totals["pending"] = len(STORIES) - len(rows)
    print(json.dumps({"totals": totals, "cases": rows}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
