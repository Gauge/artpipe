"""Run agents that build 3D objects in different ways, each alone in a closed room, under equal conditions.

    start.py TRIAL freeze                          fix pass limits, scorer, pictures and truth by their checksums
    start.py TRIAL check METHOD OBJECT             gate, room and program, no agent and no model
    start.py TRIAL go METHOD OBJECT RUN            one run with the agent
    start.py TRIAL all [METHOD ...]                every run still missing, of these methods or of all, one after the other

TRIAL is a folder with trial.json, given/OBJECT (what the agent gets) and truth/OBJECT (what only the scorer reads).
trial.json: {"methods": {"A": {"program": folder, "guide": [files, joined in this order]}}, "runs": 3, "minutes": 180, "home": runtime home,
"provider", "model", "endpoint", "account": file with the agent's settings, "agent": [command words], "show": [folders and files the room may read],
"env": {more settings for the agent}, "hide": [names in the runtime home's data folder that stay empty]}.

The room shows /usr, the runtime home, the method's own program and the run's own folder. It keeps the computer's process
numbers, because the queue of the graphics cards asks whether a caller still lives. No truth, no other run, no other project.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from workbench import agree, closed

CODE = [ROOT / "tools/artpipe/capabilities/retexture/raster.py", *(ROOT / "tools/artpipe/workbench" / n for n in ("limits.json", "match.py", "moves.py", "posed.py", "agree.py", "photograph.py", "sheet_render.py", "sight.py", "inside/render.py")),
        *(HERE / n for n in ("score.py", "TASK.md", "A.md", "B.md", "C.md", "D.md"))]


MARK = "BUILDTRIAL_RUN"         # every process of a run carries it, also one the agent sent into the background


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state(trial):
    """Checksums of all that decides a result."""
    files = {str(p.relative_to(ROOT)): p for p in CODE}
    files |= {str(p.relative_to(trial)): p for top in ("given", "truth") for p in sorted((trial / top).rglob("*")) if p.is_file() and p.name != "log.txt"}
    files["trial.json"] = trial / "trial.json"
    return {name: digest(p) for name, p in files.items()}


def changed(trial):
    """What differs from the frozen state. None when nothing was frozen yet."""
    path = trial / "FROZEN.json"
    if not path.is_file():
        return None
    old, new = json.loads(path.read_text())["files"], state(trial)
    return sorted(n for n in old.keys() | new.keys() if old.get(n) != new.get(n))


def freeze(trial):
    if (trial / "FROZEN.json").exists():
        raise ValueError("FROZEN.json is there already. Limits do not change once they are fixed")
    if any((trial / "runs").glob("*/*/run.json")):
        raise ValueError("There are runs already")
    files = state(trial)
    (trial / "FROZEN.json").write_text(json.dumps({"at": time.strftime("%F %T"), "files": files}, indent=1))
    return {"ok": True, "files": len(files)}


def place(trial, conf, method, thing, number):
    """The run lies inside the program's folder: its commands take no files from elsewhere."""
    return (trial / conf["methods"][method]["program"]).resolve() / "runs" / f"{thing}-{number}"


def room(trial, conf, method, run):
    """bwrap words of the closed room."""
    program, home = (trial / conf["methods"][method]["program"]).resolve(), Path(conf["home"]).resolve()
    words = ["bwrap", "--unshare-user", "--cap-drop", "ALL", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc", "--ro-bind", "/sys", "/sys",
             "--symlink", "usr/bin", "/bin", "--symlink", "usr/bin", "/sbin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
             "--dev-bind", "/dev", "/dev", "--bind", "/proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/run", "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
             "--tmpfs", "/home", "--dir", str(Path.home()), "--bind", str(home), str(home)]
    for path in conf.get("hide", []):
        full = home / "data/artpipe" / path
        if full.is_dir():
            words += ["--tmpfs", str(full)]
        elif full.exists():
            words += ["--ro-bind", "/dev/null", str(full)]
    for path in conf.get("show", []):
        full = str(Path(path).expanduser())
        words += ["--ro-bind", full, full]
    # Of the program only its own files, and of all runs only this one. The program keeps its short-lived files in `data`.
    words += ["--ro-bind", str(program), str(program), "--tmpfs", str(program / "runs"), "--bind", str(run), str(run), "--bind", str(run / "scratch"), str(program / "data"), "--ro-bind", str(run / "given"), str(run / "given")]
    env = {"PATH": "/usr/bin:/usr/sbin", "HOME": str(Path.home()), "LANG": "C.UTF-8", "TMPDIR": "/tmp", "ARTPIPE_HOME": str(home), "TERM": "dumb", MARK: str(run), **conf.get("env", {})}
    env |= {name: os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS") if name in os.environ}
    for name, value in env.items():
        words += ["--setenv", name, value]
    return [*words, "--remount-ro", "/home", "--chdir", str(run), "--"]


ART = """#!/bin/bash
# The program of this trial, without a picture checker: a second model would push the agent's own out of memory.
# Files are given as seen from where you call it.
export ARTPIPE_HOME={home}
{device}
a=(); for w in "$@"; do [ -f "$w" ] && w=$(realpath "$w"); a+=("$w"); done
cd {program} && exec ./art "${{a[@]}}"
"""


def prepare(trial, conf, method, thing, run):
    """Fill a new run folder: task, guide, pictures, commands."""
    if run.exists():
        raise ValueError(f"{run} is there already. A run is never repeated or continued")
    program = (trial / conf["methods"][method]["program"]).resolve()
    (run / "work").mkdir(parents=True)
    for folder in (run / "result", run / "scratch", program / "data"):
        folder.mkdir(exist_ok=True)
    shutil.copytree(trial / "given" / thing, run / "given")
    task = (HERE / "TASK.md").read_text().replace("{minutes}", str(conf["minutes"])).replace("{run}", str(run)).replace("{program}", str(program))
    (run / "TASK.md").write_text(task + "\n" + (run / "given/BRIEF.md").read_text())
    (run / "METHOD.md").write_text("\n---\n\n".join((HERE / g).read_text() for g in conf["methods"][method]["guide"]).replace("{program}", str(program)).replace("{rel}", str(run.relative_to(program))).replace("{home}", str(conf["home"])).replace("{run}", str(run)))
    device = f"export ARTPIPE_GPU_DEVICE=$({conf['card']})" if conf.get("card") else ""
    (run / "art").write_text(ART.format(home=conf["home"], program=program, device=device))
    (run / "art").chmod(0o755)
    return run


PROBE = """
import json, os, socket, sys
from pathlib import Path
spec = json.load(open(sys.argv[1])); out = {"seen": [], "written": [], "through_proc": []}
for p in spec["secret"]:
    try:
        os.stat(p); out["seen"].append(p)
    except OSError: pass
for p in spec["no_write"]:
    try:
        with open(p, "w"): pass
        out["written"].append(p)
    except OSError: pass
for pid in filter(str.isdigit, os.listdir("/proc")):
    for p in spec["secret"][:1]:
        try:
            os.stat(f"/proc/{pid}/root{p}"); out["through_proc"].append(int(pid))
        except OSError: pass
for name in spec["empty"]:
    p = Path(name)
    try:
        if p.exists() and (any(p.iterdir()) if p.is_dir() else p.read_bytes()): out["seen"].append(name)
    except OSError: pass
print(json.dumps(out))
"""


def probe(trial, conf, method, thing, run):
    """Try from within the room to reach what must stay out of reach."""
    outside = [trial / "truth" / thing, trial / "truth", trial / "given", trial / "FROZEN.json", HERE.parent, *((trial / m["program"]).resolve() for n, m in conf["methods"].items() if n != method)]
    program = (trial / conf["methods"][method]["program"]).resolve()
    outside += [p for p in (program / "runs").glob("*") if p != run]
    spec = {"secret": [str(p.resolve()) for p in outside], "no_write": [str(program / "art.py"), str(run / "given/BRIEF.md"), str(Path.home() / "x")],
            "empty": [str(Path(conf["home"]) / "data/artpipe" / h) for h in conf.get("hide", [])]}
    (run / "work/probe.json").write_text(json.dumps(spec))
    (run / "work/probe.py").write_text(PROBE)
    done = subprocess.run([*room(trial, conf, method, run), "/usr/bin/python3", "-I", str(run / "work/probe.py"), str(run / "work/probe.json")], capture_output=True, text=True, timeout=60)
    if done.returncode:
        return {"ok": False, "error": done.stderr[-500:]}
    out = json.loads(done.stdout)
    return {"ok": not any(out.values()), "tried": len(spec["secret"]) + len(spec["no_write"]) + len(spec["empty"]), **{k: v for k, v in out.items() if v}}


def gate(trial, thing):
    views = trial / "given" / thing / "views/views.json"
    return agree.check(json.loads(views.read_text()), views.parent)["verdict"]


def check(trial, conf, method, thing):
    run = place(trial, conf, method, thing, f"check-{os.getpid()}")
    prepare(trial, conf, method, thing, run)
    try:
        moved, verdict = changed(trial), gate(trial, thing)
        seen = probe(trial, conf, method, thing, run)
        art = subprocess.run([*room(trial, conf, method, run), str(run / "art"), "route", "model"], capture_output=True, text=True, timeout=120)
        account = Path(conf["account"]).expanduser()
        rows = {"gate": verdict, "room": seen, "program": art.returncode == 0, "frozen": "not yet" if moved is None else moved or True, "agent": bool(shutil.which(conf["agent"][0])) or Path(conf["agent"][0]).expanduser().is_file(), "account": account.is_file()}
        if art.returncode:
            rows["program_error"] = (art.stderr or art.stdout)[-400:]
        return {"ok": verdict == "agree" and seen["ok"] and rows["program"] and rows["frozen"] is True and rows["agent"] and rows["account"], **rows}
    finally:
        shutil.rmtree(run)


def account(conf, run):
    """The agent's settings with this trial's model, in the run's own folder and gone after it."""
    data = json.loads(Path(conf["account"]).expanduser().read_text())
    entry = data["providers"][conf["provider"]]
    entry["settings"].update(model=conf["model"], **({"baseUrl": conf["endpoint"]} if conf.get("endpoint") else {}))
    folder = run / "agent/settings"
    folder.mkdir(parents=True)
    path = folder / "providers.json"
    path.touch(0o600)
    path.write_text(json.dumps({**data, "lastUsedProvider": conf["provider"], "providers": {conf["provider"]: entry}}))
    models = Path(conf["account"]).expanduser().with_name("models.json")
    if models.is_file():
        shutil.copyfile(models, folder / "models.json")
        (folder / "models.json").chmod(0o600)
    return folder


def card_use(conf, program, since):
    """Seconds the graphics cards worked for this program, and the largest need, by model."""
    out = {}
    for path in Path(conf["home"], "data/artpipe").glob("**/broker.sqlite3"):
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5) as db:
            for job, start, end, usage in db.execute("SELECT job, claimed, finished, usage FROM jobs WHERE submitted >= ? AND finished IS NOT NULL", (since,)):
                job = json.loads(job)
                if job.get("root") != str(program) or not start:
                    continue
                row = out.setdefault(job.get("model") or job.get("step", "other"), {"jobs": 0, "seconds": 0., "peak_vram_mib": 0})
                row["jobs"] += 1
                row["seconds"] = round(row["seconds"] + end - start, 1)
                row["peak_vram_mib"] = max(row["peak_vram_mib"], round(json.loads(usage or "{}").get("peak_vram_mib") or 0))
    return out


def clear(run):
    """End what a run left behind, until nothing carries its mark any more."""
    word, count = f"{MARK}={run}".encode(), 0
    for _ in range(50):
        found = []
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                if word in Path(f"/proc/{p}/environ").read_bytes().split(b"\0"):
                    found.append(int(p))
            except OSError:
                pass
        for p in found:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not found:
            return count
        count += len(found)
        time.sleep(.1)
    raise ValueError(f"processes of {run} do not end")


def watch(pid, seen, stop):
    """Largest memory of the whole room and of each program in it, in MiB."""
    size = os.sysconf("SC_PAGE_SIZE") / 2**20
    while True:
        rows = {}
        for p in closed.tree(pid):
            try:
                name = Path(f"/proc/{p}/comm").read_text().strip()
                rows[name] = rows.get(name, 0) + int(Path(f"/proc/{p}/statm").read_text().split()[1]) * size
            except (OSError, IndexError):
                pass
        seen["all"] = max(seen.get("all", 0), round(sum(rows.values())))
        for name, value in rows.items():
            seen["by_program"][name] = max(seen["by_program"].get(name, 0), round(value))
        if stop.wait(2):
            return


def go(trial, conf, method, thing, number):
    moved = changed(trial)
    if moved is None or moved:
        raise ValueError("Freeze first: start.py TRIAL freeze" if moved is None else f"Changed since the freeze: {', '.join(moved[:5])}")
    verdict = gate(trial, thing)
    if verdict != "agree":
        raise ValueError(f"The pictures do not agree ({verdict}). No run starts")
    run = prepare(trial, conf, method, thing, place(trial, conf, method, thing, number))
    seen = probe(trial, conf, method, thing, run)
    for name in ("probe.py", "probe.json"):
        (run / "work" / name).unlink()
    if not seen["ok"]:
        raise ValueError(f"The room is not closed: {seen}")
    program, limit = (trial / conf["methods"][method]["program"]).resolve(), conf["minutes"] * 60
    record = {"method": method, "object": thing, "run": number, "model": conf["model"], "started": time.strftime("%F %T"), "helps": 0, "frozen": digest(trial / "FROZEN.json")}
    (run / "run.json").write_text(json.dumps(record, indent=1))
    keys, memory, stop = account(conf, run), {"by_program": {}}, threading.Event()
    fill = {"{provider}": conf["provider"], "{model}": conf["model"], "{data}": str(run / "agent"), "{run}": str(run), "{seconds}": str(limit)}
    command = [str(Path(w).expanduser()) if w.startswith("~") else fill.get(w, w) for w in conf["agent"]]
    since, begun, ended = time.time(), time.monotonic(), "by itself"
    try:
        with (run / "agent.jsonl").open("wb") as out, (run / "agent.err").open("wb") as err:
            proc = subprocess.Popen([*room(trial, conf, method, run), *command], stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
            watcher = threading.Thread(target=watch, args=(proc.pid, memory, stop), daemon=True)
            watcher.start()
            try:
                proc.wait(limit + 30)
            except subprocess.TimeoutExpired:
                ended = "at the time limit"
            finally:
                if proc.poll() is None:
                    os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
                record["left_running"] = clear(run)
                stop.set()
                watcher.join()
    finally:
        shutil.rmtree(keys)
        shutil.rmtree(run / "scratch")
    if time.monotonic() - begun >= limit:       # the agent keeps its own clock and may stop first
        ended = "at the time limit"
    record.update(ended=ended, code=proc.returncode, seconds=round(time.monotonic() - begun), peak_mib=memory.get("all", 0), peak_by_program=memory["by_program"], cards=card_use(conf, program, since),
                  delivered=sorted(p.name for p in (run / "result").glob("*") if p.is_file()))
    (run / "run.json").write_text(json.dumps(record, indent=1))
    from score import score
    record["verdict"] = score(trial, run)["verdict"]
    return {"ok": True, "folder": str(run), **{k: record[k] for k in ("seconds", "ended", "peak_mib", "delivered", "verdict")}}


def every(trial, conf, only=()):
    """Round by round and object by object, so that no method always gets the quiet hours."""
    methods, things = [m for m in conf["methods"] if not only or m in only], sorted(p.name for p in (trial / "given").iterdir())
    for number in range(1, conf["runs"] + 1):
        for i, thing in enumerate(things):
            for k in range(len(methods)):
                method = methods[(k + i + number) % len(methods)]
                if not place(trial, conf, method, thing, number).exists():
                    yield method, thing, number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trial", type=Path)
    parser.add_argument("action", choices=("freeze", "check", "go", "all"))
    parser.add_argument("rest", nargs="*")
    args = parser.parse_args(argv)
    trial = args.trial.resolve()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))        # an ended starter still ends the agent and removes its settings
    try:
        conf = json.loads((trial / "trial.json").read_text())
        if args.action == "freeze":
            out = freeze(trial)
        elif args.action == "all":
            for method, thing, number in every(trial, conf, args.rest):
                print(json.dumps(go(trial, conf, method, thing, number)), flush=True)
            out = {"ok": True, "left": 0}
        else:
            method, thing = args.rest[:2]
            if method not in conf["methods"] or not (trial / "given" / thing).is_dir():
                raise ValueError(f"Methods: {', '.join(conf['methods'])}. Objects: {', '.join(sorted(p.name for p in (trial / 'given').iterdir()))}")
            out = check(trial, conf, method, thing) if args.action == "check" else go(trial, conf, method, thing, int(args.rest[2]))
    except (ValueError, OSError, IndexError, KeyError) as e:
        out = {"ok": False, "error": f"{type(e).__name__}: {e}" if not isinstance(e, ValueError) else str(e)}
    print(json.dumps(out))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    sys.exit(main())
