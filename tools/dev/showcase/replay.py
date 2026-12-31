"""Replay recorded showcase jobs on current main and map example paths to the new run.

  python3 replay.py run RUN_MANIFEST...      re-plan and run each recorded job, record old->new run
  python3 replay.py map KIND/ID...           print the remapped outputs/inputs for examples
Results accumulate in replay.json under SHOWCASE_WORK. Read-only for showcase files.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HOME = Path(os.environ.get("ARTPIPE_HOME", Path(__file__).resolve().parents[3]))
WT = Path(__file__).resolve().parents[3]
ART = os.environ.get("ARTPIPE_ART", str(WT / "art"))
HERE = HOME / os.environ.get("SHOWCASE_WORK", "output/review/showfresh")
STATE = HERE / "replay.json"
LOGS = HERE / "jobs"


def state():
    return json.loads(STATE.read_text()) if STATE.is_file() else {}


def save(s):
    STATE.write_text(json.dumps(s, indent=1))


MIRROR = "output/review/showfresh/mirror"
ALIAS = {"output/envmeshes/": "output/showcase/_envmeshes/"}


def localize(value, copied):
    """Copy canonical inputs that would resolve inside the worktree into the shared review folder."""
    if isinstance(value, dict):
        return {k: localize(v, copied) for k, v in value.items()}
    if isinstance(value, list):
        return [localize(v, copied) for v in value]
    if not isinstance(value, str) or value.startswith(("output/artpipe/", "output/review/", "@", "/")):
        return value
    if not value.startswith(("output/", "data/", "input/")) or (WT / value).exists():
        return value
    src = HOME / value
    for a, b in ALIAS.items():
        if not src.exists() and value.startswith(a):
            src = HOME / (b + value[len(a):])
    if not src.exists():
        return value
    dst = HOME / MIRROR / value
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    copied[value] = str(src.relative_to(HOME))
    return f"{MIRROR}/{value}"


def run(manifest):
    s = state()
    old = Path(manifest).parent.name
    if s.get(old, {}).get("ok"):
        return s[old]
    job = json.loads((HOME / manifest).read_text())["job"]
    copied, dropped = {}, []
    LOGS.mkdir(parents=True, exist_ok=True)
    job = localize(job, copied)
    rec = dict(old=old, started=time.time(), mirrored=copied, dropped=dropped)
    for attempt in range(4):
        name = f"rp_{old[-8:]}_{time.strftime('%H%M%S')}_{attempt}"
        src = LOGS / f"replay-{old}.json"
        src.write_text(json.dumps(job))
        plan = subprocess.run([ART, "plan", src.read_text(), "--save", name], cwd=WT, capture_output=True, text=True)
        out = plan.stdout + plan.stderr
        bad = re.search(r"(\w+): unsupported keys \[([^\]]*)\]", out)
        if plan.returncode and bad:
            keys = re.findall(r"'([^']+)'", bad.group(2))
            for st in job["steps"]:
                if st.get("id") == bad.group(1):
                    for k in keys:
                        st.pop(k, None)
                        dropped.append(f"{st['id']}.{k}")
            continue
        break
    if plan.returncode:
        rec.update(ok=False, stage="plan", error=out[-800:])
    else:
        with open(LOGS / f"replay-{old}.run", "w") as log:
            proc = subprocess.run([ART, "run", f"data/artpipe/jobs/{name}.json"], cwd=WT, stdout=log, stderr=subprocess.STDOUT)
        text = (LOGS / f"replay-{old}.run").read_text()
        m = re.search(r'"manifest": *"[^"]*?output/artpipe/([^/"]+)', text)
        new = m.group(1) if m else None
        rec.update(ok=proc.returncode == 0, new=new, stage="run", error=None if proc.returncode == 0 else text[-800:])
    rec["seconds"] = round(time.time() - rec.pop("started"), 1)
    s = state()
    s[old] = rec
    save(s)
    return rec


def remap(path, s):
    p = Path(path)
    if len(p.parts) > 2 and p.parts[:2] == ("output", "artpipe"):
        rec = s.get(p.parts[2])
        if rec and rec.get("ok") and rec.get("new"):
            q = Path("output/artpipe", rec["new"], *p.parts[3:])
            return q.as_posix() if (HOME / q).exists() else None
    return path


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "run":
        for m in args:
            print(json.dumps(run(m))[:600], flush=True)
    elif cmd == "map":
        s = state()
        for ref in args:
            kind, eid = ref.split("/", 1)
            ex = next(e for e in json.loads((HOME / f"output/showcase/{kind}/showcase.json").read_text())["examples"] if e["id"] == eid)
            for group in ("inputs", "outputs"):
                for r in ex[group]:
                    print(group[0], r["path"], "->", remap(r["path"], s))
