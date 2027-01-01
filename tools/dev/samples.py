"""Sample report: run every block on inputs nobody has used before (docs/dev/SAMPLES.md)."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from fnmatch import fnmatch
import contextlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import threading
import time

import samples_choice
import samples_inputs as si
import samples_lead
import samples_pool
from paths import cli_command, code_root, contained, runtime_home

BASE = os.environ.get("ARTPIPE_SAMPLES", "output/samples")  # an absolute folder keeps trials away from the reports and their ledger
SCRATCH = code_root / "data/artpipe/tmp/samples"  # job inputs must lie inside the checkout
CARD_LIMIT = 6 * 3600  # one card job with its time in the shared queue, where each model step takes its own lease
CARD_JOBS = 2          # so at most two of our tickets wait at any time
CPU_LIMIT = 60 * 60    # the least time a processor job gets: slow is not a failure, only a job that hangs is stopped
CPU_JOBS = 2
BUSY_LIMIT = 6 * 3600  # how long a batch waits for another machine that works for someone else
SENT, DRAWN = 24, 24   # samples, or input pictures, that another machine gets at a time at most
SENT_SECONDS = 900     # work in one batch. Filing its results took 1 to 8 minutes on a busy content drive, and the machine idles meanwhile

SHOWN = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".avif", ".svg", ".mp4", ".webm", ".wav", ".ogg", ".mp3", ".flac",
         ".glb", ".json", ".txt", ".vtt", ".srt", ".ttml", ".mid", ".psd", ".ora", ".ply", ".obj", ".html"}
IMAGE, SOUND, CLIP = {".png", ".jpg", ".jpeg", ".webp"}, {".wav", ".ogg", ".mp3", ".flac"}, {".mp4", ".webm"}
NAME = re.compile(r"[\w-]{1,80}")
MARKS = ("good", "limits", "problem")
WRITE = threading.Lock()
NODE_RUN = Path("output/dev/lanes/node-run")  # under the runtime home


def launcher():
    if os.environ.get("ARTPIPE_DEV_ROOT") and os.environ.get("ARTPIPE_NVME") != "0":
        return "tools/dev/nvme-art"
    return "tools/dev/art-dev"


def base(home=runtime_home):
    return home / BASE


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temp.open("w", encoding="utf8") as out:
        out.write(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def say(**row):
    print(json.dumps(row, ensure_ascii=False), file=sys.stderr, flush=True)


def blocks(recipes=()):
    """Every name a caller can write: kinds, their other names, goals and ready-made chains."""
    import chain_recipes
    import main as art_main
    import steer
    return sorted({*art_main.ROUTE, *steer.FLOWS, *chain_recipes.RECIPES})


def is_goal(steps):
    return bool(steps) and "goal" in steps[0]


def brief_of(sample_steps, seed):
    """The goal brief as a caller writes it. A ready-made chain takes no name for its parts."""
    import chain_recipes
    step = sample_steps[0]
    return dict({k: v for k, v in step.items() if k != "id" or step["goal"] not in chain_recipes.RECIPES}, seed=seed)


def real(steps):
    """The steps that run: those of the recipe, or those that its goal stands for."""
    if not is_goal(steps):
        return steps
    import steer
    return steer.expand(brief_of(steps, 1))["steps"]


RUNNING, STOPPING = set(), threading.Event()  # the CLI calls in flight, and whether this run is being stopped


def kill(proc, *, force=False):
    if os.name == "nt":
        if proc.poll() is None:
            # Workers can inherit the output pipes. End the tree before waiting for those pipes to close.
            taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/taskkill.exe"
            with contextlib.suppress(FileNotFoundError):
                result = subprocess.run([str(taskkill), "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                if not result.returncode:
                    return
            if proc.poll() is None:
                proc.kill()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)


def stop(number, frame=None):
    """End a run or resume at once. Its jobs are ended first, since each leads a process group of its own and would
    keep the card. Nothing is written for them: what is not finished stays planned and the next resume runs it."""
    STOPPING.set()
    for proc in list(RUNNING):
        kill(proc)
    end = time.monotonic() + 30
    while time.monotonic() < end and any(proc.poll() is None for proc in list(RUNNING)):
        time.sleep(.1)
    for proc in list(RUNNING):
        kill(proc, force=True)
    os._exit(128 + number)


def held_for_exit():
    while STOPPING.is_set():  # `stop` is ending the process; an answer cut off by it must not become a finding
        time.sleep(1)


def art(*args, env=None, limit=300):
    """The normal CLI, as a caller sees it: (result document, exit code, seconds)."""
    held_for_exit()
    start = time.monotonic()
    proc = subprocess.Popen(cli_command(*args, root=code_root), cwd=code_root, env=env, encoding="utf-8", start_new_session=os.name == "posix",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    RUNNING.add(proc)
    try:
        if STOPPING.is_set():  # stopped while it started
            kill(proc, force=True)
        out, err = proc.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        kill(proc)
        try:
            proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            kill(proc, force=True)
            proc.communicate()
        return dict(ok=False, error=f"stopped after {limit} s", timeout=True), -1, time.monotonic() - start
    finally:
        held_for_exit()
        RUNNING.discard(proc)
    try:
        doc = json.loads(out)
    except ValueError:
        *noise, last = out.strip().splitlines() or [""]
        try:
            doc = dict(json.loads(last), noise=" ".join(noise)[:120])
        except (TypeError, ValueError):
            doc = dict(ok=False, error=(err or out or "no output").strip()[-600:])
    for line in err.splitlines() if "manifest" not in doc else ():
        if line.startswith('{"manifest"'):
            doc["manifest"] = json.loads(line)["manifest"]
    return doc, proc.returncode, time.monotonic() - start


SERVER_WAIT = 3 * 3600  # an update of the shared ComfyUI stops it for a while
OWN = re.compile(r"ComfyUI (is not running|refused the connection)", re.I)
LOST = re.compile(r"connection (refused|reset)|remote end closed", re.I)


def away(answer):
    """The shared ComfyUI did not answer: in the error itself, or as the cause below a failed preflight. A lost
    connection that does not name it may be the picture checker's or another service's, so ComfyUI is asked."""
    causes = [e.get("cause") for e in answer.get("errors") or [] if isinstance(e, dict)]
    text = str(answer.get("error"))
    if OWN.search(text) or {"server_down", "timeout"} & set(causes):
        return True
    return bool(LOST.search(text)) and not server_answers()


def run_job(job, priority, limit):
    """`art run`, as `art` returns it. While the shared ComfyUI is down the job waits: this says nothing about a block."""
    end = time.monotonic() + SERVER_WAIT
    while True:
        answer = art("run", job, "--priority", str(priority), limit=limit)
        if not away(answer[0]) or time.monotonic() >= end:
            return answer
        time.sleep(PAUSE)
        while not server_answers() and time.monotonic() < end:
            time.sleep(PAUSE)


PAUSE = 20


def server_answers():
    import urllib.request
    import art_config
    try:
        with urllib.request.urlopen(art_config.comfy()["url"].rstrip("/") + "/system_stats", timeout=5) as reply:
            return reply.status == 200
    except OSError:
        return False


# --- automatic findings -------------------------------------------------------------------------

def look_image(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        size = image.size
        image.thumbnail((512, 512))
        rgba = np.asarray(image.convert("RGBA")).astype(float)
    seen = rgba[..., 3] > 8
    if not seen.any():
        return size, ["empty picture: fully transparent"]
    if seen.all() or seen.mean() > .02:
        rgb = rgba[..., :3][seen]
        if rgb.mean() < 3:
            return size, ["black picture"]
        if rgb.std(axis=0).max() < 1 and seen.all():
            return size, ["picture of one flat colour"]
    return size, []


def ground_rim(path, ground):
    """True when the edge of a cutout still wears the colour of its old ground and its inside does not."""
    import numpy as np
    from PIL import Image, ImageFilter
    with Image.open(path) as image:
        a = np.asarray(image.convert("RGBA")).astype(float)
    solid = Image.fromarray(((a[..., 3] > 60) * 255).astype(np.uint8))
    if max(solid.size) < 48 or not np.asarray(solid).any():
        return False
    # Colour without brightness: a dark green edge is as wrong as a bright one.
    tone = a[..., :3] - a[..., :3].mean(axis=2, keepdims=True)
    hue = np.asarray(ground, float) - np.mean(ground)
    if np.linalg.norm(hue) < 60:  # a grey ground leaves no colour to find
        return False
    match = (tone @ hue / np.linalg.norm(hue) > 22) & (tone @ hue > .8 * np.linalg.norm(tone, axis=2) * np.linalg.norm(hue))
    inner = np.asarray(solid.filter(ImageFilter.MinFilter(7))) > 0
    rim = (np.asarray(solid) > 0) & ~inner
    return bool(rim.any() and inner.any() and match[rim].mean() > .2 + 1.5 * match[inner].mean())


def look_sound(path, floor=.003):
    import numpy as np
    import struct
    # Without the metadata: into a pipe, ffmpeg leaves the size of a long metadata chunk open, and the samples after it are not found.
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map_metadata", "-1", "-vn", "-c:a", "pcm_f32le", "-f", "wav", "-"],
                         capture_output=True, timeout=120, check=True).stdout
    channels, rate, pcm = 1, 0, np.zeros((0, 1), "<f4")
    if len(raw) >= 44 and raw[:4] in (b"RIFF", b"RF64") and raw[8:12] == b"WAVE":
        pos = 12
        while pos + 8 <= len(raw):
            tag, size = raw[pos:pos + 4], struct.unpack_from("<I", raw, pos + 4)[0]
            pos += 8
            if tag == b"fmt ":
                _, channels, rate = struct.unpack_from("<HHI", raw, pos)
                pos += size + (size & 1)
            elif tag == b"data":
                body = raw[pos:] if size == 0xFFFFFFFF else raw[pos:pos + size]
                ch = max(channels, 1)
                frames = len(body) // (4 * ch)
                pcm = np.frombuffer(body[:frames * 4 * ch], "<f4").reshape(frames, ch)
                break
            elif size == 0xFFFFFFFF:
                break
            else:
                pos += size + (size & 1)
    if not len(pcm) or rate <= 0:
        return 0, ["sound file without samples"]
    seconds = len(pcm) / rate
    if not np.isfinite(pcm).all():
        return seconds, ["sound holds invalid numbers"]
    level, found = np.abs(pcm), []
    if level.max() < floor:
        found.append("silent")
    else:
        clipped = float((level > .995).mean(axis=0).max())
        if clipped > .001:
            found.append(f"clipped: {clipped:.1%} of samples at full scale")
    return seconds, found


def look_clip(path):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", "scale=64:64", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, timeout=180, check=True).stdout
    film = np.frombuffer(raw, np.uint8).reshape(-1, 64, 64).astype(float)
    if not len(film):
        return ["video without frames"]
    if film.mean() < 3:
        return ["black video"]
    if len(film) > 1 and np.abs(np.diff(film, axis=0)).max() < 2:
        return ["video never moves"]
    return []


def look_model(path):
    import numpy as np
    import trimesh
    with path.open("rb") as f:
        head = f.read(12 + 8)
        packed = b"EXT_meshopt_compression" in f.read(int.from_bytes(head[12:16], "little"))
    if packed:  # trimesh cannot unpack it, and glbcheck tests such files itself
        return []
    scene = trimesh.load(path, force="scene")
    if not sum(len(getattr(g, "faces", ())) for g in scene.geometry.values()):
        return ["model without faces"]
    if scene.bounds is None or not np.isfinite(scene.bounds).all() or np.ptp(scene.bounds, axis=0).max() <= 0:
        return ["model with invalid size"]
    return []


def failed_checks(value, path=""):
    """Names of the checks a report says it failed."""
    if isinstance(value, dict):
        for key in ("ok", "pass", "passed"):
            if value.get(key) is False:
                yield str(value.get("name") or value.get("check") or path or "report")
                return
        for k, v in value.items():
            if k in ("stages", "tries") and value.get("ok") is True:  # the way to a good result: a mesh before its repair, a discarded try
                continue
            yield from failed_checks(v, f"{path}.{k}" if path else k)
    elif isinstance(value, list):
        if any(isinstance(v, dict) and "stage" in v and v.get("ok") is True for v in value):  # the same way in a file of its own
            return
        named = [v.get("stage") if isinstance(v, dict) else None for v in value]
        for i, v in enumerate(value):
            if "repair" in named and i < named.index("repair"):  # a mesh before its repair may be broken
                continue
            yield from failed_checks(v, f"{path}[{i}]")


def only_mono_loss(report):
    """wavcheck sets ok=false for any warning. Wide stereo that is quieter in mono (up to 6 dB) is a listening note, which the
    block's own warning already gives. Sound that mostly cancels itself in mono stays a finding."""
    mono = report.get("mono_downmix") if isinstance(report, dict) else None
    return (bool(mono) and report.get("ok") is False and report.get("integrity_ok") is True and mono["mono_to_stereo_ratio"] >= .5
            and all("mono downmix" in w for w in report["warnings"]))


CUTTERS = {"cutout", "maskparts", "partsplit", "segment"}
SHEETS = {"animate", "particles"}  # their size is one frame, the first file is the whole sheet
# The output a person should see first: result pictures, players and models before parts, parts before maps and data.
TELLING = [re.compile(p, re.I) for p in (
    r"(^|/)(comparison|preview|composite|contacts|sheet|bridges|transformed|recoloured|upscaled|lit)[^/]*\.(png|webp|gif|avif)$|\.(mp4|webm|glb)$",
    r"(^|/)(voice|mix|master|audio)[^/]*\.\w+$", r"\.(wav|ogg|mp3|flac)$", r"(^|/)(atlas|figure|tileset|pixel|pixels|out(?!side-diff)|pass)[^/]*\.(png|webp|svg)$",
    r"^(?!.*(mask|normal|height|depth|(^|/)ao|rough|metal|orm|emissive|ids|holes|rim|outline|shadow|silhouette|flow|positive|negative|-diff|labels)).*\.(png|webp|avif|gif|jpe?g|svg)$",
    r"\.(png|webp|avif|gif|jpe?g)$")]


def telling(names, show=(), last=()):
    """Files in the order a reviewer needs them. `show` is the recipe's own order, as file name patterns."""
    def rank(name):
        if name in last:
            return 999
        name = name.removeprefix("out/")
        for i, pattern in enumerate(show):
            if fnmatch(name, pattern):
                return i
        return len(show) + next((i for i, p in enumerate(TELLING) if p.search(name)), len(TELLING))
    return sorted(names, key=rank)


def lead(folder, sample, look, threads=4):
    """Draw the lead picture of a finished sample. A lead that fails says so and never fails the sample."""
    given = ["in/" + p.relative_to(folder / "in").as_posix() for p in sorted((folder / "in").rglob("*")) if p.is_file()]
    files, last = [*given, *sample["prepared"], *sample["outputs"]], sample.get("tiny", ())
    parts = look.get("lead") or samples_lead.usual(files, telling(sample["outputs"], look.get("show", ()), last))
    # A hard case may leave an input out, and a block may rightly find nothing (`maybe`).
    parts = [{"file": p} if isinstance(p, str) else p for p in parts]
    parts = [p for p in parts if not (p.get("maybe") or p["file"].startswith("in/")) or samples_lead.matches(p["file"], files)] or parts
    sample.pop("lead", None)
    try:
        sample["lead"] = samples_lead.make(folder, parts, files, lambda text: sentence(text, folder, sample["outputs"]) or text, threads)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, IndexError, StopIteration, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"[:300]


def redraw(folder, only=(), first=False, at_once=6):
    """New lead pictures for a finished report, from its stored files and the recipes of today."""
    recipes, report = si.load(), Report(folder)
    rows = [s for s in report.samples.values() if s["status"] == "done" and (not only or s["kind"] in only) and (s["index"] == 0 or not first)]
    for kind in {s["kind"] for s in rows}:
        if kind in recipes and "error" not in recipes[kind]:
            report.meta["kinds"][kind] = facts(recipes[kind])

    def one(sample):
        bad = lead(folder / "samples" / sample["id"], sample, report.meta["kinds"][sample["kind"]])
        report.save(sample)
        return sample["id"], bad

    with ThreadPoolExecutor(at_once) as pool:
        return {name: bad for name, bad in pool.map(one, rows) if bad}


def facts(recipe):
    """What a report keeps of a recipe, so that its page needs nothing else."""
    return {k: recipe[k] for k in ("category", "for", "look_for", "show", "say", "lead") if k in recipe}


def tiny(folder, outputs):
    """Pictures of a few pixels, such as the one-pixel map of a plain colour. They are listed last."""
    from PIL import Image
    found = []
    for name in outputs:
        if Path(name).suffix.lower() in IMAGE:
            with contextlib.suppress(OSError), Image.open(folder / name) as image:
                if min(image.size) < 8:
                    found.append(name)
    return found


def sentence(template, folder, outputs):
    """The recipe's `say` filled from the block's first JSON file: {a.b.0} is a value, {#a.b} how many it holds.
    {text} is the start of the first text file, without its markup."""
    if template and "{text}" in template:
        path = next((folder / n for n in outputs if Path(n).suffix in (".srt", ".vtt", ".ttml", ".txt")), None)
        text = " ".join(re.sub(r"<[^>]*>", " ", path.read_text(encoding="utf8")).split()) if path else "nothing"
        return template.replace("{text}", text[:300] + "…" * (len(text) > 300))
    path = next((folder / n for n in outputs if n.endswith(".json")), None)
    if not template or not path:
        return None
    doc = read(path)

    def value(match):
        found = doc
        for part in match[2].split("."):
            if part == "*" and isinstance(found, (dict, list)):
                found = next(iter(found.values() if isinstance(found, dict) else found), None)
            elif isinstance(found, list) and part.lstrip("-").isdigit() and abs(int(part)) < len(found) + (part[0] == "-"):
                found = found[int(part)]
            else:
                found = found.get(part) if isinstance(found, dict) else None
        if match[1]:
            return str(len(found or ()))
        if isinstance(found, (list, dict)):
            return ", ".join(str(v.get("code", v)) if isinstance(v, dict) else str(v) for v in list(found)[:6]) or "none"
        if found is None or isinstance(found, bool):
            return {True: "yes", False: "no", None: "not given"}[found]
        return f"{found:.3g}" if isinstance(found, float) else str(found)
    return re.sub(r"\{(#?)([\w.*-]+)\}", value, template)


def wanted_size(step):
    if step.get("kind") in SHEETS:
        return None
    w, h = step.get("width"), step.get("height")
    if type(w) is int and type(h) is int:
        return w, h
    size = step.get("size")
    return tuple(size) if isinstance(size, list) and len(size) == 2 and all(type(v) is int for v in size) else None


def old_ground(sample, folder):
    """The even colour a kind that cuts out had to remove, or None."""
    import numpy as np
    from PIL import Image, ImageColor
    if sample["kind"] == "vid2sheet":
        return next((ImageColor.getrgb(i["ground"]) for i in sample["inputs"].values() if "ground" in i), None)
    if sample["kind"] not in CUTTERS:
        return None
    first = next((folder / f for m in sample["made"].values() for f in m["files"] if f.endswith(".png")), None)
    if not first:
        return None
    with Image.open(first) as image:
        a = np.asarray(image.convert("RGB").resize((96, 96))).astype(int)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    middle = np.median(edge, axis=0)
    return tuple(middle) if np.abs(edge - middle).max(axis=1).mean() < 18 else None


def inspect(sample, folder, show=()):
    """Findings of a finished run. Only the first file decides on size: the rest are maps and sheets."""
    found, step = [], next(s for s in sample["steps"] if s["id"] == "sample")
    main = next(iter(telling(sample["outputs"], show)), None)
    lengths = {}  # of the sounds, by name
    for i, name in enumerate(sample["outputs"]):
        path, ext = folder / name, Path(name).suffix.lower()
        problems = []
        try:
            if not path.stat().st_size:
                problems = ["empty file"]
            elif ext in IMAGE:
                size, problems = look_image(path)
                if name == main and (ground := old_ground(sample, folder)) and ground_rim(path, ground):
                    problems.append("coloured rim: the edge still shows the colour of the old ground")
                if name != main or Path(name).stem in ("labels", "outside-diff"):  # one even value is a normal answer for a map, a mask or a palette
                    problems = [p for p in problems if p not in ("black picture", "picture of one flat colour")]
                    if sample["kind"] == "particles":  # a burst fades out before its last frames
                        problems = [p for p in problems if not p.startswith("empty")]
                want = wanted_size(step)
                if i == 0 and want and size != want:
                    problems.append(f"wrong size: {size[0]}x{size[1]}, asked for {want[0]}x{want[1]}")
            elif ext in SOUND:
                seconds, problems = look_sound(path, .0002 if sample["awkward"] == "quiet" else .003)  # a quiet input gives quiet parts
                lengths[name] = seconds
            elif ext in CLIP:
                problems = look_clip(path)
            elif ext == ".glb":
                problems = look_model(path)
            elif ext == ".json" and sample["category"] != "check":
                report = read(path)
                if path.name == "wavcheck.json" and only_mono_loss(report):
                    report.pop("ok")
                problems = [f"failed check: {n}" for n in list(dict.fromkeys(failed_checks(report)))[:4]]
        except Exception as exc:  # an unreadable file is a finding, never a stop
            problems = [f"cannot be read: {type(exc).__name__} {str(exc)[:120]}"]
        if sample["awkward"] == "clipped":  # the input was, on purpose
            problems = [p for p in problems if not p.startswith("clipped")]
        found += [f"{Path(name).name}: {p}" for p in problems]
    want, first = step.get("seconds"), next(iter(sample["outputs"]), None)
    # a goal may cut its result from a longer take: one sound of the right length is enough
    if first in lengths and isinstance(want, (int, float)) and all(abs(s - want) > max(.3, .15 * want) for s in lengths.values()):
        found.append(f"{Path(first).name}: wrong length: {lengths[first]:.1f} s, asked for {want} s")
    return found


# --- making inputs and running jobs -------------------------------------------------------------

class Report:
    def __init__(self, folder):
        self.folder, self.lock = folder, threading.Lock()
        self.meta = read(folder / "plan.json")
        self.samples = {s["id"]: s for s in self.meta.pop("samples")}
        for path in (folder / "samples").glob("*/sample.json"):
            with contextlib.suppress(ValueError):  # a power loss can break the last file: that sample runs again as planned
                row = read(path)
                self.samples[row["id"]] = row
        self.scratch, self.pool = SCRATCH / folder.name, {}

    def save(self, sample):
        folder = self.folder / "samples" / sample["id"]
        si.settle(folder / f for f in [*(f for made in sample.get("made", {}).values() for f in made.get("files", ())), *sample.get("outputs", ())])
        with self.lock:
            write(folder / "sample.json", sample)
            write(self.folder / "report.json", dict(self.meta, samples=list(self.samples.values())))

    def finish(self, sample, status, findings=(), **more):
        sample.update(more, status=status, findings=list(findings))
        self.save(sample)
        say(sample=sample["id"], status=status, findings=sample["findings"], seconds=sample.get("seconds"))


def failure(result, sample):
    text = str(result.get("error") or result.get("detail") or "run failed").strip()
    if causes := [str(e.get("message") or e.get("class_type") or e.get("cause")) for e in result.get("errors") or [] if isinstance(e, dict)]:
        text += f" ({'; '.join(causes[:3])})"
    goal = is_goal(sample["steps"])
    step = result.get("failed_step") or next((s["id"] for s in real(sample["steps"]) if text.startswith(s["id"] + ":")), None)
    where = f" in the {'step' if goal else 'preparing step'} {step}" if step and step != "sample" else ""
    return f"failed{where}: {text[:500]}"


def put_input(report, sample, name, made):
    """Record a finished input: a copy for the page, its hash in the ledger."""
    folder = report.folder / "samples" / sample["id"] / "in"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{name}{made.suffix}"
    if made.is_dir():
        shutil.copytree(made, target, dirs_exist_ok=True)
        shown = [f"in/{target.name}/{p.name}" for p in sorted(target.iterdir())]
    else:
        shutil.copyfile(made, target)
        shown = [f"in/{target.name}"]
    sample["made"][name] = dict(path=made.relative_to(code_root).as_posix(), files=shown)
    report.save(sample)


def make_cpu(report, sample, name, spec, ledger):
    r = si.rng(sample["owner"], sample["attempt"], name)
    out = report.scratch / sample["id"] / name
    for _ in range(5):  # a repeated file takes the next numbers of the same generator
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        maker = si.makers()[spec["make"]]
        shown = {}
        if "subject" in spec:
            shown["file"] = samples_pool.pick(report.pool, spec["subject"])
            spec["prompt"] = shown["file"]["prompt"]
        if "room" in spec:
            shown["behind"] = samples_pool.pick(report.pool, spec["room"])
        if "on" in spec:  # made to fit an earlier input
            shown["on"] = code_root / sample["made"][spec["on"]]["path"]
        made = Path(maker(dict(spec, **shown), r, out))
        if shown or getattr(maker, "repeats", False):
            return put_input(report, sample, name, made)
        try:
            with WRITE:
                ledger.add(["f:" + si.digest(made)], sample["owner"])
            return put_input(report, sample, name, made)
        except si.Seen:
            continue
    raise ValueError(f"input {name} was used before in every draw")


def make_stock(report, sample, name, spec, ledger):
    from PIL import Image
    import samples_make
    out = report.scratch / sample["id"] / name
    out.mkdir(parents=True, exist_ok=True)
    database = os.environ.get("ARTPIPE_SAMPLE_STOCK")
    if not database and (development := os.environ.get("ARTPIPE_DEV_ROOT")):
        database = Path(development) / "tmp/unliked/families.sqlite3"
    if not database:
        raise ValueError("Set ARTPIPE_SAMPLE_STOCK to the stock database, or ARTPIPE_DEV_ROOT to its staging directory")
    with WRITE:
        path, _, key = si.stock(Path(database), runtime_home, ledger, sample["owner"])
    with Image.open(path) as image:
        made = samples_make.finish(image.convert("RGB"), spec, out / "stock.png")
    spec["stock"] = key
    spec.pop("prompt", None)  # the drawn brief does not describe this picture
    put_input(report, sample, name, made)


def draw_size(size):
    """Klein draws in steps of 16. An odd size is drawn a little larger and cut to size."""
    return [max(256, -(-v // 16) * 16) for v in size]


def run_steps(steps, limit=None, priority=None):
    """Run a job of input steps: (result document, {step id: file}), also for the steps before a failed one."""
    result, _, _ = run_job(json.dumps(dict(name="samples-inputs", steps=steps)), PRIORITY if priority is None else priority, limit or CARD_LIMIT)
    done = result.get("results") or {}
    if not done and result.get("manifest"):
        try:
            rows = read(runtime_home / result["manifest"]).get("steps", [])
            done = {r["id"]: r["result"]["path"] for r in rows if (r.get("result") or {}).get("path")}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            done = {}
    return result, {k: runtime_home / v for k, v in done.items()}


def fill_pool(report, names, ledger, card):
    """Make these subjects: drawn on the card when it may be used, else taken from our earlier runs."""
    scratch, run = report.scratch / "pool", lambda steps: run_steps(steps)[1]
    # Many samples wait for the pictures, so these go first. A film takes the place of any other sample.
    draw = lambda steps: run_steps(steps, priority=None if any(s["kind"] == "video" for s in steps) else max(PRIORITY, 2))[1]
    try:
        report.pool.update(samples_pool.fill(report.folder / "pool", names, report.meta["seed"], runtime_home, scratch, ledger, run,
                                             *([draw] if card else [])))
    except Exception as exc:  # samples then show another subject
        say(subjects=names, error=f"{type(exc).__name__} {str(exc)[:300]}")


def make_picture(report, sample, name, spec, ledger):
    """Draw one input picture with Klein. One job each: what is drawn is kept at once, whatever happens to the next."""
    from PIL import Image
    import samples_make
    w, h = draw_size(spec["size"])
    result, done = run_steps([dict(id="p0", kind="illustration", engine="klein", prompt=spec["prompt"], width=w, height=h,
                                   **samples_choice.settings("illustration", dict(engine="klein"), dict(width=0)),
                                   seed=si.rng(sample["owner"], sample["attempt"], name).randrange(2 ** 31))])
    if "p0" not in done:
        raise RuntimeError(result.get("error") or "no picture")
    out = report.scratch / sample["id"] / name
    out.mkdir(parents=True, exist_ok=True)
    with Image.open(done["p0"]) as image:
        image = image.convert("RGB")
    made = samples_make.finish(image, spec, out / "picture.png")
    with WRITE:
        try:
            ledger.add(["f:" + si.digest(made)], sample["owner"])
        except si.Seen:
            sample["repeated"] = True  # the prompt is new, so a repeated file is only worth a note
    put_input(report, sample, name, made)


def job_of(sample):
    def fill(value):
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        if isinstance(value, list):
            return [fill(v) for v in value]
        if isinstance(value, str) and value[:1] == "$":
            return sample["made"][value[1:]]["path"]
        return value
    if is_goal(sample["steps"]):
        return brief_of(fill(sample["steps"]), sample["seed"])
    return dict(name=f"samples-{sample['id']}"[:60], seed=sample["seed"], steps=fill(sample["steps"]))


def prepare(report, sample):
    """Preflight. Returns False when the CLI refuses the job, which is a finding of its own."""
    job = job_of(sample)
    path = report.scratch / sample["id"] / "job.json"
    write(path, job)
    write(report.folder / "samples" / sample["id"] / "job.json", job)
    plan, _, _ = art("plan", str(path), "--brief")
    if not plan.get("ok"):
        report.finish(sample, "refused", [failure(plan, sample).replace("failed", "refused by plan", 1)])
        return False
    never = [r["reason"] for r in plan.get("runnability", []) if r.get("verdict") == "never"]
    if never:
        report.finish(sample, "refused", [f"cannot run on this machine: {never[0]}"])
        return False
    sample.update(needs=plan.get("needs", []), bundle=plan.get("bundle", {}), estimate=plan.get("estimated_seconds") or 30)
    return True


def stretched(path):
    """A 16-bit map as an 8-bit picture from its darkest to its brightest value, or None for any other picture."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.mode[0] not in "IF":
            return None
        a = np.asarray(image).astype(float)
    low, high = a.min(), a.max()
    target = path.with_name(f"{path.stem}.stretched.png")
    Image.fromarray(((a - low) / max(high - low, 1e-9) * 255).astype(np.uint8)).save(target)
    path.unlink()  # the report shows this copy; the run keeps the original
    return target


def collect(report, sample, result):
    """Copy what the step delivers, first file first, and name what the preparing steps made."""
    target = report.folder / "samples" / sample["id"] / "out"
    shutil.rmtree(target, ignore_errors=True)
    outputs, prepared = [], []
    goal = is_goal(sample["steps"])  # all steps of a goal are what the caller gets
    for step in real(sample["steps"]):
        first = (result.get("results") or {}).get(step["id"])
        if not first:
            continue
        first = runtime_home / first
        root = next((p for p in [first, *first.parents] if p.name == step["id"]), first.parent)
        names = [first, *(root / n for n in sample["bundle"].get(step["id"], []))]
        if (goal or step["id"] == "sample") and root.is_dir():
            # Render passes precede the finished sound. Keep any named as a result or bundle file above.
            names += sorted(p for p in root.rglob("*") if p.is_file()
                            and not (p.suffix.lower() in SOUND and re.fullmatch(r"pass-[0-9]{2,}", p.stem)))
        files = []
        for p in names:
            files += sorted(p.iterdir()) if p.is_dir() else [p]
        seen = [p for p in dict.fromkeys(files) if p.is_file() and p.suffix.lower() in SHOWN]
        if not goal and step["id"] != "sample":  # its main file and the files a later step reads or the lead picture shows
            read_later = re.findall(rf'"@{re.escape(step["id"])}/([^"]+)"', json.dumps(sample["steps"]))
            shown = [p["file"] if isinstance(p, dict) else p for p in report.meta["kinds"].get(sample["kind"], {}).get("lead") or ()]
            shown = [n.removeprefix(step["id"] + "/") for n in shown if n.startswith(step["id"] + "/")]
            seen = list(dict.fromkeys([*seen[:1], *(p for n in [*read_later, *shown] for p in sorted(root.glob(n)) if p.is_file())]))
        if len(seen) > 60:  # what the lead picture shows stays, however many layers come before it
            wanted = [p["file"] if isinstance(p, dict) else p for p in report.meta["kinds"].get(sample["kind"], {}).get("lead") or ()]
            seen = [seen[0], *sorted(seen[1:], key=lambda p: not (p.is_relative_to(root) and p.relative_to(root).as_posix() in wanted))]
        for p in seen[:60]:
            name = p.relative_to(root) if p.is_relative_to(root) else Path(p.name)
            copy = target / ("" if step["id"] == "sample" else step["id"]) / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, copy)
            if p.suffix.lower() == ".png" and (grey := stretched(copy)):
                copy = grey
            (outputs if goal or step["id"] == "sample" else prepared).append(copy.relative_to(target.parent).as_posix())
    return outputs, prepared


CARD = {"cuda", "qwen-cuda", "mvadapter"}
PRIORITY = 1  # of our jobs in the shared queue
LONG = 60  # seconds: a longer sample for the card waits for the short ones


def takes_card(step):
    """Whether a step counted as processor work loads a model on the card by itself, as its block's code does it.
    Its groups and manifest do not say so."""
    import depth_map
    import litsprite
    import textblock
    kind, device = step["kind"], step.get("device")
    if device == "cpu":
        return False
    if kind == "depth":  # the small model goes wherever a card is
        return depth_map.small(step)
    if kind == "litsprite":
        return litsprite.engine(step) == "da2_small"
    if kind == "light_split":  # `auto` picks Marigold by the picture, which is not there yet
        return step.get("engine", "auto") != "cpu"
    if kind == "machine_read":  # finding parts segments them
        return step.get("layout", "discover") == "discover"
    if kind == "transcriptalign":
        return device == "auto" and step.get("engine") != "energy"
    if kind == "dircheck":
        return bool(step.get("identity_check")) and step.get("identity_device", "auto") != "cpu"
    if kind == "textblock":  # a drawn fill is a job of its own for a picture model
        return step.get("mode") == "remove" and step.get("fill") in set(textblock.FILL_ENGINES) - {"cpu", "lama"}
    return False


def needs(steps):
    """(resource groups, whether a model step takes the card), both from the tool's own declarations:
    its groups, the card memory in a block's manifest, and the device a step names or its kind takes by default."""
    import contract
    import registry
    import steer
    groups, card, kinds = set(), False, contract.describe()
    try:
        steps = real(steps)
    except (ValueError, KeyError, TypeError):  # refused later by plan
        return ["cpu"], False
    for step in steps:
        try:
            names = steer.resources([step])
        except (ValueError, KeyError, TypeError):  # refused later by plan
            names = ["cpu"]
        block = registry.PLUGINS.get(step["kind"], {})
        device = step.get("device") or ((kinds.get(step["kind"]) or {}).get("defaults") or {}).get("device")
        groups.update(names)
        card |= (any(n.startswith("comfy/") or n in CARD or n.startswith("qwen-") and n != "qwen-cpu" for n in names)
                 or device == "cuda" or takes_card(step)
                 or device != "cpu" and bool((block.get("resources") or {}).get("vram_mib")))
    return sorted(groups), card


def leases(manifest):
    """[(seconds in the queue, seconds on the card)] of a run, as the queues recorded them. Each card has its own."""
    root, found = runtime_home / "data/artpipe", []
    for path in (root / "broker.sqlite3", *root.glob("cuda-[0-9]*/broker.sqlite3")):
        try:
            with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)) as db:
                found += [(took - at, end - took) for at, took, end in db.execute(
                    "SELECT submitted, claimed, finished FROM jobs WHERE json_extract(job,'$.step_scope') LIKE ? || '/%' "
                    "AND claimed IS NOT NULL AND finished IS NOT NULL", (Path(manifest).parent.name,))]
        except (sqlite3.Error, TypeError):
            continue
    return found


def patience(sample, home=None):
    """Seconds this job may take: ten times its estimate or the longest run of its kind so far, and more after each stop."""
    times = [sample.get("estimate") or 0]
    for folder in reports(home or runtime_home):
        with contextlib.suppress(OSError, ValueError):
            times += [s.get("seconds") or 0 for s in read(folder / "report.json")["samples"] if s["kind"] == sample["kind"]]
    return round(max(CARD_LIMIT if sample["card"] else CPU_LIMIT, 10 * max(times), 4 * sample.get("limit", 0)))


HELD = "Another program held the memory of the card."


def card_was_taken(text):
    """True when a worker outside ComfyUI gave up because the card had too little memory free. It says so itself or in its log."""
    for log in re.findall(r"see ([^\s()]+\.log)", text):
        with contextlib.suppress(OSError):
            text += (runtime_home / log).read_text(encoding="utf8", errors="replace")[-4000:]
    return bool(re.search(r"\d MiB (is )?free\b(?! VRAM)", text))


def run_one(report, sample, limit=CPU_LIMIT):
    path = report.scratch / sample["id"] / "job.json"
    result, code, seconds = run_job(str(path), PRIORITY, limit)
    held = leases(result.get("manifest"))
    seconds = max(0, seconds - sum(wait for wait, _ in held))
    more = dict(seconds=round(seconds, 1), manifest=result.get("manifest"), on_card=round(sum(t for _, t in held), 1))
    sample.pop("note", None)
    if result.get("timeout"):
        return report.finish(sample, "stopped", limit=limit, **more, note=f"Stopped by the time limit of the sample tool after {limit} s. "
                             "This says nothing about the block: resume runs it again with more time.")
    if code or not result.get("ok"):
        text = failure(result, sample)
        if card_was_taken(text):
            return report.finish(sample, "stopped", **more, note=HELD + " This says nothing about the block: resume runs it again.")
        with contextlib.suppress(OSError, KeyError, TypeError):  # what a block made and then refused, so that a person can judge the refusal
            made = runtime_home / Path(result["manifest"]).parent / "sample"
            first = next((f for f in sorted(made.rglob("*")) if f.is_file() and f.suffix.lower() in SHOWN - {".json"}), None)
            if first:
                sample["outputs"], _ = collect(report, sample, dict(results=dict(sample=first.relative_to(runtime_home).as_posix())))
        return report.finish(sample, "failed", [text], **more)
    try:
        sample["outputs"], sample["prepared"] = collect(report, sample, result)
        folder, look = report.folder / "samples" / sample["id"], report.meta["kinds"].get(sample["kind"], {})
        found = inspect(sample, folder, look.get("show", ()))
        sample["said"] = sentence(look.get("say"), folder, sample["outputs"])
        sample["tiny"] = tiny(folder, sample["outputs"])
        if bad := lead(folder, sample, look):
            found.append(f"no lead picture: {bad}")
        if held and not sample["card"]:
            found.append("took the card although the tool declares it as processor work")
        if not sample["outputs"]:
            found.append("no file to show")
        if seconds > max(120, 10 * sample["estimate"]):
            sample["note"] = f"Slower than planned: {seconds:.0f} s, the plan said {sample['estimate']:.0f} s."
    except OSError as exc:
        found = [f"outputs cannot be read: {exc}"]
    if result.get("noise"):
        found.append(f"the answer on standard output is not pure JSON, this text stands before it: {result['noise']}")
    warnings = result.get("warnings") or {}
    if isinstance(warnings, dict):
        warnings = [w for rows in warnings.values() for w in rows] if is_goal(sample["steps"]) else warnings.get("sample") or []
    sample["warnings"] = [str(w)[:300] for w in (warnings if isinstance(warnings, list) else [warnings])]
    for machine, said in sample.get("elsewhere", {}).items():
        if said and not re.search("Missing (models|weights)|no result came back|" + HELD, str(said)):  # that says nothing about the kind
            too_much(machine, [sample["kind"]])
    report.finish(sample, "done", found, **more)


def usual(home=None):
    """{kind: median seconds of its finished samples in all reports}."""
    times = {}
    for folder in reports(home or runtime_home):
        with contextlib.suppress(OSError, ValueError):
            for s in read(folder / "report.json")["samples"]:
                if s.get("seconds") and s.get("status") == "done":
                    times.setdefault(s["kind"], []).append(s["seconds"])
    return {kind: statistics.median(t) for kind, t in times.items()}


def batch_of(samples, times):
    """The next samples for another machine: short kinds first, whole kinds together, up to SENT_SECONDS of work."""
    def cost(s):
        return times.get(s["kind"]) or s.get("estimate") or 60

    part, total = [], 0
    for s in sorted(samples, key=lambda s: (cost(s), s["kind"], s["id"])):
        if part and (len(part) == SENT or total + cost(s) > SENT_SECONDS):
            break
        part.append(s)
        total += cost(s)
    return part


def by_model(samples, last=frozenset({"comfy/klein"})):
    """Order jobs so that each model loads as rarely as possible: next comes the group sharing most with the last one.
    The input pictures leave Klein loaded, so its group goes first."""
    groups = {}
    for s in sorted(samples, key=lambda s: s["id"]):
        groups.setdefault(frozenset(s["needs"]) or frozenset([s["kind"]]), []).append(s)
    order = []
    while groups:
        key = min(groups, key=lambda g: (-len(g & last), len(g - last), sorted(g)))
        order += groups.pop(key)
        last = set(key)
    return order


def waiting_for_card(report):
    """What a run without the card left over, in the order it will run."""
    left = [s for s in report.samples.values() if s["status"] == "planned"]
    drawn = [f"{s['id']}/{n}" for s in left for n, spec in s["inputs"].items()
             if spec["make"] == "picture" and n not in s["made"]]
    why = {s["id"]: s["waits"] for s in left if "waits" in s}
    return dict(samples=len(left), input_pictures=len(drawn), kinds=sorted({s["kind"] for s in left}), **({"why": why} if why else {}))


def execute(report, ledger, on=(), remote=False, card=True, jobs_at_once=CPU_JOBS, tickets=CARD_JOBS, leave=()):
    """Run what is planned. `on` names other machines that take GPU work first; `remote` is such a machine itself.
    Without `card`, only processor kinds run and the rest stays planned for a later resume. With no `tickets` this machine's
    card is left alone: the others take what they can and the rest stays planned. Kinds in `leave` stay planned too.
    Jobs go through the shared queue like anyone's: only their model steps hold the card, and processor work runs beside them.
    Every sample starts as soon as its own inputs are there. While samples are ready, one ticket at most draws inputs for the others.
    Short samples go first, so that a fault shows early: by their kind's time so far, and a sample for the card whose plan or
    kind says more than LONG seconds is held back until no short one for the card is left."""
    for s in report.samples.values():
        if s.pop("waits", None):
            s.pop("note", None)
        if s["status"] == "stopped":  # it gets more time now
            s["status"] = "planned"
    todo = [s for s in report.samples.values() if s["status"] == "planned" and s["kind"] not in leave]
    on, gone = on if card else (), set()  # `gone`: machines that stopped answering in this run
    if on:
        recipes = si.load()
        for s in todo:  # a recipe may allow more machines since the plan was written
            s["where"] = recipes.get(s["kind"], {}).get("where", ["desktop"])
    say(report=report.folder.name, to_run=len(todo))
    here_is = version()
    for s in todo:
        s["needs"], s["card"] = needs(s["steps"])
        if not remote:
            s["version"] = here_is
        mend(s, report.folder / "samples" / s["id"])
    processor, models = ThreadPoolExecutor(jobs_at_once), ThreadPoolExecutor(max(1, tickets))
    painters = ThreadPoolExecutor(max(1, tickets - 1))  # draws the subjects and leaves one ticket for what is ready
    times, late = usual(), set()  # `late`: long samples for the card, planned and held back

    def expected(sample):
        return max(sample.get("estimate") or 0, times.get(sample["kind"]) or 0)

    def missing(sample):
        """Pictures that Klein still has to draw for it."""
        return [(sample, n, i) for n, i in sample["inputs"].items() if n not in sample["made"] and i["make"] == "picture" and i.get("from", "new") == "new"]

    def subjects(rows):
        return set(samples_pool.wanted([dict(inputs={n: i for n, i in s["inputs"].items() if n not in s["made"]}) for s in rows]))

    def ready(sample):
        for name, spec in sample["inputs"].items():
            if name in sample["made"]:
                continue
            try:
                (make_stock if spec["make"] == "picture" else make_cpu)(report, sample, name, spec, ledger)
            except samples_pool.Missing as exc:
                if card and tickets:  # the card was there to make it and did not
                    return report.finish(sample, "failed", [f"input {name} could not be made: {exc}"])
                sample["waits"] = sample["note"] = f"Waits for the card: {exc}, and only the card makes one."
                return report.save(sample)
            except Exception as exc:
                return report.finish(sample, "failed", [f"input {name} could not be made: {type(exc).__name__} {str(exc)[:300]}"])

    def go(sample):
        try:
            if sample["status"] == "planned":
                ready(sample)
            if sample["status"] != "planned" or set(sample["inputs"]) - set(sample["made"]):
                return
            if sample.get("drawing"):  # another machine wants only its inputs
                return report.finish(sample, "drawn")
            if sample["id"] not in late:
                if not prepare(report, sample):
                    return
                if sample["card"] and expected(sample) > LONG:
                    late.add(sample["id"])
                    return True  # not yet: the short ones go first
            run_one(report, sample, patience(sample))
        except Exception as exc:
            report.finish(sample, "failed", [f"sample tool error: {type(exc).__name__} {str(exc)[:300]}"])

    def draw(sample, name, spec):
        try:
            if sample["status"] == "planned":
                make_picture(report, sample, name, spec, ledger)
        except Exception as exc:
            report.finish(sample, "failed", [f"input picture could not be drawn: {type(exc).__name__} {str(exc)[:300]}"])

    def here(rows, drawing):
        """These samples on this machine. `drawing` is {subject: the work that makes it}."""
        pictures = [p for s in sorted(rows, key=lambda s: (s["card"], s["id"])) for p in missing(s)]
        first = {s["id"]: {drawing[n] for n in subjects([s]) if n in drawing} for s in rows}
        work_of, sent = {}, {}  # {work: the pictures or samples it is about}, {work: the one sample it runs}
        waiting, undrawn, done, last = list(rows), Counter(s["id"] for s, _, _ in pictures), set(), frozenset({"comfy/klein"})
        active = dict.fromkeys(drawing.values(), "subjects")

        def is_ready(s):
            # A subject that could not be made has a stand-in once all others are there.
            return not undrawn[s["id"]] and first[s["id"]] <= done and (subjects([s]) <= set(report.pool) or set(drawing.values()) <= done)

        def deal(machine):
            """Give a free machine ready samples, short kinds first, else some input pictures to draw."""
            able = [s for s in waiting if s["card"] and is_ready(s) and fits(s, machine)]
            if able:
                part = batch_of(able, times)
                for s in part:
                    waiting.remove(s)
                active[work := elsewhere.submit(away, part, machine)] = machine
                work_of[work] = part
            elif "drawing" not in unfit().get(machine, []) and pictures:
                part = [pictures.pop() for _ in range(min(DRAWN, len(pictures)))]
                active[work := elsewhere.submit(draw_away, part, machine)] = "drawn on " + machine
                work_of[work] = part

        while True:
            for s in sorted((s for s in waiting if not s["card"] and is_ready(s)), key=lambda s: (expected(s), s["id"])):
                waiting.remove(s)
                active[processor.submit(go, s)] = "processor"
            for machine in on:
                # Two at a time: the second starts when the first has run, while its results are still copied.
                if machine not in gone and sum(what in (machine, "drawn on " + machine) for what in active.values()) < 2:
                    deal(machine)
            while min(sum(what == "subjects" for what in active.values()), max(1, tickets - 1)) + sum(what in ("picture", "sample") for what in active.values()) < tickets:
                able = [s for s in waiting if s["card"] and is_ready(s)]
                if any(s["card"] and s["id"] not in late for s in waiting):
                    able = [s for s in able if s["id"] not in late]
                # What only this machine can do comes first, so the others keep work.
                able = by_model([s for s in able if not any(fits(s, m) for m in on)] or able, last)
                if pictures and (not able or "picture" not in active.values()):
                    active[work := models.submit(draw, *pictures[0])] = "picture"
                    work_of[work] = [pictures.pop(0)]
                elif able:
                    waiting.remove(able[0])
                    last = frozenset(able[0]["needs"])
                    active[work := models.submit(go, able[0])] = "sample"
                    sent[work] = able[0]
                else:
                    break
            if not active:
                return
            for work in wait(active, return_when=FIRST_COMPLETED).done:
                answered = work.result()
                what, part = active.pop(work), work_of.pop(work, [])
                if (one := sent.pop(work, None)) and answered:  # planned, and long: back into the line
                    waiting.append(one)
                if answered is False:
                    gone.add(what.removeprefix("drawn on "))
                if what in on:  # what failed there is not planned for it again, but runs here
                    waiting += [s for s in part if s["status"] == "planned"]
                for one in part if what not in on else ():
                    if what == "picture" or one[1] in one[0]["made"]:
                        undrawn[one[0]["id"]] -= 1
                    else:
                        pictures.insert(0, one)
                done.add(work)

    def away(rows, machine):
        for s in rows:
            ready(s)
        return send(report, [s for s in rows if s["status"] == "planned"], machine, ledger)

    def draw_away(part, machine):
        rows = {s["id"]: s for s, _, _ in part}
        return send(report, [dict(s, inputs={n: i for one, n, i in part if one is s}, made={}, steps=[], drawing=True) for s in rows.values()], machine, ledger)

    if not card:  # samples that also need a drawn picture wait, and so do their subjects
        todo = [s for s in todo if not s["card"] and not missing(s)]
    report.pool = samples_pool.load(report.folder / "pool")
    if card and not tickets:  # new subjects need our card, so samples that show one of them wait
        todo = [s for s in todo if subjects([s]) <= set(report.pool)]
    names = sorted(subjects(todo) - set(report.pool))
    if names:
        say(subjects=len(names), source="new pictures" if card else "earlier runs")
    parts = [names]
    if card:  # what is drawn already is ready first, the rest is one job for its model, and each film is ready on its own
        there = {n for n in names if not n.startswith("film") and (report.scratch / "pool" / f"{n}-0.png").is_file()}
        parts = [[n for n in names if n in there], [n for n in names if n not in there and not n.startswith("film")], *([n] for n in names if n.startswith("film"))]
    drawing = {}
    for part in filter(None, parts):
        drawing.update(dict.fromkeys(part, (painters if card else processor).submit(fill_pool, report, part, ledger, card)))
    if not card:
        here(todo, drawing)
        report.meta["waiting"] = waiting_for_card(report)
        return write(report.folder / "report.json", dict(report.meta, samples=list(report.samples.values())))
    report.meta.pop("waiting", None)
    with ThreadPoolExecutor(max(1, 2 * len(on))) as elsewhere:
        here(todo, drawing)
    if not tickets and (left := waiting_for_card(report))["samples"]:
        report.meta["waiting"] = left
        return write(report.folder / "report.json", dict(report.meta, samples=list(report.samples.values())))
    report.meta["finished"] = datetime.now(timezone.utc).isoformat()
    write(report.folder / "report.json", dict(report.meta, samples=list(report.samples.values())))


UNABLE = re.compile(r"out of memory|\bMiB\b|not enough|not installed|no such file or directory|killed", re.I)  # the machine, not the block


def too_much(machine, kinds):
    """Send these kinds to this machine no more."""
    with WRITE:
        known = unfit()
        known[machine] = sorted({*known.get(machine, []), *kinds})
        write(base() / "machines.json", known)


def unfit():
    """{machine: kinds it could not do: it said so itself, or the desktop then did the same sample}."""
    try:
        return read(base() / "machines.json")
    except (OSError, ValueError):
        return {}


def fits(sample, machine):
    """True when the recipe allows the machine and neither this sample nor its kind failed there before."""
    return (machine in sample["where"] or machine == os.environ.get("ARTPIPE_SAMPLES_GENERAL_LANE")) and machine not in sample.get("elsewhere", {}) and sample["kind"] not in unfit().get(machine, [])


def mend(sample, folder):
    """After a crash: inputs whose working copy is gone or cut short come back from the report, and what the report lost is made again."""
    for name, made in list(sample["made"].items()):
        target, stored = code_root / made["path"], [folder / f for f in made["files"]]
        if not stored or not all(f.is_file() and f.stat().st_size for f in stored):
            del sample["made"][name]
            if target.is_file():
                target.unlink()
        elif any(not (w := target / f.name if target.is_dir() else target).is_file() or w.stat().st_size != f.stat().st_size for f in stored):
            restore(dict(made={name: made}), folder)


def restore(sample, folder):
    """Put stored inputs back where the job expects them."""
    for made in sample["made"].values():
        target, source = code_root / made["path"], folder / made["files"][0]
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.parent.name != "in":
            shutil.copytree(source.parent, target, dirs_exist_ok=True)
        else:
            shutil.copyfile(source, target)


def send(report, rows, machine, ledger):
    """Run samples on another machine with node-run. What is refused or fails there stays planned for this one.
    Returns False when the machine did not answer."""
    if not rows:
        return True
    name = f"samples-{report.folder.name[4:15]}-{secrets.token_hex(2)}"
    local = report.scratch / f"batch-{name}"
    write(local / "plan.json", dict(report.meta, samples=rows, batch=name))
    extra = [local, *(report.scratch / s["id"] for s in rows if (report.scratch / s["id"]).is_dir())]
    runner = runtime_home / NODE_RUN
    say(sent_to=machine, name=name, samples=len(rows))
    command = [str(runner), "start", machine, name, *(v for p in extra for v in ("--with", str(p))), "--",
               f"tools/dev/art-dev samples batch {(local / 'plan.json').relative_to(code_root)}"]
    # node-run stages what it copies under the checkout it is started in. Its log stays out of the folder it copies.
    path = local.with_suffix(".log")
    with path.open("ab") as log:
        code = subprocess.run(command, cwd=code_root, stdout=log, stderr=log).returncode
        lost, end = 0, time.monotonic() + BUSY_LIMIT
        while code == 76 and lost < 5 or code == 75 and time.monotonic() < end:  # 75: the machine works for someone else
            lost += code == 76
            time.sleep(20)
            again = code == 76 or b"copying " in path.read_bytes()  # what was copied stays there
            code = subprocess.run([str(runner), "resume", machine, name] if again else command, cwd=code_root, stdout=log, stderr=log).returncode
    back = runner.parent / "results" / machine / name / "files/code/output/samples" / name / "samples"
    if code or not back.is_dir():
        say(machine=machine, gave_up=f"node-run ended with {code}", log=str(path))
        return False
    bad = {}
    for sample in rows:
        source = back / sample["id"]
        if not (source / "sample.json").is_file():
            if not sample.get("drawing"):  # or it would be sent again and again
                sample["elsewhere"] = {machine: ["no result came back"]}
            continue
        result = read(source / "sample.json")
        own = report.folder / "samples" / sample["id"]
        if not sample.get("drawing"):
            shutil.copytree(source, own, dirs_exist_ok=True)
        elif (source / "in").is_dir():
            shutil.copytree(source / "in", own / "in", dirs_exist_ok=True)
        restore(result, source)
        with WRITE:
            for path in sorted({(source / f) for m in result["made"].values() for f in m["files"]}):
                try:
                    ledger.add(["f:" + si.digest(path)], sample["owner"])
                except si.Seen:
                    result["repeated"] = True
        if sample.get("drawing"):
            sample = report.samples[sample["id"]]
            sample["made"].update(result["made"])
            say(sample=sample["id"], drawn_on=machine, inputs=sorted(result["made"]))
            if result["status"] != "drawn":
                bad["drawing"] = result["findings"]
        elif result["status"] == "done":
            sample.update(result, machine=machine)
            say(sample=sample["id"], status="done", machine=machine, findings=sample["findings"])
        elif result["status"] == "stopped" and HELD in result.get("note", "") and not sample.get("held"):  # it may go there once more
            sample.update(made=result["made"], held=True)
            say(sample=sample["id"], stopped_on=machine, note=result["note"])
        else:  # the desktop decides whether it is the block's fault
            result["findings"] = result["findings"] or [result.get("note") or "no reason given"]
            sample.update(made=result["made"], elsewhere={machine: result["findings"]})
            if UNABLE.search(str(result["findings"])) and HELD not in str(result["findings"]):
                bad.setdefault(sample["kind"], result["findings"])
            say(sample=sample["id"], failed_on=machine, findings=result["findings"])
        report.save(sample)
    if bad:
        too_much(machine, bad)
    return True


def batch(path):
    """The other machine's side of send()."""
    global CARD_LIMIT, SERVER_WAIT
    SERVER_WAIT = 0
    CARD_LIMIT = 30 * 60  # what hangs here goes back to the desktop
    doc = read(path)
    # node-run collects this checkout and every new file under the shared runtime output.
    # Keep the growing report private until fetch. Cleaning the lane removes only its own batch.
    folder = code_root / "output/samples" / doc.pop("batch")
    for sample in doc["samples"]:  # only the working copies of finished inputs were sent
        for made in sample["made"].values():
            work = code_root / made["path"]
            for f in made["files"]:
                source, target = work / Path(f).name if work.is_dir() else work, folder / "samples" / sample["id"] / f
                if source.is_file():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
    write(folder / "plan.json", doc)
    report = Report(folder)
    report.scratch = SCRATCH / doc["report"]
    execute(report, si.Ledger(folder / "ledger.jsonl", dry=True), remote=True)
    return dict(ok=True, report=doc["report"])


# --- commands ------------------------------------------------------------------------------------

def from_stock(sample):
    """Without the card a CPU kind takes an unused local picture instead of a drawn one, where one can stand in and the recipe does not say `from`."""
    for spec in sample["inputs"].values():
        if spec["make"] == "picture" and "from" not in spec and spec.get("of", "any") in ("any", "scene", "object", "creature", "building") \
                and spec.get("background", "scene") != "plain" and spec.get("awkward") not in si.PHRASES:
            spec["from"] = "stock"


LEFT = "left for a later pass"


def version():
    """The commit this checkout runs, with a mark when files differ from it."""
    return subprocess.run(["git", "describe", "--always", "--dirty", "--exclude", "*"], cwd=code_root, capture_output=True, text=True).stdout.strip()


def draw_kinds(kinds, recipes, known, seed, ledger, args):
    """(samples, {kind: why it has none}, {kind: facts}) of these kinds."""
    samples, missing, info, used = [], {}, {}, samples_choice.counter()
    for kind in kinds:
        recipe = recipes.get(kind)
        if not recipe or "error" in recipe or "skip" in recipe:
            missing[kind] = (recipe or {}).get("error") or (recipe or {}).get("skip") or "no recipe"
            continue
        if kind not in known:
            missing[kind] = "this checkout has no such block yet"
            continue
        recipe = dict(recipe, samples=args.n or recipe.get("samples", 3))
        info[kind] = facts(recipe)
        for i in range(recipe["samples"]):
            row = dict(id=f"{kind}-{i + 1}", kind=kind, category=recipe["category"], index=i, number=recipe["samples"],
                       where=recipe.get("where", ["desktop"]), status="planned", findings=[], made={}, outputs=[], prepared=[])
            try:
                row.update(si.fresh(kind, recipe, seed, i, ledger))
                row["seen"] = {m: sorted(ledger.models[m]) for m in sorted({v["id"] for v in row["inputs"].values() if "id" in v}) if m in ledger.models}
                samples_pool.assign(row, i)
                samples_choice.name_models(row, used)
                if args.no_gpu and not needs(row["steps"])[1]:
                    from_stock(row)
            except (ValueError, TypeError, KeyError) as exc:
                row.update(status="failed", findings=[f"recipe: {exc}"], inputs={}, steps=[], seed=0, awkward=None, words={})
            samples.append(row)
    return samples, missing, info


def models_used(but=None):
    """{3D model of the pool: kinds that showed it} in all reports, except the report `but`."""
    found = {}
    for folder in reports(runtime_home):
        with contextlib.suppress(OSError, ValueError):
            for s in read(folder / "report.json")["samples"] if folder != but else ():
                for spec in s["inputs"].values():
                    if "id" in spec:
                        found.setdefault(spec["id"], set()).add(s["kind"])
    return found


def add(folder, args, ledger):
    """Draw samples of more kinds into an existing report, from the recipes of today and the seed of the report.
    The samples of a kind it already has move to the folder `earlier`."""
    recipes, doc = si.load(), read(folder / "plan.json")
    known = blocks(recipes)
    if wrong := [k for k in args.add if k not in {*known, *recipes}]:
        raise ValueError(f"no such kind: {', '.join(wrong)}")
    ledger.models = models_used(folder)
    samples, missing, info = draw_kinds(sorted(set(args.add)), recipes, known, doc["seed"], ledger, args)
    doc["kinds"].update(info)
    doc["missing"] = {**{k: v for k, v in doc["missing"].items() if k not in info}, **missing}
    for old in [s for s in doc["samples"] if s["kind"] in args.add]:
        doc["samples"].remove(old)
        if (made := folder / "samples" / old["id"]).is_dir():
            (folder / "earlier").mkdir(exist_ok=True)
            made.rename(folder / "earlier" / f"{old['id']}-{time.time_ns()}")
        shutil.rmtree(SCRATCH / folder.name / old["id"], ignore_errors=True)
    doc["samples"] += samples
    write(folder / "plan.json", doc)


def plan(args):
    """Draw all samples of a new report and write them down before anything runs."""
    recipes = si.load()
    known = blocks(recipes)
    kinds = sorted(set(known) | set(recipes))
    if unknown := {*args.only, *args.leave} - set(kinds):
        raise ValueError(f"no such kind: {', '.join(sorted(unknown))}")
    if args.category and args.category not in si.CATEGORIES:
        raise ValueError(f"category must be one of {', '.join(si.CATEGORIES)}")
    picked = [k for k in kinds if (not args.only or k in args.only)
              and (not args.category or recipes.get(k, {}).get("category") == args.category)]
    seed = args.seed if args.seed is not None else secrets.randbelow(10 ** 9)
    ledger = si.Ledger(base() / "ledger.jsonl", si.used_elsewhere(runtime_home), dry=args.plan)
    ledger.models = models_used()
    left = {k: LEFT for k in picked if k in args.leave}
    samples, missing, info = draw_kinds([k for k in picked if k not in left], recipes, known, seed, ledger, args)
    missing.update(left)
    name = f"{datetime.now():%Y%m%d-%H%M%S}-s{seed}"
    folder = base() / name
    doc = dict(report=name, seed=seed, commit=version(), started=datetime.now(timezone.utc).isoformat(), kinds=info,
               missing=missing, command=" ".join([launcher(), "samples run", f"--seed {seed}",
                                                  *(["--category " + args.category] if args.category else []),
                                                  *(f"--only {k}" for k in args.only), *(f"--leave {k}" for k in args.leave), *(["--no-gpu"] if args.no_gpu else []), *([f"--n {args.n}"] if args.n else [])]))
    write(folder / "plan.json", dict(doc, samples=samples))
    write(folder / "report.json", dict(doc, samples=samples))
    return folder, ledger


def reports(home=runtime_home):
    """Report folders, oldest first."""
    try:
        return sorted(p for p in base(home).iterdir() if NAME.fullmatch(p.name) and (p / "report.json").is_file())
    except FileNotFoundError:
        return []


def marks(home=runtime_home):
    """{(report, sample): {reviewer: latest mark}}. Rows are only ever added, so no report can lose one."""
    found = {}
    try:
        lines = (base(home) / "marks.jsonl").read_text(encoding="utf8").splitlines()
    except FileNotFoundError:
        return found
    for line in lines:
        try:
            row = json.loads(line)
            found.setdefault((row["report"], row["sample"]), {})[row["reviewer"]] = row
        except (ValueError, KeyError):
            continue
    return {k: {r: m for r, m in v.items() if m.get("mark") or m.get("note")} for k, v in found.items()}


def mark(home, data):
    """Save one reviewer's mark. Clearing a mark adds a row too."""
    name, sample = data["report"], data["sample"]
    reviewer, note = str(data.get("reviewer") or "owner").strip(), data.get("note", "")
    if not NAME.fullmatch(name) or not re.fullmatch(r"[\w .-]{1,40}", reviewer) or data.get("mark") not in (*MARKS, None) \
            or not isinstance(note, str) or len(note) > 4000:
        raise ValueError("invalid mark")
    if sample not in {s["id"] for s in read(contained(home, f"{BASE}/{name}/report.json"))["samples"]}:
        raise ValueError("no such sample")
    row = dict(report=name, sample=sample, reviewer=reviewer, mark=data.get("mark"), note=note,
               at=datetime.now(timezone.utc).isoformat())
    with WRITE, contained(home, f"{BASE}/marks.jsonl").open("a", encoding="utf8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def verdict(sample, given):
    """One word for a sample. A person's mark counts more than an automatic finding, the worst mark most."""
    said = {m["mark"] for m in given.values() if m.get("mark")}
    for word in ("problem", "limits", "good"):
        if word in said:
            return word
    if sample["status"] in ("planned", "stopped"):
        return "not run"
    return "finding" if sample["findings"] else "unmarked"


ORDER = ("problem", "finding", "limits", "not run", "unmarked", "good")


def state(rows):
    return min((r["verdict"] for r in rows), key=ORDER.index)


def view(home, name=None, past=None):
    """All the page needs for one report, with every block's state in the report before it.

    The server gives `past`, its memory of the earlier reports (samples_past.py). Then only this report's folder is read.
    """
    folders, given = past.folders() if past else reports(home), marks(home)
    if name and name not in {p.name for p in folders}:
        raise ValueError("no such report")
    names, pending = [p.name for p in folders], False
    current = names.index(name) if name else len(names) - 1
    if current < 0:
        return dict(reports=[], samples=[], kinds={}, missing={})
    doc = read(folders[current] / "report.json")
    before = {}
    for folder in reversed(folders[:current]):
        old = past.samples(folder.name) if past else read(folder / "report.json")["samples"]
        if old is None:
            pending = True  # read in the background; an older report must not stand in for it
            break
        rows = {}
        for s in old:
            rows.setdefault(s["kind"], []).append(dict(verdict=verdict(s, given.get((folder.name, s["id"]), {}))))
        for kind, group in rows.items():
            before.setdefault(kind, dict(report=folder.name, state=state(group)))
        if set(doc["kinds"]) <= set(before):
            break
    rows = {}
    for s in doc["samples"]:
        s["marks"] = given.get((doc["report"], s["id"]), {})
        s["views"] = {n: f"views/{Path(n).stem}.webp" for n in s["outputs"] if n.endswith(".glb")
                      and (past or (folders[current] / "samples" / s["id"] / "views" / f"{Path(n).stem}.webp").is_file())}
        s["outputs"] = telling(s["outputs"], doc["kinds"].get(s["kind"], {}).get("show", ()), s.get("tiny", ()))
        s["verdict"] = verdict(s, s["marks"])
        s["replay"] = f"{launcher()} samples replay {doc['report']} {s['id']}"
        rows.setdefault(s["kind"], []).append(s)
    for kind, group in rows.items():
        doc["kinds"].setdefault(kind, dict(category=group[0]["category"], look_for=""))
        doc["kinds"][kind].update(state=state(group), before=before.get(kind), verdicts=Counter(s["verdict"] for s in group))
    doc["samples"].sort(key=lambda s: (ORDER.index(s["verdict"]), s["kind"], s["index"]))
    return dict(doc, reports=names[::-1], pending=pending)


def issues(home=runtime_home, category=None):
    """Open problems: of each block's newest report, the samples with a finding or a problem mark not judged good."""
    seen, rows, given = set(), [], marks(home)
    for folder in reversed(reports(home)):
        doc = read(folder / "report.json")
        kinds = {s["kind"] for s in doc["samples"] if s["status"] != "planned"} - seen
        seen |= kinds
        for s in doc["samples"]:
            said = given.get((folder.name, s["id"]), {})
            if s["kind"] not in kinds or category and s["category"] != category or verdict(s, said) not in ("problem", "finding"):
                continue
            rows.append(dict(kind=s["kind"], category=s["category"], sample=s["id"], report=folder.name,
                             findings=s["findings"], notes={r: m["note"] for r, m in said.items() if m.get("note")},
                             marked=sorted(r for r, m in said.items() if m.get("mark") == "problem"), awkward=s["awkward"],
                             manifest=s.get("manifest"), replay=f"{launcher()} samples replay {folder.name} {s['id']}"))
    return dict(ok=True, open=len(rows), issues=sorted(rows, key=lambda r: (not r["marked"], r["category"], r["kind"])))


def replay(name, sample_id):
    """Run one stored job again, with the stored inputs, as a new run outside the report."""
    folder = contained(base(), base() / name / "samples" / sample_id)
    sample = read(folder / "sample.json")
    restore(sample, folder)
    result, code, seconds = art("run", str(write_job(name, sample_id, read(folder / "job.json"))), limit=patience(dict(sample, card=needs(sample["steps"])[1])))
    return dict(result, ok=not code and bool(result.get("ok")), seconds=round(seconds, 1), before=sample["findings"],
                look_for=read(folder.parents[1] / "report.json")["kinds"].get(sample["kind"], {}).get("look_for"))


def write_job(name, sample_id, job):
    path = SCRATCH / name / sample_id / "job.json"
    write(path, job)
    return path


def lane_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError("Expected a worker lane name with letters, numbers, hyphens or underscores")
    return value


def add_parser(sub):
    parser = sub.add_parser("samples", help="1.0 sample report: every block on inputs nobody has used before")
    commands = parser.add_subparsers(dest="action", required=True)
    page = commands.add_parser("page", help="open the pages in a headless browser and list what is broken")
    page.add_argument("report", nargs="?")
    page.add_argument("--at", default="http://127.0.0.1:43271", help="address of the gallery that serves it")
    page.add_argument("--width", type=int, default=412, help="window width. The default is a phone")
    run = commands.add_parser("run", help="draw new samples, run them and build the report")
    run.add_argument("--seed", type=int, help="replays the same inputs. Default: a new one")
    run.add_argument("--category", help="one page of the report")
    run.add_argument("--only", action="append", default=[], metavar="KIND", help="repeat for several kinds")
    run.add_argument("--n", type=int, help="samples per kind instead of the recipe's number")
    run.add_argument("--plan", action="store_true", help="draw and list the samples, run nothing")
    run.add_argument("--leave", action="append", default=[], metavar="KIND", help="leave this kind for a later `resume --add KIND`, repeatable")
    resume = commands.add_parser("resume", help="continue an interrupted report")
    resume.add_argument("--add", action="append", default=[], metavar="KIND", help="first draw samples of this kind into the report, or draw them again, repeatable")
    resume.add_argument("--leave", action="append", default=[], metavar="KIND", help="keep the samples of this kind planned, repeatable")
    resume.add_argument("--n", type=int, help="with --add: samples per kind instead of the recipe's number")
    for cmd in (run, resume):
        cmd.add_argument("--no-gpu", action="store_true", help="run CPU kinds only; `resume` does the rest later")
        cmd.add_argument("--jobs", type=int, default=CPU_JOBS, help=f"CPU samples at a time (default {CPU_JOBS})")
        cmd.add_argument("--tickets", type=int, default=CARD_JOBS, help=f"card jobs in the shared queue at a time, at most 4 (default {CARD_JOBS}); 0 with --on leaves this card alone")
        cmd.add_argument("--priority", type=int, choices=(0, 1, 2), default=1, help="place of its jobs in the shared queue (default 1)")
        cmd.add_argument("--on", action="append", default=[], type=lane_name, metavar="LANE",
                         help="also use this configured worker lane, repeatable")
    commands.add_parser("batch", help="used by --on on the other machine").add_argument("plan")
    resume.add_argument("report", nargs="?", help="default: the newest")
    commands.add_parser("check", help="check every recipe and list kinds without one").add_argument("kind", nargs="?")
    commands.add_parser("issues", help="open problems as compact JSON").add_argument("--category")
    drawn = commands.add_parser("lead", help="draw the lead pictures of a report again, after a change of recipes")
    drawn.add_argument("report")
    drawn.add_argument("--only", action="append", default=[], metavar="KIND")
    drawn.add_argument("--first", action="store_true", help="only the first sample of each kind")
    drawn.add_argument("--sheet", metavar="PNG", help="also save one page with the first lead picture of every kind")
    again = commands.add_parser("replay", help="run one stored sample again")
    again.add_argument("report")
    again.add_argument("sample")
    return parser


def command(args):
    if args.action == "check":
        recipes = si.load(args.kind)
        bad = {k: r["error"] for k, r in recipes.items() if "error" in r}
        return dict(ok=not bad, recipes=len(recipes), errors=bad, **({} if args.kind else dict(
            missing=[k for k in blocks(recipes) if k not in recipes], skipped={k: r["skip"] for k, r in recipes.items() if "skip" in r})))
    if args.action == "batch":
        return batch(code_root / args.plan)
    if args.action == "page":
        import samples_page
        doc = view(runtime_home, args.report)
        return samples_page.check(doc, args.at, args.width, runtime_home / "data/artpipe/tmp/samples-page", base() / doc["report"] / "samples")
    if args.action == "issues":
        return issues(category=args.category)
    if args.action == "lead":
        folder = contained(base(), base() / args.report)
        bad = redraw(folder, args.only, args.first)
        if args.sheet:
            samples_lead.sheet(folder, [s for s in read(folder / "report.json")["samples"] if not args.only or s["kind"] in args.only], Path(args.sheet))
        return dict(ok=not bad, failed=bad)
    if args.action == "replay":
        return replay(args.report, args.sample)
    if args.action in ("run", "resume"):
        if args.n is not None and not 1 <= args.n <= 50:
            raise ValueError("--n is 1 to 50")
    if args.action == "run":
        folder, ledger = plan(args)
        if args.plan:
            rows = read(folder / "plan.json")["samples"]
            shutil.rmtree(folder)
            return dict(ok=True, planned=[{k: s[k] for k in ("id", "awkward", "inputs", "steps", "findings")} for s in rows])
    else:
        found = {p.name: p for p in reports()}
        if not found or args.report and args.report not in found:
            raise ValueError("no such report")
        folder = found[args.report or max(found)]
        ledger = si.Ledger(base() / "ledger.jsonl", si.used_elsewhere(runtime_home))
        if args.add:
            add(folder, args, ledger)
    global PRIORITY
    PRIORITY = args.priority
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is not signal.SIG_IGN:  # nohup and background shells mean it
            signal.signal(number, stop)
    report = Report(folder)
    if args.tickets < 1 and not args.on:
        raise ValueError("--tickets 0 needs --on MACHINE")
    execute(report, ledger, args.on, card=not args.no_gpu, jobs_at_once=max(1, args.jobs), tickets=min(4, max(0, args.tickets)),
            leave=args.leave if args.action == "resume" else ())
    rows = list(report.samples.values())
    return dict(ok=True, report=folder.name, seed=report.meta["seed"], samples=len(rows),
                status=Counter(s["status"] for s in rows), with_findings=sum(bool(s["findings"]) for s in rows),
                no_sample=len(report.meta["missing"]), page=f"/samples?report={folder.name}",
                **({"waiting": report.meta["waiting"]} if report.meta.get("waiting") else {}))
