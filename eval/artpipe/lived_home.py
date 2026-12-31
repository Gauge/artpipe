"""A runtime home that has been used for a while, made by code, and one walk of the planning commands, recover and run through it.

Every other test home is empty, so code that reads old measurements, runs, tickets and settings was never reached for most kinds.
`python eval/artpipe/lived_home.py FOLDER LIFE [PART PARTS [EVERY]]` with ARTPIPE_HOME=FOLDER builds one and prints what fails.
It recovers and runs every job, which takes about 90 seconds of a processor for each life. The suite does that for a fixed share."""
import contextlib
import copy
import functools
import io
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "eval/artpipe")]

# many: every step timed often, warm and cold, by the present code, and a ComfyUI that answers and holds models.
# few: one time or only faults, a queue from before peaks were kept apart, settings of 1.0 candidate 2, ComfyUI off.
LIVES = ("many", "few")
STATES = ("ok", "failed", "interrupted", "waiting", "ancient")
OPEN = STATES[1:4]
STOP = "stopped by the test"
DAY = 86400
CARD = "0, GPU-00000000-0000-0000-0000-000000000000, Test Card, 16303, 15800, 8.9, 590.00"
STATS = {"system": {"comfyui_version": "0.0", "argv": ["main.py"], "ram_total": 96 << 30, "ram_free": 90 << 30},
         "devices": [{"name": "cuda:0 Test Card", "type": "cuda", "index": 0, "vram_total": 16303 << 20,
                      "vram_free": 12000 << 20, "torch_vram_total": 3 << 30, "torch_vram_free": 1 << 30}]}
DEAD = {"host": socket.gethostname(), "pid": 2**22 - 7, "birth": "1", "boot": "an earlier start of this computer"}


def jobs(files):
    """{name: brief or job with its inputs bound}: every goal of `./art route`, every kind's example, every example job."""
    import main
    import registry
    import steer
    from test_route_briefs import bind_example

    found = {}
    for goal in sorted(main.ROUTE.keys() | steer.FLOWS.keys() | steer.chain_recipes.RECIPES.keys()):
        found[goal] = steer.route(goal, main.KINDS, main.ROUTE)["brief"]
    for kind, spec in sorted(registry.PLUGINS.items()):
        if spec.get("example"):
            found["example_" + kind] = {"steps": [{**spec["example"], "id": "asset", "kind": kind}]}
    for path in main.examples():
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc.get("steps"), list):
            found["job_" + path.stem.replace(".", "_")] = doc
    return {name: bind_example(copy.deepcopy(doc), files) for name, doc in found.items()}


def settings(home, life):
    """The answers and settings as `./art setup` of candidate 2 and of today store them."""
    folder = home / "data/artpipe"
    folder.mkdir(parents=True, exist_ok=True)
    answers = {"downloads": "yes", "model_storage_gb": 900, "commercial_use": "unsure"}
    if life == "few":
        doc = {"answers": {**answers, "gpu_device": "cuda:0", "vlm_max_slots": 2}}
    else:
        doc = {"schema": "artpipe.setup/2", "answers": {k: {"value": v, "by": "user", "at": "2026-01-02T03:04:05Z"}
                                                          for k, v in answers.items()},
               "settings": {"gpu_device": "cuda:0", "host_speed": 1.5}, "by": {"gpu_device": "agent"}}
    (folder / "setup.json").write_text(json.dumps(doc), encoding="utf-8")


@contextlib.contextmanager
def picture_reader(home):
    """A vision model named by the user, for the one kind whose plan asks for it. The settings are put back afterwards."""
    import art_config
    path = art_config.install_path(home)
    before = path.read_bytes()
    url = art_config.load(home=home).endpoint("comfy")["url"]
    art_config.store(["roles.vision=eye", "endpoints.eye.type=openai", f"endpoints.eye.url={url}", "endpoints.eye.model=picture-reader",
                      "endpoints.eye.metered=false"], home=home, env={})
    try:
        yield
    finally:
        path.write_bytes(before)


def weights(home, rows):
    """A models folder after changes by hand: files cut short, renamed, linked to nowhere, and the rest missing."""
    for index, row in enumerate(rows):
        path = home / row["path"]
        if index % 4 == 3 or path.is_symlink() or path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if index % 4 == 0:
            path.write_bytes(b"cut short")
        elif index % 4 == 1:
            path.with_name(path.name + ".old").write_bytes(b"renamed")
        else:
            path.symlink_to(path.with_name("moved-away-" + path.name))


def models(home, steps, life):
    """A profile the user registered and whose file is gone since, and what earlier drawings needed of the card."""
    import comfy_memory
    import contract
    import fit_rule
    import model_profiles

    path = home / "comfyui/models/checkpoints/mine.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mine")
    model_profiles.register("mine", "sdxl", {"files": {"checkpoint": path.name}})
    path.unlink()
    noted = set()
    for step in (step for chain in steps for step in chain):
        if step["kind"] not in contract.BATCHED or model_profiles.fixed_audio_engine(step):
            continue
        if not (name := model_profiles.model_id(step)):
            continue
        profile = model_profiles.load(name)
        entry = {"memory_samples": 9, "initial_ram_mib": 900, "peak_ram_mib": 9000, "cold_peak_mib": 9000, "prompt_id": "gone"}
        if life == "few":
            del entry["cold_peak_mib"]
        comfy_memory.remember(home, step, profile, STATS, entry, "output/artpipe/gone/manifest.json")
        if name not in noted:
            noted.add(name)
            fit_rule.record(home, name, profile, STATS, ok=life == "many", host_fingerprint="another card",
                            peak_vram_mib=9000 if life == "many" else None, error=None if life == "many" else "out of memory")


def saved_queue(home, names):
    """Saved jobs that failed, ran when the computer stopped, or still wait for a file that is gone."""
    import main

    waiting = []
    for name in names:
        if (exc := call("queue", "add", name)[1]) is not None:
            raise exc
        waiting.append(name)
    with contextlib.closing(sqlite3.connect(home / "data/artpipe/catalog.sqlite3")) as db, db:
        for name, state in zip(waiting, ("failed", "running", "ok", "queued")):
            key, = db.execute("SELECT id FROM queue_jobs WHERE job LIKE ?", (f"%/{name}.json",)).fetchone()
            db.execute("UPDATE queue_jobs SET state=?,attempts=1,pid=? WHERE id=?", (state, DEAD["pid"], key))
            if state != "queued":
                db.execute("INSERT INTO queue_attempts VALUES(?,?,?,?,?,?,?,?,?)",
                           (key, 1, 1.0, "data/artpipe/queue/gone.log", None, None, None, None, "Error" if state == "failed" else None))
    (home / main.JOB_DIRECTORY / f"{waiting[-1]}.json").rename(home / main.JOB_DIRECTORY / "renamed.json")


def measurements(home, steps, life, tag="past"):
    """Times and peaks of every step in the class that planning looks for."""
    import step_measure
    import steer
    from broker import Broker

    broker = Broker(home)
    rows, whole, workers = [], [], []
    for job, chain in enumerate(steps):
        for place, (step, identity) in enumerate(zip(chain, step_measure.identities(chain, steer.backend, home))):
            scope = f"{tag}-{job}-{place}"
            if life == "many":
                # Cold runs, warm runs, and one run far outside of the others.
                seen = [(0, 20 + n, 3000 + 100 * n, None) for n in range(3)] + [(1, 4 + n, None, None) for n in range(3)]
                seen += [(0, 400, 15000, None), (0, None, None, "oom")]
            else:
                seen = [[(0, 9, 2500, None)], [(1, .5, None, None)], [(0, None, None, "RuntimeError")]][(job + place) % 3]
            for n, (warm, seconds, peak, fault) in enumerate(seen):
                rows.append((f"{scope}-{n}/{step['id']}", *identity, warm, seconds, peak, fault))
                if peak:
                    whole.append((rows[-1][0],))
                    workers.append((rows[-1][0], "sam3", *identity, peak / 2))
    with broker._db(True) as db:
        db.executemany("INSERT INTO step_observations VALUES(?,?,?,?,?,?,?,?,?)", rows)
        if life == "many":
            db.executemany("INSERT INTO whole_peaks VALUES(?)", whole)
            db.executemany("INSERT INTO worker_peaks VALUES(?,?,?,?,?,?,?)", workers)
        else:       # as versions before 1.0 left it
            db.execute("DROP TABLE whole_peaks")
            db.execute("DROP TABLE worker_peaks")


def tickets(home, runs):
    """Finished, lost and forgotten tickets, some without the facts that later versions store."""
    from broker import Broker

    now = time.time()
    lease = {"model": "klein", "resources": {"vram_mib": 9000, "ram_mib": 9000}, "client": DEAD, "port": 9}
    rows = [
        ("done", lease, "succeeded", 40 * DAY, {"required_vram_mib": 9000}, {"ok": True, "step_wait": 3}),
        ("broken", {"model": "gone"}, "failed", 30 * DAY, None, {"ok": False, "error": "CUDA out of memory"}),
        ("stopped", lease, "cancelled", 20 * DAY, {}, None),
        ("forgotten", lease, "queued", 9 * DAY, None, None),
        ("bare", {"model": "sdxl"}, "queued", 400 * DAY, None, None),
        ("narrow", lease, "blocked", 2 * DAY, {"blocked_reason": "insufficient_available_vram"}, None),
        ("lost", lease, "running", DAY, {"required_vram_mib": 9000}, None),
        *((f"run{n}", {**lease, "step_scope": scope}, state, DAY, {}, None) for n, (scope, state) in enumerate(runs)),
    ]
    with Broker(home)._db(True) as db:
        for key, job, state, age, usage, result in rows:
            over = state in ("succeeded", "failed", "cancelled")
            started = now - age if state not in ("queued", "blocked") else None
            db.execute("""INSERT INTO jobs(id,job,priority,state,submitted,attempts,process,deadline,claimed,prompt_id,usage,result,finished)
                          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (key, json.dumps(job), 0 if key == "bare" else 2, state, now - age, int(bool(started)),
                        json.dumps(DEAD) if started else None, started and started + 90, started, "prompt-" + key if started else None,
                        None if usage is None else json.dumps(usage), None if result is None else json.dumps(result),
                        now - age + 60 if over else None))


def second_card(home, life):
    """The queue of another card: a lease whose program is gone, or a file that its first client never filled."""
    from broker import Broker

    folder = home / "data/artpipe/cuda-1"
    folder.mkdir()
    if life == "few":
        (folder / "broker.sqlite3").touch()
        return
    with mock.patch("gpu_cards.folder", return_value=folder), Broker(home)._db(True) as db:
        db.execute("INSERT INTO jobs(id,job,state,submitted,claimed,process,usage) VALUES('other',?,'running',1,1,?,'{}')",
                   (json.dumps({"model": "klein", "resources": {"ram_mib": 9000}}), json.dumps(DEAD)))


def triangle():
    """A GLB of one skinned triangle that moves: a run looks into its meshes and tracks, which a plan does not."""
    import struct

    corners = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    data = corners + bytes(12) + struct.pack("<12f", *(1, 0, 0, 0) * 3) + struct.pack("<3f", 0, .5, 1) + corners
    accessor = lambda view, kind, form, **more: {"bufferView": view, "componentType": form, "count": 3, "type": kind, **more}
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(data)}], "scene": 0, "scenes": [{"nodes": [0, 1]}],
           "bufferViews": [{"buffer": 0, "byteOffset": at, "byteLength": size} for at, size in ((0, 36), (36, 12), (48, 48), (96, 12), (108, 36))],
           "accessors": [accessor(0, "VEC3", 5126, min=[0, 0, 0], max=[1, 1, 0]), accessor(1, "VEC4", 5121), accessor(2, "VEC4", 5126),
                         accessor(3, "SCALAR", 5126, min=[0], max=[1]), accessor(4, "VEC3", 5126, min=[0, 0, 0], max=[1, 1, 0])],
           "animations": [{"name": "walk", "samplers": [{"input": 3, "output": 4}],
                           "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2}}]}],
           "nodes": [{"mesh": 0, "skin": 0}, {"name": "root"}], "skins": [{"joints": [1]}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4sIIII", b"glTF", 2, 28 + len(text) + len(data), len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(data), 0x004E4942) + data)


@functools.cache
def picture():
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGBA", (512, 512), "gray").save(data, "PNG", compress_level=1)
    return data.getvalue()


def results(folder, leaf, names, files, home, step, frames):
    """The outputs of one finished step, with real contents where planning reads them. Returns {name: digest}."""
    import looklock
    from step_cache import sha

    found = {}
    if "frames.json" in {leaf, *names}:
        names = [*names, "frames"]
    if "atlas.json" in {leaf, *names}:
        names = [*names, "atlas.png"]
    names = [leaf, *names]
    for name in names:          # grows by the frames of each folder
        path = folder / name
        if set("*?") & set(name) or not name or path.exists():
            continue
        if not path.suffix:
            names += [f"{name}/{index:04}.png" for index in range(frames)]
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        sample = next((home / files[key] for key, suffix in (("audio", ".wav"), ("video", ".mp4"))
                       if path.suffix == suffix), None)
        if name == "atlas.json":
            text = (home / files["atlas"]).read_text(encoding="utf-8").replace("image.png", "atlas.png")
            path.write_text(text, encoding="utf-8")
        elif name == "frames.json":
            path.write_text(json.dumps({"schema": "artpipe.frames.v1", "size": [512, 512], "anchor": [256, 511], "fps": 12, "loop": True,
                                        "blend": "normal", "count": frames}), encoding="utf-8")
        elif path.suffix == ".png":
            path.write_bytes(picture())
        elif path.suffix == ".glb":
            path.write_bytes(triangle())
        elif step["kind"] == "looklock":
            seen = [f"{folder.parent.relative_to(home).as_posix()}/{ref[1:]}/pass-01.png" if ref.startswith("@") else ref
                    for ref in step.get("references", [])]
            path.write_text(json.dumps(looklock.snapshot({**step, "references": seen}, lambda ref: home / ref)), encoding="utf-8")
        elif sample:
            shutil.copyfile(sample, path)
        else:
            path.write_text("{}", encoding="utf-8")
    for path in folder.rglob("*"):
        if path.is_file():
            found[path.relative_to(folder).as_posix()] = sha(path)
    return found


def manifest(home, number, state, doc, files, frames):
    """One run of this job as `./art run` leaves it: ended well, failed, killed, waiting for a drawing, or from an old version."""
    import main
    from runs import Bindings

    run = f"2025{1 + STATES.index(state):02}01T000000Z-{number:08x}"
    out = home / "output/artpipe" / run
    out.mkdir(parents=True)
    bindings = Bindings(main.ROOT, home)
    doc = main.validate(copy.deepcopy(doc), bindings=bindings)
    rows = []
    last = len(doc["steps"]) // 2       # the step where an unfinished run stands
    for index, step in enumerate(doc["steps"]):
        named = bindings.used[step["id"]]["named"]
        row = {"id": step["id"], "inputs": {}, "graphs": [], "state": "ok", "outputs": named}
        rows.append(row)
        if state not in ("ok", "ancient") and index == last:
            row["state"] = {"interrupted": "running"}.get(state, state)
            if state != "failed":
                row["graphs"] = [{"prompt_id": f"prompt-{run}", "queue_id": "forgotten", "waiting": state == "waiting"}]
            break
        leaf = {"layers": "layers.ora", "qacheck": "qacheck.json", "looklock": "look.json"}.get(step["kind"]) or next(
            (entry["path"] for entry in named.values() if entry.get("path") and not set("*?") & set(entry["path"])), "result.bin")
        path = out / step["id"] / leaf
        path.parent.mkdir(parents=True, exist_ok=True)
        inventory = results(out / step["id"], leaf, [entry["path"] for entry in named.values() if entry.get("path")], files, home, step, frames)
        row.update(result={"path": path.relative_to(home).as_posix(), "sha256": inventory.get(leaf)}, seconds=1.5, files=inventory)
        if state == "ancient":          # before named outputs, file lists and owners
            del row["outputs"], row["files"]
        elif index % 2:
            row["result"]["warnings"] = ["A remark of that time"]
    record = {"id": run, "state": {"ancient": "ok", "interrupted": "running"}.get(state, state), "job": doc, "steps": rows,
              "manifest": f"output/artpipe/{run}/manifest.json", "sources": {}}
    if state != "ancient":
        record.update(owner={**DEAD, "started": 1.0}, priority=2, job_name=run, models={}, provenance={"models": []})
    if state == "failed":
        record["error"] = "CUDA out of memory"
        (out / "error.log").write_text("Traceback: CUDA out of memory\n")
    (out / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
    return run, rows[-1]["id"]


class Comfy:
    """A ComfyUI that knows every node and has nothing to do, on a free port of this computer."""

    def __enter__(self):
        import http.server

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                doc = {"/queue": {"queue_running": [], "queue_pending": []}, "/system_stats": STATS}.get(self.path, {})
                data = json.dumps(doc).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02}, daemon=True).start()
        return self.server.server_port

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()


class Built:
    """Stands in for the parser that every command builds anew, most of a planning command's time: it takes the
    declarations of the later commands and reads their words with the parser that the first command built."""

    def __init__(self, parser):
        self.parse_args, self.choices = parser.parse_args, {}

    def __getattr__(self, _):
        return self

    def __call__(self, *_, **__):
        return self


def parser(kept=[]):
    import main
    if kept:
        return lambda **_: Built(kept[0])

    def build(**options):
        kept.append(made := real(**options))
        return made
    real = main.Parser
    return build


def call(*words):
    """One command line through the real parser: (answer, None) or (None, the exception)."""
    import main
    # The queue of saved jobs lies in the checkout, which no test may write to.
    checkout = main.runtime_home if words[0] == "queue" else main.ROOT
    try:
        with (mock.patch.object(sys, "argv", ["art", *words]), mock.patch.object(main, "ROOT", checkout), contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()),
              mock.patch.object(main, "Parser", parser())):
            answer = main.main()
        json.dumps(answer, allow_nan=False)
        return answer, None
    except Exception as exc:
        return None, exc


def times(answer, steps, life):
    """What is wrong with the times of one plan or doctor answer."""
    for row in answer["timing"]["steps"]:
        low, high = row["seconds"]
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
            yield f"{row['id']}: seconds {row['seconds']}"
        if life == "many" and row.get("evidence") == "unmeasured":
            yield f"{row['id']}: its measured runs were not found"


def finished_job(ask, files, faults):
    """Two CPU steps for real: the second fails, the rest is recovered, run and then found in the cache."""
    import execution
    import main

    job = {"steps": [{"id": "small", "kind": "transform", "input": files["image"], "ops": [{"op": "fit", "canvas": [64, 64]}], "seed": 1},
                     {"id": "web", "kind": "webimage", "input": "@small", "seed": 1}]}
    path = main.runtime_home / main.JOB_DIRECTORY / "cpu.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    dispatch = execution.dispatch

    def second_fails(step, *args, **options):
        if step["id"] == "web":
            raise RuntimeError(STOP)
        return dispatch(step, *args, **options)

    with mock.patch.object(execution, "dispatch", second_fails):
        ask("cpu", "run", "cpu", refusal=STOP)
    failed = max((main.runtime_home / "output/artpipe").glob("2*/manifest.json"), key=lambda path: path.stat().st_mtime_ns)
    ask("cpu", "recover", str(failed), "--save", "cpu_rest")
    for words in (("run", "cpu_rest"), ("run", "cpu", "--cache"), ("run", "cpu", "--cache"), ("plan", "cpu", "--brief")):
        answer = ask("cpu", *words)
        if answer and not answer["ok"]:
            faults.append(("cpu", " ".join(words), json.dumps(answer)[:300]))
        elif answer and words[0] == "run":
            state = ask("cpu", "status", answer["manifest"])["state"]
            if state != "ok":
                faults.append(("cpu", " ".join(words), f"state {state}"))


def walk(home, life, part=0, parts=1, every=1):
    """[(command, what failed)] for every job, plus the number of commands. Only each `every`th job is recovered and run."""
    import comfy_graphs
    import execution
    import installation
    import main
    import registry
    import residency
    from test_route_briefs import input_fixtures

    inputs = home / "output/artpipe/inputs"
    inputs.mkdir(parents=True)
    # input_fixtures names files below the checkout, which a home elsewhere is not.
    with mock.patch("test_route_briefs.ROOT", home):
        files = input_fixtures(inputs)
    (home / files["glb"]).write_bytes(triangle())
    settings(home, life)
    docs = dict(list(jobs(files).items())[part::parts])

    def planned(doc):
        """The steps as plan and run have them, and so as their times are kept: an open model is taken from its picture."""
        return main.validate(main.chosen(copy.deepcopy(doc)))["steps"]

    steps = {name: planned(doc) for name, doc in docs.items()}
    weights(home, main.locks())
    measurements(home, steps.values(), life)
    models(home, steps.values(), life)
    # Known times decide which finishing steps a brief gets, so a used home plans some briefs differently from an empty one.
    now = {name: planned(doc) for name, doc in docs.items()}
    measurements(home, [chain for name, chain in now.items() if chain != steps[name]], life, "later")
    steps = now
    folder = home / main.JOB_DIRECTORY
    folder.mkdir(parents=True, exist_ok=True)
    faults, runs, scopes, count = [], {}, [], 0

    def ask(name, *words, refusal=None):
        """The answer. A command that should be refused with `refusal` and is not, or otherwise, is a fault."""
        nonlocal count
        count += 1
        with picture_reader(home) if name.endswith("machine_read") else contextlib.nullcontext():
            answer, exc = call(*words)
        if refusal and exc is None:
            faults.append((name, " ".join(words), "not refused: " + json.dumps(answer)[:300]))
        elif exc is not None and not (refusal and refusal in str(exc)):
            trace = exc.__traceback__
            while trace.tb_next:
                trace = trace.tb_next
            line = f"{Path(trace.tb_frame.f_code.co_filename).name}:{trace.tb_lineno}"
            faults.append((name, " ".join(words), f"{type(exc).__name__}: {exc} at {line}"))
        return answer

    some = {*list(docs)[::every], *({"background"} & docs.keys())}       # the default still: its clean-up reads a review
    for number, (name, doc) in enumerate(docs.items()):
        (folder / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")
        for state in STATES:
            run, last = manifest(home, number + 1, state, doc, files, 16 if name in some else 1)
            runs.setdefault(name, []).append(run)
            if state in ("waiting", "interrupted") and number % 3 == 0:
                scopes.append((f"{run}/{last}", ("queued", "running")[number % 2]))
    tickets(home, scopes)
    second_card(home, life)
    spare = [name + "_spare" for name in list(docs)[:4]]
    for name in spare:
        (folder / f"{name}.json").write_text(json.dumps(docs[name.removesuffix("_spare")]), encoding="utf-8")
    saved_queue(home, spare)
    held = {"source": "server_mappings", "models": ["klein", "sdxl"], "files": {}, "observed": time.time()} if life == "many" else None
    with mock.patch.object(residency, "observe", return_value=held), mock.patch("segment.find_model_dir", return_value=home):
        for name in docs:
            if name in main.ROUTE or name in main.steer.FLOWS or name in main.steer.chain_recipes.RECIPES:
                ask(name, "route", name)
            for words in (("plan", name, "--brief"), ("doctor", "--full", "--job", name)):
                answer = ask(name, *words)
                if answer and "timing" in answer:
                    faults += [(name, " ".join(words), text) for text in times(answer, steps[name], life)]
                elif answer and not name.endswith("provider"):     # the user names that service first
                    faults.append((name, " ".join(words), "no times: " + json.dumps(answer)[:300]))
            ask(name, "install", "--dry-run", "--job", name)
        for name, own in runs.items():
            for view in ((), ("--outputs",)):
                if (answer := ask(name, "status", *own, *view)) is None:      # name the run that fails
                    for run in own:
                        ask(name, "status", run, *view)
                elif states := [row["state"] for row in answer["runs"]][:3] != ["ok", "failed", "interrupted"]:
                    faults.append((name, "status " + " ".join(own), f"states {states}"))
        for name in some:
            for state, run in zip(STATES, runs[name]):
                more = ("--save", name + "_rest") if state == "failed" else ()
                ask(name, "recover", run, "--brief", *more, refusal=None if state in OPEN else "Recovery requires a failed, waiting or interrupted run")
        # No step of these jobs starts: everything before it, the refused step and its record are walked, for all kinds.
        with (mock.patch.object(execution, "dispatch", side_effect=RuntimeError(STOP)), mock.patch.object(installation.Plan, "require"),
              mock.patch.object(comfy_graphs, "preflight", return_value={"ok": True})):
            for name in some:
                for job in (name, name + "_rest"):
                    if not name.endswith("provider"):       # the user names that service first
                        ask(name, "run", job, refusal=STOP)
        finished_job(ask, files, faults)
        for words in (("queue", "list"), ("queue", "status"), ("models",), ("catalog", "index"), ("catalog", "query"), ("config",), ("setup",), ("route",)):
            ask(words[0], *words)
    return faults, count


def alone(home, life, part=0, parts=1, every=1):
    """Build and walk in this process, whose ARTPIPE_HOME is the new folder."""
    tools = home / "bin"
    tools.mkdir()
    card = tools / "nvidia-smi"
    card.write_text(f"#!/bin/sh\ncase \"$*\" in *index,uuid*) echo '{CARD}';; esac\n")
    card.chmod(0o755)
    os.environ["PATH"] = str(tools)
    with Comfy() if life == "many" else contextlib.nullcontext(9) as port:       # nothing listens on port 9
        os.environ["COMFY_PORT"] = str(port)
        connect, asked = socket.socket.connect, set()

        def own_only(sock, address):
            """The servers of this computer belong to its user: only the stand-in is asked."""
            if isinstance(address, tuple) and address[1] != port:
                asked.add(address[1])
                raise ConnectionRefusedError(f"port {address[1]} is not the test's own")
            return connect(sock, address)

        with mock.patch.object(socket.socket, "connect", own_only):
            faults, count = walk(home, life, part, parts, every)
        return faults + [("home", "connect", f"asked port {number}") for number in sorted(asked)], count


class Walk:
    """One life in halves. Two modules use this, so the full suite can run them side by side."""
    life = None

    def share(self, part):
        """Every kind, so also those that 1.0 holds back: the setting is on."""
        env = {key: value for key, value in os.environ.items() if not key.startswith(("ARTPIPE_", "COMFY_"))}
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), folder, self.life, str(part), "2", "12"],
                                  env=dict(env, ARTPIPE_HOME=folder, HOME=folder, ARTPIPE_THREE_D="1"), text=True, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        answer = json.loads(done.stdout.splitlines()[-1])
        self.assertGreater(answer["commands"], 500)
        self.assertEqual(answer["faults"], [])

    def test_first_half(self):
        self.share(0)

    def test_second_half(self):
        self.share(1)


if __name__ == "__main__":
    folder, life, *share = sys.argv[1:]
    assert Path(os.environ["ARTPIPE_HOME"]).resolve() == Path(folder).resolve()
    began = time.time()
    found, count = alone(Path(folder).resolve(), life, *map(int, share))
    print(json.dumps({"faults": found, "commands": count, "seconds": round(time.time() - began, 1)}))
