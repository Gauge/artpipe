"""Bridge synchronous Artpipe callers to the shared GPU broker."""

from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
import json
import os
from pathlib import Path
import sqlite3
import threading
import time

from broker import Broker, owner, positions, wait_label
import callers
import gpu_admission
import gpu_cards
import residency


_group = ContextVar("gpu_group", default=None)
share_gpu = ContextVar("share_gpu", default=False)
SHARE_ENV = "ARTPIPE_INTERNAL_SHARE_GPU"
CPU_ROOM = "ARTPIPE_INTERNAL_CPU_ROOM"
IDLE_SECONDS = 180
IDLE_UTILIZATION_PCT = 5


class WorkerNotAdmitted(Exception):
    """A warm worker tried this ticket once. Its caller can wait outside."""


class Cancelled(RuntimeError):
    """Someone cancelled this queue job, card job or prompt. Whoever goes on after an error stops at this one."""


def cancelled(exc):
    """Whether an error is a cancel, or was raised out of one."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, Cancelled):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


_tried = {}     # ticket -> its `free`: how long the card was short and when a server was last asked to unload outlive one try


class IdleGPU:
    def __init__(self):
        self.since = self.last_sample = self.device = None
        self.reported = False

    def observe(self, sample, now, interval):
        if (not sample or sample["utilization_pct"] > IDLE_UTILIZATION_PCT
                or sample["device"] != self.device or now - self.last_sample > 2 * interval):
            self.since = None
        self.device = sample["device"] if sample else None
        self.last_sample = now
        if sample and sample["utilization_pct"] <= IDLE_UTILIZATION_PCT:
            if self.since is None:
                self.since = now
            elapsed = int(now - self.since)
            if elapsed >= IDLE_SECONDS:
                self.reported = True
                return {"gpu_idle": {"sampled_seconds": elapsed, "utilization_at_most_pct": IDLE_UTILIZATION_PCT}}
        if self.reported:
            self.reported = False
            return {"gpu_idle": None}
        return {}


@contextmanager
def group():
    """Share one broker across benchmark cases.

    Each case takes its own ticket and releases the render lock when it finishes, so waiting
    tickets run between cases. Holding the lock between cases would block GPU worker
    subprocesses (neural cutout, segment) that this process then waits for.
    """
    broker = Broker()
    token = _group.set(broker)
    try:
        yield
    finally:
        _group.reset(token)
        broker.close()


def default_klein_mib(graph, locks):
    """Main RAM an edit with the default Klein files reserves as a job of its own (`job_fit`: pinned weights plus 2048 MiB),
    None for any other graph."""
    import capacity
    import model_profiles
    import supplied_graph

    step = {"id": "edit", "kind": "edit"}
    files = set(model_profiles.selected([step])["klein"]["files"].values())
    if {row["file"] for row in supplied_graph.models(graph)} != files:
        return None
    return next((row["weights_mib"] + 2048 for row, _ in capacity.selections([step], locks) if row["model"] == "klein" and row.get("weights_mib")), None)


_PRIMARY_SLOTS = ("checkpoint", "lego", "denoiser")
_AUXILIARY_SLOTS = ("encoder", "language", "vae", "texture_vae", "vision", "controlnet", "lora", "distill")


def _selected_model_name(selected, files, fallback):
    for k, p in selected.items():
        if any(v in files for slot, v in p["files"].items() if slot in _PRIMARY_SLOTS):
            return k
    for k, p in selected.items():
        if any(v in files for slot, v in p["files"].items() if slot not in _AUXILIARY_SLOTS):
            return k
    return next(iter(selected), fallback)


def estimate(step, graph, root, stats, locks):
    """Keep estimates and their provenance. Offload is always admissible."""
    import capacity
    import comfy_memory
    import model_profiles as profiles

    if step["kind"] == "videofill" and step.get("engine") == "still" and any(
            node["class_type"] == "Flux2Scheduler" for node in graph.values()):
        # Keep the parent step for queue tracking. Only this graph loads the still model.
        from capabilities.videofill.plan import repaint_step

        step = repaint_step(step)
    selected = profiles.selected([step])
    files = {v for node in graph.values() for v in node["inputs"].values() if isinstance(v, str)}
    name = _selected_model_name(selected, files, step["kind"])
    budget = selected.get(name, {}).get("budget", {})
    resources = {}
    if step.get("batch_size", 1) == 1 and budget:
        resources = {k[4:]: v for k, v in budget.items() if k in ("min_vram_mib", "min_ram_mib")}
        resources["source"] = "profile_minimum"
    costs = []
    if hasattr(capacity, "selections"):
        costs = [row for row, _ in capacity.selections([step], locks(), selected) if row["model"] == name]
        if costs:
            resources.update({k: v for k, v in costs[0].items() if k in (
                "vram_mib", "ram_mib", "method", "estimated", "seconds", "slowdown") and v is not None})
            resources["source"] = "profile_cost"
    for row in comfy_memory.batches(root, [step], selected, stats, {"devices": []}, costs):
        if row["source"] == "sampled_delta" and name == profiles.model_id(step):
            resources.update({k + "_mib": v for k, v in row["required_mib"].items()},
                             source=row["source"], manifest=row["manifest"])
    weights = residency.weights(selected[name], locks()) if name in selected else {}
    if profiles.fixed_video_engine(step):
        import video
        name = step["engine"]
        weights = {residency.canonical(row["path"]): row["bytes"] for row in video.weights(step, locks())}
    if profiles.fixed_audio_engine(step):
        # The files load in turn, so the measured peak counts and not their sum.
        import acestep
        name = "acestep_xl"
        weights = {residency.canonical(row["path"]): row["bytes"] for row in acestep.weights(step, locks())}
        resources = {"vram_mib": acestep.ENGINE_CHOICES[name]["vram_mib"], "source": "profile_cost"}
    if not weights and (step["kind"] == "comfygraph" or (graph and step["kind"] in ("layerise", "layerfill", "layerwork", "edit"))):
        # Supplied or internal graphs (such as layerise FLUX.3 drafts) name their weights directly.
        import supplied_graph
        rows, _ = supplied_graph.pinned(supplied_graph.models(graph), locks())
        weights = {residency.canonical(row["path"]): row["bytes"] for row in rows if row.get("bytes")}
        graph_model = supplied_graph.model_name(rows, name)
        if step["kind"] == "comfygraph":
            name = graph_model
            if name == "minglayer":
                import layer_splitter
                dev = comfy_memory.selected_stats_device((stats or {}).get("devices"), home=root)
                vram_gib = (float(dev["vram_total"]) / (1024 ** 3)) if dev.get("vram_total") else None
                plan = layer_splitter.card_plan(vram_gib)
                resources.update(vram_mib=plan["vram_mib"], ram_mib=plan["ram_mib"],
                                 source="estimated_splitter", estimated=True)
        if graph_model == "flux3-klein" or any("flux3-image-klein" in p.lower() for p in weights):
            import removal_drafts
            dev = comfy_memory.selected_stats_device((stats or {}).get("devices"), home=root)
            total_mib = (int(dev["vram_total"]) // 2**20) if dev.get("vram_total") else None
            if need := removal_drafts.vram_mib(["flux3-klein"], total_mib):
                resources.update(vram_mib=need, source="measured_peak", estimated=False)
            if (floor := removal_drafts.vram_floor(["flux3-klein"])) and (total_mib is None or floor <= total_mib):
                resources["vram_floor_mib"] = floor
    if step["kind"] == "layerise" and (own := default_klein_mib(graph, locks())):
        resources["ram_own_mib"] = own
    if weights and "vram_mib" not in resources:
        size = sum(weights.values())
        resources.update(vram_mib=(size + 2**20 - 1) // 2**20, source="weight_bytes", estimated=True)
    if resources.get("source") == "weight_bytes":
        import edit_memory

        device = comfy_memory.selected_stats_device((stats or {}).get("devices"), root)
        found = edit_memory.graph_shape(graph)
        sized = edit_memory.need(*found, (device.get("vram_total") or 0) // 2**20 or None) if found else None
        if sized:       # the picture and its references weigh too; main memory stays the figure from the weights
            resources.setdefault("ram_mib", resources["vram_mib"] + 8192)
            resources.update(vram_mib=sized["vram_mib"], source="edit_size")
    import lease_ram
    import supplied_graph

    def pinned():
        rows, problems = supplied_graph.pinned(supplied_graph.models(graph), locks())
        return [dict(row, path=residency.canonical(row["path"])) for row in rows], problems

    return {"model": name, "resources": resources, "weights": weights,
            **lease_ram.graph_work(graph, weights, pinned, lambda file: Path(root) / "comfyui/input" / file, stats)}


SHORT_WAIT = 60  # seconds a job with `starts_short` waits for its estimate
SETTLE = 30      # seconds of shortage before memory that can never come free ends a wait
BLIND_WAIT = 600 # the same where the driver does not say who holds the card


def _worker_memory(need, given, *, starts_short=False, any_server=False, hard_limit=False, measured=False, worker=None):
    """Free driver memory for Broker.claim, which runs this under render.lock. When a worker's budget is short, an idle
    ComfyUI unloads first. If something else holds the card, the ticket waits as blocked and lets others pass.

    `starts_short` is for workers that do not refuse to start below their estimate: they may offload, fall back or need
    less, so they get the card after SHORT_WAIT. On a small card the desktop alone can hold the difference for good.
    `any_server` is for workers that ask any idle local ComfyUI to unload, also one that Artpipe did not start.
    A need that cannot come free, even when every other program leaves the card, ends the wait with UnreachableVRAM."""
    import comfy_server

    asked, seen, last = float("-inf"), float("-inf"), None
    short_since, stranger_asked, own_idle, stranger_idle = None, False, False, False

    def free():
        nonlocal asked, seen, last, short_since, stranger_asked, own_idle, stranger_idle
        if last and time.monotonic() - seen < 1:
            return last
        if time.monotonic() - seen > 10:
            short_since = None  # another job had the card in between
        sample = gpu_admission.physical_sample()
        if sample and sample.get("card") and (selected := gpu_cards.current()) and sample["card"] != selected:
            return sample
        if sample and hard_limit and not starts_short:
            if need > sample["total_vram_mib"]:
                return sample
        elif not sample or need > sample.get("total_vram_mib", 0):
            return given() if callable(given) else given  # the worker decides, as on cards without a driver reading

        def available(sample):
            room = gpu_admission.worker_room(sample["total_vram_mib"], sample["free_vram_mib"], need)
            if "card" in sample:
                room["card"] = sample["card"]
            if hard_limit and not starts_short:
                room["worker_fits"] = sample["free_vram_mib"] >= need
            return room

        room = available(sample)
        if not room["worker_fits"] and time.monotonic() - asked >= 5:
            asked = time.monotonic()
            unloaded = own_idle = comfy_server.unload_own()
            if not unloaded and any_server and not stranger_asked:
                stranger_asked = True  # once: somebody may be working there
                unloaded = stranger_idle = comfy_server.unload_own(any_server=True)
            if unloaded:
                # Release the broker lock and let a later claim sample again if it is still short.
                room = available(gpu_admission.physical_sample() or sample)
        seen = time.monotonic()
        if room["worker_fits"]:
            short_since = None
        else:
            short_since = seen if short_since is None else short_since
            if starts_short and seen - short_since >= SHORT_WAIT:
                room["worker_fits"] = True  # the worker decides
            elif not starts_short and seen - short_since >= SETTLE:
                wanted = need if hard_limit else min(need, sample["total_vram_mib"] * .9)
                most = gpu_admission.reachable(room, unloaded=own_idle or stranger_idle)
                if most is None and seen - short_since >= BLIND_WAIT:
                    most = room["free_vram_mib"]
                # It ran on this card before, so a gap within the margin is only what else was open then.
                enough = wanted - gpu_admission.MEASURED_MARGIN_MIB if measured else wanted
                if most is not None and most < wanted and room["free_vram_mib"] >= enough:
                    room["worker_fits"] = True
                elif most is not None and most < enough:
                    raise gpu_admission.UnreachableVRAM(wanted, most, sample["total_vram_mib"], worker, measured)
        last = None if room["worker_fits"] else room
        return room

    return free


def _floor_memory(job, given, *, worker=None):
    """Bound waits when gpu_admission.fit blocks a strict graph floor with UnreachableVRAM."""
    short_since = None

    def free():
        nonlocal short_since
        cap = given() if callable(given) else given
        if not isinstance(cap, dict):
            return cap
        admitted = gpu_admission.fit(job, cap)
        if admitted.get("blocked_reason") != "insufficient_available_vram":
            short_since = None
            return cap
        need = admitted.get("required_vram_mib")
        avail = cap.get("available_vram_mib")
        if avail is None:
            avail = cap.get("free_vram_mib")
        now = time.monotonic()
        short_since = now if short_since is None else short_since
        if need is not None and now - short_since >= SETTLE:
            most = gpu_admission.reachable(cap, unloaded=bool(cap.get("cache_released")))
            if most is None and now - short_since >= BLIND_WAIT:
                most = avail
            if most is not None and most < need:
                raise gpu_admission.UnreachableVRAM(need, most, cap.get("total_vram_mib") or 0, worker, False)
        return cap

    return free


@contextmanager
def gpu(job, *args, caller_exit=callers.leave, **options):
    """One turn on the card, see `_turn`. The lease names who the process computes for, and the process ends when they are gone."""
    if chain := callers.chain():
        job = dict(job, callers=chain)
    with callers.watched(leave=caller_exit), _turn(job, *args, **options) as held:
        yield held


def inside_room(home=None):
    """Find the active room lease of an actual ancestor in this runtime."""
    if not (key := os.environ.get(CPU_ROOM)):
        return None
    import paths
    import psutil

    path = Path(home or paths.runtime_home) / "data/artpipe/cpu/broker.sqlite3"
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT process,job FROM jobs WHERE id=? AND state IN ('leased','running')""", (key,)).fetchone()
    if row and json.loads(row[1]).get("kind") == "room":
        process = json.loads(row[0])
        if any(parent.pid == process["pid"] and owner(parent.pid) == process for parent in psutil.Process().parents()):
            return key
    return None


@contextmanager
def cpu(job, priority, *, home=None, waiting=None, caller_exit=callers.leave):
    """A queued CPU step reserves main memory without holding a graphics card."""
    if key := inside_room(home):
        yield {"id": key}, (lambda _usage: None), threading.Event(), {}
        return
    with gpu(dict(job, transient=True), priority, None, home=home, cpu_only=True,
             waiting=waiting, caller_exit=caller_exit) as held:
        yield held


def _job(job, priority, shareable=False):
    import os
    import step_measure

    observation = step_measure.current.get()
    if run := step_measure.run_lease(observation):
        priority = run["priority"]
        if run.get("ram_mib"):
            resources = dict(job.get("resources") or {})
            if run.get("ram_beside_mib") is None:
                if not job.get("transient"):
                    resources["ram_mib"] = max(resources.get("ram_mib") or 0, run["ram_mib"])
                    if run.get("ram_floor_mib"):
                        resources["ram_floor_mib"] = run["ram_floor_mib"]
            else:       # each call for itself, beside the step's own process; without a figure of its own it keeps the step's
                resources.update(ram_beside_mib=run["ram_beside_mib"], ram_step_mib=run["ram_mib"])
            job = dict(job, resources=resources)
        job = dict(job, **{key: run[key] for key in step_measure.RUN_FIELDS})
        if observation is not None and run.get("followed_by") and not job.get("transient"):
            job["followed_by"] = run["followed_by"]
    child_scope = os.environ.get(step_measure.SCOPE) if observation is None else None
    if observation is not None or child_scope:
        job = dict(job, step_scope=observation.scope if observation is not None else child_scope)
    worker_name = job.get("model") or job.get("step")
    if job.get("transient") and job.get("resources", {}).get("vram_mib") is not None:
        original_budget = job["resources"]["vram_mib"]
        if measured := step_measure.worker_peak(worker_name):
            job = dict(job, resources=dict(job["resources"], vram_mib=measured[0], source="measured_step"))
            if shareable and os.environ.get(SHARE_ENV) == "1" and not _group.get():
                job["share_gpu"] = True
                job["resources"].update(measured_worker_mib=measured[1], shared_floor_mib=original_budget)
    return job, priority


def followers(steps, backend):
    """{step ID: ID of the next step} where both draw in ComfyUI with the same one model, so that the second may keep the card of the first."""
    import load_order
    import model_profiles
    import registry

    def drawn(step):
        if step["kind"] in registry.PLUGINS and registry.hook(step["kind"], "stages"):
            return set(load_order.loads(step))
        if step["kind"] == "comfygraph" and step.get("graph"):
            import json
            import supplied_graph
            from capabilities.comfygraph.plan import _graph
            raw, limit = step["graph"], 2 * 1024 * 1024
            g = raw if isinstance(raw, dict) else None
            if g is None and isinstance(raw, str):
                with suppress(Exception):
                    g = _graph(step, max_bytes=limit)
                if g is None and (p := Path(raw)).is_absolute() and p.is_file():
                    with suppress(OSError, ValueError):
                        g = supplied_graph.load(p, max_bytes=limit)
            if isinstance(g, dict):
                with suppress(ValueError, KeyError, TypeError):
                    bound = json.loads(json.dumps(supplied_graph.check(g)))
                    for target, val in (step.get("set") or {}).items():
                        node_id, sep, field = str(target).partition(".")
                        if sep and isinstance(val, str) and node_id in bound:
                            bound[node_id]["inputs"][field] = val
                    if files := tuple(sorted({row["file"] for row in supplied_graph.models(bound)})):
                        return {files}
        return set(model_profiles.selected([step]))
    models = [drawn(step) if backend(step).startswith("comfy/") else set() for step in steps]
    return {steps[n]["id"]: steps[n + 1]["id"] for n in range(len(steps) - 1) if len(models[n]) == 1 and models[n] == models[n + 1]}


@contextmanager
def place(home, wanted):
    """At the end of a run, also of one that fails or is cancelled, the card it kept for a next step is free at once."""
    try:
        yield
    finally:
        if wanted:
            with suppress(OSError, sqlite3.Error):
                Broker(home).leave_place(owner())


@contextmanager
def worker_ticket(job, priority, *, device=None):
    """Publish a warm request before it connects. The helper can claim this exact ticket."""
    import lease_ram

    lease_ram.trim_host_ram()
    job, priority = _job(job, priority)
    broker = Broker(device=device) if device is not None else Broker()
    key = broker.submit(dict(job, client=owner(), callers=[*callers.chain(), callers.process()]), priority)
    try:
        yield key
    finally:
        if broker.queued(key):
            broker.cancel(key)
        broker.close()


@contextmanager
def _turn(job, priority, free, queued=None, *, home=None, blocking=True, poll_interval=.25, ticket=None,
        shareable=False, warm_weights=(), step_aside=False, cpu_only=False, waiting=None):
    """Enqueue without holding render.lock. Only the selected caller may proceed."""
    import os
    import lease_ram
    import step_measure

    job, priority = _job(job, priority, shareable)
    observation = step_measure.current.get()
    worker_name = (job.get("model") or job.get("step")) if job.get("transient") else None
    if job.get("transient") and (resources := job.get("resources", {})).get("vram_mib") is not None:
        free = _worker_memory(resources["vram_mib"], free, starts_short=job.get("starts_short", False),
                              any_server=job.get("any_server", False),
                              hard_limit=resources.get("hard_limit", False) or resources.get("source") == "measured_step",
                              measured=resources.get("source") == "measured_step", worker=worker_name)
    elif (job.get("resources") or {}).get("vram_floor_mib") is not None and free is not None:
        free = _floor_memory(job, free, worker=job.get("model") or job.get("step"))
    measuring = bool(observation is not None or job.get("step_scope"))
    if os.environ.get("ARTPIPE_BROKER_HELD") == "1":
        held_lease = {"id": "sandbox-parent", "usage": dict(job.get("resources") or {})}
        held_result = {"ok": False}
        token = step_measure.lease_result.set(held_result) if observation is not None else None
        try:
            yield held_lease, (lambda _usage: None), threading.Event(), held_result
            held_result["ok"] = True
        finally:
            if token is not None:
                step_measure.lease_result.reset(token)
                observation.collect(held_result)
        return
    if step_aside:
        free = _tried.pop(ticket, free)
        while len(_tried) >= 64:
            del _tried[next(iter(_tried))]
    lease_ram.trim_host_ram()
    if warm_weights and not ticket:
        from weight_cache import warm

        started = time.monotonic()
        read_bytes = warm(warm_weights)
        job = dict(job, weight_cache={"read_bytes": read_bytes, "seconds": round(time.monotonic() - started, 3)})
    queued_at = time.monotonic() if measuring else None
    grouped = None if cpu_only else _group.get()
    if cpu_only:
        broker = Broker(home, device="cpu")
    elif grouped and (home is None or Path(home) == grouped.home):
        broker = grouped
    else:
        broker = Broker(home) if home is not None else Broker()
    worker = owner()
    if ticket and broker.spent(ticket):
        ticket, step_aside = None, False    # the helper that had it ended in the middle of the work: this one asks for a new turn
    key = ticket or broker.submit(dict(job, client=worker), priority)
    lease = None
    try:
        if queued and not ticket:
            queued(key)
        trimmed = False
        while not lease:
            lease = broker.claim({"name": str(worker["pid"]), "job_id": key, "ticket": bool(ticket)}, free, None)
            if not lease:
                if not blocking and not step_aside:
                    raise BlockingIOError("Resource queue is busy or another ticket is ahead")
                if not broker.queued(key):
                    raise Cancelled(f"Queue job {key} cancelled")
                if waiting is not None:
                    waiting(broker, key)
                if step_aside:
                    _tried[ticket] = free
                    raise WorkerNotAdmitted()
                if not trimmed:
                    lease_ram.trim_host_ram()
                    trimmed = True
                time.sleep(poll_interval)
    finally:
        if not lease and not step_aside:
            broker.cancel(key)

    wait = max(0, time.monotonic() - queued_at) if measuring else None
    # Only a parked helper's first admission waited outside this call. A retry
    # keeps the original submission stamp, which also covers work already done.
    if (measuring and step_aside and lease.get("attempts", 1) == 1
            and lease.get("claimed") is not None and lease.get("submitted") is not None):
        wait = max(wait, max(0, lease["claimed"] - lease["submitted"]))
    stopped = threading.Event()
    cancelled = threading.Event()
    errors = []
    idle = IdleGPU()
    interval = broker.ttl / 3
    ram, server_port = None, job.get("port")
    if lease.get("job", {}).get("host_ram_profile") and not job.get("comfy_maintenance"):
        with suppress(OSError, RuntimeError):
            if job.get("transient") is False and not job.get("port"):
                ram, server_port = lease_ram.script_server(broker.home)
            else:
                ram = lease_ram.Sampler(None if job.get("port") else worker["pid"])

    def keep_alive():
        while not stopped.wait(interval):
            try:
                usage = idle.observe(gpu_admission.physical_sample(), time.monotonic(), interval) if not (grouped or cpu_only) else {}
                if broker.heartbeat(lease, usage):
                    cancelled.set()
            except Exception as exc:
                errors.append(exc)
                return

    result = {"ok": False}
    if measuring:
        result["step_wait"] = wait
        if worker_name:
            result["step_worker"] = worker_name
    elif lease.get("job", {}).get("step_scope"):        # a warm helper works for a step: the step's wait is no work of its own
        result["step_wait"] = max(0, lease["claimed"] - lease["submitted"])
    if note := lease.get("usage", {}).get("ram_note"):
        result["ram_note"] = note
    if lease.get("usage", {}).get("shared_gpu"):
        result["shared_gpu"] = True

    def heartbeat(usage):
        if "ram_server_pid" in usage:
            if ram:
                ram.follow(usage["ram_server_pid"], growth=True)     # what an unloaded server still keeps is not this job's
            usage = {key: value for key, value in usage.items() if key != "ram_server_pid"}
        if ram and (child := usage.get("sandbox_child")):
            ram.follow(child["pid"])
        if ram and ram.pid is None and job.get("port") and usage.get("client_prompt_id"):
            import comfy_server

            pid = comfy_server.server_pid(broker.home, job["port"])
            if pid:
                ram.follow(pid, growth=True)
        if errors:
            raise errors[0]
        if broker.heartbeat(lease, usage):
            cancelled.set()

    thread = threading.Thread(target=keep_alive, daemon=True)
    thread.start()
    token = step_measure.lease_result.set(result) if measuring else None
    try:
        if result.get("shared_gpu"):
            heartbeat({})
            if cancelled.is_set():
                raise Cancelled("GPU job cancelled")
        yield lease, heartbeat, cancelled, result
        result.update(ok=True)
    except BaseException as exc:
        result["error"] = str(exc)[:500]
        if result.get("shared_gpu"):
            from comfy_sandbox import device_fault

            if fault := device_fault(exc):
                result["device_fault"] = fault
        if token is not None:
            from fit_rule import is_oom
            result["step_fault"] = "oom" if is_oom(exc) else type(exc).__name__
        raise
    finally:
        stopped.set()
        thread.join()
        if ram:
            peak = ram.finish()
            held = lease_ram.server_reading(ram, broker.home, server_port) if server_port else None
            if peak:
                result["lease_ram_mib"] = peak
            if held and held > 0:
                result["server_ram_mib"] = held
            host_peak = ram.top if not ram.ambiguous and (job.get("transient") or result.get("lane") == "sandbox") else held
            if host_peak and host_peak > 0:
                result["host_ram_peak_mib"] = host_peak
        if token is not None:
            step_measure.lease_result.reset(token)
        if observation is not None:
            observation.collect(result)
        broker.finish(lease, result)


def add_parser(commands):
    commands.add_parser("list").add_argument("--all", action="store_true", help="include terminal jobs")
    commands.add_parser("measure", help="time sequential weight reads for a profile").add_argument("model")


def _held(broker, key):
    """Who holds the card this job waits for."""
    info = positions(broker.home, [key]).get(key, {}) if key else {}
    return {field: info[field] for field in ("holder", "reason", "warning") if field in info}


def command(args, locks):
    import gpu_cards
    import paths

    key = getattr(args, "id", None)
    broker = Broker(device="cpu") if key and gpu_cards.ticket(paths.runtime_home, key) == "cpu" else Broker()
    if args.action == "measure":
        samples = residency.measure(args.model, locks())
        broker.record_reads(samples)
        return {"ok": True, "model": args.model, "reads": samples}
    if args.action == "status":
        row = broker.status(args.id)
        usage = row.get("usage") or {}
        if label := wait_label(row["state"], usage.get("blocked_reason")):
            row["waiting_for"] = label
        if row["state"] == "blocked" and usage.get("blocked_reason") == "insufficient_available_vram":
            import gpu_wait

            row["warning"] = gpu_wait.line(broker.home, {"id": args.id, **usage})
        if row["state"] == "blocked" and usage.get("blocked_reason") == "shared_ram":
            row["message"] = "It starts when memory is free. Leave other jobs running."
        row.update(_held(broker, args.id))
        return {"ok": True, **row}
    if args.action == "cancel":
        done = broker.cancel(args.id, other_project=getattr(args, "other_project", False))
        out = {"ok": True, "id": args.id, "cancelled": done}
        if not done:
            try:
                row = broker.status(args.id)
            except Exception:
                row = None
            if row:
                scope = (row.get("job") or {}).get("step_scope") or ""
                run_id = scope.partition("/")[0] if "/" in scope else ""
                if row.get("state") in ("leased", "running"):
                    out["cancel_requested"] = True
                hint = f" Use ./art cancel {run_id} to stop the whole run and its waiting jobs." if run_id else " Use ./art cancel RUN to stop a run and its waiting jobs."
                out["message"] = (f"Ticket {args.id} is {row.get('state')}; cancelling one ticket does not stop a running step's next lease.{hint}"
                                  if row.get("finished") is None else f"Ticket {args.id} had already ended: {row.get('state')}.")
        return out
    rows = broker.list(history=getattr(args, "all", False))
    waiting = next((row["id"] for row in rows if row.get("state") in ("queued", "blocked", "parked")), None)
    idle = next((row["id"] for row in rows if row.get("state") in ("leased", "running")
                 and (row.get("usage") or {}).get("gpu_idle")), None)
    card = _held(broker, waiting) or _held(broker, idle)
    held = card.get("holder")
    return {"ok": True, **gpu_cards.label(), **({"held": held["text"]} if held else {}),
            **({"warning": card["warning"]} if "warning" in card else {}), "jobs": rows, "residency": broker.residency}
