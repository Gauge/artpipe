"""Local step observations, backed by the existing broker database."""
from contextlib import closing, contextmanager, suppress
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import stat
import time

import edit_memory
import gpu_cards
import step_cache

current = ContextVar("step_measurement", default=None)
lease_result = ContextVar("step_lease_result", default=None)
SCOPE = "ARTPIPE_STEP_MEASUREMENT"
WORKER_PEAKS = "ARTPIPE_STEP_WORKER_PEAKS"
RUN_LEASE = "ARTPIPE_INTERNAL_RUN_LEASE"
RUN_FIELDS = ("name", "manifest", "step", "owner")

# These characteristics affect work without depending on the prompt, seed, or
# the names of inputs and outputs. Sizes of supplied files are bucketed below.
CONFIG = (
    "engine", "model", "variant", "device", "offload", "weight_dtype", "method",
    "mode", "sam2_variant", "dino_variant", "backend", "adapter_pin", "named_graph",
    "steps", "sampler", "scheduler", "mask", "regions", "loras", "lora", "cutout",
    "vision_mode", "finishing_check", "cleanup", "transform", "repose", "canvas", "shortlist",
    "control", "controlnet", "guides", "upscale", "cfg", "denoise",
    "held", "figures", "retries", "offloading", "rank",
)
PACE = ("steps", "sampler", "scheduler")     # longer or shorter, but the same graph in memory
SIZES = (
    "size", "width", "height", "target", "resolution", "batch_size", "tries", "frames",
    "frame_count", "seconds", "fps", "angles", "count", "duration", "max_edge", "views",
    "texture_size", "work_pixels", "scale", "frame_batch", "megapixels",
)


def _bucket(size):
    return (size - 1).bit_length() if size > 0 else 0


def _inputs(step, prior):
    import contract
    from paths import code_root, contained

    sizes = []
    for owner, field in contract.paths(step):
        value = str(owner[field])
        if value.startswith("@"):
            key, _, leaf = value[1:].partition("/")
            sizes.append(["reference", prior.get(key), leaf if key in prior else "external"])
            continue
        try:
            path = contained(code_root, value)
            info = path.stat()
            sizes.append(["file", _bucket(info.st_size)] if stat.S_ISREG(info.st_mode) else ["directory"])
        except (OSError, ValueError):
            sizes.append(["unknown"])
    return sizes


def peak_keys(steps, backend, home):
    """The key under which a memory peak also counts for a step that only takes more or fewer sampling steps."""
    return (row[-1] for row in _described(steps, backend, home))


def identities(steps, backend, home):
    return (row[0] for row in _described(steps, backend, home))


def _described(steps, backend, home):
    import comfy_server
    import model_profiles as profiles
    import registry
    import removal_drafts
    import setup_settings

    device = setup_settings.configured_gpu_device(home=home)
    small_device = setup_settings.configured_small_gpu_device(home=home)
    if small_device == device:
        small_device = None
    prior = {}
    for step in steps:
        kind = step["kind"]
        group = backend(step)
        selection = profiles.selected([step])
        model = step.get("engine") or step.get("model") or group.removeprefix("comfy/")
        if kind == "cutout":
            from cutout import resolve_engine
            from cutout_opinion import engine_for
            from cutout_places import uses_models
            from capabilities.cutout.plan import backdrop_draws, backdrop_refines

            model = resolve_engine(step)
            modes = []
            if model == "backdrop":
                modes.append("draw" if backdrop_draws(step) else "saved")
                if backdrop_refines(step):
                    modes.append("fit")
            if second := engine_for(step, model):
                modes.append(second)
            find, repair = uses_models(step)
            if find:
                modes.append("sam3")
            if repair:
                modes.append("fit")
            if modes:
                model = "-".join([model, *modes])
        if kind == "rig":
            from rigging import method
            model = method(step)
        if kind == "keypoints" and model in ("auto", "dwpose"):
            model = "onnx"      # as its runs were recorded before the engine could be chosen
        config = {k: step[k] for k in CONFIG if k in step}
        if small_device is not None:
            config["small_gpu_device"] = small_device
        if kind == "layerwork":
            from capabilities.layerwork.plan import finds

            mode = step.get("do")
            if mode == "shadow":
                mode = "shadow-sam3" if finds(step) else "shadow-support" if step.get("mask") else "shadow-cpu"
            model = f"{model}-{mode}" + "".join(f"-{k}" for k in ("regions", "outline") if step.get(k))
            if step.get("stop_at"):
                model += f"-to-{step['stop_at']}"
        if kind == "layerise":
            import layer_steps

            model = layer_steps.fill_engine(step, "fill")
            config.update({key: step.get(key) for key in ("fill", "depth", "matte", "shadows", "profile")})
        if kind == "partsplit":
            model = "cpu"   # compatibility with prior whole-step estimates, independent of isolated workers
            config.update({key: step[key] for key in ("parts", "body", "depth") if key in step})
        if kind in ("segment", "layerfind"):
            import segment

            model = step.get("engine") or segment.DEFAULT_ENGINE
            if kind == "segment" and group == "cpu":
                model += "-cpu"
        if kind == "vectorise":                 # a picture that chooses its own colours takes many times as long as six
            config["colors"] = step.get("colors") or len(step.get("palette") or ()) or "as needed"
        if kind == "layerfind":                 # one name of the caller's is a small part of a search with every built-in word
            from capabilities.layerfind.plan import images
            config["images"] = [step.get("profile"), bool(step.get("parts")), *map(_bucket, images(step)[:2])]
        if chosen := registry.hook(kind, "chosen"):
            model = config["engine"] = chosen(step)       # a run on the card and one on the processor never share times
        if (drawn := removal_drafts.of_step(step)) and kind != "edit" and (drawn != [removal_drafts.DEFAULT] or step.get("drafts")):
            config["drafts"] = drawn, len(step.get("drafts") or [1])        # another model's runs say nothing about these
        if kind in ("audio", "music"):
            from sound import key_takes
            if key_takes(step) > 1:             # up to four takes, so such runs say nothing about a piece drawn once
                config["key"] = True
        if "mask" in config:
            config["mask"] = True
        if "regions" in config:
            config["regions"] = len(config["regions"])
        if group.startswith("comfy/"):
            config["endpoint"] = comfy_server.URL
            config["peak_sampling"] = "verified-clean-v1"
        shape = {k: step[k] for k in SIZES if k in step}
        shape.setdefault("batch_size", 1)
        if kind == "vid2sheet" and step.get("alpha") == "matte":
            config["alpha"] = "matte"
            shape.update({k: step[k] for k in ("max_frames", "start", "end") if k in step})
        if kind == "edit":
            import remove_shared
            if remove_shared.wanted(step):
                config["operation"] = "remove" if remove_shared.draws(step) else "rejoin" if step.get("rejoin") else "outline"
                if not step.get("remove_target"):
                    config["finds_target"] = True
                if drawn := remove_shared.models(step):
                    model = config["drafts"] = " + ".join(drawn)
                    config["asks"] = len(remove_shared.asks(step))
        if kind == "mesh" and step.get("resolution") == 1024:
            shape.update(repair_cells=512, faces=step.get("faces", 64000))
        if kind == "layerclean":
            from capabilities.layerclean.plan import layerset_info

            count, mp = layerset_info(step)
            if count is not None:
                shape["layers"] = _bucket(count)
                shape["megapixels"] = _bucket(max(1, round(mp * 4)))
        if kind in profiles.DRAW or kind == "pose":
            shape["width"], shape["height"] = profiles.canvas_size(step)
            shape.pop("size", None)
        if kind == "edit" and (canvas := edit_memory.shape(step)):
            shape["canvas"] = canvas        # width, height and references: the file size of a picture says little about them
        for key in ("text", "prompt"):
            if isinstance(step.get(key), str):
                shape[key + "_length"] = _bucket(len(step[key]))
        incoming = _inputs(step, prior)
        if kind == "lookreview":
            from capabilities.lookreview.plan import planning_pixels
            from vision_detail import DETAIL_MIN_WHOLE_SCALE, LOCAL_PROFILE

            config["send_policy"] = [DETAIL_MIN_WHOLE_SCALE, LOCAL_PROFILE]
            pixels = planning_pixels(step, home)
            refs = step.get("references") or [step["reference"]]
            shape["sent_pixels"] = [pixels[name] for name in (*refs, *step["takes"])]
        inputs = json.dumps([shape, incoming], sort_keys=True, separators=(",", ":"))
        key = step.get("id", kind)
        prior[key] = step_cache.digest(inputs)
        chosen = {name: (profile["files"], profile.get("pins")) for name, profile in selection.items()}
        if kind == "comfygraph" and "graph" in step:
            config["graph"] = step["graph"]
        whole, still = (step_cache.digest([socket.gethostname(), device, group, chosen, c])
                        for c in (config, {k: v for k, v in config.items() if k not in PACE}))
        yield (kind, model, whole, inputs), (kind, model, still)


def environment(env):
    import callers

    env = callers.environment(env)
    observation = current.get()
    if observation is not None:
        observation.children = True
        enriched = dict(env, **{SCOPE: observation.scope})
        if observation.run_lease is not None:
            enriched[RUN_LEASE] = json.dumps(observation.run_lease, separators=(",", ":"))
        enriched[WORKER_PEAKS] = json.dumps(observation.worker_peaks, separators=(",", ":"))
        return enriched
    return env


def run_lease(observation):
    """Return the run's priority and attribution for an in-process or worker lease."""
    if observation is not None and observation.run_lease is not None:
        return observation.run_lease
    try:
        inherited = json.loads(os.environ.get(RUN_LEASE, "null"))
    except ValueError:
        return None
    if (isinstance(inherited, dict) and type(inherited.get("priority")) is int
            and all(key in inherited for key in RUN_FIELDS)):
        return inherited
    return None


def worker_peak(worker):
    """What this worker itself took in earlier runs of a comparable step: (need, highest), or None.

    A step can hold a small worker beside a large drawing, so the peak of the whole step says nothing about it."""
    observation = current.get()
    try:
        peaks = observation.worker_peaks if observation is not None else json.loads(os.environ.get(WORKER_PEAKS, "{}"))
        need, highest = map(float, peaks[worker])
    except (KeyError, TypeError, ValueError):
        return None
    return (need, highest) if 0 < need <= highest < math.inf else None


def rss_peak_mib():
    """Resident process high-water mark. An unavailable reading must not erase the budget."""
    try:
        import resource
        import sys
        # Some helpers (e.g. UniRig) wait for their GPU subprocess inside the lease.
        # A fork can inherit the parent's entire resident set. High-water marks
        # are per process and at different times, so adding them counts it twice.
        peak = max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    except (ImportError, OSError, AttributeError):
        return None
    return math.ceil(peak / (2**20 if sys.platform == "darwin" else 1024)) or None


def process_peak(torch, device=0):
    """The most MiB of the card this whole process held: torch's reserved peak and the CUDA context beside it.

    The driver counts both for the process now, so what torch does not hold of that is the context. Where the driver names no
    process, the context measured on this card counts. None when neither is known: a part of the need is no measurement."""
    import gpu_admission

    try:
        now, most = (int(read(device)) / gpu_admission.MIB for read in (torch.cuda.memory_reserved, torch.cuda.max_memory_reserved))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return None
    if most <= 0:
        return None
    used = gpu_admission.own_mib()
    context = gpu_admission.context_mib() if used is None else max(0, used - now)
    return None if context is None else round(max(used or 0, most + context), 1)


def peak(mib):
    """Report what a worker took: MiB of its whole process, from `process_peak`. None reports nothing."""
    result = lease_result.get()
    if result is not None and type(mib) in (int, float) and math.isfinite(mib) and mib > 0:
        result["step_peak_mib"] = max(mib, result.get("step_peak_mib", 0))


class Observation:
    def __init__(self, scope, worker_peaks=None, run_lease=None):
        self.scope, self.worker_peaks = scope, worker_peaks or {}
        self.workers = {}
        self.run_lease = run_lease
        self.wait = 0
        self.warm = None
        self.peaks = []
        self.fault = None
        self.prefill = {}
        self.children = False
        self.skip = False
        self.ram_notes = {}     # a job that started with less memory than estimated, said once
        self.ran = None         # what a step that chooses while it runs took in the end, named as its `chosen` hook does

    def collect(self, result):
        if note := result.get("ram_note"):
            self.ram_notes[note] = None
        self.skip |= bool(result.get("shared_gpu"))
        self.wait += result.get("step_wait", 0)
        if self.warm is None and "step_warm" in result:
            self.warm = result["step_warm"]
        if result.get("step_peak_mib"):
            self.peaks.append(result["step_peak_mib"])
            if (worker := result.get("step_worker")) and not result.get("step_fault"):
                self.workers[worker] = max(result["step_peak_mib"], self.workers.get(worker, 0))
        self.fault = result.get("step_fault") or self.fault


@contextmanager
def record(broker, scope, identity, report, *, worker_peaks=None, run_lease=None, peak_key=None):
    from fit_rule import is_oom

    parent = current.get()
    observation = Observation(scope, worker_peaks, run_lease)
    token = current.set(observation)
    start = time.monotonic()
    try:
        yield observation
    except BaseException as exc:
        observation.fault = "oom" if is_oom(exc) else type(exc).__name__
        raise
    finally:
        elapsed = time.monotonic() - start
        observation.skip |= observation.ran not in (None, identity[1])
        current.reset(token)
        def _child_leases():
            results = list(broker.step_leases(scope))
            if (home := getattr(broker, "home", None)) and (small := gpu_cards.small_card_device(home)):
                path = gpu_cards.folder(home, device=small) / "broker.sqlite3"
                if path.is_file():
                    with suppress(OSError, sqlite3.Error):
                        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                            results.extend(json.loads(row[0]) for row in db.execute(
                                "SELECT result FROM jobs WHERE json_extract(job,'$.step_scope')=? AND result IS NOT NULL",
                                (scope,)))
            return results

        if broker is not None and observation.children:
            with suppress(OSError, sqlite3.Error):
                observation.ram_notes.update((r["ram_note"], None) for r in _child_leases() if r.get("ram_note"))
        if observation.ram_notes:
            said = report.get("result") if isinstance(report.get("result"), dict) else report
            said["warnings"] = [*(said.get("warnings") or ()), *observation.ram_notes]
        if broker is None:
            report["measurement_warning"] = "local step measurement unavailable"
        else:
            try:
                if observation.children:
                    for result in _child_leases():
                        observation.collect(result)
                fault = observation.fault
                seconds = None if fault else max(0, elapsed - observation.wait)
                peak_mib = max(observation.peaks, default=None) if not fault else None
                if not observation.skip:
                    broker.record_step(scope, identity, bool(observation.warm), seconds, peak_mib, fault,
                                       peak_key=peak_key)
                    broker.record_workers(scope, identity, observation.workers)
                if not fault and not observation.skip:
                    for key, seconds_per_token in observation.prefill.items():
                        broker.record_step(scope + "/prefill", key, False, seconds_per_token, None, None)
            except (OSError, sqlite3.Error):
                report["measurement_warning"] = "local step measurement unavailable"
        if parent is not None:
            parent.wait += observation.wait


def _time_span(values):
    """Drop a separated high tail only with four other observations in the same cohort."""
    n = len(values)
    if n == 0:
        return None, None
    if n >= 5:
        runner_up = values[-2]
        if values[-1] > max(3 * runner_up, runner_up + 10):
            values = values[:-1]
    return values[0], values[-1]


def _covers(measured, asked):
    """Whether a run took at least the asked sizes from the same inputs. A smaller run says nothing about a larger one."""
    (had, had_inputs), (want, want_inputs) = json.loads(measured), json.loads(asked)
    for shape in (had, want):       # a turned picture of the same area takes the same memory, whatever the length of the prompt
        if {"width", "height"} <= shape.keys():
            shape["area"] = shape.pop("width") * shape.pop("height")
    had, want = ({k: v for k, v in shape.items() if not k.endswith("_length")} for shape in (had, want))
    number = lambda value: type(value) in (int, float)
    return had_inputs == want_inputs and had.keys() == want.keys() and all(
        had[k] == v or number(v) and number(had[k]) and had[k] > v for k, v in want.items())


def history(home, keys, *, peak_keys=None):
    """Planning can read an older or missing broker without creating it. Peaks count only where `whole_peaks` has the run."""
    path = gpu_cards.folder(Path(home).absolute()) / "broker.sqlite3"
    if not path.is_file():
        return {}
    try:
        from contextlib import closing
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
            whole = db.execute("SELECT 1 FROM sqlite_master WHERE name='whole_peaks'").fetchone()
            whole = "whole_peaks" if whole else "(SELECT NULL AS scope)"
            has_step_peaks = bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='step_peaks'").fetchone())
            found = {}
            for key in set(keys):
                by_warm = {}
                for warm, seconds in db.execute(
                        """SELECT warm,seconds FROM step_observations
                           WHERE kind=? AND model=? AND config=? AND input_class=?
                           AND fault IS NULL AND seconds IS NOT NULL ORDER BY seconds""", key):
                    by_warm.setdefault(warm, []).append(seconds)
                rows = []
                for warm, count, lo, hi, pcount, pmax, psecond in db.execute(
                        f"""WITH seen AS (SELECT o.*,CASE WHEN w.scope IS NOT NULL THEN o.peak END AS whole
                             FROM step_observations o LEFT JOIN {whole} w ON w.scope=o.scope)
                           SELECT warm,count(seconds),min(seconds),max(seconds),count(whole),max(whole),
                           (SELECT o.whole FROM seen o WHERE o.kind=s.kind AND o.model=s.model
                            AND o.config=s.config AND o.input_class=s.input_class AND o.warm=s.warm
                            AND o.fault IS NULL AND o.whole IS NOT NULL ORDER BY o.whole DESC LIMIT 1 OFFSET 1)
                           FROM seen s WHERE kind=? AND model=? AND config=? AND input_class=?
                           AND fault IS NULL GROUP BY warm""", key):
                    if count >= 3 and warm in by_warm:
                        lo, hi = _time_span(by_warm[warm])
                    rows.append((warm, count, lo, hi, pcount, pmax, psecond))
                if not any(row[4] for row in rows) and (peak_keys or {}).get(key):
                    kind, model, still = peak_keys[key]
                    also = "OR o.scope IN (SELECT scope FROM step_peaks WHERE peak_key=?)" if has_step_peaks else ""
                    peaks = [peak for peak, inputs in db.execute(
                        f"""SELECT o.peak,o.input_class FROM step_observations o JOIN {whole} w ON w.scope=o.scope
                            WHERE o.kind=? AND o.model=? AND (o.config=? {also}) AND o.fault IS NULL AND o.peak IS NOT NULL
                            ORDER BY o.peak DESC""", (kind, model, key[2], *([still] if also else ())))
                        if _covers(inputs, key[3])]
                    if peaks:
                        rows.append((None, 0, None, None, len(peaks), peaks[0], peaks[1] if len(peaks) > 1 else None))
                found[key] = rows
            return found
    except sqlite3.Error:
        return {}


def typical(home, step, backend):
    """What runs of this kind and model took on this machine: {"warm": s, "first": s, "runs": n, "alike": bool} with middle
    values, or None. `alike` says that the runs had this step's own settings, else runs with other settings count."""
    from statistics import median

    path = gpu_cards.folder(Path(home).absolute()) / "broker.sqlite3"
    if not path.is_file():
        return None
    (kind, model, config, _), = identities([step], backend, home)
    try:
        from contextlib import closing
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
            rows = db.execute("""SELECT warm,seconds,config FROM step_observations
                                 WHERE kind=? AND model=? AND fault IS NULL AND seconds>0""", (kind, model)).fetchall()
    except sqlite3.Error:
        return None
    own = [row for row in rows if row[2] == config]
    rows, alike = own or rows, bool(own)
    if not rows:
        return None
    found = {name: median(times) for name, warm in (("warm", 1), ("first", 0))
             if (times := [seconds for state, seconds, _ in rows if state == warm])}
    return {**found, "runs": len(rows), "alike": alike}


def worker_history(home, keys):
    """{identity: {worker: [need, highest]}} in MiB. From three samples the second highest is the need, as for a step."""
    path = gpu_cards.folder(Path(home).absolute()) / "broker.sqlite3"
    found = {}
    try:
        from contextlib import closing
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
            for key in set(keys):
                peaks = {}
                for worker, mib in db.execute("""SELECT worker,peak FROM worker_peaks
                        WHERE kind=? AND model=? AND config=? AND input_class=? ORDER BY peak DESC""", key):
                    peaks.setdefault(worker, []).append(mib)
                found[key] = {worker: [row[len(row) >= 3], row[0]] for worker, row in peaks.items()}
    except sqlite3.Error:      # no queue yet, or one from before workers were measured
        return {}
    return found


def classes(home):
    """Comparable local run groups with three or more timed runs, for host speed.

    Each row is (kind, model, warm, sorted seconds, gpu). A kind and model count as GPU work when any
    of their runs recorded a VRAM peak; warm ComfyUI runs record none."""
    path = gpu_cards.folder(Path(home).absolute()) / "broker.sqlite3"
    if not path.is_file():
        return []
    try:
        from contextlib import closing
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
            gpu = {(kind, model) for kind, model in db.execute(
                "SELECT DISTINCT kind,model FROM step_observations WHERE peak IS NOT NULL")}
            groups = {}
            for kind, model, config, size, warm, seconds in db.execute(
                    """SELECT kind,model,config,input_class,warm,seconds FROM step_observations
                       WHERE fault IS NULL AND seconds IS NOT NULL"""):
                groups.setdefault((kind, model, config, size, warm), []).append(seconds)
    except sqlite3.Error:
        return []
    return [(kind, model, bool(warm), sorted(values), (kind, model) in gpu)
            for (kind, model, _, _, warm), values in groups.items() if len(values) >= 3]


def summary(rows, warm):
    count, low, high = next(((n, lo, hi) for w, n, lo, hi, *_ in rows if w == warm), (0, None, None))
    # From three samples, use the second highest so one outlier cannot hold a lease back.
    top = sorted((p for *_, n, peak, second in rows if n for p in (peak, second) if p is not None),
                 reverse=True)
    samples = sum(n for *_, n, _, _ in rows)
    return ({"seconds": [low, high], "samples": count} if count >= 3 else {"samples": 0},
            {"peak_mib": (top[1] if samples >= 3 else top[0]) if top else None, "peak_samples": samples})
