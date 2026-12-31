"""Planning ranges in wall seconds, excluding broker wait and downloads."""

import math
import statistics

import film_subject
import paths
import registry
import step_measure
import video

GPU_RANGES = {
    "layerise": (56, 833),      # one Klein fill per hidden area: 11 fills took 112 s of card time on 16 GB
    "segment": (1, 20), "segment/sam2": (10, 60), "layerorder": (5, 90),
    "layeredge/vitmatte_base": (4, 30),
    "cutout": (1, 12), "cutout/pixelmatte": (5, 95),
    "cutout/feynobg": (3, 30),
    "cutout/birefnet_dynamic": (40, 65), "cutout/birefnet_matting": (40, 75), "repaint": (6, 55),
    "maskparts": (5, 90), "upscale": (2, 25), "lookreview": (5, 75),
    # One film on a 16 GB card, loads included. ti2v: 33 frames. vace: 49 frames at 832 x 480. a14b: 33 frames at 832 x 480.
    # vace14 has no measured run, so its range stays wide.
    "video": (45, 90), "video/vace": (55, 130), "video/a14b": (170, 250), "video/vace14": (30, 600),
    "keypoints/sam3d_body": (4, 90),      # an estimate: with SAM 3 for the people, from one to several of them
    "multiview": (25, 240), "mesh": (10, 150),
    "sdxl": (7, 40), "klein": (4, 18), "zimage": (6, 45),
    "qwenedit": (8, 90), "anime": (8, 45),
}
CPU_RANGES = {
    "qacheck": (0.05, 0.35), "finishing_review": (0.15, 2), "upscale": (0.12, 0.7), "cleanup": (0.15, 2),
    "particles": (0.12, 0.55), "flipbook": (0.001, 0.03),
    "basemesh": (400, 1500), "lookreview": (25, 300), "recolour": (0.15, 3), "cutout": (0.1, 4),
}
# Finished runs of whole steps, model loads included, by kind and model as step_measure names them: 5% to 95% of 20 runs
# or more, all of fewer. They replace the shared range of a step without a number of its own where more than 1 run in 20
# passed its upper end, or where the runs lie within a factor of ten. Input sizes differ, so host_speed does not read them.
RUN_RANGES = {
    "cast/qwen-cpu": (44, 250), "charpaint/blender": (9.8, 24), "charpaint/cpu": (7.6, 28),
    "charrig/cpu": (110, 620), "collision/cpu": (2.3, 74), "depth/cpu": (3.8, 17), "depth/da2_small": (5.2, 9.8),
    "dialoguebank/kokoro": (2.4, 15), "dress_stack/cpu": (6, 2300), "greybody/cpu": (190, 2900),
    "guidedvideo/a14b": (100, 350), "guidedvideo/vace": (110, 210), "guidedvideo/wan": (17, 430),
    "interpolate/cpu": (3.6, 420), "keypoints/onnx": (0.64, 5.3), "layeredge/cpu": (2.8, 19),
    "layeredge/pixelmatte": (20, 140), "layerise/cpu": (33, 110),
    "layerwork/cpu-back": (3.4, 4.8), "layerwork/cpu-shadow-cpu": (20.7, 41.8), "layerwork/klein-whole": (28.5, 216),
    "segment/sam3": (13, 290),
    "layerorder/cpu": (0.95, 86), "light_split/cpu": (2.2, 350), "lipsync/cpu": (3.9, 53),
    "litsprite/cpu": (0.79, 59), "loraprep/cpu": (0.55, 120), "machine_read/cpu": (1.8, 6.8),
    "meshprep/blender": (2.7, 190), "music/stable_audio": (4.5, 19), "objectfit/blender": (5.1, 490),
    "objectviews/cpu": (0.44, 1.8), "openends/cpu": (1.4, 6.7), "partsplit/cpu": (13, 120),
    "pixelicon/nyx": (2, 11), "pixelize/cpu": (0.13, 1.3), "refsheet/cpu": (5, 6000), "segment/cpu": (3.1, 150),
    "sfx/stable_audio": (2, 13), "sfx_moss/cuda": (28, 560), "sfx_moss/moss": (43, 210), "soundpick/cpu": (3, 150),
    "splatgen/splatgen": (20, 55), "textblock/florence2": (7.3, 13), "transcriptalign/whisper-cpu": (4.8, 30),
    "turn3d/cpu": (4.5, 210), "undress/cpu": (15, 8500), "videocut/cpu": (1.4, 140), "videoexport/cpu": (2.1, 71),
    "videofill/cpu": (9.2, 29), "videofill/wan": (20, 290), "voice/kokoro": (1.3, 13), "voice/qwen": (28, 250),
    "voicefill/qwen-cuda": (13, 380), "voicefx/cpu": (0.4, 3.9), "wardrobe/cpu": (0.07, 320),
}
# By the way the joints are found (rigging.method). UniRig always reads 65,536 points, so its time does not grow with the
# mesh: 60,000 triangles took 5 s on the card, 20,560 took 20 s. Blender adds 14 to 45 s. The processor needed 170 s with
# 8 threads and up to 1872 s with 2 on a busy machine.
RIG_RANGES = {"template": (1, 60), "unirig-cuda": (20, 100), "unirig-cpu": (165, 1900)}

# One take of ACE-Step on a 24 GB card: a fixed part and a part for each second of music. The low end is a warm take. The
# processor finishes every take beside it. 32 timed jobs of 10 to 90 s gave these numbers and 150 of 151 older ones agree.
ACE_TAKE = {"card": ((2, .06), (5, .2)), "processor": (3, 9)}

# Cold model load added to a fallback range when the weights size is unknown.
COLD_LOAD = (1, 6)
# The local judge verifies roughly 8.9 GB of pinned weights before it queues.
# Allow for a cached read or a cold read from slower model storage.
LOOKREVIEW_VERIFY = (8, 180)
# A measured or declared factor stays inside these bounds.
SPEED_BOUNDS = (0.25, 16)


def gpu_range(kind, engine, default=None):
    """The fallback range of a step on the card: of this kind with this engine, else of the kind, else of the engine."""
    return GPU_RANGES.get(f"{kind}/{engine}") or GPU_RANGES.get(kind) or GPU_RANGES.get(engine, default)


def ace_range(step, speed):
    """What ACE-Step's takes need at once, without loading the model and without the check of sung words."""
    import acestep

    length = step.get("seconds", acestep.DEFAULTS["seconds"])
    return [step.get("batch_size", 1) * ((fixed + each * length) * speed["gpu"] + finish * speed["cpu"])
            for (fixed, each), finish in zip(ACE_TAKE["card"], ACE_TAKE["processor"])]


def host_speed(home, declared=None):
    """How much slower than the fallback ranges this machine runs.

    A declared factor (`host_speed` in ./art config) wins and scales GPU and CPU steps. Without one,
    each local group of three or more timed GPU runs gives a ratio against the range it replaces: a warm
    run against the fast end, a cold run against the slow end plus the cold load. The factor is the
    median of those ratios and scales unmeasured GPU steps only. With no runs, the ranges stand (factor 1)."""
    low, high = SPEED_BOUNDS
    if declared is not None:
        return {"gpu": min(high, max(low, declared)), "cpu": min(high, max(low, declared)), "source": "declared"}
    groups = {}
    for kind, model, warm, seconds, gpu in step_measure.classes(home):
        known = gpu_range(kind, model)
        if gpu and known:
            reference = known[0] if warm else known[1] + COLD_LOAD[1]
            groups.setdefault((kind, model, warm), []).append(statistics.median(seconds) / reference)
    # One vote per kind, model and warmth, so a step measured at many sizes does not outweigh the rest.
    ratios = [statistics.median(values) for values in groups.values()]
    if not ratios:
        return {"gpu": 1.0, "cpu": 1.0, "source": "none", "classes": 0}
    return {"gpu": round(min(high, max(low, statistics.median(ratios))), 3), "cpu": 1.0,
            "source": "measured", "classes": len(ratios)}


def own_tries(step):
    """How often a step may draw in all because it checks its own result. Measured runs may all have passed at once."""
    kind = step["kind"]
    if kind == "mesh":
        import spatial
        return spatial.PLATE_TRIES
    if kind == "multiview":
        import multiview
        return step.get("tries", multiview.DEFAULTS["tries"])
    if kind == "pose" and step.get("batch_size", 1) == 1:
        import contract
        import pose_check
        return pose_check.TRIES if contract.generates_skeleton(step) else 1
    if kind == "tile" and step.get("redraw"):
        import tile_redraw
        return tile_redraw.TRIES
    if step.get("hand_repair") and step["hand_repair"] is not False:
        import hand_repair
        raw = step["hand_repair"] if isinstance(step["hand_repair"], dict) else {}
        if isinstance(raw.get("seeds"), list) and raw["seeds"]:
            return len(raw["seeds"])
        return int(hand_repair.options(step)["tries"])
    return 1


def still_fill_range(step, backend, home):
    """The still and its video fallback draw in sequence, with separate timing evidence."""
    from capabilities.videofill.plan import repaint_step

    photo, movie = estimate([repaint_step(step), {**step, "engine": "vace"}], backend, home=home)["steps"]
    tries = 1 + registry.normalize(step)["retries"]
    movie_low, movie_high = movie["seconds"]
    # Measured video-fill steps already include any retries they happened to take.
    movie_high = max(movie_high, tries * movie_low) if movie["samples"] else tries * movie_high
    return {"id": step.get("id", step["kind"]), "seconds": [photo["seconds"][0], round(photo["seconds"][1] + movie_high, 3)],
            "components": {"klein": photo["seconds"], "vace_if_needed": [movie_low, round(movie_high, 3)]},
            "samples": min(photo["samples"], movie["samples"]), "peak_mib": None, "peak_samples": 0,
            "warm": False, "evidence": "separate still and video ranges"}


def removal_range(step, backend, home, *, speed, single_low, single_high, load, warm, resolve=None):
    """Budget the drafts of every ask (four with the built sentence, two with the caller's own) and any outline search."""
    import remove_shared
    from removal_drafts import SECONDS

    asked = remove_shared.asks(step)
    each = [(2 if "prompt" in ask else 4, *SECONDS.get(ask["edit_model"], (single_low, single_high))) for ask in asked]
    drafts = sum(count for count, _, _ in each)
    low = sum(count * lo for count, lo, _ in each) + load[0]
    high = sum(count * hi for count, _, hi in each) + load[1]
    extra = {"drafts": drafts}
    if not step.get("remove_target"):
        seg_lo, seg_hi = gpu_range("segment", "sam3", (3, 120))
        low += seg_lo * speed["gpu"]
        high += seg_hi * speed["gpu"]
        extra["includes_target_segment"] = True
    return low, high, extra


def _auto_candidates(step):
    """Concrete ways an `engine="auto"` step may take at run time, or () when the step does not choose automatically."""
    kind = step["kind"]
    opts = registry.PLUGINS.get(kind, {}).get("options", {})
    default_engine = opts.get("engine", {}).get("default")
    asked = step.get("engine", default_engine)
    if asked != "auto" or registry.hook(kind, "seconds"):
        return ()
    if kind == "keypoints":
        return ()                   # its auto always takes the default engine and only names another one
    if kind == "layeredge":
        if step.get("plate"):
            return (dict(step, engine="plate_cpu"),)
        return (dict(step, engine="outline_cpu"), dict(step, engine="vitmatte_base"))
    if kind == "layerfill":
        from layer_steps import fill_replay
        if fill_replay(step):
            return ()  # Resume admission already accounts for the producer's possible models.
        return (dict(step, engine="cpu"), dict(step, engine="shared"))
    if kind == "videofill":
        if step.get("reuse_background") and "mask_input" in step and not any(step.get("pad") or ()):
            return (dict(step, engine="cpu"), dict(step, engine="vace"))
        return (dict(step, engine="vace"),)
    if kind == "light_split":
        if "layerset" in step:
            return (dict(step, engine="cpu"),)
        inp = step.get("input")
        if isinstance(inp, str) and not inp.startswith(("@", "$")) and (paths.code_root / inp).is_file():
            return ()
        return (dict(step, engine="cpu"), dict(step, engine="marigold"))
    import ways

    seen = []
    for row in ways.table(kind) or ():
        eng = (row.get("set") or {}).get("engine")
        if eng and eng != "auto" and eng not in seen:
            seen.append(eng)
    if not seen:
        seen = [eng for eng in opts.get("engine", {}).get("enum") or () if eng != "auto"]
    return tuple(dict(step, engine=eng) for eng in seen)


def _auto_range(step, candidates, backend, home, *, device=None, resolve=None):
    """Span from the cheapest candidate way to the dearest candidate way."""
    by_way = {}
    lows, highs, samples = [], [], []
    for cand in candidates:
        row = estimate([cand], backend, device=device, home=home, resolve=resolve, _expand_auto=False)["steps"][0]
        by_way[cand["engine"]] = row["seconds"]
        lows.append(row["seconds"][0])
        highs.append(row["seconds"][1])
        samples.append(row["samples"])
    return {
        "id": step.get("id", step["kind"]),
        "seconds": [round(min(lows), 3), round(max(highs), 3)],
        "ways": by_way,
        "samples": min(samples) if samples else 0,
        "peak_mib": None,
        "peak_samples": 0,
        "warm": False,
        "evidence": "auto range (cheapest to dearest way)",
    }


def estimate(steps, backend, *, costs=(), device=None, home=None, live_residency=None, resolve=None, _expand_auto=True):
    import acestep
    import art_config
    import picture_gate

    home = home or paths.resolve_runtime_home()
    speed = host_speed(home, _declared_speed(home))
    keys = list(step_measure.identities(steps, backend, home))
    peak_map = dict(zip(keys, step_measure.peak_keys(steps, backend, home)))
    history = step_measure.history(home, keys, peak_keys=peak_map)
    workers = step_measure.worker_history(home, keys)
    rows = []
    loaded = None
    resident = set()
    if live_residency and any(warm and count >= 3 for rows in history.values()
                              for warm, count, *_ in rows):
        resident = set((live_residency() or {}).get("models", ()))
    for step, identity in zip(steps, keys):
        kind = step["kind"]
        key = step.get("id")
        if kind == "videofill" and step.get("engine") == "still":
            rows.append(still_fill_range(step, backend, home))
            # The last model to use the card depends on the result of the still checks.
            resident.clear()
            loaded = None
            continue
        if _expand_auto and (candidates := _auto_candidates(step)):
            rows.append(_auto_range(step, candidates, backend, home, device=device, resolve=resolve))
            resident.clear()
            loaded = None
            continue
        if mode := step.get("vision_mode"):
            from visual_review import estimate as vision_estimate

            vision = vision_estimate(mode, home)
            count = len(step["takes"])
            rows.append({"id": key or kind, **vision,
                         "seconds": [round(count * seconds, 3) for seconds in vision["seconds"]],
                         "peak_mib": None, "peak_samples": 0, "warm": False})
            continue
        group = backend(step)
        gpu = group.startswith("comfy/") or group in (
            "cuda", "mvadapter", "qwen-cuda", "acestep-edit", "sam3")
        cost = next((r for r, _ in costs or () if r["id"] == key), {})
        if cost.get("method") == "cpu":
            gpu = False
        engine = step.get("engine") or group.removeprefix("comfy/")
        if kind == "cutout":
            from cutout import resolve_engine
            engine = resolve_engine(step)
            gpu = engine not in ("alpha", "flat") and step.get("device") != "cpu"
        if kind == "layeredge":
            import layer_matte
            engine = step.get("engine", layer_matte.DEFAULT_ENGINE)
            gpu = engine not in (*layer_matte.CPU_ENGINES, "auto")
        if kind == "segment":
            from segment import DEFAULT_ENGINE

            engine = step.get("engine", DEFAULT_ENGINE)
        if kind == "vid2sheet" and step.get("alpha") == "matte":
            gpu = True
        residency = identity[1:3] if gpu and group.startswith("comfy/") else None
        warm = residency is not None and (residency == loaded or (
            engine in resident and not {"variant", "offload", "weight_dtype"} & step.keys()))
        if gpu:
            resident.clear()
            loaded = residency
        timing, peak = step_measure.summary(history.get(identity, ()), warm)
        load = (0, 0)
        verification = (0, 0)
        scale = None
        whole = None
        if timing["samples"]:
            low, high = timing["seconds"]
            evidence = "local runs"
        else:
            evidence = "unmeasured"
            scale = speed["gpu" if gpu else "cpu"]
            if declared := registry.hook(kind, "seconds"):       # the declared range for the whole step, loads included
                low, high = declared(step)
                scale = None
            elif cost.get("seconds") is not None:
                value = cost["seconds"] * scale
                low, high = value * 0.8, value * 1.3
            elif kind in ("audio", "music") and acestep.is_ace(step) and acestep.edit_mode(step) == "generate":
                low, high = ace_range(step, speed)
            elif whole := (RUN_RANGES.get(f"{kind}/{identity[1]}")
                           or (RUN_RANGES.get(f"{kind}/{group.removeprefix('comfy/')}") if group.startswith("comfy/") else None)
                           or (RUN_RANGES.get(f"{kind}/cpu") if not gpu else None)):
                repetitions = scale * (step.get("batch_size", 1) if gpu else 1)
                low, high = whole[0] * repetitions, whole[1] * repetitions
            elif kind == "vid2sheet" and step.get("alpha") == "matte":
                import vid2sheet

                frames = step.get("max_frames", vid2sheet.DEFAULT_MAX_FRAMES)
                if "end" in step:
                    span = (step["end"] - step.get("start", 0)) * step.get("fps", 24)
                    frames = min(frames, max(1, math.ceil(span)))
                low, high = 1.15, 6 + 0.8 * frames
                low, high = low * scale, high * scale
            elif gpu:
                low, high = gpu_range(kind, engine) or gpu_range("cutout", engine) or (
                    gpu_range(kind, group.removeprefix("comfy/")) if group.startswith("comfy/") else None) or (3, 180)
                repetitions = step.get("batch_size", 1) * scale
                low, high = low * repetitions, high * repetitions
            else:
                task = "cleanup" if "cleanup" in step else kind
                if step.get("finishing_check"):
                    task = "finishing_review"
                low, high = RIG_RANGES[identity[1]] if kind == "rig" else CPU_RANGES.get(task, (1, 180) if group == "blender" else (0.1, 45))
                low, high = low * scale, high * scale
            if more := registry.hook(kind, "extra_loads"):        # each may be skipped, so only the upper end grows
                high += more(step) * GPU_RANGES["segment"][1] * speed["gpu"]
            if not warm and not declared and not whole:
                weight = cost.get("weights_mib") or 4096
                if gpu:
                    load = (COLD_LOAD[0], max(4, round(weight / 650)))
                elif kind == "lookreview":
                    load = (2, 20)
            if kind == "lookreview":
                from capabilities.lookreview import plan

                pixels = plan.planning_pixels(step, home)
                refs = step.get("references") or [step["reference"]]
                # The shortlist is selected at runtime. Budget the largest possible references.
                selected = sorted((pixels[name] for name in refs), reverse=True)[:step.get("shortlist", 1)]
                baseline = 2 * plan.baseline_pixels()
                extra = sum(max(0, ref + pixels[take] - baseline)
                            for take in step["takes"] for ref in selected)
                pairs = len(step["takes"]) * len(selected)
                low *= pairs
                high = high * pairs + extra / 32**2 / plan.prefill_rate("cuda" if gpu else "cpu", home)
                if not plan.verification_cached(step, home):
                    verification = LOOKREVIEW_VERIFY
        if kind in ("audio", "music"):
            import song_words
            import sound

            # Every take of a song is listened to. Measured runs hold that, but may all have been lucky.
            sung = acestep.is_ace(step) and acestep.edit_mode(step) == "generate" and bool(song_words.asked(step))
            if not timing["samples"] and sung:
                sung = step.get("batch_size", 1) * step.get("seconds", acestep.DEFAULTS["seconds"]) * speed["cpu"]
                low, high = (seconds + sung * check for seconds, check in zip((low, high), song_words.SECONDS))
            if (takes := sound.key_takes(step)) > 1:
                high = max(high, takes * low) if timing["samples"] else takes * high
        if kind == "video":
            # Only a film whose subject falls apart is drawn again. Measured runs hold the check and maybe a second film.
            films = 1 + step.get("retries", video.DEFAULTS["retries"])
            high = max(high, films * low) if timing["samples"] else films * (high + film_subject.SECONDS)
        finishing = None
        removal_meta = {}
        if kind == "edit":
            import remove_shared
            if remove_shared.draws(step) and not timing["samples"]:
                low, high, removal_meta = removal_range(
                    step, backend, home, speed=speed,
                    single_low=low, single_high=high, load=load, warm=warm, resolve=resolve,
                )
                load = (0, 0)
        if kind == "mesh" and step.get("resolution") == 1024:
            # Measured CPU work per decode: up to 133 s on a quiet machine, 7 minutes with busy cores.
            # Recorded whole-step times include it.
            finishing = [15, 480]
            if not timing["samples"]:
                low += finishing[0] * step.get("batch_size", 1)
                high += finishing[1] * step.get("batch_size", 1)
        if kind == "repaint":
            import repaint
            if (inst_count := repaint.planned_instance_count(step)) > 1:
                low *= inst_count
                high *= inst_count
        if (draws := own_tries(step)) > 1:
            high = max(high, draws * low) if timing["samples"] else draws * high
            if kind == "pose" and picture_gate.asked(art_config.load(home)):      # a hint on the kept figure
                high += picture_gate.seconds(home)[1]
        if not timing["samples"]:
            sparse_high = next((hi for w, count, _, hi, *_ in history.get(identity, ())
                                if w == warm and count and hi is not None), 0)
            high = max(high, sparse_high)
        rows.append({"id": key or kind,
                     "seconds": [round(low + load[0] + verification[0], 3),
                                 round(high + load[1] + verification[1], 3)],
                     "samples": timing["samples"], **peak, "warm": warm, "evidence": evidence,
                     **({"worker_peaks_mib": {name: need for name, (need, _) in known.items()}}
                        if (known := workers.get(identity)) else {}),
                     **({"finishing_seconds": finishing} if finishing else {}),
                     **removal_meta,
                     **({"model_verification_seconds": list(verification)} if any(verification) else {}),
                     **({"fallback_scale": scale} if scale not in (None, 1) else {})})
    startup = [0, 25] if not live_residency and any(backend(step).startswith("comfy/") for step in steps) else [0, 0]
    total = [round(sum(r["seconds"][i] for r in rows) + startup[i], 2) for i in range(2)]
    overhead = [0.25, 1.6]
    expected = round(sum(total) / 2 + 0.55, 2)
    total = [round(seconds + overhead[i], 2) for i, seconds in enumerate(total)]
    unmeasured = [r["id"] for r in rows if not r["samples"]]
    reference = bool(unmeasured) and speed["source"] == "none"
    basis = ("Includes unscaled reference figures. Local measurements are unavailable for the "
             "listed steps and no host speed factor is available." if reference else "Local estimate")
    return {"seconds": total, "estimated_seconds": expected, "estimate_basis": basis,
            **({"unmeasured": unmeasured} if unmeasured else {}),
            "cold_start_seconds": startup, "steps": rows, "host_speed": speed,
            "runtime_overhead_seconds": overhead,
            "device": (device or {}).get("name"),
            "excludes": "queue and lock wait, downloads and caller review"}


def _declared_speed(home):
    import art_config

    try:
        return art_config.load(home).get("host_speed")
    except ValueError:
        return None
