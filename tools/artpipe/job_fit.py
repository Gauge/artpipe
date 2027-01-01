"""Per-step resource declarations and host verdicts."""
import contextlib
import math
import os

import edit_memory
import gpu_admission
from gpu_admission import MEASURED_MARGIN_MIB

import model_profiles
import model_records
import registry
import removal_drafts
import steer

# Steps whose runner makes ComfyUI drop its cached models when it is idle:
# ComfyUI's own steps evict them, and these local GPU workers ask it to.
RECLAIMS_COMFY_CACHE = ("cutout", "segment", "lookreview", "rig", "videodepth")
# Their GPU workers wait for their whole need. Workers of other kinds start short after a while.
WAITS_FOR_NEED = ("cutout", "segment", "partsplit", "layerise", "layerfind", "maskparts", "lookreview", "sfx_moss", "voice",
                  "meshdetail")


def reachable(host):
    """The most MiB that can come free on the probed card while ComfyUI stays up, or None."""
    device = (host.get("device_resolution") or {}).get("device") or {}
    sample = gpu_admission.physical_sample() if device.get("vram_mib") else None
    if not sample or abs(sample["total_vram_mib"] - device["vram_mib"]) > .05 * sample["total_vram_mib"]:
        return None  # not the card these facts describe
    return gpu_admission.reachable(sample)


def _parents(pid):
    """The process and those that started it, on Linux."""
    while pid > 1:
        yield pid
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as file:
                pid = int(file.read().rpartition(")")[2].split()[1])
        except (OSError, ValueError, IndexError):
            return


def _of_the_tool(pid):
    """A program of Artpipe that holds memory between jobs, such as a warm worker or the sandbox server."""
    from pathlib import Path

    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return False
    return any("/tools/artpipe/" in arg or arg.endswith("/comfyui/main.py") for arg in args)


def after_jobs(home):
    """For a taken card: the MiB that are free once the jobs at work and ComfyUI let go, for a graph (`vram`) and for a
    worker of its own, and the programs outside the queue as (MiB, PID), the largest first. None when the driver does
    not say who holds what."""
    import broker
    import comfy_memory
    import render_lock
    from pathlib import Path

    rows, sample = gpu_admission.processes(), gpu_admission.physical_sample()
    if rows is None or not sample:
        return None
    ours = broker.at_work(home)
    if pid := (render_lock.holder(Path(home) / "data/artpipe/render.lock") or {}).get("pid"):
        ours.add(pid)
    result = {"vram": sample["free_vram_mib"], "worker": sample["free_vram_mib"], "outside": []}
    for pid, mib, server in rows:
        if server or ours.intersection(_parents(pid)) or _of_the_tool(pid):
            result["vram"] += mib
            result["worker"] += max(0, mib - comfy_memory.COMFY_RESIDUE_MIB) if server else mib
        else:
            result["outside"].append((mib, pid))
    result["outside"].sort(reverse=True)
    return result


def _outside(rows):
    from gpu_wait import program_name
    from pathlib import Path

    def name(pid):
        with contextlib.suppress(OSError):
            return program_name(pid, Path(f"/proc/{pid}/comm").read_text().strip())[0] + " "
        return ""
    return ", ".join(f"{name(pid)}PID {pid} uses {mib} MiB" for mib, pid in rows[:3])


def mesh_finishing_mib(step):
    # Separate from the model pass. Includes headroom for the repair grid
    # and the small-decode importer (up to 96 MiB of packed geometry).
    high = step.get("resolution", 512) == 1024
    if step.get("allow_open") and not step.get("remesh"):
        # Full import and weld peaked at 13.27 GiB (512) and about 45 GiB (1024).
        return 53248 if high else 16384
    return 8192 if high else 5120


def pixelmatte_need(step, host):
    """What to say before the run when a step names pixelmatte and its weights do not fit in main memory, else None."""
    if step.get({"cutout": "engine", "layeredge": "engine", "layerise": "matte"}.get(step["kind"])) != "pixelmatte":
        return None
    import layer_matte

    need, ram, free = layer_matte.PIXELMATTE_RAM_MIB, host.get("ram_mib"), host.get("ram_available_mib")
    text = f"pixelmatte needs {need // 1024} GiB ({need} MiB) of "
    if ram is not None and ram < need:
        return text + f"main RAM; only {ram} MiB installed"
    if free is None:
        return text + "free main RAM; free RAM is unknown"
    return text + f"free main RAM; only {free} MiB is free" if free < need else None


def search_job(step):
    """The SAM 3 search of a step as its lease will name it, or None when the names are not known before the run."""
    kind = step["kind"]
    if kind == "segment":
        import segment

        if (step.get("engine") or segment.DEFAULT_ENGINE) != "sam3" or step.get("device") == "cpu":
            return None
        entry = {"image": step.get("input"), "parts": step.get("parts"), "vocabulary": step.get("vocabulary")}
        return segment._search_job("sam3", [entry], 0, find_unnamed=bool(step.get("unnamed")), instances=bool(step.get("instances")))
    if kind in ("layerfind", "layerise"):
        if kind == "layerfind" and step.get("engine") == "ming":
            return None
        import layer_discover
        import segment

        elements = step.get("elements")
        parts, _ = layer_discover.vocabulary(step.get("profile", "coarse"), elements if isinstance(elements, list) else None,
                                             step.get("shadows", "layer") != "none")
        return segment._search_job("sam3", [{"image": step.get("input"), "parts": parts}], 0, instances=bool(step.get("instances")))
    return None


def ram_refusal(step, installed):
    """Why the measured main memory of a step is more than this machine has, with a smaller way where there is one, or None."""
    import lease_ram

    try:
        job = search_job(step)
    except (KeyError, TypeError, ValueError):       # the planner explains a wrong step
        return None
    return lease_ram.impossible(job, installed) if job else None


def declarations(step, backend, *, device_vram_mib=None):
    if isinstance(step, registry.CPUFill):
        return "cpu", 0, registry.PLUGINS.get(step["kind"], {}).get("resources", {}).get("ram_mib")
    kind = step["kind"]
    plugin = registry.PLUGINS.get(kind, {})
    resource = plugin.get("resources", {})
    engines = plugin.get("engines", {})
    vram, ram = resource.get("vram_mib"), resource.get("ram_mib")
    if kind == "mesh" and step.get("loading") == "lean":
        from capabilities.mesh import run as mesh_runner

        return backend, mesh_runner.VRAM_MIB, mesh_runner.RAM_MIB
    if kind == "mesh":
        ram = max(ram or 0, mesh_finishing_mib(step))
    pick = registry.hook(kind, "chosen")
    engine = pick(step) if pick else step.get("engine")
    chosen = engines.get(engine) if isinstance(engine, str) else None
    if chosen and "vram_mib" in chosen:
        vram = chosen["vram_mib"]
    if need := registry.hook(kind, "vram_mib"):
        vram = need(step)
    if need_ram_hook := registry.hook(kind, "ram_mib"):
        ram = need_ram_hook(step)
    if kind in ("layerwork", "layerfill") and device_vram_mib and (drawn := removal_drafts.of_step(step)):
        vram = removal_drafts.vram_mib(drawn, device_vram_mib) or vram
    if kind == "layerfind" and engine == "ming" and vram and device_vram_mib:
        from layer_splitter import card_plan

        tier = card_plan(device_vram_mib / 1024)
        vram, ram = tier["vram_mib"], tier["ram_mib"]
    if kind == "segment":
        import segment
        engine = engine or segment.DEFAULT_ENGINE
        vram = 0 if backend == "cpu" or step.get("device") == "cpu" else segment.ENGINE_CAPABILITIES[engine]["vram_mib"]
        if engine == "sam3":
            ram = segment.SAM3_RAM_MIB
    elif kind == "edit" and backend == "sam3":
        import segment
        engine = "sam3"
        vram = segment.ENGINE_CAPABILITIES["sam3"]["vram_mib"]
        ram = segment.SAM3_RAM_MIB
    elif kind == "edit" and backend == "cpu":
        return "cpu", 0, None
    elif kind == "edit" and (step.get("edit_model") or step.get("drafts") or step.get("redraw")):
        import layer_steps
        import remove_shared

        drawn = remove_shared.models(step)
        known = [remove_shared.removal_drafts.vram_mib([name], device_vram_mib) or measured_need(layer_steps.shared_fill_spec(name)["profile"] or name)[0]
                 for name in drawn]
        engine, vram = " + ".join(drawn), max((value for value in known if value), default=None)
    elif kind == "diorama":
        import diorama

        if models := list(diorama.models(step)):
            # A full SDXL inpaint diorama peaked at 9,410 MiB in local runs.
            # Other passes execute in succession and use their own model budgets.
            estimates = [measured_need(model)[0] for model in models]
            if diorama.paints(step) and models[-1] == "sdxl":
                estimates.append(10240)
            vram = max((value for value in estimates if value is not None), default=None)
    elif kind == "cutout":
        import cutout
        import cutout_opinion
        import cutout_places
        import lease_ram
        from capabilities.cutout.plan import backdrop_draws, backdrop_refines
        from layer_matte import VITMATTE_VRAM_MIB

        engine = cutout.resolve_engine(step)
        vram = cutout.vram_need(engine, step.get("first_matte"))
        if opinion := cutout_opinion.engine_for(step, engine):
            vram = max(vram, cutout.vram_need(opinion))
            ram = max(ram or 0, lease_ram.helper_mib({"model": f"cutout:{opinion}", "transient": True})
                      or engines[opinion].get("ram_mib", 0))
        find_places, repair_places = cutout_places.uses_models(step)
        find_places = find_places or engine == "named"
        if find_places:
            from segment import SAM3_RAM_MIB, SAM3_VRAM_MIB

            vram = max(vram, SAM3_VRAM_MIB)
            ram = max(ram or 0, SAM3_RAM_MIB)
        if backdrop_draws(step):
            ram = max(ram or 0, 12288)
        elif engine == "backdrop":
            vram = VITMATTE_VRAM_MIB if backdrop_refines(step) else 0
        if repair_places:
            vram = max(vram, VITMATTE_VRAM_MIB)
        if step.get("device") == "cpu" and not backdrop_draws(step):
            vram = 0
        hint = {}
        if engine == "pixelmatte" and not step.get("trimap"):
            hint["first_matte"] = step.get("first_matte") or cutout.FIRST_MATTES[0]
        helper = lease_ram.helper_mib({"model": f"cutout:{engine}", "transient": True, "ram_hint": hint})
        ram = max(ram or 0, helper or 0, engines[engine].get("ram_mib", 0)) or None
    elif kind == "layeredge":
        if engine == "pixelmatte":
            import layer_matte
            ram = max(ram or 0, layer_matte.PIXELMATTE_RAM_MIB)
    elif kind == "layerise":
        from capabilities.layerise.plan import _lift_pair, _shadow_only

        if not (_shadow_only(step) or _lift_pair(step)):
            from capabilities.layeredge import plan as edge
            import layer_steps
            from segment import SAM3_RAM_MIB, SAM3_VRAM_MIB

            matte = {"engine": step.get("matte", "feynobg")}
            fill = engines.get((step.get("recipe") or {}).get("engine") or layer_steps.named_engine(step, "fill"), {})
            vram = max(SAM3_VRAM_MIB, edge.vram_mib(matte) or 0, fill.get("vram_mib") or 0)
            ram = layerise_process_mib(step.get("input")) + max(SAM3_RAM_MIB, edge.ram_mib(matte), fill.get("ram_mib") or 0)
    elif kind == "maskparts":
        if not backend.startswith("comfy/"):
            vram, ram = 0, None
    elif kind == "lookreview" and step.get("device") == "cuda":
        from capabilities.lookreview import plan

        pixels = plan.planning_pixels(step)
        refs = step.get("references") or [step["reference"]]
        vram = plan.cuda_need(plan.pair_pixels(max(pixels[name] for name in refs),
                                              max(pixels[name] for name in step["takes"])))
    elif kind == "copyreview" and step.get("device") == "cuda":
        vram = engines["shortlist"]["cuda_mib_est"] if step.get("shortlist") else 0
    elif kind == "rig":
        import rigging
        vram = rigging.CARD_MIB if rigging.method(step) == "unirig-cuda" else 0
    elif kind in ("voice", "dialoguebank") and engine == "qwen":
        vram = engines["qwen"]["vram_mib"] if backend != "qwen-cpu" and step.get("device") != "cpu" else 0
        ram = engines["qwen"]["ram_mib"]
    elif model_profiles.fixed_audio_engine(step):
        import acestep
        engine = "acestep_xl"               # it has no model profile, so its measured peaks stand here
        vram, ram = (acestep.ENGINE_CHOICES[engine][key] for key in ("vram_mib", "ram_mib"))
    elif kind == "sfx_moss":
        vram = engines["moss"]["vram_mib_est"] if backend != "cpu" else 0
    elif kind == "multiview":
        vram = math.ceil(9500 + len(step.get("angles", (0, 90, 180, 270))) *
                         (step.get("resolution", 768) / 768) ** 2 * 700)
    elif kind in ("depth", "litsprite"):
        import depth_map
        import litsprite
        if litsprite.engine(step) == "da2_small" if kind == "litsprite" else depth_map.small(step):
            import layer_depth
            import lease_ram
            engine = "da2_small"
            vram = layer_depth.VRAM_MIB
            ram = lease_ram.helper_mib({"model": "depth-anything-v2-small", "transient": True}) or layer_depth.VRAM_MIB
    if step.get("device") == "cpu" and kind == "segment":
        vram = 0
    return engine or kind, vram, ram


CACHE_UNSEEN = "; if idle ComfyUI holds it, the run reclaims it automatically; check with ./art doctor --job"


def reclaims(steps, backend):
    """True when a step could use memory an idle ComfyUI gives back."""
    return any(backend(step).startswith("comfy/") or
               (step["kind"] in RECLAIMS_COMFY_CACHE and declarations(step, backend(step))[1]) for step in steps)


def plugin_options(kind):
    return registry.PLUGINS.get(kind, {}).get("options", {})


def own_worker(kind, group):
    """True when the step loads its model in a process of its own, which cannot keep parts of it in system memory."""
    return kind in RECLAIMS_COMFY_CACHE or not group.startswith("comfy/")


def setting(option):
    """The exact field and value that choose a listed option."""
    if "method" in option:
        return f"offload={option['method']}"
    return next(f"{key}={option[key]}" for key in ("variant", "engine", "device") if key in option)


def measured_need(model):
    """The reference VRAM measurement from the model record, or None."""
    row = model_records.vram_baselines().get(model)
    if not row or row.get("method") != "measured":
        return None, None
    on = row.get("measured_on") or {}
    where = " ".join(str(x) for x in (f"{on['vram_gib']} GiB" if on.get("vram_gib") else None,
                                       on.get("vendor"), on.get("type")) if x)
    return row["value"], f"measured on a {where} GPU" if where else "measured"


def drawn_by(step, group):
    """The model record behind a ComfyUI step that names no profile."""
    if isinstance(step, registry.FillResume):
        return registry.hook("layerfill", "chosen")(step)
    if drawn := removal_drafts.of_step(step):       # the largest of them, which has rows of its own or none
        return next((name for name in drawn if name != removal_drafts.DEFAULT), "klein")
    if step["kind"] in ("video", "guidedvideo"):
        return step.get("engine", "ti2v")
    if group == "comfy/acestep":
        return model_profiles.resolved_audio_engine(step)
    engine = step.get("engine")
    return engine if engine in model_records.shipped() else group.removeprefix("comfy/")


def worker_on_cpu(step, group, host):
    """Mirror local workers that run on the processor when no card is available to them."""
    kind = step["kind"]
    if group.startswith("comfy/") or step.get("device") not in (None, "auto", "cpu"):
        return False
    if group == "acestep-edit":
        resolution = host.get("device_resolution") or {}
        return step.get("device") == "cpu" or resolution.get("mode") == "configured_cpu" or (
            not host.get("hardware_probe") and resolution.get("ok", True) and not resolution.get("device")
            and not host.get("devices"))
    if kind == "textblock":
        return step.get("device", "cpu") == "cpu" and group == "cpu"
    if step.get("device") == "cpu":
        return kind in ("cutout", "segment", "textmotion", "voicefill", "sfx_moss", "voice", "dialoguebank", "videodepth")
    if kind not in ("light_split", "segment", "partsplit", "layerorder", "layerfind", "layeredge", "layershadow",
                    "layerwork", "layerise", "relight", "cutout", "videodepth", "depth", "litsprite"):
        return False
    if kind == "layerise":
        from capabilities.layerise.plan import _lift_pair

        if _lift_pair(step) and group == "cuda":
            return False
    # worker_card honours an explicit hide even when the system probe still sees physical cards.
    if kind != "cutout" and os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1"):
        return True
    resolution = host.get("device_resolution") or {}
    return resolution.get("mode") == "configured_cpu" or (
        not host.get("hardware_probe") and resolution.get("ok", True) and not resolution.get("device")
        and not any(d.get("type") != "cpu" for d in host.get("devices", ())))


def needs_card(step, host=None):
    """A backend name may identify a program (e.g. Blender), not a GPU requirement."""
    group = steer.backend(step)
    if host is not None and worker_on_cpu(step, group, host):
        return False
    return (group.startswith("comfy/") or group in ("cuda", "sam3", "mvadapter", "qwen-cuda", "qwen-auto", "acestep-edit")
            or str(step.get("device", "")).startswith("cuda") or bool(declarations(step, group)[1]))


def _optional_card(step, group, device):
    """Workers that take a lease even though their block declares no VRAM."""
    kind = step["kind"]
    if kind == "dircheck":
        selected = step.get("identity_device", "auto")
        return step.get("identity_check") and (selected == "cuda" or
                selected == "auto" and device.get("type") == "cuda")
    if not str(step.get("device", "")).startswith("cuda"):
        return False
    if kind == "audioqa":
        return any(step.get(k) for k in ("prompt", "text", "transcribe"))
    return kind in ("cast", "soundpick") or kind == "transcriptalign" and group.startswith("whisper-")


def layerise_process_mib(path=None):
    """Main RAM (MiB) the layerise process itself holds, beside its calls. Highest seen: 1275 at 864x1536 and 1230 at 1216x832 in
    real runs, 5941 at 4096x3277 with checks and exports. An unknown size counts as that large one."""
    from pathlib import Path

    pixels = 4096 * 3277
    try:
        size = steer.contract._image_header(Path(path))       # a PNG tells its size without PIL, which planning may lack
        if size is None:
            from PIL import Image

            with Image.open(path) as im:
                size = im.size
        pixels = size[0] * size[1]
    except Exception:  # noqa: BLE001  what cannot be read, or not without PIL, counts as large
        pass
    return math.ceil(900 + 420 * pixels / 1e6)


# Settings that load further weight files beside the model's own. Only the finished graph names them.
MORE_FILES = {"loras", "lora", "control", "controlnet", "guides", "adapter_pin", "upscale"}


def ram_known(steps, backend, home, locks, host):
    """{step ID: (MiB, in words where from)}: what the same weights took more than once on this machine, for the steps that draw with one
    model in ComfyUI. It only raises. Readings of exactly the same graph may lower it: that graph is only there in the run."""
    import sqlite3
    from pathlib import Path

    import broker
    import gpu_cards
    import lease_ram
    import residency

    known, total = {}, ((host.get("device_resolution") or {}).get("device") or {}).get("vram_mib")
    with broker.ram_readings(home, gpu_cards.folder(Path(home)) / "broker.sqlite3") as queues:
        for step in steps if queues else ():
            selected = model_profiles.selected([step])
            if len(selected) != 1 or step.keys() & MORE_FILES or not backend(step).startswith("comfy/"):
                continue
            job = {"weights": residency.weights(*selected.values(), locks), "shape": step, "device_capacity": {"total_vram_mib": total}}
            with contextlib.suppress(sqlite3.Error):
                known[step.get("id", step["kind"])] = lease_ram.higher(queues, job, None)
    return known


def _ram_basis(step, engine, delta, known):
    import lease_ram

    if known:
        return known
    if delta or step["kind"] == "segment" and engine == "sam3":
        return lease_ram.MEASURED
    if step["kind"] == "cutout":
        hint = lease_ram.ram_hint([step.get("input")] if isinstance(step.get("input"), str) else ())
        return lease_ram.helper_basis({"model": f"cutout:{engine}", "ram_hint": hint})
    return lease_ram.ESTIMATED


def _graph_ram_delta(step, group, total):
    """Largest observed increase in system RAM (MiB), never a one-card minimum."""
    kind = step["kind"]
    # Keep at least the high-water mark for sharing.
    if kind == "layerise":
        return 18937 if group.startswith("comfy/") else None
    if kind in ("mesh", "videofill", "videoupscale", "retexture"):
        return {"mesh": 19035, "videofill": 17189, "videoupscale": 4806,
                "retexture": 11441}[kind]
    if not total or step.get("batch_size", 1) != 1 or step.keys() & {"offload", "variant", "model", "weight_dtype"}:
        return None
    if (kind == "repaint" or kind in model_profiles.REPAIR and model_profiles.repair_mode(step) != "img2img") and "zimage" in (step.get("engine"), model_profiles.model_id(step)) and not step.get("outline_only"):
        return 19762    # its control file of 6.4 GB comes on top of the model's own; highest of six cold starts, on 16 and 24 GiB
    gib = round(total / 1024)
    if kind in ("audio", "music") and group == "comfy/acestep" and gib >= 8:
        import acestep
        import sound
        if acestep.edit_mode(step) != "generate":
            return None
        engine = model_profiles.resolved_audio_engine(step)
        seconds, _, _ = sound.graph_length(step)
        if engine == "acestep_base" and seconds <= (52 if gib >= 16 else 32.4):
            return 11028
        if engine in ("acestep", "acestep_turbo") and seconds <= 32.4:
            return 10052
    if kind == "refset" and gib >= 16 and step.get("style") and not any(
            step.get(k) for k in ("spec", "style_file", "brief", "front_settings", "turnaround_sheet")):
        from capabilities.refset.plan import _context
        import refset
        spec, style, images = _context(step)
        if images and all(refset.size_of(image, spec) == (832, 1216) for image in images):
            if style["engine"] == "qwenedit":
                return 29835
            if style["engine"] == "klein" and total >= 24047:  # reported capacity of the measured 24 GiB card
                return 11283
    return None


def rows(steps, host, selections, backend, *, issues=(), inventory=None, server_error=None,
         comfy_cache_mib=None, cache_checked=True, measurements=(), reachable_mib=None, ram_known=None,
         resolve=None, home=None, locks=None, busy=False, after=None):
    """`busy`: the card is taken, and `after` says what comes free then (`after_jobs`)."""
    from capabilities.mesh import run as mesh_runner

    device = (host.get("device_resolution") or {}).get("device") or {}
    total, free = device.get("vram_mib"), device.get("free_mib")
    ram, free_ram = host.get("ram_mib"), host.get("ram_available_mib")
    result = []
    peaks = {row["id"]: row["peak_mib"] for row in measurements}
    workers = {row["id"]: row.get("worker_peaks_mib") for row in measurements}
    for step in steps:
        kind = step["kind"]
        key = step.get("id", kind)
        if fault := mesh_runner.preflight(step):
            reason, fix = fault
            result.append({"id": key, "vram_mib": None, "ram_mib": None, "verdict": "never",
                           "reason": reason, "fix_cmd": fix})
            continue
        group = backend(step)
        engine, vram, need_ram = declarations(step, group, device_vram_mib=total)
        none = not device and not host.get("hardware_probe") and not host.get("devices")
        cpu_worker = worker_on_cpu(step, group, host)
        where = why_cpu = None
        if kind == "videodepth" and not group.startswith("comfy/"):
            where, _, why_cpu = registry.hook(kind, "place")(step)      # the same answer as the run gives
            cpu_worker |= where == "cpu"
        if cpu_worker or none and group == "qwen-auto":
            vram = 0        # without a card it takes the processor by itself
        stuck = None
        if not cpu_worker and reachable_mib is not None and total is not None and kind in WAITS_FOR_NEED:
            needs = workers.get(key) or ({engine: vram} if vram else {})
            worst = max(needs, key=needs.get, default=None)
            if worst:
                stuck = gpu_admission.shortfall(needs[worst], reachable_mib, total, worker=worst,
                                                measured=bool(workers.get(key)), hard_limit=kind == "segment")
        costs = [] if group == "cpu" else [(row, budget) for row, budget in selections if row["id"] == step.get("id")]
        # Repaint and maskparts runner reservations can be greater than the
        # selected profile's estimate, and implicit cutout is a separate use.
        needs = []
        guessed = []            # RAM figures that only add up the weights, which are read from their files
        memory_source = None
        for cost, budget in costs:
            nv = budget.get("min_vram_mib", cost.get("vram_mib"))
            nr = budget.get("min_ram_mib", cost.get("ram_mib"))
            measured, source = measured_need(cost["model"]) if nv is None and cost.get(
                "method") == "default" else (None, None)
            if measured is not None:
                nv, memory_source = measured, "VRAM " + source
                if nr is None and cost["weights_mib"]:
                    nr = cost["weights_mib"] + 2048
                    guessed.append(nr)
                    memory_source += "; RAM estimate: pinned weights plus 2048 MiB"
            elif nv is None and cost["weights_mib"] and cost.get("method") in ("cpu", "default"):
                if not nr:
                    nr = cost["weights_mib"] + 2048
                    guessed.append(nr)
                nv = 0 if cost["method"] == "cpu" else nr
                memory_source = "estimate: pinned weights plus 2048 MiB"
            needs.append({"model": cost["model"], "vram_mib": nv, "ram_mib": nr})
        nv = [n["vram_mib"] for n in needs if n["vram_mib"] is not None]
        nr = [n["ram_mib"] for n in needs if n["ram_mib"] is not None]
        explicit_cpu = costs and all(row.get("method") == "cpu" for row, _ in costs)
        if explicit_cpu:
            vram = 0
        if nv and (kind not in ("cutout", "repaint", "maskparts", "segment", "lookreview") or vram is None):
            vram = max(nv + ([vram] if kind in ("diorama", "layerise") and vram is not None else []))
        if kind == "repaint" and engine not in ("sdxl", "repaint") and nv:
            vram = max([vram or 0, *nv])
        if nr:
            need_ram = max(nr + ([need_ram] if need_ram is not None else []))
        same = None
        if need_ram and key in (ram_known or {}):
            import lease_ram

            settled, basis = lease_ram.settle(need_ram, more=ram_known[key])
            if basis != lease_ram.ESTIMATED:
                need_ram, same = settled, basis
                guessed.append(settled)     # with its headroom it may exceed the machine that it ran on
        gpu = bool(vram) or (vram is None and not explicit_cpu and (
            group in ("cuda", "sam3", "mvadapter", "qwen-cuda", "acestep-edit") or group.startswith("comfy/")))
        if not gpu and vram is None:
            vram = 0
        peak = None if cpu_worker else peaks.get(key)
        if peak is not None:
            gpu = True
            vram = math.ceil(peak) + MEASURED_MARGIN_MIB
            if total is not None:
                vram = min(vram, total)  # The step already ran on this device.
            memory_source = "local measured peak plus margin"
        sized = None
        if peak is None and gpu:
            if kind == "comfygraph" and vram is None:
                sized = edit_memory.supplied(step, total)
            elif kind == "edit" and len(costs) == 1 and costs[0][0].get("method") == "default":
                sized = edit_memory.of(step, costs[0][0]["model"], total)
            if sized:
                rough = costs and costs[0][0].get("estimated") or (memory_source or "").startswith("estimate: pinned weights")
                known = 0 if rough else vram or 0
                if sized["vram_mib"] > known:       # a reading of real runs says more than the size of the files
                    vram = sized["vram_mib"]
                    memory_source = "highest peak of runs up to this size" if sized["measured"] else sized["note"]
        if vram is None and group == "comfy/acestep":       # no profile cost: the engine's own 16 GiB record
            import acestep
            engine = drawn_by(step, group)
            if engine == "acestep_turbo":
                engine = "acestep"
            if "vram_mib" in (fact := acestep.ENGINE_CHOICES.get(engine, {})):
                vram, memory_source = fact["vram_mib"], "peak measured on a 16 GiB card"
        if vram is None and kind == "comfygraph":
            try:
                import layer_splitter
                from capabilities.comfygraph.plan import _graph as _cg_graph
                cg = _cg_graph(step)
                if cg and any(layer_splitter.UNET_NAME in str(v) for n in cg.values() for v in n.get("inputs", {}).values()):
                    plan = layer_splitter.card_plan((total / 1024.0) if total else None)
                    vram = plan["vram_mib"]
                    need_ram = max(need_ram or 0, plan["ram_mib"])
                    memory_source = "Splitter tier estimate. " + plan["notes"]
            except Exception:  # noqa: BLE001
                pass
        # A run on a card this small outranks a need declared on a larger one, unless a run failed here.
        proven = None
        delta = _graph_ram_delta(step, group, total) if gpu else None
        if kind in ("video", "guidedvideo"):
            vrow, fit_here = model_records.video_measurement(step, total)
            if fit_here and step.get("model", "wan") == "wan" and vrow.get("ram_delta_mib"):
                delta = vrow["ram_delta_mib"]
            if (peak is None and vram is None and vrow is not None
                    and not any(i.get("id") == step.get("id") and i.get("fit_source") == "measured_oom" for i in issues)):
                vram = vrow["peak_mib"]
                src = vrow.get("source") or f"peak on a card with {vrow['vram_gib']} GiB, default settings"
                memory_source = f"{src}; ComfyUI keeps what does not fit in system memory"
                if fit_here:
                    proven = vrow
        if (peak is None and gpu and group.startswith("comfy/") and total is not None
                and not any(i.get("id") == step.get("id") and i.get("fit_source") == "measured_oom" for i in issues)
                and (vram is None or vram > total) and model_records.default_size(step) and all(cost.get("method") == "default" for cost, _ in costs)
                and (costs or not step.keys() & {"offload", "variant", "weight_dtype"})):
            # A model that fits by what it declares, such as the cutout in front of a mesh, needs no such run.
            large = [n["model"] for n in needs if n["vram_mib"] is None or n["vram_mib"] > total]
            proven = model_records.small_card(large or [cost["model"] for cost, _ in costs] or [drawn_by(step, group)], total)
        if proven:
            vram = proven["peak_mib"]
            src = proven.get("source") or f"peak on a card with {proven['vram_gib']} GiB, default settings"
            memory_source = f"{src}; ComfyUI keeps what does not fit in system memory"
        row = {"id": key, "vram_mib": vram, "ram_mib": need_ram}
        if kind == "mesh" and step.get("loading") != "lean":
            row["finishing_ram_mib"] = mesh_finishing_mib(step)
            if step.get("resolution") == 1024:
                row["target_triangles"] = step.get("faces", 64000)
        if not vram and _optional_card(step, group, device):
            row["uses_card"] = True
        if delta:
            # Keep the full declared need or the observed increase plus 10%, rounded up.
            # A mesh finishes after its card ticket is back, so the ticket reserves only what the model passes use.
            held = 0 if kind == "mesh" and step.get("loading") != "lean" else need_ram or 0
            row["ram_floor_mib"] = math.ceil(delta * 1.1 / 1024) * 1024
            row["ram_reservation_mib"] = max(held, row["ram_floor_mib"])
        if need_ram or delta:
            row["ram_basis"] = _ram_basis(step, engine, delta, same)
        if kind == "loratrain":
            row["model"] = engine
        if memory_source:
            row["memory_source"] = memory_source
        if len(needs) > 1:
            row["models"] = needs
        issue = next((i for i in issues if i.get("id") == step.get("id") and
                      i.get("fit_source") == "measured_oom"), None)
        options = []
        for item in issues:
            if item.get("id") != step.get("id"):
                continue
            for alternative in (*item["options"]["smaller_variants"], *item["options"]["offload"]):
                required = alternative.get("vram_mib")
                if required is not None and required <= (total or 0):
                    options.append({k: alternative[k] for k in
                                    ("variant", "method", "vram_mib", "ram_mib", "weights_mib",
                                     "slowdown", "installed", "fits_available_vram", "flags")
                                    if k in alternative})
        if kind == "lookreview" and gpu:
            options.append({"device": "cpu", "ram_mib": need_ram})
        on_cpu = "cpu" in (plugin_options(kind).get("device", {}).get("enum") or ())
        if kind != "lookreview" and on_cpu and gpu and (not device or (
                (group.startswith("qwen-") or kind == "segment") and total is not None and vram and vram > total)):
            options.append({"device": "cpu", "ram_mib": need_ram})
        if kind == "rig" and gpu:
            options.append({"device": "cpu"})
        if kind == "segment" and engine == "grounded_sam2" and gpu and total is not None and total >= 6000:
            from segment import SAM3_RAM_MIB, SAM3_VRAM_MIB

            options.append({"engine": "sam3", "vram_mib": SAM3_VRAM_MIB, "ram_mib": SAM3_RAM_MIB})
        if options:
            row["options"] = options[:3]
        missing = []
        if inventory and inventory.problems:
            if hasattr(inventory, "step_problems"):
                missing = list(inventory.step_problems(step))
            else:
                req = steer.dependencies([step], inventory.models.rows)
                needed = {r["path"] for r in req["files"]} | set(req["packages"]) | set(req["commands"])
                missing = [p for p in inventory.problems if p in needed]
            missing.extend(n["model"] for n in inventory.model_needs
                           if n.get("step") == key and f"{n['step']}: {n['model']}" not in missing)
        unpinned = inventory.unregistered_only(step) if missing and hasattr(inventory, "unregistered_only") else None
        if missing:
            row["missing"] = len(missing)
        # An idle ComfyUI gives back its cached models when this step needs the memory.
        cache = comfy_cache_mib or {}
        if isinstance(cache, int):
            cache = {"vram": cache, "worker": cache}
        reclaim = reclaim_ram = 0
        comfy_gpu = gpu and group.startswith("comfy/")
        worker_cache = gpu and kind in RECLAIMS_COMFY_CACHE
        if comfy_gpu:
            reclaim, reclaim_ram = cache.get("vram", 0), cache.get("ram", 0)
        elif worker_cache:
            reclaim = cache.get("worker", 0)
        flux_small = removal_drafts.step_small_card_note(step, total)
        # ComfyUI fills a small card to the brim, whatever is free. A local peak already carries one margin.
        slack = MEASURED_MARGIN_MIB * (2 if peak is not None else bool(proven)) if group.startswith("comfy/") else 0
        # What a job at work gives back is worth the wait, what a program outside the queue holds is not.
        room = (max(free + reclaim, after["vram" if group.startswith("comfy/") else "worker"])
                if busy and after and free is not None else None)
        over = bool(need_ram and ram is not None and need_ram > ram)
        if refusal := ram_refusal(step, ram):
            verdict, reason = "never", " ".join(filter(None, (over and pixelmatte_need(step, host), refusal)))
        elif over and need_ram not in guessed:
            verdict, reason = "never", pixelmatte_need(step, host) or (
                f"RAM need exceeds installed RAM: {need_ram} MiB declared, {ram} MiB installed")
        elif model_profiles.fixed_audio_engine(step) and total is not None and peak is None and total < vram:
            verdict, reason = "never", (f"acestep_xl was only measured on a 16 GiB card, where it uses {vram} MiB; "
                                        "engine acestep_base fits smaller cards")
        elif gpu and none:
            slow = any(option.get("device") == "cpu" for option in options)
            verdict, reason = ("here", "no GPU detected: set device=cpu, which is slow") if slow else ("never", "no GPU detected")
        elif options and ((issue and peak is None) or gpu and vram and total is not None and vram > total):
            verdict, reason = "here", "needs more GPU memory than the card has: set " + " or ".join(
                dict.fromkeys(setting(option) for option in options[:3]))
        elif own_worker(kind, group) and gpu and vram and total is not None and vram > total:
            verdict, reason = "never", f"needs {vram} MiB of GPU memory, the card has {total}, and this worker cannot offload"
        elif (issue and peak is None) or (gpu and vram and total is not None and ram is not None and vram > total + ram):
            verdict, reason = "never", (issue or {}).get("message") or "need exceeds VRAM plus RAM"
        elif gpu and vram and total is not None and vram > total:
            verdict = "here"
            reason = flux_small or (f"uses {vram} MiB of GPU memory when it is free, the card has {total}; "
                                    + ("ComfyUI keeps the rest in main memory, so make one short run first" if sized else
                                       "never tried on so small a card, so make one short run first"))
        elif not device and gpu:
            verdict, reason = "here", "GPU availability or configuration unverified"
        elif gpu and vram is None:
            verdict, reason = "here", "its GPU memory need is not on record, so make one short run first"
        elif gpu and free is None:
            verdict, reason = "here", "free GPU memory unknown, run ./art doctor --job again"
        elif stuck:
            verdict, reason = "here", stuck
        elif gpu and where == "either" and free + reclaim < vram:
            verdict, reason = "now", "takes the card if the clip fits into its free memory, else the processor"
        elif gpu and room is not None and room + slack < vram:
            verdict, reason = "here", (f"free {vram - room} MiB more GPU memory: the job at work does not give back enough"
                                       + (f", outside the queue {_outside(after['outside'])}" if after["outside"] else ""))
        elif gpu and free + reclaim + slack < vram and not busy:
            verdict, reason = "here", f"free {vram - free - reclaim} MiB more GPU memory before running"
            if missing or any(cost.get("installed") is False for cost, _ in costs):
                reason += " and install required files or tools"
            if not cache_checked and (comfy_gpu or worker_cache):
                reason += CACHE_UNSEEN
        elif row.get("finishing_ram_mib") and free_ram is not None and free_ram + reclaim_ram < row["finishing_ram_mib"]:
            verdict, reason = "here", f"mesh finishing needs {row['finishing_ram_mib']} MiB of free main RAM"
        elif said := pixelmatte_need(step, host):
            verdict, reason = "here", said
        elif over:
            figure = f"{need_ram} MiB of main RAM, {row['ram_basis']}," if same else (
                f"an estimate of {need_ram} MiB of main RAM, mostly weights that are read from the file,")
            verdict, reason = "here", (f"{figure} is more than "
                                       f"the {ram} MiB installed: it starts once no other job runs, and may be slow")
        elif ((reservation := row.get("ram_reservation_mib")) and ram is not None and free_ram is not None
              and free_ram + reclaim_ram < reservation <= ram):
            verdict, reason = "here", (f"This step reserves {reservation} MiB of main RAM. "
                                       f"{free_ram + reclaim_ram} MiB is available.")
            if not cache_checked and comfy_gpu:
                reason += CACHE_UNSEEN
        elif need_ram and (free_ram is None or free_ram + reclaim_ram < need_ram):
            verdict, reason = "here", "free RAM or verify available RAM"
            if not cache_checked and comfy_gpu:
                reason += CACHE_UNSEEN
        elif missing or any(row.get("installed") is False for row, _ in costs):
            verdict, reason = "here", unpinned or "install required files or tools"
        elif cpu_worker and group == "acestep-edit" and need_ram is None:
            verdict, reason = "here", "CPU edit: RAM need is not on record, verify available RAM first"
        elif server_error and group.startswith("comfy/"):
            verdict, reason = "here", server_error
        elif gpu and busy and free + reclaim + slack < vram:
            verdict, reason = "now", "waits in the queue"
        elif gpu and (free + slack < vram or need_ram and free_ram < need_ram):
            verdict, reason = "now", "fits once ComfyUI releases its cached models, which it does automatically"
        else:
            verdict, reason = "now", ("declared requirements fit available memory" if gpu or need_ram
                                      else "Blender step" if group == "blender" else "CPU step")
            if not cache_checked and group.startswith("comfy/"):
                reason += "; ./art doctor --job also checks that ComfyUI runs"
            if why_cpu:
                reason = f"runs on the processor: {why_cpu}"
        if sized and not sized["measured"] and verdict != "never":
            reason += "; " + sized["note"]
            if sized.get("fits"):
                row["fits_size"] = list(sized["fits"])
        if kind in ("music", "audio"):
            import acestep
            if other := acestep.alternative(step, total, ram):
                row["alternative"] = other
        if flux_small and verdict != "never":
            row["note"] = flux_small
        if verdict == "never" and not options and (gpu or need_ram):
            row["next"] = f"./art route {kind}"
        result.append({**row, "verdict": verdict, "reason": reason})
    return result


def refuse_inputs(rows, steps, resolve):
    """Mark steps whose existing input files the run would refuse. Returns their IDs."""
    import rigging

    refused = []
    for row, step in zip(rows, steps):
        check = rigging.input_fault if step["kind"] == "rig" else registry.hook(step["kind"], "input_fault")
        if check and (fault := check(step, resolve)):
            row.pop("options", None)
            row.update(verdict="never", reason=fault)
            refused.append(row["id"])
    return refused


def availability(host, comfy_cache_mib=None):
    gpu = (host.get("device_resolution") or {}).get("device") or {}
    result = {"vram_mib": gpu.get("vram_mib"), "free_vram_mib": gpu.get("free_mib"),
              "ram_mib": host.get("ram_mib"), "free_ram_mib": host.get("ram_available_mib")}
    if comfy_cache_mib:
        cache = comfy_cache_mib if isinstance(comfy_cache_mib, dict) else {"vram": comfy_cache_mib}
        result["comfyui_cache_mib"] = cache["vram"]
        result["comfyui_worker_cache_mib"] = cache.get("worker", cache["vram"])
        result["comfyui_ram_estimate_mib"] = cache.get("ram", 0)
        result["comfyui_cache"] = "idle ComfyUI can reuse its own RAM and VRAM, GPU workers can reclaim only the worker VRAM amount"
    return result


def mark_busy(rows, fault=None):
    """The card is taken: a step that runs as it is waits its turn. One whose job has a fault does not run after the wait either."""
    for row in rows:
        if row["vram_mib"] and row["verdict"] == "now":
            row.update(verdict="here" if fault else "now", reason=fault or "waits in the queue")
