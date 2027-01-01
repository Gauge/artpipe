"""Machine-readable local asset runner. Only explicit installation fetches weights."""

import sys
import os
from pathlib import Path

if sys.version_info < (3, 11, 4):  # later imports need tomllib; say so instead of a bare import error
    print('{"ok": false, "code": "python_too_old", "error": "Artpipe needs Python 3.11.4 or newer; '
          'this is %d.%d.%d", "fix": "set ARTPIPE_PYTHON to a Python 3.11.4+ interpreter and rerun"}'
          % sys.version_info[:3])
    raise SystemExit(1)

if __name__ == "__main__" and os.environ.get("ARTPIPE_CLI_LAUNCHED") != "1":
    os.environ.setdefault("ARTPIPE_CALLER_CWD", os.getcwd())
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from art import main as launch

    raise SystemExit(launch(in_venv=False))

import argparse
from itertools import islice

# Windows embeddable Python omits the script directory from its imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

from diagnostics import doctor_parser

if __name__ == "__main__" and sys.argv[1:] in (["doctor", "--help"], ["doctor", "-h"]):
    parser = argparse.ArgumentParser()
    doctor_parser(parser.add_subparsers())
    parser.parse_args()

import contextlib
import contextvars
import copy
import errno
import importlib.util
import json
import re
import secrets
import shlex
import shutil
import signal
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from http.client import HTTPException
import sqlite3
from urllib.parse import quote

import gpu_cards
import acceptance
import health
import held
import areas
import artifacts
import asset25d
import block_jobs
import contract
import depth_map
import detached_run
from broker import Broker, CALLER_PRIORITY, positions
import broker_runner
import gpu_admission
import lease_eta
import comfy_cli
import comfy_graphs
import comfy_memory
import art_config
import fit_rule
import comfy_server
import comfy_triage
from comfy_server import api
import step_cache
import motions
import no_servers
import rigging
import catalog_cli
import host_info
import layer_stops
import looklock
import flow
import interpolate
import model_profiles as profiles
import model_registry
import placement
import caller_files
import capacity
import portable
import probe
import registry
import set_registry
import refbrief
import reviewlog
import six_run
import image_inspect
from paths import publish_new, Store, code_root as ROOT, contained, entry_name, runtime_home, runtime_path
from render_lock import holder, render_lock
from runs import BUNDLE_STAGING, STATUS_BYTES, Bindings, Run, bundle_files, input_digest, inventory, recent, sha, source_digest, status_command, upstream
import srcreview
import steer
import supplied_graph

WORK = ROOT / "workflows/artpipe"
OUT = runtime_home / "output/artpipe"
KINDS = {
    "visual": "image pose edit repair upscale depth tile".split(),
    "sprites": "particles atlas atlaspack animate layers vid2sheet video interpolate multiview".split(),
    "spatial": "vfx3d mesh meshprep parallax dirsprite diorama impostor tile3d rig retarget".split(),
    "sound": ["audio"],
    "delivery": list(contract.EXTENSIONS),
}
ROUTE = {k: m for m, ks in KINDS.items() for k in ks}
ROUTE.update({alias: ROUTE[tool] for alias, tool in profiles.ALIAS_OF.items()})
ROUTE.update({kind: kind for kind in contract.EXTENSIONS})
registry.check_collisions(ROUTE.keys() | steer.FLOWS.keys())
for kind, spec in registry.PLUGINS.items():
    KINDS.setdefault(spec["group"], []).append(kind)
    ROUTE[kind] = "capabilities." + kind
ROUTE["vfx3d"] = "vfx3d"


def local(path):
    return Store(ROOT, OUT.parents[1]).local(path)


def rel(p):
    return Store(ROOT, OUT.parents[1]).relative(p)


def shown(p):
    return Store(ROOT, OUT.parents[1]).openable(p)


def space_error(exc, doc, label):
    if exc.errno not in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return
    size = len((json.dumps(doc, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    exc.strerror = f"{exc.strerror}. Free space or raise the quota for {label} ({size} bytes)"


def write(path, obj):
    from owned_paths import new_text, spare, unlinked
    unlinked(path)
    temp = spare(path.with_suffix(".tmp"))
    new_text(temp, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for delay in (0.02, 0.05, 0.1, 0.2, 0.4, None):
        try:
            temp.replace(path)
            return
        except PermissionError as exc:
            # A Windows reader can block replacement until its handle closes.
            if os.name != "nt" or getattr(exc, "winerror", None) not in (5, 32) or delay is None:
                raise
            time.sleep(delay)


def event(**fields):
    if sys.stderr is None:
        return
    payload = json.dumps(fields, ensure_ascii=False)
    try:
        if sys.stderr is sys.__stderr__:
            # A buffered write to a dead pipe can fail again during interpreter
            # shutdown and turn a successful CLI invocation into exit code 120.
            os.write(sys.stderr.fileno(), (payload + "\n").encode("utf-8"))
        else:
            print(payload, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass  # A closed progress pipe must not invalidate a completed asset.


def _existing_input(bindings, name):
    path = bindings.bind(name) or (local(name) if not name.startswith("@") else None)
    return path if path is not None and path.exists() else None


def validate(doc, slots=None, *, inspect_media=False, look_overrides=None, tuned_overlays=None, no_tuned=False,
             bindings=None, picked=None, auto_upscales=None):
    doc = steer.expand(doc)
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("steps"), list)
        or not doc["steps"]
    ):
        raise ValueError('expected {"steps":[{"id":"name","kind":"..."}]}')
    extras = set(doc) - {"steps", "name", "description", "seed", "version", "briefs", "carried", "saw"}
    if extras:
        raise ValueError("unexpected job fields: " + str(extras))
    if "saw" in doc:
        flow.validate(doc["saw"])
    steer.check_seed(doc.get("seed", 42))
    import load_order
    doc = load_order.arrange(doc)
    bindings = bindings or Bindings(ROOT, OUT.parents[1])
    used = bindings.used

    def resolve_input(name):
        return bindings.bind(name) or local(name)

    def available_input(name):
        return _existing_input(bindings, name)

    carried = doc.get("carried", {})
    if not isinstance(carried, dict):
        raise ValueError("carried must map completed step IDs to run and digest")
    for name, pin in carried.items():
        owner = bindings.origin(name, pin)
        if owner.done[name]["result"].get("sha256"):
            owner.verified(name)
    looks = {}
    cfg = art_config.load()
    for index, j in enumerate(doc["steps"]):
        if not isinstance(j, dict) or not isinstance(j.get("id"), str) or not re.fullmatch(
            "[A-Za-z][0-9A-Za-z_-]{0,62}", j["id"]
        ):
            raise ValueError(
                "step requires a short alphanumeric id starting with a letter"
            )
        if j["id"] in used or j["id"] in carried:
            raise ValueError("duplicate id " + j["id"])
        if not isinstance(j.get("kind"), str) or j.get("kind") not in ROUTE:
            raise ValueError("unknown kind: " + str(j.get("kind")) + steer.goal_hint(j))
        if type(j) is not dict:  # Discard any choices from earlier validation before checking the current inputs.
            j = doc["steps"][index] = dict(j)
        if j["kind"] == "layerise" and isinstance(j.get("resume"), str):
            from capabilities.layerise.plan import resumed_settings
            j = doc["steps"][index] = resumed_settings(j, available_input(j["resume"]))
        defaults = cfg.group(f"defaults.{j['kind']}.")
        if defaults:
            if {"id", "kind", "seed", "goal", "variants", "integrity", "health"} & defaults.keys():
                raise ValueError(f"project defaults for {j['kind']} must be ordinary step fields")
            j = doc["steps"][index] = {**defaults, **j}
        if j["kind"] in (*profiles.DRAW, "pose", "edit") and isinstance(j.get("size"), str):
            j["size"] = list(profiles.canvas_size(j))
        if isinstance(j.get("engine"), str) and j["engine"].startswith("graph:"):
            from user_extensions import lower_graph
            steer.check_seed(j.setdefault("seed", doc.get("seed", 42)))
            j = doc["steps"][index] = lower_graph(j)
        registry.select_engine(j)
        if "look" in j and j["kind"] not in registry.PLUGINS:
            if external := bindings.bind(j["look"]):
                looks[j["look"].partition("/")[0]] = looklock.read(external, local)
            changed = looklock.bind(j, looks, local)
            if changed and look_overrides is not None:
                look_overrides[j["id"]] = changed
        steer.check_seed(j.setdefault("seed", doc.get("seed", 42)))
        note = None
        if j["kind"] == "repaint" or j["kind"] in profiles.REPAIR:
            import repaint
            note = repaint.choose_method(j, resolve_input)
            if j.get("method") is not None:
                repaint.set_method(j)
        elif j["kind"] == "depth":
            note = contract.depth_map.choose(j, doc["steps"])
        elif j["kind"] == "cutout":
            import cutout
            note = cutout.choose(j)
        elif j["kind"] == "videodepth":
            note = registry.hook("videodepth", "choose")(j)
        if note and picked is not None:
            picked[j["id"]] = note
        if j["kind"] == "upscale":
            import upscale
            if auto_upscales is not None and j.get("method", "auto") == "auto":
                auto_upscales[j["id"]] = dict(j)
            upscale.choose_way(j, local)
        profiles.bind(j)
        if no_tuned and j.get("kind") in profiles.IMAGE_KINDS:
            j["use_tuned_profile"] = False
        if (t_ov := profiles.apply_tuned_overlay(j)) and tuned_overlays is not None:
            tuned_overlays[j["id"]] = t_ov
        if j["kind"] == "edit" and (evidence := bindings.rejoin_evidence(j.get("rejoin"))):
            j["rejoin"] = rel(evidence)
        for owner, key in contract.paths(j):
            bindings.bind(owner[key], j)
        acceptance.validate(j.get("integrity", {}), registry.PLUGINS.get(j["kind"], {}).get("checks", {}))
        health.validate(j.get("health", {}))
        contract.step({k: v for k, v in j.items() if k not in ("integrity", "health")}, used, local, slots,
                      inspect_media=inspect_media)
        if j["kind"] == "layerise":
            from capabilities.layerise.plan import validate_tree_changes
            validate_tree_changes(j, available_input)
        if j["kind"] in ("repaint", *profiles.REPAIR) and repaint.line_fill_note(j, resolve_input):
            j = doc["steps"][index] = registry.CPUFill(j)
        if j["kind"] == "layerfill":
            from capabilities.layerfill.plan import classify_resume, no_hidden_pixels
            j = doc["steps"][index] = classify_resume(j, used)
            if no_hidden_pixels(j, resolve_input):
                j = doc["steps"][index] = registry.CPUFill(j)
        if j["kind"] == "relight":
            from capabilities.relight.plan import classify
            j = doc["steps"][index] = classify(j, doc["steps"][:index], resolve_input)
        if j["kind"] == "upscale" and upscale.is_auto(j):
            prior = {s["id"]: s for s in doc["steps"][:index]}
            j = doc["steps"][index] = upscale.classify_auto(j, prior, local)
        used[j["id"]] = contract.declaration(j, used, local)
        if j["kind"] == "looklock":
            looks["@" + j["id"]] = looklock.plan(j, local)
    placement.requirements(doc["steps"])
    briefs = doc.get("briefs", {})
    if (not isinstance(briefs, dict) or briefs.keys() - {s["id"] for s in doc["steps"]} or
            any(not isinstance(b, dict) or not isinstance(b.get("goal"), str) for b in briefs.values())):
        raise ValueError("briefs must map step IDs to original goal briefs")
    return doc


def collect_saved(folder, stem, saved, dest):
    """Copy each declared node's files to its leaf. Batch extras follow as NAME-0002.ext."""
    first = None
    for key, leaf in saved.items():
        pattern = f"{stem}-n{supplied_graph.output_tag(key)}_*"
        files = sorted(p for p in folder.glob(pattern) if p.is_file())
        if not files:
            raise RuntimeError(f"Node {key} saved no files for {leaf} in {folder}")
        suffix = Path(leaf).suffix.lower()
        if any(p.suffix.lower() != suffix for p in files):
            raise RuntimeError(f"Node {key} wrote {sorted({p.suffix for p in files})}, expected {suffix}")
        for index, source in enumerate(files, 1):
            name = leaf if index == 1 else f"{Path(leaf).stem}-{index:04d}{suffix}"
            shutil.copyfile(runtime_path(source), dest / name)
        first = first or dest / leaf
    return first


def stage(filename, tag="", *, model=False, audio=False):
    p = local(filename)
    folder = "3d/artpipe" if model else "artpipe"
    if model:
        if p.suffix.lower() != ".glb":
            raise ValueError("Load3DAdvanced needs a GLB")
    elif audio:
        if p.suffix.lower() not in supplied_graph.AUDIO:
            raise ValueError("LoadAudio needs WAV, FLAC, MP3 or OGG")
    elif p.suffix.lower() not in {
        ".png",
        ".jpeg",
        ".jpg",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
    }:
        raise ValueError("LoadImage needs a raster file")
    # Only the loopback server writes into its shared input directory.
    name = tag + sha(p) + p.suffix.lower()
    if not comfy_server.SHARED_FILES or not runtime_path(f"comfyui/input/{folder}/{name}").is_file():
        boundary = secrets.token_hex(16)
        header = (
            f'--{boundary}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n{folder}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n'
        )
        body = b"".join((header.encode(), p.read_bytes(), f"\r\n--{boundary}--\r\n".encode()))
        result = api("/upload/image", body, content_type=f"multipart/form-data; boundary={boundary}")
        if result.get("name") != name or result.get("subfolder") != folder:
            # Another run may have uploaded the same picture in between; the name is its digest.
            if not comfy_server.SHARED_FILES or not runtime_path(f"comfyui/input/{folder}/{name}").is_file():
                raise RuntimeError("Unexpected ComfyUI upload destination")
    return f"{folder}/{name}"


def stage_lora(filename):
    """Give the loopback server a trained or fetched LoRA under its digest.

    ComfyUI also reads LoRAs from its output folder, which it always writes. Its model folders can be a
    fixed view, where a new file would stay unseen until a restart."""
    from weight_pins import file_digest

    raw = Path(filename).expanduser()
    home = OUT.parents[1]
    if raw.is_absolute() and any(
        raw.resolve().is_relative_to(base)
        for base in (home / "models", home / "comfyui/models/loras")
    ):
        p = raw.resolve()
    else:
        p = local(filename)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        raise ValueError("A supplied LoRA must be a .safetensors file")
    if not comfy_server.SHARED_FILES:
        raise RuntimeError(f"comfy_remote_lora: {comfy_server.URL} does not share this project's model folders, so "
                           f"{p.name} cannot be staged there. Install it on that server or use the local server")
    loras_root = runtime_path("comfyui/models/loras")
    if p.is_relative_to(loras_root):
        rel_lora = p.relative_to(loras_root).as_posix()
        if rel_lora in api("/models/loras"):
            return rel_lora
    checksum, _ = file_digest(home, p)
    name = f"{comfy_graphs.STAGED_LORAS}/{checksum}.safetensors"
    target = contained(runtime_path("comfyui/output/loras"), name)
    try:
        if target.is_file() and file_digest(home, target)[0] != checksum:
            raise ValueError(f"Staged LoRA differs from its name, existing file preserved: {target}")
        if name in api("/models/loras"):
            return name
        if not target.is_file():
            import tempfile
            from step_cache import sha

            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                partial = Path(folder) / "weights.partial"
                shutil.copyfile(p, partial)
                if sha(partial) != checksum:
                    raise ValueError(f"LoRA changed while staging {p.name}")
                try:
                    publish_new(partial, target)
                except FileExistsError:
                    if target.is_symlink() or file_digest(home, target)[0] != checksum:
                        raise ValueError(f"Staged LoRA changed, existing file preserved: {target}")
    except OSError as exc:
        raise RuntimeError(f"Cannot stage {p.name} into the ComfyUI LoRA folder ({exc.strerror}). "
                           "Run the step where the ComfyUI output folder is writable") from exc
    if name not in api("/models/loras"):
        raise RuntimeError(f"ComfyUI does not list the staged LoRA {name}. "
                           "It does not read this project's comfyui/output: use the project's own server")
    return name


def reuse_graph_cache(ledger, job, stats, capacity):
    """Credit only this idle server's VRAM following the exact measured graph."""
    if job["resources"].get("source") != "measured_cold" or capacity.get("cache_released"):
        return None
    prompt = ledger.previous_graph_prompt(job)
    if not prompt:
        return None
    try:
        history = api("/history?max_items=1", timeout=1)
        if set(history) != {prompt} or history[prompt]["status"]["status_str"] != "success":
            return None
        server_queue = api("/queue", timeout=1)
        if any(server_queue[key] != [] for key in ("queue_running", "queue_pending")):
            return None
        used = comfy_memory.server_mib(stats, timeout=1)
    except (*comfy_server.OFFLINE, KeyError, TypeError):
        return None
    credit = max(0, (used or 0) - comfy_memory.COMFY_RESIDUE_MIB)
    if not credit:
        return None
    free = capacity["free_vram_mib"]
    available = min(capacity["total_vram_mib"], free + credit)
    warmed = dict(capacity, available_vram_mib=available, comfy_cache_credit_mib=available - free)
    return warmed if gpu_admission.fit(job, warmed)["fits_vram"] is True else None


def submit(graph, entry, dest, checkpoint, timeout, step, manifest, priority):
    def stats(*, timeout=None):
        try:
            return api("/system_stats", **({"timeout": timeout} if timeout is not None else {}))
        except comfy_server.OFFLINE:
            return None

    def queued(key):
        entry["queue_id"] = key
        checkpoint()
        event(step=dest.name, queue_id=key, queue=positions(runtime_home, [key]).get(key),
              next=status_command(manifest))

    initial = None
    previous = stats() if comfy_server.LOCAL or step["kind"] in contract.BATCHED else None
    if comfy_server.LOCAL:
        gpu_cards.check_server(previous or {})
    job = broker_runner.estimate(step, graph, runtime_home, previous, locks)
    job.update(root=str(ROOT), manifest=manifest, step=dest.name, port=comfy_server.PORT,
               shape=lease_eta.shape(step, graph))
    ledger = None
    if comfy_server.LOCAL:
        device = comfy_memory.selected_stats_device((previous or {}).get("devices"), runtime_home)
        job["device_capacity"] = gpu_admission.graph_capacity(device)
        if job["device_capacity"] and os.environ.get("ARTPIPE_BROKER_HELD") != "1":
            from comfy_sandbox import graph_keys, requires_probe
            model, config = graph_keys(job, step, graph, device, previous.get("system", {}))
            peak_key = "verified-clean-v1/" + config
            job.update(gpu_model_key=model, gpu_config_key=config, gpu_peak_key=peak_key)
            ledger = Broker(runtime_home)
            evidence = ledger.graph_evidence(model, config, peak_config=peak_key)
            job["lane"] = "sandbox" if requires_probe(evidence) else "main"
            if evidence["peak"] is not None:
                job["resources"].update(vram_mib=evidence["peak"], source="measured_cold", observed_graph=True)
            if job["lane"] == "main":
                floor = ledger.graph_start_floor(config)
                if floor is not None:
                    job["resources"]["successful_start_mib"] = floor

    last_unload = float("-inf")
    released = None
    def free():
        nonlocal initial, last_unload, released
        started = time.monotonic()
        initial = stats(timeout=1)
        device = comfy_memory.selected_stats_device((initial or {}).get("devices"), runtime_home)
        if comfy_server.LOCAL:
            capacity = gpu_admission.graph_capacity(device)
            if not capacity:
                return capacity
            if released == gpu_admission.capacity_key(capacity):
                capacity["cache_released"] = True
            if (gpu_admission.async_allocator(device)
                    and gpu_admission.fit(job, capacity).get("blocked_reason") == "insufficient_available_vram"):
                if ledger and (warmed := reuse_graph_cache(ledger, job, initial, capacity)):
                    capacity = warmed
                elif time.monotonic() - last_unload >= 5:
                    # Re-read physical capacity after releasing the idle server's cache.
                    last_unload = time.monotonic()
                    with contextlib.suppress(*comfy_server.OFFLINE, comfy_server.RouteNotFound):
                        if admission_unload_comfy():
                            initial = stats(timeout=1)
                            device = comfy_memory.selected_stats_device((initial or {}).get("devices"), runtime_home)
                            refreshed = gpu_admission.graph_capacity(device)
                            if refreshed.get("available_vram_mib") is not None:
                                capacity = dict(refreshed, cache_released=True)
                                released = gpu_admission.capacity_key(capacity)
            return dict(capacity, admission_probe_seconds=round(time.monotonic() - started, 3))
        available = device.get("vram_free")
        return available // 2**20 if available is not None else None

    warm_files = ()
    try:
        pinned_rows, _ = supplied_graph.pinned(supplied_graph.models(graph), locks())
        warm_files = tuple(dict.fromkeys(p for r in pinned_rows if (p := runtime_path(r["path"])).is_file()))
    except Exception:
        warm_files = ()

    ticket = None
    while True:
        resume = {"ticket": ticket} if ticket else {}
        if warm_files and not ticket:
            resume["warm_weights"] = warm_files
        with broker_runner.gpu(job, priority, free, queued, **resume) as (lease, heartbeat, cancelled, result):
            entry["fit"] = lease["usage"]
            if ticket:
                for field in tuple(entry):
                    if field.startswith(("initial_", "peak_")) or field in ("memory_samples", "inflight_memory_samples"):
                        del entry[field]
            admission = gpu_admission.capacity_key(lease["usage"])
            entry.pop("capacity_wait", None)
            evidence = ledger.graph_evidence(model, config, peak_config=peak_key) if ledger else None
            sandbox = evidence and requires_probe(evidence)
            entry["warm"] = entry["clean_start"] = False
            if sandbox:
                result["lane"] = "sandbox"
                initial = submit_probe(graph, entry, dest, checkpoint, timeout, heartbeat, cancelled, result, admission)
            else:
                entry.pop("endpoint", None)
                if ledger:
                    result["lane"] = "main"
                clean_stats = None
                if evidence and job["resources"].get("source") != "measured_cold":
                    clean_stats = free_idle_comfy(verify=True)
                if clean_stats:
                    initial = clean_stats
                    entry["clean_start"] = True
                residency = lease["usage"].get("residency", {})
                entry["warm"] = bool(not clean_stats and not lease["usage"].get("cache_released")
                                     and (lease["usage"].get("comfy_cache_credit_mib") or residency.get("reuse")))
                if initial:
                    comfy_memory.sample(entry, initial, runtime_home)

                def render():
                    prompt_on(graph, entry, dest, checkpoint, timeout, heartbeat, cancelled, result)

                if ledger:
                    render_with_cold_retry(render, free_idle_comfy, entry, heartbeat, result, admission,
                                           fault_log=comfy_server.LOG)
                else:
                    render()
                if clean_stats and "retry_capacity" not in result:
                    record_cold_peak(entry, result)
            if "retry_capacity" not in result:
                return initial
            ticket = lease["id"]
            entry["capacity_wait"] = True
            checkpoint()
        queue = positions(runtime_home, [ticket]).get(ticket)
        event(step=dest.name, queue_id=ticket, blocked_reason="out_of_memory_after_retry", queue=queue)


def admission_unload_comfy():
    """Ask once without waiting for VRAM under the broker's render lock."""
    if not comfy_server.LOCAL:
        return False
    try:
        with render_lock(comfy_server.GUARD, blocking=False):
            if gpu_cards.flags():
                gpu_cards.check_server(api("/system_stats", timeout=1))
            queue = api("/queue", timeout=1)
            if queue["queue_running"] or queue["queue_pending"]:
                return False
            api("/free", {"unload_models": True, "free_memory": True}, timeout=1)
            return True
    except (BlockingIOError, KeyError, TypeError):
        return False


def free_idle_comfy(*, verify=False):
    def settle():
        clean = settle_after_free(verify=verify)
        return clean if verify else True

    return comfy_server.free_idle(request=api, settle=settle)


def settle_after_free(timeout=12.0, interval=.25, calm=4, *, verify=False):
    """Return the settled stats snapshot, optionally verifying that the model cache is gone."""
    end = time.monotonic() + timeout
    last, steady = None, 0
    while time.monotonic() < end:
        try:
            stats = api("/system_stats") or {}
            device = comfy_memory.selected_stats_device(stats.get("devices"), runtime_home)
        except comfy_server.OFFLINE:
            return False
        capacity = gpu_admission.graph_capacity(device)
        free = capacity.get("free_vram_mib")
        if free is None:
            return False
        steady = steady + 1 if last is not None and abs(free - last) < 32 else 0
        if steady >= calm:
            if not verify or capacity["total_vram_mib"] - free <= comfy_memory.COMFY_RESIDUE_MIB:
                return stats
            used = comfy_memory.server_mib(stats)
            if used is None:
                return False
            if used <= comfy_memory.COMFY_RESIDUE_MIB:
                return stats
            steady = 0
        last = free
        time.sleep(interval)
    return False


def graph_peak(entry):
    """Sampled physical memory growth during execution from a verified clean baseline."""
    if (not entry.get("clean_start") or not entry.get("inflight_memory_samples")
            or entry.get("oom_attempts")):
        return None
    peak, baseline = entry.get("peak_vram_mib"), entry.get("initial_vram_mib")
    return peak - baseline if peak is not None and baseline is not None and peak > baseline else None


def record_cold_peak(entry, result):
    peak = graph_peak(entry)
    if peak is not None:
        entry["cold_peak_mib"] = result["cold_peak_mib"] = peak


def render_with_cold_retry(render, free, entry, heartbeat, result, capacity, *, fault_log=None):
    from comfy_sandbox import device_fault

    offset = 0
    if fault_log is not None:
        with contextlib.suppress(OSError):
            offset = fault_log.stat().st_size
    for attempt in range(2):
        try:
            render()
            return
        except (RuntimeError, OSError, HTTPException) as exc:
            if fault := device_fault(exc, fault_log, offset):
                result["device_fault"] = fault
                raise
            diagnosis = entry.get("diagnosis") or {}
            if not fit_rule.is_oom(exc) or diagnosis.get("cause") != "cuda_oom" or entry.get("waiting"):
                raise
            if attempt == 0 and not free():
                raise
            entry.setdefault("oom_attempts", []).append(
                {"prompt_id": entry.pop("prompt_id"), "diagnosis": entry.pop("diagnosis")})
            heartbeat({"prompt_completed": True})
            if attempt:
                result.update(retry_capacity=capacity)


def submit_probe(graph, entry, dest, checkpoint, timeout, heartbeat, cancelled, result, capacity):
    from comfy_sandbox import probe_lane

    entry["endpoint"] = "sandbox"
    try:
        with probe_lane(runtime_home, dest, heartbeat, result) as (server, deadline):
            initial = server.api("/system_stats", timeout=max(.01, min(3, deadline - time.monotonic())))
            entry["clean_start"] = True  # A newly started private worker, with the main cache unloaded.
            comfy_memory.sample(entry, initial, runtime_home)
            compatibility = server.api("/object_info", timeout=max(.01, deadline - time.monotonic()))
            missing = sorted({n["class_type"] for n in graph.values()} - compatibility.keys())
            if missing:
                raise RuntimeError(f"Sandbox is missing nodes: {', '.join(missing)}")
            def render():
                prompt_on(graph, entry, dest, checkpoint, timeout, heartbeat, cancelled, result,
                          server=server, deadline=deadline)

            def free():
                server.api("/free", {"unload_models": True, "free_memory": True},
                           timeout=max(.01, min(15, deadline - time.monotonic())))
                return True  # The sandbox has only this runner's completed prompt.

            render_with_cold_retry(render, free, entry, heartbeat, result, capacity)
            if "retry_capacity" not in result:
                entry["sandbox_completed"] = True
                record_cold_peak(entry, result)
    except BaseException:
        if "prompt_id" in entry:
            entry["sandbox_prompt_id"] = entry.pop("prompt_id")
        entry.pop("waiting", None)
        result.pop("waiting", None)
        raise
    return initial


GONE_LOOK = 2       # seconds between two looks for a prompt that has no history yet
GONE_AFTER = 10     # and how long it has to be missing in a row


def prompt_gone(request, key):
    """Whether ComfyUI answers and knows nothing of this prompt. The queue is read first: a prompt that ends in between is in the
    history then. A server that does not answer says nothing about the prompt."""
    try:
        queue = request("/queue", timeout=5)
        if any(row[1] == key for state in ("queue_running", "queue_pending") for row in queue[state]):
            return False
        return key not in request("/history/" + quote(key, safe=""), timeout=5)
    except (*comfy_server.OFFLINE, KeyError, TypeError):
        return False


def prompt_on(graph, entry, dest, checkpoint, timeout, heartbeat, cancelled, result, *, server=None, deadline=None):
    """POST one graph and wait for it on the leased ComfyUI server."""
    def request(path, body=None, *, timeout=None):
        if server is None:
            if body is not None:
                return api(path, body)
            return api(path, **({"timeout": timeout} if timeout is not None else {}))
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Sandbox render exceeded its lease budget")
        if not server.alive():
            raise RuntimeError("Sandbox server exited during render")
        return server.api(path, body, timeout=min(left, timeout or 45))

    # Save a client UUID even if the server accepts a POST but its response is lost.
    prompt = str(uuid.uuid4())
    try:
        with render_lock(comfy_server.GUARD):
            if server is None and entry.get("clean_start") and any(comfy_server.queue().values()):
                entry["clean_start"] = False  # An outside client arrived before this POST.
            if server is None and entry.get("clean_start") and comfy_server.LOCAL:
                if pid := comfy_server.server_pid(runtime_home, comfy_server.PORT):
                    heartbeat({"ram_server_pid": pid})
            if server is None and comfy_server.LOCAL and gpu_cards.flags():
                gpu_cards.check_server(api("/system_stats"))
            heartbeat({"client_prompt_id": prompt})
            entry.update(prompt_id=prompt, waiting=True)
            checkpoint()
            result["waiting"] = True
            try:
                p = request("/prompt", {"prompt": graph, "client_id": dest.parent.name,
                                        "prompt_id": entry["prompt_id"]})
            except comfy_server.TRANSIENT:
                p = None
        if p is None:
            p = comfy_server.accepted_prompt(request, prompt)
    except comfy_server.PromptError as exc:
        result.pop("waiting")
        entry.pop("prompt_id")
        entry.pop("waiting")
        entry["diagnosis"] = comfy_triage.rejection(exc.payload)
        raise
    if p.get("node_errors"):
        entry["node_error"] = comfy_triage.rejection(p)
    key = entry["prompt_id"] = p["prompt_id"]
    if key != prompt:
        heartbeat({"prompt_id": key})
    event(step=dest.name, queued=key)
    checkpoint()
    started = looked = time.monotonic()
    missing = None          # since when neither the queue nor the history knows the prompt
    while True:
        # Look once more when the time is up. The check below ends the wait.
        left = 45 if timeout is None else max(1, timeout - (time.monotonic() - started))
        h = request("/history/" + quote(key, safe=""), timeout=min(45, left)).get(key)
        try:
            current = request("/system_stats", timeout=max(.001, timeout - (time.monotonic() - started))
                              if timeout is not None else None)
        except comfy_server.OFFLINE:
            current = None
        if current and comfy_memory.sample(entry, current, runtime_home) and not h:
            entry["inflight_memory_samples"] = entry.get("inflight_memory_samples", 0) + 1
        elapsed = time.monotonic() - started
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Sandbox render exceeded its lease budget")
        if h:
            break
        if cancelled.is_set() and comfy_server.prompt_state(key)[0] == "unknown":
            result.pop("waiting")
            entry.pop("waiting")
            raise broker_runner.Cancelled(f"Prompt {key} cancelled")
        if elapsed - (looked - started) >= GONE_LOOK:
            looked = time.monotonic()
            if not prompt_gone(request, key):
                missing = None
            elif missing is None:
                missing = looked
            elif looked - missing >= GONE_AFTER:
                result.pop("waiting")
                entry.pop("waiting")
                raise broker_runner.Cancelled(f"Prompt {key} is gone: ComfyUI has it neither in its queue nor in its history. "
                                              "Someone deleted it there, or ComfyUI was started anew. It counts as cancelled")
        if timeout is not None and elapsed >= timeout:
            raise TimeoutError(f"Wait timed out for {key}. Shared queue not cancelled.")
        time.sleep(.1 if entry.get("clean_start") else .25)
    entry.pop("waiting")
    result.pop("waiting")
    entry["seconds"] = round(elapsed, 2)
    heartbeat({k: entry[k] for k in ("peak_vram_mib", "peak_torch_vram_mib", "seconds") if k in entry})
    if h["status"].get("status_str") != "success":
        error = comfy_triage.history_error(h) or comfy_triage.diagnose("ComfyUI execution failed")
        entry["diagnosis"] = error
        if comfy_triage.interrupted(h):
            raise broker_runner.Cancelled(f"Prompt {key} cancelled while it was drawn")
        raise RuntimeError(f"ComfyUI {key} failed in {error['class_type']} {error['message'][:1400]}")


def place(graph, step, prefix, tag=""):
    """Give the server the files a graph loads and name what it saves. Returns the declared save nodes of a supplied graph."""
    # A supplied graph saves each declared node under its own prefix.
    save_nodes = {str(k): leaf for leaf, k in step["save"].items()} if step["kind"] == "comfygraph" else {}
    for key, node in graph.items():
        inputs = node["inputs"]
        if node["class_type"] in ("LoadImage", "LoadImageMask"):
            with render_lock(comfy_server.GUARD):
                inputs["image"] = stage(inputs["image"], tag)
        if node["class_type"] == "Load3DAdvanced":
            with render_lock(comfy_server.GUARD):
                inputs["model_file"] = stage(inputs["model_file"], tag, model=True)
        if node["class_type"] == "LoadAudio" and save_nodes:
            with render_lock(comfy_server.GUARD):
                inputs["audio"] = stage(inputs["audio"], tag, audio=True)
        if "filename_prefix" in inputs:
            inputs["filename_prefix"] = prefix + (f"-n{supplied_graph.output_tag(key)}" if key in save_nodes else "")
    return save_nodes


def execute(graph, dest, report, checkpoint, catalog, step, manifest, timeout, previous, priority=CALLER_PRIORITY, *, fresh=False):
    # Retries reuse the original graph. Staged paths and output prefixes are per pass.
    graph = copy.deepcopy(graph)
    for node in graph.values():
        value = node["inputs"].get("lora_name")
        if node["class_type"] in comfy_graphs.LORA_LOADERS and isinstance(value, str) and Path(value).is_absolute():
            with render_lock(comfy_server.GUARD):
                node["inputs"]["lora_name"] = stage_lora(value)
    # A future image may have selected a different branch since preflight.
    comfy_graphs.load_nodes((graph,), catalog)
    errors = comfy_graphs.validate_graph(graph, catalog, dest.name)
    if errors:
        report["errors"] = errors[:20]
        raise ValueError(errors[0]["message"])
    n = len(report["graphs"]) + 1
    stem = f"pass-{n:02d}"
    run_id = dest.parent.name
    reuse = None
    if row := next((r for r in previous.unfinished if r["id"] == dest.name), None) if previous else None:
        prior = row.get("graphs", [])
        if n <= len(prior) and prior[n-1].get("prompt_id"):
            old = prior[n-1]
            status = "success" if old.get("sandbox_completed") else comfy_server.prompt_state(old["prompt_id"])[0]
            if status == "success":
                reuse = old
                run_id = old.get("output_run", previous.folder.name)
                if not re.fullmatch("[a-zA-Z0-9_-]+", run_id):
                    raise ValueError("Invalid previous output location")
            elif status != "error":
                raise ValueError(f"Previous prompt {old['prompt_id']} is {status}")
    prefix = f"artpipe/{run_id}/{dest.name}/{stem}"
    if fresh:
        comfy_graphs.fresh_text(graph, prefix)
    save_nodes = place(graph, step, prefix, run_id + "-" if fresh else "")
    write(dest / (stem + ".api.json"), graph)
    batch = step.get("batch_size", 1)
    entry = {"graph": stem + ".api.json", "batch_size": batch, "peak_ram_mib": None, "peak_vram_mib": None}
    report["graphs"].append(entry)
    if reuse:
        saved = local(previous.folder / dest.name / entry["graph"])
        if json.loads(saved.read_text()) != graph:
            raise ValueError("Graph changed since the successful prompt. Cannot reuse its outputs")
        entry.update(reuse, output_run=run_id, reused_from=previous.manifest)
        entry.pop("waiting", None)
        checkpoint()
    else:
        initial = submit(graph, entry, dest, checkpoint, timeout, step, manifest, priority)
    if not comfy_server.SHARED_FILES and not entry.get("endpoint") and not entry.get("mirrored_files"):
        entry["mirrored_files"] = comfy_server.mirror_outputs(entry["prompt_id"], Path(prefix).parent)
    folder = runtime_path(Path("comfyui/output") / Path(prefix).parent)
    if save_nodes:
        return collect_saved(folder, stem, save_nodes, dest)
    files = [
        p
        for p in folder.glob(stem + "*")
        if p.suffix.lower()
        in (".png", ".exr", ".flac", ".wav", ".glb", ".gltf", ".webp", ".mp3", ".ply")
    ]
    if len(files) != batch:
        raise RuntimeError(f"Expected {batch} outputs in {folder}, found {len(files)}")
    leaf = stem + files[0].suffix.lower()
    for source, target in zip(sorted(files), contract.batch_dirs(dest, batch)):
        target.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(runtime_path(source), target / leaf)
    if not reuse and step["kind"] in contract.BATCHED and not profiles.fixed_audio_engine(step):
        profile = profiles.load(profiles.model_id(step))
        comfy_memory.remember(OUT.parents[1], step, profile, initial, entry, manifest)
        fit_rule.record(OUT.parents[1], profiles.model_id(step), profile, initial, ok=True,
                        host_fingerprint=_fit_fingerprint(), peak_vram_mib=entry.get("peak_vram_mib"),
                        initial_vram_mib=entry.get("initial_vram_mib"), peak_ram_mib=entry.get("peak_ram_mib"),
                        manifest=manifest)
    return dest / leaf


_FIT_FP: list = []


def _fit_fingerprint():
    if not _FIT_FP:
        _FIT_FP.append(fit_rule.host_fingerprint_id(OUT.parents[1]))
    return _FIT_FP[0]


def record_oom(step, exc, manifest):
    """A measured out-of-memory failure is fit evidence for this device, server flags and model files."""
    if not fit_rule.is_oom(exc) or step.get("kind") not in contract.BATCHED or profiles.fixed_audio_engine(step):
        return
    try:
        name = profiles.model_id(step)
        fit_rule.record(OUT.parents[1], name, profiles.load(name), api("/system_stats"), ok=False,
                        host_fingerprint=_fit_fingerprint(), manifest=manifest, error=str(exc))
    except Exception:
        pass  # Evidence is best effort; the failure itself is already reported.


def missing_packages(packages):
    return [name for name in packages if importlib.util.find_spec(name) is None]


def can_overlap(step, ready):
    if any(resource not in ("cpu", "blender", "onnx", "kokoro", "qwen-cpu") for resource in steer.resources([step])):
        return False
    for owner, key in contract.paths(step):
        value = owner[key]
        if value.startswith("@") and not artifacts.external(value) and value[1:].partition("/")[0] not in ready:
            return False
    return True


def goes_on(exc, report):
    """Whether steps that do not need a failed one still run: not after a cancel, a wait that ran out or a lost server."""
    waiting = report["graphs"] and report["graphs"][-1].get("waiting")
    return isinstance(exc, Exception) and not (waiting or report.get("cancelled") or broker_runner.cancelled(exc)
                                               or isinstance(exc, ConnectionError))


def needs_any(step, names):
    return any(ref.startswith("@") and not artifacts.external(ref) and ref[1:].partition("/")[0] in names
               for ref in (owner[key] for owner, key in contract.paths(step)))


def record_interruption(state, out, name, stamp):
    import run_cancel

    # After a failure the later steps that do not need the failed one run on, and one of those may be the one at work.
    rows = [*state["steps"][-1:], *reversed(state.get("unpublished", []))]
    row = next((row for row in rows if row["state"] == "running"), rows[0] if rows else None)
    step = None
    if row and row["state"] != "ok" and "error" not in row:
        step = row["id"]
        row["state"] = "interrupted"
    detail = dict(signal=name, time=stamp, step=step)
    asked = run_cancel.asked(out)
    said = "Cancelled with ./art cancel" if asked else f"Runner interrupted by {name}"
    message = f"{said} at {datetime.fromtimestamp(stamp, timezone.utc).isoformat()}"
    if step:
        message += f" during step {step}"
    state.update(state="interrupted", interruption=detail, error=message, **({"cancelled": True} if asked else {}))
    try:
        (out / "error.log").write_text(message + "\n")
    finally:
        write(out / "manifest.json", state)


@contextlib.contextmanager
def run_signals(state, out):
    """Unwind through normal lease and lock cleanup before writing the final checkpoint."""
    received = None

    def interrupt(signum, frame):
        nonlocal received
        if received is None:
            received = signal.Signals(signum).name, time.time()
            raise SystemExit(128 + signum)

    with contextlib.ExitStack() as cleanup:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGTERM", "SIGINT", "SIGHUP"):
                if sig := getattr(signal, name, None):
                    previous = signal.signal(sig, interrupt)
                    cleanup.callback(signal.signal, sig, previous)
        try:
            yield
        finally:
            # A signal may arrive during the final atomic write itself.
            try:
                if received is None:
                    write(out / "manifest.json", state)
            except OSError as exc:
                space_error(exc, state, "the run checkpoint")
                if (out / "manifest.json").is_file():
                    exc.manifest = state["manifest"]
                    exc.strerror = f"{exc.strerror}. Check the last saved step with ./art status {exc.manifest}"
                raise
            finally:
                if received:
                    record_interruption(state, out, *received)


_active_run = contextvars.ContextVar("artpipe_active_run", default=None)


@profiles.validated_profiles()
def run(doc, *, timeout=None, overlap_cpu=False, previous=None, priority=CALLER_PRIORITY, cache=False, fresh=False,
        on_start=None, job_name=None, alone=False, queued_cpu=False):
    from concurrent.futures import ThreadPoolExecutor
    import execution
    import gpu_wait
    import installation
    import step_measure
    import ways

    if timeout is not None and timeout <= 0:
        raise ValueError("--timeout must be positive seconds")

    inspection = []
    overrides, tuned = {}, {}
    bindings = Bindings(ROOT, OUT.parents[1])
    try:
        doc = validate(doc, inspect_media=True, look_overrides=overrides, tuned_overlays=tuned, bindings=bindings)
    except ModuleNotFoundError as exc:
        # Bound images and GLBs need these imports during validation itself.
        if exc.name not in ("PIL", "numpy"):
            raise
        inspection = [exc.name]
        bindings = Bindings(ROOT, OUT.parents[1])
        doc = validate(doc, look_overrides=overrides, tuned_overlays=tuned, bindings=bindings)
    from capabilities.mesh import run as mesh_runner
    from user_extensions import job_requirements

    for step in doc["steps"]:
        mesh_runner.require_ready(step)
    cfg = art_config.load()
    if missing := job_requirements(doc["steps"], cfg):
        return {"ok": False, "error": "Job requires configuration", "needs_config": missing}
    # Keep the brief recoverable with its original automatic choices.
    runtime_steps = [copy.copy(step) for step in doc["steps"]]
    for step in runtime_steps:
        if step["kind"] == "diorama":
            contract.diorama.resolve_fill(step)
    chosen = profiles.selected(runtime_steps)
    weight_locks = locks()
    models = model_registry.Registry(weight_locks)
    pinned = weight_locks
    import job_fit
    ram, ram_floors = {}, {}
    needs_gpu = any(steer.backend(step) != "cpu" or job_fit.needs_card(step) for step in runtime_steps)
    hardware = diagnostic_hardware(None) if needs_gpu else None
    if needs_gpu and comfy_server.LOCAL and not (hardware.get("devices") or []):
        ways.require_card(runtime_steps, hardware, capacity.selections(runtime_steps, pinned, chosen))
    ways.require_ram(runtime_steps, hardware)
    installation.Plan(OUT.parents[1], models, runtime_steps,
                      lambda names: inspection + missing_packages(names)).require()
    if needs_gpu:
        resolution = hardware.get("device_resolution") or {}
        if resolution.get("ok") is False and any(job_fit.needs_card(step, hardware) for step in runtime_steps):
            raise ValueError(resolution["error"])
        costs = capacity.selections(runtime_steps, pinned, chosen)
        ways.require_card(runtime_steps, hardware, costs)
        if os.environ.get("ARTPIPE_CARD_UUID") or broker_runner.share_gpu.get():
            for row in job_fit.rows(runtime_steps, hardware, costs, steer.backend):
                ram[row["id"]] = row.get("ram_reservation_mib", row["ram_mib"])
                ram_floors[row["id"]] = row.get("ram_floor_mib")
    flags = placement.requirements(runtime_steps)
    # Legacy jobs do not need an extra server round trip before the first step.
    explicit = any(
        {"offload", "variant", "weight_dtype"} & j.keys() or name in profiles.BUILTIN_VARIANTS
        or any(f.endswith(".gguf") for f in chosen[name]["files"].values())
        for j, name in profiles.assignments(runtime_steps)
    )
    estimates = capacity.selections(runtime_steps, pinned, chosen) if explicit else []
    if estimates:
        try:
            stats = api("/system_stats")
        except ConnectionRefusedError:
            return {"ok": False, **comfy_server.offline(runtime_steps)}
        warnings = capacity.assess(hardware_info(stats),estimates)
        errors = placement.server_errors(flags, stats)
        if errors:
            raise ValueError(", ".join(errors))
        loaders = steer.loader_specs(runtime_steps, chosen)
        try:
            nodes = api("/object_info")
        except ConnectionRefusedError:
            return {"ok": False, **comfy_server.offline(runtime_steps)}
        missing = sorted({node for node, _ in loaders} - nodes.keys())
        errors = placement.input_errors(loaders, nodes)
        if missing or errors:
            raise ValueError(f"ComfyUI loader requirements unavailable: {missing + errors}")
        if warnings:
            event(capacity_warnings=warnings)
    for step in (s for s in runtime_steps if s.get("kind") == "comfygraph"):
        from capabilities.comfygraph.plan import _graph as _load_comfygraph
        try:
            g = _load_comfygraph(step)
            if g is None and isinstance(step.get("graph"), str) and step["graph"].startswith("@") and (p := _existing_input(bindings, step["graph"])):
                g = supplied_graph.load(p)
            if g is not None:
                supplied_graph.check(g)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{step['id']}: invalid ComfyUI graph: {exc}") from exc
    catalog = {}
    preflight = comfy_graphs.preflight([step for step in runtime_steps
                                       if not (step["kind"] == "mesh" and step.get("loading") == "lean")],
                                      catalog=catalog)
    if not preflight["ok"]:
        return preflight
    reuse = step_cache.Cache(OUT.parents[1]) if cache else None
    sources = {owner[field] for j in doc["steps"] for owner, field in contract.paths(j)
               if not owner[field].startswith("@")}
    source_hashes = {name: source_digest(local(name), OUT.parents[1]) for name in sorted(sources)}
    verifier = model_registry.Verifier(models, OUT.parents[1])
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + secrets.token_hex(4)
    )
    out = local(OUT / run_id)
    if out.parent != OUT:
        raise ValueError("Invalid run directory")
    out.mkdir(parents=True)
    results = {}
    active_card = gpu_cards.current(OUT.parents[1]) if (needs_gpu and comfy_server.LOCAL) else None
    state = {
        "id": run_id,
        # `alone`: the process lives only for this run, so ./art cancel may end it
        "owner": {**broker_runner.owner(), "checkout": str(ROOT), "started": time.time(), **({"alone": True} if alone else {})},
        "state": "running",
        "priority": priority,
        "job_name": doc.get("name") or job_name or (previous.state.get("job_name") if previous else None) or run_id,
        **({"card": active_card} if active_card else {}),
        "job": doc,
        "steps": [],
        "manifest": rel(out / "manifest.json"),
        "weights_lock": sha(WORK / "weights.lock.json"),
        "sdxl_lock": sha(WORK / "sdxl.lock.json"),
        "models": chosen,
        "provenance": {"models": []},
        "sources": source_hashes,
        "source_companions": {name: files for name in sorted(sources)
                              if (files := step_cache.companions(local(name), local))},
    }
    state["voice_lock"] = sha(WORK / "voice.lock.json")
    if any(j["kind"] == "interpolate" for j in doc["steps"]):
        state["rife_lock"] = sha(WORK / "rife.lock.json")
    state["tools"] = execution.fingerprint(Path(__file__).parent, Path(__file__).resolve().parents[2],
                                          workbench=any(registry.hook(step["kind"], "workbench") for step in runtime_steps))
    state["code_sha256"] = step_cache.digest(state["tools"])
    state["config"] = art_config.record(cfg)
    extensions = {j[key]["schema"] + "/" + j[key]["name"]: j[key]
                  for j in doc["steps"] for key in ("named_graph", "adapter_pin") if key in j}
    if extensions:
        state["extensions"] = list(extensions.values())
    if estimates:
        state.update(server_flags=flags, observed_server_flags=placement.observed(stats), capacity_warnings=warnings,
                     estimated_seconds=capacity.estimated_seconds(estimates))

    def checkpoint():
        write(out / "manifest.json", state)

    measurement_home = OUT.parents[1]
    try:
        measurement_broker = Broker(measurement_home)
    except (OSError, sqlite3.Error):
        measurement_broker = None
    identities = dict(zip((step["id"] for step in runtime_steps),
                          step_measure.identities(runtime_steps, steer.backend, measurement_home)))
    step_peak_keys = dict(zip((step["id"] for step in runtime_steps),
                              step_measure.peak_keys(runtime_steps, steer.backend, measurement_home)))
    worker_history = step_measure.worker_history(measurement_home, identities.values())
    # A step that may come from the cache or from an earlier run asks for no card, so none is kept for it.
    followed_by = broker_runner.followers(runtime_steps, steer.backend) if comfy_server.LOCAL and not cache and not previous else {}

    def run_step(j, report, ready):
        from whole_edit import NeedsEditAnswer

        started = time.monotonic()
        try:
            return run_step_with_lease(j, report, ready)
        except NeedsEditAnswer as exc:
            evidence = {leaf: shown(out / j["id"] / leaf)
                        for leaf in ("changes.json", "edit-sheet.png", "sheet.png", "raw_edit.png")
                        if (out / j["id"] / leaf).is_file()}
            error = str(exc)
            if "changes.json" in evidence:
                error += f" Use {evidence['changes.json']} in rejoin."
            report.update(state="failed", error=error, result={}, evidence=evidence,
                          seconds=round(time.monotonic() - started, 3))
            return None

    def run_step_with_lease(j, report, ready):
        scope = run_id + "/" + j["id"]
        identity = identities[j["id"]]
        lease_context = dict(priority=priority, name=state["job_name"], manifest=state["manifest"],
                             step=j["id"], owner=state["owner"])
        if j["id"] in followed_by:
            lease_context["followed_by"] = followed_by[j["id"]]
        if ram.get(j["id"]):
            lease_context["ram_mib"] = ram[j["id"]]
            lease_context["ram_floor_mib"] = ram_floors[j["id"]]
            if j["kind"] == "layerise":
                src_ref = None
                given = str(j.get("input") or "@")
                try:
                    if pair := artifacts.external(given):
                        source = bindings.used[given[1:].partition("/")[0]]
                        suffix, _ = contract.reference(given, bindings.used)
                        src_ref = source["run"].verified_input(pair[1], suffix, j)
                    elif given.startswith("@"):
                        key, sep, _ = given[1:].partition("/")
                        if key in ready:
                            src_ref = ready[key]
                            if sep and (suf := contract.reference(given, bindings.used)[0]):
                                base = out / key
                                cand = local(base / suf)
                                src_ref = cand if cand.is_relative_to(base) else None
                    else:
                        src_ref = local(given)
                except (KeyError, ValueError, FileNotFoundError, OSError):
                    src_ref = None
                lease_context["ram_beside_mib"] = job_fit.layerise_process_mib(src_ref)
        parent_token = _active_run.set((report, checkpoint))
        try:
            with step_measure.record(measurement_broker, scope, identity, report, run_lease=lease_context,
                                     worker_peaks=worker_history.get(identity),
                                     peak_key=step_peak_keys.get(j["id"])) as observation:
                if queued_cpu and not job_fit.needs_card(j):
                    group = steer.backend(j)
                    _, _, estimate = job_fit.declarations(j, group)
                    shape, inputs = json.loads(identity[3])
                    dimensions = {"size", "width", "height", "resolution", "frames", "texture_size"}
                    sized = bool(inputs or dimensions.intersection(shape)) and all(source[0] == "file" for source in inputs)
                    request = {"kind": j["kind"], "model": identity[1],
                               "cpu_work": [step_peak_keys[j["id"]], identity[3], capacity.threads(capacity.available_cpus())],
                               "cpu_sized": sized,
                               "resources": {"ram_mib": estimate}}
                    with broker_runner.cpu(request, priority, home=measurement_home):
                        result = produce_step(j, report, ready)
                else:
                    result = produce_step(j, report, ready)
                graphs = report["graphs"]
                if graphs:
                    observation.warm = graphs[0].get("warm", False)
                for graph in graphs:
                    # Only a graph started after /free and its unload excludes other cached models.
                    # Polling can miss short peaks.
                    if (peak := graph_peak(graph)) is not None:
                        observation.peaks.append(peak)
                    if graph.get("oom_attempts"):
                        observation.fault = "oom"
                observation.skip |= (report.get("cache", {}).get("state") == "hit"
                                     or any(graph.get("reused_from") for graph in graphs))
                return result
        finally:
            _active_run.reset(parent_token)

    def produce_step(j, report, ready):
        name = j["id"]
        dest = out / name
        start = time.monotonic()
        dest.mkdir()

        def resolve(value):
            value = str(value)
            origin = None
            if pair := artifacts.external(value):
                source = bindings.used[value[1:].partition("/")[0]]
                owner = source["run"]
                producer = pair[1]
                suffix, media = contract.reference(value, bindings.used)
                p = owner.verified_input(producer, suffix, j)
                origin = {"run": owner.folder.name, "step": producer, "type": media,
                          "kind": source["kind"], "seed": source["step"].get("seed")}
            elif value.startswith("@"):
                key, sep, suf = value[1:].partition("/")
                if key not in ready:
                    raise ValueError("Missing earlier output " + value)
                p = ready[key]
                if sep and (suf := contract.reference(value, bindings.used)[0]):
                    base = out / key
                    p = local(base / suf)
                    if not p.is_relative_to(base):
                        raise ValueError("invalid relative result " + value)
            else:
                p = local(value)
            if not p.exists():
                raise caller_files.absent(p, value)
            report["inputs"][value] = {
                "path": rel(p),
                "sha256": input_digest(p, OUT.parents[1]),
            }
            if origin:
                prov = owner.done[producer].get("provenance", {})
                report["inputs"][value].update(origin=origin, models=prov.get("models", []))
            elif not p.is_relative_to(out):
                if parent := upstream(p, rel(p)):
                    report["inputs"][value]["models"] = parent["models"]
            return p

        def render(graph):
            if isinstance(j, registry.CPUFill):
                raise ValueError("The input changed after planning the CPU fill. Check the input and plan again.")
            # A surface is conditioned between two matched single-member mesh passes.
            step = dict(j, batch_size=1) if j["kind"] == "mesh" and j.get("batch_size", 1) > 1 else j

            if report.get("cancelled"):         # the step goes on with what it has, and asks for no more
                raise broker_runner.Cancelled(report["cancelled"])
            try:
                return execute(graph, dest, report, checkpoint, catalog, step, state["manifest"], timeout,
                               previous, priority, fresh=fresh)
            except RuntimeError as exc:
                if broker_runner.cancelled(exc):
                    report["cancelled"] = str(exc)
                raise

        # What the step has used of the card so far; the waits between its passes do not count.
        render.card_seconds = lambda: sum(g.get("seconds") or 0 for g in report["graphs"])

        if "look" in j and j["kind"] not in registry.PLUGINS:
            report["look_hash"] = looklock.verify(j, resolve, local)
            report["look_overrides"] = overrides.get(name, [])
        weights = steer.dependencies([j], weight_locks)["files"]
        p, primary = execution.dispatch(j, dest, resolve, render, ROUTE[j["kind"]], report,
                                        state, weights, reuse, write, verifier, checkpoint,
                                        timeout=timeout, priority=priority)
        primary["path"] = rel(p)
        if j["kind"] == "animate":
            import sprites
            primary.setdefault("warnings", []).extend(sprites.warnings(j, dest))
        if j["kind"] == "looklock":
            j["look_hash"] = report["look_hash"] = json.loads(p.read_text(encoding="utf-8"))["look_hash"]
        if name in overrides:
            primary.setdefault("warnings", []).append("Look overrides: " + ", ".join(overrides[name]))
        if (doc.get("briefs") or {}).get(name, {}).get("goal") == "pixel":
            size = [j["size"]] * 2 if isinstance(j.get("size"), int) else j.get("size")
            primary.setdefault("warnings", []).append(steer.PIXEL_NOTE.format("{} x {} px ".format(*size) if size else ""))
        if note := tuned.get(name, {}).get("warning"):
            primary.setdefault("warnings", []).append(note)
        if j["kind"] in rigging.FIELDS or (j["kind"] == "textmotion" and j.get("rig")):
            primary.setdefault("warnings", []).extend(rigging.warnings(dest))
        if j["kind"] == "layeredge" and (dest / "edges.json").is_file():
            primary.setdefault("warnings", []).extend(json.loads((dest / "edges.json").read_text()).get("warnings", ()))
        if j["kind"] == "cutout" or j.get("cutout"):
            import cutout
            primary.setdefault("warnings", []).extend(cutout.warnings(dest, rim_walk=j.get("rim_walk", False)))
            if j["kind"] == "cutout" and (shape_file := p.with_name("cutout.json")).is_file():
                shape = json.loads(shape_file.read_text(encoding="utf-8"))
                primary["alpha_shape"] = {key: shape[key] for key in ("holes", "touches_border") if key in shape}
        if j["kind"] == "vid2sheet":
            info = json.loads(p.read_text(encoding="utf-8"))
            primary["anchor_mode"] = info["anchor_mode"]
            primary.setdefault("warnings", []).extend(info.get("warnings", ()))
        if j["kind"] == "tile":
            import tile_redraw
            primary.setdefault("warnings", []).extend(tile_redraw.warnings(dest))
        if j["kind"] == "qacheck":
            import qacheck
            primary.setdefault("warnings", []).extend(qacheck.hints(dest))
        if j["kind"] == "pose":
            import pose_check
            primary.setdefault("warnings", []).extend(pose_check.warnings(dest))
        if j["kind"] == "repaint" or j["kind"] in profiles.REPAIR:
            import repaint
            primary.setdefault("warnings", []).extend(repaint.warnings(dest))
        if j["kind"] == "edit":
            import edit_recipe
            if note := edit_recipe.unmasked_warning(j):
                primary.setdefault("warnings", []).append(note)
            if j.get("keep_unchanged"):
                import edit_drafts
                batch_count = 1 if edit_drafts.draws(j) else j.get("batch_size", 1)
                for index, folder in enumerate(contract.batch_dirs(dest, batch_count), 1):
                    chg_doc = json.loads((folder / "changes.json").read_text(encoding="utf-8"))
                    prefix = f"Take {index}: " if batch_count > 1 else ""
                    if retry := chg_doc.get("retry_removal"):
                        primary["retry_removal"] = retry
                    primary.setdefault("warnings", []).extend(prefix + note for note in chg_doc.get("warnings", ()))
        if j["kind"] == "upscale":
            import upscale
            primary.setdefault("warnings", []).extend(upscale.warnings(dest))
        if j["kind"] == "recolour":
            import recolour
            primary.setdefault("warnings", []).extend(recolour.warnings(dest))
        recolors = j.get("recolor")
        color = j.get("color")
        if not color and isinstance(recolors, list) and len(recolors) == 1 and isinstance(recolors[0], dict):
            color = recolors[0].get("color")
        if isinstance(j.get("input"), str) and (comparison := health.picture_change(resolve(j["input"]), p, color=color)) is not None:
            primary["comparison"] = comparison
            if comparison.get("changed_pixels") == 0:
                primary.setdefault("warnings", []).insert(0, health.SAME.format(j["input"]))
        if j["kind"] == "layerise":
            primary["review_pending"] = bool(layer_stops.pending(dest))
        if j["kind"] == "depth":
            primary.setdefault("warnings", []).extend(depth_map.warnings(dest))
        if j["kind"] == "pixelize":
            import pixelize
            primary.setdefault("warnings", []).extend(pixelize.warnings(dest))
        if j["kind"] == "multiview":
            primary.setdefault("warnings", []).extend(contract.multiview.warnings(dest))
        if j["kind"] in ("mesh", "meshprep"):
            for folder in contract.batch_dirs(dest, j.get("batch_size", 1)):
                import spatial
                primary.setdefault("warnings", []).extend(spatial.mesh_warnings(folder))
            if j["kind"] == "mesh":
                import mesh_views
                if note := mesh_views.single_view_warning(j):
                    primary.setdefault("warnings", []).append(note)
        if j["kind"] == "shadowproxy":
            primary.setdefault("warnings", []).extend(json.loads((dest / "shadowproxy.json").read_text())["warnings"])
        if j["kind"] == "video":
            import film_subject
            primary.setdefault("warnings", []).extend(film_subject.warnings(dest))
        if j["kind"] == "vfx3d":
            import vfx3d
            primary.setdefault("warnings", []).extend(vfx3d.warnings(j))
        if j["kind"] == "dirsprite":
            if ranges := contract.dirsprite.sample_ranges(j, dest):
                primary["sample_ranges"] = ranges
        if j["kind"] == "dircheck":
            import dircheck
            primary.setdefault("warnings", []).extend(dircheck.warnings(dest))
        if j["kind"] == "litsprite":
            import litsprite
            primary.setdefault("warnings", []).extend(litsprite.warnings(dest))
        if j["kind"] == "rig":
            primary["binding"] = rigging.check_binding(dest)
        if needs_gpu and j["kind"] in ("edit", "layerwork", "layerfill", "layerise", "comfygraph"):
            import removal_drafts
            dev_mib = (((hardware or {}).get("device_resolution") or {}).get("device") or {}).get("vram_mib")
            if dev_mib is None and hardware:
                dev = next((d for d in (hardware.get("devices") or ()) if d.get("type") == "cuda" and d.get("vram_total")), None)
                dev_mib = int(dev["vram_total"]) // 2**20 if dev else None
            if note := removal_drafts.step_small_card_note(j, dev_mib):
                if note not in (notes := primary.setdefault("warnings", [])):
                    notes.append(note)
        import edit_drafts
        if j.get("batch_size", 1) > 1 and not edit_drafts.draws(j):
            report["batch"] = [primary]
            for folder in contract.batch_dirs(dest, j["batch_size"]):
                if folder != dest:
                    member = folder / p.name
                    info = acceptance.Gates(j, report).inspect(member, leaf=member.relative_to(dest).as_posix())
                    report["batch"].append({**info, "path": rel(member)})
        report.update(
            result=primary,
            files=inventory(dest, primary, p),
            seconds=round(time.monotonic() - start, 3),
        )
        answer = primary.get("answer")
        refused = answer and registry.hook(j["kind"], "workbench") and answer.get("done") is False
        available, declared = report, bindings.used[name]["outputs"]
        if refused:
            # Keep all hashes for inspection. Only name individual, nonempty partial files.
            files = {leaf: digest for leaf, digest in report["files"].items() if (dest / leaf).stat().st_size}
            available = {**report, "files": files}
            declared = {leaf: media for leaf, media in declared.items() if media != "directory"}
        report["outputs"] = artifacts.recorded(j, available, declared)
        # Keep the refusal and any partial files, but never give dependants a missing product.
        if refused:
            report.update(state="failed", error=f"{answer['why']} {answer['next']}",
                          evidence={leaf: shown(dest / leaf) for leaf in ("answer.json", "evidence.json")})
            return None
        report["state"] = "ok"
        return p

    def new_report(j):
        report = {"id": j["id"], "inputs": {}, "graphs": [], "state": "running",
                  "outputs": bindings.used[j["id"]]["named"]}
        if costs := [row for row, _ in estimates if row["id"] == j["id"]]:
            report["costs"] = costs
        return report

    def finish_others(steps, failed, background):
        """After `failed`, run every later step that does not need it. Recovery finds them beside the unbroken history.

        Returns what to say about them, and (step, row, error) when a cancel, a wait or a lost server ends the run among them."""
        lost, made, wrong, ended = {failed}, [], [], None
        for index, step in enumerate(steps):
            name = step["id"]
            if needs_any(step, lost):
                lost.add(name)
                continue
            row, future = background.pop(name, (None, None))
            row = row or new_report(step)
            state.setdefault("unpublished", []).append(row)
            checkpoint()
            try:
                result = future.result() if future else run_step(step, row, results)
            except Exception as exc:
                row.update(state="failed", error=str(exc))
                if not goes_on(exc, row):
                    ended = step, row, exc
                    break
                lost.add(name)
                wrong.append(f"{name} failed too: {exc}")
            else:
                if result is None:
                    lost.add(name)
                    wrong.append(f"{name} needs an answer: {row['error']}")
                    checkpoint()
                    continue
                results[name] = result
                made.append(name)
                event(step=name, result=shown(result))
                if stop := row.get("cancelled"):
                    if parent is not None:
                        parent[0]["cancelled"] = stop
                    left = []
                    for other in steps[index + 1:]:
                        (lost.add if needs_any(other, lost) else left.append)(other["id"])
                    if left:
                        checkpoint()
                        ended = step, {"graphs": []}, broker_runner.Cancelled(
                            f"{stop}. {name} keeps what was drawn before that. Not started: {', '.join(left)}")
                        break
            checkpoint()
        return "".join([f"\nMade all the same, as they do not need {failed}: {', '.join(made)}." if made else "", *("\n" + line for line in wrong)]), ended

    with broker_runner.place(measurement_home, followed_by), run_signals(state, out), gpu_wait.watch(measurement_home, run_id, runtime_steps, event):
        checkpoint()
        parent = _active_run.get()
        if parent is not None:
            parent_report, parent_checkpoint = parent
            parent_report["inner_run"] = run_id
            parent_checkpoint()
        flow.carry(doc, run_id, lambda name: Run(ROOT, name, OUT.parents[1]))
        if on_start is not None:
            on_start(state["manifest"])
        trace_run(out / "manifest.json", overlap_cpu)
        event(manifest=shown(out / "manifest.json"), next=status_command(state["manifest"]))
        steps = runtime_steps
        background = {}
        unanswered = {}
        report = {"graphs": []}     # a run can fail before its first step has a report
        others = ""
        try:
            # A CPU worker writes only its own destination and unpublished report.
            # Publish in job order so recovery always sees a complete prefix.
            with contextlib.redirect_stdout(sys.stderr), ThreadPoolExecutor(max_workers=1) as pool:
                for index, j in enumerate(steps):
                    name = j["id"]
                    blocked = [
                        value[1:].partition("/")[0] for owner, key in contract.paths(j)
                        if (value := owner[key]).startswith("@") and not artifacts.external(value)
                        and value[1:].partition("/")[0] in unanswered
                    ]
                    if blocked:
                        error = f"Needs the result of {', '.join(dict.fromkeys(blocked))}."
                        state["steps"].append({**new_report(j), "state": "skipped", "error": error, "result": {}})
                        unanswered[name] = error
                        checkpoint()
                        continue
                    if name in background:
                        report, future = background.pop(name)
                        state["steps"].append(report)
                    else:
                        future = None
                        report = new_report(j)
                        state["steps"].append(report)
                        checkpoint()
                        if overlap_cpu and not background and j["kind"] != "layerise" and any(
                                r.startswith("comfy/") for r in steer.resources([j])):
                            for other in steps[index+1:]:
                                if can_overlap(other, results):
                                    pending = new_report(other)
                                    background[other["id"]] = pending, pool.submit(run_step, other, pending, results.copy())
                                    event(step=name, overlapping_cpu=other["id"])
                                    break
                    p = ended = None
                    try:
                        p = future.result() if future else run_step(j, report, results)
                    except Exception as exc:
                        if goes_on(exc, report):
                            report.update(state="failed", error=str(exc))
                            others, ended = finish_others(steps[index + 1:], name, background)
                            if ended:
                                others = f"\nBefore that {name} failed: {exc}" + others
                        if not ended:
                            raise
                    if ended:       # the run ends as this later step did. Raised out here, so that its error keeps its own cause
                        j, report, stopped = ended
                        raise stopped
                    if p is None:
                        unanswered[name] = report["error"]
                        event(step=name, error=report["error"])
                        checkpoint()
                        continue
                    results[name] = p
                    evidence = health.measured(report["result"], j["kind"])
                    event(step=name, result=shown(p), **({"measured": evidence, "review_required": True} if evidence else {}))
                    checkpoint()
                    if report["result"].get("review_pending"):
                        state.update(state="needs_review", review_step=name)
                        break
                    if stop := report.get("cancelled"):
                        if parent is not None:
                            parent[0]["cancelled"] = stop
                        if later := len(steps) - index - 1:
                            report = {"graphs": []}     # the step itself is done, with what was drawn before
                            raise broker_runner.Cancelled(f"{stop}. {name} keeps what was drawn before that. Not started: {later} later step{'s' if later > 1 else ''}")
            if state["state"] == "needs_review" and background:
                state.setdefault("unpublished", []).extend(row for row, _ in background.values())
            if state["state"] != "needs_review":
                unchanged = next((row["id"] for row in state["steps"]
                                  if (row.get("result") or {}).get("comparison", {}).get("changed_pixels") == 0), None)
                state["state"] = "failed" if unanswered else "unchanged" if unchanged else "ok"
                if unchanged and not unanswered:
                    state["review_step"] = unchanged
            if unanswered:
                state["error"] = next(iter(unanswered.values()))
        except BaseException as exc:
            if background:
                state.setdefault("unpublished", []).extend(row for row, _ in background.values())
            if not isinstance(exc, Exception):
                raise
            waiting = report["graphs"] and report["graphs"][-1].get("waiting")
            if not waiting and "j" in locals():
                record_oom(j, exc, state.get("manifest"))
            report["state"] = "waiting" if waiting else "failed"
            said = caller_files.explain(j, local, exc) if not waiting and "j" in locals() else str(exc)
            said += others
            state.update(state=report["state"], error=said)
            if stop := bool(broker_runner.cancelled(exc) or report.get("cancelled")):
                state["cancelled"] = True
                if parent is not None:
                    parent[0]["cancelled"] = said
            if getattr(exc, "codes", None):
                state["codes"] = exc.codes
            rejected = isinstance(exc, acceptance.Rejected)
            (out / "error.log").write_text(said + "\n" if rejected else traceback.format_exc())
            if not report["graphs"] and "errors" not in report:
                refused = isinstance(exc, ConnectionRefusedError) and "j" in locals() and any(
                    r.startswith("comfy/") for r in steer.resources([j]))
                reason = comfy_server.offline([j])["error"] if refused else said
                failure = (broker_runner.Cancelled if stop else RuntimeError)(reason if rejected else f"{reason} (see {shown(out / 'error.log')})")
                failure.manifest = shown(out / "manifest.json")
                failure.next = status_command(state["manifest"], wait=False)
                failure.code = "acceptance_failed" if rejected else "execution_failed"
                raise failure from (None if rejected else exc)
            failed = {"ok": False, "state": state["state"], "error": said, "manifest": shown(out / "manifest.json"),
                      "next": status_command(state["manifest"], wait=bool(waiting)),
                      **({"card": active_card} if active_card else {}),
                      **({"cancelled": True} if stop else {})}
            if waiting:
                failed["prompt_id"] = report["graphs"][-1]["prompt_id"]
            if "errors" in report:
                failed["errors"] = report["errors"]
            if report["graphs"] and "diagnosis" in report["graphs"][-1]:
                failed["diagnosis"] = report["graphs"][-1]["diagnosis"]
            return failed
        finally:
            import lease_ram

            lease_ram.trim_host_ram()
            if parent is not None:
                parent_report, parent_checkpoint = parent
                if parent_report.get("inner_run") == run_id and state["state"] == "ok":
                    parent_report.pop("inner_run", None)
                    parent_checkpoint()
    carried = [bindings.origin(name, pin).done[name] for name, pin in doc.get("carried", {}).items()]
    binding = {r["id"]: r["result"]["binding"] for r in state["steps"] if "binding" in r["result"]}
    found = {r["id"]: r["result"]["warnings"] for r in state["steps"] if r["result"].get("warnings")}
    ranges = {r["id"]: r["result"]["sample_ranges"] for r in carried + state["steps"] if r["result"].get("sample_ranges")}
    gone = steer.finishing.left_out(doc.get("briefs"), doc["steps"])
    picture = flow.block(doc["steps"], run=run_id, rows={row["id"]: row for row in state["steps"]}, find=picture_recipes())
    stands = layer_stops.of_folder(out, [s["id"] for s in doc["steps"] if s["kind"] == "layerise"])
    return {
        **({"stands": stands} if stands else {}),
        "ok": not unanswered and state["state"] != "unchanged",
        **({"state": state["state"]} if state["state"] in ("needs_review", "unchanged") else {}),
        **({"state": "failed", "error": state["error"], "errors": unanswered} if unanswered else {}),
        "manifest": shown(out / "manifest.json"),
        "next": status_command(state["manifest"], wait=False),
        **({"card": active_card} if active_card else {}),
        **({"picture": picture} if picture else {}),
        **({"binding": binding} if binding else {}),
        **({"sample_ranges": ranges} if ranges else {}),
        "results": {k: shown(v) for k, v in results.items()},
        **({"answers": answers} if (answers := {r["id"]: r["result"]["answer"]
                                               for r in carried + state["steps"] if "answer" in r["result"]}) else {}),
        "health": health.brief(carried + state["steps"]),
        "batches": {r["id"]: [shown(item["path"]) for item in r["batch"]] for r in state["steps"] if "batch" in r},
        "warnings": {key: [*found.get(key, ()), *([gone[key]] if key in gone else ())] for key in dict.fromkeys([*found, *gone])},
    }


def locks():
    return model_registry.load_locks(WORK)


def hardware_info(stats):
    return probe.enrich_hardware(runtime_home, host_info.inventory(runtime_home, stats), stats)


def diagnostic_hardware(stats, budget=None):
    from diagnostics import Budget

    try:
        return (budget or Budget()).call(hardware_info, stats)
    except TimeoutError:
        result = probe.enrich_hardware(runtime_home, host_info.inventory(runtime_home, stats), stats,
                                       scan_nvidia=False)
        return {**result, "hardware_probe": "hardware_probe_timeout"}


def compact_description(kind, schema, *, hidden=None):
    import ways
    detail = steer.describe(kind, schema, hidden=hidden)
    if kind == "animate":
        detail["types"]["pixel_exact"] = "bool"
    if kind == "interpolate":
        detail["rife"] = contract.interpolate.rife_status(runtime_home)
    keep = ("limitations", "required", "fields", "types", "defaults", "nested", "conditions", "default_engine", "choose_model", "tested", "engines",
            "aliases", "engine_if_set", "implicit_skeleton", "mask", "prompt_facts",
            "mode_prompt", "help", "controlnets", "options", "acestep", "alias_for", "brief_defaults", "hard_construction", "rife")
    detail = {key: detail[key] for key in keep if key in detail}
    if rows := ways.table(kind) or ways.aims(kind):
        detail.pop("engines", None)     # one source: the route names each way, its cost and doctor's verdict
        detail["ways"] = [ways.label(row) if "good" in row else f"{row['when']}: ./art route {row['route']}" for row in rows]
        detail["choose"] = f"./art route {kind}"
    return detail


def compact_doctor(info):
    fields = ("ok", "not_ok", "server", "available_memory", "runnability", "estimated_seconds", "estimate_basis", "timing",
              "fix_cmd", "missing_or_changed", "python", "input_errors", "flag_errors", "missing_nodes",
              "server_error", "start_cmd", "server_probe", "device_error", "storage_error", "storage_notice", "hardware_probe",
              "render_lock", "broker_queue", "queue", "needs_config", "config_problems", "graph_nodes_missing",
              "endpoint_metering", "rife", "warnings", "model_paths_restart", "model_compatibility_errors")
    report = {k: info[k] for k in fields if k in info and (k == "ok" or info[k])}
    if (info.get("comfy_env") or {}).get("ok") is not True and info.get("comfy_env"):
        report["comfy_env"] = info["comfy_env"]  # drift or a probe timeout also sets ok=false
    if "download_bytes" in info.get("install_plan", {}):
        report["download_bytes"] = info["install_plan"]["download_bytes"]
    if cmd := info.get("install_plan", {}).get("setup_fix_cmd"):
        report["setup_fix_cmd"] = cmd
    if note := info.get("install_plan", {}).get("system_packages"):
        report["system_packages"] = note
    if missing := info.get("install_plan", {}).get("model_needs"):
        report["model_needs"] = missing
    report["details"] = "./art doctor --full"
    return report


def doctor_action(info, args, job, details):
    from installation import prerequisite_action

    if command := info.get("next") or (info.get("device_error") or {}).get("fix_cmd"):
        return {"next": command}
    if info.get("needs_config") or any(problem.get("severity") != "fact" for problem in info.get("config_problems", ())):
        return {"next": "./art config --offline"}
    install = info.get("install_plan", {})
    if prerequisite := prerequisite_action(info, install.get("setup_fix_cmd")):
        return prerequisite
    if packages := install.get("system_packages"):
        return {"action": "install_system_packages", "message": packages}
    if args.run:
        return {"next": shlex.join(["./art", "status", args.run])}
    source = ["--job", job] if job else args.plan or []
    if source and (install.get("download_bytes") or str(info.get("fix_cmd", "")).startswith("./art install ")):
        return {"next": shlex.join(["./art", "install", "--dry-run", *source])}
    if start := info.get("start_cmd"):
        if job:
            return {"next": shlex.join(["./art", "comfy", "start", "--job", job])}
        if start == "./art comfy start":
            return {"next": start}
        return {"next": shlex.join(["./art", "describe", *(args.plan or ())]),
                "message": "Plan a concrete job to select the server's required launch settings."}
    if command := info.get("fix_cmd"):
        words = shlex.split(command)
        if words and words[0] == "./art" and "&&" not in words:
            return {"next": command}
    if info["ok"]:
        if job:
            return {"next": shlex.join(["./art", "run", job, "--detach"])}
        if args.plan and len(args.plan) == 1:
            return {"next": shlex.join(["./art", "describe", args.plan[0]])}
    return {} if args.full else {"next": details}


def scoped_doctor(info, args):
    job = args.job
    if job and job.lstrip().startswith("{") and len(job.encode()) > 800:
        job = "-"
    scope = (["--job", job] if job else ["--run", args.run] if args.run else ["--plan", *args.plan])
    details = shlex.join(["./art", "doctor", *scope, "--full", *(["--verify"] if args.verify else [])])
    report = dict(info) if args.full else {**compact_doctor(info), "details": details}
    report.update(doctor_action(info, args, job, details))
    if job == "-":
        report["input"] = "For commands with -, pass the same job JSON on standard input."
    return report


def comfy_cache(stats=None, queue=None, *, report=None):
    """MiB of models an idle local ComfyUI holds and gives back on demand; None when unknown or busy."""
    from diagnostics import Budget, remaining

    if not comfy_server.LOCAL:
        return None

    def probe_cache():
        system = stats or api("/system_stats", timeout=remaining(2))
        gpu_cards.check_server(system)
        counts = queue
        if counts is None:
            raw = api("/queue", timeout=remaining(2))
            counts = {k: len(raw["queue_" + k]) for k in ("running", "pending")}
        if report is not None:
            report["queue"] = counts
        process = comfy_server._process(comfy_server._record())
        if process is None:
            return None
        return comfy_memory.cached_mib(system, counts, includes_pool=bool(stats), expected_pid=process.pid)

    try:
        return Budget().call(probe_cache)
    except Exception:
        return None


def card_load():
    """What other Artpipe jobs do on the card now, in one line, or None when it is free."""
    from broker import WAIT_CARD, waiting
    if not (active := holder(runtime_home / "data/artpipe/render.lock")):
        return None
    count = waiting(runtime_home)
    return "card busy" + (f", {count} {WAIT_CARD}" if count else "") + "; a new job queues"


SHORT_ROUTE = ("ok", "goal", "read_first", "eyes", "limitations", "main_block", "fixed", "steps", "required", "optional", "guides", "alias_for", "engine_if_set",
               "modes", "brief", "examples", "input_hint", "moving_parts", "start", "longer_films", "next_steps", "outputs", "bundle")


def routes_for_host(goals, full=False):
    """A goal's example with every way to reach it and doctor's verdict for this machine."""
    if not goals:
        return steer.route(None, KINDS, ROUTE)
    if len(goals) == 1 and goals[0].strip().lower() in flow.WISHES:
        return flow.route(goals[0].strip().lower())
    import installation
    import job_fit
    import choice
    import route_fields
    import ways

    answers = [steer.route(goal, KINDS, ROUTE) for goal in goals]
    routes = {answer["goal"] if answer["ok"] else goal: answer for goal, answer in zip(goals, answers)}
    defaults = {goal: installation.resolve_methods(steer.expand(info["brief"])["steps"]) if "recipe" in info
                else info["job"]["steps"] if registry.hook(goal, "workbench") else installation.defaults([goal])
                for goal, info in routes.items() if info["ok"] and not info.get("missing_kinds")}
    if not defaults:
        return next(iter(routes.values())) if len(goals) == 1 else {"ok": True, "routes": routes}
    hardware = diagnostic_hardware(None)
    load = card_load()
    cache = comfy_cache() if not load and any(job_fit.reclaims(steps, steer.backend) for steps in defaults.values()) else None
    pinned = locks()
    judge = ways.Judge(runtime_home, hardware, pinned, model_registry.Registry(pinned), missing_packages,
                       cache=cache, idle=bool(load))
    card = ((hardware.get("device_resolution") or {}).get("device") or {}).get("vram_mib")
    for goal, steps in defaults.items():
        info = routes[goal]
        if not full and registry.hook(goal, "workbench"):
            from workbench_jobs import brief, input_fault

            step = steps[0]
            verdict, inventory = judge(step)
            if fault := input_fault(step, lambda _: None):
                verdict = {"verdict": "here", "reason": fault}
            routes[goal] = {"ok": True, "goal": goal, "brief": info["brief"], **brief(goal),
                            **({"input_hint": info["input_hint"]} if "input_hint" in info else {}),
                            "verdict": verdict["verdict"],
                            **({"reason": verdict["reason"]} if verdict.get("reason") else {}),
                            **({"download_bytes": inventory.download} if inventory.download else {}),
                            "describe": f"./art describe {goal}", "guide": info["guides"][0],
                            "next": "Replace $ names with paths and pass the brief JSON to ./art plan --save NAME.",
                            "check": "./art doctor --job JOB"}
            continue
        chain = "recipe" in info
        if not full and chain:
            options = info["optional"]
            info = {key: info[key] for key in (*SHORT_ROUTE, "missing_kinds", "description", "delivery", "recipe", "review", "overrides") if key in info}
            overrides = steer.chain_recipes.first_overrides(goal)
            info["optional"] = {"seed": "int", "overrides": "step ID -> fields object; omit unchanged steps"}
            if "airnoise" in options:
                info["optional"]["airnoise"] = "wind | room"
            if overrides:
                info["override_examples"] = overrides
        elif not full:
            first = steer.FLOWS.get(goal, (goal,))[0]
            schema = steer.describe(first, contract.describe(deprecations={first})[first])
            info = {key: info[key] for key in SHORT_ROUTE if key in info}
            info["optional"] = route_fields.pick(info, first, schema)
            if goal == "video":
                info["start"] = ("Existing picture: use input and prompt only. Omit start and picture. "
                                 "From words: omit input; start=words skips generating a first frame.")
        if not full or goal in flow.PICTURE_GOALS:
            info = flow.opened(goal, info)
        elif goal in flow.GOALS:
            stage = flow.opened(goal, {})
            info.update({key: stage[key] for key in ("settings", "public_workflows", "engine_limits") if key in stage})
        elif chain and (overrides := steer.chain_recipes.first_overrides(goal)):
            info["override_examples"] = overrides
        routes[goal] = info
        info["machine"] = {"card": ways.size(card) if card else "none", "ram": ways.size(hardware.get("ram_mib") or 0),
                           **({"load": load} if load else {})}
        rife = contract.interpolate.rife_status(runtime_home) if any(s["kind"] == "interpolate" for s in steps) else None
        if rife is not None:
            info["rife"] = rife
        if len(steps) > 1:
            info.update(ways.whole(steps, judge))
        if not chain:
            main = steps[ways.main_step(goal, steps)]
            if len(steps) > 1:
                info["main_step"] = main["id"]
            if aims := ways.aims(main["kind"]):
                info["aims"] = aims
            info["ways"], brief = ways.rows(goal, steps, judge, full=full)
            if choice.generates(main):
                if "brief" in info:
                    info["brief"] = choice.open_brief(info["brief"], ways.where(goal, main) or ())
                info["order"] = choice.ORDER
                info["choose"] = "Write the fields of one set into the brief, next to goal, with a value from liked for each setting. Other values run too."
                info["hard_construction"] = choice.construction_report()
            elif main["kind"] in choice.REPAIRS:
                info["model"] = choice.OWN
            if not choice.generates(main) and len(steps) == 1:
                sample = next((way for way in info["ways"] if way.get("example")), info["ways"][0])
                info["download_bytes"] = sample["download_bytes"]
            if rife is not None and main["kind"] == "interpolate" and len(info["ways"]) == 1:
                info["ways"][0]["rife_installed"] = rife["rife_installed"]
                info["ways"][0]["fallback"] = rife["fallback"]
            if "commercial" not in info and len(info["ways"]) == 1 and "commercial" in info["ways"][0]:
                info["commercial"] = info["ways"][0]["commercial"]
            if brief:
                info["also_possible"] = brief
            if see := ways.neighbours(goal):
                info["for_other_wishes"] = see
        if lines := ways.choices(goal, steps):
            info["other_choices"] = lines
        if full:
            info["host"] = {"memory": job_fit.availability(hardware, cache)}
        else:
            info["more"] = f"./art route {goal} --full"
        info["check"] = "./art doctor --job JOB"
    return next(iter(routes.values())) if len(goals) == 1 else {"ok": True, "routes": routes}


def route_command(goals, original, full, way):
    """Only interpret menu replies after the caller explicitly supplies --for."""
    import first_order
    import route_fields

    if way is not None and len(goals) != 1:
        raise ValueError("Use ./art route GOAL --way N with one goal")
    if original is not None and not goals:
        raise ValueError("Use ./art route CHOICE [CHOICE ...] --for GOAL")
    hidden = held.names()
    named = ROUTE.keys() | steer.FLOWS.keys() | steer.chain_recipes.RECIPES.keys() | set(flow.WISHES)
    if not goals:
        return routes_for_host([], full=True) if full else first_order.menu(ROUTE, hidden)

    selected = []
    for request in goals:
        if request in named and (original is None or request not in hidden):
            selected.append(request)
        elif key := first_order.match_name(request, ROUTE, hidden):
            label = request.strip().casefold()
            selected.append(label if label in first_order.CATEGORIES else key)
        elif original is not None:
            choice = first_order.menu_choice(request, ROUTE, hidden)
            if isinstance(choice, dict):
                if len(goals) > 1:
                    choice["position"] = len(selected) + 1
                return first_order.unassigned(choice, original)
            selected.append(choice)
        else:
            if way is not None and len(request.split()) == 1:
                # Keep a misspelled goal's correction ahead of a bad way number.
                correction = steer.unknown_goal(request)
                if correction.fix_cmd.startswith("./art route "):
                    raise correction
            reply = first_order.menu(ROUTE, hidden)
            if full and len(goals) == 1:
                # A linked example is optional guidance, never a selected order.
                if linked := steer.multi_route.match(request, held.offered(ROUTE, hidden)):
                    reply.update({key: linked[key] for key in ("goals", "example", "guides")})
            return reply

    if original is None:
        held.refuse(selected)
        for name in selected:
            if name in held.INNER and name in hidden:
                raise ValueError(held.INNER[name])

    number = None
    if way is not None:
        try:
            number = int(way)
        except ValueError as exc:
            error = ValueError("Use a whole number for --way, such as 2.")
            error.fix_cmd = shlex.join(["./art", "route", selected[0]])
            raise error from exc

    def resolve(names):
        if len(names) == 1:
            request = names[0]
            if request not in named:
                order = first_order.match(request, ROUTE, hidden)
                return first_order.route(order, choice_judge, request=request, full=full, way=number)
        if not full and number is None and all(registry.hook(name, "workbench") for name in names):
            return routes_for_host(names, full=False)
        result = routes_for_host(names, full=True)
        if number is not None:
            return route_fields.one_way(result, number)

        def quick(info):
            return route_fields.quick_route(flow.opened(info.get("goal"), info) if info["ok"] else info)

        if "routes" in result:
            if full:
                return result
            return {**result, "routes": {goal: quick(info) for goal, info in result["routes"].items()}}
        reply = result if full else quick(result)
        # Keep the starter's editable inputs alongside the catalogue's original
        # way numbers. Full named lookups still expose the canonical example.
        if not full or original is not None:
            if order := first_order.match(names[0], ROUTE, hidden):
                reply.update(brief=order.brief(), review=order.review)
                if order.help:
                    reply["hint"] = order.help
                reply.pop("plan", None)
            elif original is not None and "brief" in result:
                reply["brief"] = result["brief"]
        return reply

    def selection(name):
        return {**resolve([name]), "choice": first_order.CATEGORIES.get(name, name)}

    if original is None and all(name in named for name in selected):
        return resolve(selected)
    if len(selected) > 1:
        # A list keeps repeated jobs and templates sharing the same underlying goal.
        jobs = [selection(name) for name in selected]
        return first_order.unassigned({"ok": all(job["ok"] for job in jobs), "jobs": jobs}, original)
    return first_order.unassigned(selection(selected[0]), original)


def input_finder(bindings):
    """Path of an input that exists before the run. None for a later step's output or an unbound $name."""
    def find(value):
        try:
            path = bindings.bind(value) or (None if value.startswith(("@", "$")) else local(value))
        except (OSError, ValueError):
            return None     # an old run's source may be gone
        return path if path and (path.is_file() or path.is_dir()) else None
    return find


ADDS_WORDS = ("edit", "pose", "repaint", *profiles.REPAIR)     # steps whose prompt Artpipe may add to; the plan shows it


def inpaint_model_notes(steps, resolve=None):
    """Paints that would run without a helper model or whose method cannot run here, prompts that read like another
    method, multi-instance and hand_repair notes, LoRA key notes, and how a diorama with masks fills its gaps."""
    import hand_repair
    import repaint

    finder = resolve or local
    notes = [f"{j['id']}: {note}" for j in steps if j["kind"] == "diorama" and (note := contract.diorama.plan_note(j))]
    for j in steps:
        if j["kind"] == "repaint" or j["kind"] in profiles.REPAIR:
            if note := repaint.way_note(j, finder) or profiles.repair_mode(j) != "img2img" and repaint.missing_model_note({**j, "engine": j.get("engine") or profiles.default_engine(j)}, include_installed=True):
                notes.append(f"{j['id']}: {note.removeprefix(j['id'] + ': ')}")
        if j["kind"] == "repaint":
            _, inst_note = repaint.plan_instances(j, finder)
            if inst_note:
                notes.append(f"{j['id']}: {inst_note}")
        if j["kind"] in ("repaint", "edit", *profiles.REPAIR) and hand_repair.wanted(j):
            eng_step = {**j, "engine": j.get("engine") or (repaint.resolve_engine(j) if j["kind"] == "repaint" else profiles.default_engine(j))}
            if note := hand_repair.plan_note(eng_step):
                notes.append(f"{j['id']}: {note}")
        if j.get("loras") or j.get("lora"):
            for note in looklock.lora_warnings(j):
                notes.append(f"{j['id']}: {note}")
    return notes


def doctor_roles(steps, nodes):
    """Roles required to finish this job. Optional looks can fail without stopping it."""
    if steps is None:
        return art_config.ROLES
    roles = set()
    if nodes or any(step["kind"] == "provider" or any(name.startswith("comfy/") for name in steer.resources([step]))
                    for step in steps):
        roles.add("generate")
    return [role for role in art_config.ROLES if role in roles]


def doctor(deep, steps=None, *, kinds=None):
    import job_fit
    import job_timing
    import readiness
    from diagnostics import Budget, SECONDS
    import installation
    if kinds:
        steps = installation.defaults(kinds)
    cfg = art_config.load()
    pinned = locks()
    models = model_registry.Registry(pinned)
    inventory = installation.Plan(runtime_home, models, steps, missing_packages, kinds=kinds,
                                  deep=deep, optional=bool(kinds), force=deep)
    outer_steps = steps
    steps, children = readiness.with_photosheet_children(steps)
    req = inventory.req
    files = req["files"]
    problems = inventory.problems
    info = {
        **probe.runtime_info(),
        "install_plan": inventory.report(),
        "endpoint_metering": {name: fact for name in cfg.endpoint_names()
                              if (fact := art_config.metering(cfg.endpoint(name))).get("metered_by")
                              or art_config.terms_needed(cfg.endpoint(name))},
        "required_files": len(files),
        "missing_or_changed": problems,
        "sha256_checked": deep and all("sha256" in r for r in files),
        "unpinned": [r["path"] for r in files if "sha256" not in r],
    }
    if "fix_cmd" in info["install_plan"]:
        info["fix_cmd"] = info["install_plan"]["fix_cmd"]
    if problems and (note := inventory.packages_note()):
        info["python"] = note
    if req["server_flags"]:
        info["server_flags"] = req["server_flags"]
    if req["server_packages"]:
        info["server_packages"] = req["server_packages"]
    stats = nodes = None
    refused = []
    budget = Budget()
    roles = doctor_roles(steps, req["nodes"])
    endpoint = art_config.endpoint_probes(cfg, budget, include_comfy=False, roles=roles)
    if req["nodes"] and art_config.comfy(cfg)["terms_ok"]:
        import comfy_env
        verify = Budget().start(comfy_env.verify, runtime_home, read_only=True)
        try:
            stats = budget.call(api, "/system_stats", timeout=SECONDS)
            if comfy_server.LOCAL:
                gpu_cards.check_server(stats)
            if art_config.comfy(cfg)["local"] and (notice := inventory.restart_notice()):
                info["model_paths_restart"] = notice
            info["comfyui"] = stats["system"]["comfyui_version"]
            if req["server_flags"]:
                info["flag_errors"] = placement.server_errors(req["server_flags"], stats)
            nodes = budget.call(api, "/object_info", timeout=SECONDS)
            info["missing_nodes"] = sorted(req["nodes"] - set(nodes))
            if req["loaders"]:
                info["input_errors"] = placement.input_errors(req["loaders"], nodes)
            queue = budget.call(api, "/queue", timeout=SECONDS)
            info["queue"] = {k: len(queue["queue_" + k]) for k in ("running", "pending")}
        except TimeoutError:
            info["server_probe"] = "comfyui_busy"
            info["server"] = "busy"
        except (OSError, HTTPException):
            info["server_error"] = "ComfyUI offline"
            if command := comfy_server.start_command(steps or []):
                info["start_cmd"] = command
        except Exception as exc:
            info["server_error"] = str(exc) or type(exc).__name__
        try:
            info["comfy_env"] = verify()
            if not info["comfy_env"]["ok"]:
                drift = info["comfy_env"].get("drift") or {}
                missing_comfy = (
                    not (runtime_home / "comfyui/main.py").is_file()
                    and (info["comfy_env"].get("fix_cmd") == "./art setup --tools --stage comfy"
                         or str(drift.get("inspection", "")).startswith("Missing "))
                )
                if missing_comfy:
                    if "comfyui" not in problems:
                        problems.append("comfyui")
                    info.pop("start_cmd", None)
                    info.pop("model_paths_restart", None)
                    if info.get("server_error") == "ComfyUI offline":
                        info.pop("server_error", None)
                else:
                    problems.append("comfyui.lock.json")
            elif offer := info["comfy_env"].get("update"):
                info.setdefault("warnings", []).append(offer["message"])
        except TimeoutError:
            info["comfy_env"] = {"ok": None, "probe": "comfy_env_probe_timeout"}
    hardware = diagnostic_hardware(stats)  # its own budget: a slow ComfyUI must not hide the GPU
    if hardware.get("hardware_probe"):
        info["hardware_probe"] = hardware["hardware_probe"]
    pins = ROOT / "comfyui.requirements.txt"
    if pins.is_file() and (note := host_info.driver_note(pins.read_text(), hardware.get("devices") or [])):
        info.setdefault("warnings", []).append(note)
    info["devices"] = [d["name"] for d in hardware["devices"]]
    info["vram_mib"] = [d["vram_mib"] for d in hardware["devices"]]
    selected = profiles.selected(steps) if steps is not None else None
    estimates = None
    info["licenses"] = profiles.licenses(selected)
    if steps is not None:
        info.update(models.required(selected, files))
        info["needs"] = steer.resources(steps)
        info["models"] = list(selected)
        estimates = capacity.selections(steps, pinned, selected, problems)
        if estimates:
            if nodes is not None:
                for (row,_),(j,name) in zip(estimates,profiles.assignments(steps)):
                    specs = placement.loaders(selected[name],j).values()
                    row["installed"] = (not row.get("missing_mib") and all(node in nodes for node,_ in specs)
                                        and not placement.input_errors(specs,nodes))
            info["costs"] = capacity.brief(estimates)
            info["estimated_seconds"] = capacity.estimated_seconds(estimates)
            info["ram_mib"] = hardware.get("ram_mib")
            info["ram_available_mib"] = hardware.get("ram_available_mib")
            info["pcie"] = [d.get("pcie") for d in hardware["devices"]]
        graph_steps = [step for step in steps if not (step["kind"] == "mesh" and step.get("loading") == "lean")]
        info["batches"] = comfy_memory.batches(runtime_home, graph_steps, selected, stats, hardware, info.get("costs", ()))
    else:
        info.update(models.summary())
    capacity.apply_doctor_checks(runtime_home, info, hardware, steps, estimates, problems, pinned,
                                 inventory=inventory, selected=selected, stats=stats)
    active = holder(runtime_home / "data/artpipe/render.lock")
    card_busy = bool(active or any(info.get("queue", {}).values()) or info.get("server_probe") == "comfyui_busy")
    if steps is not None:
        cache = (comfy_cache(stats, info.get("queue"), report=info) if stats and not info.get("server_error")
                 and job_fit.reclaims(steps, steer.backend) else None)
        info["available_memory"] = job_fit.availability(hardware, cache)
        def live_residency():
            import residency

            try:
                return budget.call(residency.observe, runtime_home, comfy_server.PORT)
            except TimeoutError:
                return None

        finder = input_finder(Bindings(ROOT, OUT.parents[1]))
        timing = job_timing.estimate(outer_steps, steer.backend, costs=estimates, home=runtime_home,
                                     device=(hardware.get("device_resolution") or {}).get("device"),
                                     live_residency=live_residency if stats and comfy_server.LOCAL else None,
                                     resolve=finder)
        measured_peaks = {row["id"]: row["peak_mib"] for row in timing["steps"] if row.get("peak_mib") is not None}
        info["warnings"] = [*info.get("warnings", ()), *capacity.assess(hardware, estimates, measured_peaks=measured_peaks)]
        info["runnability"] = job_fit.rows(steps, hardware, estimates, steer.backend,
                                           measurements=timing["steps"],
                                           reachable_mib=job_fit.reachable(hardware),
                                           issues=info.get("fit_issues", ()), inventory=inventory,
                                           ram_known=job_fit.ram_known(steps, steer.backend, runtime_home, pinned, hardware),
                                           server_error=info.get("server_error"), comfy_cache_mib=cache,
                                           resolve=finder, home=runtime_home, locks=pinned, busy=card_busy,
                                           after=job_fit.after_jobs(runtime_home) if card_busy else None)
        import encoder_compat
        compat_errors = encoder_compat.check_selected_profiles(selected, home=runtime_home)
        if compat_errors:
            info["model_compatibility_errors"] = list(compat_errors.values())
            bad_steps = {j["id"]: compat_errors[name] for j, name in profiles.assignments(steps) if name in compat_errors}
            for row in info["runnability"]:
                step_key = row.get("id") or row.get("step")
                if step_key in bad_steps:
                    row["verdict"] = "never"
                    row["reason"] = bad_steps[step_key]
        if said := [f"{j['id']}: {need}" for j in steps if (need := job_fit.pixelmatte_need(j, hardware))]:
            info["warnings"] = [*(info.get("warnings") or ()), *said]
        if notes := [f"{row['id']}: {row['note']}" for row in info["runnability"] if row.get("note")]:
            info["warnings"] = list(dict.fromkeys([*(info.get("warnings") or ()), *notes]))
        Broker.mark_ram_waits(runtime_home, info["runnability"])
        refused = job_fit.refuse_inputs(info["runnability"], outer_steps, finder)
        readiness.label_photosheet_rows(info["runnability"], children)
        info.update(timing=timing, estimated_seconds=timing["estimated_seconds"],
                    estimate_basis=timing["estimate_basis"])
    if info.get("server_probe") == "comfyui_busy":
        info.setdefault("warnings", []).append("ComfyUI is busy and did not answer within the probe budget")
    if active:
        info["render_lock"] = active
        if active.get("held_s", 0) > 600:
            info.setdefault("warnings", []).append(
                f"GPU lock held over 10 minutes by {active['command']} (PID {active['pid']}, {active['held_s']} s)")
    env_probe = (info.get("comfy_env") or {}).get("probe")
    if env_probe and (active or any(info.get("queue", {}).values()) or info.get("server_probe") == "comfyui_busy"):
        info.setdefault("warnings", []).append("ComfyUI is busy. The environment check did not complete; doctor can check it once the current work ends.")
        env_probe = None
    import visual_review
    if notes := (inpaint_model_notes(steps or ()) + contract.video.motion_speed_notes(steps or ())
                 + visual_review.plan_notes(steps or (), cfg) + contract.klein_step_notes(steps or ())):
        info.setdefault("warnings", []).extend(notes)
    if steps is not None and any(s["kind"] == "interpolate" for s in steps):
        info["rife"] = contract.interpolate.rife_status(runtime_home)
    if steps is not None and not kinds:
        import song_words
        import ways
        from capabilities.mesh import run as mesh_runner

        info.setdefault("warnings", []).extend(song_words.plan_notes(outer_steps) + caller_files.notes(outer_steps, local))
        info["warnings"].extend(ways.helper_notes(steps))
        info.setdefault("warnings", []).extend(ways.warnings(
            [step for step in steps if not mesh_runner.selected(step)],
            ways.Judge(runtime_home, hardware, pinned, models, missing_packages, idle=True)))
    # Custom loader imports run in the server environment. A loaded GGUF node
    # proves the dependency is available even if this CLI uses a separate venv.
    if req["server_packages"] and (info.get("missing_nodes") or info.get("server_error")):
        problems.extend(missing_packages(req["server_packages"]))
    device_codes = {"multi_gpu_unconfigured", "configured_device_missing", "configured_device_ambiguous",
                    "auto_device_forbidden"}   # capacity checks above report the device
    config_problems = [p for p in art_config.problems(cfg, probe_comfy=False, probe_endpoint=endpoint, roles=roles)
                       if p["code"] not in device_codes]
    if steps is None:
        for issue in config_problems:
            if issue.get("key", "").startswith(("roles.", "endpoints.")):
                issue["severity"] = "fact"
    if config_problems:
        info["config_problems"] = config_problems
    if steps is not None:
        from user_extensions import job_requirements
        if missing := job_requirements(steps, cfg):
            info["needs_config"] = missing
            machine_read_ids = {step["id"] for step in steps if step["kind"] == "machine_read"}
            machine_config = {issue["step"]: issue["why"] for issue in missing if issue["step"] in machine_read_ids}
            for row in info.get("runnability", ()):
                if row["verdict"] == "now" and row["id"] in machine_config:
                    row.update(verdict="here", reason=machine_config[row["id"]])
        if info.get("missing_nodes") and any(step.get("named_graph") for step in steps):
            info["graph_nodes_missing"] = sorted({node for step in steps if step.get("named_graph")
                                                  for node in registry.needs(step)["nodes"]
                                                  if node in info["missing_nodes"]})
    storage_error = info.get("storage_error")
    # A remote ComfyUI has its own card and memory, which this machine's figures say nothing about.
    elsewhere = () if comfy_server.LOCAL else {j["id"] for j in steps or () if steer.backend(j).startswith("comfy/")}
    impossible = [row for row in info.get("runnability", ()) if row["verdict"] == "never" and row["id"] not in elsewhere]
    no_gpu_steps = {row["id"] for row in impossible if row["reason"].startswith("no GPU detected")} if comfy_server.LOCAL else set()
    if no_gpu_steps:
        import ways
        info.pop("start_cmd", None)
        if (info.get("comfy_env") or {}).get("fix_cmd") == "./art setup --tools --stage comfy":
            info.pop("comfy_env", None)
        info.get("install_plan", {}).pop("setup_fix_cmd", None)
        info.get("install_plan", {}).pop("fix_cmd", None)
        info["fix_cmd"] = "./art route"
        info["next"] = "./art route"
        reasons = {
            ways.CPU_TOOLS_NOTE: True,
            "configuration problems (see config_problems)": [p for p in config_problems if p.get("severity") != "fact"],
            "job needs configuration (see needs_config)": info.get("needs_config"),
            "an input file cannot be used (see runnability)": refused,
        }
        if storage_error:
            reasons[storage_error["detail"]] = True
        for msg in info.get("model_compatibility_errors") or ():
            reasons[msg] = True
    else:
        server = str(info.get("server_error") or "")
        busy_server = info.get("server_probe") == "comfyui_busy"
        reasons = {
            "configuration problems (see config_problems)": [p for p in config_problems if p.get("severity") != "fact"],
            "files or tools missing or changed (see missing_or_changed and fix_cmd)": problems,
            "ComfyUI lacks nodes this job needs (see missing_nodes)": info.get("missing_nodes"),
            server if "ComfyUI" in server else "ComfyUI: " + server: server,
            placement.flag_mismatch_reason(steps, stats) if info.get("flag_errors") else "": info.get("flag_errors"),
            "ComfyUI loader inputs do not match (see input_errors)": info.get("input_errors"),
            "job needs configuration (see needs_config)": info.get("needs_config"),
            "an input file cannot be used (see runnability)": refused,
            "ComfyUI environment check timed out; rerun ./art doctor when the host is less busy":
                env_probe,
            "GPU probe timed out, so free memory is ComfyUI's report or missing; rerun ./art doctor when the host is less busy":
                None if busy_server else info.get("hardware_probe"),
        }
        if storage_error:
            reasons[storage_error["detail"]] = True
        for msg in info.get("model_compatibility_errors") or ():
            reasons[msg] = True
    for row in impossible:
        if row["id"] not in no_gpu_steps and row["id"] not in refused and row["reason"] not in reasons:
            reasons[f"Step {row['id']} cannot run here. {row['reason']}"] = True
    if mesh_fix := next((row["fix_cmd"] for row in impossible if row.get("fix_cmd")), None):
        info["fix_cmd"] = info["next"] = mesh_fix
    elif any(row["id"] not in refused for row in impossible):
        info["next"] = "./art route"
    info["ok"] = not any(reasons.values())
    if not info["ok"]:
        info["not_ok"] = [reason for reason, value in reasons.items() if value]
    if card_busy:
        job_fit.mark_busy(info.get("runnability", ()), (info.get("not_ok") or [None])[0])
    return info


JOB_DIRECTORY = Path("data/artpipe/jobs")
JOB_NAME = re.compile(r"[A-Za-z][A-Za-z_0-9-]{0,62}")


def job_path(arg):
    """Resolve saved names in the runtime, with a fallback to older local saves."""
    home = OUT.parents[1]
    path = Path(arg).expanduser()
    if JOB_NAME.fullmatch(arg):
        if (explicit := local(path)).exists():
            return explicit
        path = JOB_DIRECTORY / (arg + ".json")
    if path.is_absolute() and path.is_relative_to(home / JOB_DIRECTORY):
        return contained(home, path)
    if path.is_relative_to(JOB_DIRECTORY):
        shared = contained(home, path)
        if home != ROOT and (ROOT / path).exists():
            legacy = contained(ROOT, path)
            if shared.exists():
                raise ValueError(f"Ambiguous job. Use the absolute path {shared} or {legacy}")
            return legacy
        return shared
    return local(path)


JOB_FILE = []       # the job file this command read, for the answer to a mistake in it


def read_job(arg):
    arg = os.fspath(arg)
    if arg == "-":
        text = sys.stdin.read()
    elif arg.lstrip().startswith("{"):
        text = arg
    else:
        try:
            path = job_path(arg)
        except ValueError as exc:
            raise ValueError(f"{exc}. Write job files under the project root or pass - on stdin.") from exc
        try:
            text = path.read_text(encoding="utf-8-sig")
            JOB_FILE[:] = [path]
        except FileNotFoundError as exc:
            name = path.stem
            if JOB_NAME.fullmatch(arg) or (path.parent == OUT.parents[1] / JOB_DIRECTORY and JOB_NAME.fullmatch(name)):
                command = shlex.join(["./art", "plan", "-", "--save", name])
                problem = ValueError(f"Job {arg!r} was not found at {path}. Pass your job or brief JSON on standard input to create it.")
                problem.next = command
                raise problem from exc
            else:
                hint = "Pass the path to an existing job file, inline JSON, or - for stdin."
            raise ValueError(f"Job {arg!r} was not found at {path}. {hint}") from exc
    import choice

    return choice.unfold(parse_document(text, "the job" if arg == "-" or arg.lstrip().startswith("{") else f"job file {arg}"))


def _resolve_sheet_ref(bindings, ref):
    pair = artifacts.external(ref)
    if not pair:
        raise ValueError(f"Expected @RUN:STEP[/OUTPUT], got {ref}")
    run_id, name = pair
    run_rec = bindings.run(run_id)
    leaf = ref[1:].partition("/")[2]
    if name not in run_rec.done:
        raise ValueError(f"@{run_id}:{name} is not a completed step")
    return run_rec.verified(name, leaf)


def sheet_command(args):
    import sheet
    home = OUT.parents[1]
    roots = [home, ROOT]
    raw = args.layout
    path = None
    if raw == "-" or raw.lstrip().startswith("{"):
        layout = parse_document(sys.stdin.read() if raw == "-" else raw)
        base = home
    else:
        path = Path(raw).expanduser().resolve()
        if path.is_dir() and (path / "registry.json").is_file():
            path = (path / "registry.json").resolve()
        if not any(path.is_relative_to(r.resolve()) for r in roots):
            raise ValueError(f"Layout must be under {home} or {ROOT}")
        layout, base = parse_document(path.read_text(encoding="utf-8")), home
    if set_registry.is_registry(layout):
        layout = set_registry.to_sheet_layout(layout, path.parent if path is not None else base)
    bindings = Bindings(ROOT, home)
    return sheet.build(
        layout,
        Path(args.out).expanduser(),
        base,
        resolve=lambda ref: _resolve_sheet_ref(bindings, ref),
        strict=args.strict,
        roots=roots,
    )


def parse_document(text, name="the job"):
    """name tells which text is broken: the job, or the file it was read from."""
    try:
        doc = json.loads(text.removeprefix("\ufeff"))
    except json.JSONDecodeError as exc:
        what = "is empty" if not text.strip() else f"is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}"
        raise ValueError(f"{name} {what}") from exc
    json.dumps(doc, allow_nan=False)
    return doc


def choice_judge(hardware=None):
    """Doctor's judge for the facts of a choice."""
    import ways

    hardware = hardware or diagnostic_hardware(None)
    pinned = locks()
    return ways.Judge(runtime_home, hardware, pinned, model_registry.Registry(pinned), missing_packages, idle=True)


def picture_recipes():
    """Finds the recipe of a picture that a repair works on."""
    import own_model
    return own_model.Finder(Bindings(ROOT, OUT.parents[1]), local)


def chosen(doc, brief=None):
    """The job, when it names the model of every picture it generates and, in a brief, its settings. A repair without a model
    has that of its picture filled in. A resumed job keeps what it had."""
    import choice

    if not isinstance(doc, dict) or "carried" in doc:
        return doc
    answer, doc, _ = choice.settle(doc, choice_judge, brief=brief, find=picture_recipes())
    if answer:
        raise choice.ChoiceNeeded(answer)
    return doc


def _free_save_name(save):
    def taken(name):
        # Bare checkout paths take precedence over saved names in job_path().
        return os.path.lexists(ROOT / name) or any(
            os.path.lexists(home / JOB_DIRECTORY / f"{name}.json") for home in (OUT.parents[1], ROOT)
        )

    base = re.sub(r"-\d+$", "", save)[:58]
    if not taken(save):
        return save
    n = 2
    while taken(f"{base}-{n}"):
        n += 1
    return f"{base}-{n}"


_EXTERNAL_IMAGE_BYTES = 64 * 1024 * 1024
_EXTERNAL_IMAGE_PIXELS = 16 * 1024 * 1024


def _external_image(path):
    """Open an external raster without following path components or reading special files."""
    import io
    import stat
    from PIL import Image, ImageOps

    if os.open not in os.supports_dir_fd or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Copy the image into the checkout before planning on this platform.")
    parent = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for component in path.parts[1:-1]:
            following = os.open(component, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = following
        mode = os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode
        if not stat.S_ISREG(mode):
            return None
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            status = os.fstat(stream.fileno())
            if not stat.S_ISREG(status.st_mode):
                return None
            if status.st_size > _EXTERNAL_IMAGE_BYTES:
                raise ValueError("External images over 64 MiB must be imported into the checkout explicitly.")
            payload = stream.read(_EXTERNAL_IMAGE_BYTES + 1)
            if len(payload) > _EXTERNAL_IMAGE_BYTES:
                raise ValueError("External image exceeded the 64 MiB import limit.")
    except OSError:
        return None
    finally:
        os.close(parent)

    try:
        with Image.open(io.BytesIO(payload), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > _EXTERNAL_IMAGE_PIXELS or getattr(image, "n_frames", 1) != 1:
                raise ValueError("Import animated images and images over 16 Mi pixels into the checkout explicitly.")
            pixels = ImageOps.exif_transpose(image)
            save_options = {}
            if "transparency" in pixels.info:
                if image.format == "PNG" and (pixels.mode == "I" or pixels.mode.startswith("I;16")):
                    save_options["transparency"] = pixels.info["transparency"]
                else:
                    pixels = pixels.convert("RGBA")
            if pixels.mode == "CMYK":
                pixels = pixels.convert("RGB")
            pixels.info.clear()
            result = io.BytesIO()
            pixels.save(result, format="PNG", **save_options)
            return result.getvalue()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Only readable PNG, JPEG and WebP images can be imported automatically. Copy other inputs into the checkout explicitly.") from exc


def _stage_external_inputs(doc):
    """Stage decoded external images at content-addressed job input paths."""
    import copy
    import hashlib

    if not isinstance(doc, dict):
        return doc, {}
    try:
        expanded = steer.expand(copy.deepcopy(doc))
    except Exception:
        return doc, {}
    steps = expanded.get("steps") if isinstance(expanded, dict) else None
    if not isinstance(steps, list):
        return doc, {}
    candidates = []
    for step in steps:
        if not isinstance(step, dict) or step.get("kind") not in ROUTE:
            continue
        try:
            for owner, field in contract.paths(step):
                value = owner[field]
                if isinstance(value, str) and value and not value.startswith(("@", "$")):
                    candidates.append((owner, field, value))
        except Exception:
            continue
    staged = {}
    caller_cwd = Path(os.environ.get("ARTPIPE_CALLER_CWD") or ROOT)
    for owner, field, raw in candidates:
        if raw in staged:
            owner[field] = staged[raw]
            continue
        try:
            local(raw)
            continue
        except ValueError:
            pass
        expanded_path = Path(raw).expanduser()
        if ".." in expanded_path.parts:
            continue
        src = expanded_path if expanded_path.is_absolute() else (caller_cwd / expanded_path)
        src = Path(os.path.abspath(str(src)))
        data = _external_image(src)
        if data is None:
            continue
        if len(data) > _EXTERNAL_IMAGE_BYTES:
            raise ValueError("Decoded external image exceeds the 64 MiB import limit.")
        bucket = hashlib.sha256(data).hexdigest()
        try:
            safe_name = entry_name(src.stem + ".png", "input")
        except ValueError:
            safe_name = "input.png"
        rel_dest = (JOB_DIRECTORY / "inputs" / bucket / safe_name).as_posix()
        dest = contained(OUT.parents[1], rel_dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            temp = dest.with_name(f".{secrets.token_hex(8)}.tmp")
            try:
                temp.write_bytes(data)
                publish_new(temp, dest)
            except FileExistsError:
                pass
            finally:
                temp.unlink(missing_ok=True)
        staged[raw] = owner[field] = rel_dest
    if not staged:
        return doc, {}

    def moved(value):
        if isinstance(value, dict):
            return {key: moved(item) for key, item in value.items()}
        if isinstance(value, list):
            return [moved(item) for item in value]
        return staged.get(value, value) if isinstance(value, str) else value

    # Keep the caller's own brief: its goal decides what plan still asks for. Only where words other than an input
    # equal the path would it say something else, and then the expanded steps stand in.
    brief = moved(doc)
    try:
        same = steer.expand(copy.deepcopy(brief))["steps"] == steps
    except Exception:
        same = False
    return (brief if same else expanded), staged


def plan(doc, brief=False, save=None, *, no_tuned=False, resumed=False):
    import choice
    import readiness
    from capabilities.mesh import run as mesh_runner

    if save is not None and not JOB_NAME.fullmatch(save):
        raise ValueError("--save expects a short job name, e.g. asset_v1")
    doc, staged_inputs = _stage_external_inputs(doc)
    choice_notes, own_models = [], {}
    if not resumed and isinstance(doc, dict) and "carried" not in doc:
        def check(job):
            validate(job, no_tuned=no_tuned, bindings=Bindings(ROOT, OUT.parents[1]), slots={})

        answer, doc, own_models = choice.settle(doc, choice_judge, check=check, find=picture_recipes())
        if answer:
            return {**answer, **({"saved": False} if save is not None else {})}
        choice_notes = choice.notes(doc)
    overrides = {}
    tuned = {}
    auto_upscales = {}
    bindings = Bindings(ROOT, OUT.parents[1])
    picked = {}
    primary_ids = (set(doc["assets"]) if isinstance(doc, dict) and isinstance(doc.get("assets"), dict)
                   else ({doc.get("id", "asset")} if isinstance(doc, dict) and "goal" in doc else None))
    doc = validate(doc, look_overrides=overrides, tuned_overlays=tuned, no_tuned=no_tuned, bindings=bindings,
                   picked=picked, auto_upscales=auto_upscales)
    steps = doc["steps"]
    diagnostic_steps, children = readiness.with_photosheet_children(steps)
    cfg = art_config.load()
    from user_extensions import job_requirements
    if missing := job_requirements(steps, cfg):
        return {"ok": False, "error": "Job requires configuration", "needs_config": missing,
                **({"saved": False} if save is not None else {})}
    import encoder_compat
    if compat_errors := encoder_compat.check_selected_profiles(profiles.selected(steps), home=runtime_home):
        msgs = list(compat_errors.values())
        return {"ok": False, "error": msgs[0], "incompatible_models": compat_errors,
                **({"saved": False} if save is not None else {})}
    info = {"ok": True, "steps": len(steps) if brief else steps,
            "needs": steer.resources(diagnostic_steps), "bundle": bundle_files(steps, local, used=bindings.used)}
    if primary_ids is not None and (tool_steps := [s for s in steps if s["id"] not in primary_ids]):
        info["tool_steps"] = tool_steps
    cleanups = {}
    for s in steps:
        active = []
        if s["kind"] == "cutout" and s.get("engine") == "backdrop":
            if s.get("despill") is not False:
                active.append("Source rim colour unmixing.")
            active.append("Review the finished drafts before choosing.")
        elif s["kind"] == "cutout" and not s.get("hard_alpha") and s.get("engine") != "alpha":
            active += [t for k, t in (("despill", "despill (edge colour unmixing; off: despill=false)"),
                                      ("clean_haze", "clean_haze (clear 1-8/255 alpha haze; off: clean_haze=false)")) if s.get(k, True)]
        if s.get("cutout"):
            if s.get("restore_drawn", False) and s.get("cutout_engine", "birefnet") == "birefnet":
                active.append("restore_drawn (restore dropped strokes on plain backdrop)")
            if s.get("clean_haze", True):
                active.append("clean_haze (clear 1-8/255 alpha haze; off: clean_haze=false)")
        if s["kind"] == "edit" and isinstance(s.get("cleanup"), dict) and "review" in s["cleanup"]:
            active.append(("alpha_specks (detached alpha specks)" if s["cleanup"].get("alpha_islands") else "skin_rim (thin pale rims)") + "; off: finish=false")
        if s.get("tileable") and s["tileable"] != "raw":
            active.append('tile seam repair (off: tileable="raw")')
        if active:
            cleanups[s["id"]] = active
    if cleanups:
        info["cleanups"] = cleanups
    import load_order
    if said := load_order.told(steps):
        info["model_loads"] = said
    ranges = {j["id"]: notes for j in steps if j["kind"] == "dirsprite"
              and (notes := contract.dirsprite.sample_ranges(j))}
    if ranges:
        info["sample_ranges"] = ranges
    if not brief:
        info["outputs"] = {j["id"]: bindings.used[j["id"]]["named"] for j in steps}
    if doc.get("carried"):
        inherited = {}
        for name, pin in doc["carried"].items():
            owner = bindings.origin(name, pin)
            if not brief:
                info["outputs"][name] = owner.outputs(name)
            if name in owner.bundle_ids({name: owner}):
                if "delivery" in owner.done[name]:
                    inherited[name] = owner.done[name]["delivery"]
                else:
                    inherited.update(bundle_files([owner.step(name)], local))
        info["bundle"] = {**inherited, **info["bundle"]}
        info["carried"] = doc["carried"]
    if earlier := srcreview.planned(doc, bindings, contract.paths):
        info["source_review"] = earlier
    if overrides:
        info["look_overrides"] = overrides
    briefs_map = doc.get("briefs") or {}
    for s in steps:
        if s["kind"] == "video" and (briefs_map.get(s["id"]) or {}).get("goal") == "videosprite":
            picked[s["id"]] = (
                f"videosprite chose engine={s.get('engine', 'ti2v')}, frames={s.get('frames', contract.video.DEFAULTS['frames'])}, "
                f"fps={s.get('fps', contract.video.DEFAULTS['fps'])}"
            )
    if own_models or picked:
        info["picked"] = {**picked, **own_models}
    if tuned:
        info["tuned_overlays"] = tuned
        info["tuned_overlay_opt_out"] = "pass --no-tuned or set use_tuned_profile: false on the step"
    deprecations = []
    for step in steps:
        dep = registry.hook(step["kind"], "DEPRECATED") if step["kind"] in registry.PLUGINS else None
        if dep:
            for key, msg in dep.items():
                if key in step:
                    deprecations.append(f"{step['id']}.{key}: {msg}")
    untested = [f"{step['id']}: {step['kind']} is untested. {note}" for step in steps
                if (note := registry.PLUGINS.get(step["kind"], {}).get("untested"))]
    if doc.get("name") in steer.chain_recipes.RECIPES:
        info["workflow_review"] = steer.chain_recipes.REVIEW
    warnings = choice_notes + deprecations + untested + [f"{name}: {row['warning']}" for name, row in tuned.items() if "warning" in row]
    if doc.get("name") == "chain_video":
        warnings += steer.chain_recipes.video_selection_notes(steps)
    if doc.get("name") == "chain_game_pack":
        warnings += steer.chain_recipes.game_pack_airnoise_notes(steps)
    from repaint import OPENINGS_NOTE, LINE_FILL_NOTE, large_mask_note, silhouette_fill_note, line_fill_candidate, extends, worded
    local_fills = set()
    for step in steps:
        inpaint = step["kind"] in profiles.REPAIR and profiles.repair_mode(step) == "inpaint"
        inpainting = step["kind"] == "repaint" or inpaint
        if inpainting and isinstance(step, registry.CPUFill):
            local_fills.add(step["id"])
            warnings.append(f"{step['id']}: {LINE_FILL_NOTE}")
        elif (inpainting and line_fill_candidate(step)
              and any((value := step.get(key)) and value.startswith("@") and not bindings.bind(value)
                      for key in ("mask", "protect"))):
            warnings.append(f"{step['id']}: The selection is not available yet, so the model is required in advance "
                            "in case the mask is too wide for a CPU line fill.")
        if inpainting and not step.get("protect") and isinstance(mask := step.get("mask"), str):
            path = bindings.bind(mask) or (local(mask) if not mask.startswith("@") else None)
            if path is not None and (note := large_mask_note(path, step.get("method"))):
                warnings.append(f"{step['id']}: {note}")
        if inpainting and (sil_note := silhouette_fill_note(step, local=lambda v: bindings.bind(v) or (local(v) if not str(v).startswith("@") else None))):
            warnings.append(f"{step['id']}: {sil_note}")
        if (inpainting and isinstance(step.get("mask"), str)
                and not any(step[key].startswith("@") for key in ("input", "mask"))
                and (warning := steer.chain_recipes.repair_mask_warning(step, local))):
            warnings.append(f"{step['id']}: {warning}")
        if step["kind"] in looklock.CONSUMERS and (step.get("loras") or step.get("lora")):
            from capabilities.loratrain.plan import drawing_note
            if note := drawing_note(step, looklock.adapters(step), steps, lambda v: bindings.bind(v) or local(v)):
                warnings.append(note)
        if step["kind"] == "edit":
            import edit_recipe
            if note := edit_recipe.unmasked_warning(step):
                warnings.append(f"{step['id']}: {note}")
        if step["kind"] == "mesh":
            import mesh_views

            if issue := mesh_runner.preflight(step):
                warnings.append(f"{step['id']}: {issue[0]}")
            if note := mesh_views.single_view_warning(step):
                warnings.append(f"{step['id']}: {note}")
    import visual_review
    warnings += (inpaint_model_notes(steps, lambda v: bindings.bind(v) or local(v))
                 + contract.video.motion_speed_notes(steps)
                 + visual_review.plan_notes(steps, cfg) + contract.klein_step_notes(steps))
    if selection_notes := {step["id"]: OPENINGS_NOTE for step in steps
                           if step["kind"] == "repaint" and step.get("element") and not step.get("protect")
                           and step.get("method") in (None, "paint", "surface", "fill")}:
        info["selection_notes"] = selection_notes
    for step in steps:
        kind = step["kind"]
        if kind == "segment" and step.get("overlap", "over_under") == "over_under":
            import segment

            rows = segment.normalize_parts(step.get("parts"), step.get("vocabulary"))
            missing = list(dict.fromkeys(r.get("member", {}).get("of", r["id"]) for r in rows if "stratum" not in r))
        elif kind in ("layerfind", "layerise"):
            missing = [e.get("name") or e.get("say") or e.get("prompt") if isinstance(e, dict) else e
                       for e in step.get("elements") or () if not isinstance(e, dict) or "stratum" not in e]
        else:
            continue
        if missing:
            names = ", ".join(str(n) for n in missing)
            info.setdefault("selection_notes", {})[step["id"]] = (
                f"Set stratum to front, back or none on {names}. Without it the finder measures overlap order and asks where unclear.")
    import pose_check
    import song_words
    warnings += song_words.plan_notes(steps) + caller_files.notes(steps, local)
    warnings += [note for step in steps for note in pose_check.plan_notes(step)]
    import visual
    if added := {step["id"]: words for step in steps if step["kind"] in ADDS_WORDS and step["id"] not in local_fills
                 and (words := visual.added_words(step))}:
        info["added_words"] = {**added, "off": "set added_words: false on the step to send your prompt alone"}
    told = {}
    for step in steps:
        if step["id"] in added and step["kind"] in ("repaint", *profiles.REPAIR):
            if step.get("method") == "fill":
                info.setdefault("prompt_additions", {})[step["id"]] = {
                    "when": ("A pale paper border is blanked, with an overlap you set. The colour is chosen from magenta, bright green and cyan."
                             if extends(step) else "The hole colour is chosen at render time from magenta, bright green and cyan."),
                    "prompt": worded(step, "[hole colour]")}
            elif step.get("method") == "reshape" and (alternative := worded(step, kept_colour="[colour]")) != added[step["id"]]:
                info.setdefault("prompt_additions", {})[step["id"]] = {
                    "when": "The selected part has a recognisable colour.", "prompt": alternative}
        if step["kind"] in registry.PLUGINS:
            if facts := registry.hook(step["kind"], "plan_facts"):
                notes, words = facts(step, told)
                warnings += notes
                if words:
                    info.setdefault("prompt_additions", {})[step["id"]] = words
            if checker := registry.hook(step["kind"], "plan_notes"):
                warnings += checker(step, lambda name: _existing_input(bindings, name)) if step["kind"] in ("layerise", "cutout") else checker(step)
            if words := (registry.hook(step["kind"], "added_words") or (lambda _: None))(step):
                info.setdefault("prompt_additions", {})[step["id"]] = words
    import drawing_defaults
    warnings += drawing_defaults.plan_notes(steps)
    if auto_upscales:
        import upscale
        by_id = {s["id"]: s for s in steps}
        info["upscale_methods"] = {sid: upscale.planned_method(raw, by_id, local) for sid, raw in auto_upscales.items()}
        for sid, row in info["upscale_methods"].items():
            if row.get("note"):
                warnings.append(f"{sid}: {row['note']}")
    if warnings:
        info["warnings"] = warnings
    # Fixed engines use locked files outside the default model profile.
    fixed = {j["id"]: j for j in steps if profiles.fixed_video_engine(j) or profiles.fixed_audio_engine(j)}
    used_models = {j["id"]: name for j in steps if j["id"] not in fixed and (name := profiles.model_id(j))}
    pinned = locks()
    models = model_registry.Registry(pinned)
    if used_models:
        info["engine_licenses"] = {name: models.usage(name) for name in dict.fromkeys(used_models.values())}
    # Plugins that pick engines at run time (layering, comfygraph) report each engine's licence facts per step.
    step_licenses = {j["id"]: facts for j in steps if j["kind"] in registry.PLUGINS
                     and (licence := registry.hook(j["kind"], "licence")) and (facts := licence(j))}
    import remove_shared
    import edit_drafts
    for j in steps:
        if j["kind"] == "edit" and remove_shared.draws(j):
            if drawn := remove_shared.models(j):
                step_licenses[j["id"]] = remove_shared.removal_drafts.licences(drawn)
            notes = (edit_drafts.notes(j) if edit_drafts.draws(j)
                     else remove_shared.removal_drafts.notes(j, j.get("model") or j.get("engine")))
            warnings += [f"{j['id']}: {note}" for note in notes]
            if warnings:
                info["warnings"] = warnings
    for key, step in fixed.items():
        files = steer.dependencies([step], models.rows)["files"]
        step_licenses[key] = {row["path"]: {"engine": step["engine"], **models.usage(models.component(row)["id"])}
                              for row in files}
    if step_licenses:
        info["step_licenses"] = step_licenses
        if art_config.load().get("commercial_use") == "yes":
            for key, facts in step_licenses.items():
                warnings += [f"{key}: {row.get('engine', name)} ({row['license']}) allows commercial use only under conditions. "
                             f"{row.get('notes', 'See LICENSES.md.')}" for name, row in facts.items()
                             if "conditional" in (row.get("commercial_use"), row.get("commercial_outputs"))]
            if warnings:
                info["warnings"] = warnings
    license_warnings = []
    for j in steps:
        if name := used_models.get(j["id"]):
            uf = (info.get("engine_licenses") or {}).get(name) or {}
            if uf.get("commercial_use") == "no":
                license_warnings.append(f"{j['id']}: {name} uses non-commercial weights ({uf.get('license')}). {uf.get('notice', '')}".strip())
        for sub_name, uf in ((step_licenses.get(j["id"]) or {}).items()):
            if not isinstance(uf, dict):
                continue
            if uf.get("commercial_use") == "no":
                license_warnings.append(f"{j['id']}: {sub_name} uses non-commercial weights ({uf.get('license')}). {uf.get('notice', '')}".strip())
            elif j["kind"] == "comfygraph" and uf.get("commercial_use") == "conditional":
                license_warnings.append(f"{j['id']}: {sub_name} uses conditional-licence weights ({uf.get('license')}). {uf.get('notice', '')}".strip())
    if license_warnings:
        cur = list(info.get("warnings") or [])
        for lw in license_warnings:
            if lw not in cur:
                cur.append(lw)
        info["warnings"] = cur
    import job_fit
    import job_timing
    import installation

    selected = profiles.selected(diagnostic_steps)
    estimates = capacity.selections(diagnostic_steps, pinned, selected)
    if brief and estimates:
        info["costs"] = [{k: v for k, v in row.items() if v is not None} for row in capacity.brief(estimates)]
    hardware = diagnostic_hardware(None)
    issues = capacity.fit_options(hardware, estimates, pinned, selected=selected)
    finder = input_finder(bindings)
    timing = job_timing.estimate(steps, steer.backend, costs=estimates, home=runtime_home,
                                 device=(hardware.get("device_resolution") or {}).get("device"),
                                 resolve=finder)
    inventory = installation.Plan(runtime_home, models, steps, missing_packages)
    card_busy = bool(holder(runtime_home / "data/artpipe/render.lock"))

    def fit(busy, **seen):
        after = job_fit.after_jobs(runtime_home) if busy else None
        return job_fit.rows(diagnostic_steps, hardware, estimates, steer.backend, issues=issues, inventory=inventory,
                            ram_known=job_fit.ram_known(diagnostic_steps, steer.backend, runtime_home, pinned, hardware),
                            measurements=timing["steps"], reachable_mib=job_fit.reachable(hardware),
                            resolve=finder, home=runtime_home, locks=pinned, busy=busy, after=after, **seen)

    cache = None
    runnability = fit(cache_checked=False, busy=card_busy)
    if any(job_fit.CACHE_UNSEEN in row["reason"] for row in runnability):
        # Too little is free: who holds it decides, so ask ComfyUI as doctor does.
        seen = {}
        cache = comfy_cache(report=seen)
        if cache is not None or "queue" in seen:
            runnability = fit(comfy_cache_mib=cache, busy=card_busy or any(seen.get("queue", {}).values()))
    info.update(timing=timing, estimated_seconds=timing["estimated_seconds"],
                estimate_basis=timing["estimate_basis"], available_memory=job_fit.availability(hardware, cache),
                runnability=runnability)
    if said := [f"{j['id']}: {need}" for j in steps if (need := job_fit.pixelmatte_need(j, hardware))]:
        info["warnings"] = [*(info.get("warnings") or ()), *said]
    job_fit.refuse_inputs(info["runnability"], steps, finder)
    readiness.label_photosheet_rows(runnability, children)
    info["download_bytes"] = inventory.download
    missing_text = installation.RELIEF_TEXT_PACKAGE in inventory.missing_packages
    if missing_text:
        info["missing_or_changed"] = inventory.problems
    if inventory.unregistered or missing_text:
        info["fix_cmd"] = inventory.fix()
    if picture := flow.block(steps, find=picture_recipes()):
        info["picture"] = picture
    import ways
    if notes := ways.warnings([step for step in diagnostic_steps if not mesh_runner.selected(step)],
                             ways.Judge(runtime_home, hardware, pinned, inventory.models, missing_packages, idle=True),
                             doc.get("briefs")):
        info["warnings"] = [*(info.get("warnings") or ()), *notes]
    if any(s["kind"] == "interpolate" for s in steps):
        rife = contract.interpolate.rife_status(runtime_home)
        info["rife"] = rife
        if not rife["rife_installed"]:
            interp_ids = {s["id"] for s in steps if s["kind"] == "interpolate"}
            for row in info["runnability"]:
                if row["id"] in interp_ids and row["verdict"] != "never":
                    row.update(verdict="here",
                               reason=(f"RIFE is not installed (install with {contract.interpolate.INSTALL_CMD}); "
                                       "interpolate never falls back to frame blending"),
                               missing=len(rife["missing"]))
            info["warnings"] = [*(info.get("warnings") or ()),
                                *(f"{s['id']}: {rife['note']}" for s in steps if s["kind"] == "interpolate")]
    if block := inventory.storage_error():
        info["storage_error"] = block
        if "cap_set_by" in block:
            info.update(ok=False, not_ok=[block["detail"]])
    by_id = {row["id"]: row["seconds"] for row in timing["steps"]}
    briefs = doc.get("briefs", {})
    kinds_by_id = {step["id"]: step["kind"] for step in steps}
    for step in steps:
        key = step["id"]
        original = briefs.get(key, {})
        goal = original.get("goal")
        if goal not in steer.finishing.GOALS or step["kind"] != steer.FLOWS.get(goal, (goal,))[0]:
            continue
        suffixes = ("review", "touchup", "deliverable", "vision")
        added = {name: by_id[name] for suffix in suffixes
                 if (name := steer.finishing.step_id(key, suffix)) in by_id}
        output = next((name for suffix in ("deliverable", "touchup")
                       if (name := steer.finishing.step_id(key, suffix)) in added), key)
        finish = {"added_seconds": added, "delivery": "@" + output,
                  "runtime_ceiling_seconds": original.get("runtime_ceiling_seconds", steer.finishing.CEILING_SECONDS)}
        if not added:
            finish["status"] = ("disabled" if original.get("finish") is False else
                                "none asked for" if "finish" not in original and not step.get("cutout") and step["kind"] != "cutout" else
                                "none for this output mode" if not steer.finishing.finishes(step) else "nothing to do within the ceiling")
        if kinds_by_id[output] == "pixelize":
            finish["delivery"] += "/preview.png"
        info.setdefault("finishing", {})[key] = finish
    if gone := steer.finishing.left_out(briefs, steps):
        info["warnings"] = [*(info.get("warnings") or ()), *(f"{key}: {text}" for key, text in gone.items())]
    if "finishing" in info:
        info["runtime_ceiling_meaning"] = steer.finishing.CEILING_MEANING
    if len(steps) == 1:
        top_goal = (briefs.get(steps[0]["id"]) or {}).get("goal")
        if top_goal in steer.NEXT_STEPS:
            info["next_steps"] = steer.deepcopy(steer.NEXT_STEPS[top_goal])
    if staged_inputs:
        info["copied_inputs"] = [{"from": src, "to": shown(local(dst))} for src, dst in staged_inputs.items()]
        info["warnings"] = [
            *(info.get("warnings") or ()),
            *(f"Imported decoded pixels from {src} into job inputs at {shown(local(dst))}." for src, dst in staged_inputs.items()),
        ]
    if flags := placement.requirements(steps):
        info["server_flags"] = flags
    if save is not None:
        if not info["ok"]:
            return {**info, "saved": False}
        chosen_save = save
        while True:
            chosen_save = _free_save_name(chosen_save)
            name = JOB_DIRECTORY / (chosen_save + ".json")
            path = contained(OUT.parents[1], name)
            # Only a complete plan may claim the name, even if two callers race.
            temp = path.with_name(f".{secrets.token_hex(16)}.tmp")
            stream = None
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                stream = temp.open("x", encoding="utf-8")
                with stream:
                    json.dump(doc, stream, indent=2, ensure_ascii=False, allow_nan=False)
                    stream.write("\n")
                try:
                    publish_new(temp, path)
                except FileExistsError:
                    continue
                break
            except OSError as exc:
                space_error(exc, doc, f"saved job {name}")
                exc.saved = False
                raise
            finally:
                if stream is not None:
                    temp.unlink(missing_ok=True)
        info.update(job=shown(path), saved=True, next=f"./art doctor --job {chosen_save}")
        if chosen_save != save:
            info["saved_as"] = chosen_save
            info["save_note"] = f"{save} was taken; saved as {chosen_save} at {shown(path)}"
    return info


def examples():
    hidden = held.names()
    for p in sorted(contained(ROOT, WORK).glob("*.json")):
        if not p.name.endswith(".lock.json") and p.name != "engines.json":
            if hidden and hidden.intersection(held.named(json.loads(p.read_text(encoding="utf-8")))):
                continue
            yield p


@profiles.validated_profiles()
def check(core=False, *, plugin_kinds=None, parser=None):
    """Only an exclusively plugin-local test diff can narrow the offline checks. What is held stays under check."""
    with held.opened():
        return _check(core, plugin_kinds, parser)


def _check(core, plugin_kinds, parser):
    failures = dict(registry.ERRORS)
    files = [p for p in examples() if plugin_kinds is None or p.stem in plugin_kinds]
    audit = {kind: spec for kind, spec in registry.PLUGINS.items()
             if plugin_kinds is None or kind in plugin_kinds}
    templates = {}
    if set(ROUTE) != set(contract.FIELDS):
        failures["registry"] = "routing and fields disagree"
    if plugin_kinds is None:
        failures.update(block_jobs.problems(ROUTE, steer.FLOWS))
        failures.update(areas.problems(ROUTE, steer.FLOWS, steer.chain_recipes.RECIPES))
        failures.update({f"guide of {kind}": f"missing: {steer.guide(kind)}" for kind in ROUTE
                         if not (ROOT / steer.guide(kind).split("#")[0]).is_file()})
    known = set(profiles.BASE)
    if plugin_kinds is None or any(spec["models"] for spec in audit.values()):
        try:
            models = model_registry.Registry(locks())
            known.update(models.groups)
            models.summary()
            model_registry.license_doc(models)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            failures["model_registry"] = str(exc)
    if plugin_kinds is None:
        from model_records import sync_indexes
        try:
            indexes = sync_indexes()
            if not indexes["ok"]:
                failures["model_indexes"] = f"Stale generated indexes: {', '.join(indexes['stale'])}"
        except (KeyError, TypeError, ValueError, OSError) as exc:
            failures["model_indexes"] = str(exc)
    for kind, spec in audit.items():
        try:
            registry.audit(spec, known)
            validate({"goal": kind, **spec["example"]}, slots={})
        except Exception as exc:
            failures[kind] = str(exc)
    tool = ROOT / "tools/dev/docs_tool.py"
    if plugin_kinds is None and tool.is_file():
        try:
            spec = importlib.util.spec_from_file_location("docs_tool", tool)
            docs_tool = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(docs_tool)
            if (found := docs_tool.lint(ROOT, parser=parser))["problems"]:
                failures["docs"] = "; ".join(found["problems"][:5]) + f" ({len(found['problems'])} problems; run tools/dev/art-dev docs --lint)"
        except (OSError, ValueError) as exc:
            failures["docs"] = str(exc)
    tool = ROOT / "tools/dev/assigned.py"
    if plugin_kinds is None and tool.is_file():
        try:
            spec = importlib.util.spec_from_file_location("assigned", tool)
            assigned = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(assigned)
            if found := assigned.problems(ROOT):
                failures["names"] = "; ".join(found[:5]) + (
                    f" ({len(found)} in all). Mend the code. If another condition rules it out, add the place to tools/dev/assigned_reviewed.txt")
        except (OSError, SyntaxError, ValueError) as exc:
            failures["names"] = str(exc)
    for path in files:
        try:
            # These are direct children of the verified recipes directory.
            if path.is_symlink():
                raise ValueError("Expected a local recipe")
            slots={}
            validate(parse_document(path.read_text(encoding="utf-8")), slots=slots)
            if slots:
                templates[path.stem]=slots
        except Exception as exc:
            failures[rel(path)] = str(exc)
    return {"ok": not failures, "jobs": len(files)-len(templates),
            **({} if core else {"plugins": sorted(registry.PLUGINS)}),
            "templates":len(templates) if core else templates, "kinds": len(ROUTE), "errors": failures,
            **({} if registry.has_tests() else {
                "skipped": ["tests: this project has no eval folder, so the developer test files were not looked for"]})}


def bind_inputs(doc, bindings):
    if bindings is None:
        return doc
    doc=steer.expand(doc)
    values=read_job(bindings)
    if not isinstance(values,dict):
        raise ValueError("--inputs must be a JSON object")
    used=set()
    for index, j in enumerate(doc["steps"]):
        if isinstance(j.get("engine"), str) and j["engine"].startswith("graph:"):
            from user_extensions import lower_graph
            j.setdefault("seed", doc.get("seed", 42))
            j = doc["steps"][index] = lower_graph(j)
        for owner,key in contract.paths(j):
            p=owner[key]
            if isinstance(p,str) and p.startswith("$") and p[1:] in values:
                value=values[p[1:]]
                if (not isinstance(value, str) or Path(value).is_absolute()
                        or value.startswith(("@", "$")) and not artifacts.external(value)):
                    raise ValueError(f"Expected a root-relative path or @RUN:STEP reference for {p}")
                owner[key]=value
                used.add(p[1:])
    if set(values)-used:
        raise ValueError(f"Unused inputs {sorted(set(values)-used)}")
    return doc


def fetch_flags(cmd, *, positional=False):
    if positional:
        cmd.add_argument("fetch", metavar="REF", help="Hugging Face repo/file/URL or Civitai model/version/URL")
    else:
        cmd.add_argument("--fetch", metavar="REF", help="fetch and register a .safetensors model by HF or Civitai reference")
    cmd.add_argument("--as", dest="fetch_id", metavar="ID", help="model ID to register (default derived from upstream)")
    cmd.add_argument("--type", dest="fetch_type",
                     choices=("checkpoint", "lora", "controlnet", "denoiser", "encoder", "vae", "upscaler"),
                     help="override detected weight slot type")
    cmd.add_argument("--base", dest="fetch_base", help="override detected base model family (sdxl, klein, qwenedit, zimage), or name a profile of that family (e.g. an undistilled one) whose sampling the new profile inherits")
    cmd.add_argument("--settings", dest="fetch_settings", metavar="FILE",
                     help="JSON settings file holding optional Hugging Face or Civitai token")
    cmd.add_argument("--token-path", dest="fetch_token_path", metavar="DOT.PATH",
                     help="dot path inside --settings JSON to the token")
    cmd.add_argument("--max-download-bytes", type=int, help="optional byte budget cap for this download")
    cmd.add_argument("--write-license", action="store_true", help="also log a verified row in docs/artpipe/LICENSES.md")
    cmd.add_argument("--user-confirmed", action="store_true",
                     help="confirm this single download after asking the user (when setup.json sets downloads=ask_each_time)")
    cmd.add_argument("--dev", dest="dev_downloads", action="store_true",
                     help="development download exemption (explicit developer runs only)")


def plan_flags(cmd):
    cmd.add_argument("--save", metavar="NAME", help="save a new expanded job to data/artpipe/jobs/NAME.json")
    cmd.add_argument("--brief", action="store_true", help="omit step details")
    cmd.add_argument("--no-tuned", action="store_true", help="disable promoted tuned-profile sampling overlay")


def plan_command(args, file, *, details=False):
    flags = [flag for enabled, flag in ((args.brief, "--brief"), (args.no_tuned, "--no-tuned"),
                                       (args.receipt, "--receipt"), (details, "--choice-details")) if enabled]
    for option, value in (("--inputs", args.inputs), ("--save", args.save)):
        if value is not None:
            flags.extend((option, value))
    return shlex.join(["./art", "plan", file, *flags])


def plan_choice_reply(answer, doc, args):
    kind = answer.get("kind") or answer.get("goal")
    if not kind or answer.get("code") not in ("choose_model", "choose_settings"):
        return answer
    reply = dict(answer)
    if answer["code"] == "choose_model":
        reply["next"] = f"./art route {kind}"
        if not args.choice_details and (ways := reply.pop("ways", None)):
            if args.receipt:
                from first_order import compact_choices

                return {"ok": False, "saved": False, "code": answer["code"], "step": answer["step"],
                        "kind": kind, "models": compact_choices(ways),
                        "next": "Add one set and your settings from liked, then repeat plan.",
                        "more": f"./art route {kind} --full"}
            reply["options"] = [row["set"] for row in ways[:3]]
            for key in ("also_possible", "order", "leading_by_style", "hard_construction_guide"):
                reply.pop(key, None)
            reply["error"] = (f"Step {answer['step']} needs an explicit model. Choose a model and settings from its route and write "
                              f"them {reply.pop('write_them')}.")
            source = args.file if len(args.file.encode()) <= 800 else "-"
            reply["details"] = plan_command(args, source, details=True)
            if source == "-":
                reply["details_input"] = "Pass the original job JSON on standard input."
    elif form := answer.get("form"):
        if args.receipt and not args.choice_details:
            return {key: answer[key] for key in ("ok", "saved", "code", "step", "kind", "set", "liked")
                    if key in answer} | {"next": "Choose values for ? from liked, then repeat plan."}
        inline = args.file.lstrip().startswith("{")
        direct = doc.get("goal") == kind and answer["step"] == doc.get("id", "asset")
        if inline and direct and answer["set"].keys() == form.keys() and not any(isinstance(value, dict) for value in form.values()):
            source = json.dumps({**doc, **form}, ensure_ascii=False, separators=(",", ":"))
            if len(source.encode()) <= 800:
                return {**reply, "next": plan_command(args, source)}
        source = "-" if inline else args.file
        reply["next"] = plan_command(args, source)
        reply["message"] = f"Apply the missing fields from form to step {answer['step']} before running next."
        if source == "-":
            reply["message"] += " Pass the updated job JSON on standard input."
    else:
        reply["next"] = f"./art describe {kind}"
    return reply


def install_flags(cmd):
    cmd.add_argument("--job", help="select only the exact job dependencies")
    cmd.add_argument("--model", help="replace the compatible default model profile")
    cmd.add_argument("--component", nargs="+", metavar="ID", help="select individual locked components")


def dependency_check(job, kinds=()):
    if job == "-":
        return "./art doctor --help"
    scope = ["--job", job] if job else ["--plan", *kinds] if kinds else []
    return shlex.join(["./art", "doctor", *scope])


def install_command(args):
    import installation
    kinds = args.plan if args.command == "models" else args.kinds
    if sum(map(bool, (kinds, args.job, args.component))) != 1 or args.model and not kinds:
        raise ValueError("Supply kinds [--model NAME], --job JOB or --component ID...")
    if args.job:
        steps = validate(chosen(read_job(args.job)), slots={})["steps"]
    else:
        steps = installation.defaults(kinds or (), args.model)
    models = model_registry.Registry(locks())
    groups = {row["path"]: row["group"] for row in models.rows}
    rows = [models.by_id.get(name, {"group": name, "path": name}) for name in args.component or ()]
    held.refuse([args.model, *(row.get("group") or groups.get(row["path"], row["path"])
                               for row in rows if row["path"] != held.SHARED)], held.MODELS)

    def build(*, deep=False):
        return installation.Plan(runtime_home, models, steps, missing_packages, kinds=kinds,
                                 components=args.component or (), deep=deep, optional=bool(kinds))

    if args.command == "install":
        selection = ["--job", args.job] if args.job else ["--component", *args.component] if args.component else [
            *kinds, *(["--model", args.model] if args.model else [])]
        if args.no_register_model_paths:
            selection.append("--no-register-model-paths")
        command = shlex.join(["./art", "install", *selection])
        if args.model or args.component:
            after = {"message": "Run doctor on the job that uses this model or component."}
        elif args.job == "-":
            after = {"next": "./art doctor --job -"}
        else:
            after = {"next": dependency_check(args.job, kinds)}
        if args.dry_run:
            report = installation.dry_run(build(deep=True))
            action = installation.preview_action(report, runtime_home, command, after, user_confirmed=args.user_confirmed)
            result = {**report, **action}
            if args.job == "-":
                result["input"] = "For commands with -, pass the same job JSON on standard input."
            detail = shlex.join(["./art", "install", "--dry-run", *selection,
                                 *(["--user-confirmed"] if args.user_confirmed else []), "--full"])
            return result if args.full else installation.preview_summary(result, detail)
        report = installation.install(build, runtime_home, event, register=not args.no_register_model_paths,
                                      user_confirmed=args.user_confirmed,
                                      command=command if args.no_register_model_paths else None)
        result = {**report, **(installation.prerequisite_action(report, report.get("setup_fix_cmd")) or after)}
        if args.job == "-":
            result["input"] = "For commands with -, pass the same job JSON on standard input."
        return result
    inventory = build()
    report = inventory.report()
    if block := inventory.storage_error():
        if "cap_set_by" in block:
            report.update(ok=False, storage_error=block, not_ok=[block["detail"]])
    return report


def host(budget, cuda_mib):
    try:
        stats=api("/system_stats")
    except (HTTPException,OSError,RuntimeError,ValueError):
        stats=None
    return probe.host_report(runtime_home, hardware_info(stats), budget, comfyui=bool(stats),
                             cuda_mib=cuda_mib, lock_fn=render_lock)


_reply_help = contextvars.ContextVar("reply_help", default="./art --help")
PLACEHOLDERS = {
    "GOAL": "a goal from ./art route, such as image", "KIND": "a kind from ./art list, such as image",
    "JOB": "a saved job name, job file, or job JSON", "INPUT": "the job or brief JSON",
    "NAME": "a name for your saved job", "RUN": "the run ID returned by ./art run",
    "STEP": "the ID of a step in that run", "TEXT": "what you saw", "DIR": "your brief folder",
    "MANIFEST": "the manifest path returned by ./art run", "ID": "an ID from the preceding answer",
    "STAGE": "the name of a stage shown by the command", "OBSERVATION": "your observation of the picture",
    "DECISION": "accept, continue, or stop",
}


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_defaults(_reply_parser=self)

    def error(self, message):
        error = ValueError(message)
        error.fix_cmd = "./art route" if self.prog == "./art" else f"{self.prog} --help"
        error.usage = " ".join(self.format_usage().removeprefix("usage:").split())
        raise error

    def parse_args(self, args=None, namespace=None):
        parsed, extras = self.parse_known_args(args, namespace)
        parser = parsed._reply_parser
        del parsed._reply_parser
        if extras:
            parser.error("unrecognized arguments: " + " ".join(extras))
        _reply_help.set(f"{parser.prog} --help")
        return parsed


def error_followup(reply, help_cmd):
    if reply.get("next") or reply.get("action") in ("confirm_with_user", "choose_conflict_source", "review_install_errors",
                                                  "free_disk", "install_system_packages", "downloads_disabled", "review_picture"):
        return None
    unchanged = "unchanged" in (reply.get("state"), reply.get("result"))
    if unchanged and (reply.get("record") or reply.get("decision") == "stop"):
        return None
    if reply.get("storage_error") and not reply["storage_error"].get("fix_cmd"):
        return None
    if manifest := reply.get("manifest"):
        return status_command(manifest, wait=False)
    if reply.get("needs_config") or reply.get("problem"):
        return "./art config --offline"
    for key in ("setup_fix_cmd", "fix_cmd"):
        if command := reply.get(key):
            with contextlib.suppress(ValueError):
                words = shlex.split(command)
                if words and words[0] == "./art" and not set(words) & {"&&", "||", "|", ";"}:
                    return command
    if help_cmd == "./art comfy health --help" and reply.get("error"):
        return "./art comfy verify"
    return help_cmd


STATUS_WAIT_SECONDS = 90  # shorter than the usual two-minute command limit of a calling agent
STATUS_POLL_SECONDS = 5
STATUS_ACTIVE = {"queued", "running", "waiting"}


def trace_run(manifest, overlap_cpu):
    """Optionally identify this invocation's runs for a supervising driver."""
    if trace := os.environ.get("ARTPIPE_RUN_TRACE"):
        row = json.dumps({"manifest": str(manifest), "overlap_cpu": overlap_cpu})
        with open(trace, "a", encoding="utf-8") as stream:
            stream.write(row + "\n")


def _inner_run(record):
    """Follow active inner runs (for example a fill step's own ComfyUI run) to the deepest working run."""
    seen = {record.state["id"]}
    cur = record
    inner = None
    for _ in range(8):
        child_id = cur.inner_run_id()
        if not child_id or child_id in seen:
            break
        seen.add(child_id)
        try:
            cur = Run(cur.root, child_id, cur.store.home)
        except (OSError, ValueError):
            break
        inner = cur
    return inner


def _live_ticket(queue):
    return bool(queue and queue["state"] in ("queued", "blocked", "parked", "leased", "running", "waiting"))


def run_status(record, args, positions, *, deadline=None, budget=None):
    """How the run stands. Where a picture is split in rounds its own words on how far it is come first (`stands`)."""
    info = _run_status(record, args, positions, deadline=deadline, budget=budget)
    stands = layer_stops.of_run(record) if any(s["kind"] == "layerise" for s in record.steps) else None
    room = STATUS_BYTES + 2 * flow.LIMIT if args.max_bytes is None else args.max_bytes
    if not stands or not (args.outputs or args.full) and len(json.dumps({"stands": stands, **info}, ensure_ascii=False, separators=(",", ":")).encode()) + 1 > room:
        return info
    return {"stands": stands, **info}


def recovery_action(record, status, *, receipt=False):
    name = "retry1"
    if any(os.path.lexists(base / JOB_DIRECTORY / "retry1.json") or (base / name).exists()
           for base in (ROOT, OUT.parents[1])):
        name = "retry_" + secrets.token_hex(5)
    flags = ["--receipt"] if receipt else []
    if changed := record.changed_recovery_source():
        return {"next": shlex.join(["./art", "plan", "-", "--save", name, *flags]),
                "recovery_blocked": f"Source changed: {changed}. Pass the original brief or job JSON on standard input."}
    hint = {"next": shlex.join(["./art", "recover", record.manifest, "--save", name, *flags])}
    if not receipt:
        hint["after_recover"] = f"./art run {name}"
    if status == "failed":
        hint["before_recover"] = "First fix the reported error."
    return hint


def failed_caller_reply(record, status, extra):
    observed = record.observed()
    cause = (extra.get("diagnosis") or {}).get("error") or observed.get("error")
    cause = " ".join(str(cause or f"Run {status}.").splitlines())
    if len(cause) > 500:
        cause = cause[:497] + "..."
    step = (record.current or {}).get("id") or next(iter(record.unanswered), None)
    return {"ok": False, "state": status, "error": cause,
            **({"step": step} if step else {}),
            "next": extra["next"],
            **{key: extra[key] for key in ("before_recover", "recovery_blocked") if key in extra},
            "manifest": record.store.openable(record.root / record.manifest),
            "details": shlex.join(["./art", "status", record.folder.name, "--full"])}


def caller_run(answer, full):
    import after_run

    if full or not answer.get("manifest"):
        return answer
    if answer["ok"] or answer.get("state") == "unchanged":
        return after_run.completion(answer, ROOT, OUT.parents[1], picture_recipes())
    if answer.get("state") in STATUS_ACTIVE:
        return answer
    record = Run(ROOT, answer["manifest"], OUT.parents[1])
    if not any(after_run.supported(step) for step in record.steps):
        return answer
    return failed_caller_reply(record, record.observed()["state"],
                               recovery_action(record, record.observed()["state"], receipt=True))


def _run_status(record, args, positions, *, deadline=None, budget=None):
    from broker import WAIT_PROMPT, wait_label
    import after_run

    observed = record.observed()
    status = observed["state"]
    if status in ("needs_review", "unchanged"):
        stopped = after_run.review_stop(record, picture_recipes(), full=args.full and status == "unchanged")
        if args.full:
            return {**observed, **stopped}
        if args.outputs:
            return {**stopped, "outputs": {name: owner.outputs(name) for name, owner in record.finished().items()}}
        if args.max_bytes is not None:
            summary = record.summary(args.max_bytes, status=status, extra={
                key: stopped[key] for key in ("next", "decision", "measured", "choices", "save") if key in stopped})
            return {**summary, "ok": stopped["ok"]}
        return stopped
    extra = {}
    if observed.get("owner") and (status in ("running", "interrupted", "waiting") or record.queue_id()):
        extra["runner"] = record.runner()
    inner = _inner_run(record) if status in STATUS_ACTIVE or record.inner_run_id() else None
    inner_queue = (positions.get(inner.queue_scope()) or positions.get(inner.queue_id())) if (inner and positions) else None
    queue = (positions.get(record.queue_scope()) or positions.get(record.queue_id())) if positions else None
    queue_owner = record
    if inner:
        inner_obs = inner.observed()
        inner_state = inner_obs["state"]
        inner_info = {
            "id": inner_obs["id"],
            "state": inner_state,
            "done": len(inner.finished()),
            "total": len(inner.steps) + len(inner.carried),
        }
        if inner.current:
            inner_info["step"] = inner.current["id"]
        if error := inner_obs.get("error"):
            inner_info["error"] = error
        if inner_queue:
            inner_info["queue_state"] = inner_queue["state"]
            if inner_state in STATUS_ACTIVE and inner_queue["state"] in ("queued", "parked", "blocked"):
                inner_info["state"] = "queued"
            for field in ("position", "queued", "active", "waiting_for", "reason"):
                if field in inner_queue:
                    inner_info[field] = inner_queue[field]
        elif inner_state == "waiting":
            inner_info["waiting_for"] = WAIT_PROMPT
        extra["inner_run"] = inner_info
        if inner_state in STATUS_ACTIVE and _live_ticket(inner_queue) and not _live_ticket(queue) and status in STATUS_ACTIVE:
            queue = inner_queue
            queue_owner = inner
    # A later admission in the same step (for example a second pass) can
    # follow a completed graph with its own recorded ticket.
    if queue:
        if wf := queue.get("waiting_for") or wait_label(queue.get("state"), queue.get("blocked_reason")):
            extra["waiting_for"] = wf
        if queue.get("warning"):
            extra["warning"] = queue["warning"]
        if status in ("running", "queued", "waiting") and (facts := queue.get("vram_wait")):
            import gpu_wait

            current = queue_owner.current
            step = queue_owner.step(current["id"]) if current else None
            cpu = bool(step and step.get("device") != "cpu" and gpu_wait.supports_cpu(step))
            extra["warning"] = gpu_wait.line(queue_owner.root, facts, queue_owner.observed()["id"], cpu=cpu)
            extra["next"] = gpu_wait.cancel_command(facts)
        if queue.get("blocked_reason") == "shared_ram":
            extra["warning"] = " ".join(filter(None, (queue.get("reason"),
                                                       "It starts when memory is free. Leave other jobs running.")))
        extra["queue"] = queue
        # Admission for this step takes precedence over an earlier prompt.
        if status in STATUS_ACTIVE and queue["state"] in ("queued", "parked", "blocked"):
            status = "queued"
    elif status == "waiting":
        extra["waiting_for"] = WAIT_PROMPT
    if status == "ok" and record.orphaned and (ids := record.bundle_ids()):
        extra["next"] = shlex.join(["./art", "bundle", record.manifest, *ids])
    elif status == "ok":
        if picture := next((step["id"] for step in flow.ends(record.steps) if step["id"] in record.done), None):
            extra["next"] = shlex.join(["./art", "next", f"{observed['id']}/{picture}"])
        elif not args.outputs:
            extra["next"] = shlex.join(["./art", "status", observed["id"], "--outputs"])
    elif status in ("failed", "interrupted") and (args.outputs or args.full):
        extra["next"] = status_command(record.manifest, wait=False)
    if status in STATUS_ACTIVE:
        extra = {"next": status_command(record.manifest), **extra}
    if args.outputs:
        return {"ok": status not in ("failed", "interrupted"), "id": observed["id"], "state": status,
                "folder": record.store.openable(record.folder),
                **extra, **({"answers": answers} if (answers := record.answers()) else {}),
                "outputs": {**{name: owner.outputs(name) for name, owner in record.finished().items()},
                            **{name: row["outputs"] for name, row in record.refused.items()}}}
    if args.full:
        looks = flow.read(record.folder)
        shown_steps = []
        for row in observed.get("steps") or ():
            copy = dict(row)
            if isinstance(copy.get("result"), dict) and copy["result"].get("path"):
                copy["result"] = {**copy["result"], "path": record.store.openable(record.root / copy["result"]["path"])}
            if isinstance(copy.get("batch"), list):
                copy["batch"] = [
                    {**item, "path": record.store.openable(record.root / item["path"])} if isinstance(item, dict) and item.get("path") else item
                    for item in copy["batch"]
                ]
            shown_steps.append(copy)
        return {**observed, "steps": shown_steps, "manifest": record.store.openable(record.root / record.manifest),
                **extra, **({"looks": looks} if looks else {}), "state": status, "ok": status not in ("failed", "interrupted")}
    if status == "ok" and args.max_bytes is None and not record.orphaned and (name := after_run.target(record)):
        if after_run.reviewable(record, name, include_models=False):
            return {"state": "ok", "manifest": record.store.openable(record.root / record.manifest),
                    **after_run.review(record, name, picture_recipes(), include_orders=False),
                    "bundle": after_run.bundle_choices(record)}
        extra["next"] = after_run.next_command(record, name)
    max_bytes = STATUS_BYTES if args.max_bytes is None else args.max_bytes
    diagnosis = None
    # A live runner records its own graph progress. During a wait only
    # probe ComfyUI if that runner already yielded control.
    prompts = any("prompt_id" in graph for graph in (record.current or {}).get("graphs", ()))
    if status != "queued" and (status == "waiting" or prompts or
                               status == "failed" and (record.current or not record.refused)):
        if deadline is None or status != "running":
            from diagnostics import Budget

            diagnosis, details = comfy_triage.status_probe(record, budget or Budget())
            extra.update(details)
    if diagnosis is not None:
        if prompt_status := diagnosis.get("prompt_status"):
            extra["prompt_status"] = prompt_status
        if prompt_status in ("running", "pending"):
            status = "waiting"
        elif prompt_status == "error":
            # A prompt that was stopped together with its run is no error of the run.
            if status != "interrupted" or diagnosis.get("cause") != "interrupted":
                status = "failed"
        elif prompt_status == "unknown" and status == "waiting":
            # The runner already yielded and the server cannot find its prompt.
            status = "interrupted"
        elif prompt_status == "success":
            if status in ("waiting", "interrupted"):
                from comfy_reconcile import RETRY_KINDS

                step = record.current
                kind = record.step(step["id"])["kind"] if step else None
                unfinished_mesh = kind == "mesh" and not (record.folder / step["id"] / "mesh.json").is_file()
                command = "retry" if unfinished_mesh or kind in RETRY_KINDS else "comfy reconcile"
                extra["collect"] = f"./art {command} {shlex.quote(record.manifest)}"
                if status == "waiting":
                    status = "ready"
            elif diagnosis.get("cause") == "timeout":
                status = "ready"
                extra["collect"] = "./art retry " + shlex.quote(record.manifest)
        if diagnosis.get("cause"):
            extra["diagnosis"] = diagnosis
        if "collect" in extra or status in STATUS_ACTIVE:
            extra["next"] = extra.get("collect") or status_command(record.manifest)
        elif status != "ok":
            extra.pop("next", None)
    if status in ("failed", "interrupted"):
        compact = args.max_bytes is None and any(after_run.supported(step) for step in record.steps)
        if "collect" not in extra:
            extra = {**recovery_action(record, status, receipt=compact), **extra}
        if compact:
            return failed_caller_reply(record, status, extra)
    info = record.summary(max_bytes, status=status, extra=extra)
    if status == "ok" and (picture := flow.of_run(record, picture_recipes())):
        # Only the implicit summary budget has extra room for the picture.
        room = max_bytes + (2 * flow.LIMIT if args.max_bytes is None else 0)
        if len(json.dumps({**info, "picture": picture}, ensure_ascii=False, separators=(",", ":")).encode()) + 1 <= room:
            info["picture"] = picture
    return info


def status_records(manifests):
    from broker import positions

    records = [Run(ROOT, path, OUT.parents[1]) for path in manifests]
    watched = list(records)
    for record in records:
        if inner := _inner_run(record):
            watched.append(inner)
    snapshots = {root: positions(root, {r.queue_id() for r in watched if r.root == root and r.queue_id()},
                                 scopes={r.queue_scope() for r in watched if r.root == root and r.queue_scope()})
                 for root in {r.root for r in watched}}
    return [(record, snapshots[record.root]) for record in records]


def wait_status(args):
    from broker import WAIT_CARD, WAIT_PROMPT
    from diagnostics import Budget, SECONDS

    if args.wait < 0:
        raise ValueError("--wait must be a nonnegative number of seconds")
    deadline = time.monotonic() + args.wait
    view = argparse.Namespace(outputs=False, full=False, max_bytes=args.max_bytes)
    notices = {}
    while True:
        records = status_records(args.manifest)
        budget = Budget(min(SECONDS, deadline - time.monotonic()))
        rows = [run_status(record, view, queue, deadline=deadline, budget=budget) for record, queue in records]
        pending = [row for row in rows if row["state"] in STATUS_ACTIVE]
        needs_action = any((row.get("server_notice") and "server" not in row) or not row["ok"] or row.get("collect")
                           or row.get("next", "").startswith("./art queue cancel ")
                           or row["state"] not in STATUS_ACTIVE | {"ok"} for row in rows)
        left = deadline - time.monotonic()
        if not pending or needs_action or left <= 0:
            break
        for (record, _), row in zip(records, rows):
            if row["state"] not in STATUS_ACTIVE:
                continue
            run_id = record.state["id"]
            step = (row.get("inner_run") or {}).get("step") or (record.current or {}).get("id")
            reason = row.get("waiting_for") or {
                "queued": WAIT_CARD,
                "running": "run progress",
                "waiting": WAIT_PROMPT,
            }[row["state"]]
            message = f"{reason} ({step})" if step else reason
            if notices.get(run_id) != message:
                event(run=run_id, waiting_for=message)
                notices[run_id] = message
        time.sleep(min(STATUS_POLL_SECONDS, left))
    if args.full or args.outputs:
        rendered = []
        for (record, queue), state in zip(records, rows):
            row = run_status(record, args, queue)
            for key in ("state", "ok", "next", "before_recover", "after_recover", "recovery_blocked", "collect", "prompt_status",
                        "server", "server_notice"):
                if key in state:
                    row[key] = state[key]
                else:
                    row.pop(key, None)
            rendered.append(row)
        return rendered
    return rows


def cancel_run(manifest):
    import run_cancel

    record = Run(ROOT, manifest, OUT.parents[1])
    return run_cancel.cancel(record, _inner_run(record))


def follow_card(args):
    """An unfinished run has its prompt and its ticket on the card that draws it, whatever card is the default."""
    if args.command == "queue" and (key := getattr(args, "id", None)) is not None:
        if isinstance(key, int):
            return gpu_cards.follow_saved(ROOT, key, args.action)
        return gpu_cards.follow([gpu_cards.ticket(OUT.parents[1], key)], f"Ticket {key}", stored=True)
    named = getattr(args, "run" if args.command == "doctor" else "manifest", None)
    if args.command == "comfy" and getattr(args, "comfy_command", None) == "triage":
        named = args.target
    if not named or args.command not in ("status", "recover", "retry", "doctor", "comfy", "cancel"):
        return
    cards = []
    for manifest in [named] if isinstance(named, str) else named:
        try:
            record = Run(ROOT, manifest, OUT.parents[1])
        except (OSError, ValueError, KeyError, TypeError):
            continue    # the command itself says what is wrong with it
        state = record.state.get("state")
        if args.command in ("status", "recover") and state in ("failed", "interrupted"):
            if not any(graph.get("prompt_id") or graph.get("queue_id")
                       for row in record.unfinished for graph in row.get("graphs", [])):
                continue   # these commands can use the checkpoint without contacting its card
        if state != "ok":
            cards.append((record.state.get("config") or {}).get("gpu_device"))
    gpu_cards.follow(cards, f"Run {named}" if isinstance(named, str) or len(named) == 1 else "These runs")


def statuses(args):
    from diagnostics import Budget

    if getattr(args, "startup", False):
        if len(args.manifest) != 1 or args.wait is not None:
            raise ValueError("Use ./art status LOG --startup with one startup log and without --wait")
        path = local(args.manifest[0])
        return detached_run.startup_status(OUT, path)
    if args.wait is not None:
        rows = wait_status(args)
    else:
        records = status_records(args.manifest)
        budget = Budget()
        rows = [run_status(record, args, queue, budget=budget) for record, queue in records]
    return rows[0] if len(rows) == 1 else {"ok": all(row["ok"] for row in rows), "runs": rows}


def build_parser():
    ap = Parser(
        prog="./art",
        description=("Local AI art generation and tooling workflows for any project. Generate pictures, layers, "
                     "sprites, sound, video and 3D through a calling AI agent, by hand or in ComfyUI. "
                     "Input paths are relative to the checkout. "
                     "Saved jobs under data/artpipe/jobs and run outputs under output/artpipe use the runtime home. "
                     "See facts.home in ./art config for the runtime directory.")
    )
    sub = ap.add_subparsers(dest="command", required=True)
    catalog_cli.register(sub)
    sub.add_parser("list")
    setup = sub.add_parser("setup", help="answer setup questions or install dependencies for a selected job, kind or stage")
    setup.add_argument("--guided", action="store_true", help="set up ComfyUI and the workflow templates interactively")
    setup.add_argument("kinds", metavar="KIND", nargs="*", help="install pinned tools plus these capabilities' models")
    setup.add_argument("--tools", action="store_true", help="install tools selected by KIND, --job or --stage")
    setup.add_argument("--job", help="select the exact dependencies of a job")
    setup.add_argument("--user-confirmed", action="store_true", help="confirm the model downloads for this setup command")
    setup.add_argument("--stage", action="append", help="install the named tool stage and its prerequisites (repeatable)")
    setup.add_argument("--set", nargs="+", metavar="KEY=VALUE", help="record setup answers or device settings")
    setup.add_argument("--unattended", action="store_true",
                       help="fill unanswered settings, allowing downloads within a disk-based limit")
    setup.add_argument("--by", default="caller", help="who gave the answers: user, or caller when the agent chose")
    licenses = sub.add_parser("licenses", help="record verified downloads in LICENSES.md")
    licenses.add_argument("--download", nargs="+", required=True, metavar="ID", help="exact download-log IDs")
    art_config.add_parser(sub)
    p = sub.add_parser("route", help="choose a first step or get a named order")
    p.add_argument("goal", nargs="*", help="step name or quoted goal")
    p.add_argument("--for", dest="original_goal", metavar="GOAL", help="select one or more menu numbers, names or quoted rows in order")
    route_detail = p.add_mutually_exclusive_group()
    route_detail.add_argument("--full", action="store_true", help="show all details, examples, licences and fit evidence")
    route_detail.add_argument("--way", metavar="N", help="show one numbered way, with its settings and terms")
    describe = sub.add_parser("describe", help="fields for a step kind or a brief goal")
    describe.add_argument("kind", nargs="?", metavar="KIND_OR_GOAL")
    describe.add_argument("more_kinds", nargs="*", metavar="KIND_OR_GOAL")
    describe_detail = describe.add_mutually_exclusive_group()
    describe_detail.add_argument("--full", action="store_true", help="show the complete contract")
    describe_detail.add_argument("--all", action="store_true", help="show the compact contracts for every kind")
    describe_detail.add_argument("--field", metavar="NAME", help="show just one field of a named kind or goal")
    describe.add_argument("--with-priors", action="store_true", help="include survey data in a full picture contract")
    asset = sub.add_parser("asset", help="validate a 25d.json package or print its schema")
    asset.add_argument("file", nargs="?")
    asset.add_argument("--schema", action="store_true")
    sub.add_parser("check", help="preflight every recipe offline").add_argument(
        "--core",action="store_true",help="omit input slot details")
    comfy_cli.add_parser(sub)
    portable.add_parser(sub)
    set_registry.add_parser(sub)
    refbrief.add_parser(sub)
    reviewlog.add_parser(sub)
    six_run.add_parser(sub)
    image_inspect.add_parser(sub)
    clips = sub.add_parser("motions", **({"help": "reviewed CC0 motion clips"} if held.on() else {}))
    clips.add_argument("action", nargs="?", choices=("list", "show", "fetch"))
    clips.add_argument("name", nargs="?")
    doctor_parser(sub)
    p = sub.add_parser("plan", help="preflight a brief or job offline")
    p.add_argument("file", help="JSON path, inline object, or - for stdin")
    plan_flags(p)
    p.add_argument("--choice-details", action="store_true", help="show model choice evidence for an incomplete job")
    p.add_argument("--receipt", action="store_true", help="with --save, return the job and next check")
    p.add_argument("--inputs",help="JSON binding template slots to project-relative files")
    hardware = sub.add_parser("host",help="inspect hardware and optional requirements")
    hardware.add_argument("--budget",default="{}",help="JSON with min_vram_mib, min_ram_mib or min_disk_mib")
    hardware.add_argument("--cuda-mib",type=int,help="opt in to a bounded NVIDIA allocation and readback test")
    models = sub.add_parser("models",help="list model profiles and loader slots")
    models.add_argument("name",nargs="?")
    models.add_argument("--local",action="store_true",help="list unclassified local files in the model folders")
    models.add_argument("--write-licenses", action="store_true", help="refresh locked components in LICENSES.md")
    models.add_argument("--plan", nargs="+", metavar="KIND", help="inventory required and optional downloads")
    models.add_argument("--tasks", nargs="*", metavar="TASK",
                        help="tested model choices per 2D character task (base_image, hand_repair, crop_repair, turn_step, expression)")
    models.add_argument("--for", dest="for_goal", metavar="GOAL",
                        help="shortlist installed and downloadable models for a goal or step (combine with --ref, --style, --family, --model, --type, --commercial)")
    models.add_argument("--style", dest="for_style", metavar="STYLE",
                        help="style tag or phrase for --for shortlist (secondary when --ref is also given)")
    models.add_argument("--family", dest="for_family", metavar="FAMILY",
                        help="filter --for shortlist to an open model family (e.g. klein, sdxl, qwenedit, zimage, anime)")
    models.add_argument("--ref", dest="for_refs", action="extend", nargs="+", metavar="IMAGE",
                        help="one or more reference images to steer --for shortlist ('Match this')")
    models.add_argument("--offline", action="store_true",
                        help="use only local cache and installed records for --for, --search, or --priors")
    models.add_argument("--search", nargs="?", const="", default=None, metavar="QUERY",
                        help="search public Civitai models/LoRAs (filter with --type, --base, --tag, --commercial, --sfw)")
    models.add_argument("--priors", metavar="TARGET",
                        help="inspect Civitai priors, prompt style, safetensors header and by-hash match for ID/URL/hash/file")
    models.add_argument("--tag", metavar="TAG", help="filter --search by Civitai tag")
    models.add_argument("--sort", default="Highest Rated",
                        choices=("Highest Rated", "Most Downloaded", "Newest"),
                        help="sort order for --search (default Highest Rated)")
    models.add_argument("--commercial", action="store_true",
                        help="filter --search to models permitting commercial generated images")
    models.add_argument("--limit", type=int, default=8, help="max results for --search (default 8, max 50)")
    models.add_argument("--sfw", action="store_true", default=None,
                        help="opt-in: limit --for, --search and --priors to SFW-rated Civitai entries (setting civitai_sfw)")
    models.add_argument("--inspect-headers", action="store_true",
                        help="also read remote .safetensors headers via HTTP 206 Range during --search")
    install_flags(models)
    fetch_flags(models, positional=False)
    fetch_cmd = sub.add_parser("fetch", help="fetch, verify (python -I) and register a Hugging Face or Civitai .safetensors model")
    fetch_flags(fetch_cmd, positional=True)
    tune_cmd = sub.add_parser("tune", help="opt-in caller-triggered model tuning, finalist comparison, and drift checks")
    tune_cmd.add_argument("target", nargs="?", help="model, profile, or LoRA ID to tune")
    tune_cmd.add_argument("--base", dest="tune_base", help="base model ID when tuning a LoRA")
    tune_cmd.add_argument("--compare", nargs="+", metavar="MODEL", help="compare 2 or more finalist models on identical 8-style cells")
    tune_cmd.add_argument("--style", dest="tune_style", help="filter --compare to one canonical style")
    tune_cmd.add_argument("--plan-only", action="store_true", help="gather priors, build candidates, and estimate GPU cost without rendering")
    tune_cmd.add_argument("--check-drift", action="store_true", help="re-render stored canary anchor and flag pixel/Oklab/DINOv3 drift")
    tune_cmd.add_argument("--reproduce", action="store_true", help="run single-pass Civitai reproduction canary for target")
    tune_cmd.add_argument("--quick", action="store_true", help="with --reproduce: re-render only stored exact-seed copies (about 4 renders) against stored seed baselines")
    tune_cmd.add_argument("--fields", dest="tune_fields", metavar="JSON",
                          help="job fields passed to every render unchanged, e.g. '{\"offload\": \"lowvram\"}' (offload, variant, weight_dtype)")
    tune_cmd.add_argument("--items", type=int, help="with --reproduce: reference images per model (default 16; --quick default 4)")
    tune_cmd.add_argument("--task", dest="tune_task", metavar="BLOCK", help="also score every candidate with this block's own checks (cutout, hands); the profile is stored apart as <target>__BLOCK.json")
    tune_cmd.add_argument("--refs", dest="tune_refs", nargs="+", metavar="IMAGE", help="tune against your own reference images (\"match this\"): each conditions the render and is scored by DINOv3 likeness to itself; the profile is stored apart as <target>__refs.json")
    tune_cmd.add_argument("--refs-prompt", dest="tune_refs_prompt", metavar="TEXT", help="with --refs: the prompt used for every reference (default: a new image of the same subject in the same style)")
    tune_cmd.add_argument("--sweep", dest="tune_sweep", metavar="SPEC", help="caller-defined 2D-character task sweep (JSON path, inline object or -); needs an up-front budget, --out DIR and a task from --describe-sweep")
    tune_cmd.add_argument("--describe-sweep", action="store_true", help="print the --sweep spec format, task checks and review policy")
    tune_cmd.add_argument("--dry-run", action="store_true", help="with --sweep: validate and print the model-grouped plan only")
    tune_cmd.add_argument("--no-record", action="store_true", help="with --sweep: do not update the ./art models --tasks overlay")
    tune_cmd.add_argument("--replace-recorded", action="store_true", help="with --sweep: let weaker evidence (preliminary or fewer cases) replace an existing --tasks row; the old row is kept in history")
    tune_cmd.add_argument("--write-checked-in", action="store_true", help="with --sweep: also update workflows/artpipe/character2d/tasks.json")
    tune_cmd.add_argument("--validate-tuner", action="store_true", help="validate ./art tune against 12 planted known-bad configs across 4+ families")
    tune_cmd.add_argument("--max-gpu-minutes", type=float, default=15.0, help="once the first round has used these GPU minutes, the second runs one seed instead of three (default 15)")
    tune_cmd.add_argument("--no-review", action="store_true", default=True, help="score strictly on validated known-answer checks (default)")
    tune_cmd.add_argument("--offline", action="store_true", help="skip live Civitai API queries and use cached/checked-in priors only")
    tune_cmd.add_argument("--priority", type=int, default=1, help="GPU queue priority (default 1)")
    tune_cmd.add_argument("--out", dest="tune_out", help="optional output directory override")
    install = sub.add_parser("install", help="fetch only missing pinned model files")
    install.add_argument("--dry-run", action="store_true", help="verify pins and list planned downloads offline")
    install.add_argument("--full", action="store_true", help="keep all inventory and pin-check rows in the preview")
    install.add_argument("--user-confirmed", action="store_true", help="confirm the model downloads for this install")
    install.add_argument("kinds", nargs="*", metavar="KIND")
    install_flags(install)
    install.add_argument("--no-register-model-paths", action="store_true", help=argparse.SUPPRESS)
    register = sub.add_parser("register",help="pin local files as a new model profile")
    register.add_argument("name")
    register.add_argument("parent")
    register.add_argument("changes",help='JSON with files, optional source, license, budget, precision and costs')
    derive=sub.add_parser("derive",help="plan a copy with another model")
    derive.add_argument("file")
    derive.add_argument("--model",required=True)
    derive.add_argument("--inputs",help="JSON binding template slots to project-relative files")
    derive.add_argument("--step",help="one step ID (default all steps in this family)")
    derive.add_argument("--set",metavar="JSON",help="override settings on selected steps")
    plan_flags(derive)
    status = sub.add_parser("status", help="summarize a run for review")
    viewer = sub.add_parser("view3d", help="open 3D models in a local browser viewer")
    viewer.add_argument("models", nargs="*", metavar="RUN/STEP|FILE", help="finished run steps or GLB, OBJ, STL and PLY files")
    viewer.add_argument("--reference", action="append", default=[], metavar="IMAGE", help="show a reference picture beside the model")
    viewer.add_argument("--views", action="append", default=[], metavar="VIEWS.JSON", help="show registered reference pictures from a camera sheet")
    viewer_mode = viewer.add_mutually_exclusive_group()
    viewer_mode.add_argument("--sample", nargs="?", const="marker", choices=("marker", "suite"),
                             help="show an original synthetic model or the full inspection suite")
    viewer_mode.add_argument("--stop", action="store_true", help="stop this checkout's viewer")
    status.add_argument("manifest", nargs="*", help="run ID, manifest path or name of a saved job; without one the latest runs are listed")
    status.add_argument("--wait", nargs="?", type=int, const=STATUS_WAIT_SECONDS, metavar="SECONDS",
                        help=f"wait for completion or action (default with --wait: {STATUS_WAIT_SECONDS} seconds)")
    view = status.add_mutually_exclusive_group()
    view.add_argument("--max-bytes", type=int,
                      help=f"summary byte budget including newline (default {STATUS_BYTES}, minimum 256; picture guidance can extend the default)")
    view.add_argument("--full", action="store_true", help="return the complete manifest")
    view.add_argument("--outputs", action="store_true", help="list completed named and typed outputs")
    view.add_argument("--startup", action="store_true", help="follow the startup log from a detached run")
    after = sub.add_parser("next", help="review a finished stage and see its possible follow-up orders")
    after.add_argument("picture", metavar="RUN/STEP")
    stage_view = after.add_mutually_exclusive_group()
    stage_view.add_argument("--full", action="store_true", help="show the full review and all its options")
    stage_view.add_argument("--stage", choices=(*flow.STAGES, "new_draft"), help="show one stage with its settings and ranges")
    saw = sub.add_parser("saw", help="record what you saw or heard and choose whether to continue")
    saw.add_argument("picture", metavar="RUN/STEP")
    saw.add_argument("text", nargs="+")
    saw.add_argument("--decision", choices=("accept", "continue", "stop"), help="record how to proceed after the observation")
    cancel_cmd = sub.add_parser("cancel", help="cancel one named run and its own queued tickets")
    cancel_cmd.add_argument("manifest", help="run ID or manifest path")
    recover=sub.add_parser("recover",help="plan unfinished steps, verifying reused files")
    recover.add_argument("manifest")
    recover.add_argument("--again", metavar="STEP", help="also redo this finished step and what uses it")
    recover.add_argument("--seed", type=int, help="new seed for the --again step")
    plan_flags(recover)
    recover.add_argument("--receipt", action="store_true", help="with --save, return a short recovery receipt")
    def reject_bundle_destination(_):
        raise argparse.ArgumentTypeError(BUNDLE_STAGING)

    bundle=sub.add_parser("bundle",help="stage selected outputs in output/review")
    bundle.add_argument("--out", "--dest", type=reject_bundle_destination, help=argparse.SUPPRESS)
    bundle.add_argument("--full", action="store_true", help="include the staged asset inventories")
    bundle.add_argument("manifest")
    bundle.add_argument("steps",nargs="+")
    sheet_cmd = sub.add_parser("sheet", help="write a labeled review sheet from a JSON layout")
    sheet_cmd.add_argument("layout", help="JSON path, inline object, or - for stdin")
    sheet_cmd.add_argument("--out", required=True, help="a .png path, or a folder for a stamped file plus latest.png and latest.jpg")
    sheet_cmd.add_argument("--strict", action="store_true", help="fail when a cell image is missing")
    runner = sub.add_parser("run", help="execute a job")
    runner.add_argument("file", help="saved job name, JSON path, inline object, or - for stdin")
    runner.add_argument("--cache", action="store_true", help="reuse verified, cacheable plugin outputs")
    runner.add_argument("--share-gpu", action="store_true", help="allow measured direct workers to share one GPU")
    retry = sub.add_parser("retry", help="run unfinished steps, collecting completed prompts")
    retry.add_argument("manifest")
    retry.add_argument("--device", choices=("cpu",), help="retry the current unfinished step on CPU")
    for command in (runner, retry):
        command.add_argument("--full", action="store_true", help="keep the full run reply")
    mk = sub.add_parser("make")
    for command in (runner, retry, mk):
        command.add_argument("--priority", type=int, default=CALLER_PRIORITY, help="GPU queue priority, higher first (default 2)")
        command.add_argument("--timeout", type=int, help="seconds to wait per prompt or Qwen call (default unlimited)")
        command.add_argument("--overlap-cpu", action="store_true", help="overlap independent CPU work with ComfyUI")
        command.add_argument("--detach", action="store_true",
                             help="answer once the run has a manifest and let it go on by itself; follow next")
    mk.add_argument("kind", choices=sorted(ROUTE), metavar="KIND")
    mk.add_argument(
        "settings", nargs="?", default="{}", help="one JSON object or - for stdin"
    )
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.command == "view3d":
        import viewer3d

        no_servers.refuse_job(runtime_home)
        return viewer3d.command(args, ROOT, runtime_home)
    if args.command in ("run", "retry", "make") or args.command == "comfy" and getattr(args, "comfy_command", None) in ("start", "stop"):
        no_servers.refuse_job(OUT.parents[1])
    follow_card(args)
    ticket_lookup = args.command == "queue" and isinstance(getattr(args, "id", None), str)
    if not ticket_lookup and args.command in ("run", "retry", "make", "queue", "comfy", "host", "plan", "doctor",
                                             "route", "inspect", "tune"):
        gpu_cards.bind(launching=args.command == "comfy" and getattr(args, "comfy_command", None) == "start"
                       and getattr(args, "profile", None) != "cpu")
    if args.command in ("run", "retry", "make") and detached_run.requested(args):
        view = argparse.Namespace(outputs=False, full=False, max_bytes=None)
        return detached_run.reply(args, OUT, cwd=ROOT,
                                  state=lambda manifest: run_status(*[(r, view, q) for r, q in status_records([manifest])][0]))
    if args.command == "motions":
        held.refuse(["motions"], held.MODELS)
        return motions.command(runtime_home, args.action, args.name)
    if args.command == "comfy":
        with profiles.validated_profiles():
            if getattr(args, "comfy_job", None):
                args.steps = validate(chosen(read_job(args.comfy_job)))["steps"]
            return comfy_cli.command(args)
    if args.command in ("next", "saw"):
        import after_run

        name, step = flow.place(args.picture)
        record = Run(ROOT, name, OUT.parents[1])
        carried = step in record.carried
        if carried:
            record = Bindings(ROOT, OUT.parents[1]).origin(step, record.carried[step])
            record.verified(step)
        step = after_run.target(record, step)
        if step in record.done and after_run.reviewable(record, step):
            unchanged = record.unchanged(step)
            if args.command == "saw":
                if args.decision == "accept" and (unchanged or record.awaiting_review(step)):
                    error = ValueError("Choose continue or stop. The checkpoint still needs a choice or the output has no change.")
                    error.next = shlex.join(["./art", "next", f"{record.folder.name}/{step}"])
                    raise error
                flow.say(record, step, " ".join(args.text), args.decision)
                result = after_run.review(record, step, picture_recipes())
                if unchanged:
                    result["next"] = (status_command(record.manifest, wait=False) if result.get("decision") == "stop"
                                      else shlex.join(["./art", "next", result["stage"]]))
                reply = {key: value for key, value in {**result, "looked_at": [step]}.items()
                         if key in ("ok", "stage", "decision", "looked_at", "choices", "save", "fill", "next", "after_view", "details")}
                if carried:
                    reply["run"] = record.folder.name
                return reply
            picture = flow.stage(flow._origin(record.step(step), record.steps))
            if not unchanged and (args.stage or args.full and picture):
                return (flow.full(record, step, picture_recipes()) if args.full
                        else flow.review_reply(record, step, picture_recipes(), selected=args.stage))
            reply = after_run.review(record, step, picture_recipes(), full=args.full,
                                     force_orders=record.awaiting_review(step) or unchanged)
            if carried:
                reply["input"] = f"@{record.folder.name}:{step}"
            return reply
        if args.command == "saw":
            return flow.say(record, step, " ".join(args.text), args.decision)
        if args.full:
            return flow.full(record, step, picture_recipes())
        return flow.review_reply(record, step, picture_recipes(), selected=args.stage)
    if args.command == "asset":
        if args.schema:
            return {"ok": True, "schema": asset25d.SCHEMA}
        if not args.file:
            raise ValueError("Supply a 25d.json file or --schema")
        path = local(args.file)
        files = asset25d.validate(read_job(args.file), path.parent)
        return {"ok": True, "schema": asset25d.VERSION, "files": len(files)}
    if args.command == "sheet":
        return sheet_command(args)
    if args.command == "brief":
        return refbrief.dispatch(args)
    if args.command == "reviews":
        return reviewlog.dispatch(args)
    if args.command == "character":
        return six_run.command(args)
    if args.command == "inspect":
        return image_inspect.dispatch(args)
    if args.command == "set":
        home = OUT.parents[1]
        bindings = Bindings(ROOT, home)

        return set_registry.dispatch(
            args,
            checkout=ROOT,
            home=home,
            validate_fn=validate,
            run_fn=run,
            resolve_run_ref=lambda ref: _resolve_sheet_ref(bindings, ref),
        )
    if args.command != "check" and registry.ERRORS:
        raise ValueError(f"Invalid capability registry: {registry.ERRORS}")
    if args.command == "queue" and args.action == "add":
        args.job = job_path(args.job)
    if args.command in ("catalog", "queue"):
        adding = args.command == "queue" and args.action == "add"
        return catalog_cli.dispatch(OUT.parents[1], args, (lambda job: validate(chosen(job))) if adding else validate, run, api, checkout=ROOT, locks=locks)
    if args.command == "describe" and args.field is not None and (not args.kind or args.more_kinds or args.kind in (
            "set", "brief", "extensions", "inspect", "catalog", "queue", "civitai", "fetch", "tune")):
        raise ValueError("Use ./art describe KIND --field NAME with one step kind or goal")
    if args.command == "describe":
        if args.all and args.kind:
            raise ValueError("Use ./art describe --all without a kind")
        if args.with_priors and (not args.full or args.kind not in profiles.IMAGE_KINDS or args.more_kinds):
            raise ValueError("Use ./art describe KIND --full --with-priors with one picture kind")
        if not (args.kind or args.all or args.full):
            return {"ok": True, "next": "./art route", "examples": {
                kind: f"./art describe {kind}" for kind in held.offered(("image", "edit", "layerise", "video", "voice", "fx", "model", "brief"))},
                "all": "./art describe --all"}
    if args.command == "describe" and not args.more_kinds and args.kind == "set":
        return set_registry.describe()
    if args.command == "describe" and not args.more_kinds and args.kind == "brief":
        return refbrief.describe()
    if args.command == "describe" and not args.more_kinds and args.kind == "extensions":
        from user_extensions import SCHEMAS, inventory
        cfg = art_config.load()
        rows = {group: inventory(group, cfg) for group in SCHEMAS}
        return {"ok": True, "extensions": {group: {name: {**ext.manifest, **ext.record()}
                                                   for name, ext in records.items()}
                                           for group, (records, _) in rows.items()},
                "problems": [p for _, errors in rows.values() for p in errors]}
    if args.command == "describe" and not args.more_kinds and args.kind == "inspect":
        return image_inspect.describe()
    if args.command == "describe" and not args.more_kinds and args.kind in ("catalog", "queue"):
        return catalog_cli.describe()
    if args.command == "describe" and not args.more_kinds and args.kind == "civitai":
        import civitai
        return civitai.describe()
    if args.command == "describe" and not args.more_kinds and args.kind == "fetch":
        import model_fetch
        return model_fetch.describe()
    if args.command == "config":
        return art_config.command(args, diagnostic_hardware)
    if args.command == "describe" and not args.more_kinds and args.kind == "tune":
        import model_tuner
        return model_tuner.describe()
    if args.command == "setup":
        import setup_settings
        selecting = args.tools or args.kinds or args.job or args.stage
        if args.guided:
            import setup_guided

            return setup_guided.command(art=sys.modules[__name__], alone=not (
                selecting or args.set or args.unattended or args.user_confirmed or args.by != "caller"))
        if args.user_confirmed and (not (args.kinds or args.job) or args.tools or args.stage):
            raise ValueError("--user-confirmed requires setup KIND or setup --job JOB with model downloads")
        if args.unattended:
            if args.set or selecting or args.by != "caller":
                raise ValueError("Use ./art setup --unattended on its own")
        if args.set or args.unattended:
            if selecting:
                raise ValueError("Use ./art setup --set on its own")
            answer = setup_settings.store(args.set or (), by=args.by, unattended=args.unattended)
            setup_settings.prepare_cli(ROOT / "tools/artpipe", tuple(sys.modules.values()))
            return answer
        if not selecting:
            return setup_settings.status()
        if sum(map(bool, (args.kinds, args.job, args.stage))) != 1:
            raise ValueError("Select tools with ./art setup --tools KIND, --tools --job JOB or --tools --stage NAME")
        import setup_runtime
        if args.stage:
            held.refuse(args.stage, held.STAGES)
            report = setup_runtime.command(args.stage)
            return {**report, "next": dependency_check(None)} if report["ok"] else report
        import installation
        steps = validate(chosen(read_job(args.job)), slots={})["steps"] if args.job else installation.defaults(args.kinds)
        inventory = installation.Plan(runtime_home, model_registry.Registry(locks()), steps, missing_packages)
        model_args = () if args.tools else (["--job", args.job] if args.job else args.kinds)
        if model_args:
            installation.require_download_permission(
                runtime_home, inventory.download, user_confirmed=args.user_confirmed,
                command=shlex.join(["./art", "setup", *model_args]))
            if args.user_confirmed:
                model_args = [*model_args, "--user-confirmed"]
        report = setup_runtime.command(inventory.setup_stages, model_args,
                                       storage_error=inventory.storage_error() if model_args else None)
        return {**report, "next": dependency_check(args.job, args.kinds)} if report["ok"] else report
    if args.command == "licenses":
        import download_licenses
        return download_licenses.record(runtime_home, model_registry.LICENSES, args.download)
    if args.command == "portable":
        return portable.command(ROOT, args)
    if args.command == "cancel":
        return cancel_run(args.manifest)
    if args.command=="host":
        return host(read_job(args.budget),args.cuda_mib)
    if args.command == "fetch":
        import model_fetch
        return model_fetch.fetch(
            args.fetch, model_id=args.fetch_id, model_type=args.fetch_type, base_model=args.fetch_base,
            settings_file=args.fetch_settings, token_path=args.fetch_token_path,
            max_download_bytes=args.max_download_bytes, write_license=args.write_license,
            user_confirmed=args.user_confirmed, dev=args.dev_downloads,
            home=OUT.parents[1], license_doc_path=ROOT / "docs/artpipe/LICENSES.md",
        )
    if args.command == "tune":
        import model_tuner
        job_fields = json.loads(args.tune_fields) if args.tune_fields else None
        if job_fields is not None and not isinstance(job_fields, dict):
            raise ValueError("--fields must be a JSON object")
        if args.describe_sweep:
            import tune_sweep
            return tune_sweep.describe()
        if args.tune_sweep:
            import tune_sweep
            if not args.tune_out:
                raise ValueError("--sweep needs --out DIR")
            spec_doc = parse_document(sys.stdin.read() if args.tune_sweep == "-" else (
                args.tune_sweep if args.tune_sweep.lstrip().startswith("{")
                else Path(args.tune_sweep).expanduser().read_text(encoding="utf-8-sig")))
            return tune_sweep.run_sweep(
                spec_doc, out_dir=Path(args.tune_out).expanduser(), priority=args.priority, dry_run=args.dry_run,
                record_task=not args.no_record, write_checked_in=args.write_checked_in,
                replace_recorded=args.replace_recorded, root=ROOT, home=OUT.parents[1])
        if args.validate_tuner:
            return model_tuner.validate_tuner(home=OUT.parents[1], out_dir=args.tune_out, priority=args.priority)
        if args.compare:
            models_list = ([args.target, *args.compare] if args.target else list(args.compare))
            return model_tuner.compare_models(
                models_list,
                style_filter=args.tune_style,
                plan_only=args.plan_only,
                offline=args.offline,
                priority=args.priority,
                home=OUT.parents[1],
                job_fields=job_fields,
                task=args.tune_task,
            )
        if not args.target:
            raise ValueError("Specify TARGET (e.g. ./art tune klein --plan-only) or --compare A B or --validate-tuner")
        if args.reproduce:
            import repro_canary
            if args.quick:
                return repro_canary.quick_check(args.target, n=args.items or 4, home=OUT.parents[1], priority=args.priority)
            return repro_canary.run_model_repro_canary(args.target, per_model=args.items or 16, home=OUT.parents[1], priority=args.priority)
        return model_tuner.tune(
            args.target,
            base_model=args.tune_base,
            plan_only=args.plan_only,
            check_drift=args.check_drift,
            max_gpu_minutes=args.max_gpu_minutes,
            no_review=args.no_review,
            offline=args.offline,
            priority=args.priority,
            out_dir=args.tune_out,
            home=OUT.parents[1],
            job_fields=job_fields,
            task=args.tune_task,
            refs=args.tune_refs,
            refs_prompt=args.tune_refs_prompt,
        )
    if args.command=="models":
        if args.for_goal:
            if (args.search is not None or args.priors or args.fetch or args.local
                    or args.write_licenses or args.plan or args.job or args.component or args.tasks is not None):
                raise ValueError("Use --for separately from --search, --priors, --fetch, --tasks, and --plan")
            if args.name and args.model:
                raise ValueError("Supply either positional NAME or --model with --for, not both")
            import civitai
            return civitai.shortlist_models(
                args.for_goal,
                style=args.for_style,
                family=args.for_family,
                model=args.model or args.name,
                model_type=args.fetch_type,
                refs=args.for_refs,
                commercial_only=args.commercial,
                limit=args.limit,
                inspect_headers=args.inspect_headers,
                home=OUT.parents[1],
                root=ROOT,
                allow_network=not args.offline,
                sfw_only=args.sfw,
            )
        if args.for_style or args.for_family or args.for_refs:
            raise ValueError("--style, --family, and --ref require --for GOAL")
        if args.search is not None:
            if args.fetch or args.priors or args.name or args.local or args.write_licenses or args.plan or args.tasks is not None:
                raise ValueError("Use --search separately from other ./art models modes (combine with --type, --base, --tag, --commercial, --limit)")
            import civitai
            return civitai.search_models(
                args.search,
                model_type=args.fetch_type,
                base=args.fetch_base,
                tag=args.tag,
                sort=args.sort,
                commercial_only=args.commercial,
                limit=args.limit,
                inspect_headers=args.inspect_headers,
                home=OUT.parents[1],
                allow_network=not args.offline,
                sfw_only=args.sfw,
            )
        if args.priors:
            if args.fetch or args.name or args.local or args.write_licenses or args.plan or args.tasks is not None:
                raise ValueError("Use --priors separately from other ./art models flags")
            import civitai
            return civitai.priors(args.priors, home=OUT.parents[1], allow_network=not args.offline, sfw_only=args.sfw)
        if args.fetch:
            if args.name or args.local or args.write_licenses or args.plan or args.tasks is not None:
                raise ValueError("Use --fetch separately from other ./art models flags")
            import model_fetch
            return model_fetch.fetch(
                args.fetch, model_id=args.fetch_id, model_type=args.fetch_type, base_model=args.fetch_base,
                settings_file=args.fetch_settings, token_path=args.fetch_token_path,
                max_download_bytes=args.max_download_bytes, write_license=args.write_license,
                user_confirmed=args.user_confirmed, dev=args.dev_downloads,
                home=OUT.parents[1], license_doc_path=ROOT / "docs/artpipe/LICENSES.md",
            )
        if args.tasks is not None:
            if args.name or args.local or args.write_licenses or args.plan or args.job or args.model or args.component:
                raise ValueError("Use --tasks separately from other ./art models flags")
            import model_tasks
            return model_tasks.query_tasks(args.tasks, root=ROOT, home=OUT.parents[1])
        if args.plan or args.job or args.model or args.component:
            if args.name or args.local or args.write_licenses:
                raise ValueError("Use --plan separately from model detail and license generation")
            return install_command(args)
        if args.write_licenses:
            if args.name or args.local:
                raise ValueError("Use ./art models --write-licenses without a name or --local")
            return model_registry.license_doc(model_registry.Registry(), write=True)
        if isinstance(args.name, str) and args.name.lower().startswith(("civitai:", "sha256:", "https://civitai.com/", "http://civitai.com/")):
            import civitai
            return civitai.priors(args.name, home=OUT.parents[1], allow_network=not args.offline, sfw_only=args.sfw)
        held.refuse([args.name], held.MODELS)
        listed = profiles.catalog(args.name,args.local,locks())
        return listed if args.name or held.on() else held.offered(listed, held.MODELS)
    if args.command == "install":
        return install_command(args)
    if args.command=="register":
        return profiles.register(args.name,args.parent,read_job(args.changes))
    if args.command=="derive":
        job, matches=profiles.derive(validate(bind_inputs(read_job(args.file),args.inputs), no_tuned=args.no_tuned), args.model, args.step,
                                     read_job(args.set) if args.set else None)
        return {**plan(job,args.brief,args.save, no_tuned=args.no_tuned, resumed=True), "changed":matches}
    if args.command == "status":
        if not args.manifest:
            latest = list(islice(recent(Store(ROOT, OUT.parents[1])), 10))
            return {"ok": True, "runs": latest, "next": f"./art status {latest[0]['run']}" if latest else "./art route"}
        return statuses(args)
    if args.command in ("recover","bundle","retry"):
        record=Run(ROOT,args.manifest,OUT.parents[1])
        if args.command == "retry":
            with record.sole_retry() as begun:
                record = Run(ROOT, args.manifest, OUT.parents[1])      # as it is now that nobody else can retry it
                pending = record.remaining(retry=True)
                if args.device:
                    import gpu_wait

                    current = (record.current or {}).get("id")
                    step = next((s for s in pending["steps"] if s["id"] == current), None)
                    if step is None or not gpu_wait.supports_cpu(step):
                        raise ValueError("The current unfinished step has no CPU device option")
                    step["device"] = args.device
                answer = run(pending, previous=record, alone=True, timeout=args.timeout, on_start=begun,
                             overlap_cpu=args.overlap_cpu, priority=args.priority)
                return caller_run(answer, args.full)
        if args.command=="bundle":
            result = record.bundle(args.steps)
            review_path = record.store.local(result["review"])
            result.update(state="staged", folder=record.store.openable(review_path.parent))
            if args.full:
                result["inventory"] = json.loads(review_path.read_text(encoding="utf-8"))
            return result
        if args.seed is not None and args.again is None:
            raise ValueError("--seed needs --again STEP")
        if args.receipt and not args.save:
            raise ValueError("--receipt needs --save NAME")
        notes = []
        rest = record.remaining(again=args.again, seed=args.seed, prompt_state=comfy_server.plan_prompt_state,
                                notes=notes)
        result = plan(rest, args.brief or args.receipt, args.save, no_tuned=args.no_tuned, resumed=True)
        if notes:
            result.setdefault("warnings", []).extend(notes)
        if args.receipt and result.get("saved"):
            from first_order import receipt

            result = receipt(result)
        return {**result, "reused": list(rest.get("carried", {}))}
    if args.command == "route":
        return route_command(args.goal, args.original_goal, args.full, args.way)
    if args.command == "check":
        return check(args.core, parser=ap)
    if args.command == "describe":
        import route_fields

        requested = {args.kind, *args.more_kinds} if args.kind else None
        held.refuse(requested or ())
        hidden = held.names()
        fields = contract.describe(deprecations=requested)
        full = args.full or args.field is not None
        if args.kind == "identity" and not args.more_kinds:
            route = steer.route("identity", KINDS, ROUTE, hidden=hidden)
            fixed = route.get("fixed", {})
            if not full:
                return {"ok": True, "step_fields": {"identity": route_fields.quick_description(
                    "identity", steer.describe("edit", fields["edit"], hidden=hidden), route)},
                    "more": route_fields.details("./art describe identity", "--field NAME")}
            result = {"ok": True, "goal": "identity", "steps": route["steps"],
                      "step_fields": {"identity": {"required": route["required"],
                                      "fields": list(dict.fromkeys([k for k in fields["edit"]["fields"]
                                                if k not in fixed] + ["id", "seed", "variants"])),
                                      "fixed": fixed, "mask": "white edits, black preserves, gray blends"}},
                      "related": {k:fields[k] for k in ("image", "pose", "repair")}}
            return route_fields.one_field("identity", args.field, result) if args.field is not None else result
        goals, templates, goal_routes = {}, {}, {}
        if args.kind is not None:
            names = [args.kind, *args.more_kinds]
            recipe_by_stem = None
            for goal in dict.fromkeys(name for name in names if name not in fields):
                if goal in steer.FLOWS or goal in steer.chain_recipes.RECIPES:
                    route = steer.route(goal, KINDS, ROUTE, hidden=hidden)
                    goal_routes[goal] = route
                    keys = ("limitations", "steps", "required", "optional", "nested", "defaults", "fixed",
                            "overrides", "description", "start", "brief", "engine_fields", "guides")
                    goals[goal] = flow.opened(goal, {key: route[key] for key in ("read_first", *keys) if key in route})
                    goals[goal]["ways"] = f"./art route {goal}"
                else:
                    if recipe_by_stem is None:
                        recipe_by_stem = {}
                        if WORK.is_dir():
                            for p in sorted(WORK.glob("*.json")):
                                if p.is_symlink() or p.name.endswith(".lock.json") or p.name == "engines.json":
                                    continue
                                if hidden and hidden.intersection(held.named(json.loads(p.read_text(encoding="utf-8")))):
                                    continue
                                recipe_by_stem[p.stem] = p
                    if goal not in recipe_by_stem:
                        raise ValueError(f"Unknown kind or goal {goal!r}. See ./art route or ./art list")
                    path = recipe_by_stem[goal]
                    doc = parse_document(path.read_text(encoding="utf-8"))
                    slots = {}
                    validate(doc, slots=slots)
                    rel_path = f"workflows/artpipe/{path.name}"
                    plan_cmd = f"./art plan {rel_path}"
                    if slots:
                        sample = json.dumps({k: f"<{t[0]}>" for k, t in slots.items()}, separators=(",", ":"))
                        plan_cmd += f" --inputs '{sample}'"
                    tmpl = {
                        "template": rel_path,
                        **({"description": doc["description"]} if doc.get("description") else {}),
                        "inputs": slots,
                        "steps": [{"id": s["id"], "kind": s["kind"]} for s in doc.get("steps", [])],
                        "plan": plan_cmd,
                    }
                    if full:
                        tmpl["document"] = doc
                    templates[goal] = tmpl
            fields = {kind: fields[kind] for kind in names if kind in fields}
        else:
            fields = {kind: schema for kind, schema in held.offered(fields, hidden).items() if kind not in profiles.ALIAS_OF}
        if args.kind and not full:
            from workbench_jobs import short_description

            answer = {"ok": True, "more": route_fields.details(
                f"./art describe {args.kind if not args.more_kinds else 'KIND'}", "--field NAME")}
            if fields:
                answer["step_fields"] = {
                    k: short_description(k, registry.PLUGINS[k]) if registry.hook(k, "workbench")
                    else route_fields.quick_description(k, steer.describe(k, schema, hidden=hidden),
                                                        steer.route(k, KINDS, ROUTE, hidden=hidden))
                    for k, schema in fields.items()}
            if goals:
                answer["goals"] = {}
                for goal, schema in goals.items():
                    if goal in steer.FLOWS:
                        first = steer.FLOWS[goal][0]
                        schema = steer.describe(first, contract.describe(deprecations={first})[first], hidden=hidden)
                    answer["goals"][goal] = route_fields.quick_description(goal, schema, goal_routes[goal])
            if templates:
                answer["templates"] = templates
            return answer

        def placed(kind, shown):
            """Name the main block in front, so a reader of a helper sees what does the whole job."""
            where = block_jobs.place(kind, hidden=hidden) if args.kind is not None else {}
            return {**{k: v for k, v in where.items() if k != "helpers"}, **shown}

        extra = {}
        if any(flow.guided(name, name) for name in requested or ()):
            extra["read_first"] = flow.PATH
        if goals:
            extra["goals"] = goals
        if templates:
            extra["templates"] = templates
        if args.kind in (*profiles.IMAGE_KINDS, *profiles.AUDIO) and not args.more_kinds:
            extra.update({key: fields[args.kind][key] for key in ("default_engine", "choose_model") if key in fields[args.kind]})
        if args.field == "community_priors" and args.kind in profiles.IMAGE_KINDS:
            return {"ok": True, "kind": args.kind, "field": args.field,
                    "value": profiles.community_priors_for_families(profiles.FAMILIES[args.kind])}
        if args.full and args.kind in (*profiles.IMAGE_KINDS, *profiles.AUDIO) and not args.more_kinds:
            models = model_registry.Registry()
            extra["engine_licenses"] = {name: models.usage(name) for name in profiles.FAMILIES[args.kind]}
            for name in sorted(profiles.BUILTIN_VARIANTS):
                if profiles.metadata(name)["family"] in profiles.FAMILIES[args.kind]:
                    extra["engine_licenses"][name] = models.usage(name)
            if "moss" in fields[args.kind].get("engines", {}):
                extra["engine_licenses"]["moss"] = models.usage("moss")
            if args.kind in profiles.IMAGE_KINDS:
                if args.with_priors:
                    if priors := profiles.community_priors_for_families(profiles.FAMILIES[args.kind]):
                        extra["community_priors"] = priors
                else:
                    extra["statistics"] = f"./art describe {args.kind} --field community_priors"
        if full:
            if args.full and args.kind in profiles.FAMILIES and args.kind != "multiview" and not args.more_kinds:
                extra.update(profiles.variant_table(locks(), profiles.FAMILIES[args.kind]))
                extra["server_flags"] = placement.SERVER
            step_fields = {k: placed(k, registry.detail(registry.PLUGINS[k], full=True, hidden=hidden)
                                     if k in registry.PLUGINS else steer.describe(k, schema, hidden=hidden))
                           for k, schema in fields.items()}
            if "animate" in step_fields:
                step_fields["animate"]["types"]["pixel_exact"] = "bool"
            if "interpolate" in step_fields:
                step_fields["interpolate"]["rife"] = contract.interpolate.rife_status(runtime_home)
            result = {"ok": True, **extra, "step_fields": step_fields,
                      "integrity": acceptance.DEFAULTS,
                      "health": {"metrics": health.FIELDS, "optional": health.OPTIONAL,
                                 "measure": ["metric"], "limits": {"metric": ["min", "max", "eq"]}}}
            return route_fields.one_field(args.kind, args.field, result) if args.field is not None else result
        return {"ok": True, **extra, "step_fields": {
            k: placed(k, registry.detail(registry.PLUGINS[k], hidden=hidden) if k in registry.PLUGINS
                      else compact_description(k, schema, hidden=hidden))
            for k, schema in fields.items()}, "details": "./art describe KIND --full"}
    if args.command == "list":
        hidden = held.names()
        offered_kinds = held.offered(KINDS, hidden)
        offered_aliases = {k: {a: v for a, v in group.items() if a not in hidden}
                           for k, group in profiles.ALIASES.items() if k not in hidden}
        return {
            "ok": True,
            "kinds": offered_kinds,
            "aliases": offered_aliases,
            "examples": [Store(ROOT, ROOT).openable(p) for p in examples()],      # code files: short where `./art` stands, also with another home
        }
    if args.command == "doctor":
        if args.run:
            from broker import positions

            record = Run(ROOT, args.run, OUT.parents[1])
            inner = _inner_run(record)
            watched = [record, *([inner] if inner else ())]
            keys = [r.queue_id() for r in watched if r.queue_id()]
            scopes = [r.queue_scope() for r in watched if r.queue_scope()]
            snapshot = positions(record.root, keys, scopes=scopes)
            queue = snapshot.get(record.queue_scope()) or snapshot.get(record.queue_id())
            if inner and inner.observed()["state"] in STATUS_ACTIVE and not _live_ticket(queue):
                child_queue = snapshot.get(inner.queue_scope()) or snapshot.get(inner.queue_id())
                if _live_ticket(child_queue):
                    queue = child_queue
            result = doctor(args.verify, record.steps)
            if queue:
                result["broker_queue"] = queue
                if queue.get("blocked_reason") == "shared_ram" and queue.get("reason"):
                    result.setdefault("warnings", []).append(queue["reason"])
            return scoped_doctor(result, args)
        if args.job in ("brief", "intake") and not job_path(args.job).exists():
            import refbrief_intake
            return {**refbrief_intake.readiness(), "next": "./art describe brief"}
        steps = validate(chosen(read_job(args.job)), slots={})["steps"] if args.job else None
        result = doctor(args.verify, steps, kinds=args.plan)
        if steps is not None or args.plan:
            return scoped_doctor(result, args)
        if args.full:
            return result
        import readiness
        pinned = locks()
        found = readiness.goals(ROUTE, runtime_home, diagnostic_hardware(None), model_registry.Registry(pinned), pinned, missing_packages)
        return readiness.overview(compact_doctor(result), result, found, runtime_home)
    if args.command == "make":
        fields = json.loads(sys.stdin.read() if args.settings == "-" else args.settings)
        return run(chosen({"steps": [{**fields, "id": "asset", "kind": args.kind}]}, brief=True), alone=True,
                   timeout=args.timeout, overlap_cpu=args.overlap_cpu, priority=args.priority)
    if args.command == "plan":
        try:
            if args.receipt and not args.save:
                raise ValueError("--receipt needs --save NAME")
            doc = read_job(args.file)
            answer = plan(bind_inputs(doc, args.inputs), args.brief or args.receipt, args.save, no_tuned=args.no_tuned)
            if args.receipt and answer.get("saved"):
                from first_order import receipt

                return receipt(answer)
            return plan_choice_reply(answer, doc, args)
        except ValueError as exc:
            if args.save:       # the same error with a longer sentence keeps its class, its code and every field of the answer
                said = str(exc).rstrip()
                exc.args = (f"{said}{'' if said.endswith(('.', '!', '?')) else '.'} Job {args.save!r} was not saved. Fix the reported problem and repeat the plan.",)
                exc.saved = False
            raise
    lease_group = broker_runner.group() if os.environ.get("ARTPIPE_BENCH_GROUP") == "1" else contextlib.nullcontext()
    token = broker_runner.share_gpu.set(args.share_gpu and os.environ.get("ARTPIPE_BENCH_GROUP") != "1")
    try:
        with lease_group:
            job_name = None if args.file == "-" or args.file.lstrip().startswith("{") else Path(args.file).stem
            answer = run(chosen(read_job(args.file)), alone=True, cache=args.cache, timeout=args.timeout,
                         overlap_cpu=args.overlap_cpu, priority=args.priority, job_name=job_name)
            return caller_run(answer, args.full)
    finally:
        broker_runner.share_gpu.reset(token)


def cli():
    JOB_FILE.clear()
    restore_help = _reply_help.set("./art --help")
    try:
        result = main()
    except Exception as e:
        if isinstance(e, FileNotFoundError) and e.filename:
            e = caller_files.absent(e.filename, shown(Path(e.filename)))
        code = getattr(e, "code", "invalid_request" if isinstance(e, (ValueError, KeyError, TypeError)) else "runtime_error")
        result = {"ok": False, "error": str(e), "code": code, "type": "urn:artpipe:" + code,
                  "title": code.replace("_", " ").capitalize(),
                  "retryable": isinstance(e, (TimeoutError, ConnectionError))}
        for key in (
            "field", "valid", "usage", "fix_cmd", "next", "manifest", "saved", "download_bytes", "disk_bytes",
            "missing", "model_needs", "setup_fix_cmd", "action", "confirm_flag",
            "current_models_bytes", "current_models_gb", "model_storage_gb", "limit_bytes", "storage_error",
            "cap_set_by", "unseen", "download_gib", "additional_cap_bytes", "additional_cap_gib", "model_paths_restart",
        ):
            if hasattr(e, key):
                result[key] = getattr(e, key)
        codes = getattr(e.__cause__ or e, "codes", None)
        if codes:
            result["codes"] = codes
        if isinstance(e, art_config.ConfigProblem):
            result["problem"] = e.as_dict()
        result = getattr(e, "answer", result)
        if (getattr(e, "manifest", None) and code in ("execution_failed", "acceptance_failed")
                and not ({"--full", "--help"} & set(sys.argv[1:]))):
            with contextlib.suppress(OSError, ValueError):
                result = caller_run(result, False)
    finally:
        help_cmd = _reply_help.get()
        _reply_help.reset(restore_help)
    if type(result) is int:
        return result
    if not result["ok"]:
        result = dict(result)
        if command := error_followup(result, help_cmd):
            result["next"] = command
        if JOB_FILE and "job" not in result:
            result |= {"job": shown(JOB_FILE[0]), "then": "Correct this job file and give the same command again."}
        stand_ins = {word: PLACEHOLDERS[word] for arg in sys.argv[1:] for word in re.split(r"[/:]", arg) if word in PLACEHOLDERS}
        if stand_ins:
            result["replace"] = stand_ins
        if os.environ.get("ARTPIPE_ERROR_DETAILS") == "1" and result.get("type") and "error" in result:
            result.setdefault("detail", result["error"])
        elif "detail" in result and result["detail"] == result.get("error"):
            result.pop("detail")
    if "way_columns" in result:
        from route_fields import route_json

        print(route_json(result))
    else:
        print(json.dumps(result, ensure_ascii=False, separators=(",",":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(cli())
