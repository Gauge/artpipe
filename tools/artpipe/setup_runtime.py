"""Install one self-contained Artpipe runtime. Only explicit kinds request weights."""

import contextlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error

import host_info
from paths import code_root, runtime_home
import probe
from render_lock import render_lock
from setup_tools import Tools, local


STANDALONE_WORKERS = {
    "printprep": {"wheels": "workflows/artpipe/setup/printprep.lock.json", "venv": ".", "space_mib": 1024},
}


def event(**fields):
    print(json.dumps(fields, separators=(",", ":")), file=sys.stderr, flush=True)


def pins():
    lock = json.loads((code_root / "setup.lock.json").read_text(encoding="utf-8"))
    if sys.platform == "win32":
        windows = lock["windows-x86_64"]
        lock = {**lock, "platform": "windows-x86_64", "archives": windows["archives"], "environments": {}}
    for name, worker in STANDALONE_WORKERS.items():
        lock["environments"][name] = worker
        lock["stage_space_mib"][name] = worker["space_mib"]
    return lock


def archive_installed(root, lock, name):
    if name == "python":
        from setup_tools import python_target

        return python_target(root, lock, name).is_dir()
    return (root / "packages" / name).is_dir()


def hardware(root, pci=Path("/sys/bus/pci/devices")):
    info = host_info.inventory(root)
    cards = [{**row, "vendor": "NVIDIA"} for row in probe.nvidia()]
    for device in pci.glob("*"):
        try:
            if not (device / "class").read_text().startswith("0x03"):
                continue
            ident = (device / "vendor").read_text().strip()
            vendor = {"0x1002": "AMD", "0x8086": "Intel", "0x10de": "NVIDIA"}.get(ident, ident)
            if vendor == "NVIDIA" and any(c.get("type") == "cuda" for c in cards):
                continue
            vram = device / "mem_info_vram_total"
            gtt = device / "mem_info_gtt_total"
            ded_mib = int(vram.read_text()) // 2**20 if vram.exists() else None
            gtt_mib = int(gtt.read_text()) // 2**20 if gtt.exists() else None
            if gtt_mib and (ded_mib is None or (ded_mib <= 2048 and gtt_mib > ded_mib * 2)):
                row = {"vendor": vendor, "vram_mib": gtt_mib, "gtt_mib": gtt_mib, "shared_memory": True}
                if ded_mib is not None:
                    row["carveout_vram_mib"] = ded_mib
                cards.append(row)
            else:
                cards.append({"vendor": vendor, "vram_mib": ded_mib})
        except (ValueError, OSError):
            continue
    if not cards and sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        cards.extend(probe.apple_silicon(ram_mib=info.get("ram_mib")))
    synth = [
        {
            "name": c.get("name", c.get("vendor", "unknown")),
            "type": c.get("type", {"AMD": "rocm", "Intel": "xpu", "NVIDIA": "cuda", "Apple": "mps"}.get(c.get("vendor"), "pci")),
            "vram_mib": c.get("vram_mib"),
            "shared_memory": bool(c.get("shared_memory")),
        }
        for c in cards
    ]
    support_meta = host_info.support_facts({**info, "devices": synth})
    return {**info, "devices": cards, "cpu_only": not cards, "support": support_meta}


def template_cards(root):
    from paths import BOOTSTRAP_PLACEMENT
    from setup_settings import configured_gpu_device

    selected = configured_gpu_device(root)
    if selected == "cpu":
        return []
    receipt = root / BOOTSTRAP_PLACEMENT
    if sys.platform == "win32" and receipt.is_file():
        if json.loads(receipt.read_text(encoding="utf-8")).get("windows_packages") == "cpu":
            return []
    pins_text = (code_root / "comfyui.requirements.txt").read_text(encoding="utf-8")
    return [card for card in probe.nvidia()
            if (not selected or selected == card["id"]) and not host_info.driver_note(pins_text, [card])]


def models(root, *args):
    from paths import cli_command

    command = cli_command(*args, root=code_root)
    env = dict(os.environ, ARTPIPE_HOME=str(root))
    result = subprocess.run(command, cwd=code_root, env=env, stdout=subprocess.PIPE, encoding="utf-8")
    try:
        data = json.loads(result.stdout)
    except ValueError:
        raise RuntimeError(f"Missing JSON from ./art {args[0]}. Install the model installer CLI.") from None
    if result.returncode or not data.get("ok"):
        failure = RuntimeError(data.get("error") or data.get("detail") or str(data))
        failure.reply_fields = {key: data[key] for key in ("code", "next", "action", "confirm_flag", "confirm_cmd", "fix_cmd",
                                                           "download_bytes", "storage_error") if key in data}
        raise failure
    return data


def comfy(manager, root, python):
    if local(root, "comfyui").exists():
        report = manager.verify(root, details=True)
        if not report["ok"]:
            raise ValueError(f"Existing ComfyUI failed verification: {report['drift']}")
        if offer := report.get("update"):
            event(stage="comfy", update=offer)
        if not report["python_in_root"] or not report["installed"].get("extra_model_paths_sha256"):
            raise ValueError("Existing runtime needs ./art comfy selfcontain. Review before applying.")
    else:
        report = manager.bootstrap(root, python)
        if not report["ok"]:
            raise ValueError(f"ComfyUI bootstrap failed: {report.get('drift')}")
    from comfy_launch import interpreter

    return interpreter(root / "comfyui")


@contextlib.contextmanager
def environment(root, manager):
    previous = os.environ.copy()
    try:
        for var in previous:
            if var.startswith("UV_") or var in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
                os.environ.pop(var, None)
        os.environ.update(manager.environment(root))
        os.environ["PATH"] = os.pathsep.join([str(root / "packages/uv"), os.environ.get("PATH", os.defpath)])
        yield
    finally:
        os.environ.clear()
        os.environ.update(previous)


# Self-contained downloads that need no managed Python.
GAPKIT = ("collision", "fontatlas", "lipsync")


def standalone(lock):
    """Independent setup stages registered outside the main environment lock."""
    if lock.get("platform") == "windows-x86_64":
        return {"ffmpeg", *STANDALONE_WORKERS}
    placed = {name for name, row in lock["archives"].items() if "into" in row}
    return {"blender", "ffmpeg", "colordeliver", *GAPKIT, *placed, *STANDALONE_WORKERS}


def install(root, manager, stages, model_args, report, lock):
    tools = Tools(root, lock) if stages else None

    def step(name, function, *args, path=None, installed=None):
        report["stage"] = name
        report.pop("stage_space", None)
        space = {}
        if path:
            free = shutil.disk_usage(path).free
            needed = 0 if installed else lock["stage_space_mib"][name] * 2**20
            space = {"estimated_peak_additional_bytes": needed, "free_bytes": free}
            report["stage_space"] = space
            if needed > free:
                raise OSError(f"Stage {name} needs about {needed / 2**30:g} GiB free; "
                              f"{free / 2**30:.2f} GiB available. Free at least {needed - free} more bytes.")
        event(stage=name, state="start", **space)
        started = time.monotonic()
        before = tools.transferred if tools else 0
        value = function(*args)
        row = dict(stage=name, seconds=round(time.monotonic() - started, 3), **space,
                   archive_bytes=tools.transferred - before if tools else 0)
        report["stages"].append(row)
        event(**row, state="done")
        return value

    def python_stage(name):
        return step(name, tools.python, name, path=root,
                    installed=archive_installed(root, lock, name))

    worker_stages = stages.intersection(lock["environments"])
    if "comfy" in stages or worker_stages:
        step("uv", tools.binary, "uv", path=tools.packages, installed=(tools.packages / "uv").exists())
    worker_archive = "worker_python" if "worker_python" in lock["archives"] else "python"
    python = python_stage(worker_archive) if worker_stages else None
    comfy_python = None
    if "comfy" in stages:
        comfy_python = python if python is not None and worker_archive == "python" else python_stage("python")
    if {"comfy", "printprep"} & stages and "msvc-runtime" in lock["archives"]:
        step("msvc-runtime", tools.msvc_runtime, path=tools.packages,
             installed=archive_installed(root, lock, "msvc-runtime"))
    if "comfy" in stages:
        step("comfy", comfy, manager, root, comfy_python, path=root, installed=(root / "comfyui").exists())
    for name in ("blender", "ffmpeg"):
        if name in stages:
            step(name, tools.binary, name, path=tools.packages, installed=(tools.packages / name).exists())
    if "colordeliver" in stages:
        step("colordeliver", tools.colour, path=tools.packages,
             installed=(tools.packages / "delivery/PyOpenColorIO/PyOpenColorIO.so").is_file())
    other_tools = standalone(lock) - worker_stages - {"blender", "ffmpeg", "colordeliver"}
    for name in sorted(stages & other_tools):
        if name in GAPKIT:
            from install_gapkit import TOOLS
            step(name, tools.gapkit, name, path=tools.packages,
                 installed=(tools.packages / "gapkit" / TOOLS[name][1]).exists())
        else:
            step(name, tools.place, name, path=tools.packages,
                 installed=(tools.packages / lock["archives"][name]["into"]).exists())
    for name in lock["environments"]:
        if name in stages:
            work = (tools.rife, python) if name == "rife" else (tools.worker, name, python)
            step(name, *work, path=tools.packages, installed=(tools.packages / name).exists())
    if model_args:
        applied = step("install", models, root, "install", "--no-register-model-paths", *model_args)
        report["installed"] = applied["installed"]
        report["install_plan"] = {key: applied[key] for key in
                                  ("ready", "downloaded_bytes", "missing_tools", "fix_cmd") if key in applied}
    report.pop("stage")
    report.pop("stage_space", None)
    report["ok"] = True
    return report


def _rerun_cmd(stages, model_args):
    # Setup takes stages or a job, never both. A job names its own stages again.
    tools = [] if model_args or not stages else ["--tools", *(part for name in sorted(stages) for part in ("--stage", name))]
    if stages == {"printprep"} and not model_args and sys.platform == "win32":
        from printprep_runtime import setup_command

        return setup_command()
    return shlex.join(["./art", "setup", *tools, *model_args])


def command(stages, model_args=(), root=runtime_home, *, storage_error=None):
    windows = sys.platform == "win32"
    stages = set(stages)
    windows_stages = {"comfy", "ffmpeg", *STANDALONE_WORKERS}
    if windows and (platform.machine().lower() not in ("amd64", "x86_64")
                    or (not stages and not model_args) or stages - windows_stages):
        from setup_windows import manual_steps
        win_info = host_info.inventory(root)
        unavailable = ", ".join(sorted(stages - windows_stages))
        return {**manual_steps(unavailable), "support": host_info.support_facts(win_info)}
    info = hardware(root)
    report = {"ok": False, "stage": "preflight", "root": str(root), "hardware": info,
              "support": info.get("support") or host_info.support_facts(info), "stages": []}
    rerun = _rerun_cmd(stages, model_args)
    try:
        if not windows and ((info["os"], info["arch"]) != ("linux", "x86_64") or platform.libc_ver()[0] != "glibc"):
            raise ValueError("Automatic setup supports Linux x86_64 with glibc only")
        if not hasattr(tarfile, "data_filter") or sys.version_info < (3, 11):
            raise ValueError("Use Python 3.11.4 or newer with tarfile data filters")
        lock = pins()
        if (model_args or stages - {"ffmpeg", "blender", "printprep"}) and not shutil.which("git"):
            raise ValueError("Install Git before running setup" if not windows else
                             "Setup needs Git for Windows from https://gitforwindows.org/ on PATH")
        valid = sorted({"comfy", *standalone(lock), *lock["environments"]})
        if unknown := sorted(stages - set(valid)):
            return {**report,
                    "error": f"Unknown setup stages: {', '.join(unknown)}. Valid stages: {', '.join(valid)}.",
                    "next": "./art setup --help"}
        if model_args and storage_error:
            return {**report, "storage_error": storage_error, "error": storage_error["detail"],
                    "next": storage_error.get("fix_cmd") or "./art setup"}
        try:
            import comfy_env
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"Missing ComfyUI management module {exc.name}. Include ./art comfy support.") from exc
        root.mkdir(parents=True, exist_ok=True)
        with render_lock(local(root, "data/artpipe/setup/setup.lock")), environment(root, comfy_env):
            return install(root, comfy_env, stages, model_args, report, lock)
    except KeyboardInterrupt:
        return {**report,
                "error": "Setup was interrupted. Verified tools and partial downloads are kept; rerun to resume.",
                "next": rerun}
    except (urllib.error.URLError, ConnectionError, TimeoutError) as exc:
        return {**report,
                "error": f"Download failed during setup stage {report['stage']} ({exc}). "
                         "Partial downloads are kept; check your network and rerun to resume.",
                "next": rerun}
    except Exception as exc:
        result = {**report, "error": str(exc), **getattr(exc, "reply_fields", {})}
        space = report.get("stage_space") or {}
        if space.get("estimated_peak_additional_bytes", 0) > space.get("free_bytes", 0):
            result["next"] = rerun
        return result
