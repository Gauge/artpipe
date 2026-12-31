"""Interactive installation of the three picture screens."""

from contextlib import redirect_stderr
import json
import os
import subprocess
import sys

import comfy_apps
import installation
import model_registry
from paths import code_root, runtime_home
import setup_runtime
import setup_settings

GIB = 2**30
INTERRUPTED = "Run setup --guided again to continue from where it stopped."


def tell(message):
    print(message, flush=True)


def ask(question, suggestion, key, choices=None):
    while True:
        answer = input(f"{question} [{suggestion}] ").strip().lower() or suggestion
        if choices is not None:
            value = answer.replace(" ", "_")
            if value in choices:
                return value
            names = [choice.replace("_", " ") for choice in choices]
            tell(f"Enter {', '.join(names[:-1])}{',' if len(names) > 2 else ''} or {names[-1]}.")
        else:
            try:
                setup_settings._parse(key, answer)
                return answer
            except ValueError:
                tell("Enter a finite number of GiB, zero or greater.")


def answers(storage, launcher):
    stored = setup_settings.load()
    used = storage["models_used_bytes"]
    suggested = ((used + (storage["disk_free_bytes"] or 0) // 2) * 100 // GIB) / 100
    suggestions = ("yes", f"{suggested:g}", "unsure")
    pending = setup_settings.status().get("pending_owner_confirmation", ())
    for question, suggestion in zip(setup_settings.QUESTIONS, suggestions):
        key = question["id"]
        if key in stored and key not in pending:
            continue
        supplied = str(stored.get(key, suggestion)).replace("_", " ")
        accepted = ask(question["question"], supplied, key, question.get("choices"))
        setup_settings.store([f"{key}={accepted}"], by="user")
    if stored and all(q["id"] in stored and q["id"] not in pending for q in setup_settings.QUESTIONS):
        tell(f"Using your saved answers; change them with {launcher} setup --set.")
    return setup_settings.load()


def screen_steps(art, *, named=False):
    choices = comfy_apps.choices()
    fields = {"number": 17, "how_many": 1, "kind": next(iter(choices["kinds"])),
              "shape": next(iter(choices["shapes"])), "words": "A blue cup", "picture": "$picture"}
    steps = []
    requests = [("generate", {}), ("change", {}), ("cutout", {})]
    if named:
        requests.append(("cutout", {"what": "cup"}))
    for app, overrides in requests:
        job = comfy_apps.JOBS[app]({**fields, **overrides})
        steps.extend(art.validate(art.chosen(job), slots={})["steps"])
    return steps


def progress(**fields):
    if name := fields.get("install"):
        tell(f"Downloading {name} ({fields['download_bytes'] / GIB:.2f} GiB).")
    elif fields.get("state") == "start":
        tell(f"Checking {fields['stage']}.")
    elif fields.get("state") == "done":
        tell(f"Finished {fields['stage']}.")
    elif fields.get("comfy") == "install":
        tell(f"Installing {fields['pins']} ComfyUI packages from {fields['index']}.")


def record_downloads(plan):
    from download_licenses import record

    path = runtime_home / installation.LOG
    if not path.is_file():
        return
    wanted = {item.info["id"] for item in plan.required}
    logged = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("status") == "verified" and row.get("source"):
            name = row.get("id", "")
            if name in wanted or name.startswith("setup-"):
                logged[name] = None
    if logged:
        record(runtime_home, model_registry.LICENSES, logged)


class ProgressStream:
    """Read line-delimited reports from the same installer used by agent commands."""

    def __init__(self):
        self.pending = ""

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            try:
                report = json.loads(line)
            except ValueError:
                continue
            if isinstance(report, dict):
                progress(**report)
        return len(text)

    def flush(self):
        pass


def start(launcher, cards):
    from comfy_launch import interpreter
    from comfy_server import HOST, PORT

    links = comfy_apps.links(PORT, HOST)
    if ask("Start ComfyUI now?", "yes", None, ("yes", "no")) == "yes":
        python = str(interpreter(runtime_home / "comfyui"))
        env = {**os.environ, "ARTPIPE_PYTHON": python}
        profile = "cpu"
        if cards:
            devices = [row["id"] for row in sorted(cards, key=lambda row: row.get("free_mib", 0), reverse=True)]
            env["ARTPIPE_GPU_DEVICE"] = devices[0] if len(devices) == 1 else ask(
                "Which NVIDIA card should ComfyUI use?", devices[0], None, devices)
            profile = "default"
        tell("Starting ComfyUI.")
        child = subprocess.run(
            [python, str(code_root / "art.py"), "comfy", "start", "--profile", profile],
            cwd=code_root, env=env, capture_output=True, encoding="utf-8",
        )
        result = json.loads(child.stdout)
        if not result["ok"]:
            raise ValueError(result.get("error") or f"Run {launcher} comfy start for details")
        links = result.get("screens", {})
        if not links:
            raise ValueError("The running ComfyUI did not report the Artpipe screens")
    else:
        tell(f"Start it later with {launcher} comfy start.")
    for name, address in links.items():
        tell(f"{name}: {address}")


def install(art, launcher):
    storage = setup_settings.storage_facts(runtime_home)
    tell(f"Free space: {(storage['disk_free_bytes'] or 0) / GIB:.1f} GiB.")
    settings = answers(storage, launcher)
    models = model_registry.Registry(art.locks())
    cards = setup_runtime.screen_cards(runtime_home)
    steps = screen_steps(art, named=bool(cards))

    def build(deep=False):
        return installation.Plan(runtime_home, models, steps, art.missing_packages, deep=deep, check_tools=False)

    plan = build(deep=True)
    missing = [item for item in plan.required if item.state == "missing"]
    if any(item.state == "changed" for item in plan.required):
        plan.require()
    lock = setup_runtime.pins()
    archives = [name for name in ("uv", "python", "ffmpeg", "msvc-runtime")
                if name in lock["archives"] and not setup_runtime.archive_installed(runtime_home, lock, name)]
    if archives:
        size = sum(lock["archives"][name]["bytes"] for name in archives)
        tell(f"Tools to download: {', '.join(archives)} ({size / GIB:.2f} GiB).")
    if not (runtime_home / "comfyui/main.py").is_file():
        download_mib = lock["comfy_download_mib"]
        if sys.platform == "win32":
            download_mib = lock["windows-x86_64"]["comfy"]["cuda" if cards else "cpu"]["download_mib"]
        tell(f"ComfyUI and pinned packages to download: about {download_mib / 1024:.1f} GiB.")
    download_models = settings["downloads"] != "no"
    if missing:
        if download_models:
            if error := plan.storage_error():
                raise ValueError(error["detail"])
            tell(f"Screen models to download ({plan.download / GIB:.2f} GiB):")
            for item in missing:
                tell(f"  {item.info['id']} ({item.download / GIB:.2f} GiB; {item.info['license']}).")
        else:
            tell("Your download setting leaves the screen models to install later.")
    optional = [name for name, kind in comfy_apps.choices()["kinds"].items() if kind["engine"] == "zimage"]
    tell(f"{' and '.join(optional)} are optional; add their model with {launcher} install --component zimage.")
    if not cards:
        tell("Cut out by name requires a supported NVIDIA card; leave the field empty to cut out what is in front.")
    if ask("Continue with setup?", "yes", None, ("yes", "no")) == "no":
        tell(INTERRUPTED)
        return 1
    with redirect_stderr(ProgressStream()):
        report = setup_runtime.command({"comfy", "ffmpeg"}, root=runtime_home)
    record_downloads(plan)
    if not report["ok"]:
        if report["error"].startswith("Setup was interrupted"):
            tell(INTERRUPTED)
            return 130
        raise ValueError(report["error"])
    if download_models or not missing:
        installation.install(build, runtime_home, progress)
        record_downloads(plan)
        tell("The picture screens are ready.")
    else:
        for item in missing:
            tell(f"Install {item.info['id']} when you are ready with {launcher} install --component {item.info['id']}.")
        tell("ComfyUI is ready to start; the screens need their models to make pictures.")
    start(launcher, cards)
    return 0


def command(art, *, alone=True):
    launcher = r".\art" if os.name == "nt" else "./art"
    if not alone:
        tell(f"Run {launcher} setup --guided on its own.")
        return 1
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        tell(f"Guided setup needs an interactive terminal; use {launcher} setup for JSON.")
        return 1
    try:
        return install(art, launcher)
    except (KeyboardInterrupt, EOFError):
        tell(INTERRUPTED)
        return 130
    except Exception as exc:
        message = " ".join(str(exc).split())
        tell(message if message.endswith((".", "!", "?")) else message + ".")
        return 1
