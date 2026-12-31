"""Explain a prolonged memory wait without altering the ticket."""

from contextlib import contextmanager
import csv
from pathlib import Path
import shlex
import subprocess
import threading

import broker
import gpu_admission
from render_lock import holder


def supports_cpu(step):
    import registry
    import rigging

    kind = step["kind"]
    if kind == "rig":
        return "cpu" in rigging.OPTIONS[kind]["device"]
    option = registry.PLUGINS.get(kind, {}).get("options", {}).get("device", {})
    return "cpu" in option.get("enum", ())


def program_name(pid, name):
    fallback = Path(name.split()[0]).name if name.split() else ""
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return fallback, False
    for n, arg in enumerate(args[:-1]):
        if arg.endswith(("/tools/artpipe/main.py", "/art.py", "/art")) and args[n + 1] == "inspect":
            return "art inspect", True
        if arg.endswith("/comfyui/main.py") and "/sandbox/" in arg:
            port = next((args[i + 1] for i, opt in enumerate(args[:-1]) if opt == "--port"), "")
            return "ComfyUI sandbox" + (f" on {port}" if port.isdecimal() else ""), True
        if arg.endswith("/comfyui/main.py"):
            fallback = "ComfyUI"
    return fallback, False


def memory_user(home, *, card=None):
    uuid = None
    if card:
        import probe
        uuid = next((row.get("uuid") for row in probe.nvidia() if row.get("id") == card), None)
    sample = gpu_admission.physical_sample(uuid=uuid) if uuid else gpu_admission.physical_sample()
    if sample and (device := sample.get("device")):
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--id=" + device,
                 "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True, errors="replace", stderr=subprocess.DEVNULL, timeout=2)
            users = []
            for fields in csv.reader(output.splitlines(), skipinitialspace=True):
                if len(fields) != 3 or not fields[0].isdigit() or not fields[2].strip().isdigit():
                    continue
                pid, name, mib = fields
                if int(mib) > 0:
                    label, waiting_program = program_name(int(pid), name)
                    users.append((waiting_program, int(mib), int(pid), " ".join(label.split())[:36]))
            if users:
                known = [user for user in sorted(users, reverse=True) if user[0]]
                return "; ".join(f"{name + ' ' if name else ''}PID {pid} uses {mib} MiB"
                                 for _, mib, pid, name in (known[:4] or [max(users)]))
        except (OSError, subprocess.SubprocessError):
            pass
    import gpu_cards
    lock_path = (gpu_cards.folder(home, device=card) if card else home / "data/artpipe") / "render.lock"
    if lock := holder(lock_path):
        if pid := lock.get("pid"):
            return f"lease held by PID {pid}"
    return None


def cancel_command(facts):
    return f"./art queue cancel {facts['id']}"


def line(home, facts, run_id=None, *, cpu=False):
    def amount(key):
        value = facts.get(key)
        return f"{value:g} MiB" if type(value) in (int, float) else "unknown"

    card = facts.get("card")
    prefix = f"GPU ({card})" if card else "GPU"
    detail = f"{prefix} needs {amount('required_vram_mib')}, free {amount('free_vram_mib')}"
    if user := memory_user(home, card=card):
        detail += f", {user}"
    detail += ". " + cancel_command(facts)
    if cpu:
        detail += f". After exit: ./art retry {shlex.quote(run_id)} --device cpu"
    return detail


@contextmanager
def watch(home, run_id, steps, event):
    """Observe all step scopes, including model workers whose stderr is captured."""
    scopes = {f"{run_id}/{step['id']}": step for step in steps}
    if not scopes:
        yield
        return
    stopped = threading.Event()

    def report():
        seen = set()
        interval = broker.VRAM_NOTICE_SECONDS
        while not stopped.wait(interval):
            for scope, facts in broker.vram_waits(home, scopes):
                if facts["id"] not in seen:
                    step = scopes[scope]
                    cpu = step.get("device") != "cpu" and supports_cpu(step)
                    warning = line(home, facts, run_id, cpu=cpu)
                    if not stopped.is_set():
                        event(warning=warning)
                    seen.add(facts["id"])
            interval = 5

    thread = threading.Thread(target=report, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
