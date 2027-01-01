"""Run one Blender or CAD script in a closed work area and say in compact JSON what came of it.

    python closed.py cad|blender SCRIPT --job FOLDER [--inputs FOLDER] [--seconds 300] [--memory 4096] [--threads 4]

Linux uses bubblewrap with /work, read-only /in and tools, and no network or home access.
Windows uses a Job Object for trusted scripts, with no filesystem or network isolation.
"""
import argparse
from contextlib import contextmanager
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import capacity
from paths import publish_new, runtime_path
from startup_env import REPORTING_OFF
from workbench.closed_windows import process as windows_process

ENGINES = ("cad", "blender")
INSIDE = Path(__file__).resolve().parent / "inside"
LOG = "log.txt"
TMP_MIB = 512
PROCESSES = 256
NOISE = re.compile(r"^(Blender |Read prefs|Info: |could not get a list of mounted|INFO Draco|[\d:]+ \| INFO)")
WINDOWS_PROTECTION = "Windows Job Object with time, memory and process-tree limits. No filesystem or network isolation. Inputs may be writable."


def cad_python():
    if sys.platform == "win32":
        if override := os.environ.get("ARTPIPE_CAD_PYTHON"):
            return Path(override).expanduser().absolute()
        return runtime_path("packages/cad") / ".venv/Scripts/python.exe"
    return runtime_path("packages/cad") / ".venv/bin/python"     # the link itself: its target knows no packages


def blender():
    own = runtime_path("packages/blender/blender.exe" if sys.platform == "win32" else "packages/blender/blender")
    if not os.environ.get("ARTPIPE_BLENDER") and own.is_file():
        return own.resolve()
    try:
        command = capacity.blender_command()
    except RuntimeError as error:
        if sys.platform == "win32":
            raise ValueError("Install Blender and set ARTPIPE_BLENDER to the full path to blender.exe") from error
        raise ValueError("The closed work area needs the portable Blender: run ./art setup --tools --stage blender") from error
    if len(command) != 1:
        raise ValueError("The closed work area needs the portable Blender: run ./art setup --tools --stage blender")
    return Path(command[0]).resolve()


def tree(pid):
    """The process and all that came from it."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            for task in os.listdir(f"/proc/{p}/task"):
                todo += map(int, Path(f"/proc/{p}/task/{task}/children").read_text().split())
        except OSError:
            pass
    return out


def resident(pid):
    """Memory of the whole tree in MiB, shared pages counted once per process."""
    pages = 0
    for p in tree(pid):
        try:
            pages += int(Path(f"/proc/{p}/statm").read_text().split()[1])
        except (OSError, IndexError):
            pass
    return pages * os.sysconf("SC_PAGE_SIZE") / 2**20


def entries(job):
    """Every entry below the job folder, links not followed."""
    for folder, names, files in os.walk(job, followlinks=False):
        links = [name for name in names if (path := Path(folder) / name).is_symlink() or is_junction(path)]
        names[:] = [name for name in names if name not in links]
        for name in [*files, *links]:
            path = Path(folder) / name
            try:
                yield path, path.lstat()
            except FileNotFoundError:
                pass


def used(job):
    return sum(info.st_blocks * 512 if hasattr(info, "st_blocks") else info.st_size for _, info in entries(job)) / 2**20


def is_junction(path):
    return sys.platform == "win32" and getattr(path, "is_junction", lambda: False)()


def thread_env(threads):
    return {**REPORTING_OFF, "PYTHONDONTWRITEBYTECODE": "1", "THREADS": str(threads),
            **dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"), str(threads))}


def blender_args(program, script, work, tools, threads):
    bootstrap = f"import sys; sys.dont_write_bytecode = True; sys.path[:0] = {[str(work), str(tools)]!r}"
    return [str(program), "-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "-t", str(threads),
            "--python-expr", bootstrap, "--python", str(script)]


def command(engine, script, job, inputs, seconds, memory, threads, disk):
    words = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
             "--clearenv", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64"]
    for path in ("/etc/ld.so.cache", "/etc/fonts"):
        words += ["--ro-bind-try", path, path]
    words += ["--proc", "/proc", "--dev", "/dev", "--size", str(64 * 2**20), "--tmpfs", "/dev/shm", "--remount-ro", "/dev",
              "--size", str(TMP_MIB * 2**20), "--tmpfs", "/tmp", "--ro-bind", str(INSIDE), "/tool"]
    if engine == "cad":
        from setup_tools import cad_wood_assets

        python = cad_python()
        if not python.is_file():
            raise ValueError("The CAD tools are missing: run ./art setup --tools --stage cad")
        for folder in dict.fromkeys((python.parents[1], python.resolve().parents[1])):
            words += ["--ro-bind", str(folder), str(folder)]
        for folder in cad_wood_assets(python.parents[1]):
            words += ["--tmpfs", str(folder), "--remount-ro", str(folder)]
        words += ["--setenv", "PYTHONPATH", "/tool"]
        run = [str(python), "-B", "-s", f"/work/{script}"]
    else:
        program = blender()
        words += ["--ro-bind", str(program.parent), str(program.parent)]
        run = blender_args(program, f"/work/{script}", "/work", "/tool", threads)
    if inputs:
        words += ["--ro-bind", str(inputs), "/in"]
    env = {"PATH": "/usr/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", **thread_env(threads)}
    for name, value in env.items():
        words += ["--setenv", name, value]
    words += ["--bind", str(job), "/work", "--remount-ro", "/", "--chdir", "/work"]
    # Limits per process. Blender maps far more than it uses, so its own share is the watched one only.
    limits = [f"--nproc={PROCESSES}", f"--fsize={disk * 2**20}", "--core=0"]
    if seconds is not None:
        limits.append(f"--cpu={seconds * threads + 5}")
    if engine == "cad":
        limits.append(f"--data={memory * 2**20}")
    return [*words, "--", "/usr/bin/prlimit", *limits, "--", *run]


def reason(text, job=None):
    """The last error of a log, short enough to hand back whole."""
    start = text.rfind("Traceback (most recent call last)")
    if start >= 0:
        lines = []
        for line in text[start:].splitlines():
            if lines and not line.startswith((" ", "Traceback")) and lines[-1][:1] not in (" ", "T"):
                break
            lines.append(line)
        # Of the way through the libraries only the last step helps; the script's own steps all stay.
        steps = re.split(r"\n(?=  File )", "\n".join(lines[:-1]))[1:]
        folder = (job.as_posix().rstrip("/") if job is not None else "/work") + "/"
        own = [step for i, step in enumerate(steps) if f'File "{folder}' in step.replace("\\", "/") or i == len(steps) - 1]
        at = re.findall(rf'File "{re.escape(folder)}([^"]+)", line (\d+)', "\n".join(own).replace("\\", "/"))
        return {"what": lines[-1][:400], "line": f"{at[-1][0]}:{at[-1][1]}" if at else None, "text": "\n".join([*own, lines[-1]])[-1500:]}
    lines = [line for line in text.splitlines() if re.search(r"error|killed|cannot|failed", line, re.I)] or text.splitlines()
    return {"what": (lines or ["no message"])[-1][:400], "line": None, "text": "\n".join(lines[-8:])[-1500:]}


def tidy(job):
    """Only plain files leave the area: a link or a pipe could lead the next reader somewhere else."""
    refused = []
    for path, info in list(entries(job)):
        if is_junction(path):
            path.rmdir()
            refused.append(str(path.relative_to(job)))
        elif not stat.S_ISREG(info.st_mode):
            path.unlink()
            refused.append(str(path.relative_to(job)))
    return refused


def stage_script(script, job):
    """Use the original basename without replacing any file already in the work area."""
    target = job / script.name
    scratch = Path(tempfile.mkdtemp(prefix=".script-", dir=job))
    staged = scratch / script.name
    keep_staged = False
    try:
        shutil.copyfile(script, staged)
        try:
            publish_new(staged, target)
        except FileExistsError:
            if not target.is_symlink() and target.is_file() and filecmp.cmp(staged, target, shallow=False):
                return target
            keep_staged = True
            return staged
        return target
    finally:
        if not keep_staged:
            staged.unlink(missing_ok=True)
            scratch.rmdir()


@contextmanager
def linux_child(engine, script, job, inputs, seconds, memory, threads, disk, output):
    cpus = sorted(os.sched_getaffinity(0))
    threads = min(threads, len(cpus))
    first = os.getpid() % len(cpus)
    mine = {cpus[(first + i) % len(cpus)] for i in range(threads)}
    words = ["taskset", "-c", ",".join(map(str, sorted(mine))), *command(engine, script.relative_to(job), job, inputs, seconds, memory, threads, disk)]
    proc = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


@contextmanager
def windows_child(engine, script, job, inputs, seconds, memory, threads, disk, output):
    if engine == "cad":
        python = cad_python()
        if not python.is_file():
            raise ValueError("Set ARTPIPE_CAD_PYTHON to python.exe in the Windows CAD environment")
        words = [str(python), "-B", "-s", str(script)]
    else:
        words = blender_args(blender(), script, job, INSIDE, threads)
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.update(thread_env(threads), PYTHONPATH=os.pathsep.join(map(str, (job, INSIDE))),
               ARTPIPE_WORKBENCH_WORK=str(job), ARTPIPE_WORKBENCH_INPUTS=str(inputs) if inputs is not None else "",
               ARTPIPE_WORKBENCH_TOOLS=str(INSIDE))
    with tempfile.TemporaryDirectory(prefix=".workbench-tmp-", dir=job) as temp:
        env.update(TEMP=temp, TMP=temp, TMPDIR=temp)
        with windows_process(words, job, env, output, memory) as proc:
            yield proc


def run(engine, script, job, inputs=None, *, seconds=300, memory=4096, threads=4, disk=2048):
    if engine not in ENGINES:
        raise ValueError(f"engine is one of {', '.join(ENGINES)}")
    windows = sys.platform == "win32"
    if not windows and not sys.platform.startswith("linux"):
        raise ValueError("The Workbench runner supports Linux with bubblewrap and native Windows")
    if not windows and not shutil.which("bwrap"):
        raise ValueError("The closed work area needs bubblewrap (bwrap). Install it with your package manager "
                         "(Debian or Ubuntu: sudo apt install bubblewrap), then rerun the command")
    if min(memory, threads, disk) < 1 or (seconds is not None and seconds < 1):
        raise ValueError("Every limit must be positive")
    job, script = Path(job).resolve(), Path(script)
    if not script.is_absolute() and not script.exists():
        inside = (job / script).resolve()
        if inside.is_relative_to(job):
            script = inside
    script = script.resolve(strict=True)
    if script == job / LOG or (script.name == LOG and not script.is_relative_to(job)):
        raise ValueError(f"{LOG} is reserved for the closed runner log; rename the script before running it")
    job.mkdir(parents=True, exist_ok=True)
    for path, info in entries(job):
        if not stat.S_ISREG(info.st_mode) or is_junction(path) or info.st_nlink > 1:
            raise ValueError(f"The work area contains a link or special file: {path}. Choose a clean work area.")
    if not script.is_relative_to(job):
        script = stage_script(script, job)
    inputs = Path(inputs).resolve(strict=True) if inputs else None
    before = {path: (info.st_size, info.st_mtime_ns) for path, info in entries(job)}
    log, started, peak, stopped = job / LOG, time.monotonic(), 0., None
    try:
        output = log.open("xb")
    except FileExistsError:
        output = tempfile.NamedTemporaryFile(dir=job, prefix="log-", suffix=".txt", delete=False)
        log = Path(output.name)
    child = windows_child if windows else linux_child
    with output as out, child(engine, script, job, inputs, seconds, memory, threads, disk, out) as proc:
        turn = 0
        while proc.poll() is None:
            peak = max(peak, proc.peak_mib() if windows else resident(proc.pid))
            turn += 1
            if seconds is not None and time.monotonic() - started > seconds:
                stopped = f"time: over {seconds} s"
            elif peak > memory:
                stopped = f"memory: over {memory} MiB"
            elif turn % 20 == 0 and used(job) > disk:
                stopped = f"disk: over {disk} MiB"
            if stopped:
                break
            time.sleep(.05)
        if windows:
            peak = max(peak, proc.peak_mib())
    if stopped is None and used(job) > disk:
        stopped = f"disk: over {disk} MiB"
    refused = tidy(job)
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 200_000))
        text = f.read().decode("utf-8", "replace")
    files = [{"file": str(path.relative_to(job)), "bytes": info.st_size} for path, info in sorted(entries(job))
             if path not in (log, script) and before.get(path) != (info.st_size, info.st_mtime_ns)]
    result = {"ok": proc.returncode == 0 and not stopped, "engine": engine, "seconds": round(time.monotonic() - started, 1), "peak_mib": round(peak)}
    if log.name != LOG:
        result["log"] = log.name
    if windows:
        result["protection"] = WINDOWS_PROTECTION
    if stopped:
        result["stopped"] = stopped
    if not result["ok"]:
        if not windows and not stopped and proc.returncode in (-signal.SIGKILL, 128 + signal.SIGKILL):
            stopped = result["stopped"] = "killed by the system, most often because the machine has no free memory left"
        result["error"] = reason(text, job if windows else None) if not stopped else {"what": f"stopped, {stopped}", "line": None, "text": text[-400:]}
    else:
        said = [line for line in text.splitlines() if line.strip() and not NOISE.search(line)]
        result["said"] = "\n".join(said[-30:])[-2000:]
    result["files"] = files[:60]
    if len(files) > 60:
        result["more_files"] = len(files) - 60
    if refused:
        result["refused"] = refused[:20]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("script")
    parser.add_argument("--job", required=True)
    parser.add_argument("--inputs")
    for name, value in (("seconds", 300), ("memory", 4096), ("threads", 4), ("disk", 2048)):
        parser.add_argument(f"--{name}", type=int, default=value)
    args = vars(parser.parse_args(argv))
    try:
        result = run(args.pop("engine"), args.pop("script"), args.pop("job"), args.pop("inputs"), **args)
    except (ValueError, OSError) as e:
        result = {"ok": False, "error": {"what": str(e)}}
        if sys.platform == "win32":
            result["protection"] = WINDOWS_PROTECTION
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
