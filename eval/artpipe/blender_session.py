"""Run production CPU scene scripts in one headless Blender per test class."""
import json
import os
from pathlib import Path
import queue
import runpy
import signal
import subprocess
import sys
import threading
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools/artpipe"
DONE = "ARTPIPE_TEST_DONE"


def serve():
    import bpy

    sys.dont_write_bytecode = True
    for request in sys.stdin:
        try:
            script, dest = json.loads(request)
            bpy.ops.wm.read_factory_settings()
            sys.argv = ["blender", "--", dest]
            runpy.run_path(str(TOOLS / script), run_name="__main__")
        except BaseException:
            traceback.print_exc()
            print(DONE, "error", flush=True)
        else:
            print(DONE, "ok", flush=True)


class BlenderSession:
    def __init__(self, folder, *, threads=None):
        import capacity

        env = {name: str(folder / subdir) for name, subdir in {
            "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp", "XDG_CACHE_HOME": "cache",
            "XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "BLENDER_USER_CONFIG": "config",
            "BLENDER_USER_SCRIPTS": "scripts", "BLENDER_USER_EXTENSIONS": "extensions",
            "PYTHONPYCACHEPREFIX": "cache/pycache",
        }.items()}
        for path in set(env.values()):
            Path(path).mkdir(exist_ok=True, parents=True)
        env["OCIO"] = str(TOOLS / "sprite.ocio")
        try:
            cmd = capacity.blender_command(env=env, root=ROOT)
        except RuntimeError as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cmd += ["-b", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1"]
        if threads is not None:
            cmd += ["-t", str(threads)]
        cmd += ["--python", str(Path(__file__).resolve())]
        self.proc = subprocess.Popen(cmd, env={**os.environ, **env}, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     errors="replace", start_new_session=os.name == "posix")
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        log = []
        for line in self.proc.stdout:
            if line.startswith(DONE):
                self.responses.put((line.strip() == DONE + " ok", "".join(log)))
                log.clear()
            else:
                log.append(line)
        self.responses.put((False, "".join(log)))

    def run(self, dest, script):
        if self.proc.poll() is not None:
            raise RuntimeError("Blender session has already exited")
        self.proc.stdin.write(json.dumps([script, str(dest)]) + "\n")
        self.proc.stdin.flush()
        try:
            ok, log = self.responses.get(timeout=300)
        except queue.Empty as exc:
            self.abort()
            raise TimeoutError(f"Blender stalled running {script}") from exc
        (dest / "blender.log").write_text(log)
        if not ok:
            raise RuntimeError(f"Blender failed running {script}\n{log[-3000:]}")

    def abort(self):
        # Flatpak has a launcher and a renderer. Stop our own process group
        # together so a late response cannot be mistaken for the next check.
        if os.name == "posix":
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            self.proc.kill()
        self.proc.wait()

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            self.abort()
        self.reader.join(timeout=5)
        self.proc.stdout.close()


if __name__ == "__main__":
    serve()
