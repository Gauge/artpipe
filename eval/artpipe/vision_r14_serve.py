"""Round 14: run small vision models through llama.cpp on the 8 GB laptop or on the desktop GPU, one batch at a time.

laptop   host details from the environment, never from a tracked file: R13_SSH="-i KEYFILE user@host", R13_SERVE (serve script on the
         host: `R13_SERVE NAME MODEL MMPROJ CTX NP` starts llama-server on its 127.0.0.1:8091). This runner opens its own local forward
         127.0.0.1:18091 and stops the server after each batch.
desktop  inside a job-queue lease (broker ticket at bench priority 1, so caller jobs keep priority): asks an idle ComfyUI to free its
         models, starts llama-server (Vulkan build under the project root) on 127.0.0.1:8092, runs the batch, stops the server and
         releases the lease. No VRAM is held outside a lease. --batch N splits a request file into leases of N requests.

Each batch runs vision_r13_ask.py (resumable output). Usage:
  python -I vision_r14_serve.py --host desktop|laptop --model qwen3-vl-4b --requests R.json --out OUT.jsonl [--think] [--batch 40]
"""
from __future__ import annotations

import argparse
import json
import re
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
from paths import runtime_home as HOME  # noqa: E402
MODELS = {   # name: (folder, model file, mmproj file, ctx)
    "qwen3-vl-4b": ("qwen3-vl-4b", "Qwen3VL-4B-Instruct-Q8_0.gguf", "mmproj-Qwen3VL-4B-Instruct-F16.gguf", 16384),
    "qwen3-vl-4b-thinking": ("qwen3-vl-4b-thinking", "Qwen3VL-4B-Thinking-Q8_0.gguf", "mmproj-Qwen3VL-4B-Thinking-F16.gguf", 40960),
    "glm46v-flash": ("glm46v-flash", "GLM-4.6V-Flash-Q4_K_M.gguf", "mmproj-GLM-4.6V-Flash-Q8_0.gguf", 16384),
    "gemma4-12b": ("gemma4-12b", "gemma-4-12B-it-Q8_0.gguf", "mmproj-gemma-4-12B-it-Q8_0.gguf", 16384),
}
DESK_BIN = HOME / "packages/llama-vulkan-b13372/llama-b13372/llama-server"
DESK_MODELS = HOME / "models/vlm-r14"
DESK_PORT = 8092
LAP_PORT = 18091


def done_rids(out: Path) -> set:
    s = set()
    if out.is_file():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    s.add(r["rid"])
    return s


def ask(reqs: list[dict], out: Path, url: str, model: str, a) -> str:
    samp = {k: v for k, v in (("top_p", a.top_p), ("top_k", a.top_k), ("seed", a.seed)) if v is not None}
    if a.temperature:
        samp["temperature"] = a.temperature
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, dir=str(out.parent)) as fh:
        json.dump([{**samp, **r} for r in reqs], fh)        # a request's own sampling wins
        tmp = fh.name
    try:
        if a.judge:     # yes/no judge requests (vision_r14_judge build): classifier logprobs, or the answer word with --think
            cmd = [sys.executable, "-I", str(HERE / "vision_r14_judge.py"), "run", "--requests", tmp, "--out", str(out), "--url", url,
                   "--model", model, "--workers", str(a.np), "--max-tokens", str(a.max_tokens), "--timeout", str(a.timeout),
                   "--cls-tokens", str(a.cls_tokens)] + \
                  (["--think"] if a.think else [])
            r = subprocess.run(cmd, capture_output=True, text=True)
            return (r.stdout.strip()[-300:] + " " + r.stderr.strip()[-300:]).strip()
        cmd = [sys.executable, "-I", str(HERE / "vision_r13_ask.py"), "--requests", tmp, "--out", str(out), "--url", url, "--model", model,
               "--workers", str(a.np), "--side", str(a.side), "--tile-side", str(a.tile_side), "--max-tokens", str(a.max_tokens),
               "--timeout", str(a.timeout)] + (["--think"] if a.think else []) + (["--temperature", str(a.temperature)] if a.temperature else [])
        r = subprocess.run(cmd, capture_output=True, text=True)
        return (r.stdout.strip()[-300:] + " " + r.stderr.strip()[-300:]).strip()
    finally:
        os.unlink(tmp)


def wait_health(url: str, proc=None, secs: int = 300) -> bool:
    for _ in range(secs // 2):
        time.sleep(2)
        if proc is not None and proc.poll() is not None:
            return False
        try:
            if b"ok" in urllib.request.urlopen(url + "/health", timeout=3).read():
                return True
        except Exception:
            pass
    return False


def kv_args(ctx: int, a) -> list[str]:
    """--unified: one KV pool of --ctx tokens shared by all slots (a long thinking look may use most of it, so thinking is
    never capped per slot); otherwise ctx tokens per slot"""
    kv = ["-ctk", a.kv_type, "-ctv", a.kv_type, "-fa", "on"] if a.kv_type else []
    return (["-c", str(ctx), "--kv-unified"] if a.unified else ["-c", str(ctx * a.np)]) + kv


def stop_group(proc) -> None:
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            pass


# ---------------------------------------------------------------- desktop, inside a lease
def vk_device(listing: str | None = None) -> str:
    """the Vulkan index of the discrete NVIDIA GPU: the enumeration order changes between sessions (13:25 the integrated AMD GPU
    took index 1, and a pinned index ran GLM there at 18 tokens/s); R14_VK_DEVICE overrides"""
    if os.environ.get("R14_VK_DEVICE"):
        return os.environ["R14_VK_DEVICE"]
    if listing is None:
        env = {k: v for k, v in os.environ.items() if k != "GGML_VK_VISIBLE_DEVICES"}
        listing = subprocess.run([str(DESK_BIN), "--list-devices"], capture_output=True, text=True, env=env, timeout=60).stdout
    for line in listing.splitlines():
        m = re.match(r"\s*Vulkan(\d+):\s*(.*)", line)
        if m and "NVIDIA" in m.group(2):
            return m.group(1)
    raise RuntimeError("no NVIDIA Vulkan device listed")


def comfy_free() -> None:
    try:
        req = urllib.request.Request("http://127.0.0.1:8188/free", data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
        time.sleep(5)
    except Exception:
        pass


def desktop_batch(name: str, reqs: list[dict], out: Path, a) -> str:
    sys.path.insert(0, str(HOME / "tools" / "artpipe"))
    import broker_runner  # noqa: E402
    folder, mf, mm, ctx = MODELS[name]
    ctx = a.ctx or ctx
    job = {"kind": "direct", "step": f"r14 vision {name} ({len(reqs)} requests)", "transient": True, "resources": {"vram_mib": a.vram_mib}}
    with broker_runner.gpu(job, 1, None, home=HOME) as (_lease, heartbeat, cancelled, _result):
        heartbeat({})
        comfy_free()
        log = open(out.parent / f"llama-desktop-{name}.log", "a")
        proc = subprocess.Popen([str(DESK_BIN), "-m", str(DESK_MODELS / folder / mf), "--mmproj", str(DESK_MODELS / folder / mm), "--host", "127.0.0.1",
                                 "--port", str(DESK_PORT), "-ngl", "99", "--jinja", "--no-webui", "-np", str(a.np)] + kv_args(ctx, a),
                                stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, GGML_VK_VISIBLE_DEVICES=vk_device()),
                                start_new_session=True)
        try:
            if not wait_health(f"http://127.0.0.1:{DESK_PORT}", proc):
                return "desktop server failed to start"
            msg = ask(reqs, out, f"http://127.0.0.1:{DESK_PORT}/v1", name, a)
            if proc.poll() is not None:     # crash guard: the server died mid-batch (it segfaulted twice on 2026-12-20); the attempt
                msg = f"server exited rc={proc.returncode}; " + msg      # loop in main restarts it and resumes from the output file
            return msg
        finally:
            stop_group(proc)
            log.close()


# ---------------------------------------------------------------- laptop
def ssh(cmd: str, timeout: int = 600) -> str:
    target = shlex.split(os.environ["R13_SSH"])
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", *target, cmd], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    return (r.stdout + r.stderr).strip()


def laptop_stop() -> None:
    ssh("systemctl --user stop r13-llama; pkill -f 'llama-server.*--port 8091'; sleep 2; nvidia-smi --query-gpu=memory.used --format=csv,noheader")


def laptop_batch(name: str, reqs: list[dict], out: Path, a) -> str:
    folder, mf, mm, ctx = MODELS[name]
    ctx = a.ctx or ctx
    kv = kv_args(ctx, a)                       # same pool rules as the desktop: --unified shares one pool of --ctx tokens
    total, extra = kv[1], " ".join(kv[2:])
    msg = ssh(f"bash {shlex.quote(os.environ['R13_SERVE'])} {folder} {mf} {mm} {total} {a.np} {shlex.quote(extra)} 2>&1 | tail -3")
    if "READY" not in msg:
        laptop_stop()
        return "laptop serve failed: " + msg.replace("\n", " | ")[-300:]
    target = shlex.split(os.environ["R13_SSH"])
    fwd = subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-N", "-L", f"127.0.0.1:{LAP_PORT}:127.0.0.1:8091", *target],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if not wait_health(f"http://127.0.0.1:{LAP_PORT}", fwd, 60):
            return "laptop forward failed"
        return ask(reqs, out, f"http://127.0.0.1:{LAP_PORT}/v1", name, a)
    finally:
        fwd.terminate()
        laptop_stop()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True, choices=["desktop", "laptop"]); ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=40); ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--side", type=int, default=1024); ap.add_argument("--tile-side", type=int, default=1600)
    ap.add_argument("--max-tokens", type=int, default=6000); ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--ctx", type=int, default=0); ap.add_argument("--think", action="store_true"); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--vram-mib", type=int, default=9000); ap.add_argument("--unified", action="store_true"); ap.add_argument("--kv-type", choices=["q8_0", "f16"])
    ap.add_argument("--attempts", type=int, default=3, help="passes over unfinished requests (each restarts the server)")
    ap.add_argument("--judge", action="store_true", help="requests are vision_r14_judge yes/no requests")
    ap.add_argument("--cls-tokens", type=int, default=8, help="--judge, think off: answer tokens (first yes/no token gives P(yes))")
    ap.add_argument("--top-p", type=float); ap.add_argument("--top-k", type=int); ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)
    if a.host == "laptop" and (not os.environ.get("R13_SSH") or not os.environ.get("R13_SERVE")):
        raise SystemExit("set R13_SSH and R13_SERVE")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    reqs = json.loads(Path(a.requests).read_text())
    for attempt in range(a.attempts):
        todo = [r for r in reqs if r["rid"] not in done_rids(out)]
        if not todo:
            break
        for i in range(0, len(todo), a.batch):
            t0 = time.time()
            part = todo[i:i + a.batch]
            msg = (desktop_batch if a.host == "desktop" else laptop_batch)(a.model, part, out, a)
            print(json.dumps({"host": a.host, "model": a.model, "batch": len(part), "secs": round(time.time() - t0), "msg": msg[-300:]}), flush=True)
    print(json.dumps({"done": len(done_rids(out)), "of": len(reqs)}), flush=True)


if __name__ == "__main__":
    main()
