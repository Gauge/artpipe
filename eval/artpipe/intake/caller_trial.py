"""Run a headless coding agent as a test caller of an Artpipe tool and record what it did.

Usage (from a project checkout):
    python -I eval/artpipe/intake/caller_trial.py --prompt-file P.txt --cwd CHECKOUT --out DIR --cmd AGENT

The agent runs once, non-interactively, with every action auto-approved. Its vision-model calls made
*through the tool* are counted by a local pass-through proxy: ARTPIPE_VLM_URL in the agent's environment
points at the proxy, which forwards to the configured URL and logs each request (time, image count,
token use; never headers). Writes DIR/events.jsonl (the agent's stream), DIR/vlm.jsonl and
DIR/summary.json: wall time, tokens, every shell command with its exit status, errors, image views.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import urllib.request

IMAGE_EXT = re.compile(r"\.(png|jpe?g|webp|bmp|gif|tiff?)\b", re.I)


def start_proxy(target: str, log: Path):
    """A pass-through for POST /v1/... that logs one line per request."""
    target = target.rstrip("/")
    lock = threading.Lock()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            sub = self.path[len("/v1"):] if self.path.startswith("/v1") else self.path
            req = urllib.request.Request(target + sub, data=body, method="POST",
                                         headers={k: v for k, v in self.headers.items()
                                                  if k.lower() in ("content-type", "authorization")})
            t0 = time.time()
            rec = {"at": round(t0, 1), "path": sub}
            try:
                doc = json.loads(body)
                msgs = doc.get("messages") or []
                rec["images"] = sum(1 for m in msgs if isinstance(m.get("content"), list)
                                    for c in m["content"] if c.get("type") == "image_url")
                rec["prompt_chars"] = sum(len(c.get("text", "")) for m in msgs if isinstance(m.get("content"), list)
                                          for c in m["content"]) + sum(len(m["content"]) for m in msgs
                                                                       if isinstance(m.get("content"), str))
            except ValueError:
                pass
            try:
                with urllib.request.urlopen(req, timeout=900) as r:
                    data, code = r.read(), r.status
            except urllib.error.HTTPError as e:
                data, code = e.read(), e.code
            except Exception as e:  # noqa: BLE001 - recorded, then reported to the client
                data, code = json.dumps({"error": str(e)[:200]}).encode(), 502
            rec.update(status=code, seconds=round(time.time() - t0, 1))
            try:
                rec["usage"] = json.loads(data).get("usage")
            except ValueError:
                pass
            with lock, log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(c.get("text") if isinstance(c, dict) and "text" in c else
                               c.get("content") if isinstance(c, dict) else c) for c in content)
    return "" if content is None else str(content)


def summarize(events: list[dict], vlm: list[dict], wall: float) -> dict:
    calls, results, usage, final = [], {}, {"input": 0, "output": 0}, None
    for ev in events:
        msg = ev.get("message") or {}
        if ev.get("type") == "assistant":
            u = msg.get("usage") or {}
            usage["input"] += u.get("input_tokens", 0) or 0
            usage["output"] += u.get("output_tokens", 0) or 0
            for c in msg.get("content") or []:
                if c.get("type") == "tool_use":
                    calls.append({"id": c.get("id"), "tool": c.get("name"), "input": c.get("input"), "t": ev.get("_t")})
        elif ev.get("type") == "user":
            for c in msg.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "tool_result":
                    results[c.get("tool_use_id")] = dict(c, _t=ev.get("_t"))
        elif ev.get("type") == "result":
            final = ev
    out = []
    for c in calls:
        r = results.get(c["id"]) or {}
        text = _text(r.get("content"))
        inp = c["input"] or {}
        cmd = inp.get("command") or inp.get("file_path") or inp.get("absolute_path") or inp.get("paths") or inp.get("pattern")
        exit_m = re.search(r"Exit Code: (-?\d+)", text)
        bad = bool(r.get("is_error")) or (exit_m and exit_m.group(1) != "0") or '"ok":false' in text.replace(" ", "")
        image = c["tool"] in ("read_file", "read_many_files") and bool(IMAGE_EXT.search(json.dumps(inp)))
        out.append({"tool": c["tool"], "cmd": cmd if isinstance(cmd, str) else json.dumps(cmd), "error": bool(bad),
                    "image_view": image, "result_chars": len(text),
                    "seconds": round(r["_t"] - c["t"], 1) if r.get("_t") is not None and c.get("t") is not None else None,
                    "error_text": text[:400] if bad else None})
    fu = (final or {}).get("usage") or {}
    return {"wall_s": round(wall, 1), "turns": (final or {}).get("num_turns"),
            "tokens": {"input_total": fu.get("input_tokens", usage["input"]),
                       "output_total": fu.get("output_tokens", usage["output"]),
                       "summed_from_messages": usage},
            "tool_calls": len(out), "shell_calls": sum(o["tool"] == "run_shell_command" for o in out),
            "art_calls": sum("nvme-art" in (o["cmd"] or "") or "./art" in (o["cmd"] or "") for o in out),
            "errors": sum(o["error"] for o in out), "image_views": sum(o["image_view"] for o in out),
            "vlm_calls": len(vlm), "vlm_images": sum(v.get("images", 0) for v in vlm),
            "vlm_tokens": sum(((v.get("usage") or {}).get("total_tokens") or 0) for v in vlm),
            "vlm_seconds": round(sum(v.get("seconds", 0) for v in vlm), 1),
            "tool_seconds": round(sum(o["seconds"] or 0 for o in out), 1),
            "is_error": (final or {}).get("is_error"), "final": _text((final or {}).get("result"))[:3000],
            "calls": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--cwd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cmd", required=True, help="headless agent command (takes -o stream-json --approval-mode yolo PROMPT)")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    srv = None
    if env.get("ARTPIPE_VLM_URL"):
        srv, env["ARTPIPE_VLM_URL"] = start_proxy(env["ARTPIPE_VLM_URL"], out / "vlm.jsonl")
    prompt = Path(a.prompt_file).read_text()
    t0 = time.time()
    with (out / "events.jsonl").open("w") as ev, (out / "stderr.txt").open("w") as er:
        p = subprocess.Popen([a.cmd, "-o", "stream-json", "--approval-mode", "yolo", prompt], cwd=a.cwd, env=env,
                             stdout=subprocess.PIPE, stderr=er, text=True)
        timer = threading.Timer(a.timeout, p.kill)
        timer.start()
        for line in p.stdout:   # stamp each event with the time it arrived
            try:
                doc = json.loads(line)
                doc["_t"] = round(time.time() - t0, 2)
                line = json.dumps(doc) + "\n"
            except ValueError:
                pass
            ev.write(line)
            ev.flush()
        code = p.wait()
        timer.cancel()
    wall = time.time() - t0
    if srv:
        srv.shutdown()
    events = []
    for line in (out / "events.jsonl").read_text().splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    vlm = [json.loads(x) for x in (out / "vlm.jsonl").read_text().splitlines()] if (out / "vlm.jsonl").exists() else []
    s = summarize(events, vlm, wall)
    s["exit"] = code
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(json.dumps({k: v for k, v in s.items() if k not in ("calls", "final")}))


if __name__ == "__main__":
    main()
