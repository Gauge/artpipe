"""In-process fake endpoints for configuration tests and the config bench (no network, no GPU).

FakeOpenAI serves GET /v1/models and POST /v1/chat/completions; FakeComfy serves /system_stats,
/history/ID, /view and /upload/image. Each runs on a free loopback port in a daemon thread and records
the requests it saw (path, Authorization header). Behaviours: "ok", "wrong_model", "auth" (401),
"bad_json", "slow" (sleeps `delay`), "error" (500).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


class _Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass   # a client that timed out on purpose (the "slow" mode) closes the socket first


class _Server:
    def __init__(self, mode="ok", *, delay=0.0, key=None):
        self.mode, self.delay, self.key = mode, delay, key
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                outer._handle(self, None)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                outer._handle(self, self.rfile.read(n))

        self.httpd = _Quiet(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _gate(self, h, body):
        self.requests.append({"path": h.path, "auth": h.headers.get("Authorization"), "body": body})
        if self.delay:
            time.sleep(self.delay)
        if self.mode == "error":
            h._send(500, {"error": "boom"})
            return False
        if self.mode == "auth" or (self.key and h.headers.get("Authorization") != "Bearer " + self.key):
            h._send(401, {"error": "bad key"})
            return False
        if self.mode == "bad_json":
            h._send(200, b"<html>not json</html>", "text/html")
            return False
        return True


class FakeOpenAI(_Server):
    def __init__(self, mode="ok", *, models=("test-model",), reply="ok", **kw):
        super().__init__(mode, **kw)
        self.models, self.reply = list(models), reply

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/v1"

    def _handle(self, h, body):
        if not self._gate(h, body):
            return
        path = urlsplit(h.path).path
        if path == "/v1/models":
            models = ["other-model"] if self.mode == "wrong_model" else self.models
            h._send(200, {"object": "list", "data": [{"id": m} for m in models]})
        elif path == "/v1/chat/completions":
            h._send(200, {"choices": [{"message": {"content": self.reply}, "finish_reason": "stop"}]})
        else:
            h._send(404, {"error": "no route"})


class FakeComfy(_Server):
    """outputs: {prompt_id: {subfolder: {filename: bytes}}} served through /history and /view."""

    def __init__(self, mode="ok", *, outputs=None, prefix="", **kw):
        super().__init__(mode, **kw)
        self.outputs, self.prefix, self.uploads = outputs or {}, prefix, []

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}{self.prefix}"

    def _handle(self, h, body):
        if not self._gate(h, body):
            return
        parts = urlsplit(h.path)
        path = parts.path
        if self.prefix:
            if not path.startswith(self.prefix):
                h._send(404, {"error": "no route"})
                return
            path = path[len(self.prefix):]
        if path == "/system_stats":
            h._send(200, {"system": {"comfyui_version": "0.0-fake", "argv": []},
                          "devices": [{"name": "fake remote gpu", "type": "cuda", "vram_total": 8 << 30}]})
        elif path.startswith("/history/"):
            pid = path.rsplit("/", 1)[1]
            files = self.outputs.get(pid)
            if files is None:
                h._send(200, {})
                return
            rows = [{"filename": name, "subfolder": sub, "type": "output"}
                    for sub, names in files.items() for name in names]
            rows.append({"filename": "preview.png", "subfolder": "", "type": "temp"})
            h._send(200, {pid: {"status": {"status_str": "success", "completed": True},
                                "outputs": {"9": {"images": rows}}}})
        elif path == "/view":
            q = parse_qs(parts.query)
            sub, name = q.get("subfolder", [""])[0], q.get("filename", [""])[0]
            for files in self.outputs.values():
                if name in files.get(sub, {}):
                    h._send(200, files[sub][name], "application/octet-stream")
                    return
            h._send(404, {"error": "missing"})
        elif path == "/upload/image":
            self.uploads.append(len(body or b""))
            h._send(200, {"name": "x", "subfolder": "artpipe", "type": "input"})
        else:
            h._send(404, {"error": "no route"})
