"""Open the sample report in a headless Firefox, wait until its data is drawn and say what is broken on it."""
import base64
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlencode

# Runs in the page: waits for the data, then loads every picture the page shows and counts those that cannot be drawn.
LOOK = """(async () => {
  for (let i = 0; i < 300 && !document.body.dataset.ready; i++) await new Promise(r => setTimeout(r, 100))
  for (const more of document.querySelectorAll('details.files')) more.open = true
  const images = [...document.querySelectorAll('#main img')], broken = []
  await Promise.all(images.map(i => new Promise(done => {
    const end = () => { if (!i.naturalWidth && i.className !== 'strip') broken.push(decodeURIComponent(i.src.split('/file/')[1] || i.src)); done() }
    i.loading = 'eager'
    if (i.complete) end(); else { i.onload = i.onerror = end; setTimeout(end, 20000) }
  })))
  const views = [...document.querySelectorAll('.views')], strips = {}
  for (const v of views) {
    const file = decodeURIComponent((v.dataset.url || '').split('/file/')[1] || '')
    if (!file) continue  // shown from a saved strip
    v.scrollIntoView()
    for (let i = 0; i < 100 && v.childNodes.length < 4 && !v.textContent; i++) await new Promise(r => setTimeout(r, 50))
    const shots = [...v.querySelectorAll('img')]
    if (!shots.length) { broken.push(file + ' ' + v.textContent); continue }
    await Promise.all(shots.map(i => i.decode()))
    const c = Object.assign(document.createElement('canvas'), {width: 300 * shots.length, height: 300})
    const pen = c.getContext('2d')
    pen.fillStyle = '#e4e9ee'
    pen.fillRect(0, 0, c.width, c.height)
    shots.forEach((i, n) => pen.drawImage(i, 300 * n, 0, 300, 300))
    strips[file] = c.toDataURL('image/webp', .85)
  }
  for (const more of document.querySelectorAll('details.files')) more.open = false
  scrollTo(0, 0)
  return JSON.stringify({strips, ready: document.body.dataset.ready || null, images: images.length, broken,
    players: document.querySelectorAll('audio,video').length, models: views.length,
    empty: [...document.querySelectorAll('.item')].filter(s => !s.querySelector('.lead, .side:last-child :is(img,audio,video,.views,.said)')).map(s => s.id),
    wide: document.documentElement.scrollWidth > innerWidth + 1})
})()"""


class Socket:
    """The few lines of WebSocket the browser's remote protocol needs."""
    def __init__(self, port):
        self.s = socket.create_connection(("127.0.0.1", port), 20)
        self.s.settimeout(90)
        self.s.sendall((f"GET /session HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                        f"Sec-WebSocket-Key: {base64.b64encode(secrets.token_bytes(16)).decode()}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        self.f, self.n = self.s.makefile("rb"), 0
        if b"101" not in self.f.readline():
            raise RuntimeError("Firefox refused the connection")
        while self.f.readline().strip():
            pass

    def call(self, method, **params):
        self.n += 1
        data, mask = json.dumps(dict(id=self.n, method=method, params=params)).encode(), secrets.token_bytes(4)
        size = bytes([128 | len(data)]) if len(data) < 126 else bytes([254]) + len(data).to_bytes(2, "big")
        self.s.sendall(b"\x81" + size + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))
        text = b""
        while True:
            head, size = self.f.read(2)
            size = int.from_bytes(self.f.read(2 if size == 126 else 8), "big") if size > 125 else size
            text += self.f.read(size)
            if not head & 128:
                continue
            answer, text = json.loads(text) if head & 15 < 3 else {}, b""
            if answer.get("id") == self.n:
                if answer.get("type") == "error":
                    raise RuntimeError(f"{method}: {answer.get('message')}")
                return answer["result"]


def look(address, pages, width, target):
    """{page: what LOOK found}, with one screenshot of each page in `target`."""
    if not shutil.which("firefox"):
        raise RuntimeError("the page check needs Firefox")
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as profile:
        browser = subprocess.Popen(["firefox", "--headless", "--no-remote", "--profile", profile, "--remote-debugging-port", "0", "about:blank"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=dict(os.environ, MOZ_CRASHREPORTER_DISABLE="1"))
        limit = threading.Timer(240, browser.kill)
        limit.start()
        try:
            port = next((int(m[1]) for line in browser.stderr if (m := re.search(r"BiDi listening on ws://[^:]+:(\d+)", line))), None)
            if not port:
                raise RuntimeError("Firefox did not start")
            threading.Thread(target=lambda: [None for _ in browser.stderr], daemon=True).start()
            page = Socket(port)
            page.call("session.new", capabilities={})
            tab = page.call("browsingContext.getTree")["contexts"][0]["context"]
            page.call("browsingContext.setViewport", context=tab, viewport=dict(width=width, height=900))
            found = {}
            for name, query in pages.items():
                start = time.monotonic()
                page.call("browsingContext.navigate", context=tab, url=f"{address}/samples?{urlencode(query)}", wait="complete")
                got = page.call("script.evaluate", expression=LOOK, target=dict(context=tab), awaitPromise=True)
                if got.get("type") != "success":
                    raise RuntimeError(f"page {name}: {got.get('exceptionDetails', {}).get('text')}")
                shot = page.call("browsingContext.captureScreenshot", context=tab, origin="viewport")
                (target / f"{name}.png").write_bytes(base64.b64decode(shot["data"]))
                found[name] = dict(json.loads(got["result"]["value"]), seconds=round(time.monotonic() - start, 1), picture=str(target / f"{name}.png"))
            return found
        finally:
            limit.cancel()
            browser.terminate()
            browser.wait(20)


def check(doc, address, width, target, samples=None):
    """All pages of one report. `ok` is false when a page did not get its data, or shows a broken picture or a sample without a view."""
    categories = sorted({s["category"] for s in doc["samples"]})
    pages = {"overview": dict(report=doc["report"]), **{c: dict(report=doc["report"], category=c) for c in categories}}
    found = look(address, pages, width, Path(target))
    waiting = {s["id"] for s in doc["samples"] if s["status"] != "done"}
    for page in found.values():
        for file, strip in page.pop("strips", {}).items():  # REPORT/SAMPLE/out/….glb: later the page shows this strip at once
            _, sample, *rest = file.split("/")
            if samples and sample in {s["id"] for s in doc["samples"]} and rest:
                path = samples / sample / "views" / f"{Path(rest[-1]).stem}.webp"
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(base64.b64decode(strip.split(",", 1)[1]))
        page["empty"] = [i for i in page["empty"] if i not in waiting]
    return dict(ok=all(p["ready"] not in (None, "failed", "0") and not p["broken"] and not p["empty"] for p in found.values()), report=doc["report"], pages=found)
