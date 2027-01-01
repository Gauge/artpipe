"""Serve an explicit selection of models in this checkout's loopback viewer."""

import contextlib
from dataclasses import dataclass
import errno
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time

from paths import code_root, contained
from render_lock import file_lock
from viewer3d_run import IMAGE_TYPES, MODEL_TYPES


LOOPBACK = "127.0.0.1"
UI = code_root / "tools/artpipe/viewer_ui"
THREE = code_root / "tools/dev/review_ui/three"
STATIC = {f"/ui/{name}": UI / name for name in ("workspace.js", "workspace.css", "scene.js", "camera.js")}
STATIC.update({f"/three/{name}": THREE / name for name in (
    "three.module.min.js", "GLTFLoader.js", "OrbitControls.js", "BufferGeometryUtils.js",
    "OBJLoader.js", "STLLoader.js", "PLYLoader.js", "meshopt_decoder.module.js", "LICENSE",
)})
TYPES = {".glb": "model/gltf-binary", ".js": "text/javascript", ".css": "text/css",
         ".html": "text/html; charset=utf-8", ".obj": "text/plain; charset=utf-8",
         ".ply": "application/octet-stream", ".stl": "model/stl", ".png": "image/png",
         ".jpeg": "image/jpeg", ".jpg": "image/jpeg", ".webp": "image/webp"}
MAX_REQUEST = 128 * 1024
MAX_MODELS = 32
MAX_REFERENCES = 64
LINK = re.compile(r"/view/([A-Za-z0-9_-]{24})(?:/(selection|[0-9]{1,3}))?\Z")


@dataclass(frozen=True)
class Asset:
    path: Path | None
    identity: tuple[int, int] | None
    data: dict
    sample: str | None = None

    @classmethod
    def select(cls, item, allowed):
        path = Path(item["path"]).resolve(strict=True)
        info = path.stat()
        if path.suffix.lower() not in allowed or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Unsupported file: {path.name}")
        name = item.get("name") or path.name
        return cls(path, (info.st_dev, info.st_ino), {
            "name": name, "format": path.suffix.lower()[1:], "bytes": info.st_size,
            **{key: item[key] for key in ("camera", "openEdges") if item.get(key) is not None},
        })

    @contextlib.contextmanager
    def read(self):
        if self.path.resolve(strict=True) != self.path:
            raise FileNotFoundError
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(self.path, flags), "rb") as stream:
            info = os.fstat(stream.fileno())
            if (info.st_dev, info.st_ino) != self.identity or not stat.S_ISREG(info.st_mode):
                raise FileNotFoundError
            yield stream, info.st_size

    def saved(self):
        return {"path": str(self.path) if self.path else None, "identity": self.identity,
                "data": self.data, "sample": self.sample}

    @classmethod
    def restore(cls, row, allowed):
        name, identity, data, sample = (row[key] for key in ("path", "identity", "data", "sample"))
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise ValueError("Invalid viewer asset metadata.")
        if sample:
            legal = {"drawing": ".png", **dict.fromkeys(("marker", "assembly", "block", "metal", "wave"), ".glb")}
            if name is not None or identity is not None or legal[sample] not in allowed or data.get("format") != legal[sample][1:]:
                raise ValueError("Invalid viewer sample registration.")
            return cls(None, None, data, sample)
        path = Path(name)
        if not path.is_absolute() or path.suffix.lower() not in allowed or data.get("format") != path.suffix.lower()[1:]:
            raise ValueError("Invalid viewer file registration.")
        if len(identity) != 2 or any(type(value) is not int for value in identity):
            raise ValueError("Invalid viewer file identity.")
        return cls(path, tuple(identity), data)


@dataclass(frozen=True)
class Selection:
    models: tuple[Asset, ...]
    references: tuple[Asset, ...]
    port: int

    def key(self):
        return tuple(tuple((asset.path, asset.identity, asset.sample) for asset in group)
                     for group in (self.models, self.references))

    def saved(self):
        return {"models": [asset.saved() for asset in self.models],
                "references": [asset.saved() for asset in self.references], "port": self.port}

    @classmethod
    def restore(cls, row):
        models, references, port = (row[key] for key in ("models", "references", "port"))
        if not (0 < len(models) <= MAX_MODELS and len(references) <= MAX_REFERENCES and valid_port(port)):
            raise ValueError("Invalid viewer selection.")
        return cls(tuple(Asset.restore(item, MODEL_TYPES) for item in models),
                   tuple(Asset.restore(item, IMAGE_TYPES) for item in references), port)


def valid_port(port):
    return type(port) is int and 0 < port < 65536


def write_state(path, value):
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="viewer-", suffix=".tmp", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(json.dumps(value, allow_nan=False).encode())
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def saved_links(path):
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        port, links = saved["port"], saved["links"]
        if not (valid_port(port) and isinstance(links, dict)):
            raise ValueError("Invalid viewer registry.")
    except (OSError, ValueError, TypeError, KeyError):
        return 0, {}
    selections = {}
    for link, value in links.items():
        if re.fullmatch(r"[A-Za-z0-9_-]{24}", link):
            with contextlib.suppress(ValueError, TypeError, KeyError, OverflowError):
                selections[link] = Selection.restore(value)
    return port, selections


class ViewerServer(HTTPServer):
    allow_reuse_address = os.name != "nt"

    def __init__(self, registry):
        self.registry = registry
        preferred, self.sessions = saved_links(registry)
        super().__init__((LOOPBACK, preferred), ViewerHandler, bind_and_activate=False)
        try:
            try:
                self.server_bind()
            except OSError as exc:
                if not preferred or exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                    raise
                self.server_address = (LOOPBACK, 0)
                self.server_bind()
            self.server_activate()
        except BaseException:
            self.server_close()
            raise
        self.host = f"{LOOPBACK}:{self.server_port}"
        self.token = secrets.token_urlsafe(32)
        self.by_selection = {selection.key(): link for link, selection in self.sessions.items()}
        self.running = True

    def server_bind(self):
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def register(self, models, references):
        selection = Selection(tuple(models), tuple(references), self.server_port)
        key = selection.key()
        link = self.by_selection.get(key) or secrets.token_urlsafe(18)
        previous = self.sessions.get(link)
        if previous != selection:
            proposed = {**self.sessions, link: selection}
            write_state(self.registry, {"port": self.server_port,
                                        "links": {name: value.saved() for name, value in proposed.items()}})
            self.sessions = proposed
            self.by_selection[key] = link
        reply = {"url": f"http://{self.host}/view/{link}"}
        if previous is not None and previous.port != self.server_port:
            reply["previous_url"] = f"http://{LOOPBACK}:{previous.port}/view/{link}"
        return reply

    def get_request(self):
        connection, peer = super().get_request()
        connection.settimeout(3)
        return connection, peer


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, code, kind, size):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
                         "style-src 'self'; connect-src 'self' blob: data:; img-src 'self' blob: data:; "
                         "base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()

    def send_bytes(self, code, value, kind="text/plain; charset=utf-8"):
        self.headers_for(code, kind, len(value))
        self.wfile.write(value)

    def send_json(self, code, value):
        self.send_bytes(code, json.dumps(value).encode(), "application/json")

    def allowed(self, *, document=False):
        origin = self.headers.get_all("Origin", [])
        navigation = (document and self.headers.get("Sec-Fetch-Mode") == "navigate"
                      and self.headers.get("Sec-Fetch-Dest") == "document")
        return (self.headers.get_all("Host", []) == [self.server.host]
                and origin in ([], [f"http://{self.server.host}"])
                and (navigation or self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin")))

    def do_GET(self):
        route = self.path.partition("?")[0]
        match = LINK.fullmatch(route)
        if not self.allowed(document=bool(match and not match[2])):
            return self.send_bytes(403, b"This viewer is available from its local page only.")
        if route in STATIC:
            return self.send_static(STATIC[route])
        if not match or match[1] not in self.server.sessions:
            return self.send_bytes(404, b"Viewer link unavailable. Open a new link with art view3d.")
        selection = self.server.sessions[match[1]]
        assets = selection.models + selection.references
        item = match[2]
        if item is None:
            return self.send_static(UI / "workspace.html")
        if item == "selection":
            entries = [{**asset.data, "src": index} for index, asset in enumerate(assets)]
            cut = len(selection.models)
            return self.send_json(200, {"models": entries[:cut], "references": entries[cut:]})
        index = int(item)
        if index >= len(assets):
            return self.send_bytes(404, b"File is outside this selection.")
        asset = assets[index]
        if asset.sample:
            from viewer3d_sample import content

            return self.send_bytes(200, content(asset.sample), TYPES["." + asset.data["format"]])
        try:
            with asset.read() as (stream, size):
                self.headers_for(200, TYPES[asset.path.suffix.lower()], size)
                with contextlib.suppress(OSError):
                    shutil.copyfileobj(stream, self.wfile, 256 * 1024)
        except (ConnectionError, TimeoutError):
            pass
        except OSError:
            self.send_bytes(404, b"The selected file changed or is no longer available.")

    def send_static(self, path):
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return self.send_bytes(404, b"Viewer resource is missing.")
        self.send_bytes(200, data, TYPES.get(path.suffix, "text/plain"))

    def do_POST(self):
        if not self.allowed() or not secrets.compare_digest(
                self.headers.get("Authorization", "").encode("utf-8"), self.server.token.encode("ascii")):
            return self.send_bytes(403, b"This command requires the local Artpipe viewer client.")
        if self.path == "/info":
            return self.send_json(200, {"viewer": 1, "pid": os.getpid()})
        if self.path == "/stop":
            self.server.running = False
            self.server.server_close()
            return self.send_json(200, {"stopped": True})
        if self.path != "/show":
            return self.send_bytes(404, b"Unknown command.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_REQUEST:
                raise ValueError("Viewer selection is too large or empty.")
            selection = json.loads(self.rfile.read(size))
            if not isinstance(selection, dict):
                raise ValueError("Expected a viewer selection object.")
            if sample := selection.get("sample"):
                from viewer3d_sample import selection as samples

                if sample not in ("marker", "suite"):
                    raise ValueError("Unknown synthetic viewer sample.")
                models, references = ([Asset(None, None, info, key) for key, info in group] for group in samples(sample))
            else:
                models, references = selection["models"], selection["references"]
                if not 0 < len(models) <= MAX_MODELS or len(references) > MAX_REFERENCES:
                    raise ValueError(f"Select 1–{MAX_MODELS} models and up to {MAX_REFERENCES} reference pictures.")
                models = [Asset.select(item, MODEL_TYPES) for item in models]
                references = [Asset.select(item, IMAGE_TYPES) for item in references]
            result = self.server.register(models, references)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            return self.send_json(400, {"error": str(exc)})
        self.send_json(200, result)

    def do_OPTIONS(self):
        self.send_bytes(403, b"Cross-origin access is unavailable.")


def serve(state):
    with ViewerServer(state.with_suffix(".links")) as server:
        write_state(state, {"port": server.server_port, "token": server.token, "pid": os.getpid()})
        while server.running:
            server.handle_request()


def request(state, route, data=None):
    client = HTTPConnection(LOOPBACK, state["port"], timeout=4)
    with contextlib.closing(client):
        client.request("POST", route, body=json.dumps(data) if data is not None else b"",
                       headers={"Authorization": state["token"], "Content-Type": "application/json"})
        response = client.getresponse()
        if response.status not in (200, 400):
            raise ConnectionError("Viewer endpoint did not recognize this checkout.")
        return json.load(response)


def existing(state_path):
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        port, token, pid = (state[k] for k in ("port", "token", "pid"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not (valid_port(port) and isinstance(token, str)
            and re.fullmatch(r"[A-Za-z0-9_-]{43}", token) and type(pid) is int):
        return None
    try:
        if request(state, "/info") == {"viewer": 1, "pid": pid}:
            return state
    except TimeoutError as exc:
        raise TimeoutError("The existing viewer is busy. Give it time to finish serving the current file.") from exc
    except (ConnectionError, HTTPException, ValueError):
        return None
    return None


def start(state_path):
    state_path.unlink(missing_ok=True)
    detached = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS}
                if os.name == "nt" else {"start_new_session": True})
    with (state_path.parent / "viewer.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, "-B", __file__, str(state_path)],
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log, **detached)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and process.poll() is None:
        if (state := existing(state_path)) and state["pid"] == process.pid:
            return state
        time.sleep(0.03)
    if process.poll() is None:
        process.terminate()
        process.wait(timeout=3)
    raise RuntimeError(f"Could not start the viewer. See {state_path.parent / 'viewer.log'}.")


def command(args, root, home):
    cwd = Path(os.environ.get("ARTPIPE_CALLER_CWD", root))
    if (args.models or args.reference or args.views) and (args.stop or args.sample):
        raise ValueError("Use --stop or --sample on its own.")
    if not (args.models or args.sample or args.stop):
        raise ValueError("Supply RUN/STEP, a GLB, OBJ, STL or PLY file, or try ./art view3d --sample.")
    from viewer3d_run import from_run, sheet_references

    models, pictures, missing = {}, {}, []
    for value in args.models:
        path = cwd / Path(value).expanduser()
        if path.suffix.lower() in MODEL_TYPES:
            asset = Asset.select({"path": path}, MODEL_TYPES)
            models.setdefault(str(asset.path), {"path": str(asset.path)})
        else:
            found, refs, absent = from_run(value, root, home)
            models.update((item["path"], item) for item in found)
            pictures.update((item["path"], item) for item in refs)
            missing.extend(absent)
    missing = list(dict.fromkeys(missing))
    if missing and not models:
        error = ValueError("No recorded 3D models are available to open.")
        error.missing = missing
        raise error
    for value in args.reference:
        asset = Asset.select({"path": cwd / Path(value).expanduser()}, IMAGE_TYPES)
        pictures.setdefault(str(asset.path), {"path": str(asset.path)})
    for value in args.views:
        refs = sheet_references((cwd / Path(value).expanduser()).resolve(strict=True))
        pictures.update((item["path"], item) for item in refs)
    selection = {"sample": args.sample} if args.sample else {"models": list(models.values()), "references": list(pictures.values())}
    checkout = sha256(os.fsencode(root)).hexdigest()[:16]
    folder = contained(home, f"data/artpipe/tmp/view3d/{checkout}")
    state_path = folder / "viewer.endpoint"
    with file_lock(folder / "viewer.lock", track=False):
        state = existing(state_path)
        if args.stop:
            result = request(state, "/stop") if state else {"stopped": False}
            state_path.unlink(missing_ok=True)
            return {"ok": True, **result}
        reused = state is not None
        result = request(state or start(state_path), "/show", selection)
        if "error" in result:
            raise ValueError(result["error"])
        if previous := result.get("previous_url"):
            say = f"Open the replacement viewer link {result['url']} on this computer, since the address {previous} changed."
        else:
            say = "Open this link on this computer to inspect the 3D model."
        if missing:
            result["missing"] = missing
            say = say.removesuffix(".") + f" ({len(missing)} unavailable)."
        return {"ok": True, **result, "say": say, "reused": reused}


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
