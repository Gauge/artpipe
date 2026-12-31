"""Review server, loopback by default. Only cache and owner feedback are writable."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hmac
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
from urllib.parse import parse_qs, parse_qsl, unquote, urlencode, urlsplit

import capacity
import feed
import feed_tags
from film_encode import VP9
import gallery
from gentle import Gentle, Stopped
import label_sets
from latest import Latest, TYPES as latest_types
import quality
import samples
import samples_past
import showcase
from quality import LOG, latest, review_key
from paths import code_root, contained, root_alias
from render_lock import file_lock
from review_animation import animation
import review_index as index

UI = Path(__file__).with_name("review_ui")
WRITE = threading.Lock()
RENDER = threading.BoundedSemaphore(3)
KEY_FILE = "data/artpipe/gallery-access.key"
COOKIE = "gallery_key"
FOLDERS = feed.CACHE + "/folders.sqlite3"
SHOWCASE = index.CACHE + "/showcase.json"


def is_loopback(host):
    return ipaddress.ip_address(host).is_loopback


def access_key(home):
    """Return the stored LAN access key, creating it once (owner-only, git-ignored)."""
    path = contained(home, KEY_FILE)

    def read():
        try:
            return path.read_text(encoding="utf8").strip()
        except FileNotFoundError:
            return ""

    key = read()
    if len(key) < 32:
        candidate = secrets.token_urlsafe(32)
        with file_lock(contained(home, "data/artpipe/locks/gallery-access.lock"), track=False):
            key = read()
            if len(key) < 32:
                staged = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as out:
                        staged = Path(out.name)
                        out.write(candidate + "\n")
                    staged.replace(path)
                finally:
                    if staged is not None:
                        staged.unlink(missing_ok=True)
                key = candidate
    try:
        os.chmod(path, 0o600)  # also tightens a key file made by hand or by an older version
    except OSError:
        pass
    return key


def key_file_exposed(home):
    """True when other users can read the key file, e.g. on a filesystem that ignores modes."""
    return bool(contained(home, KEY_FILE).stat().st_mode & 0o077)


PRIVATE = [ipaddress.ip_network(n) for n in ("192.168.0.0/16", "172.16.0.0/12", "10.0.0.0/8")]


def interface_addresses():
    """IPv4 address of each interface as [(name, address)]. Linux only; empty elsewhere."""
    try:
        import fcntl
        import struct
        names = [name for _, name in socket.if_nameindex()]
    except (ImportError, OSError, AttributeError):
        return []
    found = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for name in names:
            try:  # SIOCGIFADDR
                raw = fcntl.ioctl(probe.fileno(), 0x8915, struct.pack("256s", name[:15].encode()))
            except OSError:
                continue
            found.append((name, socket.inet_ntoa(raw[20:24])))
    return found


def physical(name):
    """Network cards have a device link; VPN tunnels, bridges and containers do not."""
    return Path("/sys/class/net", name, "device").exists()


def rank_addresses(pairs, is_physical=physical):
    """Phone-reachable addresses first: physical interfaces, then private LAN ranges (192.168, 172.16, 10)."""
    def rank(pair):
        name, address = pair
        ip = ipaddress.ip_address(address)
        return not is_physical(name), next((i for i, net in enumerate(PRIVATE) if ip in net), len(PRIVATE)), name
    usable = [p for p in pairs if not (ipaddress.ip_address(p[1]).is_loopback or ipaddress.ip_address(p[1]).is_link_local)]
    return [address for _, address in sorted(usable, key=rank)]


def lan_addresses(bind):
    """Addresses a phone should use, best first. A wildcard IPv4 bind lists every interface."""
    if not ipaddress.ip_address(bind).is_unspecified:
        return [bind]
    v6 = ipaddress.ip_address(bind).version == 6
    if not v6:
        ranked = rank_addresses(interface_addresses())
        if ranked:
            return ranked
    try:
        with socket.socket(socket.AF_INET6 if v6 else socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("2001:db8::1", 9) if v6 else ("192.0.2.1", 9))  # No packet is sent.
            return [probe.getsockname()[0]]
    except OSError:
        return [socket.gethostname()]


def lan_address(bind):
    return lan_addresses(bind)[0]


def save(home, catalog, revision, data):
    if not isinstance(data, dict):
        raise ValueError()
    kind = data["kind"]
    if kind not in catalog.kinds:
        raise ValueError()
    item = catalog.items[data["id"]] if data.get("id") else {}
    if item and item["kind"] != kind:
        raise ValueError()
    rating, verdict = data.get("rating"), data.get("verdict")
    tags, note = data.get("tags", []), data.get("note", "")
    if (rating is not None and (type(rating) is not int or not 1 <= rating <= 5)
            or verdict not in (None, "good", "needs work", "reject")
            or not isinstance(tags, list) or len(tags) > 24
            or not all(isinstance(t, str) and len(t) <= 64 for t in tags)
            or not isinstance(note, str) or len(note) > 8000 or not item and (rating or verdict or tags)):
        raise ValueError()
    row = dict(kind=kind, path=item.get("path"), run_id=item.get("run"),
               timestamp=datetime.now(timezone.utc).isoformat(), reviewer="owner",
               code_revision=revision, rating=rating, verdict=verdict, tags=tags, note=note)
    if item.get("example_id"):
        row.update(example_id=item["example_id"], example_key=item["key"])
    path = contained(home, LOG)
    with WRITE:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row) + "\n")
    return row


def summary(home, kind=None, detailed=False):
    groups = defaultdict(list)
    for row in latest(home).values():
        if not kind or row["kind"] == kind:
            groups[row["kind"]].append(row)
    result = {}
    for name, rows in sorted(groups.items()):
        ratings = [r["rating"] for r in rows if r.get("rating")]
        items = [r for r in rows if review_key(r)]
        info = dict(reviewed=len(items), mean=round(sum(ratings)/len(ratings), 2) if ratings else None,
                    verdicts=Counter(r["verdict"] for r in items if r.get("verdict")),
                    tags=Counter(t for r in items for t in r.get("tags", [])),
                    note=next((r["note"] for r in rows if not review_key(r)), ""))
        if detailed:
            info["items"] = items
        else:
            info["notes"] = {review_key(r): r["note"] for r in items if r.get("note")}
        result[name] = info
    return dict(ok=True, kinds=result)


def displays(catalog, feedback, kinds):
    return {k: quality.display(record) for k, record in quality.join(catalog.evidence, feedback, kinds).items()}


class Showcase:
    def __init__(self, home, shelf):
        self.kinds, self.items, self.files = {}, {}, {}
        for kind, (_, meta, examples) in showcase.grouped(shelf.entries).items():
            self.kinds[kind] = dict(meta, area=index.AREA.get(kind, "Delivery"))
            for example in examples:
                self.items[example["id"]] = example
                for ref in example["inputs"] + example["outputs"]:
                    self.files[ref["id"]] = ref
        self.evidence = quality.snapshot(home)
        self.version = index.uid(json.dumps(list(self.items.values())) + json.dumps(self.kinds))


class Catalog:
    def __init__(self, home, chunks, partial=False):
        self.kinds, rows, self.paths = index.build(home, chunks, partial)
        for kind in showcase.HIDDEN:
            self.kinds.pop(kind, None)
        rows = [row for row in rows if row["kind"] in self.kinds]
        self.evidence = quality.snapshot(home)
        self.items = {r["id"]: r for r in rows}
        public = [{k: v for k, v in row.items() if k != "inputs" and (v or k == "seed")} for row in rows]
        self.payload = gzip.compress(json.dumps(dict(areas=list(index.AREAS), kinds=self.kinds,
                                                     items=public)).encode(), compresslevel=2)


def preview(home, path, video=False):
    """Cache thumbnails and a browser-compatible fallback for MPEG-4 Part 2."""
    identity = f"{path}:{path.stat().st_mtime_ns}"
    key = index.uid(f"{identity}:{VP9}" if video else identity)
    dest = contained(home, index.CACHE + "/" + key + (".webm" if video else ".png"))
    with RENDER:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file():
            return dest
        temp = dest.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        options = ([*VP9, "-pix_fmt", "yuv420p", "-c:a", "libopus", "-f", "webm"]
                   if video else ["-frames:v", "1", "-vf", "scale=400:260:force_original_aspect_ratio=decrease",
                                  "-f", "image2", "-vcodec", "png", "-update", "1"])
        try:
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-threads", "1",
                            "-protocol_whitelist", "file,pipe", "-i", str(path), "-threads", str(capacity.threads(2)),
                            *options, str(temp)], capture_output=True, check=True, timeout=120 if video else 15)
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)
        return dest


class ReviewServer(ThreadingHTTPServer):
    request_queue_size = 32

    def __init__(self, home, port=0, watch=(), host="127.0.0.1", tags=False, samples_only=False):
        home = Path(home).resolve()
        self.home, self.samples_only = home, samples_only
        self.lan = not is_loopback(host)
        self.key = access_key(home) if self.lan else None
        self.address_family = socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET
        self.stopping = threading.Event()
        self.gentle = Gentle(home, self.stopping)
        self.past = samples_past.Past(home, self.gentle)
        self.latest = self.feed = self.tagger = self.shelf = self.showcase = None
        if not samples_only:
            self.latest = Latest(home, watch, self.gentle, contained(home, FOLDERS))
            self.feed = feed.Feed(home, self.latest)
            self.shelf = showcase.Shelf(home, index.TYPES, index.AREAS["2.5D"].split())
            if tags:
                self.tagger = feed_tags.Tagger(self.feed, home, self.feed.store_path, gentle=self.gentle)
                self.gentle.own = lambda: getattr(self.tagger.process, "pid", None)
        self.chunks = {}
        self.catalog = None
        self.busy = threading.Lock()
        self.error = None
        try:
            self.revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code_root,
                                                    stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            self.revision = "unknown"
        super().__init__((host, port), Handler)
        self.addresses = lan_addresses(host) if self.lan else [host]
        self.host = self.address(self.addresses[0])

    def address(self, shown):
        return f"[{shown}]:{self.server_port}" if ":" in shown else f"{shown}:{self.server_port}"

    def allows(self, header):
        """Accept the exact loopback host, or on a LAN bind any IP literal or this machine's name."""
        if not self.lan:
            return header == self.host
        try:
            parts = urlsplit("//" + (header or ""))
            name, port = parts.hostname, parts.port
        except ValueError:
            return False
        if port != self.server_port or not name:
            return False
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            me = socket.gethostname().lower()
            return name in (me, me.split(".")[0] + ".local", "localhost")

    def authorized(self, cookie):
        if not self.lan:
            return True
        jar = SimpleCookie()
        try:
            jar.load(cookie or "")
        except Exception:
            return False
        morsel = jar.get(COOKIE)
        return bool(morsel) and hmac.compare_digest(morsel.value.encode(), self.key.encode())

    def update_showcase(self):
        if self.shelf.update(self.gentle):
            self.shelf.save(contained(self.home, SHOWCASE))
            self.showcase = None
        if self.showcase is None:
            self.showcase = Showcase(self.home, self.shelf)

    def watch_showcase(self):
        """Show the saved descriptions, then look for changed ones twice a minute, but not during a card job."""
        if self.shelf.load(contained(self.home, SHOWCASE)):
            self.showcase = Showcase(self.home, self.shelf)
        while not self.stopping.is_set():
            try:
                self.update_showcase()
            except Stopped:
                break
            except (ValueError, OSError) as exc:
                print(f"Showcase error: {exc}", file=sys.stderr, flush=True)
            self.stopping.wait(30)

    def watch_feed(self):
        """Rescan the disk every ten minutes. Someone looking at the feed also starts a rescan after 30 seconds."""
        while not self.stopping.is_set():
            try:
                self.gentle.hold()  # not inside the refresh, which first shows the saved list to someone who looks
            except Stopped:
                break
            self.feed.refresh()
            self.stopping.wait(600)

    def server_close(self):
        self.stopping.set()
        if self.tagger:
            self.tagger.close()
        super().server_close()

    def refresh(self, startup=False):
        if not self.busy.acquire(blocking=False):
            return
        try:
            self.error = None
            def publish(chunks):
                self.catalog = Catalog(self.home, chunks, partial=True)
            if startup:
                self.chunks = gallery._read_json(contained(self.home, index.CACHE + "/inventory.json")) or {}
                if self.chunks:
                    publish(self.chunks)
            self.chunks = index.refresh(self.home, self.chunks, None if self.chunks else publish,
                                        additions=startup and bool(self.chunks), gentle=self.gentle)
            self.catalog = Catalog(self.home, self.chunks)
            print(f"Indexed {len(self.catalog.kinds)} kinds, {len(self.catalog.items)} items", file=sys.stderr, flush=True)
        except Stopped:
            pass
        except Exception as exc:
            self.error = str(exc)
            print(f"Index error: {exc}", file=sys.stderr, flush=True)
        finally:
            self.busy.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, mime, size, status=200, own=False, **extra):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(size))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        # The viewer unpacks compressed models with WebAssembly. Only our own pages may, never a served output.
        wasm = " script-src 'self' 'wasm-unsafe-eval';" if own else ""
        self.send_header("Content-Security-Policy", f"default-src 'self';{wasm} img-src 'self' blob: data:; "
                         "connect-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Cache-Control", "private, max-age=3600" if self.path.startswith(("/thumb/", "/feed/thumb/")) else "no-store")
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()

    def reply(self, data, mime="application/json", **extra):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        self.headers_for(mime, len(data), **extra)
        self.wfile.write(data)

    def stream(self, path, *, download=False):
        size = path.stat().st_size
        start, end = 0, size - 1
        headers = {"Accept-Ranges": "bytes"}
        match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", self.headers.get("Range", ""), re.IGNORECASE)
        partial = match is not None and bool(match[1] or match[2])
        if partial:
            if match[1]:
                start = int(match[1])
                end = min(int(match[2] or end), end)
            else:
                start = max(0, size - int(match[2]))
            if start > end:
                return self.reply(b"", "text/plain", status=416, **{**headers, "Content-Range": f"bytes */{size}"})
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if download or path.suffix.lower() == ".svg":
            headers["Content-Disposition"] = "attachment"
        with path.open("rb") as f:
            self.headers_for(mime, end-start+1, 206 if partial else 200, own=path.is_relative_to(UI), **headers)
            if size:
                self.connection.sendfile(f, start, end-start+1)

    def deny(self):
        body = b"Access key required. Open the URL printed by tools/dev/art-dev gallery --serve.\n"
        self.headers_for("text/plain; charset=utf-8", len(body), 403)
        self.wfile.write(body)

    def login(self):
        """Trade ?key=... for an HttpOnly cookie, then redirect so the key leaves the address bar."""
        server, url = self.server, urlsplit(self.path)
        query = parse_qsl(url.query, keep_blank_values=True)
        given = [v for k, v in query if k == "key"]
        if not given:
            return False
        if not hmac.compare_digest(given[0].encode(), server.key.encode()):
            self.deny()
            return True
        rest = urlencode([(k, v) for k, v in query if k != "key"])
        self.send_response(303)
        self.send_header("Location", url.path + ("?" + rest if rest else ""))
        self.send_header("Set-Cookie", f"{COOKIE}={server.key}; HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return True

    def redirect(self, where):
        self.send_response(303)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        server = self.server
        if not server.allows(self.headers.get("Host")):
            return self.send_error(403)
        if server.lan and "key=" in self.path and self.login():
            return
        if not server.authorized(self.headers.get("Cookie")):
            return self.deny()
        route = urlsplit(self.path).path
        if server.samples_only and not re.fullmatch(r"/samples(/data|/file/.+)?|/(?:three/)?[\w.-]+\.(?:js|css)", route):
            return self.redirect("/samples") if route == "/" else self.send_error(404)
        catalog = server.catalog
        shelf = server.showcase
        try:
            if route == "/showcase":
                if not shelf:
                    return self.reply({"version": None, "waiting": server.gentle.waiting})
                # Appends in another tab also invalidate the current reviews.
                try:
                    size = contained(server.home, LOG).stat().st_size
                except FileNotFoundError:
                    size = 0
                version = f"{shelf.version}-{size}"
                if urlsplit(self.path).query == version:
                    return self.reply({"version": version})
                feedback = latest(server.home)
                return self.reply(dict(version=version, areas=list(index.AREAS), kinds=shelf.kinds,
                                       items=list(shelf.items.values()), feedback=feedback,
                                       quality=displays(shelf, feedback, shelf.kinds)))
            if route == "/feed" or route.startswith("/feed/"):
                return self.serve_feed(route, urlsplit(self.path).query)
            if route == "/latest":
                recent = server.latest
                if not server.gentle.busy():
                    recent.load()
                    recent.refresh()
                if recent.groups is None:
                    return self.reply({"cards": None})
                hours = int(urlsplit(self.path).query or 24)
                return self.reply({"cards": recent.cards(min(max(hours, 1), 168)), "sheets": recent.sheets()})
            if route.startswith("/latest/"):
                return self.reply({"files": server.latest.files(route[8:])})
            if route == "/state":
                start = not catalog and not server.busy.locked() and not server.error
                if start:
                    threading.Thread(target=server.refresh, args=(True,), daemon=True).start()
                return self.reply(dict(busy=start or server.busy.locked(), error=server.error, waiting=server.gentle.waiting, version=id(catalog),
                                       ready=bool(catalog), feedback=latest(server.home)))
            if route == "/quality" and catalog:
                return self.reply(displays(catalog, latest(server.home), catalog.kinds))
            if route == "/index" and catalog:
                return self.reply(catalog.payload, **{"Content-Encoding": "gzip"})
            if route == "/label":
                return self.stream(contained(UI, "label.html"))
            if route == "/label/sets":
                return self.reply(dict(sets=label_sets.public(server.home)))
            if route.startswith("/label/media/"):
                name, item_id, side = route[13:].split("/")
                return self.stream(label_sets.media(server.home, name, item_id, side))
            if route == "/samples":
                return self.stream(contained(UI, "samples.html"))
            if route == "/samples/data":
                name = (parse_qs(urlsplit(self.path).query).get("report") or [None])[0]
                page = samples.view(server.home, name, server.past)
                server.past.update(soon=page.get("pending"))
                return self.reply(dict(page, only=server.samples_only))
            if route.startswith("/samples/file/"):
                name, item, path = unquote(route[14:]).split("/", 2)
                if not samples.NAME.fullmatch(name) or not samples.NAME.fullmatch(item):
                    return self.send_error(404)
                root = contained(server.home, f"{samples.BASE}/{name}/samples/{item}")
                return self.stream(contained(root, root / path))
            if route == "/" or re.fullmatch(r"/(?:three/)?[\w.-]+\.(?:js|css)", route):
                return self.stream(contained(UI, route[1:] or "index.html"))
            action, _, key = route[1:].partition("/")
            if shelf and key in shelf.files:
                ref = shelf.files[key]
                path = contained(server.home, root_alias(server.home, ref["path"]))
                if action == "media":
                    return self.stream(path, download=ref["type"] == "file")
                if action == "video" and ref["type"] == "video":
                    return self.stream(preview(server.home, path, video=True))
                return self.send_error(404)
            if server.latest and key in server.latest.paths:
                path = server.latest.resolve(key)
                kind = latest_types[path.suffix.lower()]
                if action == "media":
                    return self.stream(path)
                if action == "animation" and key in server.latest.sequences:
                    return self.reply(server.latest.animation(key))
                if action == "thumb" and kind in {"image", "video"}:
                    return self.stream(preview(server.home, path))
                if action == "video" and kind == "video":
                    return self.stream(preview(server.home, path, video=True))
                return self.send_error(404)
            if not catalog or key not in catalog.paths:
                return self.send_error(404)
            path = contained(server.home / "output", server.home / root_alias(server.home, catalog.paths[key]))
            if action == "media":
                return self.stream(path)
            if action == "animation":
                return self.reply(animation(server.home, catalog.items[key], catalog.paths))
            if action == "thumb" and catalog.items[key]["type"] in {"image", "video"}:
                return self.stream(preview(server.home, path))
            if action == "video" and catalog.items[key]["type"] == "video":
                return self.stream(preview(server.home, path, video=True))
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, StopIteration,
                ZeroDivisionError, subprocess.SubprocessError):
            self.send_error(404)

    def serve_feed(self, route, query):
        server = self.server
        recent = server.feed
        recent.ensure()
        params = parse_qs(query, keep_blank_values=False)
        if route == "/feed":
            def number(name, default):
                value = (params.get(name) or [""])[0]
                return int(value) if value.isdigit() else default
            return self.reply(dict(recent.query(params, number("offset", 0), number("limit", feed.PAGE)), **recent_state(server)))
        if route == "/feed/state":
            return self.reply(recent_state(server))
        if route == "/feed/facets":
            return self.reply(recent.facets())
        kind, _, key = route[6:].partition("/")
        if kind == "item":
            return self.reply(recent.detail(key))
        if kind == "thumb":
            return self.stream(recent.thumb(key))
        if kind == "file":
            return self.stream(recent.file(key), download=True)
        if kind == "manifest":
            return self.stream(recent.manifest(key))
        self.send_error(404)

    def do_POST(self):
        server = self.server
        host = self.headers.get("Host")
        if (not server.allows(host) or self.headers.get("Origin") != "http://" + host
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        if not server.authorized(self.headers.get("Cookie")):
            return self.deny()
        if server.samples_only and self.path != "/samples/mark":
            return self.send_error(404)
        try:
            if self.path == "/label/answer":
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 16384:
                    return self.send_error(400)
                return self.reply(label_sets.save(server.home, json.loads(self.rfile.read(length))))
            if self.path == "/samples/mark":
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 32768:
                    return self.send_error(400)
                return self.reply(samples.mark(server.home, json.loads(self.rfile.read(length))))
            if self.path == "/refresh":
                threading.Thread(target=server.refresh, daemon=True).start()
                return self.reply({"ok": True})
            if self.path != "/feedback":
                return self.send_error(404)
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 65536:
                return self.send_error(400)
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError()
            catalog = server.showcase if data.get("scope") == "showcase" else server.catalog
            if not catalog:
                return self.send_error(404)
            row = save(server.home, catalog, server.revision, data)
            self.reply(dict(row, quality=displays(catalog, latest(server.home), [row["kind"]])[row["kind"]]))
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
        except OSError:
            self.send_error(500)


def recent_state(server):
    state = server.feed.state()
    state["tagging"] = server.tagger.status() if server.tagger else None
    return state


def banner(server):
    """Startup lines. The key itself is never printed, so it stays out of logs and the journal."""
    if not server.lan:
        return [f"http://{server.host}/"]
    lines = [f"Listening on the local network: http://{server.host}/"]
    lines += [f"  also http://{server.address(a)}/" for a in server.addresses[1:]]
    lines.append(f"Open it once on your phone with ?key=KEY added, where KEY is the content of {KEY_FILE}. "
                 "The key is then kept in a cookie, so bookmark the plain URL.")
    if key_file_exposed(server.home):
        lines.append(f"Warning: other users can read {KEY_FILE}; this filesystem ignores file permissions.")
    return lines


def serve(home, port, watch=(), host="127.0.0.1", tags=True, samples_only=False):
    with ReviewServer(home, port, watch, host, tags, samples_only) as server:
        for line in banner(server):
            print(line, file=sys.stderr, flush=True)
        if not samples_only:
            threading.Thread(target=server.watch_feed, daemon=True, name="feed").start()
            threading.Thread(target=server.watch_showcase, daemon=True).start()
        if server.tagger:
            server.tagger.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return {"ok": True}
