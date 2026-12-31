"""Small filesystem fixtures and loopback HTTP invariants for the owner gallery."""

import argparse
from contextlib import closing, redirect_stdout, redirect_stderr
import io
import http.client
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/dev"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import review_index as index
import review_server as server


class ReviewTests(unittest.TestCase):
    def test_cli_keeps_feedback_and_progress_separate(self):
        import dev_main
        log = self.home / server.LOG
        log.parent.mkdir(parents=True)
        snapshot = b'{"kind":"symbolic","path":null,"note":"Keep this note."}\n'
        with log.open("xb") as f:
            f.write(snapshot)
        for args in (["feedback"], ["feedback", "--kind", "symbolic", "--json"], ["gallery", "--serve"]):
            stdout, stderr = io.StringIO(), io.StringIO()
            with (self.subTest(args=args), patch.object(dev_main, "OUT", self.home / "output/artpipe"),
                  patch.object(sys, "argv", ["art-dev", *args]), patch.object(server, "ReviewServer") as fake,
                  patch.object(server.threading, "Thread"), redirect_stdout(stdout), redirect_stderr(stderr)):
                fake.return_value.__enter__.return_value.host = "127.0.0.1:8765"
                fake.return_value.__enter__.return_value.lan = False
                self.assertEqual(dev_main.cli(), 0)
                result = json.loads(stdout.getvalue())
                self.assertEqual(len(stdout.getvalue().splitlines()), 1)
                self.assertTrue(result["ok"])
                if args[0] == "feedback":
                    self.assertEqual(result["kinds"]["symbolic"]["note"], "Keep this note.")
                    fake.assert_not_called()
                else:
                    self.assertIn("http://127.0.0.1:8765/", stderr.getvalue())
                self.assertEqual(log.read_bytes(), snapshot)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()
        self.run = self.home / "output/artpipe/run"
        self.step = self.run / "line"
        self.step.mkdir(parents=True)
        (self.step / "mix.wav").write_bytes(b"audio")
        (self.step / "score.mid").write_bytes(b"midi")
        (self.run / "manifest.json").write_text(json.dumps({
            "id": "run", "job": {"steps": [{"id": "line", "kind": "symbolic", "seed": 17}]},
            "steps": [{"id": "line", "result": {"path": "score.mid"}}]}))

    def test_incremental_index_and_evidence(self):
        audit = self.home / "data/artpipe/tmp/purpose-audit.md"
        audit.parent.mkdir(parents=True)
        audit.write_text("<tr><td>symbolic</td><td>ASSET</td><td>high</td></tr>")
        ratings = self.home / "output/battery/ratings.csv"
        ratings.parent.mkdir()
        ratings.write_text("kind,run,mean,source,case\nsymbolic,run,4,output/artpipe/run/line/score.mid,one\n")
        chunks = index.refresh(self.home, {})
        with patch.object(index, "read_metadata", side_effect=AssertionError):
            (self.step / "more.txt").write_text("extra")
            cached = index.refresh(self.home, chunks)
        kinds, rows, paths = index.build(self.home, cached)
        self.assertEqual(kinds["symbolic"], {"area": "Music", "score": 4, "value": "high"})
        score = next(i for i in rows if i["type"] == "midi")
        self.assertEqual((score["seed"], score["source"], score["featured"]), (17, "Battery", True))
        self.assertTrue(paths[score["wav"]].endswith("mix.wav"))
        self.assertTrue(any(i["type"] == "text" for i in rows))
        self.assertEqual(len(list(self.step.iterdir())), 3)

    def test_loopback_and_append_only_round_trip(self):
        with server.ReviewServer(self.home) as app:
            self.assertEqual(app.server_address[0], "127.0.0.1")
            app.refresh()
            key = next(iter(app.catalog.items))
            item = app.catalog.items[key]
            data = dict(kind="symbolic", id=key, rating=4, verdict="good", tags=["timing"], note="test")
            worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
            worker.start()

            def post(payload, origin):
                with closing(http.client.HTTPConnection(app.host, timeout=3)) as client:
                    client.request("POST", "/feedback", json.dumps(payload),
                                   {"Content-Type": "application/json", "Origin": origin})
                    response = client.getresponse()
                    if response.status == 200:
                        lines = json.loads(response.read())["quality"]
                        if payload.get("rating"):
                            self.assertIn(f"{payload['rating']}★ × 1", " ".join(lines))
                    return response.status

            try:
                origin = "http://" + app.host
                self.assertEqual(post(data, "null"), 403)
                self.assertEqual(post(dict(data, rating=9), origin), 400)
                self.assertEqual(post(data, origin), 200)
                self.assertEqual(post(dict(data, rating=3), origin), 200)
                self.assertEqual(post(dict(kind="symbolic", note="workflow"), origin), 200)
                with closing(http.client.HTTPConnection(app.host, timeout=3)) as client:
                    client.request("GET", "/quality")
                    lines = json.loads(client.getresponse().read())["symbolic"]
                    self.assertIn("owner 1/0/0", " ".join(lines))
                    self.assertIn("3★ × 1", " ".join(lines))
                    self.assertNotIn("4★", " ".join(lines))
            finally:
                app.shutdown()
                worker.join(1)
            log = (self.home / server.LOG).read_text().splitlines()
            self.assertEqual([json.loads(r)["rating"] for r in log], [4, 3, None])
            row = server.latest(self.home)[item["path"]]
            self.assertEqual((row["reviewer"], row["run_id"], row["rating"]), ("owner", "run", 3))
            self.assertTrue(row["timestamp"] and row["code_revision"])
            info = server.summary(self.home, "symbolic", True)["kinds"]["symbolic"]
            self.assertEqual(info["note"], "workflow")
            self.assertEqual(info["items"], [row])
            server.save(self.home, app.catalog, app.revision, dict(kind="symbolic", id=key))
            self.assertEqual(server.summary(self.home)["kinds"]["symbolic"]["reviewed"], 0)

    def lan_server(self):
        app = server.ReviewServer(self.home, host="0.0.0.0")
        worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
        worker.start()

        def stop():
            app.shutdown()
            worker.join(1)
            app.server_close()
        self.addCleanup(stop)
        app.refresh()
        return app

    @staticmethod
    def call(app, method, path, headers=None, body=None, host=None):
        with closing(http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=3)) as client:
            client.putrequest(method, path, skip_host=True)
            client.putheader("Host", host or f"127.0.0.1:{app.server_port}")
            for k, v in (headers or {}).items():
                client.putheader(k, v)
            if body is not None:
                client.putheader("Content-Length", str(len(body)))
            client.endheaders(body)
            response = client.getresponse()
            return response.status, response.read(), response

    def test_media_serves_byte_ranges_from_the_end(self):
        with server.ReviewServer(self.home) as app:
            app.refresh()
            audio = next(k for k, item in app.catalog.items.items() if item["type"] == "audio")
            worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
            worker.start()
            try:
                for request, expected in (("bytes=-2", (206, b"io", "bytes 3-4/5")),
                                          ("bytes=-99", (206, b"audio", "bytes 0-4/5")),
                                          ("bytes=5-", (416, b"", "bytes */5")),
                                          ("bytes=-0", (416, b"", "bytes */5"))):
                    with self.subTest(request=request):
                        status, content, response = self.call(app, "GET", f"/media/{audio}", {"Range": request})
                        self.assertEqual((status, content, response.getheader("Content-Range")), expected)
            finally:
                app.shutdown()
                worker.join(1)

    def test_media_accepts_the_legacy_root_alias_but_rejects_links_below_it(self):
        with tempfile.TemporaryDirectory() as folder:
            alias = Path(folder) / "previous-path"
            alias.symlink_to(self.home, target_is_directory=True)
            relative = (self.step / "mix.wav").relative_to(self.home)
            inner = self.step / "linked.wav"
            inner.symlink_to(self.step / "mix.wav")
            with server.ReviewServer(alias) as app:
                app.refresh()
                app.catalog.paths["catalog-alias"] = str(alias / relative)
                app.showcase = mock.Mock(files={
                    "shelf-alias": {"path": str(alias / relative), "type": "audio"},
                    "unsafe": {"path": str(alias / inner.relative_to(self.home)), "type": "audio"},
                })
                worker = threading.Thread(target=app.serve_forever, args=(.01,), daemon=True)
                worker.start()
                try:
                    for key in ("catalog-alias", "shelf-alias"):
                        self.assertEqual(self.call(app, "GET", f"/media/{key}")[:2], (200, b"audio"))
                    self.assertEqual(self.call(app, "GET", "/media/unsafe")[0], 404)
                finally:
                    app.shutdown()
                    worker.join(1)

    def test_lan_url_prefers_physical_private_interfaces(self):
        pairs = [("lo", "127.0.0.1"), ("tun0", "10.200.0.9"), ("enp15s0", "192.168.1.50"),
                 ("wlp3s0", "10.0.0.7"), ("virbr0", "192.168.122.1"), ("eth9", "169.254.3.3")]
        ranked = server.rank_addresses(pairs, lambda name: name.startswith(("en", "wl", "eth")))
        self.assertEqual(ranked, ["192.168.1.50", "10.0.0.7", "192.168.122.1", "10.200.0.9"])
        with mock.patch.object(server, "interface_addresses", return_value=pairs), \
                mock.patch.object(server, "physical", lambda name: name.startswith(("en", "wl", "eth"))):
            self.assertEqual(server.lan_addresses("0.0.0.0")[0], "192.168.1.50")
            self.assertEqual(server.lan_addresses("192.168.1.5"), ["192.168.1.5"])
        self.assertTrue(all(isinstance(a, str) for a in server.lan_addresses("0.0.0.0")))

    def test_lan_bind_needs_key_and_serves_only_indexed_media(self):
        import gallery
        self.assertEqual([gallery.bind_host(h) for h in ("localhost", "0.0.0.0", "192.168.1.5")],
                         ["127.0.0.1", "0.0.0.0", "192.168.1.5"])
        with self.assertRaises(argparse.ArgumentTypeError):
            gallery.bind_host("example.com")
        self.assertTrue(server.is_loopback("127.0.0.1") and not server.is_loopback("192.168.1.5"))
        app = self.lan_server()
        key = app.key
        key_file = self.home / server.KEY_FILE
        self.assertEqual(key_file.read_text().strip(), key)
        self.assertEqual(key_file.stat().st_mode & 0o077, 0)
        self.assertEqual(server.access_key(self.home), key)
        self.assertGreaterEqual(len(key), 32)
        key_file.chmod(0o755)  # a hand-made or older key file is tightened and kept
        self.assertEqual(server.access_key(self.home), key)
        self.assertEqual(key_file.stat().st_mode & 0o777, 0o600)
        banner = "\n".join(server.banner(app))
        self.assertNotIn(key, banner)
        self.assertIn(server.KEY_FILE, banner)
        self.assertNotIn("Warning", banner)
        with mock.patch.object(server, "key_file_exposed", return_value=True):
            self.assertIn("ignores file permissions", "\n".join(server.banner(app)))
        media = next(k for k, i in app.catalog.items.items() if i["type"] == "audio")
        # Only our own pages may run WebAssembly, never a served output.
        for path, own in (("/", True), ("/samples", True), (f"/media/{media}", False), ("/state", False)):
            _, _, response = self.call(app, "GET", path, {"Cookie": f"gallery_key={key}"})
            self.assertEqual("wasm-unsafe-eval" in response.getheader("Content-Security-Policy"), own, path)
        # No key, wrong key, and key-less cookie are all refused.
        for path, headers in ((f"/media/{media}", {}), ("/", {}), ("/?key=wrong", {}),
                              ("/", {"Cookie": "gallery_key=wrong"}), ("/state", {"Cookie": f"other={key}"})):
            status, body, _ = self.call(app, "GET", path, headers)
            self.assertEqual(status, 403, path)
            self.assertNotIn(key.encode(), body)
        # The key trades for an HttpOnly cookie and leaves the address bar.
        status, _, response = self.call(app, "GET", f"/?key={key}")
        self.assertEqual((status, response.getheader("Location")), (303, "/"))
        cookie = response.getheader("Set-Cookie")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Strict", cookie)
        auth = {"Cookie": cookie.split(";")[0]}
        self.assertEqual(self.call(app, "GET", "/", auth)[0], 200)
        self.assertEqual(self.call(app, "GET", f"/media/{media}", auth)[:2], (200, b"audio"))
        # Only indexed media is served: traversal and arbitrary files fail.
        secret = self.home / "secret.txt"
        secret.write_text("private")
        for path in ("/media/../../secret.txt", "/media/%2e%2e/%2e%2e/secret.txt", "/media/secret.txt",
                     f"/media/{secret}", "/%2e%2e/secret.txt", "/../secret.txt", "/thumb/..%2fsecret.txt",
                     "/three/../../../../etc/passwd", "/../../../../etc/passwd", "/app.js/../../secret.txt",
                     "/latest/../../secret.txt", f"/media/{media}/../../secret.txt"):
            status, body, _ = self.call(app, "GET", path, auth)
            self.assertNotIn(b"private", body, path)
            self.assertNotIn(b"root:", body, path)
            self.assertNotEqual(status, 200, path)

    def test_first_lan_start_keeps_the_key_published_by_another_start(self):
        key_file = self.home / server.KEY_FILE
        key_file.parent.mkdir(parents=True)
        winner, candidate = "a" * 43, "b" * 43

        def concurrent_start_enters():
            key_file.write_text(winner + "\n")
            return candidate

        with patch.object(server.secrets, "token_urlsafe", side_effect=lambda _: concurrent_start_enters()):
            self.assertEqual(server.access_key(self.home), winner)
        self.assertEqual(key_file.read_text(), winner + "\n")

    def test_lan_bind_checks_host_and_origin_on_posts(self):
        app = self.lan_server()
        auth = {"Cookie": f"gallery_key={app.key}"}
        key = next(iter(app.catalog.items))
        body = json.dumps(dict(kind="symbolic", id=key, rating=4)).encode()
        home = f"127.0.0.1:{app.server_port}"
        good = {**auth, "Content-Type": "application/json", "Origin": "http://" + home}
        self.assertEqual(self.call(app, "POST", "/feedback", good, body)[0], 200)
        self.assertEqual(self.call(app, "POST", "/refresh", good, b"{}")[0], 200)
        for headers, host in (({**good, "Origin": "http://evil.example"}, None),
                              ({**good, "Origin": "null"}, None),
                              ({k: v for k, v in good.items() if k != "Origin"}, None),
                              ({**good, "Content-Type": "text/plain"}, None),
                              ({k: v for k, v in good.items() if k != "Cookie"}, None),
                              ({**good, "Cookie": "gallery_key=wrong"}, None),
                              ({**good, "Origin": "http://evil.example:80"}, "evil.example:80"),
                              (good, f"evil.example:{app.server_port}"),
                              (good, "127.0.0.1:1")):
            status, _, _ = self.call(app, "POST", "/feedback", headers, body, host)
            self.assertEqual(status, 403, (headers, host))
        status, _, _ = self.call(app, "GET", "/state", auth, host=f"evil.example:{app.server_port}")
        self.assertEqual(status, 403)
        lines = (self.home / server.LOG).read_text().splitlines()
        self.assertEqual(len(lines), 1)
        # The same app accepts its LAN address on both checks.
        lan = f"192.168.1.20:{app.server_port}"
        status, _, _ = self.call(app, "POST", "/feedback", {**good, "Origin": "http://" + lan}, body, lan)
        self.assertEqual(status, 200)

    def test_label_page_is_blind_validated_and_saves_answers(self):
        folder = self.home / "output/tuning/t1"
        folder.mkdir(parents=True)
        (folder / "ref.png").write_bytes(b"refpng")
        (folder / "cand.png").write_bytes(b"candpng")
        (self.home / "secret.txt").write_text("private")
        (folder / "labels_claude.json").write_text(json.dumps({"labels": [{"verdict": "fail", "note": "agentnote"}]}))
        items = [dict(id="r01", ref="output/tuning/t1/ref.png", cand="output/tuning/t1/cand.png", caption="hero · run",
                      verdict="fail", note="agentnote"),
                 dict(id="r02", ref="secret.txt", cand="output/tuning/t1/cand.png", caption="outside")]
        (folder / "label_sample.json").write_text(json.dumps(dict(title="T", kinds=["hands", "hair"], items=items)))
        app = self.lan_server()
        auth = {"Cookie": f"gallery_key={app.key}"}
        self.assertEqual(self.call(app, "GET", "/label")[0], 403)
        status, body, _ = self.call(app, "GET", "/label", auth)
        self.assertEqual(status, 200)
        self.assertIn(b"label.js", body)
        status, body, _ = self.call(app, "GET", "/label/sets", auth)
        self.assertEqual(status, 200)
        self.assertNotIn(b"agentnote", body)
        self.assertNotIn(b"fail", body)
        self.assertNotIn(b"output/", body)
        sets = json.loads(body)["sets"]
        self.assertEqual([(s["name"], [i["id"] for i in s["items"]], s["answers"]) for s in sets],
                         [("t1", ["r01", "r02"], {})])
        self.assertEqual(self.call(app, "GET", "/label/media/t1/r01/cand", auth)[:2], (200, b"candpng"))
        self.assertEqual(self.call(app, "GET", "/label/media/t1/r01/ref", auth)[:2], (200, b"refpng"))
        for path in ("/label/media/t1/r02/ref", "/label/media/t1/r01/verdict", "/label/media/t1/r09/ref",
                     "/label/media/..%2f/r01/ref", "/label/media/t1/r01/../../../secret.txt"):
            status, body, _ = self.call(app, "GET", path, auth)
            self.assertNotEqual(status, 200, path)
            self.assertNotIn(b"private", body, path)
        origin = f"127.0.0.1:{app.server_port}"
        good = {**auth, "Content-Type": "application/json", "Origin": "http://" + origin}

        def post(data, headers=good):
            return self.call(app, "POST", "/label/answer", headers, json.dumps(data).encode())
        for bad in (dict(set="t1", id="r09", verdict="pass"), dict(set="t1", id="r01", verdict="maybe"),
                    dict(set="t1", id="r01", verdict="fail", kinds=["teeth"]),
                    dict(set="t1", id="r01", verdict="fail", kinds=["hands", "hands"]),
                    dict(set="../t1", id="r01", verdict="pass"), dict(set="t1", id="r01", verdict="pass", note=7)):
            self.assertEqual(post(bad)[0], 400, bad)
        self.assertEqual(post(dict(set="t1", id="r01", verdict="pass"), {**good, "Origin": "null"})[0], 403)
        status, body, _ = post(dict(set="t1", id="r01", verdict="fail", kinds=["hair"], note="fringe"))
        self.assertEqual((status, json.loads(body)), (200, dict(ok=True, answered=1, total=2)))
        self.assertEqual(json.loads(post(dict(set="t1", id="r02", verdict="pass", kinds=["hair"]))[1])["answered"], 2)
        saved = json.loads((folder / "labels_owner.json").read_text())
        self.assertEqual((saved["set"], saved["reviewer"]), ("t1", "owner"))
        self.assertEqual({k: (v["verdict"], v["kinds"], v["note"]) for k, v in saved["answers"].items()},
                         {"r01": ("fail", ["hair"], "fringe"), "r02": ("pass", [], "")})
        self.assertEqual(json.loads(post(dict(set="t1", id="r02", verdict=None))[1])["answered"], 1)
        answers = json.loads(self.call(app, "GET", "/label/sets", auth)[1])["sets"][0]["answers"]
        self.assertEqual(list(answers), ["r01"])
        # A sample that names another reviewer's file as its answers is refused, so those labels never reach the page.
        other = self.home / "output/tuning/t2"
        other.mkdir(parents=True)
        (other / "labels_claude.json").write_text(json.dumps({"set": "t2", "answers": {"r01": {"verdict": "fail", "note": "agentnote"}}}))
        (other / "label_sample.json").write_text(json.dumps(dict(title="T2", answers="labels_claude.json", items=items[:1])))
        body = self.call(app, "GET", "/label/sets", auth)[1]
        self.assertNotIn(b"agentnote", body)
        self.assertEqual([s["name"] for s in json.loads(body)["sets"]], ["t1"])
        self.assertEqual(post(dict(set="t2", id="r01", verdict="pass"))[0], 400)

    def test_loopback_default_needs_no_key(self):
        with server.ReviewServer(self.home) as app:
            self.assertEqual((app.lan, app.key), (False, None))
            self.assertFalse((self.home / server.KEY_FILE).exists())
            self.assertTrue(app.authorized(None))

    def test_multipage_flipbook_timing_and_new_run(self):
        previous = index.refresh(self.home, {})
        folder = self.home / "output/artpipe/next/flipbook"
        folder.mkdir(parents=True)
        pages = [{"image": "a.png", "size": [64, 32]}, {"image": "b.png", "size": [32, 32]}]
        for page in pages:
            (folder / page["image"]).touch()
        (folder / "flipbook.json").write_text(json.dumps({
            "image": "a.png", "pages": pages, "page_indices": [1, 0],
            "uvs": [[0, 0, 1, 1], [.5, 0, 1, 1]], "frame_size": [32, 32],
            "timeline": {"durations_ms": [100, 200]}}))
        chunks = index.refresh(self.home, previous, additions=True)
        self.assertTrue(previous.keys() <= chunks.keys())
        kinds, rows, paths = index.build(self.home, chunks)
        item = next(item for item in rows if item.get("animation"))
        frames = server.animation(self.home, item, paths)["frames"]
        self.assertEqual([f["ms"] for f in frames], [100, 200])
        self.assertEqual([f["x"] for f in frames], [0, 32])
        self.assertTrue(paths[frames[0]["src"]].endswith("b.png"))


class ReviewAnimationContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.folder = self.home / "render"
        self.folder.mkdir()
        self.paths = {}

    def image(self, name, size=(32, 24), *, register=True):
        from PIL import Image

        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(path)
        key = index.uid(path.relative_to(self.home).as_posix())
        if register:
            self.paths[key] = path.relative_to(self.home).as_posix()
        return path, key

    def record(self, path, value):
        (self.folder / path).write_text(json.dumps(value))

    def animation(self, leaf, **extras):
        from review_animation import animation

        path = (self.folder / leaf).relative_to(self.home).as_posix()
        return animation(self.home, {"path": path, **extras}, self.paths)

    def test_review_sequence_orders_frames_uses_metadata_and_falls_back_to_item_fps(self):
        first, first_key = self.image("frames/01.png", (8, 12))
        _, second_key = self.image("frames/02.png", (10, 10))
        (first.parent / "notes.txt").write_text("note")
        (first.parent / "03.png").symlink_to(first)
        self.record("frames.json", {"durations_ms": [37, 107]})
        self.assertEqual(self.animation("frames/01.png", sequence=True, fps=9), {
            "frame_w": 8, "frame_h": 12, "frames": [{"src": first_key, "ms": 37}, {"src": second_key, "ms": 107}],
        })
        (self.folder / "frames.json").unlink()
        for options, expected_ms in (({"fps": 20}, 50), ({}, 83)):
            with self.subTest(options=options):
                self.assertEqual([f["ms"] for f in self.animation("frames/01.png", sequence=True, **options)["frames"]],
                                 [expected_ms, expected_ms])
        self.paths.pop(second_key)
        with self.assertRaisesRegex(ValueError, "Sheet unavailable"):
            self.animation("frames/01.png", sequence=True)

    def test_review_flipbook_legacy_page_times_and_page_sources(self):
        _, key = self.image("legacy.png")
        _, second = self.image("input/page2.png")
        info = {"image": "legacy.png", "atlas_size": [32, 24], "frame_size": [12, 13],
                "uvs": [[0.125, 0.25, 0.5, 0.75], [0.5, 0, 1, 0.25]]}
        for overrides, ms in (({}, 1000 / 12), ({"fps": 25}, 40),
                              ({"fps": 25, "timeline": {"fps": 20, "durations_ms": [37]}}, 50)):
            with self.subTest(overrides=overrides):
                self.record("flipbook.json", dict(info, **overrides))
                first = 37 if overrides.get("timeline") else ms
                self.assertEqual(self.animation("flipbook.json"), {
                    "frame_w": 12, "frame_h": 13, "frames": [
                        {"src": key, "x": 4, "y": 6, "w": 12, "h": 12, "ox": 0, "oy": 0, "ms": first},
                        {"src": key, "x": 16, "y": 0, "w": 16, "h": 6, "ox": 0, "oy": 0, "ms": ms},
                    ],
                })
        self.record("flipbook.json", dict(
            info, pages=[{"image": "legacy.png", "size": [32, 24]}, {"image": "page2.png", "size": [32, 24]}],
            page_indices=[1, 0], source_offsets=[[3, 5], [-1, 2]], source_sizes=[[13, 23], [16, 19]],
            origin="bottom-left", timeline={"fps": 10, "durations_ms": [110]},
        ))
        self.assertEqual(self.animation("flipbook.json", inputs=["render/input/record.json"]), {
            "frame_w": 16, "frame_h": 23, "frames": [
                {"src": second, "x": 4, "y": 6, "w": 12, "h": 12, "ox": 3, "oy": 5, "ms": 110},
                {"src": key, "x": 16, "y": 18, "w": 16, "h": 6, "ox": -1, "oy": 2, "ms": 100},
            ],
        })

    def test_review_atlas_uses_page_references_and_existing_frame_durations(self):
        _, first = self.image("sheet0.png")
        _, second = self.image("sheet1.png")
        rows = [{"frame": {"w": 9, "h": 8}, "duration": 32},
                {"frame": {"x": 1, "y": 2, "w": 7, "h": 6}, "sourceSize": {"w": 14, "h": 13},
                 "sourceOffset": {"x": 3, "y": 4}, "rotated": True}]
        for meta, page1, expected in (
            ({"image": "sheet0.png"}, {}, [first, first]),
            ({"pages": [{"image": "sheet0.png"}, {"image": "sheet1.png"}], "fps": 20}, {"page": 1}, [first, second]),
        ):
            with self.subTest(meta=meta):
                self.record("atlas.json", {"meta": meta, "frames": [rows[0], dict(rows[1], **page1)], "loop": False})
                result = self.animation("sheet1.png")
                self.assertNotIn("atlas_path", result)
                self.assertEqual((result["sheet_w"], result["sheet_h"], result["frame_w"], result["frame_h"], result["loop"]),
                                 (32, 24, 14, 13, False))
                self.assertEqual(result["frames"], [
                    {"src": expected[0], "x": 0, "y": 0, "w": 9, "h": 8, "ox": 0, "oy": 0, "rot": False, "ms": 32},
                    {"src": expected[1], "x": 1, "y": 2, "w": 7, "h": 6, "ox": 3, "oy": 4, "rot": True,
                     "ms": 50 if "fps" in meta else 83},
                ])
        self.record("atlas.json", {"frames": rows})
        self.assertEqual([r["src"] for r in self.animation("sheet1.png")["frames"]], [second, second])

    def test_review_animexport_and_25d_use_frame_indices_and_max_source_extent(self):
        _, first = self.image("sheet.png")
        _, second = self.image("extra.png")
        self.record("atlas.json", {})
        doc = {"frames": [{"rect": [5, 2, 4, 9]}, {"page": 1, "rect": [2, 3, 6, 3],
                                                   "offset": [1, -2], "source_size": [16, 7], "rotated": True}],
               "clips": [{"keys": [{"frame": 1, "duration_ms": 31}]},
                         {"keys": [{"frame": 0, "duration_ms": 65}]}],
               "pages": [{"image": "sheet.png"}, {"image": "extra.png"}]}
        self.record("animexport.json", doc)
        self.assertEqual(self.animation("sheet.png"), {"frame_w": 16, "frame_h": 9, "frames": [
            {"src": second, "x": 2, "y": 3, "w": 6, "h": 3, "ox": 1, "oy": -2, "rot": True, "ms": 31},
            {"src": first, "x": 5, "y": 2, "w": 4, "h": 9, "ox": 0, "oy": 0, "rot": None, "ms": 65},
        ]})
        self.record("25d.json", {"frames": doc["frames"][:1], "clips": doc["clips"][1:]})
        self.assertEqual(self.animation("extra.png"), {"frame_w": 4, "frame_h": 9, "frames": [
            {"src": second, "x": 5, "y": 2, "w": 4, "h": 9, "ox": 0, "oy": 0, "rot": None, "ms": 65},
        ]})


    def test_review_empty_clip_metadata_has_zero_extent(self):
        self.image("sheet.png")
        self.record("animexport.json", {"clips": []})
        self.assertEqual(self.animation("sheet.png"), {"frame_w": 0, "frame_h": 0, "frames": []})


class ReviewInventoryContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name).resolve()

    def write(self, path, text="fixture"):
        path = self.home / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def load_build(self, partial=False):
        return index.build(self.home, index.inventory(self.home, {}), partial=partial)

    def test_metadata_prefers_job_fields_and_tracks_review_evidence(self):
        path = self.write("output/artpipe/run/manifest.json", json.dumps({
            "id": "run-id",
            "job": {"name": "battery", "description": "A case", "steps": [
                {"id": "movie", "kind": "flipbook", "seed": 18, "fps": 12, "prompt": "light", "text": "words"},
                {"id": "rendered", "kind": "terrain"},
                {"kind": "ignored"},
            ]},
            "steps": [
                {"id": "movie", "kind": "video", "source": "sheet.png", "seed": 20,
                 "inputs": {"frame": {"path": "frame.png", "sha256": "signature"},
                            "mask": {"path": "mask.png"}, "ignore": "not a path record"}, "defects": "alias"},
                {"id": "rendered", "result": {"path": "primary.png"},
                 "inputs": {"source": {"path": "unlisted.png"}}},
                {"id": "missing-kind"}, {"kind": "terrain"},
            ],
        }))
        meta = index.read_metadata(path)
        self.assertEqual((meta["run"], meta["case"], meta["battery"]), ("run-id", "A case", True))
        self.assertEqual(meta["steps"]["movie"], {
            "kind": "flipbook", "seed": 18, "primary": "sheet.png", "inputs": ["frame.png", "mask.png"],
            "variant": index.uid(json.dumps(["signature", None, "light", "words"])),
            "fps": 12, "defects": "alias", "human": False,
        })
        self.assertEqual(meta["steps"]["rendered"], {
            "kind": "terrain", "seed": None, "primary": "primary.png", "inputs": [], "variant": "run-id",
            "fps": None, "defects": "", "human": False,
        })
        self.assertEqual(set(meta["steps"]), {"movie", "rendered"})

        path = self.write("output/review/folder/review.json", json.dumps({
            "manifest": "output/artpipe/original/manifest.json", "case": "review label", "assets": [
                {"id": "checked", "seed": 7, "reviewed": True, "reviewer": "owner",
                 "provenance": {"kind": "paint"}, "defects": "cropped", "source": "asset.png"},
                {"id": "terrain", "kind": "terrain", "human_reviewed": False},
            ],
        }))
        self.assertEqual(index.read_metadata(path), {
            "run": "original", "case": "review label", "battery": False,
            "steps": {
                "checked": {"kind": "paint", "seed": 7, "primary": "asset.png", "inputs": [],
                            "variant": "original", "fps": None, "defects": "cropped", "human": True},
                "terrain": {"kind": "terrain", "seed": None, "primary": None, "inputs": [],
                            "variant": "original", "fps": None, "defects": "", "human": False},
            },
        })

    def test_inventory_filters_noise_reuses_records_and_writes_atomic_cache(self):
        self.write("output/artpipe/old/step/good.WAV")
        self.write("output/artpipe/old/step/score.midi")
        self.write("output/artpipe/old/step/step.api.json")
        self.write("output/artpipe/old/step/unknown.bin")
        self.write("output/artpipe/old/step/.hidden.txt")
        self.write("output/artpipe/old/cache/invisible.png")
        self.write("output/artpipe/old/thumbs/invisible.png")
        self.write("output/artpipe/old/scratch/invisible.png")
        self.write("output/artpipe/old/tmp/invisible.png")
        self.write("output/review/checked/review.json", json.dumps({"assets": []}))
        self.write("output/validation/check/report.json")
        chunks = index.refresh(self.home, {})
        key = "output/artpipe/old/step"
        self.assertEqual(set(chunks), {key, "output/review/checked", "output/validation/check"})
        self.assertEqual(chunks[key], {"files": ["good.WAV", "score.midi"], "stamp": None, "meta": {}})
        cache = self.home / "data/artpipe/cache/review"
        self.assertEqual([p.name for p in cache.iterdir()], ["inventory.json"])
        self.assertEqual(json.loads((cache / "inventory.json").read_text()), chunks)
        self.assertIs(index.inventory(self.home, chunks)[key], chunks[key])
        self.write(f"{key}/new.png")
        self.write("output/artpipe/new/step/preview.png")
        self.assertEqual(index.inventory(self.home, chunks, additions=True)[key]["files"], ["good.WAV", "score.midi"])
        self.assertEqual(index.inventory(self.home, chunks)[key]["files"], ["good.WAV", "new.png", "score.midi"])

    def test_inventory_publishes_progress_at_documented_record_counts(self):
        for number in range(260):
            self.write(f"output/review/record-{number:03d}/asset.png")
        sizes = []
        self.assertEqual(len(index.inventory(self.home, {}, lambda rows: sizes.append(len(rows)))), 260)
        self.assertEqual(sizes, [24, 256])
        self.assertEqual(len(index.inventory(self.home, {})), 260)

    def test_partial_index_uses_sources_and_precise_validation_slice_filter(self):
        for path in (
            "output/validation/case/route.json", "output/validation/case/doctor.json",
            "output/validation/case/gpu.csv", "output/validation/case/plan.json",
            "output/validation/cli/run/some.png", "output/validation/case/passed.txt",
            "output/validation/check.first.png", "output/validation/e2e-slice/detail.txt",
            "output/artpipe/recovered/step/visible.png", "output/artpipe/ignored/step/visible.png",
        ):
            self.write(path)
        self.write("output/validation/e2e-slice/target.recover", "output/artpipe/recovered/manifest.json")
        self.write("output/validation/e2e-slice/invalid.txt", "output/artpipe/ignored/manifest.json")
        self.assertEqual(index.slice_runs(self.home), {"recovered"})
        with mock.patch.object(Path, "read_text", autospec=True, wraps=Path.read_text) as read:
            read.return_value = "output/artpipe/recovered/manifest.json"
            self.assertEqual(index.slice_runs(self.home), {"recovered"})
        read.assert_called_once_with(self.home / "output/validation/e2e-slice/target.recover", errors="replace")
        _, items, paths = self.load_build()
        mapped = {item["path"]: (item["run"], item["source"]) for item in items}
        self.assertEqual(mapped, {
            "output/validation/case/passed.txt": ("case", "Validation"),
            "output/validation/check.first.png": ("check", "Validation"),
            "output/validation/e2e-slice/detail.txt": ("e2e-slice", "E2E"),
            "output/validation/e2e-slice/invalid.txt": ("e2e-slice", "E2E"),
            "output/artpipe/recovered/step/visible.png": ("recovered", "E2E"),
            "output/artpipe/ignored/step/visible.png": ("ignored", "Run"),
        })
        self.assertIn("output/validation/case/plan.json", paths.values())
        _, partial, _ = self.load_build(partial=True)
        self.assertEqual({i["path"]: i["source"] for i in partial}["output/artpipe/recovered/step/visible.png"], "Run")

    def test_catalog_prefers_original_when_review_kind_matches_and_labels_other_evidence(self):
        run = "output/artpipe/original"
        self.write(f"{run}/manifest.json", json.dumps({
            "id": "original", "job": {"name": "battery", "steps": [{"id": "view", "kind": "icon", "seed": 18}]},
            "steps": [{"id": "view", "result": {"path": "primary.png"}}],
        }))
        self.write(f"{run}/view/primary.png")
        review = "output/review/curated"
        self.write(f"{review}/review.json", json.dumps({"manifest": f"{run}/manifest.json", "assets": [
            {"id": "view", "provenance": {"kind": "icon"}, "source": "primary.png",
             "reviewed": True, "reviewer": "owner", "defects": "trim edge"},
            {"id": "check", "kind": "glbcheck", "source": "audit.png", "reviewed": False},
        ]}))
        self.write(f"{review}/view/primary.png")
        self.write(f"{review}/view/another.png")
        self.write(f"{review}/check/audit.png")
        cases = "output/battery"
        self.write(f"{cases}/rated/render/hero.png")
        self.write(f"{cases}/rated/render/other.txt")
        self.write(f"{cases}/ratings.csv",
                   "kind,run,mean,source,case,note\nfontatlas,rated,4.128,"
                   "output/battery/rated/render/hero.png,Letter test,Correct leading\n")
        self.write("output/artpipe/mystery/terrainfix/output.png")
        self.write("output/artpipe/mystery/sprites/output.png")
        kinds, items, _ = self.load_build()
        mapped = {i["path"]: i for i in items}
        self.assertNotIn(f"{review}/view/primary.png", mapped)
        original = mapped[f"{run}/view/primary.png"]
        self.assertEqual({k: original[k] for k in ("section", "kind", "title", "source", "context", "human", "seed")}, {
            "section": "icon", "kind": "image", "title": "battery", "source": "Battery",
            "context": "trim edge", "human": True, "seed": 18,
        })
        self.assertEqual(mapped[f"{review}/view/another.png"]["source"], "Review")
        self.assertEqual(mapped[f"{review}/check/audit.png"]["human"], False)
        rated = mapped[f"{cases}/rated/render/hero.png"]
        self.assertEqual((rated["title"], rated["kind"], rated["context"], rated["primary"]),
                         ("Letter test", "fontatlas", "Correct leading", True))
        self.assertEqual(mapped[f"{cases}/rated/render/other.txt"]["kind"], "fontatlas")
        self.assertEqual(mapped["output/artpipe/mystery/terrainfix/output.png"]["kind"], "terrain")
        self.assertEqual(mapped["output/artpipe/mystery/sprites/output.png"]["kind"], "cutout")
        self.assertEqual(kinds["fontatlas"], {"area": "UI", "score": 4.13, "value": None})

    def test_area_aliases_and_merged_values_use_catalog_coverage_and_rounding(self):
        categories = {
            "terrain": "3D", "atlasmips": "Animation", "scenewipe": "VFX", "fontatlas": "UI",
            "subtitles": "Writing", "presskit": "Delivery", "evidence": "Delivery", "autotile": "2D",
            "vfx3d": "VFX", "sfx_moss": "Audio", "portrait": "2D", "icon": "UI",
        }
        for kind in categories:
            self.write(f"output/artpipe/{kind}/result.png")
        self.write("data/artpipe/tmp/purpose-audit.md", "".join(
            f"<td>{kind}</td><td>asset</td><td>{value}</td>" for kind, value in (
                ("icon", "low"), ("portrait", "medium"), ("image", "high"),
                ("sfx", "medium"), ("music", "low"),
            )))
        self.write("output/artpipe/sfx/sound.wav")
        self.write("output/artpipe/music/sound.wav")
        self.write("output/battery/ratings.csv", "kind,run,mean,source\n"
                   "portrait,a,4.271,test/a.png\nicon,b,3.115,test/b.png\nimage,c,2.012,test/c.png\n")
        kinds, _, _ = self.load_build()
        for kind, area in categories.items():
            if kind not in ("portrait", "icon", "sfx_moss"):
                self.assertEqual(kinds[kind]["area"], area, kind)
        self.assertEqual(index.AREA["sfx_moss"], "Audio")
        self.assertEqual(kinds["image"], {
            "area": "2D", "value": "high", "score": 3.13, "title": "Images from text or references",
            "sections": [{"kind": "portrait", "title": "portrait"}, {"kind": "icon", "title": "icon"}],
        })
        self.assertEqual(kinds["audio"]["value"], "medium")

    def test_animation_formats_sequences_and_preview_priority(self):
        media = {
            "flip": ["flipbook.json"], "atlas": ["atlas.png", "atlas.json", "atlas-00.png"],
            "sprite": ["pixels.png", "25d.json"], "sheet": ["sheet.png", "animexport.json"],
            "solo": ["frames/only.png", "frames/notes.txt"],
            "sequence": ["frames/001.png", "frames/002.png", "frames/notes.txt"],
            "audio": ["assets.blend", "preview.wav"], "model": ["asset.glb", "readme.txt"],
            "text": ["a.ora", "z.txt"],
        }
        run = "output/artpipe/20261219T180000Z"
        steps = [{"id": name, "kind": "flipbook" if name == "flip" else name, "fps": 12} for name in media]
        self.write(f"{run}/manifest.json", json.dumps({
            "id": "20261219T180000Z", "job": {"steps": steps},
            "steps": [
                {"id": name, "inputs": {"frame": {"path": "source.png"}},
                 "source": {"audio": "assets.blend", "model": "readme.txt"}.get(name),
                 "reviewed": True, "reviewer": "owner"}
                for name in media
            ],
        }))
        for name, files in media.items():
            for file in files:
                self.write(f"{run}/{name}/{file}")
        _, items, _ = self.load_build()
        rows = {i["path"].removeprefix(run + "/"): i for i in items}
        self.assertNotIn("sequence/frames/002.png", rows)
        self.assertFalse(rows["solo/frames/only.png"]["human"])
        self.assertNotIn("animation", rows["solo/frames/only.png"])
        self.assertIn("sequence/frames/notes.txt", rows)
        self.assertEqual(rows["sequence/frames/001.png"]["sequence"], 2)
        for name in ("flip/flipbook.json", "atlas/atlas.png", "atlas/atlas.json", "sprite/pixels.png",
                     "sheet/sheet.png", "sequence/frames/001.png"):
            with self.subTest(name=name):
                self.assertEqual((rows[name]["animation"], rows[name]["fps"]), (True, 12))
        self.assertEqual(rows["flip/flipbook.json"]["inputs"], ["source.png"])
        featured = {path for path, row in rows.items() if row.get("featured")}
        self.assertEqual(featured, {
            "flip/flipbook.json", "atlas/atlas.json", "sprite/pixels.png", "sheet/sheet.png",
            "solo/frames/only.png", "sequence/frames/001.png", "audio/preview.wav", "model/asset.glb", "text/z.txt",
        })

    def test_battery_and_slice_keep_every_useful_preview(self):
        for source in ("battery", "validation"):
            for n in range(5):
                directory = "e2e-slice/" if source == "validation" else ""
                self.write(f"output/{source}/{directory}case{n}/terrain/preview.png")
        _, items, _ = self.load_build()
        self.assertEqual(sum(i.get("featured", False) for i in items if i["source"] == "Battery"), 5)
        self.assertEqual(sum(i.get("featured", False) for i in items if i["source"] == "E2E"), 5)
