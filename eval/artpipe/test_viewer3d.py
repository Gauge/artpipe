from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from paths import cli_command
from viewer3d_sample import content, marker


class Viewer3DTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.home = Path(scratch.name)
        self.env = {**os.environ, "ARTPIPE_HOME": str(self.home), "ARTPIPE_PYTHON": sys.executable,
                    "ARTPIPE_CALLER_CWD": str(self.home)}
        self.addCleanup(self.cli, "view3d", "--stop")

    def cli(self, *args, success=True):
        response = subprocess.run(cli_command(*args), cwd=self.home, env=self.env,
                                  capture_output=True, text=True, encoding="utf-8", timeout=15)
        self.assertEqual(response.returncode, 0 if success else 1, response.stderr or response.stdout)
        return json.loads(response.stdout)

    def get(self, url, route="", headers=None, method="GET"):
        address = urlsplit(url)
        with closing(http.client.HTTPConnection(address.hostname, address.port, timeout=5)) as client:
            client.request(method, address.path + route, headers=headers or {})
            response = client.getresponse()
            return response.status, dict(response.getheaders()), response.read()

    def test_cli_link_reuse_stop_and_origin_checks(self):
        first = self.cli("view3d", "--sample")
        second = self.cli("view3d", "--sample")
        self.assertTrue(first["ok"])
        self.assertTrue(first["say"])
        self.assertFalse(first["reused"])
        self.assertTrue(second["reused"])
        url = first["url"]
        self.assertEqual(urlsplit(url).hostname, "127.0.0.1")
        self.assertEqual(url, second["url"])
        status, headers, body = self.get(url)
        self.assertEqual(status, 200)
        self.assertIn(b"3D Viewer", body)
        self.assertEqual(headers["Cross-Origin-Resource-Policy"], "same-origin")
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertEqual(self.get(url, "/0")[2], marker())
        self.assertEqual(self.get(url, "/1")[0], 404)
        self.assertEqual(self.get(url, "/%2e%2e/manifest.json")[0], 404)
        self.assertEqual(self.get(url, "/0", {"Origin": "https://example.test"})[0], 403)
        self.assertEqual(self.get(url, "/0", {"Origin": "null"})[0], 403)
        self.assertEqual(self.get(url, "/0", {"Host": "example.test"})[0], 403)
        self.assertEqual(self.get(url, "/0", {"Sec-Fetch-Site": "same-site"})[0], 403)
        self.assertEqual(self.get(url, "/0", {"Origin": "https://example.test"}, "OPTIONS")[0], 403)
        foreign = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}
        self.assertEqual(self.get(url, headers=foreign)[0], 200)
        self.assertEqual(self.get(url, "/0", headers=foreign)[0], 403)
        self.assertEqual(self.get(url, headers={**foreign, "Sec-Fetch-Dest": "iframe"})[0], 403)
        self.assertTrue(self.cli("view3d", "--stop")["stopped"])
        with self.assertRaises(OSError):
            self.get(url)
        self.assertFalse(self.cli("view3d", "--stop")["stopped"])

    def test_restart_retains_links_and_reports_a_replacement_when_port_is_busy(self):
        (self.home / "kept.glb").write_bytes(marker())
        first = self.cli("view3d", "kept.glb")["url"]
        self.assertTrue(self.cli("view3d", "--stop")["stopped"])
        restarted = self.cli("view3d", "--sample")
        self.assertEqual(urlsplit(restarted["url"]).port, urlsplit(first).port)
        self.assertEqual(self.get(first, "/0")[2], marker())
        self.assertEqual(self.cli("view3d", "kept.glb")["url"], first)
        self.assertTrue(self.cli("view3d", "--stop")["stopped"])

        with closing(socket.socket()) as blocker:
            if os.name != "nt":
                blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            blocker.bind(("127.0.0.1", urlsplit(first).port))
            blocker.listen(1)
            fallback = self.cli("view3d", "kept.glb")
            url = fallback["url"]
            self.assertEqual(fallback["previous_url"], first)
            self.assertIn(first, fallback["say"])
            self.assertIn(url, fallback["say"])
            self.assertNotEqual(urlsplit(url).port, urlsplit(first).port)
            self.assertEqual(urlsplit(url).path, urlsplit(first).path)
            self.assertEqual(self.get(url, "/0")[2], marker())
            self.assertEqual(self.get(url, "/0", {"Host": "example.test"})[0], 403)
            self.assertEqual(self.get(url, "/0", {"Origin": "https://example.test"})[0], 403)
            self.assertEqual(self.get(url, "/1")[0], 404)
            self.assertNotIn("previous_url", self.cli("view3d", "kept.glb"))
        self.assertTrue(self.cli("view3d", "--stop")["stopped"])
        self.assertEqual(self.cli("view3d", "kept.glb")["url"], url)

    def test_only_selected_models_and_pictures_are_served(self):
        contents = {
            "one.glb": marker(),
            "two.obj": b"o Triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n",
            "three.stl": b"solid Test\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid Test\n",
            "four.ply": b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
            "broken.glb": b"Not binary glTF",
        }
        for name, data in contents.items():
            (self.home / name).write_bytes(data)
        preview = self.home / "draft.png"
        preview.write_bytes(b"Selected picture bytes")
        (self.home / "unselected.png").write_bytes(b"Unselected picture bytes")
        result = self.cli("view3d", *contents, "--reference", preview.name)
        url = result["url"]
        selection = json.loads(self.get(url, "/selection")[2])
        self.assertEqual([(row["name"], row["format"]) for row in selection["models"]],
                         [(name, name.rsplit(".", 1)[1]) for name in contents])
        for index, (name, data) in enumerate(contents.items()):
            self.assertEqual(self.get(url, f"/{index}")[2], data)
            self.assertEqual((self.home / name).read_bytes(), data)
        self.assertEqual(self.get(url, "/5")[2], preview.read_bytes())
        self.assertEqual(self.get(url, "/6")[0], 404)
        self.assertEqual(self.get(url, "/unselected.png")[0], 404)
        self.assertNotIn(str(self.home), json.dumps(selection))
        replacement = self.home / "replacement.obj"
        replacement.write_text("Other file", encoding="utf-8")
        replacement.replace(self.home / "two.obj")
        self.assertEqual(self.get(url, "/1")[0], 404)
        self.assertFalse(self.cli("view3d", "missing.glb", success=False)["ok"])

    def test_local_loaders_parse_models_and_reject_broken_glb(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("Optional JavaScript loader test needs Node.js")
        capability = subprocess.run([node, "-e", "process.exit(typeof require('node:module').registerHooks === 'function' ? 0 : 1)"],
                                    capture_output=True, timeout=10)
        if capability.returncode:
            self.skipTest("Optional JavaScript loader test needs Node.js with registerHooks")
        check = subprocess.run([node, "--experimental-default-type=module", str(Path(__file__).with_name("viewer3d_loaders.mjs"))],
                               cwd=ROOT, capture_output=True, text=True, timeout=20)
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_finished_run_advertises_the_viewer_and_carries_input_picture(self):
        base = self.home / "output/artpipe/take/asset"
        base.mkdir(parents=True)
        (base / "model.glb").write_bytes(marker())
        source = base.parent / "source.png"
        source.write_bytes(b"Recorded picture bytes")
        manifest = "output/artpipe/take/manifest.json"
        result = {"path": "output/artpipe/take/asset/model.glb",
                  "health": {"media": "mesh", "elapsed_ms": 1, "metrics": {"open_edges": 4}}}
        row = {"id": "asset", "state": "ok", "result": result, "graphs": [],
               "inputs": {"source.png": {"path": source.relative_to(self.home).as_posix()}},
               "outputs": {"primary": {"path": "model.glb", "type": "glb"}}}
        doc = {"id": "take", "manifest": manifest, "state": "ok", "steps": [row],
               "job": {"steps": [{"id": "asset", "kind": "meshimport"}]}}
        (self.home / manifest).write_text(json.dumps(doc), encoding="utf-8")
        next_command = self.cli("next", "take/asset")["next"]
        self.assertEqual(next_command, "./art view3d take/asset")
        status = self.cli("status", "take")
        self.assertEqual(status["next"], next_command)
        self.assertIn("asset", status["results"])
        url = self.cli(*shlex.split(next_command)[1:])["url"]
        selection = json.loads(self.get(url, "/selection")[2])
        self.assertEqual(selection["models"][0]["openEdges"], 4)
        self.assertEqual(selection["references"][0]["name"], "source.png")
        self.assertEqual(self.get(url, "/1")[2], source.read_bytes())

    def saved_model_run(self, base, primary, companions=(), inputs=()):
        def relative(path):
            return path.relative_to(self.home).as_posix()

        row = {
            "id": base.name, "state": "ok", "graphs": [],
            "result": {"path": relative(base / primary),
                       "health": {"media": "mesh", "elapsed_ms": 1, "metrics": {"open_edges": 4}}},
            "outputs": {"primary": {"path": primary, "type": "glb"}},
            "files": dict.fromkeys(companions, {}),
            "inputs": {path.name: {"path": relative(path)} for path in inputs},
        }
        run = base.parent.name
        manifest = base.parent / "manifest.json"
        doc = {"id": run, "manifest": relative(manifest), "state": "ok", "steps": [row],
               "job": {"steps": [{"id": base.name, "kind": "meshimport"}]}}
        manifest.write_text(json.dumps(doc), encoding="utf-8")
        step = f"{run}/{base.name}"
        command = self.cli("status", run)["next"]
        self.assertEqual(command, f"./art view3d {step}")
        self.assertEqual(self.cli("next", step)["next"], command)
        return shlex.split(command)[1:]

    def test_run_edge_evidence_belongs_to_the_exact_recorded_model(self):
        base = self.home / "output/artpipe/same-names/asset"
        primary = "approved/model.glb"
        alternate = "alternative/model.glb"
        (base / primary).parent.mkdir(parents=True)
        (base / alternate).parent.mkdir()
        (base / primary).write_bytes(marker())
        (base / alternate).write_bytes(content("block"))
        (base / "model.glb").write_bytes(content("metal"))
        command = self.saved_model_run(base, "approved/./model.glb", (alternate, "model.glb"))
        url = self.cli(*command)["url"]
        models = json.loads(self.get(url, "/selection")[2])["models"]
        self.assertEqual([model.get("openEdges") for model in models], [4, None, None])
        self.assertEqual([self.get(url, f"/{model['src']}")[2] for model in models],
                         [marker(), content("block"), content("metal")])
        self.assertEqual(self.cli(*command, str(base / primary))["url"], url)

    def test_run_reads_both_registered_reference_sheet_names(self):
        base = self.home / "output/artpipe/registered/asset"
        base.mkdir(parents=True)
        (base / "model.glb").write_bytes(marker())
        sheets = base.parent / "reference"
        (sheets / "photos").mkdir(parents=True)
        for name in ("front.png", "legacy.png"):
            (sheets / "photos" / name).write_bytes(content("drawing"))
        (sheets.parent / "outside.png").write_bytes(content("drawing"))
        camera = {"yaw": 32, "pitch": 12, "roll": 0, "scale": 180, "at": [0, 0, 0],
                  "pixel": [160, 120], "size": [320, 240], "distance": 4}
        calibrated, views = sheets / "cameras.json", sheets / "views.json"
        calibrated.write_text(json.dumps({"views": [
            {**camera, "name": "Registered front", "image": "photos/front.png"},
            {**camera, "name": "Outside the sheet", "image": "../outside.png"},
        ]}), encoding="utf-8")
        views.write_text(json.dumps({"views": [
            {**camera, "name": "Legacy view", "image": "photos/legacy.png"},
        ]}), encoding="utf-8")
        command = self.saved_model_run(base, "model.glb", inputs=(calibrated, views))
        url = self.cli(*command)["url"]
        selection = json.loads(self.get(url, "/selection")[2])
        references = {row["name"]: row for row in selection["references"]}
        self.assertEqual(set(references), {"Registered front", "Legacy view"})
        for row in references.values():
            self.assertEqual(row["camera"]["size"], [320, 240])
            self.assertEqual(row["camera"]["yaw"], 32)
            self.assertEqual(self.get(url, f"/{row['src']}")[2], content("drawing"))
        self.assertEqual(self.get(url, "/3")[0], 404)

    def test_run_opens_surviving_models_and_names_missing_entries(self):
        base = self.home / "output/artpipe/missing-companion/asset"
        base.mkdir(parents=True)
        primary = base / "model.glb"
        primary.write_bytes(marker())
        leaf = "alternative/model.glb"
        command = self.saved_model_run(base, primary.name, (leaf,))
        response = self.cli(*command)
        url = response["url"]
        self.assertEqual(response["missing"], [f"missing-companion/asset/{leaf}"])
        self.assertIn("1 unavailable", response["say"])
        models = json.loads(self.get(url, "/selection")[2])["models"]
        self.assertEqual([model["openEdges"] for model in models], [4])
        self.assertEqual(self.get(url, "/0")[2], marker())
        self.assertEqual(self.get(url, "/1")[0], 404)

        primary.unlink()
        alternative = base / leaf
        alternative.parent.mkdir()
        alternative.write_bytes(content("block"))
        response = self.cli(*command)
        self.assertEqual(response["missing"], [f"missing-companion/asset/{primary.name}"])
        url = response["url"]
        self.assertEqual(self.get(url, "/0")[2], content("block"))
        self.assertNotIn("openEdges", json.loads(self.get(url, "/selection")[2])["models"][0])

        alternative.unlink()
        if os.name != "nt":
            outside = self.home / "unselected.glb"
            outside.write_bytes(content("metal"))
            alternative.symlink_to(outside)
        response = self.cli(*command, success=False)
        self.assertIn("No recorded 3D models are available", response["error"])
        self.assertEqual(response["missing"], [f"missing-companion/asset/{name}" for name in (primary.name, leaf)])
        self.assertNotIn("url", response)
