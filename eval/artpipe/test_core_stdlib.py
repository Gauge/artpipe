"""Exercise the real CLI parser and JSON writer without site-packages or a renderer."""

import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

from picture_choice import KLEIN


ROOT = Path(__file__).resolve().parents[2]
CLI = """
import contextlib
import io
import json
import sys
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site
sys.path.insert(0, "tools/artpipe")
import contract, main, steer, visual, sound, spatial, sprites, qvoice
assert not {"numpy", "PIL", "torch", "soundfile"} & sys.modules.keys()

def forbidden(*args, **kwargs):
    raise AssertionError("unexpected server, render or manifest access")

main.api = main.execute = main.write = forbidden
root = main.ROOT
for line in sys.stdin:
    project, args = json.loads(line)
    sys.argv = ["art.py", *args]
    main.ROOT = main.profiles.ROOT = main.profiles.runtime_home = Path(project) if project else root
    main.OUT = main.ROOT / "output/artpipe"
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main.cli()
    print(json.dumps([status, out.getvalue(), err.getvalue()]), flush=True)
"""


class StdlibTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the isolated interpreter and real parser. No site-packages, even when
        # the parent process already has the image and audio libraries in memory.
        cls.proc = subprocess.Popen([sys.executable, "-B", "-I", "-S", "-c", CLI],
                                    cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
        cls.addClassCleanup(cls.close_cli)

    @classmethod
    def close_cli(cls):
        cls.proc.stdin.close()
        try:
            cls.proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait()
        cls.proc.stdout.close()

    def setUp(self):
        tmp = ROOT / "data/artpipe/tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        project = tempfile.TemporaryDirectory(dir=tmp)
        self.addCleanup(project.cleanup)
        self.project = Path(project.name)

    def cli(self, *args, scratch=False, ok=True):
        self.proc.stdin.write(json.dumps([str(self.project) if scratch else "", args]) + "\n")
        self.proc.stdin.flush()
        # A cold checkout can spend a minute reading recipes. Leave timing
        # decisions to the suite budget and only guard against a hung child.
        watchdog = threading.Timer(300, self.proc.kill)
        watchdog.start()
        try:
            response = self.proc.stdout.readline()
        finally:
            watchdog.cancel()
        if not response.startswith("["):
            self.proc.kill()
            self.fail(response + self.proc.stdout.read())
        status, stdout, stderr = json.loads(response)
        self.assertEqual(status, 0 if ok else 1, stderr + stdout)
        self.assertEqual(stderr, "")
        result = json.loads(stdout)
        self.assertEqual(result["ok"], ok, result)
        self.assertEqual(stdout, json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n")
        return result

    def test_route_and_brief_without_site_packages(self):
        route = self.cli("route", "fx", "--full")
        self.assertEqual(route["steps"], ["particles", "flipbook"])
        result = self.cli("plan", '{"goal":"fx","preset":"burst","seed":17}', "--brief")
        self.assertEqual({k: result[k] for k in ("ok", "steps", "needs", "bundle")},
                         {"ok": True, "steps": 2, "needs": ["cpu"], "bundle": {
            "asset": ["atlas.png", "atlas.json"], "asset_flipbook": ["flipbook.json", "atlas.png"]}})
        self.assertEqual(result["bundle"], route["bundle"])

    def test_voxstack_cli_describe_and_plan_without_site_packages(self):
        self.assertIn("voxstack", self.cli("describe", "voxstack")["step_fields"])
        result = self.cli("plan", "workflows/artpipe/voxstack.json", "--brief")
        self.assertEqual({k: result[k] for k in ("ok", "steps", "needs", "bundle")},
                         {"ok": True, "steps": 2, "needs": ["blender"], "bundle": {
                             "prop": ["prop.glb"], "stack": ["strip.png", "stack.json", "model.vox"]}})

    def test_catalogs_and_core_check(self):
        self.assertIn("wave", self.cli("route", "pose", "--full")["poses"])
        self.assertIn("normalmap", self.cli("describe", "--all")["step_fields"])
        self.assertIn("visual", self.cli("list")["kinds"])
        catalog = self.cli("models")
        self.assertIn("sdxl", catalog["base"])
        self.assertIn("vram_mib", catalog["cost_columns"])
        klein = catalog["variants"]["klein"]
        self.assertEqual(klein["weights_mib"], 9574)
        self.assertIn("novram", [row[0] for row in klein["costs"]])
        options = self.cli("describe", "edit", "--full")
        self.assertNotIn("encoder_cpu", options["variants"]["klein-q4-encoder"]["offload"])
        self.assertEqual(options["variants"]["klein-q4"]["weight_dtype"], [])
        brief = self.cli("plan", '{"goal":"prop","prompt":"A cup","variant":"klein-q4","offload":"encoder_cpu","steps":12,"sampler":"euler","scheduler":"simple","size":[1024,1024]}',
                         "--brief", scratch=True)
        self.assertEqual(brief["costs"][0]["method"], "encoder_cpu")
        self.assertFalse(brief["costs"][0]["installed"])
        check = self.cli("check", "--core")
        self.assertGreater(check["jobs"], 0)
        self.assertGreater(check["templates"], 0)
        self.assertEqual(check["errors"], {})

    def test_portable_audit_is_read_only(self):
        result = self.cli("portable", "--audit", "--limit", "3", scratch=True)
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["changed"], 0)
        self.assertEqual(list(self.project.iterdir()), [])

    def test_save_and_derive_preserve_source(self):
        args = ("plan", json.dumps({"goal": "prop", "prompt": "A cup", "seed": 17, "finish": False, **KLEIN}), "--brief", "--save", "cup")
        result = self.cli(*args, scratch=True)
        self.assertEqual(result["job"], "data/artpipe/jobs/cup.json")
        source = self.project / result["job"]
        original = source.read_bytes()
        again = self.cli(*args, scratch=True)       # a taken name gets the next free one, the first job stays
        self.assertEqual((again["job"], again["saved_as"]), ("data/artpipe/jobs/cup-2.json", "cup-2"))
        self.assertEqual(source.read_bytes(), original)
        derived = self.cli("derive", result["job"], "--model", "sdxl", "--step", "asset",
                           "--save", "alternate", "--brief", scratch=True)
        self.assertEqual(derived["changed"], ["asset"])
        step, = json.loads((self.project / derived["job"]).read_bytes())["steps"]
        self.assertEqual((step["model"], step["seed"]), ("sdxl", 17))
        self.assertEqual(source.read_bytes(), original)

    def write_png(self):
        # Fixed one-pixel PNG fixture. No image library is needed to read its header.
        image = self.project / "panel.png"
        image.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        ))
        return image

    def test_bound_image_and_png_checks(self):
        image = self.write_png()
        result = self.cli("plan", '{"goal":"identity","input":"$sample","prompt":"Keep framing"}',
                          "--inputs", '{"sample":"panel.png"}', "--brief", scratch=True)
        self.assertEqual(result["needs"], ["comfy/klein"])
        brief = {"goal": "uikit", "input": image.name, "margins": [0, 0, 0, 0]}
        self.cli("plan", json.dumps(brief), scratch=True)
        brief["margins"][0] = 1
        error = self.cli("plan", json.dumps(brief), scratch=True, ok=False)
        self.assertIn("no positive center", error["error"])
        image.write_bytes(image.read_bytes()[:20])
        error = self.cli("plan", json.dumps(brief), scratch=True, ok=False)
        self.assertIn("invalid PNG header", error["error"])

    def write_glb(self):
        metadata = b'{"asset":{"version":"2.0"}} '
        header = struct.pack("<4sIII4s", b"glTF", 2, 20 + len(metadata), len(metadata), b"JSON")
        (self.project / "static.glb").write_bytes(header + metadata)

    def test_bake_container_and_action_check(self):
        self.write_glb()
        self.cli("plan", '{"goal":"dirsprite","input":"static.glb"}', "--brief", scratch=True)
        error = self.cli("plan", '{"goal":"motion","input":"static.glb"}', scratch=True, ok=False)
        self.assertIn("animation tracks", error["error"])

    def test_missing_packages_during_local_media_inspection(self):
        self.write_png()
        self.write_glb()
        for job, package in [
            ({"goal": "cutout", "input": "panel.png"}, "PIL (Pillow)"),
            ({"goal": "dirsprite", "input": "static.glb"}, "numpy"),
        ]:
            with self.subTest(job=job):
                result = self.cli("run", json.dumps(job), scratch=True, ok=False)
                self.assertTrue(result["error"].startswith("Missing "), result)
                self.assertIn(package, result["error"])
                self.assertFalse((self.project / "output").exists())

    def test_missing_runtime_packages_fail_before_output(self):
        for args, name in [(("make", "particles"), "numpy"),
                           (("run", json.dumps({"goal": "prop", "prompt": "A cup", **KLEIN})), "PIL")]:
            with self.subTest(args=args):
                result = self.cli(*args, scratch=True, ok=False)
                self.assertIn(name, result["error"])
                self.assertLess(len(result["error"]), 100)
                self.assertFalse((self.project / "output").exists())


if __name__ == "__main__":
    unittest.main()
