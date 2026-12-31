"""Check named mesh views with simple cutouts, without a card."""
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import contract
import mesh_views
import model_profiles
import spatial
import ways


class NamedViews(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.job = dict(kind="mesh", id="figure", front="front.png", back="back.png")
        self.picture("front.png")
        self.picture("back.png")

    def picture(self, name, y=10, height=80, background="transparent"):
        im = Image.new("RGBA", (80, 100), (0, 0, 0, 0) if background == "transparent" else background)
        ImageDraw.Draw(im).rectangle((23, y, 52, y+height-1), fill="white")
        im.save(self.root / name)

    def validate(self, **kw):
        contract.step(dict(self.job, **kw), {}, lambda name: self.root / name)

    def test_common_canvas(self):
        self.validate()
        views = mesh_views.prepare({k: self.root / self.job[k] for k in ("front", "back")}, self.root)
        with Image.open(views["front"]) as im:
            self.assertEqual(im.size, (1024, 1024))
            self.assertEqual(im.getpixel((0, 0)), (0, 0, 0, 0))
        for args, why in [((17, 80), "ground"), ((10, 40), "height"),
                          ((10, 80, "white"), "background")]:
            self.picture("back.png", *args)
            with self.assertRaisesRegex(ValueError, why):
                self.validate()

    def test_sides_need_front(self):
        with self.assertRaisesRegex(ValueError, "front"):
            self.validate(input="front.png")
        del self.job["front"]
        with self.assertRaisesRegex(ValueError, "front"):
            self.validate()

    def test_graph(self):
        for extra in ({}, {"left": "side.png"}, {"left":"side.png", "right":"other.png"}):
            job = dict(self.job, **extra)
            self.assertEqual(model_profiles.model_id(job), "pixal3d")
            self.assertFalse(model_profiles.needs_cutout(job))
            graph = spatial.trellis(job, "front.png", Path("clay.glb"))
            nodes = {v["class_type"]: k for k, v in graph.items()}
            cond = nodes["Pixal3DMultiViewConditioning"]
            fields = graph[cond]["inputs"]
            self.assertEqual(set(fields) & set(mesh_views.NAMES), set(mesh_views.pictures(job)))
            for name, path in mesh_views.pictures(job).items():
                self.assertEqual(graph[fields[name][0]]["inputs"]["image"], path)
            self.assertEqual(graph[nodes["Trellis2TextureStage"]]["inputs"]["positive"], [cond, 0])
        for name in ("front", "input"):
            self.assertEqual(model_profiles.model_id({"kind":"mesh", name:"front.png"}), "mesh")

    def test_pinned_way(self):
        row = ways.chosen(self.job)
        self.assertIn("front", row["set"])
        self.assertEqual({k for _, k in contract.paths(self.job)}, {"front", "back"})
        self.assertTrue(model_profiles.load("pixal3d")["pins"]["vision"])
        self.picture("back.png", background="black")
        self.validate()
        with self.assertRaisesRegex(ValueError, "Pixal3D"):
            self.validate(variant="mesh")

    def test_projection_turns(self):
        import numpy as np
        from unittest.mock import patch
        job = {k: self.root / "front.png" for k in mesh_views.NAMES}
        with patch("mesh_plate.front_outline", return_value={"front_iou": .8}) as outline:
            scores = mesh_views.scores(job, np.array([[2, 1, 3]]), [], .9)
        self.assertEqual(scores, dict(front=.9, left=.8, back=.8, right=.8))
        self.assertEqual([c.args[0].tolist() for c in outline.call_args_list],
                         [[[-3, 1]], [[-2, 1]], [[3, 1]]])

    def test_single_view_model_and_reconstruct_warn_that_back_is_a_guess(self):
        import json
        from unittest import mock
        import execution
        import installation
        import main
        import steer
        from picture_choice import KLEIN

        hw = {"devices": [{"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}],
              "device_resolution": {"device": {"name": "GPU", "type": "cuda", "vram_mib": 16384, "free_mib": 14000}},
              "ram_mib": 65536, "ram_available_mib": 32768}
        with (mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"),
              mock.patch.object(main, "diagnostic_hardware", return_value=hw)):
            for brief in ({"goal": "model", "prompt": "a wooden mug", **KLEIN},
                          {"goal": "reconstruct", "input": "front.png"}):
                plan = main.plan(steer.expand(brief))
                self.assertTrue(any("back is a guess" in w for w in plan.get("warnings", ())), brief["goal"])
            multi_plan = main.plan({"steps": [self.job]})
            self.assertFalse(any("back is a guess" in w for w in multi_plan.get("warnings", ())))

        def fake_dispatch(j, dest, *args, **kwargs):
            out = dest / "pass-01.glb"
            out.write_bytes(b"glTF")
            return out, {"ok": True, "checks": [], "sha256": "0" * 64}

        with (mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe"),
              mock.patch.object(main, "diagnostic_hardware", return_value=hw),
              mock.patch.object(installation.Plan, "require", return_value=None),
              mock.patch.object(main.comfy_graphs, "preflight", return_value={"ok": True}),
              mock.patch.object(execution, "dispatch", side_effect=fake_dispatch)):
            res = main.run({"seed": 17, "steps": [
                {"id": "one", "kind": "mesh", "input": "front.png", "seed": 17},
            ]})
        manifest = json.loads((self.root / res["manifest"]).read_text(encoding="utf-8"))
        by_id = {s["id"]: s["result"].get("warnings", []) for s in manifest["steps"]}
        self.assertTrue(any("back is a guess" in w for w in by_id["one"]))
        self.assertIsNone(mesh_views.single_view_warning(self.job))
