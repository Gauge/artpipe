"""Objective checks on synthetic takes. No model, server or accepted assets."""

import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import wave

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import main
import qacheck


def write_glb(path, faces):
    # Three triangles can share edge AB, with distinct third vertices.
    a, b = (0, 0, 0), (1, 0, 0)
    vertices = [(a, b, v) for v in [(0, 1, 0), (0, -1, 0), (0, 0, 1)][:faces]]
    blob = b"".join(struct.pack("<3f", *v) for tri in vertices for v in tri)
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(blob)}], "bufferViews": [{"buffer": 0, "byteLength": len(blob)}],
        "accessors": [{"componentType": 5126, "type": "VEC3", "count": 3 * faces, "bufferView": 0,
                       "min": [0, -1, 0], "max": [1, 1, int(faces == 3)]}],
    }
    header = json.dumps(doc).encode()
    header += b" " * (-len(header) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(blob), len(header), b"JSON")
                     + header + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def square(x=4, fringe=None):
    image = Image.new("RGBA", (16, 16))
    if fringe:
        image.paste((*fringe, 96), (x - 1, 3, x + 9, 13))
    image.paste((32, 48, 64, 255), (x, 4, x + 8, 12))
    return image


class TakeTests(unittest.TestCase):
    def test_wrap_seam_uses_the_largest_premultiplied_channel_per_pixel(self):
        image = Image.new("RGBA", (4, 2), (0, 0, 0, 255))
        image.putpixel((3, 0), (255, 0, 0, 255))
        image.putpixel((3, 1), (0, 255, 0, 255))
        metrics, _, _ = qacheck.image_metrics(image, {"alpha_threshold": .05})
        self.assertEqual(metrics["seam"], 1.0)

    def setUp(self):
        folder = ROOT / "data/artpipe/tmp"
        folder.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=folder)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.out.mkdir()

    def inspect(self, media, takes, **settings):
        job = {"media": media, "takes": takes, **settings}
        render = mock.Mock(side_effect=AssertionError("unexpected render"))
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p.parent != self.out}
        path = qacheck.qacheck(job, self.out, self.root.joinpath, render)
        render.assert_not_called()
        self.assertEqual(path, self.out / "qacheck.json")
        after = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file() and p != path}
        self.assertEqual(before, after)
        return json.loads(path.read_text())

    def test_image_defects_and_stable_ties(self):
        seam = Image.new("RGB", (16, 16), (16, 16, 16))
        seam.paste((240, 240, 240), (8, 0, 16, 16))
        blank = Image.new("RGB", (16, 16), (80, 80, 80))
        near = blank.copy()
        near.putpixel((5, 5), (81, 80, 80))
        hidden = square()
        hidden.paste((253, 152, 255, 0), (0, 0, 1, 16))
        images = {"seam": seam, "blank": blank, "near": near, "halo": square(fringe=(255, 255, 255)),
                  "b": square(), "a": hidden, "clean": square(fringe=(32, 48, 64))}
        takes = {key: key + ".png" for key in images}
        for name, image in images.items():
            image.save(self.root / takes[name])
        checks = {"seam": {"max": 0.1}, "halo": {"max": 0.2, "weight": 2},
                  "stddev": {"min": 0.01, "hard": True}}
        result = self.inspect("image", takes, checks=checks)
        rows = result["takes"]
        self.assertEqual(rows["seam"]["issues"], ["seam"])
        self.assertEqual(rows["halo"]["issues"], ["halo"])
        for key in ("blank", "near"):
            self.assertEqual(rows[key]["hard_failures"], ["stddev"])
        self.assertEqual(rows["a"]["metrics"], rows["b"]["metrics"])
        self.assertEqual(rows["clean"]["metrics"]["halo"], 0)
        self.assertEqual(result["ranking"], ["a", "b", "clean", "seam", "halo"])
        self.assertGreater(rows["seam"]["score"], rows["halo"]["score"])
        again = self.inspect("image", dict(reversed(takes.items())), checks=checks)
        self.assertEqual(result, again)

    def test_alpha_coverage_clipping_and_neutral_defaults(self):
        square(0).save(self.root / "edge.png")
        Image.new("RGBA", (3, 2), (255, 50, 50, 64)).save(self.root / "dim.png")
        takes = {"edge": "edge.png", "dim": "dim.png"}
        default = self.inspect("image", takes)
        self.assertEqual(default["warnings"], [])
        self.assertEqual(default["ranking"], ["dim", "edge"])
        self.assertEqual(default["takes"]["dim"]["metrics"]["clipped_rgb"], 1)
        checks = {"edge_coverage": {"max": 0}, "alpha_coverage": {"min": .25, "max": .5, "hard": True}}
        result = self.inspect("image", takes, checks=checks, alpha_threshold=.5)
        self.assertEqual(result["takes"]["edge"]["issues"], ["edge_coverage"])
        self.assertEqual(result["takes"]["dim"]["hard_failures"], ["alpha_coverage"])
        self.assertEqual(result["ranking"], ["edge"])

    def test_frame_ranges_jitter_and_unavailable_anchor(self):
        for name, offsets in {"steady": (4, 4, 4), "jump": (3, 6, 2), "empty": (4, None, 4)}.items():
            folder = self.root / name
            folder.mkdir()
            for i, x in zip((1, 2, 10), offsets):
                frame = square(x) if x is not None else Image.new("RGBA", (16, 16))
                frame.save(folder / f"{i}.png")
        for anchor in ("centroid", "bottom-center"):
            result = self.inspect("frames", {k: k for k in ("jump", "steady", "empty")}, anchor=anchor,
                                  checks={"jitter_px": {"max": 2, "hard": True}, "alpha_coverage": {"min": .1}})
            rows = result["takes"]
            self.assertEqual(result["ranking"], ["steady"])
            self.assertEqual(rows["jump"]["metrics"]["jitter_px"], 4)
            self.assertEqual(rows["jump"]["hard_failures"], ["jitter_px"])
            self.assertIsNone(rows["empty"]["metrics"]["jitter_px"])
            self.assertEqual(rows["empty"]["issues"], ["jitter_px", "alpha_coverage"])
            self.assertEqual(rows["empty"]["metrics"]["alpha_coverage"], {"min": 0, "max": .25})

    def test_wav_clips_loop_and_bad_container(self):
        for name, pcm in [("clipped", (-32768, 0, 0, 32767)), ("clean", (20, 1234, 123, 20))]:
            with wave.open(str(self.root / (name + ".wav")), "wb") as out:
                out.setparams((1, 2, 4, 4, "NONE", ""))
                out.writeframes(struct.pack("<4h", *pcm))
        (self.root / "bad.wav").write_bytes(b"invalid")
        result = self.inspect("audio", {k: k + ".wav" for k in ("bad", "clean", "clipped")},
                              checks={"clipped_samples": {"max": 0, "hard": True}, "boundary_jump": {"max": .05},
                                      "drift_ms": {"max": 0}}, loop=True, bpm=60, beats_per_bar=1)
        self.assertEqual(result["ranking"], ["clean"])
        rows = result["takes"]
        self.assertEqual(rows["clipped"]["metrics"]["clipped_samples"], 2)
        self.assertEqual(rows["clipped"]["issues"], ["clipped_samples", "boundary_jump"])
        self.assertEqual(rows["clipped"]["hard_failures"], ["clipped_samples"])
        self.assertTrue(rows["clipped"]["inspector_warnings"])
        self.assertEqual(rows["bad"]["hard_failures"], ["invalid_input"])
        self.assertIn("error", rows["bad"])

    def test_glb_nonmanifold_budget_and_all_excluded(self):
        write_glb(self.root / "flat.glb", 2)
        write_glb(self.root / "bad.glb", 3)
        takes = {"flat": "flat.glb", "bad": "bad.glb"}
        checks = {"nonmanifold_edges": {"max": 0, "hard": True}, "triangles": {"max": 2}}
        result = self.inspect("glb", takes, checks=checks)
        self.assertEqual(result["ranking"], ["flat"])
        bad = result["takes"]["bad"]
        self.assertEqual(bad["metrics"]["nonmanifold_edges"], 1)
        self.assertEqual(bad["issues"], ["nonmanifold_edges", "triangles"])
        self.assertEqual(bad["hard_failures"], ["nonmanifold_edges"])
        inspect = qacheck.glbcheck.inspect_glb

        def skip_primitive(path, **options):
            report = inspect(path, **options)
            if path.name == "bad.glb":
                report["geometry"]["topology"].update(checked_primitives=0, skipped_primitives=1)
            return report

        with mock.patch.object(qacheck.glbcheck, "inspect_glb", side_effect=skip_primitive):
            partial = self.inspect("glb", takes, checks=checks)
            self.assertIsNone(partial["takes"]["bad"]["metrics"]["nonmanifold_edges"])
            self.assertEqual(partial["ranking"], ["flat"])
        checks["action_ready"] = {"min": 1, "hard": True}
        self.assertEqual(self.inspect("glb", takes, checks=checks)["ranking"], [])

    def test_scalar_judge_hook_and_distance(self):
        rows = {key: {"metrics": {"extra": x}} for key, x in (("a", 1), ("b", 2), ("c", 4))}
        report = qacheck.rank_takes(rows, {"extra": {"min": 4}})
        self.assertEqual(report["ranking"], ["c", "b", "a"])
        self.assertEqual(report["takes"]["a"]["score"], .25)

    def test_limits_and_options(self):
        base = {"media": "image", "takes": {"one": "$source"}}
        for settings in [
            {"media": "unknown"}, {"takes": {}}, {"takes": {"x": []}}, {"alpha_threshold": True},
            {"checks": []}, {"checks": {"typo": {"max": 1}}}, {"anchor": "centroid"},
            {"media": "frames", "anchor": "no"}, {"media": "audio", "bpm": 0},
            {"media": "audio", "checks": {"boundary_jump": {"max": .5}}},
            {"media": "audio", "checks": {"drift_ms": {"max": 1}}},
            {"media": "glb", "loop": True},
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                qacheck.validate({**base, **settings})
        for rule in [{}, {"max": 1, "hard": 1}, {"min": .8, "max": .1}, {"max": 1.1}, {"min": -1},
                     {"min": False}, {"max": float("nan")}, {"max": .5, "weight": 0}, {"min": .1, "typo": 2}]:
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                qacheck.validate({**base, "checks": {"halo": rule}})

    def test_plan_slots_references_and_dependencies(self):
        spec = main.contract.describe()["qacheck"]
        self.assertEqual(spec["required"], ["media", "takes"])
        self.assertEqual(spec["defaults"]["checks"], {})
        for media, kind in qacheck.INPUT_TYPES.items():
            slots = {}
            job = main.validate({"goal": "qacheck", "media": media, "takes": {"a": "$src"}}, slots=slots)
            self.assertEqual(slots, {"src": [kind]})
            needs = main.steer.dependencies(job["steps"], [])
            self.assertEqual(needs["packages"], ["numpy"] if media == "audio" else ["PIL", "numpy"])
            self.assertFalse(needs["nodes"] or needs["files"] or needs["commands"] or needs["blender"])
        compare = {"kind": "qacheck", "id": "qa", "media": "audio", "takes": {"a": "@clip"}}
        with self.assertRaisesRegex(ValueError, "gives image"):
            main.validate({"steps": [{"kind": "particles", "id": "clip"}, compare]})
        with self.assertRaisesRegex(ValueError, "gives qacheck"):
            main.validate({"steps": [{"kind": "sfx", "id": "clip", "prompt": "Chime"}, compare,
                                     {"kind": "cutout", "id": "bad", "input": "@qa"}]})

    def run_offline(self, doc):
        forbidden = mock.Mock(side_effect=AssertionError("unexpected server access"))
        with (mock.patch.multiple(main, ROOT=self.root, OUT=self.root / "output/artpipe",
                                  api=forbidden, execute=forbidden),
              mock.patch("execution.fingerprint", return_value={"fixture": "0" * 64}),
              contextlib.redirect_stderr(io.StringIO())):
            result = main.run(doc)
        forbidden.assert_not_called()
        self.assertTrue(result["ok"])
        self.assertFalse((self.root / "output/review").exists())
        return main.Run(self.root, result["manifest"], home=self.root)

    def test_corrupt_image_does_not_abort_run_or_stage_assets(self):
        square().save(self.root / "source.png")
        (self.root / "broken.png").write_bytes(b"not an image")
        doc = main.bind_inputs({"goal": "qacheck", "media": "image", "takes": {"a": "$src", "b": "broken.png"}},
                               '{"src":"source.png"}')
        run = self.run_offline(doc)
        self.assertIn("asset", run.summary()["warnings"])
        report = json.loads(run.verified("asset").read_text())
        self.assertEqual(report["ranking"], ["a"])
        self.assertEqual(report["takes"]["b"]["hard_failures"], ["invalid_input"])
        self.assertEqual(run.done["asset"]["inputs"]["source.png"]["sha256"], main.sha(self.root / "source.png"))
        self.assertEqual(list(run.done["asset"]["files"]), ["qacheck.json"])
        self.assertEqual(run.bundle_ids(), [])
        with self.assertRaisesRegex(ValueError, "Reports stay with the run"):
            run.bundle(["asset"])
        self.assertFalse((self.root / "output/review").exists())

    def test_example_tracks_inputs_and_recovery_verifies_each_frame(self):
        run = self.run_offline(main.read_job("workflows/artpipe/qacheck.json"))
        report = json.loads(run.verified("compare").read_text())
        self.assertCountEqual(report["ranking"], ["first", "second"])
        self.assertEqual(report["takes"]["first"]["frames"], 4)
        inputs = run.done["compare"]["inputs"]
        self.assertTrue(all(item["sha256"] for item in inputs.values()))
        self.assertEqual(sum(item["path"].endswith(".png") for item in inputs.values()), 8)
        self.assertIn("@first/frames", inputs)
        self.assertIn("@second/frames", inputs)
        # Simulate an interruption just before reporting, without touching the manifest.
        run.state["state"] = "failed"
        run.done.pop("compare")
        pending, = run.remaining()["steps"]
        frames = run.verified("first", "frames")
        self.assertEqual(self.root / pending["takes"]["first"], frames)
        (frames / "0001.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed output"):
            run.remaining()


if __name__ == "__main__":
    unittest.main()
