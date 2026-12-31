import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.pixelanim import plan, run


class PixelAnimationTests(unittest.TestCase):
    def test_locked_motion_and_facets(self):
        frame = np.zeros((3, 4, 4), np.uint8)
        frame[1, 1:3] = 255
        pan = run.pan_test([frame], [-.2, .3, .75, 1])
        self.assertGreater(pan["bilinear_error"], 0)
        self.assertEqual(pan["snapped_error"], 0)
        self.assertEqual(pan["snapped"], [0, 0, 1, 1])
        n = np.full((3, 4, 3), [128, 128, 255], np.uint8)
        n[:, 2:] = [255, 128, 128]
        self.assertEqual(run.creases(n, frame[..., 3] > 0, 45).sum(), 1)
        changed = frame.copy()
        changed[1, 1] = 0
        self.assertEqual(run.flash(frame, changed, frame), .5)
        with self.assertRaises(ValueError):
            plan.validate({"normal": "n", "pan": [0, 1]})
        with self.assertRaisesRegex(ValueError, "palette or colors"):
            plan.validate({"palette": ["#882211"], "colors": 3, "pan": [0, 1]})

    def test_mirrored_keys(self):
        info = dict(camera={"elevation": 0}, directions=[
            dict(index=i, source=min(i, 4-i), mirror_x=i == 3, angle=i*90) for i in range(4)],
            clips=[dict(name="move", directions=[dict(offset=2*i) for i in range(3)],
                        loop=True, durations_ms=[33, 34], events=[dict(frame=1, tag="hit")])])
        _, clips, peak = run.timeline(info, [np.ones((2, 2, 4), np.uint8)]*6)
        self.assertTrue(clips[-1]["mirror_x"])
        self.assertEqual(clips[-1]["keys"][1], dict(frame=3, duration_ms=34, events=["hit"]))
        self.assertEqual(peak, 0)

    def test_creases_are_oriented_and_respect_alpha_and_wrap_boundaries(self):
        normals = np.full((3, 4, 3), [128, 128, 255], np.uint8)
        normals[:, 2:] = [255, 128, 128]
        normals[2, 1:3] = [128, 255, 128]
        visible = np.ones((3, 4), dtype=bool)
        visible[0, 1] = False
        np.testing.assert_array_equal(run.creases(normals, visible, 45), [
            [False, False, False, False],
            [False, False, True, False],
            [False, True, True, True],
        ])
        self.assertFalse(run.creases(normals, visible, 92).any())

    def test_crease_threshold_uses_normalized_vectors_and_a_strict_comparison(self):
        faint = np.array([[[128, 128, 140], [128, 128, 200]]], dtype=np.uint8)
        tilted = np.array([[[127, 128, 140], [129, 128, 150]]], dtype=np.uint8)
        visible = np.ones((1, 2), dtype=bool)
        self.assertFalse(run.creases(faint, visible, 45).any())
        self.assertFalse(run.creases(tilted, visible, 45).any())
        normalized = faint.astype(float) / 127.5 - 1
        normalized /= np.linalg.norm(normalized, axis=-1, keepdims=True)
        dot = (normalized[0, 0] * normalized[0, 1]).sum()
        boundary = math.degrees(math.acos(dot + 1e-8))
        self.assertFalse(run.creases(faint, visible, boundary).any())
        self.assertTrue(run.creases(faint, visible, boundary / 2)[0, 1])

    def test_pan_accounts_for_both_phases_and_normalizes_visible_pixels_only(self):
        left = np.zeros((2, 4, 4), np.uint8)
        left[0, 0] = [60, 30, 10, 255]
        right = np.zeros_like(left)
        right[1, 3] = [233, 21, 79, 255]
        report = run.pan_test([left, right], [.25, -.25, 1.375, 2.])
        self.assertEqual(report["offsets"], [.25, -.25, 1.375, 2.])
        self.assertEqual(report["snapped"], [0, 0, 1, 2])
        self.assertEqual(report["snapped_error"], 0)
        self.assertAlmostEqual(report["bilinear_error"], .375)

    def test_pan_samples_alpha_even_when_a_color_channel_is_zero(self):
        green = np.array([[[0, 150, 0, 255], [0, 0, 0, 0], [0, 0, 0, 0]]], dtype=np.uint8)
        adjacent = np.array([[[0, 0, 0, 0], [255, 0, 255, 255], [0, 0, 255, 255]]], dtype=np.uint8)
        self.assertEqual(run.pan_test([green], [.25, .375])["bilinear_error"], .125)
        self.assertEqual(run.pan_test([adjacent], [-.5, .125])["bilinear_error"], .40625)

    def test_timeline_resolves_camera_vectors_offsets_mirrors_and_second_pose_flicker(self):
        base = np.zeros((1, 3, 4), np.uint8)
        base[0, 1] = [240, 0, 10, 255]
        changed = base.copy()
        changed[0, 1, 1] = 110
        third = base.copy()
        third[0, 0] = [10, 3, 200, 255]
        info = dict(camera={"elevation": 30}, directions=[
            dict(index=4, source=1, mirror_x=False, angle=30),
            dict(index=2, source=0, mirror_x=False, angle=110),
            dict(index=7, source=2, mirror_x=True, angle=260),
        ], clips=[dict(name="turn", directions=[dict(offset=2*i) for i in range(3)],
                       loop=False, durations_ms=[40, 70],
                       events=[dict(frame=1, tag="step"), dict(frame=1, tag="dust")],
                       root_motion=[(1, 2, 3, 4), (.5, -.25, .75, 40)])])
        directions, clips, flash = run.timeline(info, [base, changed, base, base, base, third[:, ::-1]])
        self.assertEqual([d["id"] for d in directions], ["4", "2", "7"])
        np.testing.assert_allclose([d["vector"] for d in directions], [
            [math.sqrt(3) / 4, .5, .75],
            [math.sin(math.radians(110)) * math.sqrt(3) / 2, .5,
             math.cos(math.radians(110)) * math.sqrt(3) / 2],
            [math.sin(math.radians(260)) * math.sqrt(3) / 2, .5,
             math.cos(math.radians(260)) * math.sqrt(3) / 2],
        ])
        for clip, view, start, mirror in zip(clips, ["4", "2", "7"], [2, 0, 4], [False, False, True]):
            self.assertEqual(clip, dict(name="turn", direction=view, loop=False, mirror_x=mirror, keys=[
                dict(frame=start, duration_ms=40, root_motion=[1, 3, -2, 4]),
                dict(frame=start+1, duration_ms=70, events=["step", "dust"], root_motion=[.5, .75, .25, 40])]))
        self.assertEqual(flash, .5)


class RegisteredPixelAnimationTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.info = dict(schema="artpipe.dirsprite.v1", camera=dict(type="orthographic", elevation=0, ortho_scale=2.5),
                         normal_space="camera", size=[4, 3], pivot=[.625, .46], durations_ms=[40, 60, 80, 100],
                         directions=[dict(index=5, source=0, mirror_x=False, angle=0),
                                     dict(index=8, source=1, mirror_x=True, angle=123)],
                         clips=[dict(name="walk", directions=[dict(offset=0), dict(offset=2)], loop=True,
                                     durations_ms=[40, 60], events=[dict(frame=1, tag="thud")])])
        self.atlas = dict(meta=dict(columns=3), frames=[
            dict(frame=dict(x=x, y=y, w=4, h=3), rotated=False, trimmed=False)
            for x, y in [(0, 0), (4, 0), (0, 3), (4, 3)]
        ])
        sheet = Image.new("RGBA", (8, 6), (0, 0, 0, 0))
        normal = Image.new("RGBA", (8, 6), (128, 128, 255, 255))
        for i, (x, y) in enumerate([(0, 0), (4, 0), (0, 3)]):
            sheet.putpixel((x+1, y+1), (50 + 89*i, 10 + i*31, 82 + 17*i, 255))
            sheet.putpixel((x+2, y+1), (238, 117, 6, 255))
            sheet.putpixel((x, y), (140, 220, 8, 35))
            normal.putpixel((x+2, y+1), (255, 128, 128, 255))
        sheet.save(self.root / "sheet.png")
        normal.save(self.root / "normal.png")
        self.step = dict(kind="pixelanim", views="views.json", atlas="atlas.json", input="sheet.png",
                         normal="normal.png", facet_angle=45, size=[4, 3], alpha_threshold=100, seed=370,
                         palette=["#320a52", "#ee7506", "#8b2963", "#e44874"], outline="#1020A0",
                         indexed={"transparent": 9}, pan=[-.25, .375, 1.])

    def reduce(self, step=None, info=None, atlas=None, dest=None):
        (self.root / "views.json").write_text(json.dumps(info if info is not None else self.info))
        (self.root / "atlas.json").write_text(json.dumps(atlas if atlas is not None else self.atlas))
        return run.run(step if step is not None else self.step, dest or self.root, self.root.joinpath, None)

    def test_exact_atlas_pixels_indexed_cels_preview_and_asset(self):
        path = self.reduce()
        self.assertEqual(path, self.root / "pixels.png")
        with Image.open(path) as page:
            self.assertEqual((page.mode, page.size), ("RGBA", (12, 6)))
            for x, expected in [(1, (50, 10, 82, 255)), (5, (139, 41, 99, 255)), (9, (228, 72, 116, 255))]:
                self.assertEqual(page.getpixel((x, 1)), expected)
                self.assertEqual(page.getpixel((x+1, 1)), (16, 32, 160, 255))
                self.assertEqual(page.getpixel((x+2, 1)), (16, 32, 160, 255))
                self.assertEqual(page.getpixel((x-1, 0)), (0, 0, 0, 0))
            self.assertIsNone(page.crop((0, 3, 12, 6)).getbbox())
        with Image.open(self.root / "preview.webp") as preview:
            self.assertEqual((preview.size, preview.n_frames, preview.info["loop"]), ((4, 3), 4, 0))
            for index, length in enumerate([40, 60, 80, 100]):
                preview.seek(index)
                preview.load()
                self.assertEqual(preview.info["duration"], length)
                if index == 0:
                    self.assertEqual(preview.getpixel((1, 1)), (50, 10, 82, 255))
                    self.assertEqual(preview.getpixel((2, 1)), (16, 32, 160, 255))
        data = json.loads((self.root / "motion.json").read_text())
        self.assertEqual(data["pivot"], [.75, 1/3])
        self.assertEqual((data["size"], data["pixels_per_unit"], data["shimmer"], data["orbit_sampled"]),
                         ([12, 6], 1.6, 0., False))
        self.assertEqual(data["pan"]["snapped"], [0, 0, 1])
        self.assertEqual(data["palette"], [*self.step["palette"], "#1020a0"])
        self.assertEqual(data["frames"], [dict(page=0, rect=[x, y, 4, 3]) for x, y in [(0, 0), (4, 0), (8, 0), (0, 3)]])
        cels = self.root / "cels"
        timeline = json.loads((cels / "timeline.json").read_text())
        self.assertEqual(timeline["transparent"], 9)
        self.assertEqual(timeline["frameTags"], [
            {"name": "walk", "direction": "forward", "view": view, "mirror_x": mirror,
             "loop": True, "from": start, "to": start+1}
            for view, mirror, start in [("5", False, 0), ("8", True, 2)]
        ])
        self.assertEqual([entry["duration_ms"] for entry in timeline["frames"]], [40, 60, 80, 100])
        self.assertEqual([entry["pivot"] for entry in timeline["frames"]], [[.75, 1/3]] * 4)
        with Image.open(cels / "0000.png") as cel:
            self.assertEqual((cel.mode, cel.size, cel.getpixel((0, 0)), cel.getpixel((2, 1))), ("P", (4, 3), 9, 4))
        self.assertEqual(run.measure(self.step, path), {})
        self.assertEqual(run.asset(self.step, path, {"fixture": 14}), {
            "schema": "artpipe.25d.v1", "provenance": {"fixture": 14}, "attachments": {"motion": "motion.json"},
            "pages": [{"image": "pixels.png", "size": [12, 6], "alpha": "straight", "maps": {}}],
            **{key: data[key] for key in ("directions", "clips", "frames", "pivot", "palette", "pixels_per_unit")},
        })

    def test_palette_fitting_uses_visible_rgb_and_default_count_without_optional_outputs(self):
        step = {key: value for key, value in self.step.items()
                if key not in {"normal", "facet_angle", "indexed", "outline", "palette"}}
        import recolour
        with patch.object(recolour, "fit_palette", wraps=recolour.fit_palette) as fit:
            path = self.reduce(step=step)
        rgb, count, seed = fit.call_args.args
        self.assertEqual((count, seed), (16, 370))
        self.assertEqual(rgb.tolist(), [[50, 10, 82], [238, 117, 6], [139, 41, 99],
                                        [238, 117, 6], [228, 72, 116], [238, 117, 6]])
        data = json.loads((self.root / "motion.json").read_text())
        self.assertEqual(data["palette"], ["#320a52", "#8b2963", "#e44874", "#ee7506"])
        self.assertFalse((self.root / "cels").exists())
        with Image.open(path) as page:
            self.assertEqual(page.getpixel((2, 1)), (238, 117, 6, 255))

    def test_rgb_input_is_promoted_to_opaque_rgba(self):
        with Image.open(self.root / "sheet.png") as source:
            source.convert("RGB").save(self.root / "rgb.png")
        output = self.reduce(step={**self.step, "input": "rgb.png"})
        with Image.open(output) as page:
            self.assertEqual(page.getpixel((1, 1)), (50, 10, 82, 255))
            self.assertEqual(page.getpixel((0, 3)), (50, 10, 82, 255))

    def test_preflight_distinguishes_normal_camera_atlas_and_count_errors(self):
        for changes in [{"schema": "other"}, {"camera": {**self.info["camera"], "type": "perspective"}}]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "orthographic dirsprite"):
                self.reduce(info=self.info | changes)
        with self.assertRaisesRegex(ValueError, "registered camera or world normal atlas"):
            self.reduce(info=self.info | {"normal_space": "tangent"})
        with self.assertRaisesRegex(ValueError, "registered camera or world normal atlas"):
            Image.new("RGB", (7, 6)).save(self.root / "normal.png")
            self.reduce()
        step = {key: value for key, value in self.step.items() if key != "normal"}
        for changes in [{"rotated": True}, {"trimmed": True}, {"frame": dict(x=-1, y=0, w=4, h=3)},
                        {"frame": dict(x=0, y=0, w=3, h=3)}, {"frame": dict(x=0, y=4, w=4, h=3)},
                        {"frame": dict(x=5, y=0, w=4, h=3)}]:
            atlas = copy.deepcopy(self.atlas)
            atlas["frames"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "untrimmed registered"):
                self.reduce(step=step, atlas=atlas)
        with self.assertRaisesRegex(ValueError, "Atlas frame count differs"):
            self.reduce(step=step, atlas=self.atlas | {"frames": self.atlas["frames"][:3]})
