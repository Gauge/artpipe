"""Offline checks using short synthetic clips and a mocked cutout renderer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
from video_fixtures import ClipFixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import flipbook
import main
import sprites
import steer
import vid2sheet
import visual


def no_render(*args):
    raise AssertionError("unexpected GPU request")


class Vid2SheetTests(ClipFixture, unittest.TestCase):
    def extract(self, path, name="out", render=no_render, **settings):
        job = {"kind": "vid2sheet", "input": str(path), "fps": 8, **settings}
        return vid2sheet.vid2sheet(job, self.folder(name), Path, render)

    def test_mp4_luma_loop_and_atlas_to_flipbook(self):
        clip = self.clip()
        self.check_frames(self.extract(clip, "full", anchor="bottom-center"), 3)
        path = self.extract(clip, anchor="bottom-center", loop=True, padding=3)
        meta = self.check_frames(path, 2)
        self.assertEqual(meta["size"], [30, 46])
        self.assertEqual(meta["anchor"], [15, 43])
        atlas = sprites.sprites({"kind": "atlas", "input": str(path), "preview": False},
                                self.folder("atlas"), Path, no_render)
        result = flipbook.flipbook({"input": str(atlas.with_suffix(".json"))},
                                   self.folder("flip"), Path, no_render)
        data = json.loads(result.read_text())
        self.assertEqual(data["timeline"]["count"], 2)
        self.assertEqual(data["timeline"]["fps"], 8)
        self.assertEqual(data["frame_size"], meta["size"])
        self.assertEqual(data["pivot"], [0.5, 43 / 46])
        self.assertEqual(data["blend"], "additive-src-alpha")
        self.assertTrue(data["loop"])

    def test_max_preserves_additive_colour_energy(self):
        frames = self.folder("emission")
        pixels = np.array([[[255, 0, 0, 255], [30, 240, 64, 255], [0, 0, 8, 255],
                            [127, 10, 2, 128], [7, 0, 0, 255]]], dtype=np.uint8)
        path = frames / "frame.png"
        Image.fromarray(pixels).save(path)
        output = self.extract(frames, alpha="max", padding=0)
        meta = json.loads(output.read_text())
        self.assertEqual(meta["anchor_mode"], "centroid")
        self.assertEqual(meta["blend"], "additive-src-alpha")
        with Image.open(output.parent / "frames/0000.png") as frame:
            self.assertEqual(frame.size, (4, 1))  # Peak 7/255 is below the default gate.
            result = np.asarray(frame, dtype=float)
        original = pixels[:, :4].astype(float)
        energy = lambda a: a[..., :3] * a[..., 3:] / 255
        np.testing.assert_allclose(energy(result), energy(original), atol=1)
        restored = vid2sheet._rgba(path, "max", {"threshold": 0}, no_render)
        self.assertEqual(restored.getpixel((4, 0)), (255, 0, 0, 7))

    def test_mp4_green_key(self):
        clip = self.clip("#00ff00")
        path = self.extract(clip, alpha="key", key="#00ff00", tolerance=0.1, anchor="bottom-center")
        meta = self.check_frames(path, 3)
        # The figure of 24 x 40 with 2 px padding, and the soft pixel the subsampled colour leaves on each side.
        self.assertEqual(meta["size"], [30, 46])
        self.assertEqual(meta["blend"], "normal")
        self.assertFalse(meta["loop"])

    def test_chroma_key_removes_green_edge_spill_without_despilling_interior_lime(self):
        # Construct a figure with a lime-yellow body, white shoes and a 2 px blended #00ff00 rim.
        canvas = np.zeros((40, 40, 4), dtype=np.uint8)
        canvas[:, :] = [0, 255, 0, 255]
        # 50% green-blended outer rim around [10:30, 10:30]
        canvas[9:31, 9:31] = [120, 255, 120, 255]
        # Interior: upper half lime jacket (210, 235, 60), lower half white shoes (240, 240, 240)
        canvas[10:20, 10:30] = [210, 235, 60, 255]
        canvas[20:30, 10:30] = [240, 240, 240, 255]
        src = self.root / "green_rim.png"
        Image.fromarray(canvas).save(src)
        out = np.asarray(vid2sheet._rgba(src, "key", {"key": "#00ff00", "tolerance": 0.15}, no_render))
        # Background corners are fully transparent zeroed RGBA
        np.testing.assert_array_equal(out[0, 0], [0, 0, 0, 0])
        # Rim pixel (9, 25) bordering white shoe has fractional alpha, zero green excess, and zero pink shift
        rim_px = out[9, 25].astype(int)
        self.assertGreater(rim_px[3], 40)
        self.assertLess(rim_px[3], 220)
        self.assertLessEqual(rim_px[1] - max(rim_px[0], rim_px[2]), 2)
        self.assertLessEqual(min(rim_px[0], rim_px[2]) - rim_px[1], 2)
        # Deep interior lime jacket pixel (15, 20) keeps exact original lime RGB and full opacity
        np.testing.assert_array_equal(out[15, 20], [210, 235, 60, 255])

    def test_a_green_clip_leaves_no_yellow_rim_on_a_brown_subject(self):
        import cv2

        canvas = np.zeros((48, 48, 3), dtype=np.uint8)
        canvas[:] = [0, 255, 0]
        cv2.circle(canvas, (24, 24), 15, (125, 98, 72), -1, cv2.LINE_AA)
        # Video keeps colour at half the resolution.
        luma, *colour = cv2.split(cv2.cvtColor(canvas, cv2.COLOR_RGB2YCrCb))
        colour = [cv2.resize(cv2.resize(c, (24, 24), interpolation=cv2.INTER_AREA), (48, 48)) for c in colour]
        src = self.root / "clip.png"
        Image.fromarray(cv2.cvtColor(cv2.merge([luma, *colour]), cv2.COLOR_YCrCb2RGB)).save(src)
        out = np.asarray(vid2sheet._rgba(src, "key", {}, no_render)).astype(float)
        rim = out[(out[..., 3] > 60)]
        green = rim[:, 1] - (rim[:, 0] + rim[:, 2]) / 2
        self.assertLess(green.max(), 12)
        self.assertGreater(len(rim), 600)

    def test_an_impure_drifting_green_is_read_from_the_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip"
            source.mkdir()
            for i, green in enumerate(((98, 254, 66), (85, 253, 61), (92, 250, 80))):
                frame = Image.new("RGB", (64, 48), green)
                frame.paste((200, 30, 30), (20, 10, 40, 40))
                frame.putpixel((3, 5), (110, 215, 90))        # a speck of compression noise, far from the subject
                frame.save(source / f"{i}.png")
            paths = sorted(source.glob("*.png"))
            for named in ({}, {"key": "#00ff00"}):
                dest = Path(tmp) / f"out{len(named)}"
                dest.mkdir()
                vid2sheet.vid2sheet({"input": str(source), "alpha": "key", **named}, dest, Path, None)
                for frame in sorted((dest / "frames").glob("*.png")):
                    with Image.open(frame) as out:
                        self.assertEqual(out.size, (24, 34))
                        self.assertEqual(out.getpixel((12, 17)), (200, 30, 30, 255))
            # another colour than the backing, and an edge of many colours, stay with the caller's key
            self.assertEqual(vid2sheet._backing(paths, {"key": "#0000ff"})(paths[0]).tolist(), [0, 0, 255])
            Image.effect_noise((64, 48), 200).convert("RGB").save(source / "0.png")
            self.assertEqual(vid2sheet._backing(paths[:1], {})(paths[0]).tolist(), [0, 255, 0])

    def test_key_dust_uses_backdrop_evidence_and_keeps_small_sparks(self):
        cases = [
            ((64, 48), (0, 255, 0), (45, 230, 25), (5, 2)),
            ((72, 54), (0, 0, 255), (31, 45, 226), (2, 5)),
            ((88, 64), (255, 0, 255), (224, 44, 235), (3, 3)),
            ((92, 70), (197, 197, 197), (152, 191, 183), (4, 3)),
        ]
        for i, (size, key, noise, (w, h)) in enumerate(cases):
            with self.subTest(size=size, key=key):
                frame = Image.new("RGBA", size, (*key, 255))
                frame.paste((*noise, 255), (3, 4, 3 + w, 4 + h))
                frame.paste((252, 111, 34, 255), (22, 20, 37, 35))
                frame.paste((245, 182, 12, 65), (10, 21, 10 + w, 21 + h))
                frame.putpixel((12, 11), (247, 95, 233, 255))
                path = self.root / f"new-key-{i}.png"
                frame.save(path)
                out = vid2sheet._rgba(path, "key", {}, no_render, lambda _: key)
                self.assertIsNone(out.crop((3, 4, 3 + w, 4 + h)).getbbox())
                keyed = vid2sheet._chroma_key(frame, key, 0.15)
                for point in ((12, 11), (10, 21), (27, 26)):
                    self.assertGreater(out.getpixel(point)[3], 0)
                    self.assertEqual(out.getpixel(point), keyed.getpixel(point))

    def test_key_clears_a_rest_the_codec_left_and_keeps_real_small_things(self):
        green, coat = (0, 255, 0), (150, 60, 160)
        rest = tuple(round(0.6 * g + 0.4 * c) for g, c in zip(green, coat))
        folder = self.folder("rest")
        for i in range(6):
            frame = Image.new("RGB", (120, 90), green)
            frame.paste(coat, (60 - 8 * i, 20, 90 - 8 * i, 70))
            if i >= 1:  # where the figure was in frame 0: a faded bit of it, a solid crumb, a spark of its own colour
                frame.paste(rest, (86, 30, 89, 32))
                frame.paste((120, 80, 50), (86, 40, 89, 42))
                frame.paste((120, 190, 40), (86, 50, 89, 52))
                frame.paste(rest, (95 + 3 * i, 60, 98 + 3 * i, 62))  # a drop of the same shade that moves
            if i == 3:  # there only once
                frame.paste(rest, (70, 34, 73, 36))
            frame.save(folder / f"{i:04d}.png")
        path = self.extract(folder, "rest-out", alpha="key", anchor="fixed", padding=0)
        info = json.loads(path.read_text())
        self.assertEqual(info["specks"], {"cleared": {str(i): 6 for i in range(1, 6)}, "unsure": [3]})
        self.assertIn("0003.png", info["warnings"][0])
        self.assertNotIn("0001.png", info["warnings"][0])
        for i in range(1, 6):
            cut = Image.open(path.parent / "frames" / f"{i:04d}.png").getchannel("A")
            left, top = 20, 20  # the crop starts at the figure's last place and its head
            self.assertIsNone(cut.crop((86 - left, 30 - top, 89 - left, 32 - top)).getbbox())
            for x, y in ((86, 40), (86, 50), (95 + 3 * i, 60)) + (((70, 34),) if i == 3 else ()):
                self.assertGreater(cut.getpixel((x - left, y - top)), 0, (i, x, y))
        self.assertNotIn("specks", json.loads(self.extract(self.clip("#00ff00"), "clean", alpha="key").read_text()))

    def test_webm_fps_interval_and_limit(self):
        clip = self.clip(suffix=".webm")
        selection = dict(start=0.25, end=1, fps=4)
        path = self.extract(clip, **selection)
        meta = json.loads(path.read_text())
        self.assertEqual((meta["count"], meta["fps"]), (3, 4))
        self.assertEqual(meta["anchor_mode"], "centroid")
        for i, height in enumerate((24, 32, 40)):
            with Image.open(path.parent / "frames" / f"{i:04d}.png") as frame:
                left, top, right, bottom = frame.getchannel("A").getbbox()
                self.assertEqual(bottom - top, height)
                self.assertEqual([(left + right) / 2, (top + bottom) / 2], meta["anchor"])
        cap = self.extract(clip, "limited", max_frames=2, **selection)
        self.assertEqual(json.loads(cap.read_text())["count"], 2)
        with self.assertRaisesRegex(ValueError, "no frames"):
            self.extract(clip, "empty", start=2)

    def test_png_luma_centroid_and_empty_frame(self):
        sequence = self.folder("input")
        for name, x in (("2", 0), ("10", 3)):
            img = Image.new("RGB", (10, 5), (5, 5, 5))
            img.putpixel((x, 1), (255, 255, 255))
            img.putpixel((x + 4, 1), (128, 128, 128))
            img.save(sequence / f"{name}.png")
        Image.new("RGB", (10, 5)).save(sequence / "3.png")
        path = self.extract(sequence, threshold=0.1, gamma=2, loop=True)
        meta = json.loads(path.read_text())
        self.assertEqual(meta["count"], 3)  # Translation alone is not a duplicate.
        self.assertEqual(meta["size"], [9, 5])
        self.assertEqual(meta["anchor"][0], 3)  # Weighted, not bbox center.
        folder = path.parent / "frames"
        with Image.open(folder / "0000.png") as first, Image.open(folder / "0002.png") as last:
            np.testing.assert_array_equal(np.asarray(first), np.asarray(last))
            self.assertEqual(first.getpixel((6, 2)), (255, 255, 255, 64))
        with Image.open(folder / "0001.png") as blank:
            self.assertIsNone(blank.getbbox())
        with self.assertRaisesRegex(ValueError, "transparent"):
            self.extract(sequence, "blank", start=0.125, end=0.25)

    def test_fixed_anchor_keeps_feet_stationary_when_arm_extends(self):
        sequence = self.folder("input")
        for i in range(3):
            frame = Image.new("RGB", (24, 24))
            if i:
                frame.paste("white", (10, 4, 14, 20))
            if i == 2:
                frame.paste("white", (2, 8, 10, 10))
            frame.save(sequence / f"{i}.png")
        path = self.extract(sequence, anchor="fixed")
        self.assertEqual(json.loads(path.read_text())["anchor"], [12, 18])
        _, frames = vid2sheet.read_sequence(path)
        for source in frames[1:]:
            with Image.open(source) as image:
                self.assertEqual(image.crop((0, 17, image.width, 18)).getbbox(), (10, 0, 14, 1))
        Image.new("RGB", (25, 24)).save(sequence / "3.png")
        with self.assertRaisesRegex(ValueError, "equal-size"):
            self.extract(sequence, "mismatch", anchor="fixed")

    def test_exact_png_timestamp_boundary(self):
        sequence = self.folder("input")
        for i in range(9):
            Image.new("RGB", (2, 2), (20 + i * 10,) * 3).save(sequence / f"{i}.png")
        path = self.extract(sequence, start=0.07, end=0.08, fps=100)
        self.assertEqual(json.loads(path.read_text())["count"], 1)
        with Image.open(path.parent / "frames/0000.png") as frame:
            self.assertEqual(frame.getpixel((2, 2))[3], 90)

    def test_matte_uses_existing_cutout_graph(self):
        folder = self.folder("input")
        for i in range(2):
            Image.new("RGB", (8, 8), "white").save(folder / f"{i}.png")
        cutout = self.root / "cutout.png"
        result = Image.new("RGBA", (8, 8))
        result.paste("white", (2, 1, 6, 7))
        result.save(cutout)
        render = mock.Mock(return_value=cutout)
        with mock.patch.object(visual, "matte", wraps=visual.matte) as matte:
            path = self.extract(folder, alpha="matte", render=render, anchor="bottom-center")
        self.assertEqual(matte.call_count, 2)
        self.assertEqual(render.call_count, 2)
        for i, call in enumerate(render.call_args_list):
            graph = visual.Graph()
            expected = graph.save(visual.matte(graph, graph.load(folder / f"{i}.png")))
            self.assertEqual(call.args[0], expected)
        self.assertEqual(self.check_frames(path, 2)["size"], [8, 10])

    def hazy_clip(self):
        """Six frames of a still disc whose soft halo the haze hides, noisier in every other frame."""
        import numpy as np

        rng = np.random.default_rng(4)
        y, x = np.mgrid[:120, :120]
        far = np.hypot(x - 60, y - 60)
        still = np.clip(np.where(far < 24, 255, 40 - far), 0, 255)
        frames = []
        for i in range(6):
            alpha = np.maximum(still, (rng.random(far.shape) < .2) * rng.integers(1, 3 + 3 * (i % 2), far.shape))
            alpha[0, 0] = 0
            frames.append(np.dstack([np.full((*far.shape, 3), 180), alpha]).astype(np.uint8))
        return frames

    def cut_clip(self, name, frames, **settings):
        import numpy as np

        folder = self.folder(f"{name}-input")
        for i in range(len(frames)):
            Image.new("RGB", (120, 120), "white").save(folder / f"{i}.png")
        cuts = iter(frames)

        def render(_graph):
            path = self.root / f"{name}-cut.png"
            Image.fromarray(next(cuts)).save(path)
            return path

        path = self.extract(folder, name, alpha="matte", anchor="fixed", render=render, **settings)
        shown = [np.asarray(Image.open(file)) for file in sorted((path.parent / "frames").glob("*.png"))]
        return json.loads(path.read_text()), shown

    def test_haze_of_a_clip_is_cleared_at_one_height(self):
        import cutout
        import numpy as np

        frames = self.hazy_clip()
        alone = [cutout.haze_ceiling([frame[..., 3]]) for frame in frames]
        self.assertGreater(len(set(alone)), 1)      # frame by frame the halo would breathe
        info, shown = self.cut_clip("clean", frames)
        self.assertEqual(info["haze"]["ceiling"], cutout.haze_ceiling(frame[..., 3] for frame in frames))
        self.assertEqual(set(info["haze"]["cleared"]), {str(i) for i in range(6)})
        self.assertIn(f"{sum(info['haze']['cleared'].values())} pixels", info["warnings"][0])
        self.assertLess(info["size"][0], 90)        # haze no longer widens the shared crop
        solid = [frame[..., 3] > 8 for frame in shown]
        for frame in solid[1:]:
            np.testing.assert_array_equal(frame, solid[0])
        def halo(mattes):
            return [int((matte[60, 84:] > 0).sum()) for matte in mattes]
        together = halo([cutout.clean_alpha_haze(f[..., 3], ceiling=info["haze"]["ceiling"]) for f in frames])
        single = halo([cutout.clean_alpha_haze(f[..., 3]) for f in frames])
        self.assertLess(max(together) - min(together), max(single) - min(single))

    def test_a_clip_can_keep_its_haze_and_a_clean_one_stays_as_it_is(self):
        import numpy as np

        frames = self.hazy_clip()
        info, shown = self.cut_clip("kept", frames, clean_haze=False)
        self.assertNotIn("haze", info)
        self.assertNotIn("warnings", info)
        self.assertGreater(info["size"][0], 115)
        clean = [np.where(frame[..., 3:] > 8, frame, 0).astype(np.uint8) for frame in frames]
        one, other = (self.cut_clip(name, clean, clean_haze=on) for name, on in (("on", True), ("off", False)))
        self.assertEqual(one[0], other[0])
        for a, b in zip(one[1], other[1]):
            np.testing.assert_array_equal(a, b)
        for bad in ({"clean_haze": False}, {"alpha": "key", "clean_haze": True}, {"alpha": "matte", "clean_haze": 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "clean_haze"):
                vid2sheet.validate({"kind": "vid2sheet", "input": "x", **bad})

    def test_loop_threshold_ignores_empty_margins(self):
        sequence = self.folder("input")
        for i, level in enumerate((100, 102)):
            image = Image.new("RGB", (64, 64))
            image.putpixel((12, 30), (level,) * 3)
            image.save(sequence / f"{i}.png")
        for threshold, count in ((0.005, 2), (0.01, 1)):
            path = self.extract(sequence, str(count), loop=True, loop_threshold=threshold)
            self.assertEqual(json.loads(path.read_text())["count"], count)

    def test_sequence_metadata_checked_against_files(self):
        path = self.extract(self.clip(), max_frames=2)
        info = json.loads(path.read_text())
        for field, value in (("anchor", [0, 500]), ("size", [5, 5]), ("count", 1),
                             ("fps", 0), ("loop", "no"), ("schema", "other")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                path.write_text(json.dumps({**info, field: value}))
                vid2sheet.read_sequence(path)

    def test_tiny_particle_frame_without_encoding(self):
        def first_frame(job, dest, draw, **settings):
            self.assertEqual(settings["blend"], "additive-src-alpha")
            return draw(0, 2)

        with mock.patch.object(sprites, "_animated", first_frame):
            image = sprites.sprites({"kind": "particles", "size": [16, 16], "seed": 17},
                                    self.root, Path, no_render)
        self.assertEqual(image.size, (16, 16))
        self.assertIsNotNone(image.getchannel("A").getbbox())

    def test_preflight_resources_and_contract(self):
        spec = contract.describe()["vid2sheet"]
        self.assertEqual(spec["fields"], vid2sheet.FIELDS.split())
        self.assertEqual(spec["required"], ["input"])
        self.assertEqual(spec["defaults"]["alpha"], "luma")
        self.assertIn("max", spec["choices"]["alpha"])
        self.assertEqual(steer.runtime_packages([{"kind": "vid2sheet"}]), ["PIL", "numpy"])
        route = steer.route("spritesheet", main.KINDS, main.ROUTE)
        self.assertEqual(route["steps"], ["vid2sheet"])
        self.assertEqual([n["goal"] for n in route["next_steps"]], ["animqa", "atlas", "atlaspack", "flipbook"])
        clip = self.root / "example.webm"
        clip.touch()  # Planning must not decode or render.
        brief = {"goal": "spritesheet", "input": str(clip)}
        cpu = main.plan(brief)
        self.assertEqual(cpu["needs"], ["cpu"])
        self.assertEqual([s["kind"] for s in cpu["steps"]], ["vid2sheet"])
        req = steer.dependencies(cpu["steps"], main.locks())
        self.assertIn("ffmpeg", req["commands"])
        self.assertFalse(req["nodes"] or req["files"])
        matte = main.plan({**brief, "alpha": "matte"})
        self.assertEqual(matte["needs"], ["cpu", "comfy/cutout"])
        req = steer.dependencies(matte["steps"], main.locks())
        self.assertIn("RemoveBackground", req["nodes"])
        self.assertEqual([Path(row["path"]).name for row in req["files"]], ["birefnet.safetensors"])
        seq = main.plan({"steps": [
            {"kind": "particles", "id": "fx"},
            {"kind": "vid2sheet", "id": "cut", "input": "@fx/frames"},
        ]})
        self.assertNotIn("ffmpeg", steer.dependencies(seq["steps"], main.locks())["commands"])

    def test_reject_invalid_plans(self):
        clip = self.root / "clip.mp4"
        clip.touch()
        for options in ({"fps": False}, {"fps": 1001}, {"start": -1}, {"start": 2, "end": 2},
                        {"max_frames": 0}, {"max_frames": 1.5}, {"alpha": "other"}, {"gamma": 0},
                        {"alpha": "key", "key": "lime"}, {"alpha": "key", "tolerance": -0.1},
                        {"alpha": "matte", "gamma": 1}, {"alpha": "max", "gamma": 2},
                        {"alpha": "max", "key": "#ff0000"}, {"threshold": 2}, {"padding": -1},
                        {"anchor": "left"}, {"loop": 1}, {"loop_threshold": 1.5}, {"extra": 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                main.plan({"goal": "vid2sheet", "input": str(clip), **options})
        with self.assertRaisesRegex(ValueError, "MP4"):
            main.plan({"goal": "vid2sheet", "input": "AGENTS.md"})
        with self.assertRaisesRegex(ValueError, "gives image"):
            main.plan({"steps": [{"id": "fx", "kind": "particles"},
                                 {"id": "bad", "kind": "vid2sheet", "input": "@fx"}]})


if __name__ == "__main__":
    unittest.main()
