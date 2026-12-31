import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.sockettrack import clip, plan, run


class TrackingTests(unittest.TestCase):
    def flow(self, center, observed, *, good=(1, 1, 1, 1, 1), error=0, angle=None):
        gray = np.zeros((10, 12), np.uint8)
        frame = SimpleNamespace(gray=gray, mask=np.ones(gray.shape, bool))
        key = {"x": center[0] / 12, "y": center[1] / 10}
        if angle is not None:
            key["angle"] = angle
        status = np.array(good, np.uint8)[:, None]
        target = np.array(observed, np.float32)
        calls = []

        def calculate(a, b, points, next_points, **options):
            calls.append((points.copy(), next_points, options))
            if len(calls) == 1:
                return target, status, None
            reverse = calls[0][0].copy()
            reverse[0, 0] += error
            return reverse, status, None

        with patch.object(run.cv2, "calcOpticalFlowPyrLK", side_effect=calculate):
            result = run.advance(frame, frame, key, {"window": 4, "fb_px": 1})
        expected_probe = np.array(center) + [[0, 0], [-2, 0], [2, 0], [0, 2], [0, -2]]
        np.testing.assert_array_equal(calls[0][0], expected_probe)
        np.testing.assert_array_equal(calls[1][0], target)
        self.assertEqual([call[1:] for call in calls], [(None, {"winSize": (4, 4)})] * 2)
        return result

    def test_sparse_flow_rotates_in_screen_coordinates_and_wraps_the_angle(self):
        # The left probe sits at x=0, while the other probes are unavailable.
        observed = [[0, 0], [0, -4], [0, 4], [-4, 0], [4, 0]]
        point, report = self.flow((2, 2), observed, good=(1, 1, 0, 0, 0), error=1, angle=140)
        self.assertEqual(point, {"x": 0., "y": 0., "angle": -130., "visible": True})
        self.assertEqual(report, {"fb_px": 1.})
        point, report = self.flow((2, 2), observed, good=(1, 1, 0, 0, 0))
        self.assertEqual(point, {"x": 0., "y": 0., "angle": 90., "visible": True})
        self.assertEqual(report, {"fb_px": 0.})
        point, report = self.flow((3, 3), [[2, 4], [2, 2], [2, 6], [0, 4], [4, 4]])
        self.assertEqual((point, report), ({"x": 2 / 12, "y": 4 / 10, "angle": 90., "visible": True}, {"fb_px": 0.}))
        point, _ = self.flow((3, 3), [[2, 4], [2, 2], [2, 6], [0, 4], [4, 4]],
                             good=(1, 1, 0, 0, 0))
        self.assertEqual(point["angle"], 90.)
        point, _ = self.flow((3, 3), [[2, 4], [0, 4], [4, 4], [2, 6], [2, 2]],
                             angle=math.nextafter(180., 0.))
        self.assertEqual(point["angle"], -180.)
        point, report = self.flow((2, 2), [[2, 4], [0, 4], [0, 4], [2, 6], [2, 2]],
                                  good=(1, 1, 1, 0, 0), angle=0)
        self.assertEqual((point, report), (None, {"fb_px": 0., "reason": "orientation"}))

    def test_distinguishes_flow_roundtrip_foreground_and_orientation_failures(self):
        observed = [[2, 3], [0, 3], [4, 3], [2, 5], [2, 1]]
        self.assertEqual(self.flow((3, 3), observed, good=(0, 1, 1, 1, 1)),
                         (None, {"reason": "flow"}))
        self.assertEqual(self.flow((3, 3), observed, error=2),
                         (None, {"fb_px": 2., "reason": "round_trip"}))
        for x, y in ((12, 3), (2, 10), (-1, 3), (2, -1)):
            with self.subTest(x=x, y=y):
                self.assertEqual(self.flow((3, 3), [[x, y], *observed[1:]]),
                                 (None, {"fb_px": 0., "reason": "outside_foreground"}))
        self.assertEqual(self.flow((3, 3), [observed[0]] * 5),
                         (None, {"fb_px": 0., "reason": "orientation"}))

    def test_keyframes_hold_last_known_transform_across_lost_frames(self):
        frames = list("ABCDE")
        series = [None] * len(frames)
        step = {"window": 4}
        later = {"frame": 4, "x": .7, "y": .2, "angle": 31}
        earlier = {"frame": 1, "x": .2, "y": .3, "angle": 24}
        result = Mock(side_effect=[
            ({"x": .1, "y": .3, "angle": 20, "visible": True}, {"fb_px": .2}),
            (None, {"reason": "flow"}),
        ])
        with patch.object(run, "advance", result):
            reports = run.track(frames, series, [later, earlier], step)
        self.assertEqual(reports, [{"fb_px": .2}, {"key": True}, {"reason": "flow"},
                                   {"reason": "lost"}, {"key": True}])
        self.assertEqual(series, [
            {"x": .1, "y": .3, "angle": 20, "visible": True},
            {"x": .2, "y": .3, "angle": 24, "visible": True},
            {"x": .2, "y": .3, "angle": 24, "visible": False},
            {"x": .2, "y": .3, "angle": 24, "visible": False},
            {"x": .7, "y": .2, "angle": 31, "visible": True},
        ])
        self.assertEqual([call.args[:2] for call in result.call_args_list], [("B", "A"), ("B", "C")])
        with self.assertRaisesRegex(ValueError, "^Frame 5 outside clip or already keyed$"):
            run.track(frames, series, [dict(later, frame=5)], step)

    def test_existing_key_without_flags_propagates_backwards_and_defaults_to_zero_angle(self):
        existing = {"x": .4, "y": .5}
        series = [None, None, existing]
        with patch.object(run, "advance", return_value=(None, {"reason": "flow"})) as advance:
            reports = run.track(list("ABC"), series, [], {})
        self.assertEqual(reports, [{"reason": "lost"}, {"reason": "flow"}, {"key": True}])
        advance.assert_called_once_with("C", "B", existing, {})
        self.assertEqual(series[:2], [{"x": .4, "y": .5, "angle": 0, "visible": False}] * 2)

    def test_tracking_foreground_includes_a_single_alpha_level(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "alpha.png"
            sheet = Image.new("RGBA", (4, 2))
            sheet.putpixel((2, 0), (255, 255, 255, 1))
            sheet.save(source)
            doc = {"image": source.name, "size": [4, 2], "schema": "artpipe.animmeta.v1",
                   "timeline": {"durations_ms": [10, 10]},
                   "frames": [{"rect": [0, 0, 2, 2]}, {"rect": [2, 0, 2, 2]}]}
            (root / "source.json").write_text(json.dumps(doc))
            step = {"input": "source.json", "anchors": {"tip": [{"frame": 0, "x": 0, "y": 0}]}}

            def advance(before, after, key, config):
                self.assertEqual(before.mask.tolist(), [[False, False], [False, False]])
                return dict(key, visible=bool(after.mask[0, 0])), {"fb_px": 0.}

            with patch.object(run, "advance", side_effect=advance):
                out = run.run(step, root, root.joinpath, None)
            self.assertEqual(json.loads(out.read_text())["sockets"]["tip"],
                             [{"x": 0, "y": 0, "angle": 0, "visible": True}] * 2)

    def test_sparse_motion_and_drop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheet = Image.new("RGBA", (240, 40))
            frames = []
            for i in range(6):
                x = 40*i
                if i != 3:
                    ImageDraw.Draw(sheet).rectangle((x+11+i, 10, x+21+i, 21), fill="white")
                frames.append({"rect": [x, 0, 40, 40]})
            sheet.save(root / "in.png")
            old = {"x": .5, "y": .4, "angle": 12, "visible": True, "note": "key"}
            src = dict(image="in.png", size=sheet.size, schema="artpipe.animmeta.v1",
                       timeline={"durations_ms": [30]*6}, frames=frames,
                       events=[{"tag": "hit", "frame": 1}], sockets={"tip": [None]*5+[old]},
                       companions={"color": "alternate.png"})
            path = root / "in.json"
            path.write_text(json.dumps(src))
            step = dict(input=path, anchors={"tip": [{"frame": 1, "x": 17/40, "y": .4}]}, window=15, fb_px=1)
            plan.validate(step)
            out = run.run(step, root, Path, None)
            doc = json.loads(out.read_text())
            track = doc["sockets"]["tip"]
            self.assertEqual(track[5], old)
            self.assertEqual(doc["events"], src["events"])
            self.assertEqual(doc["source_companions"], src["companions"])
            self.assertNotIn("companions", doc)
            self.assertEqual((root / "sheet.png").read_bytes(), (root / "in.png").read_bytes())
            self.assertEqual(run.measure(step, out), {"complete": True, "lost": 2})
            data = json.loads((root / "tracking.json").read_text())
            self.assertEqual([(row["frame"], row["socket"]) for row in data["failures"]], [(3, "tip"), (4, "tip")])
            self.assertEqual(data["failures"][1]["reason"], "lost")
            for sockets in ([old], [old] * 5 + [None]):
                out.write_text(json.dumps(dict(doc, sockets={"tip": sockets})))
                self.assertEqual(run.measure(step, out), {"complete": False, "lost": 2})
            for i in range(3):
                self.assertAlmostEqual(track[i]["x"] * 40, 16+i, delta=.2)
                self.assertAlmostEqual(track[i]["angle"], 0, delta=.5)
            self.assertFalse(track[3]["visible"])
            with self.assertRaisesRegex(ValueError, "already keyed"):
                run.run(dict(step, anchors={"tip": [{"frame": 5, "x": .3, "y": .4}]}), root, Path, None)


class ClipTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "clip.json"
        self.png = self.root / "sheet.png"
        sheet = Image.new("RGBA", (16, 10))
        draw = ImageDraw.Draw(sheet)
        draw.rectangle([2, 3, 5, 5], fill=(240, 10, 20, 192))
        draw.rectangle([8, 3, 11, 5], fill=(3, 90, 120, 255))
        sheet.save(self.png)
        self.frames = [{"rect": [2, 3, 4, 3]}, {"rect": [8, 3, 4, 3]}]
        self.native = {
            "schema": "artpipe.animmeta.v1", "image": "sheet.png", "size": [16, 10], "frames": self.frames,
            "timeline": {"durations_ms": [1, 53]},
        }

    def load(self, doc):
        clip.write(self.path, doc)
        return clip.load(self.path, Path)

    def atlas(self):
        frames = []
        for index, (x, y, w, h) in enumerate(frame["rect"] for frame in self.frames):
            frames.append({"filename": f"pose-{index}.png", "frame": {"x": x, "y": y, "w": w, "h": h},
                           "duration": [25, 75][index], "pivot": {"x": .25, "y": .75}})
        return {"frames": frames, "meta": {"image": "sheet.png", "size": {"w": 16, "h": 10}, "blend": "screen",
                                           "loop": False, "padding": 2, "alpha": "straight"}}

    def test_atlas_conversion_preserves_clip_metadata_and_merges_frame_notes(self):
        src = self.atlas()
        src["name"] = "Lantern sway"
        src["frames"][0].update(root_motion={"x": 99}, events=["ignite", {"tag": "spark", "strength": 2}])
        src["frames"][1].update(root_motion={"x": 3}, events=["spark", "wind"], pivot={"x": .875, "y": .25})
        src.update(root_motion=[{"x": 1}, None], events=[{"frame": 1, "tag": "spark", "strength": 5}],
                   frameTags=[{"name": "sway", "from": 0, "to": 1}], pixels_per_unit=16)
        src["meta"].update(directions=[{"name": "east"}], pixels_per_unit=99,
                           hitboxes={"flame": []}, sockets={"wick": [{"x": .25, "y": .5}, None]})
        doc, cells, png = self.load(src)
        self.assertEqual(png, self.png)
        self.assertEqual(doc["frames"], [
            {"filename": "pose-0.png", "rect": [2, 3, 4, 3], "pivot": [.25, .75], "source_size": [4, 3],
             "offset": [0, 0], "rotated": False, "trimmed": False},
            {"filename": "pose-1.png", "rect": [8, 3, 4, 3], "pivot": [.875, .25], "source_size": [4, 3],
             "offset": [0, 0], "rotated": False, "trimmed": False},
        ])
        self.assertEqual([cell.size for cell in cells], [(4, 3), (4, 3)])
        self.assertEqual([cell.getpixel((3, 2)) for cell in cells], [(240, 10, 20, 192), (3, 90, 120, 255)])
        self.assertEqual({key: doc[key] for key in ("name", "schema", "image", "size", "origin", "alpha", "padding", "blend", "loop")}, {
            "name": "Lantern sway", "schema": "artpipe.animmeta.v1", "image": "sheet.png", "size": [16, 10],
            "origin": "top-left", "alpha": "straight", "padding": 2, "blend": "screen", "loop": False,
        })
        self.assertEqual(doc["timeline"]["durations_ms"], [25, 75])
        self.assertEqual(doc["root_motion"], [{"x": 1}, {"x": 3}])
        self.assertEqual(doc["events"], [
            {"frame": 1, "tag": "spark", "strength": 5}, {"frame": 0, "tag": "ignite"},
            {"frame": 0, "tag": "spark", "strength": 2}, {"frame": 1, "tag": "wind"},
        ])
        self.assertEqual(doc["frameTags"], src["frameTags"])
        self.assertEqual(doc["pixels_per_unit"], 16)
        for key in ("directions", "hitboxes", "sockets"):
            self.assertEqual(doc[key], src["meta"][key])
        fallback, _, _ = self.load(self.atlas())
        self.assertEqual(fallback["name"], "clip")
        self.assertEqual([frame["pivot"] for frame in fallback["frames"]], [[.25, .75]] * 2)
        self.assertEqual(fallback["root_motion"], [None, None])
        self.assertEqual(fallback["events"], [])

    def test_rejects_packed_rotation_trim_and_multiple_pages_independently(self):
        src = self.atlas()
        flat = clip.flipbook.convert(src)
        for incompatible in ({"pages": [{}, {}]}, {"rotated": [False, True]}, {"source_offsets": [[0, 0], [2, 3]]}):
            with (self.subTest(incompatible=incompatible),
                  patch.object(clip.flipbook, "convert", return_value=dict(flat, **incompatible)),
                  self.assertRaisesRegex(ValueError, "Supply one untrimmed, unrotated sheet")):
                clip.from_atlas(src)

    def test_single_frame_and_one_explicit_atlas_page_are_supported(self):
        src = self.atlas()
        src["frames"] = src["frames"][:1]
        src["meta"]["pages"] = [{"image": "sheet.png", "size": {"w": 16, "h": 10}}]
        doc, cells, png = self.load(src)
        self.assertEqual(png, self.png)
        self.assertEqual(doc["timeline"]["durations_ms"], [25])
        cell, = cells
        self.assertEqual((cell.size, cell.getpixel((0, 0))), ((4, 3), (240, 10, 20, 192)))

    def test_native_metadata_defaults_and_writer_format(self):
        self.assertEqual(clip.write(self.path, {"frames": [1, 2]}), self.path)
        self.assertEqual(self.path.read_text(), '{\n  "frames": [\n    1,\n    2\n  ]\n}\n')
        with self.assertRaisesRegex(ValueError, "Out of range float"):
            clip.write(self.path, {"x": float("nan")})
        doc, _, _ = self.load(self.native)
        self.assertEqual({key: doc[key] for key in ("sockets", "frameTags", "hitboxes", "events", "directions", "root_motion")}, {
            "sockets": {}, "frameTags": [], "hitboxes": {}, "events": [], "directions": [], "root_motion": [None, None],
        })

    def test_rejects_invalid_clip_headers_timing_sockets_and_rectangles(self):
        for override in ({"origin": "bottom-left"}, {"alpha": "premultiplied"}, {"schema": "unknown"}):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "Expected straight-alpha atlas or top-left animmeta"):
                self.load(dict(self.native, **override))
        with self.assertRaisesRegex(ValueError, "PNG dimensions 16x10 do not match meta.size 15x10"):
            self.load(dict(self.native, size=[15, 10]))
        for times in ([], [1], [True, 53], [0, 53], [-1, 53]):
            with self.subTest(times=times), self.assertRaisesRegex(ValueError, "Supply one positive integer duration per frame"):
                self.load(dict(self.native, timeline={"durations_ms": times}))
        with self.assertRaisesRegex(ValueError, "Supply one positive integer duration per frame"):
            self.load(dict(self.native, frames=[], timeline={"durations_ms": []}))
        with self.assertRaisesRegex(ValueError, "Socket count must match frame count"):
            self.load(dict(self.native, sockets={"tip": [None]}))
        self.path.write_text(json.dumps(dict(self.native, sockets={"tip": [None, {"x": 1, "y": float("inf")}]})))
        with self.assertRaisesRegex(ValueError, "Expected finite socket coordinates"):
            clip.load(self.path, Path)
        for bad in ({"rect": [-1, 3, 4, 3]}, {"rect": [2, 3, 0, 3]}, {"rect": [14, 3, 4, 3]},
                    {"rect": [2, 9, 4, 3]}, {"rotated": True}, {"source_size": [3, 3]}, {"offset": [2, 0]}):
            with self.subTest(frame=bad), self.assertRaisesRegex(ValueError, "Expected in-bounds untrimmed, unrotated frames"):
                self.load(dict(self.native, frames=[dict(self.frames[0], **bad), self.frames[1]]))
        with self.assertRaisesRegex(ValueError, "Use equal-sized cells"):
            self.load(dict(self.native, frames=[{"rect": [2, 3, 3, 3]}, self.frames[1]]))
        valid = dict(self.native, frames=[{"rect": [0, 0, 1, 1]}, {"rect": [15, 9, 1, 1]}])
        _, cells, _ = self.load(valid)
        self.assertEqual([cell.size for cell in cells], [(1, 1), (1, 1)])
