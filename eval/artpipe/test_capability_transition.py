import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.transition import run


class TransitionTests(unittest.TestCase):
    def test_action_clocks_events_and_signed_edge_velocities(self):
        blank = Image.new("RGBA", (8, 8))
        doc = {"timeline": {"durations_ms": [20, 50, 100, 10]},
               "events": [{"frame": 0, "tag": "start"}, {"frame": 2, "tag": "tap", "time_ms": 75}]}
        with patch.object(run, "load", return_value=(doc, [blank] * 4, None)):
            action = run.Action("clip", Path, {"alpha": 1, "band": 1})
        self.assertEqual((action.starts, action.events), ([0, 20, 70, 170, 180], [(0, "start", 0), (2, "tap", 75)]))
        action.frames = [SimpleNamespace(center=center) for center in [(3, 5), (5, 3), (2, 4), (2, 4)]]
        self.assertEqual(action.velocity(0, False), (100, -100))
        self.assertEqual(action.velocity(1, True), (-60, 20))
        self.assertEqual(action.velocity(3, True), (0, 0))
        action.frames[2].center = None
        self.assertEqual(action.velocity(1, True), (0, 0))
        action.frames = action.frames[:1]
        self.assertEqual(action.velocity(0, False), (0, 0))
        doc["events"].append({"frame": 4, "tag": "bad"})
        with (patch.object(run, "load", return_value=(doc, [blank] * 4, None)),
              self.assertRaisesRegex(ValueError, "^Event outside action$")):
            run.Action("clip", Path, {"alpha": 1, "band": 1})

    def test_a_bridge_between_different_poses_says_so(self):
        def told(silhouette, missing=None, count=1, window=1):
            with TemporaryDirectory() as folder:
                pair = dict(source=0, target=1, missing=missing, costs=dict(silhouette=silhouette))
                (Path(folder) / "transitions.json").write_text(json.dumps(dict(pairs=[pair])))
                return run.warnings(dict(count=count, window=window), Path(folder))
        self.assertIn("0 to 1 (28%)", told(.28)[0])
        self.assertIn("window", told(.28)[0])
        self.assertNotIn("larger window", told(.28, window=3)[0])
        self.assertEqual((told(.05), told(.28, "score"), told(.28, count=0)), ([], [], []))

    def test_event_threshold_includes_zero_and_requires_matching_tags(self):
        left = SimpleNamespace(starts=[0, 40, 100], events=[(1, "tap", 100), (0, "other", 3)])
        right = SimpleNamespace(starts=[0, 60, 100], events=[(0, "tap", 2), (1, "tap", 60), (1, "skip", 60)])
        expected = [{"tag": "tap", "frames": [1, 1], "gap_ms": 0}]
        self.assertEqual(run.doubles(left, right, 1, 1, 0, 0), expected)
        self.assertEqual(run.doubles(left, right, 1, 1, 0, None), expected)
        self.assertEqual(run.doubles(left, right, 1, 1, 1, 0), [])
        self.assertEqual(run.doubles(left, right, 1, 1, 1, 1),
                         [{"tag": "tap", "frames": [1, 1], "gap_ms": 1}])
        self.assertEqual(run.doubles(left, right, 0, 0, 0, 100), [])

    def test_crossfade_preserves_registered_end_frames_and_inclusive_score(self):
        import numpy as np

        def action(color):
            cell = Image.new("RGBA", (3, 2), color)
            frame = SimpleNamespace(area=6, mask=np.ones((2, 3), bool), contact=np.ones((2, 3), bool))
            return SimpleNamespace(cells=[cell], frames=[frame], velocity=lambda i, entry: (0, 0),
                                   durations=[40], starts=[0, 40], events=[])

        left, right = action("red"), action("blue")
        candidates = list(run.candidates(left, right, 1))
        self.assertEqual(candidates, [{"exit": 0, "entry": 0, "score": 0,
                                       "costs": {"stance": 0, "silhouette": 0, "velocity": 0}}])
        self.assertEqual(run.loss(np.zeros((2, 3), bool), np.zeros((2, 3), bool)), 0)
        other = SimpleNamespace(contact=np.array([[1, 0, 1], [0, 0, 0]], bool))
        self.assertIsNone(run.slip(left.frames[0], other))
        sheet = Image.new("RGBA", (12, 4))
        step = {"count": 2, "window": 1, "duration_ms": 10, "score_limit": 0}
        row = run.bridge(left, right, 1, sheet, step)
        self.assertIsNone(row["missing"])
        self.assertEqual(row["durations_ms"], [40, 10, 10, 40])
        self.assertEqual([sheet.getpixel((x, 2)) for x in (0, 3, 6, 9)],
                         [(255, 0, 0, 255), (170, 0, 85, 255), (85, 0, 170, 255), (0, 0, 255, 255)])
        self.assertEqual(sheet.getpixel((0, 1)), (0, 0, 0, 0))
        with (patch.object(run, "_flows", return_value=(np.zeros((2, 3, 2)),) * 2) as flow,
              patch.object(run, "_morph", return_value=left.cells[0]) as morph):
            run.bridge(left, right, 0, sheet, {**step, "method": "flow"})
            flow.assert_called_once()
            self.assertEqual([call.args[3] for call in morph.call_args_list], [1 / 3, 2 / 3])
        right.cells[0] = Image.new("RGBA", (3, 2), (0, 0, 255, 0))
        run.bridge(left, right, 0, sheet, {"count": 1, "window": 1})
        self.assertEqual(sheet.getpixel((3, 0)), (255, 0, 0, 127))

    def test_candidate_window_scores_velocity_and_bridges_nonadjacent_events(self):
        import numpy as np

        def action(velocity, events):
            cell = Image.new("RGBA", (3, 4), "red")
            frame = SimpleNamespace(area=12, mask=np.ones((4, 3), bool), contact=np.ones((4, 3), bool))
            return SimpleNamespace(cells=[cell] * 4, frames=[frame] * 4, velocity=velocity,
                                   durations=[10] * 4, starts=[0, 10, 20, 30, 40], events=events)

        a = action(lambda i, entry: (10 if entry else 3, 4), [(2, "tap", 29)])
        b = action(lambda i, entry: (0, 0), [(1, "tap", 10)])
        self.assertEqual([(p["exit"], p["entry"]) for p in run.candidates(a, b, 2)], [(3, 0), (3, 1), (2, 0), (2, 1)])
        all_pairs = list(run.candidates(a, b, 5))
        self.assertEqual([p["exit"] for p in all_pairs], [3] * 4 + [2] * 4 + [1] * 4 + [0] * 4)
        self.assertTrue(all(p["costs"]["velocity"] == 1 for p in all_pairs))
        sheet = Image.new("RGBA", (9, 4))
        step = {"count": 1, "window": 2, "event_ms": 31}
        result = run.bridge(a, b, 0, sheet, step)
        self.assertEqual(result["doubles"], [{"tag": "tap", "frames": [2, 1], "gap_ms": 31}])

    def test_one_frame_action_has_a_registered_bridge(self):
        cell = Image.new("RGBA", (3, 4))
        meta = {"timeline": {"durations_ms": [40]}, "events": []}
        with TemporaryDirectory() as tmp, patch.object(run, "load", return_value=(meta, [cell], None)):
            step = {"clips": ["a", "b"], "count": 1, "window": 1, "alpha": 1, "band": 1}
            report = json.loads(run.run(step, Path(tmp), Path, None).read_text())
            self.assertEqual(report["cell"], [3, 4])
            self.assertEqual([(p["exit"], p["entry"], p["missing"]) for p in report["pairs"]],
                             [(0, 0, "empty"), (0, 0, "empty")])

    def test_flow_inputs_and_interpolation_use_premultiplied_luminance(self):
        import numpy as np

        image = Image.new("RGBA", (4, 1))
        image.putdata([(255, 0, 0, 0), (0, 255, 0, 127), (0, 0, 255, 255), (255, 255, 255, 255)])
        self.assertEqual(run._gray(image).tolist(), [[38, 138, 142, 255]])
        a = Image.new("RGBa", (2, 2), (100, 0, 0, 200))
        b = Image.new("RGBa", (2, 2), (0, 60, 0, 120))
        flow = np.zeros((2, 2, 2), np.float32)
        mixed = run._morph(a, b, (flow, flow), .25)
        self.assertEqual(mixed.mode, "RGBa")
        self.assertEqual(mixed.getpixel((0, 0)), (75, 15, 0, 180))
        with (patch.object(run.cv2, "calcOpticalFlowFarneback", return_value=flow) as calculate,
              patch.object(run.cv2, "GaussianBlur", wraps=run.cv2.GaussianBlur) as blur):
            self.assertEqual(run._flows(a, b), (flow, flow))
        self.assertEqual(calculate.call_args.args[2:], (None, .5, 5, 21, 10, 7, 1.5, 0))
        self.assertEqual([call.args[1:] for call in blur.call_args_list], [((0, 0), 1.0)] * 2)
        vertical = np.zeros_like(flow)
        vertical[..., 1] = 2
        # At the first row the source maps outside the image and must contribute transparent black.
        shifted = run._morph(a, b, (vertical, vertical), .5)
        self.assertEqual(shifted.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual(shifted.getpixel((0, 1)), (50, 30, 0, 160))

    def test_pairs_slip_events_and_empty_pose(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for k in range(3):
                image = Image.new("RGBA", (48, 24))
                if k < 2:
                    for x in (4+k, 28+k):
                        ImageDraw.Draw(image).rectangle((x, 8, x+6, 20), fill="red")
                image.save(root / f"{k}.png")
                doc = dict(schema="artpipe.animmeta.v1", image=f"{k}.png", size=image.size,
                           timeline={"durations_ms": [40, 60]}, frames=[{"rect": [x, 0, 24, 24]} for x in (0, 24)],
                           events=[dict(frame=i, tag="tap") for i in range(2)] if k < 2 else [])
                path = root / f"{k}.json"
                path.write_text(json.dumps(doc))
                paths.append(str(path))
            step = dict(clips=paths, count=2, alpha=1, band=1, window=2, duration_ms=15, event_ms=90)
            path = run.run(step, root, Path, None)
            result = run.measure(step, path)
            self.assertEqual(result, dict(ordered_pairs=True, missing=4, slip_px=None, doubles=2))
            document = json.loads(path.read_text())
            self.assertEqual((document["schema"], document["cell"], document["columns"]),
                             ("artpipe.transitions.v1", [24, 24], 4))
            pairs = document["pairs"]
            self.assertEqual(pairs[0]["slip_px"], 1)
            self.assertEqual(pairs[0]["durations_ms"], [60, 15, 15, 40])
            self.assertEqual(pairs[0]["doubles"][0]["gap_ms"], 90)
            with Image.open(root / "bridges.png") as sheet:
                self.assertEqual(sheet.size, (96, 144))
                self.assertTrue(sheet.getpixel((30, 12))[3])
                self.assertFalse(sheet.getpixel((30, 36))[3])

    def test_flow_morph_moves_one_shape_instead_of_doubling(self):
        import numpy as np
        start, end = (Image.new("RGBA", (96, 48)) for _ in range(2))
        ImageDraw.Draw(start).rectangle((20, 10, 39, 37), fill="red")
        ImageDraw.Draw(end).rectangle((36, 10, 55, 37), fill="red")
        a, b = start.convert("RGBa"), end.convert("RGBa")
        mid = np.asarray(run._morph(a, b, run._flows(a, b), 0.5).convert("RGBA"))[..., 3]
        fade = np.asarray(Image.blend(a, b, 0.5).convert("RGBA"))[..., 3]
        # The crossfade leaves two half-transparent copies. The morph is opaque between them.
        self.assertEqual(fade[24, 22], 127)
        self.assertGreater(mid[24, 32:44].min(), 200)
        self.assertLess(mid[24, 20:26].max(), 64)



class TransitionPlanTests(unittest.TestCase):
    def test_transition_starts_with_exactly_two_clip_inputs(self):
        from capabilities.transition import plan

        self.assertIsNone(plan.validate({"clips": ["enter.wav", "exit.wav"]}))
        self.assertIsNone(plan.validate({"clips": ["a.wav", "b.wav", "c.wav"]}))
        for clips in [[], ["solo.wav"]]:
            with self.subTest(clips=clips), self.assertRaisesRegex(ValueError, "^Supply at least two clips$"):
                plan.validate({"clips": clips})
