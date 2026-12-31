import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.pairedanim import plan, run


class PairTests(unittest.TestCase):
    def test_alignment_clock_and_socket_visibility(self):
        durations = [[20, 60], [30, 10]]
        self.assertEqual(run.timeline(durations, [{"a": 0, "b": 0}]), [
            {"a": 0, "b": 0, "start_ms": 0, "duration_ms": 20},
            {"a": 1, "b": 0, "start_ms": 20, "duration_ms": 40},
            {"a": 1, "b": 1, "start_ms": 60, "duration_ms": 20},
        ])
        anchored = run.timeline(durations, [{"a": 0, "b": 1}])
        self.assertEqual(anchored[0], {"a": 0, "b": 0, "start_ms": 0, "duration_ms": 30})
        with self.assertRaisesRegex(ValueError, "^Contact outside source clip$"):
            run.timeline(durations, [{"a": 2, "b": 0}])
        doc = {"frames": [{"pivot": [.25, .5]}, {}, {}], "timeline": {"durations_ms": [10, 20, 10]},
               "sockets": {"tip": [{"x": .5, "y": .25}, {"x": .5, "y": .25, "visible": False}, None]}}
        cells = [Image.new("RGBA", (12, 8))] * 3
        with patch.object(run, "load", return_value=(doc, cells, None)):
            actor = run.Actor("fixture", Path)
        self.assertEqual(actor.root(0).tolist(), [3, 4])
        self.assertEqual(actor.root(1).tolist(), [0, 0])
        self.assertEqual(actor.point(0, "tip").tolist(), [6, 2])
        with patch.object(run, "load", return_value=(doc, cells[:1], None)):
            self.assertEqual(run.Actor("fixture", Path).size, (12, 8))
        for frame, socket in ((1, "tip"), (2, "tip"), (0, "unknown")):
            with self.subTest(frame=frame, socket=socket), self.assertRaisesRegex(
                ValueError, f"^Missing or invisible socket {socket} on frame {frame}$",
            ):
                actor.point(frame, socket)

    def test_bake_publishes_registered_sheets_with_inclusive_overlap(self):
        import numpy as np

        def actor(size, color):
            cell = Image.new("RGBA", size, (*color, 128))
            return SimpleNamespace(size=size, cells=[cell], root=lambda i: np.array([1, 0]))

        actors = [actor((2, 2), (255, 0, 0)), actor((2, 1), (0, 0, 255))]
        frames = [{"a": 0, "b": 0} for _ in range(3)]
        offsets = np.array([[(0, 0), (2, 1)], [(1, 1), (0, 0)], [(0, 1), (1, 2)]])
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            run.bake(dest, frames, actors, offsets, 128)
            self.assertEqual([f["rect"] for f in frames], [[0, 0, 4, 3], [4, 0, 4, 3], [0, 3, 4, 3]])
            self.assertEqual([f["a_root_px"] for f in frames], [[1, 0], [2, 1], [1, 1]])
            self.assertEqual([f["overlap_px"] for f in frames], [0, 0, 1])
            with Image.open(dest / "preview.png") as preview, Image.open(dest / "a.png") as left, Image.open(dest / "b.png") as right:
                self.assertEqual(preview.size, (8, 6))
                self.assertEqual(preview.tobytes(), Image.alpha_composite(left, right).tobytes())

    def test_measure_flags_a_missing_interval_or_mismatched_duration(self):
        contact = {"a": 0, "b": 0, "points": [[[0, 0], [0, 0]]]}
        step = {"contacts": [contact]}
        frame = {"a": 0, "b": 0, "start_ms": 0, "duration_ms": 1, "gaps_px": [0], "overlap_px": 0}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            for change in ({"duration_ms": 0}, {"start_ms": 1}):
                with self.subTest(change=change):
                    path.write_text(json.dumps({"keys": [{**frame, **change}], "duration_ms": 1}))
                    self.assertEqual(run.measure(step, path), {"synchronized": False})
            path.write_text(json.dumps({"keys": [frame], "duration_ms": 2}))
            self.assertEqual(run.measure(step, path), {"synchronized": False, "gap_px": 0, "overlap_px": 0})
    def test_plan_checks_shared_contact_syntax_and_advancement(self):
        from capabilities.pairedanim import plan

        contact = {"a": 0, "b": 0, "points": [["Palm", [0, 1]], [[1, 0], "Grip"]]}
        plan.validate({"contacts": [contact, {**contact, "b": 1}]})
        plan.validate({"contacts": [contact, {**contact, "a": 1}]})
        frames = "^Contact frame pairs must advance in order without repeats$"
        point = r"^Use socket names or normalized \[x, y\] points$"
        for contacts, diagnostic in (
            ([], "^Supply at least one shared contact$"),
            ([{"a": 0, "b": 0}], "^Each contact needs a, b and points$"),
            ([{**contact, "a": -1}], frames),
            ([{**contact, "a": 1}, contact], frames),
            ([contact, contact], frames),
            ([{**contact, "points": []}], "^Supply one or more pairs of contact points$"),
            ([{**contact, "points": (["Palm", "Grip"],)}], "^Supply one or more pairs of contact points$"),
            ([{**contact, "points": [["Palm"]]}], "^Each contact needs one point per clip$"),
            ([{**contact, "points": [("Palm", "Grip")]}], "^Each contact needs one point per clip$"),
            ([{**contact, "points": [["Palm", " "]]}], point),
            ([{**contact, "points": [["Palm", (0, 1)]]}], point),
            ([{**contact, "points": [["Palm", [0, 1.5]]]}], point),
            ([{**contact, "points": [["Palm", ["1", 0]]]}], point),
            ([{**contact, "points": [["Palm", [0, float("nan")]]]}], point),
        ):
            with self.subTest(contacts=contacts), self.assertRaisesRegex(ValueError, diagnostic):
                plan.validate({"contacts": contacts})

    def test_ordered_warp_and_contacts(self):
        contacts = [{"a": 1, "b": 0, "points": [["tip", [.25, .5]]]},
                    {"a": 2, "b": 1, "points": [[[.25, .5], [.25, .5]], [[.75, .5], [.25, .5]]]}]
        with self.assertRaisesRegex(ValueError, "advance"):
            plan.validate({"contacts": contacts[::-1]})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.new("RGBA", (48, 12))
            for i in range(3):
                ImageDraw.Draw(image).rectangle((16*i+4, 4, 16*i+11, 7), fill="cyan")
            image.save(root / "in.png")
            doc = dict(schema="artpipe.animmeta.v1", size=image.size, image="in.png",
                       frames=[dict(rect=[16*i, 0, 16, 12], pivot=[.5, .5]) for i in range(3)],
                       timeline={"durations_ms": [30, 70, 50]},
                       sockets={"tip": [None, dict(x=.75, y=.5), None]})
            path = root / "in.json"
            path.write_text(json.dumps(doc))
            step = dict(a=path, b=path, contacts=contacts, alpha=1)
            plan.validate(step)
            out = run.run(step, root, Path, None)
            data = json.loads(out.read_text())
            self.assertEqual((data["schema"], data["a"], data["b"]), ("artpipe.pair.v1", "a.png", "b.png"))
            self.assertEqual(data["duration_ms"], 220)
            self.assertEqual(run.measure(step, out), dict(synchronized=True, gap_px=4, overlap_px=16))
            self.assertEqual(data["keys"][1]["relative_root_px"], [8, 0])
            self.assertEqual(data["keys"][1]["gaps_px"], [0])
            for side in "ab":
                self.assertEqual({k[side] for k in data["keys"]}, {0, 1, 2})
                with Image.open(root / f"{side}.png") as sheet:
                    self.assertEqual(sheet.getchannel("A").histogram()[255], len(data["keys"])*32)
