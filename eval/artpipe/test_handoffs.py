import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import handoffs


class HandoffTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def sheet(self, name, doc):
        (self.root / name).write_text(json.dumps(doc), encoding="utf-8")
        return name

    def test_png_header_preserves_dimensions_depth_and_channel_mode_without_decoding(self):
        for mode, size in [("L", (9, 12)), ("I;16", (8, 15)), ("RGB", (13, 7)), ("RGBA", (6, 3)), ("P", (11, 5))]:
            path = self.root / (mode.replace(";", "") + ".png")
            Image.new(mode, size).save(path)
            path.write_bytes(path.read_bytes()[:26])
            with self.subTest(mode=mode):
                self.assertEqual(handoffs.Inputs({}, self.root.joinpath).image(path.name), (size, None if mode == "P" else mode))
        (self.root / "text.bin").write_bytes(b"opaque data")
        self.assertEqual(handoffs.Inputs({}, self.root.joinpath).image("text.bin"), (None, None))

    def test_reference_artifacts_use_resolved_paths_or_virtual_producer_facts(self):
        image = self.root / "rgba.png"
        Image.new("RGBA", (12, 7)).save(image)
        local = Mock(side_effect=self.root.joinpath)
        used = {
            "first": {"resolved": {"@first/paint.png": image}},
            "normals": {"step": {"kind": "normalmap", "input": "@first/paint.png"}},
            "lights": {"step": {"kind": "litsprite", "input": ["rgba.png", "ignored.png"]}},
        }
        inputs = handoffs.Inputs(used, local)
        self.assertIs(inputs.source("@first/paint.png"), used["first"])
        self.assertEqual(inputs.image("@first/paint.png"), ((12, 7), "RGBA"))
        self.assertEqual(inputs.image("@normals/output"), ((12, 7), "RGB"))
        self.assertEqual(inputs.image("@lights/normal"), ((12, 7), "RGBA"))
        self.assertIsNone(inputs.path("$declared"))
        self.assertEqual(inputs.image("@missing/image"), (None, None))
        self.assertEqual(inputs.source("rgba.png"), {})
        local.assert_called_once_with("rgba.png")

    def test_sheet_layout_reports_frame_count_and_incompatible_packing_details(self):
        files = self.root / "pngs"
        files.mkdir()
        for name in ("0.png", "2.png", "a.jpg"):
            (files / name).touch()
        inputs = handoffs.Inputs({}, self.root.joinpath)
        self.assertEqual(inputs.sheet("pngs"), (2, set()))
        self.assertEqual(inputs.sheet(self.sheet("numeric.json", {"frames": 7})), (7, set()))
        self.assertEqual(inputs.sheet(self.sheet("legacy.json", {"uvs": [[0, 1], [1, 2]], "count": 5})), (2, set()))
        self.assertEqual(inputs.sheet(self.sheet("only-count.json", {"count": 4})), (4, set()))
        self.assertEqual(inputs.sheet(self.sheet("empty.json", {})), (None, set()))
        self.assertEqual(inputs.sheet("pngs/a.jpg"), (None, set()))
        for doc, expected in [
            ({"frames": [{"rotated": True}, {"trimmed": True}], "meta": {"pages": [1, 2]}, "source_offsets": [0]},
             (2, {"rotated", "trimmed", "multiple pages", "trim"})),
            ({"frames": [None, None], "page_indices": [0, 1]}, (2, {"multiple pages"})),
            ({"pages": ["page1.png", "page2.png"], "trimmed": [False, True], "count": 2}, (2, {"trimmed", "multiple pages"})),
            ({"meta": {"pages": ["page1.png"]}, "page_indices": [0]}, (None, set())),
        ]:
            with self.subTest(doc=doc):
                self.assertEqual(inputs.sheet(self.sheet("packed.JSON", doc)), expected)
        with self.assertRaisesRegex(ValueError, r"^bad\.json must contain a sheet object$"):
            inputs.sheet(self.sheet("bad.json", ["not an object"]))

    def test_virtual_sheet_tracks_source_specific_packing_and_counts(self):
        steps = {
            "mixed": {"kind": "mapatlas", "step": {"trim": False, "allow_rotation": True}},
            "packed": {"kind": "atlaspack", "step": {}},
            "flipbook": {"kind": "flipbook", "step": {"frames": ["a", "b", "c"]}},
            "atlas": {"kind": "atlas", "step": {"input": "@flipbook"}},
            "meta": {"kind": "animmeta", "step": {"input": "$unset", "target": "@atlas"}},
            "socket": {"kind": "sockettrack", "step": {"input": "@meta"}},
        }
        for i, kind in enumerate(("particles", "animate", "vfx3d", "cutoutrig", "video"), 5):
            steps[kind] = {"kind": kind, "count": i}
        inputs = handoffs.Inputs(steps, self.root.joinpath)
        self.assertEqual(inputs.sheet("@mixed"), (None, {"rotation"}))
        self.assertEqual(inputs.sheet("@packed"), (None, {"trim"}))
        self.assertEqual(inputs.sheet("@socket"), (3, set()))
        for i, kind in enumerate(("particles", "animate", "vfx3d", "cutoutrig", "video"), 5):
            self.assertEqual(inputs.sheet("@" + kind), (i, set()))
        self.assertEqual(inputs.sheet("$unknown"), (None, set()))

    def test_validation_checks_mapped_frames_events_tags_sockets_and_duration_lengths(self):
        source = self.sheet("source.json", {"frames": 7})
        target = self.sheet("target.json", {"frames": [{}, {}, {}]})
        base = {"kind": "animmeta", "input": source, "target": target}
        self.assertIsNone(handoffs.validate(base | {
            "frame_map": [{"source": 5}, None, 0], "events": [{"frame": 2}], "frame_tags": [{"to": 2}],
            "clips": [{"to": 1}], "durations_ms": [10, 20, 30], "sockets": {"hand": [[], [], []]},
        }, {}, self.root.joinpath))
        for changes, message in [
            ({"frame_map": [0, {"source": 7}, 1]}, "frame_map source 7 outside 7 frames"),
            ({"clips": [{"to": 3}]}, "Clip ends beyond 3 frames"),
            ({"frame_tags": [{"to": 3}]}, "Clip ends beyond 3 frames"),
            ({"events": [{"frame": 3}]}, "events outside 3 frames"),
            ({"frame_map": [0, 1]}, "frame_map needs one value per frame (3)"),
            ({"durations_ms": [10, 20]}, "durations_ms needs one value per frame (3)"),
            ({"root_motion": [1, 2]}, "root_motion needs one value per frame (3)"),
            ({"sockets": {"hand": [[1], [2]]}}, "sockets.hand needs one value per frame (3)"),
            ({"hitboxes": {"head": [[1], [2]]}}, "hitboxes.head needs one value per frame (3)"),
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError) as raised:
                handoffs.validate(base | changes, {}, self.root.joinpath)
            self.assertEqual(str(raised.exception), message)
        with self.assertRaisesRegex(ValueError, "frame_map source 7 outside 7 frames"):
            handoffs.validate(dict(kind="animmeta", input=source, frame_map=[7]*7), {}, self.root.joinpath)
        for kind in ("atlas", "atlaspack"):
            with self.assertRaisesRegex(ValueError, "expected one duration per frame"):
                handoffs.validate({"kind": kind, "input": target, "durations_ms": [10]}, {}, self.root.joinpath)
            self.assertIsNone(handoffs.validate({"kind": kind, "input": "$unknown", "durations_ms": [10]}, {}, self.root.joinpath))
            self.assertIsNone(handoffs.validate({"kind": kind, "input": target}, {}, self.root.joinpath))

    def test_export_accepts_reconstructable_sheets_and_plugins_receive_input_facts(self):
        packed = self.sheet("packed.json", {"frames": [{"rotated": True, "trimmed": True}], "page_indices": [1]})
        self.assertIsNone(handoffs.validate({"kind": "animexport", "input": packed}, {}, self.root.joinpath))
        self.assertIsNone(handoffs.validate({"kind": "animmeta", "input": packed}, {}, self.root.joinpath))
        step = {"kind": "custom", "input": packed}
        with (
            patch.dict(handoffs.registry.PLUGINS, {"custom": {}}),
            patch.object(handoffs.registry, "hook", return_value=Mock()) as hook,
        ):
            handoffs.validate(step, {}, self.root.joinpath)
        hook.assert_called_once_with("custom", "check_inputs")
        self.assertEqual(hook.return_value.call_args.args[0], step)
        self.assertEqual(hook.return_value.call_args.args[1].sheet(packed), (1, {"multiple pages", "rotated", "trimmed"}))
