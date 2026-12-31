"""Regression tests for compose's OpenRaster-only unpack contract."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import main  # noqa: E402
from capabilities.compose import plan as cap_plan  # noqa: E402
from capabilities.compose import run as cap_run  # noqa: E402


class ComposeUnpackContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.layout = self.root / "layout.json"
        self.layout.write_text(
            json.dumps({"size": [1, 1], "layers": [{"image": "pixel.png"}]}), encoding="utf-8"
        )
        Image.new("RGBA", (1, 1), (1, 2, 3, 255)).save(self.root / "pixel.png")
        self.ora = self.root / "foo.ora"
        self.ora.write_bytes(b"planning does not decode this archive")

    def validate(self, step, slots=None):
        with patch.object(main, "local", self.root.joinpath):
            return main.validate({"steps": [{"id": "u", "kind": "compose", **step}]}, slots=slots)

    def test_json_unpack_is_rejected_and_not_declared(self):
        for source in (str(self.layout), "image.png", "archive.txt"):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "unpack requires input pointing to an .ora file"):
                    cap_plan.validate({"input": source, "unpack": True})
        step = {"input": str(self.layout), "unpack": True}
        outputs = cap_plan.outputs(step)
        self.assertNotIn("layers", outputs)
        self.assertNotIn("roundtrip.json", outputs)
        with self.assertRaisesRegex(ValueError, "unpack requires input pointing to an .ora file"):
            self.validate(step, slots={})
        with self.assertRaisesRegex(ValueError, "unpack requires input pointing to an .ora file"):
            cap_run.run(step, self.root / "run", Path, None)
        with self.assertRaisesRegex(ValueError, "unpack requires input pointing to an .ora file"):
            cap_run.run({"layers": ["pixel.png"], "unpack": True}, self.root / "run", Path, None)

    def test_ora_and_symbolic_unpack_inputs_remain_valid(self):
        for source in ("archive.ora", "@source/layers.ora", "$ora"):
            with self.subTest(source=source):
                step = {"input": source, "unpack": True}
                cap_plan.validate(step)
                self.assertTrue({"layers", "roundtrip.json"} <= cap_plan.outputs(step).keys())
        for slots in ({}, {"ora": "foo.ora"}):
            with self.subTest(slots=slots):
                result = self.validate({"input": "$ora", "unpack": True}, slots)
                self.assertEqual(result["steps"][0]["input"], "$ora")
        self.validate({"input": str(self.ora), "unpack": True}, slots={})

        steps = [
            {"id": "source", "kind": "compose", "layers": ["$image"]},
            {"id": "u", "kind": "compose", "input": "@source/layers.ora", "unpack": True},
        ]
        with patch.object(main, "local", self.root.joinpath):
            main.validate({"steps": steps}, slots={"image": ["image"]})

    def test_json_slot_and_step_bindings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, r"Conflicting types for \$ora.*ora"):
            self.validate({"input": "$ora", "unpack": True}, {"ora": "layout.json"})

        for source in ("layout.json", "foo.ora"):
            with self.subTest(source=source):
                doc = {"steps": [{"id": "u", "kind": "compose", "input": "$ora", "unpack": True}]}
                bound = main.bind_inputs(doc, json.dumps({"ora": source}))
                with patch.object(main, "local", self.root.joinpath):
                    if source == "layout.json":
                        with self.assertRaisesRegex(ValueError, "unpack requires input pointing to an .ora file"):
                            main.validate(bound)
                    else:
                        result = main.validate(bound)
                        self.assertEqual(result["steps"][0]["input"], "foo.ora")

        steps = [
            {"id": "source", "kind": "compose", "layers": ["$image"]},
            {"id": "u", "kind": "compose", "input": "@source/layout.json", "unpack": True},
        ]
        with patch.object(main, "local", self.root.joinpath):
            with self.assertRaisesRegex(ValueError, r"@source/layout.json gives .*expected .*ora"):
                main.validate({"steps": steps}, slots={"image": ["image"]})


if __name__ == "__main__":
    unittest.main()
