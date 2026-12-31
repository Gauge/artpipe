"""Regression tests for vid2sheet anchor defaults and result reporting."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
from video_fixtures import ClipFixture

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import contract
import main
import runs
import vid2sheet


def no_render(*args):
    raise AssertionError("unexpected GPU request")


class Vid2SheetAnchorTests(ClipFixture, unittest.TestCase):
    def extract(self, path, name="out", render=no_render, **settings):
        job = {"kind": "vid2sheet", "input": str(path), "fps": 8, **settings}
        return vid2sheet.vid2sheet(job, self.folder(name), Path, render)

    def sequence(self, name, sizes):
        folder = self.folder(name)
        for i, size in enumerate(sizes):
            frame = Image.new("RGB", size, (0, 255, 0))
            frame.paste((120, 80, 60), (8, 8, 28, 48))
            frame.save(folder / f"{i}.png")
        return folder

    def run_job(self, job):
        with (
            mock.patch.object(main, "ROOT", self.root),
            mock.patch.object(main, "OUT", self.root / "output/artpipe"),
            mock.patch("execution.fingerprint", return_value={}),
            mock.patch.object(main, "api", side_effect=AssertionError("unexpected server request")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            return main.run(job)

    def test_variable_size_key_without_anchor_uses_bottom_center(self):
        path = self.extract(self.sequence("variable-key", ((64, 64), (72, 64))),
                            "variable-key-out", alpha="key", key="#00ff00", tolerance=0.1, padding=0)
        meta = json.loads(path.read_text())
        self.assertEqual(meta["count"], 2)
        self.assertEqual(meta["anchor_mode"], "bottom-center")

    def test_explicit_fixed_still_rejects_variable_size_key(self):
        with self.assertRaisesRegex(ValueError, "^fixed anchor requires equal-size frames$"):
            self.extract(self.sequence("explicit-fixed", ((64, 64), (72, 64))),
                         "explicit-fixed-out", alpha="key", key="#00ff00", tolerance=0.1,
                         padding=0, anchor="fixed")

    def test_equal_size_key_without_anchor_uses_fixed(self):
        path = self.extract(self.sequence("equal-key", ((64, 64), (64, 64))),
                            "equal-key-out", alpha="key", key="#00ff00", tolerance=0.1, padding=0)
        self.assertEqual(json.loads(path.read_text())["anchor_mode"], "fixed")

    def test_additive_variable_size_without_anchor_stays_centroid(self):
        path = self.extract(self.sequence("variable-max", ((64, 64), (72, 64))),
                            "variable-max-out", alpha="max", padding=0)
        self.assertEqual(json.loads(path.read_text())["anchor_mode"], "centroid")

    def test_describe_names_the_anchor_default(self):
        default = contract.describe()["vid2sheet"]["defaults"]["anchor"]
        for word in ("centroid", "luma", "max", "fixed", "bottom-center", "equal-size"):
            self.assertIn(word, default)

    def test_step_result_names_the_chosen_anchor_mode(self):
        self.sequence("step-input", ((64, 64), (64, 64)))
        result = self.run_job({"steps": [{
            "id": "clip", "kind": "vid2sheet", "input": "step-input", "fps": 8,
            "alpha": "key", "key": "#00ff00", "tolerance": 0.1, "padding": 0,
        }]})
        self.assertTrue(result["ok"], result)
        record = runs.Run(self.root, result["manifest"], home=self.root)
        self.assertEqual(record.done["clip"]["result"]["anchor_mode"], "fixed")

    def test_variable_size_matte_without_anchor_uses_bottom_center(self):
        sizes = ((64, 64), (72, 64))
        sequence = self.sequence("variable-matte", sizes)
        cuts = []
        for i, size in enumerate(sizes):
            cut = Image.new("RGBA", size)
            cut.paste("white", (8, 8, 28, 48))
            path = self.root / f"matte-cut-{i}.png"
            cut.save(path)
            cuts.append(path)
        path = self.extract(sequence, "variable-matte-out", alpha="matte", render=mock.Mock(side_effect=cuts),
                            clean_haze=False, padding=0)
        self.assertEqual(json.loads(path.read_text())["anchor_mode"], "bottom-center")


if __name__ == "__main__":
    unittest.main()
