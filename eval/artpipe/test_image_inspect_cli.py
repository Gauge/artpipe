"""Test inspection CLI parsing and dispatch without loading inference."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import image_inspect


class ImageInspectCLI(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser(prog="art")
        commands = self.parser.add_subparsers(dest="command", required=True)
        image_inspect.add_parser(commands)
        self.help = commands.choices["inspect"].format_help()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.pic = self.root / "one.png"
        self.other = self.root / "two.png"
        self.pic.touch()
        self.other.touch()

    def dispatch(self, *args):
        return image_inspect.dispatch(self.parser.parse_args(["inspect", *(str(arg) for arg in args)]))

    def test_help_lists_intent_and_all_named_regions(self):
        help_text = " ".join(self.help.split())
        for description in (
            "one or more image files (2+ ranks candidates)",
            "list every check with what it answers, output fields, CPU/GPU cost, and reliability",
            "apply the same --crop to --ref as well",
            "requested pose note (e.g. 'A-pose' or 'T-pose')",
            "optional counted last-resort VLM question (vlm_client)",
            "return only pass/fail verdicts, failures, reasons, and candidate ranks",
        ):
            self.assertIn(description, help_text)
        checks = SimpleNamespace(CATALOG={"fast": "fixture"}, RELIABILITY_CORPUS={"cases": 2})
        diag = SimpleNamespace(catalogue=lambda: ["geometry"], DEFAULT_GROUPS=["geometry"])
        with patch.dict(sys.modules, {"inspect_checks": checks, "fastdiag": diag}):
            path = self.root / "new/list.json"
            report = self.dispatch("--list", "--out", path)
        self.assertEqual(report, {
            "ok": True, "schema": "artpipe.inspect/1", "checks": {"fast": "fixture"},
            "reliability_corpus": {"cases": 2},
            "regions": ["figure", "head", "face", "torso", "l_hand", "r_hand", "lower", "feet"],
            "diag_groups": ["geometry"], "diag_default": ["geometry"],
        })
        self.assertEqual(path.read_text(), json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    def test_vision_dispatch_and_findings_are_check_verdicts(self):
        import visual_review

        checks = SimpleNamespace(inspect_images=Mock(return_value={"ok": True}))
        with patch.dict(sys.modules, {"inspect_checks": checks}):
            self.dispatch(self.pic, "--vision")
        self.assertEqual(checks.inspect_images.call_args.kwargs["checks"], ["vision"])
        self.assertEqual(checks.inspect_images.call_args.kwargs["vision_mode"], "accurate")
        with patch.dict(sys.modules, {"inspect_checks": checks}):
            self.dispatch(self.pic, "--vision-mode", "fast")
        self.assertEqual(checks.inspect_images.call_args.kwargs["vision_mode"], "fast")
        rows = [{"location": "bottom right", "kind": "text", "evidence": "Small garbled signature"}]
        self.assertFalse(visual_review.assess(json.dumps({"findings": rows}))["pass"])
        self.assertTrue(visual_review.assess('{"findings":[]}')["pass"])
        self.assertFalse(visual_review.assess('{"findings":"uncertain"}')["pass"])

    def test_batch_dispatch_preserves_defaults_and_writes_utf8_json_to_subdirectory(self):
        batch = self.root / "batch.json"
        report = {"ok": True, "title": "Deuxième", "rows": [{"passed": True}]}
        strings = {"items": [{"image": "fixture.png"}]}
        batch.write_text(json.dumps(strings))
        checks = SimpleNamespace(inspect_batch=Mock(return_value=report))
        with patch.dict(sys.modules, {"inspect_checks": checks}):
            first = self.root / "outer" / "inner" / "batch-results.json"
            self.assertEqual(self.dispatch("--batch", batch, "--ref", self.pic, "--brief", "brief.json",
                                           "--short", "--out", first), report)
            self.assertEqual(first.read_bytes(), (json.dumps(report, indent=1, ensure_ascii=False) + "\n").encode())
            checks.inspect_batch.assert_called_once_with(
                strings, default_ref=str(self.pic), default_brief="brief.json", default_checks=None,
                short=True, device="cpu",
            )
            self.assertEqual(self.dispatch("--batch", batch, "--checks", "fast", "--out", first), report)
            self.assertEqual(checks.inspect_batch.call_args.kwargs["default_checks"], ["fast"])

    def test_validates_image_mask_and_anchor_before_inspection(self):
        missing = self.root / "missing.png"
        checks = SimpleNamespace(inspect_images=Mock())
        with patch.dict(sys.modules, {"inspect_checks": checks}):
            for args, error, message in (
                ([missing], FileNotFoundError, f"Image not found: {missing}"),
                ([self.pic, "--mask", missing], FileNotFoundError, f"Mask image not found: {missing}"),
                ([self.pic, "--anchor", "45"], ValueError, "--anchor expects YAW=IMAGE, got '45'"),
                ([self.pic, "--anchor", f"45={missing}"], FileNotFoundError, f"Anchor image not found: {missing}"),
            ):
                with self.subTest(args=args), self.assertRaises(error) as failure:
                    self.dispatch(*args)
                self.assertEqual(str(failure.exception), message)
        checks.inspect_images.assert_not_called()

    def test_single_dispatch_passes_anchor_crop_and_optional_items(self):
        report = {"ok": True, "rows": ["passé"]}
        checks = SimpleNamespace(inspect_images=Mock(return_value=report))
        with patch.dict(sys.modules, {"inspect_checks": checks}):
            out = self.root / "existing.json"
            self.assertEqual(self.dispatch(self.pic, "--image", self.other, "--ref", self.pic,
                                           "--anchor", f"45={self.other}", "--mask", self.other,
                                           "--crop", "torso", "--crop-ref", "--out", out), report)
            checks.inspect_images.assert_called_once_with(
                [str(self.pic), str(self.other)], ref=str(self.pic), brief=None, checks=None, crop="torso",
                crop_ref=True, yaw=None, pose=None, mask=str(self.other), anchors={"45": str(self.other)},
                items=None, prompt=None, ask=None, short=False, device="cpu",
            )
        self.assertEqual(out.read_bytes(), (json.dumps(report, indent=1, ensure_ascii=False) + "\n").encode())
