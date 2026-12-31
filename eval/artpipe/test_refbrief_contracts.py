"""Exact reference brief validation, editing and command responses."""
import argparse
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import refbrief


class RefbriefContracts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = Path(scratch.name)
        refbrief.init(self.dir, name="fixture")
        self.image = self.dir / "!An Outfit!.png"
        Image.new("RGBA", (4, 6), (31, 43, 97, 255)).save(self.image)

    def test_add_normalizes_id_and_keeps_explicit_reference_and_roles(self):
        parsed = refbrief.parse_role({"role": "accessories", "ref": "source-b"}, "source-a", 0)
        self.assertEqual(parsed["ref"], "source-b")
        result = refbrief.add(self.dir, self.image, note="Check the jacket", roles=["outfit", "outfit"])
        self.assertEqual(result, {"ok": True, "reference": "an-outfit",
                                  "roles": ["an-outfit-outfit", "an-outfit-outfit-1"]})
        doc = refbrief.load(self.dir)
        record = doc["references"]["an-outfit"]
        self.assertEqual((record["file"], record["size"]), ("references/an-outfit.png", [4, 6]))
        self.assertEqual((self.dir / record["file"]).read_bytes(), self.image.read_bytes())

    def test_validation_names_duplicate_roles_unknown_refs_and_answer_views(self):
        result = refbrief.add(self.dir, self.image, note="Front view", ref_id="sample", roles=["outfit"])
        doc = refbrief.load(self.dir)
        self.assertEqual(result["roles"], ["sample-outfit"])
        role, = doc["roles"]
        doc["roles"].extend([dict(role), dict(role, id="missing-role", ref="unknown")])
        doc["references"]["sample"]["views"] = {"front": {}}
        doc["answer_keys"] = [{"ref": "sample", "view": "left"}]
        problems = refbrief.validate(doc)
        self.assertIn("role ID sample-outfit is used twice", problems)
        self.assertIn("role missing-role: unknown reference 'unknown'", problems)
        self.assertIn("answer key: reference sample has no view 'left'", problems)
        self.assertIn("role sample-outfit uses sample/left, which is held out as an answer key", problems)
        doc["roles"][0]["view"] = "rear"
        self.assertIn("role sample-outfit: reference sample has no view 'rear' (views: front)", refbrief.validate(doc))

    def test_edit_moves_view_bindings_and_status_preserves_report_keys(self):
        refbrief.add(self.dir, self.image, note="Front view", ref_id="sample", roles=["outfit"])
        doc = refbrief.load(self.dir)
        doc["references"]["sample"]["views"] = {"front": {"label": "front"}}
        doc["roles"][0]["view"] = "front"
        doc["references"]["sample"]["flags"] = [{"severity": "warn", "detail": "fixture"}]
        refbrief.save(self.dir, doc)
        result = refbrief.edit(self.dir, "sample/front", {"name": "side", "label": "left"})
        self.assertTrue(result["ok"])
        role = refbrief.edit(self.dir, "sample-outfit", {"note": "Use the neckline"})
        self.assertEqual((role["ok"], role["role"]["note"]), (True, "Use the neckline"))
        status = refbrief.status(self.dir)
        self.assertEqual(status["references"], {"sample": {"views": ["side"], "note": "Front view"}})
        self.assertEqual(status["roles"], {"outfit": ["sample/side"]})
        self.assertEqual(status["flags"], [{"ref": "sample", "severity": "warn", "detail": "fixture"}])
        with self.assertRaisesRegex(ValueError, r"^Unknown roles \['missing'\]$"):
            refbrief.approve(self.dir, "reviewer", ["missing"])
        selected = refbrief.approve(self.dir, "reviewer", ["sample-outfit"])
        self.assertEqual(selected["approved_roles"], 1)

    def test_cli_fact_status_and_options_delegate_exactly(self):
        parser = argparse.ArgumentParser()
        commands = parser.add_subparsers()
        refbrief.add_parser(commands)
        cmds = commands.choices["brief"]
        actions = next(action.choices for action in cmds._actions if isinstance(action, argparse._SubParsersAction))
        self.assertIn("conflict topic, e.g. colour:hair", " ".join(actions["decide"].format_help().split()))
        install = Mock()
        with patch.dict(sys.modules, {"refbrief_steps": install}):
            parsed = parser.parse_args(["brief", "prepare", str(self.dir), "--max-cast", "4.5"])
            self.assertEqual(parsed.max_cast, 4.5)
        facts = parser.parse_args(["brief", "fact", str(self.dir), "The coat ends at the waist", "--source", "reviewer"])
        fact = refbrief.dispatch(facts)
        self.assertEqual(fact, {"ok": True, "facts": 1})
        self.assertEqual(refbrief.load(self.dir)["facts"], [{"text": "The coat ends at the waist", "source": "reviewer"}])
        approve = parser.parse_args(["brief", "approve", str(self.dir), "--reviewer", "reviewer", "--changes", "Review sleeve"])
        applied = refbrief.dispatch(approve)
        self.assertEqual((applied["approval"]["status"], applied["approval"]["changes"]), ("changes", "Review sleeve"))
        recolour = parser.parse_args(["brief", "recolour", str(self.dir), str(self.image),
                                     "--out", "render.png", "--mask", "mask.png"])
        self.assertEqual(recolour.mask, "mask.png")
        status = refbrief.dispatch(parser.parse_args(["brief", "status", str(self.dir)]))
        self.assertEqual((status["ok"], status["name"]), (True, "fixture"))
