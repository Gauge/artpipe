"""Portable relink and recovery checks on disposable, real links."""
import json
import os
import unittest
from unittest import mock

from test_portable import PortableFixture
import portable


class RelinkTests(PortableFixture):
    def test_model_scope_atomic_apply_and_undo(self):
        link = self.models / "checkpoints"
        link.symlink_to(self.weight.parent)
        other = self.root / "input"
        other.symlink_to(self.weight)
        before = os.readlink(link)
        replace = os.replace

        def atomic_swap(temp, path):
            self.assertTrue(temp.is_symlink())
            self.assertEqual(path, link)
            self.assertEqual(temp.parent, path.parent)
            self.assertEqual(os.readlink(path), before)
            self.assertTrue(temp.samefile(path))
            self.assertEqual(len(list((self.root / "data/artpipe").glob("relink-*.json"))), 1)
            replace(temp, path)

        with mock.patch.object(portable.os, "replace", side_effect=atomic_swap) as swap:
            result = self.run_command("--audit", "--models-only", "--apply")
        swap.assert_called_once()
        self.assertEqual(result["changed"], 1)
        record = result["undo_record"]
        self.assertEqual((self.root / record).parent, self.root / "data/artpipe")
        self.assertEqual(json.loads((self.root / record).read_text())["links"][0]["target"], before)
        self.assertEqual(os.readlink(link), "../../models/checkpoints")
        self.assertEqual((link / self.weight.name).read_bytes(), b"fixture")
        self.assertEqual(os.readlink(other), str(self.weight))
        self.assertEqual(self.run_command("--audit", "--models-only", "--apply")["changed"], 0)
        self.assertEqual(self.run_command("--undo", record)["planned"], 1)
        self.assertEqual(os.readlink(link), "../../models/checkpoints")
        self.assertEqual(self.run_command("--undo", record, "--apply")["changed"], 1)
        self.assertEqual(os.readlink(link), before)
        self.assertEqual(self.run_command("--undo", record, "--apply")["changed"], 0)
        self.assertEqual(list(self.models.glob(".artpipe-*")), [])

    def test_only_safe_absolute_targets_change_and_aliases_survive(self):
        (self.root / "out").symlink_to(self.outside)
        (self.outside / "back").symlink_to(self.weight)
        (self.root / "escape").symlink_to(self.root / "out")
        (self.root / "returns").symlink_to(self.outside / "back")
        (self.root / "broken").symlink_to(self.root / "none")
        (self.root / "alias").symlink_to("models")
        (self.root / "through").symlink_to(self.root / "alias/checkpoints")
        originals = {n: os.readlink(self.root / n) for n in ("out", "escape", "returns", "broken", "alias")}
        result = portable.audit(self.root, apply=True)
        self.assertEqual(result["changed"], 1)
        self.assertEqual(os.readlink(self.root / "through"), "alias/checkpoints")
        for name, target in originals.items():
            self.assertEqual(os.readlink(self.root / name), target)
        self.assertEqual(self.weight.read_bytes(), b"fixture")

    def test_relocation_preserves_file_and_directory_links(self):
        (self.models / "checkpoints").symlink_to(self.weight.parent)
        (self.root / "file").symlink_to(self.weight)
        (self.root / "alias").symlink_to("models/checkpoints")
        (self.root / "parent").symlink_to(self.root / "alias/..")
        result = self.run_command("--audit", "--apply")
        self.assertEqual(result["changed"], 3)
        moved = self.root.rename(self.root.with_name("relocated"))
        self.assertEqual((moved / "file").read_bytes(), b"fixture")
        self.assertTrue((moved / "parent").samefile(moved / "models"))
        self.assertTrue((moved / "comfyui/models/checkpoints/model.safetensors").samefile(moved / "file"))
        self.assertEqual(portable.audit(moved)["counts"]["relative-ok"], 4)
        with self.assertRaisesRegex(ValueError, "different root"):
            portable.undo(moved, result["undo_record"], apply=True)

    def test_failed_rename_leaves_record_and_no_temp_link(self):
        for name in ("a", "b"):
            (self.root / name).symlink_to(self.weight)
        replace = os.replace

        def fail_second(temp, path):
            if path.name == "b":
                raise OSError("simulated interruption")
            replace(temp, path)

        with mock.patch.object(portable.os, "replace", side_effect=fail_second):
            with self.assertRaisesRegex(ValueError, "undo record data/artpipe/relink-"):
                portable.audit(self.root, apply=True)
        self.assertEqual(os.readlink(self.root / "b"), str(self.weight))
        self.assertFalse(os.path.isabs(os.readlink(self.root / "a")))
        self.assertEqual(list(self.root.glob(".artpipe-*")), [])
        record, = (self.root / "data/artpipe").glob("relink-*.json")
        self.assertEqual(portable.undo(self.root, record, apply=True)["changed"], 1)
        self.assertEqual(os.readlink(self.root / "a"), str(self.weight))

    def test_refuse_changed_destination_before_replacing(self):
        link = self.root / "link"
        link.symlink_to(self.weight)
        save = portable._save

        def replace_after_audit(root, changes):
            record = save(root, changes)
            link.unlink()
            link.write_bytes(b"preserve")
            return record

        with mock.patch.object(portable, "_save", side_effect=replace_after_audit):
            with self.assertRaisesRegex(ValueError, "Invalid link path"):
                portable.audit(self.root, apply=True)
        self.assertEqual(link.read_bytes(), b"preserve")

    def test_undo_preflight_refuses_changed_link_or_record(self):
        for name in ("a", "b"):
            (self.root / name).symlink_to(self.weight)
        record = self.root / portable.audit(self.root, apply=True)["undo_record"]
        (self.root / "b").unlink()
        (self.root / "b").symlink_to("elsewhere")
        with self.assertRaisesRegex(ValueError, "Link changed"):
            portable.undo(self.root, record, apply=True)
        self.assertFalse(os.path.isabs(os.readlink(self.root / "a")))
        self.assertEqual(os.readlink(self.root / "b"), "elsewhere")
        record.write_text(record.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "Modified undo record"):
            portable.undo(self.root, record, apply=True)
        with self.assertRaisesRegex(ValueError, "Expected a project relink record"):
            portable.undo(self.root, self.outside / record.name, apply=True)

    def test_redirected_record_folder_or_link_parent_is_rejected(self):
        link = self.models / "link"
        link.symlink_to(self.weight)
        (self.root / "data").symlink_to(self.outside)
        with self.assertRaisesRegex(ValueError, "Invalid undo directory"):
            portable.audit(self.root, apply=True)
        self.assertEqual(list(self.outside.iterdir()), [])
        self.assertEqual(os.readlink(link), str(self.weight))
        (self.root / "data").unlink()
        record = portable.audit(self.root, apply=True)["undo_record"]
        parent = self.root / "moved"
        self.models.rename(parent)
        self.models.symlink_to(parent)
        with self.assertRaisesRegex(ValueError, "Invalid link path"):
            portable.undo(self.root, record, apply=True)
        self.assertEqual(os.readlink(parent / "link"), "../../models/checkpoints/model.safetensors")


if __name__ == "__main__":
    unittest.main()
