"""Offline link audit, relink and recovery tests. Only touch temporary fixtures."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import portable


class PortableFixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / "data/artpipe/tmp")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "project"
        self.outside = self.root.with_name("project-elsewhere")
        self.outside.mkdir()
        self.models = self.root / "comfyui/models"
        self.models.mkdir(parents=True)
        self.weight = self.root / "models/checkpoints/model.safetensors"
        self.weight.parent.mkdir(parents=True)
        self.weight.write_bytes(b"fixture")
        parser = argparse.ArgumentParser()
        portable.add_parser(parser.add_subparsers(dest="command", required=True))
        self.parser = parser

    def run_command(self, *args):
        return portable.command(self.root, self.parser.parse_args(["portable", *args]))


class PortableTests(PortableFixture):
    def test_classes_and_no_directory_recursion(self):
        (self.root / "relative").symlink_to("models")
        (self.models / "checkpoints").symlink_to(self.weight.parent)
        (self.root / "outside").symlink_to(self.outside)
        (self.outside / "hidden").symlink_to(self.weight)
        (self.root / "models/back").symlink_to("..")
        (self.root / "missing").symlink_to(self.root / "absent")
        (self.root / "loop").symlink_to("loop")
        report = self.run_command("--audit")
        self.assertEqual(report["counts"], {"relative-ok": 2, "absolute-inside-root": 1,
                                            "absolute-outside-root": 1, "broken": 2})
        self.assertEqual(report["planned"], 1)
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["changed"], 0)
        self.assertFalse((self.root / "data").exists())
        self.assertFalse((self.root / "output").exists())
        rows = {item["path"]: item for item in report["entries"]}
        self.assertEqual(rows["loop"]["class"], "broken")
        self.assertEqual(rows["missing"]["class"], "broken")
        self.assertEqual(rows["comfyui/models/checkpoints"]["relative"], "../../models/checkpoints")
        self.assertEqual(os.readlink(self.models / "checkpoints"), str(self.weight.parent))
        self.assertNotIn("outside/hidden", rows)
        self.assertNotIn("relative/back", rows)

    def test_model_files_and_external_profile_manifest(self):
        profile = self.root / "workflows/artpipe/models/local.json"
        profile.parent.mkdir(parents=True)
        profile.write_text(json.dumps({"family": "sdxl", "files": {"checkpoint": "local.safetensors"}}))
        known = self.outside / "sd_xl_base_1.0.safetensors"
        known.write_bytes(b"base")
        custom = self.outside / "local.safetensors"
        custom.write_bytes(b"custom")
        (self.outside / "undiscovered.safetensors").write_bytes(b"not declared")
        (self.models / "checkpoints").symlink_to(self.outside)
        (self.models / "put_files_here").touch()
        (self.models / "config.json").write_text("{}")
        (self.root / "unrelated.bin").touch()
        direct = self.outside / "other.pt"
        direct.write_bytes(b"abc")
        (self.models / "other.pt").symlink_to(direct)
        report = self.run_command("--audit")
        self.assertEqual(report["manifest_count"], 2)
        folder, file = report["manifest"]
        self.assertEqual(folder["target"], str(self.outside))
        self.assertIsNone(folder["bytes"])
        self.assertEqual(folder["profiles"], ["acestep", "flux1", "local", "music", "sd15", "sdxl", "sfx"])
        self.assertEqual(file["bytes"], 3)
        self.assertEqual(file["profiles"], [])
        self.assertEqual(report["model_count"], 4)
        self.assertEqual(report["external_model_count"], 3)
        models = {r["path"]: r for r in report["model_files"]}
        self.assertEqual(models[str(known)]["profiles"], ["sdxl"])
        self.assertEqual(models[str(custom)]["profiles"], ["local"])
        self.assertEqual(models[str(custom)]["bytes"], 6)
        self.assertFalse(models["models/checkpoints/model.safetensors"]["external"])
        self.assertNotIn(str(self.outside / "undiscovered.safetensors"), models)

    def test_external_shared_file_and_relative_escape(self):
        file = self.outside / "renamed"
        file.write_bytes(b"external")
        folder = self.models / "text_encoders"
        folder.mkdir()
        (folder / "t5gemma_b_b_ul2.safetensors").symlink_to(file)
        (self.models / "relative.bin").symlink_to(os.path.relpath(file, self.models))
        report = self.run_command("--audit", "--apply")
        self.assertEqual(report["changed"], 0)
        self.assertNotIn("undo_record", report)
        self.assertEqual(report["external_model_count"], 1)
        self.assertEqual(report["manifest_count"], 2)
        self.assertEqual(report["manifest"][1]["profiles"], ["music", "sfx"])
        self.assertEqual(report["manifest"][1]["bytes"], 8)
        self.assertTrue(report["entries"][0]["external"])
        self.assertEqual(report["entries"][0]["class"], "relative-ok")

    def test_manifest_limit_and_unreadable_profile(self):
        store = self.root / "workflows/artpipe/models"
        store.mkdir(parents=True)
        (store / "invalid.json").write_text("{")
        for name in ("first", "second"):
            target = self.outside / (name + ".safetensors")
            target.write_bytes(b"weight")
            (self.root / name).symlink_to(target)
        report = self.run_command("--audit", "--limit", "1")
        self.assertEqual(report["profile_errors"], ["invalid.json"])
        self.assertEqual(report["manifest_count"], 2)
        self.assertEqual(report["external_model_count"], 2)
        self.assertEqual(len(report["manifest"]), 1)
        self.assertEqual(len(report["model_files"]), 1)
        self.assertEqual(report["manifest"][0]["path"], "first")

    def test_limit_is_display_only_and_negative_is_rejected(self):
        for name in ("z", "a", "b"):
            (self.root / name).symlink_to(self.weight)
        report = self.run_command("--audit", "--limit", "1")
        self.assertTrue(report["truncated"])
        self.assertEqual(report["planned"], 3)
        self.assertEqual([row["path"] for row in report["entries"]], ["a"])
        with self.assertRaises(ValueError):
            self.run_command("--audit", "--apply", "--limit", "-1")
        self.assertFalse((self.root / "data").exists())
        report = self.run_command("--audit", "--apply", "--limit", "0")
        self.assertEqual(report["entries"], [])
        self.assertEqual(report["model_files"], [])
        self.assertEqual(report["changed"], 3)
        record = report["undo_record"]
        self.assertEqual(self.run_command("--undo", record, "--apply", "--limit", "0")["changed"], 3)

    def test_only_bare_portable_dispatches_to_zip(self):
        with mock.patch.object(portable, "build", return_value={"ok": True}) as build:
            self.run_command()
            for args in (("--apply",), ("--limit", "0"), ("--models-only",)):
                with self.assertRaises(ValueError):
                    self.run_command(*args)
            build.assert_called_once_with(self.root)

    def test_portable_keeps_eval_helpers_and_excludes_dev_sources(self):
        from zipfile import ZipFile
        for name in ("tools/artpipe/core.py", "eval/artpipe/test_demo.py", "tools/dev/gallery.py",
                     "eval/artpipe/test_file_deletions.py", "eval/artpipe/file_deletions.txt",
                     "eval/artpipe/test_startup_env.py", "tools/dev/art_dev.py",
                     "eval/artpipe/test_publication_ownership.py",
                     "tools/dev/review_ui/index.html", "docs/dev/ROADMAP.md"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with ZipFile(self.root / self.run_command()["zip"]) as archive:
            # Runtime helpers such as eval/artpipe/char3d/view_segment.py stay; dev tools and docs do not.
            self.assertEqual(archive.namelist(), ["eval/artpipe/test_demo.py", "tools/artpipe/core.py"])

    def test_portable_keeps_setup_pins_and_workflow_sources(self):
        from zipfile import ZipFile
        files = ["setup.lock.json", "comfyui.requirements.txt", "workflows/artpipe/setup/voice.txt",
                 "tools/artpipe/capabilities/demo/install.lock.json",
                 "tools/artpipe/capabilities/demo/sample.xpm", "tools/artpipe/capabilities/demo/example.json",
                 "workflows/artpipe/character2d/tasks.json", "workflows/artpipe/graphs/demo.api.json"]
        for name in files + ["tools/artpipe/capabilities/demo/weights.bin",
                             "tools/dev/review_ui/feedback.json", "data/artpipe/feedback/sample.json"]:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with ZipFile(self.root / self.run_command()["zip"]) as archive:
            self.assertEqual(archive.namelist(), sorted(files))

    def test_export_holds_what_its_guides_and_route_need(self):
        import re
        files = {path.relative_to(ROOT).as_posix() for path in portable.package_files(ROOT)}
        self.assertIn("room", files)
        folders = {parent.as_posix() for name in files for parent in Path(name).parents}
        for folder in ("tools/artpipe", "workflows/artpipe", "docs/artpipe"):
            for path in (ROOT / folder).rglob("*"):
                name = path.relative_to(ROOT).as_posix()
                if (path.suffix in {".py", ".json", ".md", ".html", ".txt"} and "__pycache__" not in path.parts
                        and not name.startswith(portable.REPOSITORY_ONLY)):
                    self.assertIn(name, files)
        dead = []
        for name in sorted(files):
            if name.endswith(".md"):
                text = re.sub(r"(?ms)^```.*?^```", "", (ROOT / name).read_text(encoding="utf-8"))
                for link in re.findall(r"\]\(<?([^)\s>#]+)", text):
                    if not re.match(r"[a-z][a-z0-9+.-]*:", link):
                        target = os.path.relpath((ROOT / name).parent / link, ROOT)
                        if target not in files and target not in folders:
                            dead.append(f"{name} -> {link}")
        # The owner-only roadmap stays in the repository.
        self.assertEqual(dead, ["docs/artpipe/DECISIONS.md -> ../dev/ROADMAP.md"])

    def test_extracted_export_loads_the_workflow_templates(self):
        from shutil import copytree, ignore_patterns
        from zipfile import ZipFile
        import comfy_launch
        import comfy_workflows

        unpacked = self.outside
        self.assertEqual(list(unpacked.iterdir()), [])
        copytree(ROOT / "comfyui_nodes", self.root / "comfyui_nodes", ignore=ignore_patterns("__pycache__"))
        with ZipFile(self.root / self.run_command()["zip"]) as archive:
            archive.extractall(unpacked)
        with mock.patch.dict(os.environ, {comfy_launch.PACK_ENV: "1"}):
            flags = comfy_launch.pack_flags(unpacked, unpacked, 8188)
        self.assertEqual(flags[:1], ["--extra-model-paths-config"])
        pack = Path(json.loads(Path(flags[1]).read_text())["artpipe_templates"]["custom_nodes"])
        self.assertEqual(pack, unpacked / "comfyui_nodes")
        self.assertTrue((pack / "Artpipe/__init__.py").is_file())
        self.assertTrue((pack / "Artpipe" / comfy_workflows.SAMPLE).is_file())
        self.assertTrue((pack / "Artpipe" / comfy_workflows.MASKED_SAMPLE).is_file())
        examples = pack / "Artpipe/example_workflows"
        self.assertEqual({path.stem for path in examples.glob("*.json")}, set(comfy_workflows.TITLES))
        self.assertEqual({path.stem for path in examples.glob("*.jpg")}, set(comfy_workflows.TITLES))

    def test_nothing_in_the_export_imports_the_picture_research(self):
        import ast
        for name in portable.REPOSITORY_ONLY:
            self.assertTrue((ROOT / name).exists(), name)
        gone = {Path(name).stem for name in portable.REPOSITORY_ONLY} | {"unliked_sweep", "family_corpus"}
        for path in portable.package_files(ROOT):
            name = path.relative_to(ROOT).as_posix()
            self.assertFalse(name.startswith(portable.REPOSITORY_ONLY), name)
            if path.suffix == ".py":
                for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                    used = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                            [node.module or "", *(alias.name for alias in node.names)] if isinstance(node, ast.ImportFrom) else [])
                    self.assertFalse(gone & {part for item in used for part in item.split(".")}, name)


if __name__ == "__main__":
    unittest.main()
