"""Output conflicts in standalone Workbench commands, without any real renderer."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]
import quads
from workbench import closed, complete, finish, form_build, frompicture, separate, sight


class OutputSafety(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "out"
        self.out.mkdir()
        self.model = self.root / "model.glb"
        quads.write(self.model, {"box": quads.block((20, 20, 20))})

    def test_registration_commands_do_not_reuse_photo_folders(self):
        from workbench import photo_register, photo_subject, photostart, photosheet

        photo = self.out / "given.png"
        Image.new("RGB", (32, 32), "red").save(photo)
        for tool, command in (
                (photo_register, lambda: photo_register.run([photo], [photo], self.out)),
                (photo_subject, lambda: photo_subject.run([photo], self.out, name="box")),
                (photostart, lambda: photostart.start([photo], self.out, cutouts=[photo])),
                (photosheet, lambda: photosheet.run([str(photo), "--out", str(self.out)]))):
            with self.subTest(tool=tool.__name__), patch.object(tool, "open_photo", create=True, side_effect=AssertionError("started")), \
                    patch.object(photostart, "photo_size", side_effect=AssertionError("started")):
                with self.assertRaisesRegex(ValueError, "output folder"):
                    command()

    def test_direct_reports_and_fit_cameras_cannot_replace_a_linked_input(self):
        from workbench import fit_check, printprep

        path = self.out / "report.json"
        path.hardlink_to(self.model)
        sheet = self.root / "views.json"
        sheet.write_text('{"views":[]}')
        before = self.model.read_bytes()
        for command in (lambda: fit_check.check(self.model, sheet, cameras=path), lambda: printprep.write_json(path, {})):
            with self.subTest(command=command), self.assertRaises((FileExistsError, ValueError)):
                command()
            self.assertEqual(self.model.read_bytes(), before)

    def test_fitted_view_names_cannot_escape_the_output(self):
        from workbench import fit_check

        photo = self.root / "given.png"
        Image.new("RGBA", (32, 32), "blue").save(photo)
        sheet = self.root / "views.json"
        sheet.write_text(json.dumps({"views": [{"name": "../given", "image": photo.name, "size": 32,
                                                "yaw": 0, "pitch": 0, "centre": [0, 0], "scale": 400}]}))
        with patch.object(fit_check.Image, "open", side_effect=AssertionError("started")):
            with self.assertRaisesRegex(ValueError, "view"):
                fit_check.check(self.model, sheet, out=self.out)

    def test_oneshot_never_reuses_named_results(self):
        from workbench import oneshot, oneshot_correct, oneshot_score

        target = self.out / "guide.json"
        target.hardlink_to(self.model)
        for command in (["guide", str(self.model), "--out", str(target)],
                        ["correct", str(self.model), "views.json", "--out", str(self.out)],
                        ["choose", "cutout.png", str(self.model), "--out", str(self.out)]):
            with self.subTest(command=command[0]), patch("sys.stdout", io.StringIO()) as output, \
                    patch.object(oneshot_correct, "correct_mesh", side_effect=AssertionError("started")), \
                    patch.object(oneshot_score, "choose_best", side_effect=AssertionError("started")):
                self.assertEqual(oneshot.main(command), 1)
                self.assertIn("already exists", json.loads(output.getvalue())["error"])

    def test_dressing_never_clears_previous_or_unrelated_directories(self):
        files = [self.out / name / "keep.txt" for name in ("baked", "surfaced", "differences")]
        for file in files:
            file.parent.mkdir()
            file.write_text("source")
        with patch.object(finish, "finish", side_effect=ValueError("bake failed")), self.assertRaises(ValueError):
            form_build.dressed({"parts": []}, self.out, self.root / "sheet.json")
        self.assertTrue(all(file.exists() and file.read_text() == "source" for file in files))

    def test_build_does_not_replace_a_mesh_in_a_preexisting_folder(self):
        saved = self.out / "high.glb"
        saved.hardlink_to(self.model)
        with patch.object(form_build, "read", return_value=({}, None, None)), \
                patch.object(form_build.form_views, "Regions", side_effect=AssertionError("started building")):
            with self.assertRaisesRegex(ValueError, "output folder"):
                form_build.build("form.json", self.out)

    def test_bake_does_not_overwrite_a_settings_file_or_remove_a_previous_map(self):
        settings = self.out / "finish.json"
        original = '{"parts":{"box":{"kind":"paint"}}}'
        settings.write_text(original)
        old_map = self.out / "color.png"
        old_map.write_bytes(b"original")
        with patch.object(closed, "run", side_effect=ValueError("stopped")), patch("sys.stdout", io.StringIO()):
            self.assertEqual(finish.main([str(settings), "--low", str(self.model), "--high", str(self.model),
                                          "--out", str(self.out), "--mesh-only"]), 1)
        self.assertEqual(settings.read_text(), original)
        self.assertTrue(old_map.is_file())

    def test_photographic_finish_refuses_a_source_inside_output(self):
        (self.out / "model.glb").hardlink_to(self.model)
        with patch.object(frompicture, "Work", side_effect=AssertionError("started fitting")):
            with self.assertRaisesRegex(ValueError, "output folder"):
                frompicture.run(self.model, self.root / "views.json", self.out)

    def test_inspection_cannot_delete_someone_elses_proposal(self):
        source = self.out / "proposal.npz"
        source.write_bytes(b"source")
        with patch.object(separate.parts3d, "Whole"), patch.object(separate.parts3d, "Eye") as eye, \
                patch.object(separate.parts3d, "cameras", return_value=[]), patch.object(separate, "save_views"):
            eye.return_value.order = np.array([0])
            with self.assertRaisesRegex(ValueError, "proposal.npz"):
                separate.propose({"model": self.model, "out": self.out, "parts": []})
        self.assertEqual(source.read_bytes(), b"source")

    def test_cut_and_fill_do_not_force_replace_an_existing_output(self):
        for run, name in ((separate.cut_parts, "parts.glb"), (complete.fill, "complete.glb")):
            with self.subTest(name=name), patch.object(separate.parts3d, "Whole", side_effect=AssertionError("started")):
                (self.out / name).hardlink_to(self.model)
                with self.assertRaisesRegex(ValueError, name):
                    run({"model": self.model, "out": self.out, "holes": {}, "pictures": {}})

    def test_all_fill_outputs_are_checked_before_preparing_any_geometry(self):
        for name in ("before_filling.glb", "repainted.glb", "complete.glb", "verify.json",
                     "complete.png", "complete.json", "colours.png", "gaps"):
            with self.subTest(name=name), patch.object(complete, "prepared", side_effect=AssertionError("started")):
                out = self.out / ("test-" + name)
                out.mkdir()
                (out / name).hardlink_to(self.model)
                with self.assertRaisesRegex(ValueError, name):
                    complete.fill({"model": self.model, "out": out, "repaint": "uncovered", "holes": {}, "pictures": {}})

    def test_zoom_cannot_write_through_a_hard_link_to_a_photo(self):
        photo = self.root / "picture.png"
        Image.new("RGB", (32, 32), "blue").save(photo)
        copy = self.out / "crop.png"
        copy.hardlink_to(photo)
        with self.assertRaisesRegex(ValueError, "already exists"):
            sight.zoom(photo, (2, 2, 16, 16), 2, copy)
        with Image.open(photo) as original:
            self.assertEqual(original.size, (32, 32))

    def test_join_cannot_replace_a_referenced_photo(self):
        photo = self.root / "picture.png"
        Image.new("RGB", (32, 32), "blue").save(photo)
        source = self.root / "views.json"
        source.write_text(json.dumps({"views": [{"name": "view", "image": photo.name, "size": 32,
                                                "yaw": 0, "pitch": 0, "centre": [0, 0], "scale": 400}]}))
        with self.assertRaisesRegex(ValueError, "already exists"):
            sight.join_views([source, source], photo)

    def test_runner_refuses_to_clean_links_in_a_supplied_job(self):
        link = self.out / "source.glb"
        try:
            link.symlink_to(self.model)
        except OSError:
            self.skipTest("cannot create symbolic links")
        with patch.object(closed.shutil, "which", return_value="bwrap"), \
                patch.object(closed, "linux_child", side_effect=ValueError("started")), \
                patch.object(closed, "windows_child", side_effect=ValueError("started")):
            with self.assertRaises(ValueError):
                closed.run("cad", Path(__file__), self.out)
        self.assertTrue(link.is_symlink())

    def test_runner_keeps_an_unrelated_log_in_a_supplied_job(self):
        log = self.out / closed.LOG
        log.write_text("original")
        with patch.object(closed.shutil, "which", return_value="bwrap"), \
                patch.object(closed, "linux_child", side_effect=ValueError("started")), \
                patch.object(closed, "windows_child", side_effect=ValueError("started")):
            with self.assertRaises(ValueError):
                closed.run("cad", Path(__file__), self.out)
        self.assertEqual(log.read_text(), "original")
