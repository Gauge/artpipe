import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.dress_stack.plan import validate


class Driver(unittest.TestCase):
    def test_plan_identifies_the_missing_stages_of_a_local_character(self):
        import main
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "character.json").write_text("{}", encoding="utf-8")
            (root / "1-sheet").mkdir()
            (root / "2-layers").mkdir()
            job = {"steps": [{"id": "dress", "kind": "dress_stack", "character": "character.json",
                              "work": "output/dress-work"}]}
            with patch.object(main, "local", root.joinpath), self.assertRaisesRegex(
                    ValueError, "character.*3-base.*4-model.*5-rig"):
                main.plan(job)

    def test_bad_supplement_does_not_discard_parent_or_next_band(self):
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.run import supplemental_bands
        with TemporaryDirectory() as path:
            objects = Path(path)/"objects"
            drawings = Path(path)/"drawings"
            (drawings/"bib").mkdir(parents=True)
            (drawings/"bib/object_180.png").write_bytes(b"mark")
            rows = [dict(id="bib"), dict(id="shirt",coverage="upper")]
            for key in ("bib", "bad id", "rear"):
                folder = objects/"bib/_fitting"/key
                folder.mkdir(parents=True)
                (folder/"line.json").write_text('{"form":"band"}')
                (folder/"object.glb").write_bytes(b"band")
            faults = {}
            supplemental_bands(rows,objects,drawings,faults)
            self.assertEqual([row["id"] for row in rows],["bib","rear","shirt"])
            self.assertIn("bad id",faults["bib"])
            self.assertIn("bib/bib",faults)
            self.assertIn("bib/bad id",faults)
            self.assertNotIn("rear",faults)

    def test_late_failures_survive_geometry_checks(self):
        from capabilities.objectfit.verdict import judge
        hair = {"tail":{"side_sheet":{"status":"omitted","reason":"missing guide"}}}
        report = {"objects":{"locks":{"long_hair":hair}},"status":"retry",
                  "hair_colour_retry":["locks/090"],"tone_retry":["locks/silver/180"]}
        judge(report,{"rest":{},"walk":{}},[])
        self.assertEqual(report["status"],"retry")
        self.assertEqual(len(report["failures"]["locks"]),3)
        self.assertIn("tail braid root",report["reason"])

    def test_post_export_failure_is_not_reusable(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from capabilities.dress_stack.run import fit_group
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"2-layers").mkdir()
            work = root/"stack"
            (work/"proof").mkdir(parents=True)
            for name in ("proof/turn_315.png","fitted.glb"):
                (work/name).touch()
            (work/"fit.json").write_text("{}")
            with patch("capabilities.dress_stack.run.fit.run",side_effect=ValueError("lighting failed")):
                with self.assertRaisesRegex(ValueError,"lighting failed"):
                    fit_group(root,[{"id":"coat"}],work,["rest"],{})
            self.assertFalse((work/"done").exists())

    def test_restart_after_export_skips_staging_and_blender(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from capabilities.dress_stack import run as driver

        with TemporaryDirectory() as folder:
            root = Path(folder)
            step = dict(work="output/probe",character=str(root/"character.json"))
            rows = [{"id":"coat"}]
            def prepare(path,*args):
                (path/"2-layers").mkdir(parents=True)
                return rows, rows, {}, {}, {}, {}, {}, {}
            def assemble(step,work,*args,**kwargs):
                (work/"objects/coat").mkdir(parents=True)
                (work/"objects/coat/object.glb").touch()
                (work/"proof").mkdir()
                (work/"proof/turn_315.png").touch()
                (work/"fitted.glb").touch()
                (work/"fit.json").write_text("{}")
            with (patch.object(driver,"code_root",root),
                  patch.object(driver,"blender_version",return_value="test"),
                  patch.object(driver,"prepare",side_effect=prepare) as stage,
                  patch.object(driver.fit,"run",side_effect=assemble) as fit,
                  patch("capabilities.dress_stack.finish_skin.finish",side_effect=SystemExit(143)) as refine):
                for _ in range(2):
                    with self.assertRaises(SystemExit):
                        driver.run(step,root,Path,None)
                self.assertEqual(refine.call_count,2)
                stage.assert_called_once()
                fit.assert_called_once()

    def test_private_work(self):
        validate({"work": "output/six/cache"})
        with self.assertRaises(ValueError):
            validate({"work": "output/../private"})

    def test_changed_shape_invalidates_assembly(self):
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.run import signature

        with TemporaryDirectory() as name:
            folder = Path(name)
            shape = folder / "surface.glb"
            shape.write_bytes(b"first")
            hit = signature(21, [folder])
            self.assertEqual(hit, signature(21, [folder]))
            shape.write_bytes(b"other")
            self.assertNotEqual(hit, signature(21, [folder]))

    def test_back_lock_requires_an_observation(self):
        import json
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.measure import lock_direction

        with TemporaryDirectory() as name:
            folder = Path(name)
            views = {
                "rear": {"180": [[1, 2, 3]]},
                "front": {"000": [[1, 2, 3]], "180": [[1, 2, 3]]},
                "hidden": {"180": [None]},
            }
            (folder / "line.json").write_text(
                json.dumps({"locks": {k: {"views": v} for k, v in views.items()}})
            )
            result = lock_direction(folder)
            self.assertEqual(result, {"rear": True, "front": False, "hidden": False})

            locks = json.loads((folder / "line.json").read_text())["locks"]
            self.assertEqual(locks["rear"]["height_view"], "180")
            self.assertNotIn("height_view", locks["hidden"])

    def test_tone_filters_outlines_with_equal_view_weights(self):
        import numpy as np
        from capabilities.objectfit.tone import tone_target

        clean = [np.full((100, 3), value, dtype=np.uint8) for value in (100, 120, 130, 140)]
        angles = ["000", "090", "180", "270"]
        expected, _, weights = tone_target(angles, clean)
        self.assertEqual(list(weights), [1, 1, 1, 1])
        noisy = [np.vstack([a, np.zeros_like(a[:5]), np.full_like(a[:5], 255)]) for a in clean]
        np.testing.assert_allclose(tone_target(angles, noisy)[0], expected)

    def test_smoothed_neck_keeps_weights_on_skin(self):
        from tempfile import TemporaryDirectory
        import numpy as np
        import trimesh
        from PIL import Image
        from capabilities.objectfit.neck_band import neck_wrap

        body = trimesh.creation.cylinder(radius=0.07, height=0.3, sections=12)
        body.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        front = dict(turn=0, tilt_down_degrees=0, axis_column=100, focal_pixels=1000)
        camera = dict(views={"000": front}, height_m=0, distance_m=1, middle_row=100)
        mask = np.zeros((200, 200), bool)
        mask[70:130, 30:170] = True
        with TemporaryDirectory() as folder:
            image = Path(folder) / "front.png"
            Image.new("RGBA", (200, 200), "blue").save(image)
            mesh, anchors, report = neck_wrap(body, camera, {"masks": {"000": mask}}, {"000": image}, [0, 0, 0])
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(report["outside_5_to_9_mm"], 0)
        self.assertAlmostEqual(report["front_underlap_mm"], 25, delta=1)
        self.assertGreater(report["max_anchor_correction_mm"], 0.01)
        self.assertLess(body.nearest.on_surface(anchors)[1].max(), 2e-6)

    def test_openings_belong_only_to_named_garments(self):
        import numpy as np
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.run import openings

        with TemporaryDirectory() as name:
            folder = Path(name)
            np.savez(folder / "wrap-openings.npz", coat=[1], trousers=[2])
            dest = folder / "single.npz"
            openings(folder, "coat", dest)
            with np.load(dest) as archive:
                self.assertEqual(archive.files, ["coat"])
            openings(folder, "yoke", dest)
            self.assertFalse(dest.exists())

    def test_missing_support_falls_back_inward(self):
        from capabilities.dress_stack.run import supported

        rows = [
            {"id": "purse", "with": "bad", "over": "bad", "trim": {"bad": "hem"}},
            {"id": "bad", "form": "band"},
            {"id": "sash", "form": "band"},
            {"id": "coat", "form": "wrap"},
        ]
        kept = supported(rows, {"bad": "unreadable"})
        self.assertEqual(kept[0]["over"], "sash")
        self.assertEqual(kept[0]["with"], "sash")
        self.assertEqual(kept[0]["trim"], {"coat": "hem"})
        self.assertEqual(rows[0]["with"], "bad")

    def test_hair_waits_for_outer_support_even_when_listed_after_it(self):
        from capabilities.dress_stack.run import supported

        rows = [
            {"id": "yoke", "over": "shirt"},
            {"id": "shirt", "coverage": "upper", "form": "wrap"},
            {"id": "locks", "form": "hair", "over": "yoke"},
            {"id": "beard"},
        ]
        self.assertEqual(supported(rows, {})[-2]["over"], "yoke")
        self.assertEqual(supported(rows, {"yoke": "unavailable"})[-2]["over"], "shirt")
        self.assertNotIn("over", supported(rows[2:], {})[0])

    def test_import_error_retries_only_survivors(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from capabilities.dress_stack.run import fit_group, read

        calls = []

        def assemble(job, dest, *args, return_review=False, surfaces=None):
            self.assertTrue(return_review)
            ids = [r["id"] for r in read(Path(job["inventory"]))["layers"]]
            calls.append(ids)
            if "band" in ids:
                (dest / "blender.log").write_text(
                    "ValueError: band.leather.0: export moved a band centreline sample"
                )
                raise ValueError("export failed")
            (dest / "proof").mkdir()
            (dest / "proof/turn_315.png").touch()
            (dest / "fitted.glb").touch()
            (dest / "fit.json").write_text("{}")

        with (
            TemporaryDirectory() as folder,
            patch("capabilities.dress_stack.run.fit.run", side_effect=assemble),
        ):
            root = Path(folder)
            (root / "2-layers").mkdir()
            rows = [{"id": k} for k in ("clip", "band", "coat")]
            faults = {}
            result = fit_group(root, rows, root / "stack", ["rest"], faults)
            self.assertEqual(list(faults), ["band"])
            self.assertTrue((result / "fitted.glb").exists())
            self.assertEqual(calls, [["clip", "band", "coat"], ["clip", "coat"]])

    def test_camera_change_invalidates_fitting(self):
        from tempfile import TemporaryDirectory
        from capabilities.dress_stack.cache import cached

        with TemporaryDirectory() as name:
            work = Path(name)
            model = work / "4-model"
            model.mkdir()
            camera = model / "camera.json"
            output = work / "object.glb"
            for middle in (554, 589):
                camera.write_text('{"180": %d}' % middle)
                cached(work, {}, [model], [output], lambda: output.write_bytes(camera.read_bytes()))
                self.assertEqual(output.read_bytes(), camera.read_bytes())

    def test_two_view_slide_is_bounded(self):
        from unittest.mock import patch
        import numpy as np
        from capabilities.objectfit import mount

        def hits(supports, camera, front, pixels):
            xyz = np.column_stack((pixels / 1000, pixels[:, 0] * 0.004))
            return None, None, xyz, None, np.zeros(len(pixels), dtype=int)

        def project(points, camera, angle):
            return points[:, [angle["axis"], 1]] * 1000, None

        camera = {"views": {"000": {"focal_pixels": 1000, "axis": 0}, "270": {"axis": 2}}}
        targets = {"000": np.zeros(2), "270": np.array([50.0, 0.0])}
        with patch.object(mount, "first_hits", hits), patch.object(mount, "project", project):
            pixel = mount.slide({}, camera, targets, np.zeros(3), np.array([0.0, 0.0, 1.0]))
            point = hits({}, camera, {}, pixel[None])[2][0]
            self.assertGreater(point[2], 0.020)
            self.assertLessEqual(np.linalg.norm(point), 0.025)


class PaintReview(unittest.TestCase):
    def test_named_dark_and_light_patches_and_boundary_noise(self):
        import numpy as np
        from capabilities.dress_stack.paint_check import patches
        src = np.full((128,128,3),50,np.float32)
        own = np.ones(src.shape[:2],np.uint16)
        image = src.copy()
        image[20:40,15:35,0] -= 16
        image[60:80,65:85,0] += 17
        image[2:4,:,0] -= 20
        image[84:112,20:40] = [25,80,80]
        rows = patches(src,image,own,["background","shell"],{"shell":"coat"})
        self.assertEqual([(r["piece"],r["change"],r["pixels"]) for r in rows],
                         [("coat","darker",400),("coat","lighter",400)])
