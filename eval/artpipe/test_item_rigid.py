"""Card solids retain their shape and have a separate placement gate."""

import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import trimesh as tm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import item_card_fit as fit
import item_rigid as rigid
import six_run
from capabilities.objectfit import rigid_cards


class CardSolid(unittest.TestCase):
    def test_interrupted_success_reuses_manifest_once(self):
        run = {"manifest": "output/a/manifest.json", "seed": 7}
        state = {
            "state": "interrupted",
            "runner": {"alive": False},
            "prompt_status": "success",
        }
        with patch.object(
            six_run, "art", return_value={"manifest": "output/b/manifest.json"}
        ) as command:
            resumed = six_run.resume_shape(run, state)
            self.assertEqual(resumed["seed"], run["seed"])
            self.assertEqual(resumed["resumed"], [run["manifest"]])
            for other in [
                {"runner": {"alive": True}},
                {"prompt_status": "running"},
                {"state": "waiting"},
            ]:
                self.assertIsNone(six_run.resume_shape(run, {**state, **other}))
            command.assert_called_once_with("retry", run["manifest"], "--detach")

    def test_thin_free_object_stays_a_maker_job(self):
        self.assertFalse(six_run.plate(None, {"kind": "hard"}, None, None))

    def test_rolled_rim_closed_and_even(self):
        source = tm.creation.icosphere(subdivisions=3)
        source.apply_scale([1, 0.32, 1])
        smooth, rim = rigid.finish_shell(source)
        self.assertTrue(rim.is_volume)
        rings = rim.vertices.reshape(-1, 12, 3)
        np.testing.assert_allclose(
            np.linalg.norm(rings - rings.mean(1)[:, None], axis=2),
            source.extents.max() * 0.009,
            atol=1e-6,
        )
        self.assertLess(np.max(abs(source.extents - smooth.extents)), 0.04)

    def test_spherical_solid_has_no_added_rim(self):
        self.assertIsNone(rigid.finish_shell(tm.creation.icosphere())[1])

    def test_tread_smoothing_preserves_opening_and_topology(self):
        m = tm.creation.icosphere(subdivisions=3)
        m.vertices[0, 1] -= 0.01
        s = rigid.sole_edge(m)
        np.testing.assert_array_equal(s.faces, m.faces)
        np.testing.assert_allclose(
            s.vertices[m.vertices[:, 1] > 0], m.vertices[m.vertices[:, 1] > 0]
        )
        self.assertLessEqual(
            np.linalg.norm(s.vertices - m.vertices, axis=1).max(), 0.00401
        )

    def test_light_field_is_removed_and_scratch_stays(self):
        y, x = np.indices((160, 160))
        a = np.array([110, 62, 61])
        field = np.exp(-((x - 80) ** 2 + (y - 80) ** 2) / 300)
        rgb = np.uint8(a + (255 - a) * field[:, :, None] * 0.45)
        rgb[22, 50:70] = 8
        card = Image.fromarray(rgb).convert("RGBA")
        clean = np.asarray(rigid.neutralize([card])[0])
        self.assertLess(abs(float(clean[80, 80, 0]) - 110), 15)
        self.assertLess(clean[22, 60, 0], 35)

    def test_blend_never_changes_geometry(self):
        m = tm.creation.icosphere(subdivisions=2)
        imgs = [
            Image.new("RGBA", (64, 64), (100 + i * 7, 70, 70, 255)) for i in range(4)
        ]
        q = fit.project_cards(m, imgs, blend=True)
        np.testing.assert_allclose(q.triangles, m.triangles)
        self.assertTrue(np.isfinite(q.visual.uv).all())

    def test_contact_gate_checks_every_observed_angle(self):
        rows = {"000": 11.9, "090": 12, "180": 55, "270": 37, "045": 40}
        self.assertFalse(rigid_cards.gate(rows, "left", True, 2))
        valid = {f"{a:03}":12 for a in range(0,360,45)}
        self.assertTrue(rigid_cards.gate(valid, "left", True, 2))
        for a in valid:
            self.assertFalse(rigid_cards.gate({**valid, a:12.01},"left",True,0))
        rows = valid
        self.assertFalse(rigid_cards.gate(rows, "left", True, 2.01))
        self.assertTrue(rigid_cards.gate(rows, "right", True, 0))
        self.assertFalse(rigid_cards.gate(rows, "left", False, 0))
        self.assertTrue(rigid_cards.gate({"000": 2}, "left", True, 0))
        self.assertFalse(rigid_cards.gate({"000": 2, "270": 13}, "left", True, 0))

    def test_opposite_extrema_match_after_reversal(self):
        offsets = {"045":{"right":6}, "225":{"left":-8,"right":45}}
        self.assertEqual(rigid_cards.disagreements(offsets), [
            dict(views=["045","225"],place="right",difference=14,unit="mm",limit=12,what="Opposing edge offsets differ.")])
        self.assertFalse(rigid_cards.disagreements({"180":{"top":80}}))

    def test_equal_contact_weights(self):
        self.assertEqual(
            [fit.contact_weight(i) for i in range(0, 360, 45)], [1] * 8
        )

    def test_pair_turn_is_only_a_rotation_about_the_opening(self):
        mesh = tm.creation.box([0.12, 0.2, 0.32])
        camera = {
            "height_m": 1,
            "distance_m": 5,
            "middle_row": 40,
            "views": {
                str(a): dict(
                    turn=a, tilt_down_degrees=0, axis_column=40, focal_pixels=150
                )
                for a in range(0,360,45)
            },
        }
        poses = {
            s: tm.transformations.translation_matrix([x, 0.0, 0.0])
            for s, x in [("left", 0.2), ("right", -0.2)]
        }
        with TemporaryDirectory() as tmp:
            for a in camera["views"]:
                im = Image.new("RGBA", (80, 80))
                im.paste((0, 0, 0, 255), (28, 10, 53, 74))
                im.save(Path(tmp) / f"cut_{int(a):03}.png")
            out, score = rigid_cards.contact_union(mesh, poses, camera, Path(tmp))
            self.assertEqual(len(score["pixels"]), 8)
            for side in poses:
                rot = np.array(out[side])[:3, :3]
                np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-7)

    def test_crossing_shadow_schedules_both_plate_solids(self):
        with TemporaryDirectory() as tmp, patch.object(six_run, "code_root", Path(tmp)):
            base = Path(tmp)
            pictures = {}
            for k in six_run.SIDES:
                card = Image.new("RGBA", (128, 160), "white")
                card.paste("black", (0, 78, 128, 83))
                pictures[k] = base / f"{k}.png"
                card.save(pictures[k])
            steps = [{"kind": "mesh", "id": "source", "seed": 91}]
            deliver = []
            six_run.split_jobs({"kind": "hard"}, pictures, Path("."), steps, deliver)
            self.assertEqual([s["id"] for s in steps], ["source", "upper", "lower"])
            for step, row in zip(steps[1:], deliver):
                self.assertEqual(step["seed"], 91)
                self.assertEqual(row["to"], step["id"] + ".glb")
                for side in pictures:
                    self.assertTrue((base / step[side]).is_file())

    def test_pattern_keeps_each_card_in_its_own_chart(self):
        m = tm.creation.box()
        colors = [(245, 0, 0), (0, 245, 0), (0, 0, 245), (245, 245, 0)]
        cards = [Image.new("RGBA", (48, 48), rgb) for rgb in colors]
        out = fit.project_cards(m, cards, pattern=True)
        uv = out.visual.uv[out.faces]
        self.assertTrue((np.ptp(uv, axis=1) <= 0.5).all())
        self.assertGreaterEqual(len(np.unique((uv.mean(1) * 2).astype(int), axis=0)), 2)

    def test_profile_does_not_follow_far_tread(self):
        fg = np.zeros((120, 160), bool)
        fg[50:80, 8:88] = True
        fg[70:100, 40:130] = True
        fg[:80, 95:130] = True
        mask = fg.copy()
        mask[:45] = False
        edge = rigid_cards.contact_edge(fg, mask, {}, 90, "left")
        self.assertGreaterEqual(edge[:, 0].min(), 39)
        self.assertFalse(len(rigid_cards.contact_edge(fg, mask, {}, 90, "right")))
        self.assertFalse(np.any(edge[:, 1] == 45))

    def test_grounded_body_has_no_veto_but_neighbour_does(self):
        piece = tm.creation.box([0.08, 0.08, 0.08])
        piece.apply_translation([0.1, 0, 0])
        support = tm.creation.box()
        camera = {
            "height_m": 0,
            "distance_m": 5,
            "middle_row": 50,
            "views": {
                str(a): dict(
                    turn=a, tilt_down_degrees=0, axis_column=50, focal_pixels=1000
                )
                for a in (0, 90)
            },
        }
        mask = np.ones((100, 100), bool)
        marks = {"masks": {"000": mask, "090": mask}}

        def target(fg, mask, cam, a, side, sheet):
            from capabilities.garmentextract.projection import project

            return fit.trace(project(piece.vertices, camera, cam)[0], piece.faces)

        with patch.object(rigid_cards, "contact_edge", side_effect=target):
            a = rigid_cards.audit(piece, camera, marks, [support], "left", True)
            self.assertTrue(a["passed"])
            self.assertGreater(a["body_in_shoe_mm"], 2)
            b = rigid_cards.audit(
                piece, camera, marks, [support, support], "left", True
            )
            self.assertFalse(b["passed"])

    def test_tangent_faces_have_no_card_ink(self):
        cards = [Image.new("RGBA", (100, 100), "white") for _ in range(4)]
        for im in cards:
            im.paste("black", (35, 5, 65, 95))
        mesh = tm.creation.icosphere(subdivisions=2)
        out = fit.project_cards(mesh, cards, pattern=True)
        # Foreshortened facets sample the dedicated edge strip.
        cap = np.abs(mesh.face_normals[:, 1]) > 0.93
        self.assertTrue((out.visual.uv.reshape(-1, 3, 2)[cap, :, 1] < 0.15).all())

    def test_outer_back_never_uses_lining_card(self):
        mesh = tm.creation.box()
        cards = [Image.new("RGBA", (80, 80), "red") for _ in range(4)]
        cards[2] = Image.new("RGBA", (80, 80), "blue")
        atlas = fit.project_cards(mesh, cards, hollow=True)
        uv = atlas.visual.uv.reshape(-1, 3, 2)[mesh.face_normals[:, 2] < -0.9].mean(1)
        samples = atlas.visual.material.to_color(uv)
        self.assertTrue((samples[:, 0] > samples[:, 2]).all())

    def test_check_plan_reads_maker_without_replacing_it(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for a in range(0, 360, 90):
                Image.new("RGBA", (80, 80), "white").save(path / f"{a:03}.png")
            tm.creation.box().export(path / "color.glb")
            original = (path / "color.glb").read_bytes()
            result = fit.compare({"cards": tmp, "raw": tmp})
            self.assertTrue(result["card_passed"])
            self.assertEqual((path / "color.glb").read_bytes(), original)
