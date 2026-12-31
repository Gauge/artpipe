"""Offline brief roles, measurements, and recolour output contracts."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import refbrief_check as rc
import refpose


class RefbriefCheckContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.limits = dict(rc.LIMITS)
        self.image = self.root / "figure.png"
        self.mask = self.root / "mask.png"
        self.rgba = np.zeros((32, 24, 4), dtype=np.uint8)
        self.rgba[4:28, 3:21] = (141, 101, 63, 128)
        self.fg = self.rgba[..., 3] != 0
        Image.fromarray(self.rgba).save(self.image)
        Image.fromarray(self.fg.astype(np.uint8) * 128).save(self.mask)

    def points(self):
        points = [[0., 0., 0.] for _ in range(133)]
        for name, point in {
            "l_hip": [9., 13., .9], "r_hip": [13., 15., .9],
            "l_elbow": [4., 10., .9], "r_elbow": [19., 9., .9],
            "l_wrist": [5., 12., .9], "r_wrist": [18., 13., .9],
            "l_ankle": [9., 24., .9], "r_ankle": [13., 24., .9],
        }.items():
            points[refpose.BODY[name]] = point
        return points

    def test_plan_attributes_accessories_accent_and_hair_only_to_their_sources(self):
        style = {"file": self.image.name, "label": "front"}
        other = {"file": self.image.name, "label": "back"}
        references = {"a": {"views": {"front": style}}, "b": {"views": {"back": other}},
                      "c": {"views": {"front": style}}, "d": {"views": {"front": {"label": "front"}}}}
        roles = [
            {"id": "out", "ref": "a", "role": "outfit", "items": ["shirt", "hidden"], "ignore": ["hidden"]},
            {"id": "access", "ref": "c", "role": "accessories", "items": ["tie"]},
            {"id": "back", "ref": "b", "role": "accessories", "items": ["backpack"]},
            {"id": "measure", "ref": "c", "role": "proportions"},
            {"id": "pose", "ref": "c", "role": "pose"},
            {"id": "colours", "ref": "a", "role": "colours"},
            {"id": "no-file", "ref": "d", "role": "hair"},
            {"id": "no-mask", "ref": "c", "role": "hair"},
            {"id": "other-hair", "ref": "c", "role": "hair"},
            {"id": "style", "ref": "a", "role": "art_style"},
            {"id": "hair", "ref": "a", "role": "hair"},
        ]
        targets = {
            "measure": {"values": {"item_rows": {"shirt": [0., .5]}, "landmarks": {"ankle": .92345}}},
            "pose": {"values": {"points": self.points()}},
            "colours": {"files": {"mask:shirt": self.mask.name}},
            "no-file": {"files": {"mask": self.mask.name}},
            "other-hair": {"files": {"mask": self.mask.name}},
            "hair": {"files": {"mask": self.mask.name}},
        }
        with patch.object(rc, "accent_bins", return_value={30: .02}) as accent, \
                patch.object(rc, "hair_stats", return_value={"hue_iqr": 2., "tone_peak": .8, "px": 500}) as hair:
            result = rc.plan({"references": references, "roles": roles, "targets": targets}, self.root)
        self.assertEqual(list(result["items"]), ["shirt", "tie"])
        self.assertEqual(result["items"]["tie"], {"phrases": ["tie"], "share": None, "marked": False, "role": "access"})
        self.assertEqual((result["foot"], result["hands"]), (.0766, str(self.image)))
        self.assertEqual(result["accents"], {"shirt": {30: .02}})
        self.assertEqual(result["hair"], {"ref": "a/front", "hue_iqr": 2., "tone_peak": .8, "px": 500})
        accent.assert_called_once()
        self.assertEqual(accent.call_args.args[0].shape, (32, 24, 3))
        np.testing.assert_array_equal(accent.call_args.args[1], self.fg)
        hair.assert_called_once()
        np.testing.assert_array_equal(hair.call_args.args[1], self.fg)
        self.assertIsNone(rc.plan({"references": {}, "roles": []}, self.root)["foot"])

    def test_pose_uses_hip_center_and_hands_report_exact_area_and_colour(self):
        report = rc.check_figure(self.fg, self.points(), {"foot": .12}, self.limits)
        self.assertEqual(report, {"pass": True, "in_frame": True, "touches": [],
                                  "feet": {"pass": True, "ankles": [.9, .9], "foot_height": .1667, "brief": .12}})
        pose = rc.arm_offsets(self.points(), (3, 4, 21, 28))
        self.assertEqual(pose, {"l_elbow": [-.2917, -.1667], "r_elbow": [.3333, -.2083],
                                "l_wrist": [-.25, -.0833], "r_wrist": [.2917, -.0417]})
        self.assertEqual(rc.check_pose(self.fg, self.points(), {"pose": pose}, self.limits),
                         {"pass": True, "worst": 0., "limit": .045, "joints": {name: 0. for name in rc.ARM}})
        hands = np.zeros_like(self.fg)
        hands[7:12, 6:12] = True
        expected = rc.hand_target(self.rgba, self.fg, hands)
        self.assertEqual(expected["share"], 30 / 432)
        result = rc.check_hands(self.rgba[..., :3], self.fg, hands, expected, self.limits)
        self.assertEqual((result["pass"], result["found"], result["de"], result["area_ratio"]), (True, True, 0., 1.))

    def test_accent_hue_bins_and_exact_pass_threshold(self):
        lab = np.array([[50, 0, 0]] * 54 + [[50, 25.5, 0]] * 3 + [[50, 0, 40]] * 3, dtype=float)
        with patch.object(rc.ri, "srgb_to_lab", return_value=lab):
            self.assertEqual(rc.accent_bins(self.rgba[..., :3], self.fg), {0: .05, 90: .05})
        with patch.object(rc, "accent_bins", return_value={60: .03125}) as measure:
            info = rc.check_accents(self.rgba[..., :3], self.fg, {"shirt": self.fg},
                                    {"palette": {}, "accents": {"shirt": {30: .0625}}},
                                    dict(self.limits, accent_ratio=.5))
        self.assertEqual(info, {"pass": True, "missing": {}, "found": {"shirt": {60: .03125}}, "limit": .5})
        np.testing.assert_array_equal(measure.call_args.args[1], self.fg)
        self.assertEqual(rc.blocking_gates("accents"), {"figure", "items", "style", "accents"})

    def test_colour_measurement_excludes_hair_from_skin_and_dark_outlines_from_light_items(self):
        rgba = self.rgba.copy()
        skin = self.fg.copy()
        hair = np.zeros_like(skin)
        hair[4:10, 3:21] = True
        rgba[hair] = (120, 36, 207, 255)
        lab = np.array([[2, 0, 0]] * 25 + [[60, 10, 15]] * 20, dtype=float)
        with patch.object(rc.ri, "srgb_to_lab", return_value=lab):
            self.assertEqual(rc.item_colour(rgba[..., :3], skin, 60)[0], [60., 10., 15.])
            self.assertEqual(rc.item_colour(rgba[..., :3], skin, 20)[0], [2., 0., 0.])
        with patch.object(rc, "item_colour", wraps=rc.item_colour) as called:
            result = rc.check_colours(rgba[..., :3], skin, {"skin": skin, "hair": hair},
                                      {"palette": {"skin": {"lab": [50, 10, 10], "hex": "#81736a"}}, "items": {}},
                                      self.limits)
        self.assertIn("skin", result["de"])
        np.testing.assert_array_equal(called.call_args.args[1], skin & ~hair)

    def test_hair_gate_and_style_report_keep_source_tones_and_worst_edges(self):
        want = {"hue_iqr": 2.0, "tone_peak": .8}
        actual = {"hue_iqr": 3., "tone_peak": .7, "px": 511}
        with patch.object(rc, "hair_stats", return_value=actual):
            result = rc.check_hair(self.rgba[..., :3], self.fg, self.fg, {"hair": want}, self.limits)
        self.assertEqual(result, {"pass": True, "fails": [], **actual,
                                  "limit": {"hue_iqr": 6., "tone_peak": .6}, "source": want})
        self.assertEqual(rc.check_style([.2], [.25], {"other": [.1]}, self.limits), {
            "pass": True, "soft": [.2], "source": [.25], "ratio": [1.25], "limit": 2.,
            "nearer_source": [True], "others": {"other": [.1]},
        })
        edges = {"a-b": .04, "b-c": .05, "c-d": .01, "d-e": .06}
        with patch.object(rc.rs, "item_rows", return_value={}), \
                patch.object(rc.rs, "edge_ratio_difference", return_value={"edges": edges, "median": .045}):
            data = rc.check_proportions(self.fg, {}, {"rows": {"shirt": [.1, .4]}}, self.limits)
        self.assertEqual(data, {"pass": True, "median": .045, "limit": .08, "edges": 4,
                                "worst": {"d-e": .06, "b-c": .05, "a-b": .04}})

    def test_hair_resizes_at_figure_height_and_respects_minimum_sample_count(self):
        rgb = np.full((36, 28, 3), 90, np.uint8)
        hair = np.zeros((36, 28), bool)
        hair[4:32] = True
        fg = hair.copy()
        with patch.object(rc, "HAIR_HEIGHT", 28):
            base = rc.hair_stats(rgb, hair, fg)
        self.assertEqual(base, {"hue_iqr": None, "tone_peak": None, "px": 400})
        with patch.object(rc, "HAIR_HEIGHT", 28), \
                patch("scipy.ndimage.binary_erosion",
                      return_value=np.r_[np.ones(500, bool), np.zeros(508, bool)].reshape(36, 28)):
            self.assertEqual(rc.hair_stats(rgb, hair, fg), {"hue_iqr": 0., "tone_peak": 1., "px": 500})
        with patch.object(rc, "HAIR_HEIGHT", 56):
            self.assertEqual(rc.hair_stats(rgb, hair, fg)["px"], 2304)
        angle = np.radians(np.repeat([0., -90., 179.5], [250, 120, 130]))
        lab = np.column_stack((np.repeat([20.1, 28.99], 250), np.cos(angle), np.sin(angle)))
        with patch.object(rc, "HAIR_HEIGHT", 28), patch.object(rc.ri, "srgb_to_lab", return_value=lab), \
                patch("scipy.ndimage.binary_erosion",
                      return_value=np.r_[np.ones(500, bool), np.zeros(508, bool)].reshape(36, 28)):
            self.assertEqual(rc.hair_stats(rgb, hair, fg), {"hue_iqr": 179.5, "tone_peak": 1., "px": 500})

    def test_softness_measures_flat_and_ramped_colors_without_external_model(self):
        import cv2

        flat = rc.softness(self.rgba, self.fg, height=64)
        ramp = self.rgba.copy()
        ramp[..., :3] = np.arange(ramp.shape[1])[None, :, None] * 5 + 30
        with patch.object(cv2, "GaussianBlur", wraps=cv2.GaussianBlur) as blur:
            shaded = rc.softness(ramp, self.fg, height=64)
        self.assertEqual(blur.call_args.args[1:], ((0, 0), 1.2))
        self.assertEqual(flat, [0., 0., 0., 0.])
        self.assertEqual(shaded, [.958] * 4)

    def test_bands_cover_figure_once_and_dino_adapter_preserves_embedding_values(self):
        bands = rc.bands(self.rgba, self.fg)
        self.assertEqual([row.shape for row in bands], [(6, 18, 4)] * 4)
        for part in bands:
            np.testing.assert_array_equal(part[..., 3], np.full((6, 18), 255, np.uint8))
        crop = rc._crop(self.rgba, [-2, 3, 3, 8])
        self.assertEqual(crop.shape, (5, 3, 4))
        fake = SimpleNamespace(find_dinov3_weights=lambda: self.root / "local",
                               _compute_dinov3_embeddings=Mock(return_value=([[.5, .75]], None)))
        with patch.dict(sys.modules, {"dircheck": fake}):
            np.testing.assert_array_equal(rc.dinov3(bands[:1]), [[.5, .75]])
        fake._compute_dinov3_embeddings.assert_called_once_with(bands[:1], self.root / "local", device_pref="cpu")
        face, similarities = rc.check_looks({"img0|face": np.array([1., 0.]), "ref_face": np.array([.5, .5]),
                                              "img0|band1": np.array([0., 1.]), "style|band1": np.array([0., .8])},
                                             "img0", {})
        self.assertEqual((face["sim"], similarities), (.5, [None, .8, None, None]))

    def test_check_uses_all_local_comparison_crops_and_reports_required_gates(self):
        p = {"palette": {}, "items": {}, "rows": {}, "hands": str(self.image),
             "others": [], "style": None, "face": str(self.image)}
        names = []
        jobs = {}

        def mask_fn(work):
            jobs.update(work)
            return {"hands_source": {rc.HANDS: self.fg}, "img0": {rc.HANDS: self.fg}}

        def embeddings(crops):
            names.extend(crops)
            return np.repeat([[1., 0.]], len(crops), axis=0)

        stub = {"pass": True, "label": "fixture"}
        with patch.object(rc.refbrief, "load", return_value={}), \
                patch.object(rc.refbrief, "brief_path", return_value=self.root / "brief.json"), \
                patch.object(rc, "plan", return_value=p), patch.object(rc, "check_figure", return_value=stub), \
                patch.object(rc.rs, "pose_on_view", return_value={"points": self.points()}), \
                patch.object(rc.rs, "face_box", return_value=(3, 4, 8, 9)):
            report = rc.check(self.root, [self.image], out=self.root / "new" / "checks",
                              mask_paths={str(self.image): self.mask}, mask_fn=mask_fn,
                              embed_fn=embeddings)
        self.assertEqual(jobs["img0"][1], {rc.HANDS: ["hand"]})
        self.assertEqual(jobs["hands_source"], (self.image, {rc.HANDS: ["hand"]}))
        self.assertEqual(len(names), 6)
        row, = report["results"]
        self.assertEqual((row["figure"], row["face"]["sim"], row["hands"]["area_ratio"]), (stub, 1., 1.))
        self.assertEqual(row["style"], {"pass": None, "note": "brief has no style source view",
                                        "dino_bands": [None, None, None, None]})

    def test_required_figure_and_items_must_be_measurable(self):
        p = {"palette": {}, "items": {}, "rows": {}, "hands": None, "others": [], "style": {"view": str(self.image)},
             "face": None}
        for unmeasured in ("check_figure", "check_items"):
            with self.subTest(unmeasured=unmeasured), \
                    patch.object(rc.refbrief, "load", return_value={}), \
                    patch.object(rc.refbrief, "brief_path", return_value=self.root / "brief.json"), \
                    patch.object(rc, "plan", return_value=p), \
                    patch.object(rc.rs, "pose_on_view", return_value={"points": self.points()}), \
                    patch.object(rc, "softness", return_value=[.5] * 4), \
                    patch.object(rc, unmeasured, return_value={"pass": None}):
                data = rc.check(self.root, [self.image], mask_paths={str(self.image): self.mask}, masks_from={}, embed_fn=False)
                row, = data["results"]
                self.assertEqual((row["fails"], row["pass"]), ([], False))

    def test_cli_and_recolour_write_exact_masks_and_preserve_alpha(self):
        fail = SimpleNamespace(phrase=["shirt"], brief_action="check")
        with self.assertRaisesRegex(ValueError, "^--phrase takes ITEM=PHRASE$"):
            rc.dispatch(fail)
        args = SimpleNamespace(phrase=["shirt=tunic"], brief_action="check", mask=[], limit=["colours=4"],
                               dir=self.root, images=[self.image], out=self.root / "report", view="front", blocking=[])
        with self.assertRaisesRegex(ValueError, "^Unknown limit colours;"):
            rc.dispatch(args)
        args.limit = ["colour_de=4"]
        with patch.object(rc, "check", return_value={"ok": True}) as run:
            self.assertEqual(rc.dispatch(args), {"ok": True})
        run.assert_called_once_with(self.root, [self.image], out=args.out, view="front", mask_paths={},
                                    limits={"colour_de": 4.}, extra_phrases={"shirt": ["tunic"]}, blocking=[])
        self.assertEqual(rc._plain(np.float32(.125)), .125)

        p = {"palette": {"shirt": {"lab": [75., 0., 0.], "hex": "#b9b9b9"}}, "items": {}}
        out = self.root / "nested" / "fixed.png"
        with patch.object(rc.refbrief, "load", return_value={}), \
                patch.object(rc.refbrief, "brief_path", return_value=self.root / "brief.json"), \
                patch.object(rc, "plan", return_value=p), patch.object(rc, "sam3_masks", return_value={
                    "img": {"shirt": self.fg},
                }) as mask:
            rec = rc.fix_colours(self.root, self.image, out, mask_path=self.mask)
        mask.assert_called_once_with({"img": (self.image, {"shirt": ["shirt"]})}, out.parent / "fixed-masks", None)
        self.assertEqual(json.loads(out.with_suffix(".json").read_text()), rec)
        self.assertEqual(rec["step"]["kind"], "edit")
        with Image.open(out) as result:
            np.testing.assert_array_equal(np.asarray(result)[..., 3], self.rgba[..., 3])
        with Image.open(out.parent / "fixed-recolor/shirt.png") as weight:
            self.assertEqual((weight.getpixel((0, 0)), weight.getpixel((10, 14))), (0, 255))
        with patch.object(rc.refbrief, "load", return_value={}), \
                patch.object(rc.refbrief, "brief_path", return_value=self.root / "brief.json"), \
                patch.object(rc, "plan", return_value=p):
            self.assertEqual(rc.fix_colours(self.root, self.image, out, mask_path=self.mask,
                                            masks_from={"img": {"shirt": self.fg}}), rec)

    def test_recolour_protects_outline_and_feathers_dark_midtones(self):
        rgba = self.rgba.copy()
        rgba[self.fg] = (142, 104, 72, 255)
        rgba[8, 8] = (4, 4, 4, 255)
        rgba[8, 9] = (65, 65, 65, 255)
        target = {"palette": {"shirt": {"lab": [80., -12., -15.], "hex": "#9cc9d4"}}}
        result, _, layers = rc.recolour(rgba, self.fg, {"shirt": self.fg}, target, self.limits, feather=0)
        _, weight = layers[0]
        self.assertEqual(int(weight[8, 8]), 0)
        self.assertEqual(int(weight[8, 9]), 203)
        np.testing.assert_array_equal(result[8, 8], rgba[8, 8])
