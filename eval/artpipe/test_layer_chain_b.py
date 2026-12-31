"""Part B tests for the layer chain."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import keypoints
import layer_cleanup
import layer_steps
import layer_work
import layerset
from capabilities.layerexport import run as layerexport_run
from capabilities.layerfill import run as layerfill_run
from capabilities.layerorder import run as layerorder_run
from capabilities.layershadow import run as layershadow_run
from capabilities.layerwork import run as layerwork_cap_run


def _make_two_cover_set(w=100, h=80):
    """Background ground + two foreground objects (crate and vase) with clean exact rest."""
    rgb = np.full((h, w, 3), (90, 140, 80), dtype=np.uint8)
    rgb[30:60, 15:45] = (170, 110, 50)   # crate
    rgb[25:55, 60:82] = (50, 90, 180)    # vase
    bg_rgba = np.dstack([rgb.copy(), np.full((h, w), 255, np.uint8)])
    bg_rgba[30:60, 15:45, 3] = 0
    bg_rgba[25:55, 60:82, 3] = 0

    crate_rgba = np.zeros((h, w, 4), np.uint8)
    crate_rgba[30:60, 15:45, :3] = (170, 110, 50)
    crate_rgba[30:60, 15:45, 3] = 255

    vase_rgba = np.zeros((h, w, 4), np.uint8)
    vase_rgba[25:55, 60:82, :3] = (50, 90, 180)
    vase_rgba[25:55, 60:82, 3] = 255

    tree = {
        "schema": "artpipe.parttree/1",
        "width": w, "height": h,
        "parts": [
            {"name": "ground", "id": "L1", "role": "scene", "say": "green lawn ground", "word": "ground", "parent": None},
            {"name": "crate", "id": "L2", "role": "object", "say": "wooden crate", "word": "crate", "parent": None},
            {"name": "vase", "id": "L3", "role": "object", "say": "blue ceramic vase", "word": "vase", "parent": None},
        ],
    }
    ls = layerset.LayerSet(w, h, tree=tree)
    ls.add("ground", bg_rgba, id="L1", role="background", z=0.0)
    ls.add("crate", crate_rgba, id="L2", role="element", z=1.0)
    ls.add("vase", vase_rgba, id="L3", role="element", z=2.0)
    return rgb, ls


def flat_depth():
    """The openings estimate a depth picture when none is given; here a flat one, so that no local model is needed."""
    return mock.patch("layer_depth.estimate", side_effect=lambda paths, **_: [np.zeros(Image.open(p).size[::-1], np.float32) for p in paths])


class TestLayerChainPartB(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_b6_layerfill_uses_fill_behind_choice_sheet_choose_and_preserves_painted(self):
        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_dir = self.tmp / "in_ls"
        ls_path = ls.save(ls_dir)

        plate_whole1 = np.full_like(rgb, (100, 155, 92))
        plate_tight1 = np.full_like(rgb, (112, 162, 104))
        sheet_img = np.full((80, 200, 3), 220, dtype=np.uint8)
        fb_calls = []

        def fake_fill_behind(picture, thing_mask, thing_name, **kw):
            fb_calls.append({"thing_name": thing_name, "choose": kw.get("choose"), "behind": kw.get("behind")})
            sheet_p = Path(kw.get("stage") or self.tmp) / "choice_sheet.png"
            sheet_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(sheet_img).save(sheet_p)
            cands = [
                {"id": "whole_1", "mode": "whole", "seed": 17, "image": None, "patch": plate_whole1, "patch_box": (0, 0, 100, 80), "notes": []},
                {"id": "tight_1", "mode": "tight", "seed": 17, "image": None, "patch": plate_tight1, "patch_box": (0, 0, 100, 80), "notes": []},
            ]
            ch = kw.get("choose")
            if ch == "whole_1":
                return {"status": "ok", "image": plate_whole1.copy(), "sheet": str(sheet_p), "style_mode": "general", "candidates": cands, "chosen": "whole_1"}
            if ch == "tight_1":
                return {"status": "ok", "image": plate_tight1.copy(), "sheet": str(sheet_p), "style_mode": "general", "candidates": cands, "chosen": "tight_1"}
            return {"status": "choose", "image": None, "sheet": str(sheet_p), "style_mode": "general", "candidates": cands, "proposal": None}

        # Step 1: layerfill with default engine calls fill_behind (NEVER layer_fill_model.guarded), returns choice sheet
        d1 = self.tmp / "fill_propose"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fill_behind), \
             mock.patch("layer_fill_model.guarded", side_effect=AssertionError("old guarded fill must not run in layerfill!")):
            out1 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate"},
                d1, lambda p: Path(p), None,
            )
        self.assertEqual(len(fb_calls), 1)
        self.assertTrue((d1 / "choice_sheet.png").is_file(), "layerfill must save choice_sheet.png for the agent")
        fill1 = json.loads((d1 / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(fill1.get("status"), "choose")
        self.assertEqual(fill1.get("sheet"), "choice_sheet.png")
        self.assertLessEqual(layer_cleanup.rest_error(layerset.load(out1), rgb)["max"], 1)

        # Step 2: agent picks choose="whole_1" from proposals without re-running fill_behind on GPU!
        d2 = self.tmp / "fill_choose_1"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=AssertionError("choose from saved proposals must not re-run GPU!")), \
             mock.patch("layer_fill_model.guarded", side_effect=AssertionError("old guarded fill must not run!")):
            out2 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out1), "input": str(pic), "layer": "crate",
                 "choose": "whole_1", "proposals": str(d1 / "fill.json")},
                d2, lambda p: Path(p), None,
            )
        ls2 = layerset.load(out2)
        bg2 = ls2.get("ground")
        self.assertTrue(np.all(bg2.rgba[35:55, 20:40, :3] == (100, 155, 92)), "picked whole_1 pixels must land in behind layer")
        self.assertTrue(np.all(bg2.made[35:55, 20:40] > 0), "picked pixels must be marked in made")
        self.assertLessEqual(layer_cleanup.rest_error(ls2, rgb)["max"], 1)

        # Step 3: agent picks ANOTHER choice ("tight_1") for the same place
        d3 = self.tmp / "fill_choose_2"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=AssertionError("re-choose must not re-run GPU!")):
            out3 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out2), "input": str(pic), "layer": "crate",
                 "choose": {"crate": "tight_1"}, "proposals": str(d1 / "fill.json")},
                d3, lambda p: Path(p), None,
            )
        ls3 = layerset.load(out3)
        self.assertTrue(np.all(ls3.get("ground").rgba[35:55, 20:40, :3] == (112, 162, 104)), "second choose must replace that place")
        self.assertLessEqual(layer_cleanup.rest_error(ls3, rgb)["max"], 1)

        # Step 4: a later step (CPU fill on whole set) MUST preserve the already-painted pixels behind crate!
        d4 = self.tmp / "fill_later_cpu"
        out4 = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out3), "input": str(pic), "engine": "cpu"},
            d4, lambda p: Path(p), None,
        )
        ls4 = layerset.load(out4)
        self.assertTrue(np.all(ls4.get("ground").rgba[35:55, 20:40, :3] == (112, 162, 104)),
                        "already-painted place must be kept untouched by later steps")
        self.assertLessEqual(layer_cleanup.rest_error(ls4, rgb)["max"], 1)

    def test_layerfill_reports_an_implicit_target(self):
        _, layers = _make_two_cover_set()
        step = {"kind": "layerfill", "layerset": str(layers.save(self.tmp / "input"))}
        dest = self.tmp / "fill"
        with mock.patch("layer_fill_shared.fill_behind", return_value={"status": "choose"}):
            layerfill_run.run(step, dest, Path, None)
        self.assertRegex(" ".join(layerfill_run.warnings(step, dest)), r"No layer was named.*crate")

    def test_cpu_fill_rollback_restores_accepted_paint_provenance(self):
        _, layers = _make_two_cover_set()
        ground = layers.get("ground")
        point = (35, 20)
        ground.rgba[point] = (90, 150, 100, 255)
        ground.ways = [{"way": "accepted"}]
        ground.made = np.zeros(ground.alpha.shape, dtype=np.uint8)
        ground.made[point] = 1
        ground.completed = ground.made > 0
        picture = layers.composite()

        def drift(stack, **kwargs):
            stack.get("crate").rgba[point] = (240, 20, 20, 255)
            return stack, {}

        with mock.patch("layer_fill.fill_layers", side_effect=drift):
            filled, _ = layer_steps.fill(layers, picture, leftovers=False)
        after = filled.get("ground")
        np.testing.assert_array_equal(after.rgba[point], ground.rgba[point])
        self.assertEqual(after.ways[after.made[point] - 1], {"way": "accepted"})
        self.assertTrue(after.made[point] and after.completed[point])
        self.assertEqual(layer_cleanup.rest_error(filled, picture)["max"], 0)

    def test_restore_painted_accepts_read_only_rasters(self):
        _, layers = _make_two_cover_set()
        ground = layers.get("ground")
        ground.ways = [{"way": "accepted"}]
        ground.made = np.zeros(ground.alpha.shape, dtype=np.uint8)
        ground.made[1, 2] = 1
        previous = layer_steps._snapshot_painted(layers)
        ground.rgba[1, 2, :3] = 0
        ground.rgba.flags.writeable = False
        layer_steps._restore_painted(layers, previous)
        np.testing.assert_array_equal(ground.rgba[1, 2], previous["ground"][0][1, 2])

    def test_support_engine_reads_the_explicit_shadow_proposal(self):
        rgb, layers = _make_two_cover_set()
        picture = self.tmp / "picture.png"
        mask = self.tmp / "proposal.png"
        Image.fromarray(rgb).save(picture)
        Image.fromarray(np.full(rgb.shape[:2], 255, np.uint8)).save(mask)
        step = {"kind": "layershadow", "input": str(picture), "proposal": str(mask),
                "layerset": str(layers.save(self.tmp / "input")), "engine": "support"}
        dest = self.tmp / "shadows"
        dest.mkdir()
        with mock.patch("layer_shadow.on_receivers", side_effect=lambda _ls, sups: sups) as on_rec, \
             mock.patch("layer_shadow.split", return_value=(layers, [])) as split:
            layershadow_run.run(step, dest, Path, None)
        on_rec.assert_called_once()
        split.assert_called_once()
        supports = split.call_args.args[2]
        self.assertEqual(len(supports), 1)
        np.testing.assert_array_equal(supports[0]["mask"], np.ones(rgb.shape[:2]))

    def test_b7_rest_error_above_1_fails_with_place_and_saves_nothing(self):
        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_dir = self.tmp / "in_ls"
        ls_path = ls.save(ls_dir)

        def _corrupt(layers_obj):
            bad = layers_obj.copy()
            bad.get("crate").rgba[35:45, 20:30, 0] = 250  # +80 error at [20, 35, 30, 45]
            return bad

        # 1. layer_steps.run_fill must refuse and NOT save layerset.json when rest_error > 1
        d_fill = self.tmp / "bad_fill"
        with mock.patch("layer_steps._drawn", return_value=(_corrupt(ls), {"engine": "cpu"})):
            with self.assertRaisesRegex(ValueError, r"at \[20, 35, 30, 45\]|rest"):
                layerfill_run.run({"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "engine": "cpu"},
                                  d_fill, lambda p: Path(p), None)
        self.assertFalse((d_fill / "layerset.json").exists(), "nothing must be saved when rest_error > 1")

        # 1b. Soft-edge pixel (alpha=134 in front layer) MUST NOT drift > 1/255 when layer_steps.fill runs CPU fill
        h, w = 48, 64
        src_soft = np.full((h, w, 4), (95, 75, 18, 255), np.uint8)
        src_soft[:, :20, :3] = (200, 160, 40)
        soft_ls = layerset.LayerSet(w, h)
        bg_rgba = src_soft.copy()
        fg_rgba = np.zeros((h, w, 4), np.uint8)
        fg_rgba[:, 20:, :3] = (95, 75, 18)
        fg_rgba[:, 20:, 3] = 255
        fg_rgba[:, 20:23, 3] = 134
        soft_ls.add("bg_wall", bg_rgba, role="background", z=0.0)
        soft_ls.add("fg_wall", fg_rgba, role="element", z=1.0)
        self.assertEqual(layer_cleanup.rest_error(soft_ls, src_soft)["max"], 0)
        filled_soft, _ = layer_steps.fill(soft_ls, src_soft, engine="cpu", check="off", retry=[], leftovers=True, in_place=False)
        self.assertTrue(layer_cleanup.rest_error(filled_soft, src_soft)["ok"],
                        f"CPU fill drifted under soft edge: {layer_cleanup.rest_error(filled_soft, src_soft)}")

        # 2. layer_steps.run_clean must refuse and NOT save layerset.json when rest_error > 1
        d_clean = self.tmp / "bad_clean"
        with mock.patch("layer_steps.clean", return_value=(_corrupt(ls), {})):
            with self.assertRaisesRegex(ValueError, r"at \[20, 35, 30, 45\]|rest"):
                layer_steps.run_clean({"kind": "layerclean", "layerset": str(ls_path), "input": str(pic)},
                                      d_clean, lambda p: Path(p))
        self.assertFalse((d_clean / "layerset.json").exists(), "nothing must be saved when rest_error > 1")

        # 3. layer_steps.run_order must refuse and NOT save layerset.json when rest_error > 1
        d_ord = self.tmp / "bad_order"
        el_dir = self.tmp / "el_in"
        import layer_discover
        m_c = np.zeros((80, 100), np.float32); m_c[30:60, 15:45] = 1.0
        el_path = layer_discover.save_elements([{"name": "crate", "role": "element", "mask": m_c, "box": [15, 30, 45, 60]}], el_dir, size=(100, 80))
        with mock.patch("layer_steps.order", return_value=(_corrupt(ls), {})):
            with self.assertRaisesRegex(ValueError, r"at \[20, 35, 30, 45\]|rest"):
                layerorder_run.run({"kind": "layerorder", "input": str(pic), "elements": str(el_path)},
                                   d_ord, lambda p: Path(p), None)
        self.assertFalse((d_ord / "layerset.json").exists(), "nothing must be saved when rest_error > 1")

        # 4. layershadow must refuse and NOT save layerset.json when rest_error > 1
        d_sh = self.tmp / "bad_shadow"
        with mock.patch("layer_shadow.split", return_value=(_corrupt(ls), [])):
            with self.assertRaisesRegex(ValueError, r"at \[20, 35, 30, 45\]|rest"):
                layershadow_run.run({"kind": "layershadow", "input": str(pic), "layerset": str(ls_path), "engine": "cpu"},
                                    d_sh, lambda p: Path(p), None)
        self.assertFalse((d_sh / "layerset.json").exists(), "nothing must be saved when rest_error > 1")

    def test_b8_layerwork_under_gaps_runner_paint_and_sam3d_body_pivots(self):
        # Part (a): layerwork do=gaps passes runner + painted behind plate AND works on soft-edged layers (alpha < 255)
        rgb, ls = _make_two_cover_set()
        # Give crate a soft-edged pixel (alpha=200) and attach an already-painted behind plate on ls.source
        ls.get("crate").rgba[35:45, 20:30, 3] = 200
        # Keep exact rest for the test picture by compositing
        src_soft = ls.composite()
        behind_plate = np.full_like(rgb, (105, 150, 95))
        behind_plate[35:45, 20:30] = src_soft[35:45, 20:30, :3]      # there the picture shows what lies behind
        ls.source["behind_plates"] = {"crate": str(self.tmp / "crate_behind.png")}
        Image.fromarray(behind_plate).save(self.tmp / "crate_behind.png")

        gaps_seen = {}
        def fake_exact(rgb_in, rows_in, owner_in, deep_in, **kw):
            gaps_seen.update(kw)
            new_own = owner_in.copy()
            # Open the soft-edged window (35:45, 20:30) from crate (1) to ground (0)
            new_own[35:45, 20:30] = 0
            return new_own, None, [{} for _ in rows_in]

        fake_runner = object()
        with mock.patch("layer_gaps.exact", side_effect=fake_exact), flat_depth():
            out_g, rep_g = layer_work.run(ls, src_soft, "gaps", "crate", runner=fake_runner, dest=self.tmp / "lw_gaps")
        self.assertIs(gaps_seen.get("fill_runner"), fake_runner, "layerwork do=gaps must forward runner to layer_gaps.exact")
        np.testing.assert_array_equal(gaps_seen["behind_map"]["crate"], behind_plate, "layerwork do=gaps must forward already-painted behind plate")
        self.assertEqual(int(out_g.get("crate").alpha[40, 25]), 0, "gaps must open soft-edged pixels, not only alpha==255")

        # Part (b): layerwork do=under forwards the shared runner to the joint builder.
        under_seen = {}
        import importlib.machinery
        stub_ju = types.ModuleType("joint_under")
        stub_ju.__spec__ = importlib.machinery.ModuleSpec("joint_under", None)
        def fake_run_joint(layers_in, tree_in, driver, **kw):
            under_seen.update(kw)
            return layers_in, {"shape": {"target_layer": driver}}
        stub_ju.run_joint = fake_run_joint
        ls_u = ls.copy()
        ls_u.tree["parts"] = [
            {**p, "parent": "ground", "joint": {"x": 30, "y": 58}, "motion": {"kind": "swing", "range": [-10, 10]}}
            if p["name"] == "crate" else p for p in ls_u.tree["parts"]
        ]
        with mock.patch.dict(sys.modules, {"joint_under": stub_ju}):
            layer_work.run(ls_u, src_soft, "under", "crate", runner=fake_runner, dest=self.tmp / "lw_under")
        self.assertIs(under_seen.get("runner"), fake_runner)

        # Part (c): sam3d_body skeleton -> pivots for ANY arbitrary layer names (no English words!)
        w, h = 120, 120
        body_ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "p_root_x", "role": "character", "parent": None},
                {"name": "alpha_torso_9", "role": "object", "parent": "p_root_x"},
                {"name": "beta_sleeve_q", "role": "object", "parent": "alpha_torso_9"},
                {"name": "gamma_boot_z", "role": "object", "parent": "alpha_torso_9"},
            ],
        })
        def _rect(x0, y0, x1, y1, col):
            a = np.zeros((h, w, 4), np.uint8)
            a[y0:y1, x0:x1, :3] = col
            a[y0:y1, x0:x1, 3] = 255
            return a
        body_ls.add("alpha_torso_9", _rect(40, 30, 72, 75, (60, 80, 120)), role="element", z=0.0)
        body_ls.add("beta_sleeve_q", _rect(18, 32, 42, 65, (80, 100, 150)), role="element", z=1.0)
        body_ls.add("gamma_boot_z", _rect(56, 73, 72, 102, (90, 60, 40)), role="element", z=2.0)

        sam3d_doc = {
            "schema": "artpipe.keypoints/1",
            "engine": "sam3d_body",
            "size": [w, h],
            "subjects": [{
                "id": 0, "kind": "person", "box": [18, 15, 75, 105], "body_confidence": 0.95,
                "points": {
                    "neck": {"x": 56.0, "y": 28.0, "confidence": 0.95, "seen": True},
                    "pelvis": {"x": 56.0, "y": 62.0, "confidence": 0.94, "seen": True},
                    "l_shoulder": {"x": 41.0, "y": 36.0, "confidence": 0.93, "seen": True},
                    "l_elbow": {"x": 28.0, "y": 50.0, "confidence": 0.91, "seen": True},
                    "l_wrist": {"x": 22.0, "y": 62.0, "confidence": 0.90, "seen": True},
                    "r_hip": {"x": 62.0, "y": 64.0, "confidence": 0.92, "seen": True},
                    "r_knee": {"x": 64.0, "y": 76.0, "confidence": 0.92, "seen": True},
                    "r_ankle": {"x": 64.0, "y": 95.0, "confidence": 0.91, "seen": True},
                },
            }],
        }
        kp_path = self.tmp / "keypoints.json"
        kp_path.write_text(json.dumps(sam3d_doc), encoding="utf-8")
        bls_path = body_ls.save(self.tmp / "body_ls")
        exp_out = self.tmp / "body_exp"
        layerexport_run.run(
            {"kind": "layerexport", "layerset": str(bls_path), "formats": ["parts"], "pivots": str(kp_path), "verify": False},
            exp_out, lambda p: Path(p), None,
        )
        exp_doc = json.loads((exp_out / "export.json").read_text(encoding="utf-8"))
        self.assertIn("beta_sleeve_q", exp_doc["pivots"]["used"], f"sam3d_body pivots not applied: {exp_doc['pivots']}")
        self.assertIn("gamma_boot_z", exp_doc["pivots"]["used"])
        self.assertIn("alpha_torso_9", exp_doc["pivots"]["used"])
        self.assertEqual(exp_doc["pivots"]["skipped"], [])

        parts_doc = json.loads((exp_out / "parts_export/parts.json").read_text(encoding="utf-8"))
        by_name = {p["name"]: p["pivot"] for p in parts_doc["parts"]}
        # beta_sleeve_q meets alpha_torso_9 right at l_shoulder (41, 36)
        self.assertAlmostEqual(by_name["beta_sleeve_q"]["x"], 41.0, delta=1.0)
        self.assertAlmostEqual(by_name["beta_sleeve_q"]["y"], 36.0, delta=1.0)
        # gamma_boot_z meets alpha_torso_9 right at r_knee (64, 76)
        self.assertAlmostEqual(by_name["gamma_boot_z"]["x"], 64.0, delta=1.0)
        self.assertAlmostEqual(by_name["gamma_boot_z"]["y"], 76.0, delta=1.0)
        # alpha_torso_9 is the torso root -> pelvis (56, 62)
        self.assertAlmostEqual(by_name["alpha_torso_9"]["x"], 56.0, delta=1.0)
        self.assertAlmostEqual(by_name["alpha_torso_9"]["y"], 62.0, delta=1.0)

    def test_b9_shared_fill_sequence_no_cpu_smear_children_outline_and_piece_audit(self):
        import layer_fill
        import layer_fill_model

        # 1. Unused wrappers must be gone from layer_fill and layer_fill_model
        for mod, fn_name in (
            (layer_fill, "fill_behind"),
            (layer_fill, "pick_candidate"),
            (layer_fill, "rejoin_behind"),
            (layer_fill_model, "fill_behind"),
            (layer_fill_model, "fill_sequence"),
            (layer_fill_model, "pick_candidate"),
            (layer_fill_model, "rejoin_behind"),
            (layer_fill_model, "detect_fill_style"),
        ):
            self.assertFalse(hasattr(mod, fn_name), f"unused wrapper {mod.__name__}.{fn_name} must be removed")

        # Build a scene: wooden rail bg + owl body + owl claws (child of owl) + foreground post (in front of owl)
        h, w = 80, 100
        bg_col = np.array([150, 120, 80], np.uint8)
        owl_col = np.array([235, 225, 210], np.uint8)
        claw_col = np.array([20, 20, 25], np.uint8)
        post_col = np.array([60, 130, 70], np.uint8)

        src = np.zeros((h, w, 4), np.uint8)
        src[..., :3] = bg_col
        src[..., 3] = 255
        src[15:55, 25:65, :3] = owl_col
        src[55:65, 35:55, :3] = claw_col     # claws hanging on owl!
        src[40:75, 70:85, :3] = post_col     # unrelated foreground post

        bg_rgba = np.zeros((h, w, 4), np.uint8)
        bg_mask = np.ones((h, w), bool)
        bg_mask[15:55, 25:65] = False
        bg_mask[55:65, 35:55] = False
        bg_mask[40:75, 70:85] = False
        bg_rgba[bg_mask] = (*bg_col, 255)

        owl_rgba = np.zeros((h, w, 4), np.uint8)
        owl_rgba[15:55, 25:65] = (*owl_col, 255)
        claws_rgba = np.zeros((h, w, 4), np.uint8)
        claws_rgba[55:65, 35:55] = (*claw_col, 255)
        post_rgba = np.zeros((h, w, 4), np.uint8)
        post_rgba[40:75, 70:85] = (*post_col, 255)

        ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "rail", "role": "scene", "id": "L1"},
                {"name": "owl", "role": "character", "id": "L2", "say": "barn owl"},
                {"name": "claws", "role": "object", "id": "L3", "parent": "owl", "say": "owl claws"},
                {"name": "post", "role": "object", "id": "L4", "say": "wooden post"},
            ],
        })
        ls.add("rail", bg_rgba, id="L1", role="background", z=0.0)
        ls.add("owl", owl_rgba, id="L2", role="figure", z=1.0)
        ls.add("claws", claws_rgba, id="L3", role="element", z=2.0)
        ls.add("post", post_rgba, id="L4", role="element", z=3.0)
        pic = self.tmp / "owl_scene.png"
        Image.fromarray(src[..., :3]).save(pic)
        ls_path = ls.save(self.tmp / "owl_ls")

        # 2. Default layerfill (layer="owl") MUST:
        #    - NOT run CPU smear on rail (rail stays transparent under owl until agent picks!)
        #    - NOT modify owl or claws RGBA (zero rims bleed!)
        #    - Pass owl UNION claws outline into fill_behind AND pass post as neighbours!
        #    - Audit candidates so a candidate that left the dark claws intact NEVER says passed=True!
        seen_fb = {}
        plate_with_claws = np.full((h, w, 3), bg_col, np.uint8)
        plate_with_claws[55:65, 35:55] = claw_col  # owl body removed, dark claws STILL visible!
        plate_clean = np.full((h, w, 3), bg_col, np.uint8)

        def fake_fill_behind(picture, thing_mask, thing_name, **kw):
            seen_fb["mask"] = np.asarray(thing_mask, dtype=bool).copy()
            seen_fb["belongs"] = kw.get("belongs")
            seen_fb["neighbours"] = kw.get("neighbours")
            st = Path(kw["stage"])
            st.mkdir(parents=True, exist_ok=True)
            sh = st / "sheet.png"
            Image.fromarray(plate_clean).save(sh)
            return {
                "status": "choose",
                "style_mode": "general",
                "sheet": str(sh),
                "proposal": None,
                "candidates": [
                    # Deliberately pretend upstream marked claws-leftover candidate passed=True!
                    {"id": "whole_1", "mode": "whole", "seed": 17, "notes": [], "passed": True,
                     "image": plate_with_claws},
                    {"id": "tight_1", "mode": "tight", "seed": 17, "notes": [], "passed": True,
                     "image": plate_clean},
                ],
            }

        out_dir = self.tmp / "owl_fill"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fill_behind), \
             mock.patch("layer_steps._drawn", side_effect=AssertionError("shared layerfill must NOT run CPU smear!")):
            ls_out = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "owl"},
                out_dir, lambda p: Path(p), None,
            )
        # Outline included claws!
        self.assertTrue(seen_fb["mask"][60, 45], "fill_behind outline must include attached child claws")
        self.assertTrue(seen_fb["mask"][30, 40], "fill_behind outline must include owl body")
        self.assertIsNotNone(seen_fb["neighbours"], "foreground layer post must be passed as neighbours")
        self.assertTrue(np.asarray(seen_fb["neighbours"], bool)[55, 75])
        # Foreground owl & claws untouched (zero rims bleed!), rail NOT smeared by CPU!
        loaded = layerset.load(ls_out)
        self.assertTrue(np.array_equal(loaded.get("owl").rgba, owl_rgba), "owl RGBA must be untouched (no rim bleed)")
        self.assertTrue(np.array_equal(loaded.get("claws").rgba, claws_rgba), "claws RGBA must be untouched")
        self.assertEqual(int(loaded.get("rail").alpha[30, 40]), 0, "rail must not receive CPU smear before choose")
        # Candidate audit caught the leftover dark claws on whole_1 and did NOT say passed=True!
        fdoc = json.loads((out_dir / "fill.json").read_text(encoding="utf-8"))
        c_by_id = {c["id"]: c for c in fdoc["candidates"]}
        self.assertNotEqual(c_by_id["whole_1"].get("passed"), True,
                            f"candidate with leftover claws must NEVER say passed=True: {c_by_id['whole_1']}")
        self.assertIn("piece_may_remain", c_by_id["whole_1"].get("notes") or [])
        self.assertTrue(c_by_id["tight_1"].get("passed"), f"clean removal should pass: {c_by_id['tight_1']}")

        # 3. proposals + choose WITHOUT repeating layer MUST default to prop_doc['layer'] ('owl')!
        out_choose = self.tmp / "owl_choose"
        with mock.patch("layer_steps._drawn", side_effect=AssertionError("choose must NOT run CPU smear!")):
            ls_ch = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_out), "input": str(pic),
                 "proposals": str(out_dir / "fill.json"), "choose": "tight_1"},
                out_choose, lambda p: Path(p), None,
            )
        ch_doc = json.loads((out_choose / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(ch_doc["chosen"], {"owl": "tight_1"})
        loaded_ch = layerset.load(ls_ch)
        self.assertEqual(tuple(loaded_ch.get("rail").rgba[30, 40, :3].tolist()), tuple(bg_col.tolist()))
        self.assertEqual(tuple(loaded_ch.get("rail").rgba[60, 45, :3].tolist()), tuple(bg_col.tolist()))

        # 4. Multiple layers front-to-back (`layers=["post", "owl"]`) calls layer_fill_shared.fill_sequence!
        seen_seq = {}
        def fake_fill_sequence(picture, things, **kw):
            seen_seq["names"] = [t["name"] for t in things]
            seen_seq["count"] = len(things)
            st = Path(kw["stage"])
            st.mkdir(parents=True, exist_ok=True)
            sh = st / "seq_sheet.png"
            Image.fromarray(plate_clean).save(sh)
            return {"status": "ok", "image": plate_clean, "sheet": str(sh),
                    "steps": [{"name": t["name"], "status": "not looked at"} for t in things]}

        out_seq = self.tmp / "owl_seq"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=fake_fill_sequence), \
             mock.patch("layer_steps._lift_search", return_value=lambda _img, _w: []), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: None), \
             mock.patch("layer_steps._drawn", side_effect=AssertionError("fill_sequence must NOT run CPU smear!")):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic),
                 "layers": ["owl", "post"], "unattended": True},
                out_seq, lambda p: Path(p), None,
            )
        self.assertEqual(seen_seq["count"], 2)
        # Front-to-back order: post (z=3) before owl (z=1)!
        self.assertEqual(seen_seq["names"][0], "wooden post")
        self.assertEqual(seen_seq["names"][1], "barn owl")

    def test_b10_layerfill_uses_layer_rounds_lift_for_ownership_and_soft_edges(self):
        # 1. Old background-broadcast helper must be completely gone.
        self.assertFalse(hasattr(layer_steps, "_apply_behind_plate"))

        # 2. Fault 1 regression: multiple backgrounds + half-covered bell behind foreground louver.
        # Only bell gets lower-bell pixels, floor gets floor pixels, side wall gets side wall,
        # and far upper wall gets ZERO pixels from the louver area.
        h, w = 120, 120
        col_far = np.array([190, 185, 165], np.uint8)
        col_side = np.array([150, 130, 100], np.uint8)
        col_floor = np.array([95, 105, 120], np.uint8)
        col_bell = np.array([175, 140, 55], np.uint8)
        col_louver = np.array([75, 45, 30], np.uint8)

        # Emptied scene (without louver): upper far wall (y<30), side walls (x<25 or x>=95, y>=30),
        # floor (y>=85, 25<=x<95), bell (35<=y<95, 40<=x<80).
        emptied = np.zeros((h, w, 3), np.uint8)
        emptied[:30, :] = col_far
        emptied[30:, :] = col_side
        emptied[85:, 25:95] = col_floor
        bell_full = np.zeros((h, w), bool)
        bell_full[35:95, 40:80] = True
        emptied[bell_full] = col_bell

        louver_mask = np.zeros((h, w), bool)
        louver_mask[70:115, 20:100] = True
        src = emptied.copy()
        src[louver_mask] = col_louver

        def _rgba(mask, rgb_val):
            a = np.zeros((h, w, 4), np.uint8)
            a[mask, :3] = rgb_val
            a[mask, 3] = 255
            return a

        m_far = np.zeros((h, w), bool); m_far[:30, :] = True
        m_side = np.zeros((h, w), bool); m_side[30:, :] = True
        m_side[85:, 25:95] = False
        m_side &= ~bell_full & ~louver_mask
        m_floor = np.zeros((h, w), bool); m_floor[85:, 25:95] = True; m_floor &= ~bell_full & ~louver_mask
        # Make sure a visible strip of floor sits outside louver_mask (e.g. left of x=20? extend floor to x=15..105)
        emptied[85:, 15:105] = col_floor
        emptied[bell_full] = col_bell
        src = emptied.copy()
        src[louver_mask] = col_louver
        m_side = np.zeros((h, w), bool); m_side[30:, :] = True
        m_side[85:, 15:105] = False
        m_side &= ~bell_full & ~louver_mask
        m_floor = np.zeros((h, w), bool); m_floor[85:, 15:105] = True; m_floor &= ~bell_full & ~louver_mask
        m_bell_vis = bell_full & ~louver_mask

        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "reserved_ids": ["L1", "L2", "L3", "L4", "L5"],
            "parts": [
                {"name": "wall_far", "id": "L1", "role": "scene", "word": "wall", "say": "upper wall", "parent": None},
                {"name": "wall_side", "id": "L2", "role": "scene", "word": "belfry wall", "say": "side wall", "parent": None},
                {"name": "floor", "id": "L3", "role": "scene", "word": "floor", "say": "stone floor", "parent": None},
                {"name": "bell", "id": "L4", "role": "object", "word": "bell", "say": "bronze bell", "parent": None},
                {"name": "louver", "id": "L5", "role": "object", "word": "louver", "say": "oak louver", "parent": None},
            ],
            "orders": [
                {"front": "louver", "behind": "bell", "at": [40, 70, 80, 95], "by": "test", "sure": 0.9},
                {"front": "bell", "behind": "wall_side", "at": [40, 35, 80, 85], "by": "test", "sure": 0.9},
            ],
        }
        depth_map = np.full((h, w), 0.1, np.float32)
        depth_map[30:, :] = 0.3
        depth_map[85:, 15:105] = 0.4
        depth_map[bell_full] = 0.6
        depth_map[louver_mask] = 0.9
        recipe = {"schema": "artpipe.source_recipe/1", "family": "klein", "checkpoint": "test.safetensors"}
        ls = layerset.LayerSet(w, h, tree=tree, depth=depth_map, source={"recipe": recipe, "reserved_ids": ["L1", "L2", "L3", "L4", "L5"]})
        ls.add("wall_far", _rgba(m_far, col_far), id="L1", role="background", z=0.0)
        ls.add("wall_side", _rgba(m_side, col_side), id="L2", role="background", z=1.0)
        ls.add("floor", _rgba(m_floor, col_floor), id="L3", role="background", z=2.0)
        ls.add("bell", _rgba(m_bell_vis, col_bell), id="L4", role="element", z=3.0)
        ls.add("louver", _rgba(louver_mask, col_louver), id="L5", role="element", z=4.0)

        pic_p = self.tmp / "belfry.png"
        Image.fromarray(src).save(pic_p)
        ls_p = ls.save(self.tmp / "belfry_in")
        prop_dir = self.tmp / "belfry_prop"
        (prop_dir / "candidates/louver").mkdir(parents=True)
        Image.fromarray(emptied).save(prop_dir / "candidates/louver/tight_2.png")
        (prop_dir / "fill.json").write_text(json.dumps({
            "engine": "klein-4b", "layer": "louver",
            "candidate_files": {"louver": {"tight_2": "candidates/louver/tight_2.png"}},
        }), encoding="utf-8")

        floor_full = np.zeros((h, w), bool); floor_full[85:, 15:105] = True; floor_full &= ~bell_full
        def fake_search_factory(_dest, _warns):
            def search(_after, words):
                out = []
                if "bell" in words:
                    out.append({"word": "bell", "source": "test", "role": "object", "score": 0.92, "mask": bell_full.astype(np.float32)})
                if "floor" in words:
                    out.append({"word": "floor", "source": "test", "role": "scene", "score": 0.88, "mask": floor_full.astype(np.float32)})
                return out
            return search

        out_dir = self.tmp / "belfry_choose"
        with mock.patch("layer_steps._lift_search", side_effect=fake_search_factory), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: depth_map):
            out_ls_p = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p), "input": str(pic_p),
                 "proposals": str(prop_dir / "fill.json"), "choose": "tight_2"},
                out_dir, lambda p: Path(p), None,
            )
        res_ls = layerset.load(out_ls_p)
        # IDs, recipe, depth, tree preserved!
        self.assertEqual([la.id for la in res_ls.ordered()], ["L1", "L2", "L3", "L4", "L5"])
        self.assertEqual(res_ls.source.get("recipe"), recipe)
        self.assertIsNotNone(res_ls.depth)
        # Bell is now WHOLE (including lower half previously under louver)!
        bell_a = res_ls.get("bell").alpha
        self.assertTrue(np.all(bell_a[75:92, 45:75] == 255), "bell must be whole behind louver")
        self.assertTrue(np.all(res_ls.get("bell").rgba[75:92, 45:75, :3] == col_bell))
        # wall_far (top) got ZERO pixels in louver area!
        self.assertFalse(np.any(res_ls.get("wall_far").alpha[louver_mask] > 0), "far wall must hold zero pixels from louver")
        # wall_side holds ZERO bell pixels and ZERO floor pixels!
        self.assertFalse(np.any(res_ls.get("wall_side").alpha[75:92, 45:75] > 0), "side wall must not hold bell")
        self.assertFalse(np.any(res_ls.get("wall_side").alpha[98:112, 30:90] > 0), "side wall must not hold floor")
        # floor holds the floor behind louver, and ZERO bell pixels!
        self.assertTrue(np.all(res_ls.get("floor").alpha[98:112, 30:90] == 255), "floor must hold floor behind louver")
        self.assertFalse(np.any(res_ls.get("floor").alpha[75:92, 45:75] > 0), "floor must not hold bell")
        # What bell still covers of wall_side stays open (transparent) and is named in fill.json!
        self.assertFalse(np.any(res_ls.get("wall_side").alpha[42:65, 45:75] > 0), "what bell still covers must stay open")
        fdoc = json.loads((out_dir / "fill.json").read_text(encoding="utf-8"))
        self.assertTrue(any(o.get("covered_by") == "bell" and o.get("layer") == "wall_side" for o in fdoc.get("open", ())),
                        f"open cover by bell must be reported: {fdoc.get('open')}")
        self.assertLessEqual(layer_cleanup.rest_error(res_ls, src)["max"], 1)

        # 3. Fault 2 regression: soft-edge leafy tree over sky must leave ZERO leaf outline in sky!
        sky_col = np.array([180, 215, 250], np.uint8)
        leaf_col = np.array([35, 165, 45], np.uint8)
        yy, xx = np.mgrid[:h, :w]
        dist = np.hypot(xx - 60.0, yy - 60.0)
        soft_a = np.clip((26.0 - dist) / 4.0 + 0.5, 0.0, 1.0)
        sky_clean = np.broadcast_to(sky_col, (h, w, 3)).copy()
        src_leaf = np.rint(soft_a[..., None] * leaf_col + (1.0 - soft_a[..., None]) * sky_clean).astype(np.uint8)

        # Simulate pre-fill layerset where sky under soft edge mistakenly held blended source colour!
        sky_rgba = np.dstack([src_leaf.copy(), np.full((h, w), 255, np.uint8)])
        sky_rgba[soft_a >= 1.0, 3] = 0
        tree_rgba = np.dstack([np.broadcast_to(leaf_col, (h, w, 3)).copy(), np.rint(soft_a * 255).astype(np.uint8)])
        ls_leaf = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "sky", "id": "L1", "role": "scene", "word": "sky", "say": "blue sky", "parent": None},
                {"name": "tree", "id": "L2", "role": "object", "word": "tree", "say": "green tree", "parent": None},
            ],
        })
        ls_leaf.add("sky", sky_rgba, id="L1", role="background", z=0.0)
        ls_leaf.add("tree", tree_rgba, id="L2", role="element", z=1.0)
        # Ensure exact rest before fill
        layer_cleanup.restore_exact(ls_leaf, src_leaf, 1)

        leaf_pic = self.tmp / "leaf.png"
        Image.fromarray(src_leaf).save(leaf_pic)
        leaf_ls_p = ls_leaf.save(self.tmp / "leaf_in")
        leaf_prop = self.tmp / "leaf_prop"
        (leaf_prop / "candidates/tree").mkdir(parents=True)
        Image.fromarray(sky_clean).save(leaf_prop / "candidates/tree/whole_1_tight_join.png")
        (leaf_prop / "fill.json").write_text(json.dumps({
            "engine": "klein-4b", "layer": "tree",
            "candidate_files": {"tree": {"whole_1_tight_join": "candidates/tree/whole_1_tight_join.png"}},
        }), encoding="utf-8")

        leaf_out = self.tmp / "leaf_choose"
        out_leaf_p = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(leaf_ls_p), "input": str(leaf_pic),
             "proposals": str(leaf_prop / "fill.json"), "choose": "whole_1_tight_join"},
            leaf_out, lambda p: Path(p), None,
        )
        res_leaf = layerset.load(out_leaf_p)
        sky_after = res_leaf.get("sky")
        # Every single pixel of sky (including under soft leaf edges!) must be clean blue sky!
        self.assertTrue(np.all(sky_after.alpha == 255), "sky must be completely opaque with no leaf holes")
        max_sky_err = int(np.abs(sky_after.rgba[..., :3].astype(int) - sky_clean.astype(int)).max())
        self.assertLessEqual(max_sky_err, 1, f"leaf outline stayed in sky! max_err={max_sky_err}")
        self.assertLessEqual(layer_cleanup.rest_error(res_leaf, src_leaf)["max"], 1)

    def test_b11_saved_choice_binding_and_other_step_paint_preserved(self):
        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_path = ls.save(self.tmp / "in_ls")

        plate_w1 = np.full_like(rgb, (100, 155, 92))
        plate_t1 = np.full_like(rgb, (112, 162, 104))

        def fake_fb(picture, thing_mask, thing_name, **kw):
            sp = Path(kw["stage"]) / "sheet.png"
            sp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(plate_w1).save(sp)
            return {
                "status": "choose", "image": None, "sheet": str(sp), "style_mode": "general",
                "candidates": [
                    {"id": "whole_1", "mode": "whole", "seed": 77, "engine": "klein-4b", "image": plate_w1, "notes": []},
                    {"id": "tight_1", "mode": "tight", "seed": 78, "engine": "klein-4b", "image": plate_t1, "notes": []},
                ],
                "proposal": None,
            }

        d1 = self.tmp / "prop"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fb):
            out1 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate", "seed": 17},
                d1, lambda p: Path(p), None,
            )

        # 1. Layer ID changed (L2 -> L90) must fail with one clear sentence and save nothing.
        ls_id = layerset.load(out1)
        ls_id.get("crate").id = "L90"
        for p in ls_id.tree["parts"]:
            if p["name"] == "crate":
                p["id"] = "L90"
        ls_id_p = ls_id.save(self.tmp / "ls_id_changed")
        d_bad_id = self.tmp / "bad_id"
        with self.assertRaisesRegex(ValueError, r"layer ID changed from 'L2' to 'L90'"):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_id_p), "input": str(pic),
                 "proposals": str(d1 / "fill.json"), "choose": "whole_1"},
                d_bad_id, lambda p: Path(p), None,
            )
        self.assertFalse((d_bad_id / "layerset.json").exists())

        # 2. Picture changed must fail with one clear sentence and save nothing.
        pic2 = self.tmp / "pic2.png"
        rgb2 = rgb.copy()
        rgb2[5, 5] = (10, 20, 30)
        Image.fromarray(rgb2).save(pic2)
        d_bad_pic = self.tmp / "bad_pic"
        with self.assertRaisesRegex(ValueError, r"picture changed"):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out1), "input": str(pic2),
                 "proposals": str(d1 / "fill.json"), "choose": "whole_1"},
                d_bad_pic, lambda p: Path(p), None,
            )
        self.assertFalse((d_bad_pic / "layerset.json").exists())

        # 3. Outline changed must fail with one clear sentence and save nothing.
        ls_outl = layerset.load(out1)
        ls_outl.get("crate").rgba = ls_outl.get("crate").rgba.copy()
        ls_outl.get("crate").rgba[28:30, 15:45] = (170, 110, 50, 255)
        ls_outl_p = ls_outl.save(self.tmp / "ls_outline_changed")
        d_bad_outl = self.tmp / "bad_outl"
        with self.assertRaisesRegex(ValueError, r"outline of 'crate' changed"):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_outl_p), "input": str(pic),
                 "proposals": str(d1 / "fill.json"), "choose": "whole_1"},
                d_bad_outl, lambda p: Path(p), None,
            )
        self.assertFalse((d_bad_outl / "layerset.json").exists())

        # 4. Accepted paint added by another step behind crate after proposals were made must fail and save nothing.
        ls_p = layerset.load(out1)
        bg = ls_p.get("ground")
        bg.rgba = bg.rgba.copy()
        bg.rgba[40:45, 25:30] = (215, 30, 215, 255)
        bg.made = np.zeros((80, 100), dtype=np.uint8)
        bg.made[40:45, 25:30] = 1
        bg.ways = [{"way": "manual_touchup"}]
        ls_p_path = ls_p.save(self.tmp / "ls_paint_changed")
        d_bad_paint = self.tmp / "bad_paint"
        with self.assertRaisesRegex(ValueError, r"accepted paint behind 'crate' changed"):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p_path), "input": str(pic),
                 "proposals": str(d1 / "fill.json"), "choose": "whole_1"},
                d_bad_paint, lambda p: Path(p), None,
            )
        self.assertFalse((d_bad_paint / "layerset.json").exists())

        # 5. If another step ALREADY painted pixels BEFORE proposals were made, applying the choice preserves those pixels!
        d_pre = self.tmp / "prop_pre_paint"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fb):
            out_pre = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p_path), "input": str(pic), "layer": "crate"},
                d_pre, lambda p: Path(p), None,
            )
        d_pre_ch = self.tmp / "prop_pre_choose"
        out_pre_ch = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out_pre), "input": str(pic),
             "proposals": str(d_pre / "fill.json"), "choose": "whole_1", "seed": 999},
            d_pre_ch, lambda p: Path(p), None,
        )
        res_pre = layerset.load(out_pre_ch)
        self.assertTrue(np.all(res_pre.get("ground").rgba[40:45, 25:30, :3] == (215, 30, 215)),
                        "accepted paint from another step must survive untouched")
        self.assertTrue(np.all(res_pre.get("ground").rgba[50:55, 25:30, :3] == (100, 155, 92)),
                        "unpainted part of crate hole must get chosen candidate")
        # Stamped way must carry saved candidate seed (77), NOT receiving step seed (999)!
        fb_ways = [w for w in res_pre.get("ground").ways if w.get("way") == "fill_behind"]
        self.assertEqual(fb_ways[0]["seed"], 77)

        # 6. Re-pick directly from the replay report (d_pre_ch/fill.json) must succeed (plates copied & binding preserved).
        d_repick = self.tmp / "prop_repick"
        out_repick = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out_pre_ch), "input": str(pic),
             "proposals": str(d_pre_ch / "fill.json"), "choose": "tight_1", "seed": 111},
            d_repick, lambda p: Path(p), None,
        )
        res_repick = layerset.load(out_repick)
        self.assertTrue(np.all(res_repick.get("ground").rgba[40:45, 25:30, :3] == (215, 30, 215)))
        self.assertTrue(np.all(res_repick.get("ground").rgba[50:55, 25:30, :3] == (112, 162, 104)))
        fb_ways2 = [w for w in res_repick.get("ground").ways if w.get("way") == "fill_behind" and w.get("candidate") == "tight_1"]
        self.assertEqual(fb_ways2[0]["seed"], 78)

    def test_saved_choice_binds_source_alpha_as_well_as_rgb(self):
        rgb, ls = _make_two_cover_set()
        source = np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
        binding = layer_steps._proposal_binding(ls, source, "crate")
        source[0, 0, 3] = 128
        with self.assertRaisesRegex(ValueError, "picture changed"):
            layer_steps._check_proposal_binding(ls, source, "crate", binding)

    def test_b12_sequence_stop_for_choice_and_resume_without_repeating_edits(self):
        # Overlapping stack: A (front) over B (middle) over receiver (back).
        h, w = 96, 96
        col_rec = np.array([90, 140, 100], np.uint8)
        col_b = np.array([60, 100, 190], np.uint8)
        col_a = np.array([210, 80, 60], np.uint8)

        m_b_full = np.zeros((h, w), bool); m_b_full[24:72, 24:72] = True
        m_a = np.zeros((h, w), bool); m_a[36:76, 36:76] = True
        m_b_vis = m_b_full & ~m_a

        plate_no_ab = np.broadcast_to(col_rec, (h, w, 3)).copy()
        plate_no_a = plate_no_ab.copy()
        plate_no_a[m_b_full] = col_b
        src = plate_no_a.copy()
        src[m_a] = col_a

        def _rgba(mask, col):
            a = np.zeros((h, w, 4), np.uint8)
            a[mask, :3] = col
            a[mask, 3] = 255
            return a

        ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "reserved_ids": ["L1", "L2", "L3"],
            "parts": [
                {"name": "receiver", "id": "L1", "role": "scene", "word": "wall", "say": "green wall", "parent": None},
                {"name": "B", "id": "L2", "role": "object", "word": "box", "say": "blue box", "parent": None},
                {"name": "A", "id": "L3", "role": "object", "word": "ball", "say": "red ball", "parent": None},
            ],
        })
        ls.add("receiver", _rgba(~(m_a | m_b_vis), col_rec), id="L1", role="background", z=0.0)
        ls.add("B", _rgba(m_b_vis, col_b), id="L2", role="element", z=1.0)
        ls.add("A", _rgba(m_a, col_a), id="L3", role="element", z=2.0)

        pic = self.tmp / "ab_rec.png"
        Image.fromarray(src).save(pic)
        ls_p = ls.save(self.tmp / "ab_in")

        seq_calls = []

        def fake_fill_sequence(picture, things, **kw):
            names = [t["name"] for t in things]
            seq_calls.append(names)
            st = Path(kw["stage"])
            st.mkdir(parents=True, exist_ok=True)
            sh = st / "sheet.png"
            first = things[0]
            plate = plate_no_a if "ball" in first["name"] else plate_no_ab
            Image.fromarray(plate).save(sh)
            cands = [{"id": "whole_1", "mode": "whole", "seed": 42, "engine": "klein-4b", "image": plate, "notes": []}]
            return {
                "status": "choose", "current_step": 1, "sheet": str(sh),
                "candidates": cands, "remaining": things[1:], "image": picture,
                "steps": [{"step": 1, "name": first["name"], "status": "choose", "sheet": str(sh), "candidates": cands}],
            }

        def fake_search_factory(*_args):
            def search(after, words):
                if "box" in words:
                    box_m = np.abs(after.astype(int) - col_b.astype(int)).max(axis=2) < 25
                    if box_m.sum() > 100:
                        return [{"word": "box", "source": "test", "role": "object", "score": 0.95, "mask": box_m.astype(np.float32)}]
                return []
            return search

        # Step 1: sequence stops at A for a choice, saving candidates, position, remaining, and current_picture.
        d1 = self.tmp / "seq_1"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=fake_fill_sequence), \
             mock.patch("layer_steps._lift_search", side_effect=fake_search_factory), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: None):
            out1 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p), "input": str(pic), "layers": ["B", "A"]},
                d1, lambda p: Path(p), None,
            )
        f1 = json.loads((d1 / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(f1["status"], "choose")
        self.assertEqual(f1["sequence"]["ordered_targets"], ["A", "B"])
        self.assertEqual(f1["sequence"]["done"], [])
        self.assertEqual(f1["sequence"]["current"], "A")
        self.assertEqual(f1["sequence"]["remaining"], ["B"])
        self.assertIn("whole_1", f1["candidate_files"]["A"])
        self.assertTrue((d1 / f1["sequence"]["current_picture"]).is_file())
        self.assertEqual(len(seq_calls), 1)

        from capabilities.layerfill import plan as lf_plan
        with self.assertRaisesRegex(ValueError, "cannot be resumed"):
            lf_plan.validate({"kind": "layerfill", "engine": "cpu",
                              "proposals": str(d1 / "fill.json"), "choose": "whole_1"})
        for bad_eng in ("sdxl", "qwen_layered"):
            with self.assertRaisesRegex(ValueError, "was removed"):
                lf_plan.validate({"kind": "layerfill", "engine": bad_eng,
                                  "proposals": str(d1 / "fill.json"), "choose": "whole_1"})

        # Step 2: resume with choice for A -> MUST NOT re-run A's edits; applies A and stops at B for choice!
        d2 = self.tmp / "seq_2"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=fake_fill_sequence), \
             mock.patch("layer_steps._lift_search", side_effect=fake_search_factory), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: None):
            out2 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out1), "input": str(pic),
                 "proposals": str(d1 / "fill.json"), "choose": "whole_1", "edit_model": "qwenedit"},
                d2, lambda p: Path(p), None,
            )
        f2 = json.loads((d2 / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(f2["status"], "choose")
        self.assertEqual(f2["engine"], "qwenedit")
        self.assertEqual(f2["licence"]["engine"], "qwenedit")
        self.assertEqual(f2["sequence"]["done"], ["A"])
        self.assertEqual(f2["sequence"]["current"], "B")
        self.assertEqual(f2["sequence"]["remaining"], [])
        self.assertEqual(len(seq_calls), 2)
        self.assertEqual(seq_calls[1], ["blue box"], "resumed step must run ONLY B, never repeating A")
        self.assertIn("whole_1", f2["candidate_files"]["B"])
        # B already received its uncovered part behind A!
        ls2 = layerset.load(out2)
        self.assertTrue(np.all(ls2.get("B").alpha[42:66, 42:66] == 255), "B must be completed behind A")

        # The saved working picture has the old colours. A separately edited original
        # (with its matching LayerSet) must not be allowed to use that working plate.
        changed = layerset.load(out2)
        changed.get("receiver").rgba = changed.get("receiver").rgba.copy()
        changed.get("receiver").rgba[0, 0, :3] = (14, 13, 12)
        changed_path = changed.save(self.tmp / "different_set")
        changed_pic = self.tmp / "changed.png"
        Image.fromarray(changed.composite()).save(changed_pic)
        with (mock.patch("layer_steps._apply_lift_to_layerset",
                         side_effect=AssertionError("stale plate reached paint application")),
              self.assertRaisesRegex(ValueError, "picture changed")):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(changed_path), "input": str(changed_pic),
                 "proposals": str(d2 / "fill.json"), "choose": "whole_1"},
                self.tmp / "stale_resume", Path, None,
            )

        # Step 3: resume with choice for B -> ZERO new GPU edits!
        d3 = self.tmp / "seq_3"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=AssertionError("final resume must not run any new edit!")), \
             mock.patch("layer_steps._lift_search", side_effect=fake_search_factory), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: None):
            out3 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out2), "input": str(pic),
                 "proposals": str(d2 / "fill.json"), "choose": "whole_1"},
                d3, lambda p: Path(p), None,
            )
        f3 = json.loads((d3 / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(f3["status"], "ok")
        self.assertEqual(f3["sequence"]["done"], ["A", "B"])
        self.assertEqual(f3["sequence"]["remaining"], [])
        for ref in f3["candidate_files"].values():
            for path in ref.values():
                self.assertTrue((d3 / path).is_file(), path)
        self.assertLessEqual(layer_cleanup.rest_error(layerset.load(out3), src)["max"], 1)

    def test_b13_overlapping_sequence_searches_next_outline_and_unblocks_lifted(self):
        # Overlapping stack: A (front) over B (middle) over receiver (back), plus an accepted manual paint
        # patch on receiver outside A's hole and inside B's hole (must survive both lifts!).
        h, w = 96, 96
        col_rec = np.array([90, 140, 100], np.uint8)
        col_b = np.array([60, 100, 190], np.uint8)
        col_a = np.array([210, 80, 60], np.uint8)
        col_manual = np.array([215, 30, 215], np.uint8)

        m_b_full = np.zeros((h, w), bool); m_b_full[24:72, 24:72] = True
        m_a = np.zeros((h, w), bool); m_a[36:76, 36:76] = True
        m_ab = m_a & m_b_full
        m_b_vis = m_b_full & ~m_a
        m_a_only = m_a & ~m_b_full

        plate_no_ab = np.broadcast_to(col_rec, (h, w, 3)).copy()
        plate_no_a = plate_no_ab.copy()
        plate_no_a[m_b_full] = col_b
        src = plate_no_a.copy()
        src[m_a] = col_a

        def _rgba(mask, col):
            a = np.zeros((h, w, 4), np.uint8)
            a[mask, :3] = col
            a[mask, 3] = 255
            return a

        rec_rgba = _rgba(~(m_a | m_b_vis), col_rec)
        # Pre-existing accepted paint from another step hidden under B \ A (must stay untouched!)
        rec_rgba[26:32, 26:32] = (*col_manual, 255)
        rec_made = np.zeros((h, w), np.uint8)
        rec_made[26:32, 26:32] = 1

        ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "reserved_ids": ["L1", "L2", "L3"],
            "parts": [
                {"name": "receiver", "id": "L1", "role": "scene", "word": "wall", "say": "green wall", "parent": None},
                {"name": "B", "id": "L2", "role": "object", "word": "box", "say": "blue box", "parent": None},
                {"name": "A", "id": "L3", "role": "object", "word": "ball", "say": "red ball", "parent": None},
            ],
            "orders": [
                {"front": "A", "behind": "B", "at": [36, 36, 72, 72], "by": "test", "sure": 0.9},
                {"front": "B", "behind": "receiver", "at": [24, 24, 72, 72], "by": "test", "sure": 0.9},
            ],
        })
        ls.add("receiver", rec_rgba, id="L1", role="background", z=0.0, made=rec_made, ways=[{"way": "manual_touchup"}])
        ls.add("B", _rgba(m_b_vis, col_b), id="L2", role="element", z=1.0)
        ls.add("A", _rgba(m_a, col_a), id="L3", role="element", z=2.0)

        pic = self.tmp / "ab_overlap.png"
        Image.fromarray(src).save(pic)
        ls_p = ls.save(self.tmp / "ab_overlap_in")

        seen_calls = []

        def fake_fill_sequence(picture, things, **kw):
            item = things[0]
            seen_calls.append({
                "name": item["name"],
                "mask": np.asarray(item["mask"], bool).copy(),
                "neighbours": None if item.get("neighbours") is None else np.asarray(item["neighbours"], bool).copy(),
                "picture": np.asarray(picture, np.uint8).copy(),
            })
            plate = plate_no_a if "ball" in item["name"] else plate_no_ab
            st = Path(kw["stage"])
            st.mkdir(parents=True, exist_ok=True)
            sh = st / "sheet.png"
            Image.fromarray(plate).save(sh)
            cands = [{"id": "whole_1", "mode": "whole", "seed": 51, "engine": "klein-4b", "image": plate, "notes": []}]
            if kw.get("unattended"):
                return {
                    "status": "ok", "image": plate, "sheet": str(sh), "candidates": cands,
                    "steps": [{"step": 1, "name": item["name"], "status": "not looked at", "chosen": "whole_1", "image": plate}],
                }
            return {
                "status": "choose", "current_step": 1, "sheet": str(sh), "candidates": cands, "image": picture,
                "steps": [{"step": 1, "name": item["name"], "status": "choose", "sheet": str(sh), "candidates": cands}],
            }

        def fake_search_factory(*_args):
            def search(after, words):
                if "box" in words:
                    box_m = np.abs(after.astype(int) - col_b.astype(int)).max(axis=2) < 25
                    if box_m.sum() > 100:
                        return [{"word": "box", "source": "test", "role": "object", "score": 0.95, "mask": box_m.astype(np.float32)}]
                return []
            return search

        # Unattended overlapping sequence: A -> B -> receiver
        d_auto = self.tmp / "seq_auto"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=fake_fill_sequence), \
             mock.patch("layer_steps._lift_search", side_effect=fake_search_factory), \
             mock.patch("layer_steps._lift_depth", return_value=lambda _img: None):
            out_auto = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p), "input": str(pic),
                 "layers": ["B", "A"], "unattended": True},
                d_auto, lambda p: Path(p), None,
            )

        self.assertEqual([c["name"] for c in seen_calls], ["red ball", "blue box"])
        # Step 2 (B) MUST receive the emptied picture (without A), B's FULL outline (including A ∩ B),
        # and NO blocking neighbours from already-lifted A!
        b_call = seen_calls[1]
        self.assertTrue(np.array_equal(b_call["picture"], plate_no_a), "B must be edited on emptied picture without A")
        self.assertTrue(np.all(b_call["mask"][42:66, 42:66]), "B's outline must include newly revealed A ∩ B region")
        self.assertIsNone(b_call["neighbours"], "already-lifted A must no longer block B as a neighbour")

        res = layerset.load(out_auto)
        # B is completely whole (including A ∩ B).
        self.assertTrue(np.all(res.get("B").alpha[m_b_full] == 255), "B must be whole")
        self.assertTrue(np.all(res.get("B").rgba[m_b_full, :3] == col_b))
        # Receiver is completely painted under A \ B, A ∩ B, AND B \ A (zero hole under A ∩ B!).
        rec_after = res.get("receiver")
        self.assertTrue(np.all(rec_after.alpha == 255), "receiver must have zero holes under A, B, or A ∩ B")
        self.assertTrue(np.all(rec_after.rgba[m_ab, :3] == col_rec), "receiver must be painted under A ∩ B")
        self.assertTrue(np.all(rec_after.rgba[m_a_only, :3] == col_rec), "receiver must be painted under A \\ B")
        # Accepted paint from manual_touchup inside B \ A survived untouched!
        self.assertTrue(np.all(rec_after.rgba[26:32, 26:32, :3] == col_manual),
                        "accepted paint from another step must survive sequence lift")
        # Open covers must be empty (neither A nor B still blocks receiver).
        f_auto = json.loads((d_auto / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(f_auto.get("open", []), [], f"already-lifted A and B must not appear as open covers: {f_auto.get('open')}")
        self.assertLessEqual(layer_cleanup.rest_error(res, src)["max"], 1)

    def test_b14_layerfill_plan_and_run_parity(self):
        from capabilities.layerfill import plan as lf_plan
        import model_profiles

        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_path = ls.save(self.tmp / "ls_in")

        # 1. Default (klein-4b), klein-9b (non-commercial!), qwenedit, and flux3-klein:
        #    plan.py (needs, missing_model_groups, licence, plan_notes) MUST match run_fill (fill.json)!
        cases = [
            (None, "klein", "klein-4b", "comfy/klein", "edit", "yes"),
            ("klein-9b", "klein-9b", "klein-9b", "comfy/klein", "flux2-klein-9b", "no"),
            ("qwenedit", "qwenedit", "qwenedit", "comfy/qwenedit", "qwenedit", "yes"),
            ("flux3-klein", "flux3-klein", "flux3-klein", "comfy/klein", "flux3-klein", "conditional"),
        ]
        plate = np.full_like(rgb, (100, 155, 92))
        for em, exp_eng, exp_em, exp_broker, exp_lock, exp_comm in cases:
            step = {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate"}
            if em is not None:
                step["edit_model"] = em
            lf_plan.validate(step)
            self.assertEqual(lf_plan.needs(step), {"group": exp_broker}, em)
            plan_lic = lf_plan.licence(step)["fill"]
            self.assertEqual(plan_lic["engine"], exp_eng, em)
            self.assertEqual(plan_lic["edit_model"], exp_em, em)
            self.assertEqual(plan_lic["commercial_use"], exp_comm, em)
            with mock.patch.object(model_profiles, "installed", lambda _name: False), \
                 mock.patch("paths.loader_path", lambda _root, _rel: self.tmp / "nonexistent_weight"):
                miss = [g for g, _, _ in lf_plan.missing_model_groups(step)]
            self.assertEqual(miss, [exp_lock], em)
            self.assertIn(exp_em, " ".join(lf_plan.plan_notes(step)))

            seen_em = []
            def _fake_fb(picture, mask, name, **kw):
                seen_em.append(kw.get("edit_model"))
                return {
                    "status": "choose", "image": None, "sheet": None, "style_mode": "general",
                    "candidates": [{"id": "whole_1", "mode": "whole", "seed": 17, "engine": kw.get("edit_model"), "image": plate, "notes": []}],
                    "proposal": None,
                }
            out_d = self.tmp / f"run_{exp_em}"
            with mock.patch("layer_fill_shared.fill_behind", side_effect=_fake_fb):
                layerfill_run.run(step, out_d, lambda p: Path(p), None)
            self.assertEqual(seen_em, [exp_em])
            fdoc = json.loads((out_d / "fill.json").read_text(encoding="utf-8"))
            self.assertEqual(fdoc["engine"], exp_eng)
            self.assertEqual(fdoc["edit_model"], exp_em)
            self.assertEqual(fdoc["licence"], plan_lic, f"run licence diverged from plan licence for {exp_em}")

        # 2. Invalid edit_model or mixing edit_model with cpu/sdxl fails validate cleanly.
        with self.assertRaisesRegex(ValueError, "unsupported edit_model"):
            lf_plan.validate({"kind": "layerfill", "layerset": str(ls_path), "edit_model": "bogus-model"})
        with self.assertRaisesRegex(ValueError, "edit_model"):
            lf_plan.validate({"kind": "layerfill", "layerset": str(ls_path), "engine": "cpu", "edit_model": "qwenedit"})
        with self.assertRaisesRegex(ValueError, "was removed"):
            lf_plan.validate({"kind": "layerfill", "layerset": str(ls_path), "engine": "sdxl", "edit_model": "qwenedit"})

        # 3. Read-only proposals+choose replay reports no model needs, no missing models, and saved proposal licence.
        prop_q = self.tmp / "run_qwenedit" / "fill.json"
        replay_step = {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic),
                       "proposals": str(prop_q), "choose": "whole_1"}
        self.assertEqual(lf_plan.needs(replay_step), {})
        self.assertEqual(list(lf_plan.missing_model_groups(replay_step)), [])
        self.assertEqual(lf_plan.licence(replay_step)["fill"]["engine"], "qwenedit")
        self.assertIn("without re-running", " ".join(lf_plan.plan_notes(replay_step)))

        # 4. Stopped sequence with remaining targets still plans edit model needs & licence!
        seq_prop = self.tmp / "seq_pending_fill.json"
        seq_prop.write_text(json.dumps({
            "engine": "klein-9b", "edit_model": "klein-9b",
            "sequence": {"ordered_targets": ["crate", "ball"], "done": [], "current": "crate", "remaining": ["ball"]},
        }), encoding="utf-8")
        seq_resume = {"kind": "layerfill", "layerset": str(ls_path), "proposals": str(seq_prop), "choose": "whole_1"}
        self.assertEqual(lf_plan.needs(seq_resume), {"group": "comfy/klein"})
        self.assertEqual(lf_plan.licence(seq_resume)["fill"]["engine"], "klein-9b")
        self.assertEqual(lf_plan.licence(seq_resume)["fill"]["commercial_use"], "no")

        # 5. Explicit non-shared engine (cpu) routes through _drawn rather than running fill_behind; removed engines fail cleanly.
        d_cpu = self.tmp / "run_cpu"
        cpu_step = {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "engine": "cpu"}
        self.assertEqual(lf_plan.needs(cpu_step), {"group": "cpu"})
        self.assertEqual(lf_plan.licence(cpu_step)["fill"]["engine"], "cpu")
        with mock.patch("layer_steps._drawn", return_value=(ls.copy(), {"engine": "cpu"})) as m_drawn, \
             mock.patch("layer_fill_shared.fill_behind", side_effect=AssertionError("cpu must not run fill_behind")):
            layerfill_run.run(cpu_step, d_cpu, lambda p: Path(p), None)
        self.assertEqual(m_drawn.call_args.kwargs["engine"], "cpu")
        f_cpu = json.loads((d_cpu / "fill.json").read_text(encoding="utf-8"))
        self.assertEqual(f_cpu["engine"], "cpu")
        self.assertEqual(f_cpu["licence"]["engine"], "cpu")
        with self.assertRaisesRegex(ValueError, "was removed"):
            lf_plan.validate({"kind": "layerfill", "layerset": str(ls_path), "engine": "sdxl"})

    def test_plan_for_same_job_fill_choice_uses_the_earlier_model(self):
        import job_fit
        import main
        from capabilities.layerfill import plan as lf_plan

        _, layers = _make_two_cover_set()
        layers.save(self.tmp / "in")
        first = {"id": "first", "kind": "layerfill", "layerset": "in/layerset.json",
                 "layers": ["crate", "vase"], "edit_model": "qwenedit"}
        resume = {"id": "resume", "kind": "layerfill", "layerset": "@first",
                  "proposals": "@first/fill.json", "choose": "whole_1"}
        with (mock.patch.object(main, "ROOT", self.tmp),
              mock.patch.object(main, "diagnostic_hardware", return_value={"devices": []})):
            answer = main.plan({"steps": [first, resume]})
        self.assertTrue(answer["ok"])
        self.assertEqual(answer["step_licenses"]["resume"]["fill"]["engine"], "qwenedit")
        steps = answer["steps"]
        self.assertEqual(lf_plan.needs(steps[-1]), {"group": "comfy/qwenedit"})
        self.assertEqual(lf_plan.licence(steps[-1])["fill"]["edit_model"], "qwenedit")
        self.assertIn("qwenedit", " ".join(lf_plan.plan_notes(steps[-1])))
        self.assertGreater(lf_plan.vram_mib(steps[-1]), 0)
        self.assertEqual(job_fit.drawn_by(steps[-1], "comfy/qwenedit"), "qwenedit")
        self.assertNotIn("edit_model", json.loads(json.dumps(steps[-1])))

    def test_plan_propagates_a_fill_model_through_two_same_job_choices(self):
        import main
        from capabilities.layerfill import plan as lf_plan

        _, layers = _make_two_cover_set()
        layers.save(self.tmp / "in")
        # 3-target sequence: second and third still have remaining targets; fourth is pick-only (0 VRAM!).
        first = {"id": "first", "kind": "layerfill", "layerset": "in/layerset.json",
                 "layers": ["crate", "vase", "lamp"], "edit_model": "klein-4b"}
        second = {"id": "second", "kind": "layerfill", "layerset": "@first",
                  "proposals": "@first/fill.json", "choose": "whole_1", "edit_model": "qwenedit-lightning8"}
        third = {"id": "third", "kind": "layerfill", "layerset": "@second",
                 "proposals": "@second/fill.json", "choose": "whole_2"}
        fourth = {"id": "fourth", "kind": "layerfill", "layerset": "@third",
                  "proposals": "@third/fill.json", "choose": "whole_3"}
        # Single-target same-job resume can never run a model -> 0 VRAM, empty needs!
        one_first = {"id": "one_first", "kind": "layerfill", "layerset": "in/layerset.json",
                     "layer": "crate", "edit_model": "qwenedit"}
        one_pick = {"id": "one_pick", "kind": "layerfill", "layerset": "@one_first",
                    "proposals": "@one_first/fill.json", "choose": "whole_1"}
        with mock.patch.object(main, "ROOT", self.tmp):
            steps = main.validate({"steps": [first, second, third, fourth]})["steps"]
            one_steps = main.validate({"steps": [one_first, one_pick]})["steps"]
            # Non-shared engines cannot be resumed with proposals+choose; refused in one sentence at plan time.
            legacy_first = {k: v for k, v in dict(first, engine="cpu").items() if k != "edit_model"}
            no_override = {k: v for k, v in second.items() if k != "edit_model"}
            with self.assertRaisesRegex(ValueError, "non-shared engine"):
                main.validate({"steps": [legacy_first, no_override]})
            with self.assertRaisesRegex(ValueError, "was removed"):
                main.validate({"steps": [first, dict(no_override, engine="sdxl")]})
            with self.assertRaisesRegex(ValueError, "cannot be resumed"):
                main.validate({"steps": [first, dict(no_override, engine="cpu")]})
        # Third step still has 1 remaining target -> propagates qwenedit-lightning8!
        self.assertEqual(lf_plan.needs(steps[2]), {"group": "comfy/qwenedit"})
        self.assertEqual(lf_plan.licence(steps[2])["fill"]["edit_model"], "qwenedit-lightning8")
        self.assertGreater(lf_plan.vram_mib(steps[2]), 0)
        self.assertIn("qwenedit-lightning8", " ".join(lf_plan.plan_notes(steps[2])))
        # Fourth step (0 remaining) and single-target pick reserve NO GPU memory!
        for pick_only in (steps[3], one_steps[1]):
            self.assertEqual(lf_plan.needs(pick_only), {})
            self.assertEqual(lf_plan.vram_mib(pick_only), 0)
            self.assertEqual(lf_plan.weights(pick_only, []), [])
            self.assertEqual(list(lf_plan.missing_model_groups(pick_only)), [])
            self.assertIn("without re-running", " ".join(lf_plan.plan_notes(pick_only)))

    def test_b16_repick_accepts_post_lift_outline_and_rejects_external_outline_edit(self):
        # Soft-edged foreground over background: layer_rounds.lift refines the matte across alpha>=128.
        h, w = 96, 96
        yy, xx = np.mgrid[:h, :w]
        dist = np.hypot(xx - 48.0, yy - 48.0)
        # Wide soft halo (alpha 0..255 over 10 px) over textured background so lift shifts pixels across 128!
        alpha_init = np.clip((26.0 - dist) / 10.0 + 0.5, 0.0, 1.0)
        bg_col = np.zeros((h, w, 3), np.uint8)
        bg_col[..., 0] = 85 + ((xx * 3) % 25)
        bg_col[..., 1] = 145 + ((yy * 2) % 20)
        bg_col[..., 2] = 90
        fg_col = np.full((h, w, 3), (180, 90, 50), np.uint8)
        src = np.rint(alpha_init[..., None] * fg_col + (1.0 - alpha_init[..., None]) * bg_col).astype(np.uint8)

        # Slightly wider initial mask (like SAM 3 before matte refinement!) so lift contracts alpha>=128 cleanly.
        init_fg_a = np.rint(np.clip((28.0 - dist) / 6.0 + 0.5, 0.0, 1.0) * 255).astype(np.uint8)
        fg_rgba = np.dstack([src.copy(), init_fg_a])
        bg_rgba = np.dstack([src.copy(), np.where(init_fg_a >= 250, 0, 255).astype(np.uint8)])
        ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "reserved_ids": ["L1", "L2"],
            "parts": [
                {"name": "bg", "id": "L1", "role": "scene", "word": "ground", "parent": None},
                {"name": "pack", "id": "L2", "role": "object", "word": "backpack", "parent": None},
            ],
        })
        ls.add("bg", bg_rgba, id="L1", role="background", z=0.0)
        ls.add("pack", fg_rgba, id="L2", role="element", z=1.0)
        layer_cleanup.restore_exact(ls, src, 1)

        pic = self.tmp / "soft_repick.png"
        Image.fromarray(src).save(pic)
        ls_p = ls.save(self.tmp / "soft_in")

        plate_1 = bg_col.copy()
        plate_2 = np.clip(bg_col.astype(int) + np.array([20, -15, 25]), 0, 255).astype(np.uint8)

        def fake_fb(picture, mask, name, **kw):
            return {
                "status": "choose", "image": None, "sheet": None, "style_mode": "general", "proposal": None,
                "candidates": [
                    {"id": "cand_1", "mode": "whole", "seed": 17, "engine": "klein-4b", "image": plate_1, "notes": []},
                    {"id": "cand_2", "mode": "whole", "seed": 18, "engine": "klein-4b", "image": plate_2, "notes": []},
                ],
            }

        d1, d2, d3, d4 = self.tmp / "rp1", self.tmp / "rp2", self.tmp / "rp3", self.tmp / "rp4"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fb):
            out1 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_p), "input": str(pic), "layer": "pack", "look": False},
                d1, lambda p: Path(p), None,
            )
        pre_sha = layer_steps._core_outline_sha256(layerset.load(out1), "pack")
        out2 = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out1), "input": str(pic),
             "proposals": str(d1 / "fill.json"), "choose": "cand_1", "look": False},
            d2, lambda p: Path(p), None,
        )
        post_sha = layer_steps._core_outline_sha256(layerset.load(out2), "pack")
        self.assertNotEqual(pre_sha, post_sha, "test setup must exercise matte refinement shifting alpha>=128")

        # 1. Re-pick cand_2 using replay report d2/fill.json -> MUST SUCCEED!
        out3 = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out2), "input": str(pic),
             "proposals": str(d2 / "fill.json"), "choose": "cand_2", "look": False},
            d3, lambda p: Path(p), None,
        )
        self.assertLessEqual(layer_cleanup.rest_error(layerset.load(out3), src)["max"], 1)
        self.assertEqual(tuple(layerset.load(out3).get("bg").rgba[48, 48, :3].tolist()), tuple(plate_2[48, 48].tolist()))

        # 2. Re-pick cand_1 using ORIGINAL report d1/fill.json on out2 -> MUST ALSO SUCCEED!
        out4 = layerfill_run.run(
            {"kind": "layerfill", "layerset": str(out2), "input": str(pic),
             "proposals": str(d1 / "fill.json"), "choose": "cand_1", "look": False},
            d4, lambda p: Path(p), None,
        )
        self.assertEqual(tuple(layerset.load(out4).get("bg").rgba[48, 48, :3].tolist()), tuple(plate_1[48, 48].tolist()))

        # 3. External outline edit on pack -> STILL REJECTED!
        ls_bad = layerset.load(out2)
        ls_bad.get("pack").rgba = ls_bad.get("pack").rgba.copy()
        ls_bad.get("pack").rgba[2:8, 2:8] = (200, 100, 50, 255)
        bad_p = ls_bad.save(self.tmp / "soft_bad")
        with self.assertRaisesRegex(ValueError, r"outline of 'pack' changed"):
            layerfill_run.run(
                {"kind": "layerfill", "layerset": str(bad_p), "input": str(pic),
                 "proposals": str(d2 / "fill.json"), "choose": "cand_2", "look": False},
                self.tmp / "rp_bad", lambda p: Path(p), None,
            )

    def test_b15_behind_plates_paths_relative_and_portable_across_move(self):
        import shutil

        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_path = ls.save(self.tmp / "ls_in")

        plate = np.full_like(rgb, (104, 158, 94))
        d_orig = self.tmp / "orig_fill"
        with mock.patch(
            "layer_fill_shared.fill_behind",
            return_value={
                "status": "not looked at", "image": plate, "chosen": "whole_1", "proposal": "whole_1",
                "style_mode": "general", "sheet": None,
                "candidates": [{"id": "whole_1", "mode": "whole", "seed": 17, "engine": "klein-4b", "image": plate, "notes": []}],
            },
        ):
            out_orig = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate", "unattended": True},
                d_orig, lambda p: Path(p), None,
            )

        # 1. behind_plates in layerset.json MUST be relative, never absolute!
        ls_doc = json.loads(out_orig.read_text(encoding="utf-8"))
        bp_ref = ls_doc["source"]["behind_plates"]["crate"]
        self.assertEqual(bp_ref, "behind_plates/crate.png")
        self.assertFalse(Path(bp_ref).is_absolute())
        self.assertTrue((d_orig / bp_ref).is_file())

        # 2. Move the entire layerset folder to a new location (deleting the original!) and run layerwork do=gaps.
        d_moved = self.tmp / "moved_bundle"
        shutil.move(str(d_orig), str(d_moved))
        self.assertFalse(d_orig.exists())
        ls_moved = layerset.load(d_moved / "layerset.json")
        gaps_seen = {}

        def fake_exact(rgb_in, rows_in, owner_in, deep_in, **kw):
            gaps_seen.update(kw)
            new_own = owner_in.copy()
            new_own[35:45, 20:30] = 0
            return new_own, None, [{} for _ in rows_in]

        with mock.patch("layer_gaps.exact", side_effect=fake_exact), flat_depth():
            out_g, _ = layer_work.run(ls_moved, rgb, "gaps", "crate", dest=self.tmp / "lw_moved")
        saved_plate = np.asarray(Image.open(d_moved / bp_ref).convert("RGB"))
        np.testing.assert_array_equal(gaps_seen["behind_map"]["crate"], saved_plate, "layerwork gaps must resolve relative behind_plates after move")
        self.assertEqual(tuple(gaps_seen["behind_map"]["crate"][40, 25].tolist()), (104, 158, 94))

        # 3. Re-saving to a third directory copies behind_plates and keeps the path relative!
        d_resave = self.tmp / "resaved_set"
        resaved_p = out_g.save(d_resave)
        shutil.rmtree(d_moved)
        rs_doc = json.loads(resaved_p.read_text(encoding="utf-8"))
        self.assertEqual(rs_doc["source"]["behind_plates"]["crate"], "behind_plates/crate.png")
        self.assertTrue((d_resave / "behind_plates/crate.png").is_file())

    def test_ways_records_single_edit_seed_not_step_seed(self):
        rgb, ls = _make_two_cover_set()
        pic = self.tmp / "pic.png"
        Image.fromarray(rgb).save(pic)
        ls_path = ls.save(self.tmp / "in_ls_seed")
        plate_1 = np.full_like(rgb, (95, 148, 86))
        plate_2 = np.full_like(rgb, (108, 160, 98))
        sheet_img = np.full((80, 200, 3), 220, dtype=np.uint8)

        def fake_fb(picture, thing_mask, thing_name, **kw):
            sd1, sd2 = kw["seeds"]
            sheet_p = Path(kw.get("stage") or self.tmp) / "choice_sheet.png"
            sheet_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(sheet_img).save(sheet_p)
            cands = [
                {"id": "whole_1", "mode": "whole", "seed": sd1, "engine": "klein-4b", "patch": plate_1, "patch_box": (0, 0, 100, 80), "notes": []},
                {"id": "whole_2", "mode": "whole", "seed": sd2, "engine": "klein-4b", "patch": plate_2, "patch_box": (0, 0, 100, 80), "notes": []},
                {"id": "whole_2_own", "mode": "whole", "seed": sd2, "engine": "source", "patch": plate_2, "patch_box": (0, 0, 100, 80), "notes": []},
            ]
            ch = kw.get("choose")
            if ch:
                img = plate_2 if "2" in str(ch) else plate_1
                return {"status": "ok", "image": img.copy(), "sheet": str(sheet_p), "style_mode": "general", "candidates": cands, "chosen": ch}
            return {"status": "choose", "image": None, "sheet": str(sheet_p), "style_mode": "general", "candidates": cands, "proposal": None}

        # 1. Single fill_behind with step seed=42 choosing whole_2 (edit seed=43) -> ways records seed=43, not 42.
        flat_d = lambda files, **_: [np.zeros((80, 100), np.float32) for _ in files]
        d1 = self.tmp / "single_w2"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fb), \
             mock.patch("layer_depth.estimate", side_effect=flat_d):
            out1 = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate", "seed": 42, "choose": "whole_2", "look": False},
                d1, lambda p: Path(p), None,
            )
        ways1 = layerset.load(out1).get("ground").ways
        self.assertEqual(len(ways1), 1)
        self.assertEqual((ways1[0]["candidate"], ways1[0]["seed"], ways1[0]["engine"]), ("whole_2", 43, "klein-4b"))

        # 2. Proposals saved from seed=42, then chosen in a second step with default step seed=17 -> ways records 43 + source!
        d_prop = self.tmp / "prop_42"
        with mock.patch("layer_fill_shared.fill_behind", side_effect=fake_fb), \
             mock.patch("layer_depth.estimate", side_effect=flat_d):
            out_p = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layer": "crate", "seed": 42, "look": False},
                d_prop, lambda p: Path(p), None,
            )
        d_pick = self.tmp / "pick_w2_own"
        with mock.patch("layer_depth.estimate", side_effect=flat_d):
            out_pick = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(out_p), "input": str(pic), "layer": "crate",
                 "proposals": str(d_prop / "fill.json"), "choose": "whole_2_own", "look": False},
                d_pick, lambda p: Path(p), None,
            )
        ways_pick = layerset.load(out_pick).get("ground").ways
        self.assertEqual(len(ways_pick), 1)
        self.assertEqual((ways_pick[0]["candidate"], ways_pick[0]["seed"], ways_pick[0]["engine"]), ("whole_2_own", 43, "source"))

        # 3. fill_sequence with step seed=70 where step 1 picks whole_2 (seed 71) and step 2 picks whole_1 (seed 70).
        def fake_seq(picture, things, **kw):
            sd1, sd2 = kw["seeds"]
            cands = [
                {"id": "whole_1", "mode": "whole", "seed": sd1, "engine": "klein-4b", "notes": []},
                {"id": "whole_2", "mode": "whole", "seed": sd2, "engine": "klein-4b", "notes": []},
            ]
            return {
                "status": "ok", "image": plate_2.copy(), "sheet": None,
                "steps": [
                    {"step": 1, "name": things[0]["name"], "status": "ok", "image": plate_2.copy(), "chosen": "whole_2", "candidates": cands},
                    {"step": 2, "name": things[1]["name"], "status": "ok", "image": plate_1.copy(), "chosen": "whole_1", "candidates": cands},
                ],
            }

        d_seq = self.tmp / "seq_70"
        with mock.patch("layer_fill_shared.fill_sequence", side_effect=fake_seq), \
             mock.patch("layer_depth.estimate", side_effect=flat_d):
            out_seq = layerfill_run.run(
                {"kind": "layerfill", "layerset": str(ls_path), "input": str(pic), "layers": ["vase", "crate"], "seed": 70, "unattended": True, "look": False},
                d_seq, lambda p: Path(p), None,
            )
        ways_seq = {w["for"]: (w["candidate"], w["seed"]) for w in layerset.load(out_seq).get("ground").ways}
        self.assertEqual(ways_seq, {"vase": ("whole_2", 71), "crate": ("whole_1", 70)})


if __name__ == "__main__":
    unittest.main()
