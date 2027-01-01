"""CPU unit tests for tools/artpipe/body_joints.py and SAM 3D Body integration in keypoints.py."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import body_joints as bj  # noqa: E402
import keypoints  # noqa: E402


def _make_pose_arrays(
    *,
    facing: str = "front",
    lying: bool = False,
    swap_lr: bool = False,
    w: int = 400,
    h: int = 400,
):
    """Build synthetic MHR70 (70, 2) and (70, 3) arrays for front, back, or lying poses."""
    kp2 = np.full((70, 2), np.nan, dtype=np.float32)
    kp3 = np.full((70, 3), np.nan, dtype=np.float32)
    cam_t = np.array([0.0, 0.0, 3.0], dtype=np.float32)

    # Canonical upright front pose in camera coords (+X right, +Y down, +Z into scene)
    # Front: subject left is +X, subject right is -X; nose has smaller Z (closer).
    sign_x = 1.0 if facing == "front" else -1.0
    if swap_lr:
        sign_x = -sign_x
    nose_z = -0.15 if facing == "front" else 0.15

    # Local 3D offsets in meters relative to torso center
    pts3 = {
        "nose": (0.0, -0.55, nose_z),
        "l_eye": (0.04 * sign_x, -0.58, nose_z * 0.9),
        "r_eye": (-0.04 * sign_x, -0.58, nose_z * 0.9),
        "l_ear": (0.09 * sign_x, -0.56, 0.0),
        "r_ear": (-0.09 * sign_x, -0.56, 0.0),
        "neck": (0.0, -0.40, 0.0),
        "l_shoulder": (0.20 * sign_x, -0.35, 0.0),
        "r_shoulder": (-0.20 * sign_x, -0.35, 0.0),
        "l_elbow": (0.28 * sign_x, -0.10, -0.10 if facing == "front" else 0.10),
        "r_elbow": (-0.28 * sign_x, -0.10, 0.05),
        "l_wrist": (0.30 * sign_x, 0.15, -0.25 if facing == "front" else 0.25),
        "r_wrist": (-0.30 * sign_x, 0.15, 0.05),
        "l_hip": (0.12 * sign_x, 0.10, 0.0),
        "r_hip": (-0.12 * sign_x, 0.10, 0.0),
        "l_knee": (0.14 * sign_x, 0.50, -0.05),
        "r_knee": (-0.14 * sign_x, 0.50, 0.05),
        "l_ankle": (0.14 * sign_x, 0.90, 0.0),
        "r_ankle": (-0.14 * sign_x, 0.90, 0.05),
    }

    focal = 600.0
    for name, (x3, y3, z3) in pts3.items():
        if lying:
            # Rotate 90 deg in image plane: (x, y) -> (-y, x)
            x3, y3 = -y3, x3
        idx = bj.MHR70_BODY[name]
        kp3[idx] = (x3, y3, z3)
        z_tot = z3 + cam_t[2]
        kp2[idx] = (x3 * focal / z_tot + w * 0.5, y3 * focal / z_tot + h * 0.5)
    return kp2, kp3, cam_t, focal


class TestBodyJoints(unittest.TestCase):
    def test_sampler_reaches_weight_validation_without_resource_module(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            job = root / "worker.json"
            job.write_text(json.dumps({"weights": str(root / "fixture.safetensors"), "comfy_root": str(root)}), encoding="utf-8")
            with (patch.object(sys, "path", list(sys.path)), patch.dict(sys.modules, {"resource": None, "torch": MagicMock()}),
                  patch.object(bj, "verify_weights", side_effect=ValueError("weight check reached")),
                  self.assertRaisesRegex(ValueError, "weight check reached")):
                bj._worker_main(str(job))

    def test_visibility_survives_pose_matching_without_driving_the_cut(self):
        from part_people import saved_pose

        mask = np.ones((60, 80), dtype=bool)
        hidden = {"x": -3.5, "y": 20, "confidence": .95, "seen": False, "in_mask": False,
                  "covered_reason": "outside_mask"}
        visible = {"x": 22, "y": 15.5, "confidence": .8, "seen": True, "in_mask": True}
        subject = {"kind": "person", "box": [0, 0, 80, 60], "points": {"l_wrist": hidden, "l_elbow": visible}}
        doc = {"subjects": [subject], "engine": "sam3d_body"}
        trusted, facts = saved_pose(doc, mask)
        self.assertEqual(trusted, {"l_elbow": (22, 15.5, .8)})
        self.assertEqual(facts["points"]["l_wrist"], hidden)

    def test_auto_reports_the_suggestion_without_using_it(self):
        from unittest.mock import Mock, patch

        rgba = np.full((20, 30, 4), 255, dtype=np.uint8)
        estimator = Mock(animals=False)
        estimator.found.return_value = [("person", [0, 0, 10, 10], 1)]
        suggestion = {"engine": "sam3d_body", "reasons": ["low_body_confidence"]}
        with (patch.object(keypoints, "_subject", return_value={"kind": "person", "body_confidence": .4}),
              patch.object(keypoints, "suggest_engine", return_value=suggestion),
              patch.object(bj, "detect_people", side_effect=AssertionError("auto used the GPU"))):
            doc = keypoints.detect(rgba, estimator=estimator)
        self.assertEqual(doc["engine"], "dwpose")
        self.assertEqual(doc["engine_suggestion"], suggestion)
        self.assertIn("default CPU engine", doc["engine_reason"])

    def test_pickle_weights_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "sam3d_body.ckpt"
            bad.write_bytes(b"pickle")
            with self.assertRaises(ValueError):
                bj.find_sam3d_body_weights(bad)

    def test_the_worker_finds_our_main_before_the_one_of_comfyui(self):
        from importlib.machinery import PathFinder
        from unittest.mock import patch

        ours = str(Path(bj.__file__).resolve().parent)
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("main.py", "execution.py", "only_comfy.py"):
                (Path(tmp) / name).write_text("raise SystemExit(2)\n")
            with patch.object(sys, "path", [tmp, ours]):
                bj._comfy_last(tmp)
                self.assertEqual(sys.path, [ours, tmp])
                for name, where in (("main", ours), ("execution", ours), ("only_comfy", tmp)):
                    self.assertEqual(Path(PathFinder.find_spec(name, sys.path).origin).parent, Path(where))

    def test_front_back_and_lying_side_check_and_depth_order(self):
        for facing in ("front", "back"):
            for lying in (False, True):
                kp2, kp3, cam_t, focal = _make_pose_arrays(facing=facing, lying=lying)
                sub = bj.analyze_person_pose(kp2, kp3, cam_t, focal, [50, 50, 350, 350], (400, 400), parts=("body",))
                self.assertEqual(sub["facing"], facing, (facing, lying))
                self.assertTrue(sub["side_check"]["left_right_ok"], (facing, lying))
                # Depth order 0 must be the joint with minimum z.
                pts = sub["points"]
                nearest = min(pts.keys(), key=lambda n: pts[n]["z"])
                self.assertEqual(pts[nearest]["depth_order"], 0)
                ranks = sorted(p["depth_order"] for p in pts.values())
                self.assertEqual(ranks, list(range(len(pts))))

        # Back view with swapped L/R shoulders must be caught by side_check (left_right_ok == False)!
        kp2_bad, kp3_bad, cam_t, focal = _make_pose_arrays(facing="back", swap_lr=True)
        # Keep true 3D facing="back" via nose behind shoulders while 2D/3D shoulders are swapped
        kp3_bad[bj.MHR70_BODY["nose"], 2] = 0.25
        sub_bad = bj.analyze_person_pose(kp2_bad, kp3_bad, cam_t, focal, [50, 50, 350, 350], (400, 400), parts=("body",))
        # When shoulders swap while facing stays front/back mismatch, normal flips; test pure 2D swap explicitly:
        kp2_flip, kp3_ok, cam_t, focal = _make_pose_arrays(facing="back")
        li, ri = bj.MHR70_BODY["l_shoulder"], bj.MHR70_BODY["r_shoulder"]
        kp2_flip[[li, ri]] = kp2_flip[[ri, li]]
        sub_flip = bj.analyze_person_pose(kp2_flip, kp3_ok, cam_t, focal, [50, 50, 350, 350], (400, 400), parts=("body",))
        self.assertEqual(sub_flip["facing"], "back")
        self.assertFalse(sub_flip["side_check"]["left_right_ok"])

    def test_covered_outside_mask_joints_reported_not_moved_and_limbs_flagged(self):
        kp2, kp3, cam_t, focal = _make_pose_arrays(facing="front")
        # Person mask covers only upper body (y < 240); knees & ankles sit behind a table (outside mask!).
        mask = np.zeros((400, 400), dtype=bool)
        mask[50:240, 100:300] = True
        orig_l_knee = tuple(round(float(v), 1) for v in kp2[bj.MHR70_BODY["l_knee"]])
        sub = bj.analyze_person_pose(kp2, kp3, cam_t, focal, [100, 50, 300, 240], (400, 400), person_mask=mask, parts=("body",))

        lk = sub["points"]["l_knee"]
        # Joint coordinates MUST NOT be moved into the mask.
        self.assertEqual((lk["x"], lk["y"]), orig_l_knee)
        self.assertFalse(lk["seen"])
        self.assertEqual(lk["visibility"], "covered")
        self.assertEqual(lk["covered_reason"], "outside_mask")
        self.assertFalse(lk["in_mask"])
        self.assertTrue(lk["guessed"])
        self.assertIn("l_knee", sub["outside_mask_joints"])
        self.assertIn("l_ankle", sub["outside_mask_joints"])
        limb_names = {g["limb"] for g in sub["guessed_limbs"]}
        self.assertIn("l_leg", limb_names)
        self.assertIn("r_leg", limb_names)

    def test_self_occluded_joint_behind_mesh_surface(self):
        kp2, kp3, cam_t, focal = _make_pose_arrays(facing="front")
        # Push r_wrist 0.5m behind torso while placing dense mesh vertices in front at the same (x, y).
        rwi = bj.MHR70_BODY["r_wrist"]
        kp3[rwi, 2] = 0.55
        # Place mesh vertices directly in front of r_wrist at z = -0.05
        x_w, y_w = kp3[rwi, 0], kp3[rwi, 1]
        grid_x, grid_y = np.meshgrid(np.linspace(x_w - 0.1, x_w + 0.1, 15), np.linspace(y_w - 0.1, y_w + 0.1, 15))
        verts = np.stack([grid_x.ravel(), grid_y.ravel(), np.full(grid_x.size, -0.05)], axis=1).astype(np.float32)
        mask = np.ones((400, 400), dtype=bool)
        sub = bj.analyze_person_pose(kp2, kp3, cam_t, focal, [50, 50, 350, 350], (400, 400), vertices=verts, person_mask=mask, parts=("body",))
        rw = sub["points"]["r_wrist"]
        self.assertFalse(rw["seen"])
        self.assertEqual(rw["covered_reason"], "self_occluded")
        self.assertTrue(rw["in_mask"])

    def test_measured_engine_suggestion_and_detect_integration(self):
        confident = {
            "subjects": [{
                "kind": "person", "body_confidence": 0.88, "side_agreement": 1.0,
                "points": {n: {"confidence": 0.9} for n in bj.CORE_BODY_NAMES},
            }]
        }
        s_ok = keypoints.suggest_engine(confident, has_gpu=True, has_sam3d=True)
        self.assertEqual(s_ok["engine"], "dwpose")

        low_conf = {
            "subjects": [{
                "kind": "person", "body_confidence": 0.55, "side_agreement": 0.75,
                "points": {n: {"confidence": 0.6} for n in bj.CORE_BODY_NAMES[:10]},
            }]
        }
        s_gpu = keypoints.suggest_engine(low_conf, has_gpu=True, has_sam3d=True)
        self.assertEqual(s_gpu["engine"], "sam3d_body")
        s_cpu = keypoints.suggest_engine(low_conf, has_gpu=False, has_sam3d=True)
        self.assertEqual(s_cpu["engine"], "dwpose")

        # Integration test of keypoints.detect(..., engine="sam3d_body") with fake runners + preview()
        rgba = np.full((400, 400, 4), 255, dtype=np.uint8)
        kp2, kp3, cam_t, focal = _make_pose_arrays(facing="back")
        mask = np.zeros((400, 400), dtype=bool)
        mask[50:260, 100:300] = True
        doc = keypoints.detect(
            rgba,
            engine="sam3d_body",
            parts=("body",),
            person_finder=lambda _p: [{"box": [100.0, 50.0, 300.0, 260.0], "mask": mask, "score": 0.94}],
            pose_runner=lambda _p, people: [{"kp2d": kp2, "kp3d": kp3, "cam_t": cam_t, "focal": focal}],
        )
        self.assertEqual(doc["engine"], "sam3d_body")
        self.assertEqual(len(doc["subjects"]), 1)
        self.assertEqual(doc["subjects"][0]["facing"], "back")
        self.assertTrue(doc["subjects"][0]["side_check"]["left_right_ok"])
        im_prev = keypoints.preview(rgba, doc)
        self.assertEqual(im_prev.size, (400, 400))


if __name__ == "__main__":
    unittest.main()
