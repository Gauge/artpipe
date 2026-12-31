"""Part C tests for the layer chain.

C1. One GPU broker lease for all SAM 3 searches inside a single `layerfind` run (whole-picture + `apart` chunks).
C2. Body search (`keypoints` with `engine="sam3d_body"`) reuses already-found figures from `layerset` or `elements`
    without triggering a second SAM 3 person search.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools/artpipe"))

import body_joints
import keypoints
import layer_discover
import layerset
import segment
from capabilities.layerfind import run as layerfind_run


def _fake_pose_for_box(box):
    x0, y0, x1, y1 = [float(v) for v in box]
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    kp2d = np.zeros((70, 2), dtype=np.float32)
    kp3d = np.zeros((70, 3), dtype=np.float32)
    kp3d[:, 2] = 2.0
    # Populate core MHR70 indices inside the person's box
    coords = {
        0: (cx, y0 + 10),         # nose
        1: (cx + 4, y0 + 8),      # l_eye
        2: (cx - 4, y0 + 8),      # r_eye
        3: (cx + 8, y0 + 10),     # l_ear
        4: (cx - 8, y0 + 10),     # r_ear
        69: (cx, y0 + 20),        # neck
        5: (cx + 12, y0 + 25),    # l_shoulder
        6: (cx - 12, y0 + 25),    # r_shoulder
        7: (cx + 15, y0 + 42),    # l_elbow
        8: (cx - 15, y0 + 42),    # r_elbow
        62: (cx + 16, y0 + 56),   # l_wrist
        41: (cx - 16, y0 + 56),   # r_wrist
        9: (cx + 8, y0 + 55),     # l_hip
        10: (cx - 8, y0 + 55),    # r_hip
        11: (cx + 8, y0 + 75),    # l_knee
        12: (cx - 8, y0 + 75),    # r_knee
        13: (cx + 8, y0 + 92),    # l_ankle
        14: (cx - 8, y0 + 92),    # r_ankle
    }
    for idx, (x, y) in coords.items():
        kp2d[idx] = (x, y)
    return {"kp2d": kp2d, "kp3d": kp3d, "cam_t": np.array([0.0, 0.0, 2.0], np.float32), "focal": 500.0}


class TestLayerChainPartC(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)

    def tearDown(self):
        self._td.cleanup()

    def test_c1_layerfind_uses_per_search_tickets_and_frees_card_between_searches(self):
        self.assertFalse(hasattr(segment, "sam3_session"), "proposal-wide sam3_session must be removed")

        pic = self.tmp / "scene.png"
        Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(pic)
        events: list[str] = []
        ask_payloads: list[dict] = []

        @contextmanager
        def fake_ticket(job, priority):
            tid = f"ticket-{len(ask_payloads) + 1}"
            events.append(f"enter:{tid}:{priority}")
            try:
                yield tid
            finally:
                events.append(f"exit:{tid}")

        def fake_ask(kind, payload, env, label):
            ask_payloads.append(dict(payload))
            events.append(f"ask:{payload.get('ticket')}")
            return {"results": [{"parts": []}], "metrics": {"load_seconds": 0.0}}

        batch = [{"image": str(pic), "out": str(self.tmp / "out0"), "parts": {"w000": {"phrases": ["chair"]}}}]
        with mock.patch("segment.find_sam3_weights", return_value=self.tmp / "sam3.safetensors"), \
             mock.patch("segment.find_sam3_code", return_value=self.tmp / "sam3"), \
             mock.patch("warm_worker.usable", return_value=True), \
             mock.patch("warm_worker.ask", side_effect=fake_ask), \
             mock.patch("broker_runner.worker_ticket", side_effect=fake_ticket), \
             mock.patch("broker_runner.gpu", side_effect=AssertionError("parent must not hold a proposal-wide GPU lease")):
            # Simulate whole-picture look_for + 2 chunked searches: each takes its own ticket and releases between searches.
            segment.segment_batch(batch, engine="sam3", priority=2)
            events.append("cpu_work_between_1_2")
            segment.segment_batch(batch, engine="sam3", priority=2)
            events.append("cpu_work_between_2_3")
            segment.segment_batch(batch, engine="sam3", priority=2)

        self.assertEqual(
            events,
            [
                "enter:ticket-1:2", "ask:ticket-1", "exit:ticket-1",
                "cpu_work_between_1_2",
                "enter:ticket-2:2", "ask:ticket-2", "exit:ticket-2",
                "cpu_work_between_2_3",
                "enter:ticket-3:2", "ask:ticket-3", "exit:ticket-3",
            ],
        )
        self.assertEqual(len(ask_payloads), 3)
        self.assertTrue(all(p.get("ticket") and "broker_held" not in p for p in ask_payloads),
                        f"every warm search must carry its own ticket and never broker_held: {ask_payloads}")

        # Verify layerfind._propose forwards priority and does not hold a parent GPU lease during propose().
        fake_row = {
            "name": "sky", "role": "scene", "mask": np.ones((64, 64), bool),
            "soft": np.ones((64, 64), np.float32), "whole": np.ones((64, 64), bool),
            "box": [0, 0, 64, 64], "area": 4096, "score": 0.9, "source": "caller",
            "say": "sky", "word": "sky", "depth": [0.1, 0.2], "stratum": "none",
        }
        fake_tree = {
            "schema": "artpipe.parttree/1", "width": 64, "height": 64,
            "parts": [{"name": "sky", "role": "scene", "parent": None, "say": "sky", "word": "sky"}],
            "questions": [], "words": [{"word": "sky", "rows": ["sky"]}], "round": 1, "orders": [],
        }
        seen_priority = []

        def fake_propose(*args, **kwargs):
            seen_priority.append(kwargs.get("priority"))
            return [fake_row], fake_tree

        lf_out = self.tmp / "lf_out"
        lf_out.mkdir()
        with mock.patch("layer_depth.estimate", return_value=[np.full((64, 64), 0.2, np.float32)]), \
             mock.patch("layer_discover.propose", side_effect=fake_propose), \
             mock.patch("broker_runner.gpu", side_effect=AssertionError("layerfind must not acquire parent GPU lease")):
            layerfind_run.run({"kind": "layerfind", "input": str(pic), "elements": ["sky"], "priority": 3},
                              lf_out, lambda p: Path(p), None)
        self.assertEqual(seen_priority, [3])

    def test_layerfind_releases_ticket_before_dedicated_worker(self):
        pic = self.tmp / "scene.png"
        Image.fromarray(np.full((64, 64, 3), 120, np.uint8)).save(pic)
        batch = [{"image": str(pic), "out": str(self.tmp / "masks")}]
        events = []

        @contextmanager
        def ticket(*args, **kwargs):
            events.append("ticket")
            try:
                yield "t-1"
            finally:
                events.append("release")

        def dedicated(argv, env, label):
            self.assertEqual(events, ["ticket", "release"])
            self.assertNotIn("ARTPIPE_BROKER_HELD", env)
            spec = json.loads(Path(argv[-3]).read_text())
            self.assertNotIn("ticket", spec)
            self.assertNotIn("broker_held", spec)
            Path(argv[-1]).write_text(json.dumps({"results": [{"parts": []}], "metrics": {}}))
            events.append("dedicated")

        with mock.patch("segment.find_sam3_weights", return_value=self.tmp / "sam3.safetensors"), \
             mock.patch("segment.find_sam3_code", return_value=self.tmp / "sam3"), \
             mock.patch("segment._worker_env", return_value={}), \
             mock.patch("segment.ml_python", return_value=Path(sys.executable)), \
             mock.patch("warm_worker.usable", return_value=True), \
             mock.patch("warm_worker.ask", side_effect=[None, RuntimeError("helper failed")]), \
             mock.patch("broker_runner.worker_ticket", side_effect=ticket), \
             mock.patch("worker_run.run", side_effect=dedicated):
            segment.segment_batch(batch, engine="sam3")
            with self.assertRaisesRegex(RuntimeError, "helper failed"):
                segment.segment_batch(batch, engine="sam3")
        self.assertEqual(events, ["ticket", "release", "dedicated", "ticket", "release"])

    def test_c2_body_search_reuses_already_found_figures_without_second_sam3_call(self):
        w, h = 160, 120
        src = np.full((h, w, 3), (200, 210, 220), np.uint8)
        pic = self.tmp / "two_adults.png"
        Image.fromarray(src).save(pic)

        def _rgba(x0, y0, x1, y1, col):
            a = np.zeros((h, w, 4), np.uint8)
            a[y0:y1, x0:x1] = (*col, 255)
            return a

        # Two figures (each with an attached child layer) + one unrelated crate
        ls = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene", "id": "L1"},
                {"name": "person_a", "role": "character", "id": "L2"},
                {"name": "hat_a", "role": "object", "id": "L3", "parent": "person_a"},
                {"name": "person_b", "role": "character", "id": "L4"},
                {"name": "boot_b", "role": "object", "id": "L5", "parent": "person_b"},
                {"name": "crate", "role": "object", "id": "L6"},
            ],
        })
        ls.add("wall", _rgba(0, 0, w, h, (200, 210, 220)), id="L1", role="background", z=0.0)
        ls.add("person_a", _rgba(15, 20, 55, 110, (50, 70, 130)), id="L2", role="figure", z=1.0)
        ls.add("hat_a", _rgba(20, 8, 50, 20, (120, 40, 40)), id="L3", role="element", z=2.0)
        ls.add("person_b", _rgba(95, 15, 140, 100, (40, 110, 70)), id="L4", role="figure", z=3.0)
        ls.add("boot_b", _rgba(100, 100, 135, 115, (40, 30, 20)), id="L5", role="element", z=4.0)
        ls.add("crate", _rgba(60, 70, 88, 110, (160, 110, 60)), id="L6", role="element", z=5.0)
        ls_path = ls.save(self.tmp / "ls_two")

        seen_people = []

        def fake_pose_runner(img_path, people):
            seen_people.append(people)
            return [_fake_pose_for_box(p["box"]) for p in people]

        # 1. Via layerset input: MUST reuse person_a (+ hat_a) and person_b (+ boot_b) with ZERO SAM 3 search!
        out_ls = self.tmp / "kp_from_ls"
        out_ls.mkdir()
        with mock.patch.object(body_joints, "_find_people_sam3",
                               side_effect=AssertionError("body search must NOT call SAM 3 when figures are in layerset!")):
            kp_json = keypoints.run_step(
                {"input": str(pic), "layerset": str(ls_path), "engine": "sam3d_body"},
                out_ls, lambda p: Path(p), pose_runner=fake_pose_runner,
            )
        doc1 = json.loads(kp_json.read_text(encoding="utf-8"))
        self.assertEqual(len(seen_people), 1)
        self.assertEqual(len(seen_people[0]), 2, f"expected 2 figures (excluding crate), got {len(seen_people[0])}")
        # Verify hat_a (y=8..20) was unioned into person_a's mask, and boot_b (y=100..115) into person_b's mask!
        p_by_name = {p["name"]: p for p in seen_people[0]}
        self.assertEqual(set(p_by_name), {"person_a", "person_b"})
        self.assertTrue(p_by_name["person_a"]["mask"][12, 35], "attached hat_a must be unioned into person_a mask")
        self.assertTrue(p_by_name["person_b"]["mask"][108, 115], "attached boot_b must be unioned into person_b mask")
        self.assertEqual(doc1.get("figures_reused"), ["person_a", "person_b"])
        self.assertEqual(len(doc1["subjects"]), 2)
        self.assertIn("pivots", doc1)

        # 2. Via elements.json from layerfind: MUST also reuse already-found figures with ZERO SAM 3 search!
        m_pa = np.zeros((h, w), np.float32); m_pa[20:110, 15:55] = 1.0
        m_ha = np.zeros((h, w), np.float32); m_ha[8:20, 20:50] = 1.0
        m_pb = np.zeros((h, w), np.float32); m_pb[15:100, 95:140] = 1.0
        m_cr = np.zeros((h, w), np.float32); m_cr[70:110, 60:88] = 1.0
        el_path = layer_discover.save_elements(
            [
                {"name": "person_a", "role": "figure", "mask": m_pa, "score": 0.95},
                {"name": "hat_a", "role": "element", "mask": m_ha, "parent": "person_a", "score": 0.9},
                {"name": "person_b", "role": "figure", "mask": m_pb, "score": 0.92},
                {"name": "crate", "role": "element", "mask": m_cr, "score": 0.88},
            ],
            self.tmp / "el_two", size=(w, h), source=pic.name,
        )
        seen_people.clear()
        out_el = self.tmp / "kp_from_el"
        out_el.mkdir()
        with mock.patch.object(body_joints, "_find_people_sam3",
                               side_effect=AssertionError("body search must NOT call SAM 3 when figures are in elements.json!")):
            kp_json2 = keypoints.run_step(
                {"input": str(pic), "elements": str(el_path), "engine": "sam3d_body"},
                out_el, lambda p: Path(p), pose_runner=fake_pose_runner,
            )
        doc2 = json.loads(kp_json2.read_text(encoding="utf-8"))
        self.assertEqual(len(seen_people), 1)
        self.assertEqual(sorted(p["name"] for p in seen_people[0]), ["person_a", "person_b"])
        self.assertTrue({p["name"]: p for p in seen_people[0]}["person_a"]["mask"][12, 35])
        self.assertEqual(doc2.get("figures_reused"), ["person_a", "person_b"])

    def test_c3_pivots_box_guess_multiperson_ownership_and_no_human_joints_on_animals(self):
        import hashlib

        w, h = 160, 140

        def _rect(x0, y0, x1, y1, col):
            a = np.zeros((h, w, 4), np.uint8)
            a[y0:y1, x0:x1] = (*col, 255)
            return a

        # 1. Unrelated unparented crate inside a person box -> MUST be explicitly reported as a guess!
        ls_guess = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "wall", "role": "scene", "id": "L1"},
                {"name": "crate", "role": "object", "id": "L2"},
            ],
        })
        ls_guess.add("wall", _rect(0, 0, w, h, (200, 200, 200)), id="L1", role="background", z=0.0)
        ls_guess.add("crate", _rect(20, 30, 60, 70, (140, 90, 40)), id="L2", role="element", z=1.0)
        doc_one = {
            "schema": "artpipe.keypoints/1", "engine": "sam3d_body", "size": [w, h],
            "subjects": [{
                "id": 0, "kind": "person", "box": [10, 10, 80, 120], "body_confidence": 0.96,
                "points": {"pelvis": {"x": 40.0, "y": 50.0, "confidence": 0.97, "seen": True}},
            }],
        }
        piv_guess = keypoints.layer_pivots(ls_guess, doc_one)
        self.assertTrue(piv_guess["crate"].get("guess"), f"box-only pivot must be marked guess=True: {piv_guess['crate']}")
        self.assertIn("guess", piv_guess["crate"]["source"])
        self.assertIn("box", piv_guess["crate"].get("reason", ""))

        # 2. Two overlapping people (alice and bob) + overlapping animal layer (hound):
        #    - bob's joints have higher confidence (0.99) than alice's (0.85) and sit near alice's arm too.
        #    - alice's parts MUST get ONLY alice's joints; bob's parts MUST get ONLY bob's joints.
        #    - hound (role="animal") MUST get ZERO human joints even though it sits inside bob's box!
        ls_multi = layerset.LayerSet(w, h, tree={
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene", "id": "L1"},
                {"name": "alice", "role": "character", "id": "L2"},
                {"name": "alice_sleeve", "role": "object", "id": "L3", "parent": "alice"},
                {"name": "alice_arm_l", "role": "object", "id": "L4", "parent": "alice"},
                {"name": "bob", "role": "character", "id": "L5"},
                {"name": "bob_sleeve", "role": "object", "id": "L6", "parent": "bob"},
                {"name": "bob_arm_l", "role": "object", "id": "L7", "parent": "bob"},
                {"name": "hound", "role": "animal", "id": "L8"},
            ],
        })
        ls_multi.add("bg", _rect(0, 0, w, h, (230, 230, 230)), id="L1", role="background", z=0.0)
        ls_multi.add("alice", _rect(20, 20, 70, 120, (70, 90, 150)), id="L2", role="figure", z=1.0)
        ls_multi.add("alice_sleeve", _rect(60, 35, 86, 65, (80, 100, 160)), id="L3", role="element", z=2.0)
        ls_multi.add("alice_arm_l", _rect(60, 35, 86, 65, (85, 105, 165)), id="L4", role="element", z=3.0)
        ls_multi.add("bob", _rect(65, 20, 120, 120, (50, 130, 70)), id="L5", role="figure", z=4.0)
        ls_multi.add("bob_sleeve", _rect(110, 35, 138, 65, (60, 140, 80)), id="L6", role="element", z=5.0)
        ls_multi.add("bob_arm_l", _rect(110, 35, 138, 65, (65, 145, 85)), id="L7", role="element", z=6.0)
        ls_multi.add("hound", _rect(72, 60, 118, 115, (140, 100, 60)), id="L8", role="animal", z=7.0)

        # Put bob's r_shoulder (70, 42) right on top of alice's l_shoulder (64, 46) with HIGHER confidence!
        doc_two = {
            "schema": "artpipe.keypoints/1", "engine": "sam3d_body", "size": [w, h],
            "subjects": [
                {
                    "id": 0, "kind": "person", "figure": "alice", "figure_id": "L2",
                    "box": [20, 20, 86, 120], "body_confidence": 0.85,
                    "points": {
                        "pelvis": {"x": 45.0, "y": 72.0, "confidence": 0.85, "seen": True},
                        "l_shoulder": {"x": 64.0, "y": 46.0, "confidence": 0.85, "seen": True},
                    },
                },
                {
                    "id": 1, "kind": "person", "figure": "bob", "figure_id": "L5",
                    "box": [65, 20, 138, 120], "body_confidence": 0.99,
                    "points": {
                        "pelvis": {"x": 92.0, "y": 74.0, "confidence": 0.99, "seen": True},
                        "r_shoulder": {"x": 70.0, "y": 42.0, "confidence": 0.99, "seen": True},
                        "l_shoulder": {"x": 114.0, "y": 46.0, "confidence": 0.99, "seen": True},
                    },
                },
            ],
        }
        # Test BOTH with carried figure labels AND with unlabelled subjects (one-to-one match)!
        for label_mode, doc_test in (
            ("labelled", doc_two),
            ("unlabelled", {
                **doc_two,
                "subjects": [{k: v for k, v in s.items() if k not in ("figure", "figure_id")} for s in doc_two["subjects"]],
            }),
        ):
            piv = keypoints.layer_pivots(ls_multi, doc_test)
            self.assertAlmostEqual(piv["alice_sleeve"]["x"], 64.0, delta=1.0, msg=f"{label_mode}: alice_sleeve stole bob's joint: {piv['alice_sleeve']}")
            self.assertFalse(piv["alice_sleeve"].get("guess"), label_mode)
            self.assertAlmostEqual(piv["alice_arm_l"]["x"], 64.0, delta=1.0, msg=f"{label_mode}: alice_arm_l stole bob's joint: {piv['alice_arm_l']}")
            self.assertAlmostEqual(piv["bob_sleeve"]["x"], 114.0, delta=1.0, msg=f"{label_mode}: bob_sleeve wrong: {piv['bob_sleeve']}")
            self.assertAlmostEqual(piv["bob_arm_l"]["x"], 114.0, delta=1.0, msg=f"{label_mode}: bob_arm_l wrong: {piv['bob_arm_l']}")
            # Animal NEVER gets human joints!
            self.assertIsNone(piv["hound"]["confidence"], f"{label_mode}: animal got human joint: {piv['hound']}")

        # 2b. Even without tree role="animal", a layer overlapping a DWPose animal subject gets ZERO human joints!
        ls_unmarked = layerset.LayerSet(w, h)
        ls_unmarked.add("bg", _rect(0, 0, w, h, (230, 230, 230)), role="background", z=0.0)
        ls_unmarked.add("pet_x", _rect(72, 60, 118, 115, (140, 100, 60)), role="element", z=1.0)
        doc_mixed = {
            "schema": "artpipe.keypoints/1", "engine": "dwpose", "size": [w, h],
            "subjects": [
                doc_two["subjects"][1],
                {"id": 2, "kind": "animal", "box": [70, 58, 120, 118], "body_confidence": 0.9, "points": {}},
            ],
        }
        piv_mixed = keypoints.layer_pivots(ls_unmarked, doc_mixed)
        self.assertIsNone(piv_mixed["pet_x"]["confidence"], f"animal subject overlap must not get human joint: {piv_mixed['pet_x']}")

        # 3. Backdrop silhouette MUST NOT block figure reuse, animals MUST be skipped, and figure/figure_id MUST be carried!
        #    Make a flat white backdrop picture with a dark person in the center so silhouette(rgba) returns a backdrop mask!
        flat_pic = np.full((h, w, 4), (250, 250, 250, 255), np.uint8)
        flat_pic[20:120, 20:70, :3] = (50, 60, 90)
        flat_pic[60:115, 72:118, :3] = (140, 100, 60)
        sil_mask, sil_how = keypoints.silhouette(flat_pic)
        self.assertEqual(sil_how, "backdrop", "test setup must trigger backdrop silhouette")
        self.assertIsNotNone(sil_mask)

        ls_multi.source["source_sha256"] = hashlib.sha256(np.ascontiguousarray(flat_pic[..., :3]).tobytes()).hexdigest()
        figs = keypoints.found_figures_from_layerset(ls_multi, source_rgb=flat_pic)
        self.assertEqual([f["name"] for f in figs], ["alice", "bob"], "animal hound must not be included in SAM 3D Body figures")
        self.assertEqual([f["id"] for f in figs], ["L2", "L5"])

        # File-bytes source_sha256 (as saved by layerorder) must also match when source_path is supplied!
        pic_f = self.tmp / "flat_pic_file.png"
        Image.fromarray(flat_pic[..., :3]).save(pic_f)
        ls_multi.source["source_sha256"] = hashlib.sha256(pic_f.read_bytes()).hexdigest()
        figs_file = keypoints.found_figures_from_layerset(ls_multi, source_rgb=flat_pic, source_path=pic_f)
        self.assertEqual([f["name"] for f in figs_file], ["alice", "bob"])

        # Wrong source_sha256 refuses stale layerset masks!
        other_pic = flat_pic.copy()
        other_pic[2, 2, :3] = (10, 20, 30)
        self.assertEqual(keypoints.found_figures_from_layerset(ls_multi, source_rgb=other_pic), [])

        seen = []
        def fake_pose_runner(_img_path, people):
            seen.append(people)
            return [_fake_pose_for_box(p["box"]) for p in people]

        with mock.patch.object(body_joints, "_find_people_sam3",
                               side_effect=AssertionError("backdrop silhouette must NOT block figure reuse!")):
            doc_reused = keypoints.detect(
                flat_pic, engine="sam3d_body", figures=figs, pose_runner=fake_pose_runner,
            )
        self.assertEqual(doc_reused.get("figures_reused"), ["alice", "bob"])
        self.assertEqual([s.get("figure") for s in doc_reused["subjects"]], ["alice", "bob"])
        self.assertEqual([s.get("figure_id") for s in doc_reused["subjects"]], ["L2", "L5"])


if __name__ == "__main__":
    unittest.main()
