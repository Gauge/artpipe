"""Tests for `eval/artpipe/validation/check_manifest.py` (no GPU or model weights)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/validation"))

import numpy as np
from PIL import Image

import check_manifest as cm
import refbrief
import refbrief_image as ri


class ValidationEvalTests(unittest.TestCase):
    def test_promotion_rule_requires_six_styles_and_ten_percent_clean_cap(self):
        styles = [f"s{i}" for i in range(8)]
        cases = []
        evaluated = {}
        for idx, st in enumerate(styles):
            for k in range(2):
                cid = f"{st}_c{k}"
                cases.append({
                    "id": cid,
                    "style": st,
                    "clean_image": f"{cid}.png",
                    "brief": f"{cid}_brief",
                    "known_bad": [
                        {"id": "pose_bad", "image": f"{cid}_pose.png", "gate": "pose", "defect": "arm_moved"},
                        {"id": "hair_bad", "image": f"{cid}_hair.png", "gate": "hair", "defect": "hair_mottled_hue"},
                    ],
                })
                # pose: clean passes on 15/16 cases (6.25% false fail <= 10%), catches bad on 7/8 styles -> promotes
                pose_clean_pass = not (idx == 7 and k == 0)
                pose_bad_pass = (idx == 7)  # misses only on style s7
                # hair: clean passes everywhere, but catches bad on only 5/8 styles -> stays advisory
                hair_bad_pass = idx >= 5
                evaluated[cid] = {
                    "view": "front",
                    "clean": {
                        "pose": {"pass": pose_clean_pass, "worst": 0.06 if not pose_clean_pass else 0.02},
                        "hair": {"pass": True, "hue_iqr": 4.0, "tone_peak": 0.6,
                                 "limit": {"hue_iqr": 8.0, "tone_peak": 0.4}},
                    },
                    "known_bad": {
                        "pose_bad": {"pose": {"pass": pose_bad_pass, "worst": 0.03 if pose_bad_pass else 0.14}},
                        "hair_bad": {"hair": {"pass": hair_bad_pass, "hue_iqr": 6.0 if hair_bad_pass else 22.0,
                                              "tone_peak": 0.5, "limit": {"hue_iqr": 8.0, "tone_peak": 0.4}}},
                    },
                }

        manifest = {"styles": styles, "cases": cases}
        res = cm.summarize(manifest, evaluated, gates=["pose", "hair"])
        self.assertTrue(res["gates"]["pose"]["promote_to_blocking"])
        self.assertEqual(res["gates"]["pose"]["styles_separated"], 7)
        self.assertAlmostEqual(res["gates"]["pose"]["false_fail_rate"], 1 / 16)
        self.assertEqual(res["gates"]["pose"]["worst_clean"][0]["case"], "s7_c0")

        self.assertFalse(res["gates"]["hair"]["promote_to_blocking"])
        self.assertEqual(res["gates"]["hair"]["styles_separated"], 5)

        # Exceeding 10% clean false fails blocks promotion even when 6/8 styles separate.
        evaluated["s6_c0"]["clean"]["pose"] = {"pass": False, "worst": 0.09}
        res2 = cm.summarize(manifest, evaluated, gates=["pose"])
        self.assertEqual(res2["gates"]["pose"]["styles_separated"], 6)
        self.assertGreater(res2["gates"]["pose"]["false_fail_rate"], 0.10)
        self.assertFalse(res2["gates"]["pose"]["promote_to_blocking"])

    def test_resolve_manifest_and_run_brief_check_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mdir = base / "data/artpipe/validation/chars"
            bdir = mdir / "cases/c1/brief"
            (bdir / "prepared/ref").mkdir(parents=True)
            img = np.full((120, 80, 4), 200, np.uint8)
            img[..., 3] = 0
            img[15:105, 25:55] = (90, 60, 160, 255)
            Image.fromarray(img).save(bdir / "prepared/ref/main.png")

            flat = np.full((120, 80, 3), 200, np.uint8)
            flat[15:105, 25:55] = (90, 60, 160)
            cpath = mdir / "cases/c1/clean.png"
            bpath = mdir / "cases/c1/bad_pose.png"
            Image.fromarray(flat).save(cpath)
            Image.fromarray(flat).save(bpath)

            pts_clean = [[40.0, 60.0, 0.9] for _ in range(133)]
            for idx, xy in ((5, (30, 35)), (6, (50, 35)), (7, (22, 55)), (8, (58, 55)),
                            (9, (18, 75)), (10, (62, 75)), (11, (35, 65)), (12, (45, 65)),
                            (15, (35, 98)), (16, (45, 98))):
                pts_clean[idx] = [float(xy[0]), float(xy[1]), 0.9]

            lab = [round(float(v), 1) for v in ri.srgb_to_lab(np.array([(90, 60, 160)], np.uint8))[0]]
            doc = {
                "schema": refbrief.SCHEMA,
                "name": "c1",
                "title": "",
                "references": {
                    "ref": {
                        "file": "prepared/ref/main.png",
                        "note": "outfit and style",
                        "views": {"main": {"file": "prepared/ref/main.png", "label": "front",
                                           "box": [0, 0, 80, 120], "offset": [0, 0]}},
                    }
                },
                "roles": [
                    {"id": "ref-pose", "role": "pose", "ref": "ref", "view": None, "items": [], "status": "approved"},
                    {"id": "ref-outfit", "role": "outfit", "ref": "ref", "view": None, "items": ["robe"],
                     "status": "approved"},
                ],
                "answer_keys": [],
                "facts": [],
                "conflicts": [],
                "gaps": [],
                "approval": {"status": "approved"},
                "targets": {
                    "ref-pose": {"role": "pose", "values": {"points": pts_clean}, "files": {}},
                    "ref-outfit": {"role": "outfit", "values": {"items": {"robe": {"found": True, "share": 0.3}}},
                                   "files": {}},
                },
                "merged": {"palette": {"robe": {"hex": "#5A3CA0", "lab": lab, "from": "ref-colours"}}},
            }
            (bdir / "brief.json").write_text(json.dumps(doc))

            manifest = {
                "styles": ["flat_vector"],
                "cases": [{
                    "id": "c1",
                    "style": "flat_vector",
                    "clean_image": "cases/c1/clean.png",
                    "brief": "cases/c1/brief",
                    "known_bad": [{"id": "pose_arm", "image": "cases/c1/bad_pose.png",
                                   "gate": "pose", "defect": "arm_moved"}],
                }],
            }
            mpath = mdir / "manifest.json"
            mpath.write_text(json.dumps(manifest))

            with mock.patch.dict("os.environ", {"ARTPIPE_HOME": str(base)}):
                self.assertEqual(cm.resolve_manifest(), mpath.resolve())

            calls = {"n": 0}

            def fake_pose(_rgb):
                calls["n"] += 1
                pts = [list(p) for p in pts_clean]
                if calls["n"] == 2:
                    pts[9] = [36.0, 82.0, 0.9]  # moved wrist on bad_pose
                return {"points": pts, "people": 1}

            mask = np.zeros((120, 80), bool)
            mask[15:105, 25:55] = True
            fake_sam = lambda jobs, out, predictor=None: {k: {"robe": mask, "_hands": mask} for k in jobs}
            with mock.patch("refbrief_check.sam3_masks", side_effect=fake_sam):
                ev = cm.run_brief_check(mdir, manifest["cases"], pose_fn=fake_pose, embed_fn=False)
            summary = cm.summarize(manifest, ev, gates=["pose"])
            self.assertEqual(summary["gates"]["pose"]["clean_false_fails"], 0)
            self.assertEqual(summary["gates"]["pose"]["bad_caught"], 1)
            table = cm.format_table(summary)
            self.assertIn("Gate: pose", table)


if __name__ == "__main__":
    unittest.main()
