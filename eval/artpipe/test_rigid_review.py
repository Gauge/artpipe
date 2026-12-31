"""A rejected placement must survive assembly, including later layers."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectfit import run, rigid_cards
from capabilities.objectfit.verdict import judge


class RigidReview(unittest.TestCase):
    def test_miss_keeps_all_meshes_and_requests_retry(self):
        class EndOfAssembly(Exception):
            pass

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = root / "inventory.json"
            names = ["first", "second", "third"]
            inventory.write_text(json.dumps({"layers":[{"id":name} for name in names]}))
            objects = [dict(name=name, layer=i, kind="rigid", card_solid=True,
                            shape=root / "shape.glb") for i, name in enumerate(names)]
            marks = dict(camera={}, pieces=dict.fromkeys(names, {}))
            box = trimesh.creation.box()
            checks = [dict(passed=i != 0, penetration_mm=3 if i == 0 else 0,
                           p95_mm={f"{a:03}":16 if i == 0 else 1 for a in range(0,360,45)}) for i in range(3)]

            def choose(*args, **kwargs):
                return box.copy(), dict(source="object", transform=np.eye(4).tolist())

            with patch.multiple(run, blender_version=lambda: "test",
                                staged=lambda *a: (root, root, objects, inventory),
                                read_poses=lambda p: {"rest": {}, "bend": {}},
                                file_marks=lambda p: marks, positions=lambda doc: {},
                                anatomical_joints=lambda j: {}, load_mesh=lambda *a, **kw: box,
                                drawing_scores=lambda *a: {}, choose=choose), \
                 patch.object(run.glbcheck, "inspect_glb"), \
                 patch.object(run.glbcheck, "_parse_glb_container", return_value=({"nodes":[]}, b"", None)), \
                 patch.object(rigid_cards, "audit", side_effect=checks), \
                 patch.object(run.spatial, "run_blender", side_effect=EndOfAssembly):
                with self.assertRaises(EndOfAssembly):
                    run.run({"inventory": inventory}, root, lambda p: p, None)
            report = json.loads((root / "fit.json").read_text())
            binding = json.loads((root / "binding.json").read_text())
            self.assertEqual(set(binding["layers"]), set(names))
            self.assertEqual(set(binding["poses"]), {"rest", "bend"})
            for name in names:
                self.assertEqual(report["objects"][name]["pieces"], [name])
            check = report["objects"]["first"]["rigid_checks"]["first"]
            self.assertEqual(check["status"], "needs review")
            self.assertEqual(check["penetration_mm"], 3)
            self.assertEqual(check["p95_mm"]["000"], 16)
            judge(report, binding["poses"], [])
            self.assertEqual(report["status"], "retry")
            self.assertEqual(set(report["failures"]), {"first"})


class EqualViews(unittest.TestCase):
    def test_mirror_needs_corroboration_and_mean(self):
        from capabilities.objectfit.front_match import summarize_artwork
        flipped = dict(status="retry", direct=.1, mirrored=.8)
        good = dict(status="pass", direct=.95, mirrored=0.)
        self.assertEqual(summarize_artwork({"270":flipped})["status"],"pass")
        samples = {"000":flipped, "270":flipped}
        self.assertEqual(summarize_artwork(samples)["status"],"retry")
        samples.update({"045":good, "225":good})
        result = summarize_artwork(samples)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["mirrored_views"], ["000","270"])

    def test_disputed_and_unseen_views_are_not_retry(self):
        issue = dict(views=["090","270"], place="top", difference=18, unit="mm",
                     limit=12, what="Opposing edge offsets differ.")
        check = dict(passed=False, penetration_mm=0, side_and_turn=True,
                     p95_mm={"090":15,"270":14}, drawings_disagree=[issue])
        obj = dict(rigid_checks={"plate":check})
        report = dict(status="retry",objects={"object":obj})
        judge(report, {"rest":{}, "bend":{}}, [])
        self.assertTrue(report["needs_review"])
        self.assertIn("000", obj["unjudged_views"])
        self.assertEqual(report["status"],"pass")
        check["penetration_mm"] = 4
        judge(report, {"rest":{}, "bend":{}}, [])
        self.assertEqual(report["status"],"retry")

    def test_midpoint_allowance_is_bounded(self):
        issues = rigid_cards.disagreements({"000":{"top":19}, "180":{"top":1}})
        self.assertTrue(rigid_cards.gate({"000":21}, None, True, 0, issues))
        self.assertFalse(rigid_cards.gate({"000":21.01}, None, True, 0, issues))
        self.assertFalse(rigid_cards.gate({"090":13}, None, True, 0, issues))

    def test_empty_registration_needs_review(self):
        fit = dict(after={})
        run.judge_registration(fit, 12)
        self.assertFalse(fit["passes"])
        self.assertEqual(fit["status"], "not measured")
        report = dict(status="retry", objects={"piece":dict(rigid_registration=fit)})
        judge(report, {"rest":{}, "bend":{}}, [])
        self.assertTrue(report["needs_review"])
        self.assertEqual(report["status"], "pass")

    def test_nearly_opposite_views_do_not_invent_depth(self):
        from capabilities.objectfit.core import placed_from_marks
        views = {a:dict(turn=yaw, tilt_down_degrees=0, axis_column=40, focal_pixels=260)
                 for a, yaw in [("000", 0), ("180", 179.5)]}
        camera = dict(image_size=[80,100], distance_m=4, height_m=.45, middle_row=50, views=views)
        mask = np.zeros((100,80), bool)
        mask[35:66, 27:58] = True
        mesh, _ = placed_from_marks(trimesh.creation.box(), camera, dict(masks=dict.fromkeys(views,mask)))
        self.assertLess(abs(mesh.centroid[2]), .1)
