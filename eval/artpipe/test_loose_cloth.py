"""A skirt hangs over a lifted thigh. Trousers and closed bodies stay as they are."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import glb_animation  # noqa: E402
import loose_cloth  # noqa: E402
import rigging  # noqa: E402

JOINTS = [("hips", None, (0, 1, 0)), ("spine", 0, (0, 1.2, 0))]
for side, x in (("l", .1), ("r", -.1)):
    base = len(JOINTS)
    JOINTS += [(f"upperleg.{side}", 0, (x, .95, 0)), (f"lowerleg.{side}", base, (x, .5, 0)), (f"foot.{side}", base + 1, (x, .08, 0))]
PLACE = np.array([j[2] for j in JOINTS], float)
NAME = {j[0]: i for i, j in enumerate(JOINTS)}


def tube(centre, radius, heights, weigh, flare=0., around=24, floor=False):
    """A ring of points at each height, bound by weigh(point) -> {joint: weight}."""
    turn = np.arange(around) * 2 * np.pi / around
    points, faces = [], []
    for i, y in enumerate(heights):
        r = radius + flare * (heights[0] - y)
        points += [(centre + r * np.cos(a), y, r * np.sin(a)) for a in turn]
        if i:
            for j in range(around):
                a, b = (i - 1) * around + j, (i - 1) * around + (j + 1) % around
                faces += [(a, b, a + around), (b, b + around, a + around)]
    if floor:
        points.append((centre, heights[-1], 0))
        last = (len(heights) - 1) * around
        faces += [(last + j, last + (j + 1) % around, len(points) - 1) for j in range(around)]
    return points, faces, [weigh(p) for p in points]


def leg(side):
    return tube(.1 if side == "l" else -.1, .06, np.linspace(.97, .06, 24),
                lambda p: {f"upperleg.{side}" if p[1] > .5 else f"lowerleg.{side}": 1})


def skirt(**more):
    return tube(0, .19, np.linspace(1.12, .55, 16), lambda p: {"hips": 1}, flare=.15, **more)


def figure(path, parts, lift=80, extra_clip=False):
    """A figure of tubes. The left thigh goes up by `lift` degrees and comes down again in 13 frames."""
    points, faces, joints, weights = [], [], [], []
    for p, f, w in parts:
        faces += [[k + len(points) for k in tri] for tri in f]
        points += p
        for row in w:
            row = sorted(((NAME[n], v) for n, v in row.items() if v > 0), key=lambda x: -x[1]) + [(0, 0)] * 4
            joints.append([n for n, _ in row[:4]])
            weights.append([v for _, v in row[:4]])
    blob, views, accessors = bytearray(), [], []

    def add(values, dtype, component, kind, **more):
        data = np.asarray(values, dtype)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes))
        blob.extend(data.tobytes() + b"\0" * (-data.nbytes % 4))
        accessors.append(dict(bufferView=len(views) - 1, componentType=component, type=kind,
                              count=data.size if kind == "SCALAR" else len(data), **more))
        return len(accessors) - 1
    at = np.array(points, "<f4")
    attrs = dict(POSITION=add(at, "<f4", 5126, "VEC3", min=at.min(0).tolist(), max=at.max(0).tolist()),
                 JOINTS_0=add(joints, "<u2", 5123, "VEC4"), WEIGHTS_0=add(weights, "<f4", 5126, "VEC4"))
    index = add(np.ravel(faces), "<u4", 5125, "SCALAR")
    bind = np.tile(np.eye(4), (len(JOINTS), 1, 1))
    bind[:, :3, 3] = -PLACE
    nodes = [dict(name=n, translation=(PLACE[i] - (PLACE[p] if p is not None else 0)).tolist())
             for i, (n, p, _) in enumerate(JOINTS)]
    for i, (_, p, _) in enumerate(JOINTS):
        if p is not None:
            nodes[p].setdefault("children", []).append(i)
    nodes.append(dict(mesh=0, skin=0))
    times = np.arange(13) / 12
    angles = -np.radians(lift) * np.sin(times * np.pi)
    turn = Rotation.from_rotvec(np.c_[angles, 0 * angles, 0 * angles]).as_quat()
    clip = dict(samplers=[dict(input=add(times, "<f4", 5126, "SCALAR", min=[0.], max=[1.]), output=add(turn, "<f4", 5126, "VEC4"))],
                channels=[dict(sampler=0, target=dict(node=NAME["upperleg.l"], path="rotation"))])
    clips = [dict(json.loads(json.dumps(clip)), name=n) for n in (["Kick", "Own"] if extra_clip else ["Kick"])]
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, len(JOINTS)])], nodes=nodes, animations=clips,
               meshes=[dict(primitives=[dict(attributes=attrs, indices=index)])],
               skins=[dict(joints=list(range(len(JOINTS))), inverseBindMatrices=add(bind.transpose(0, 2, 1), "<f4", 5126, "MAT4"))],
               bufferViews=views, accessors=accessors, buffers=[dict(byteLength=len(blob))])
    rigging.write_glb(path, doc, bytes(blob))
    return path


class LooseCloth(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "figure.glb"

    def repair(self, parts, **more):
        figure(self.path, parts, **more)
        self.before = self.path.read_bytes()
        return loose_cloth.repair(self.path, "Kick", 13, 12)

    def test_a_lifted_thigh_no_longer_comes_through_the_skirt(self):
        report = self.repair([leg("l"), leg("r"), skirt()])
        self.assertTrue(report["cloth"], report)
        self.assertGreater(report["before"]["leg_through"]["worst"], .02)
        self.assertLess(report["leg_through"]["worst"], .01)
        doc = glb_animation.skin(self.path)
        net = [i for i, n in enumerate(doc["nodes"]) if n.get("name", "").startswith("cloth_")]
        self.assertEqual(len(net), report["joints"])
        self.assertLessEqual({c["target"]["node"] for c in doc["animations"][0]["channels"]}, {NAME["upperleg.l"], *net})

    def test_the_rest_pose_does_not_move(self):
        figure(self.path, [leg("l"), leg("r"), skirt()])

        def rest():
            s = loose_cloth.scene(self.path, "Kick", 1, 12)
            return loose_cloth.posed(s.doc, s.shape, s.inverse, s.world)
        old = rest()
        self.assertTrue(loose_cloth.repair(self.path, "Kick", 13, 12)["cloth"])
        np.testing.assert_allclose(rest(), old, atol=1e-5)

    def test_at_an_ordinary_step_the_hem_hangs_and_hides_its_inner_side(self):
        report = self.repair([leg("l"), leg("r"), skirt()], lift=33)
        self.assertTrue(report["cloth"], report)
        self.assertLess(report["leg_through"]["worst"], .01)
        self.assertLess(report["hem_rise"]["worst"], .3)
        self.assertLess(report["hem_rise"]["mean"], .05)
        self.assertLess(report["underside_seen"]["worst"], .05)

    def test_a_hem_that_swings_up_is_measured(self):
        s = loose_cloth.scene(figure(self.path, [leg("l"), leg("r"), skirt()]), "Kick", 1, 12)
        rest = loose_cloth.posed(s.doc, s.shape, s.inverse, s.world)
        cloth, faces, *_ = loose_cloth.loose(rest, s.shape.faces, s.frame, loose_cloth.limb_of(s))
        net = loose_cloth.make_net(rest, cloth, s.shape.faces[faces], s.frame)
        look = loose_cloth.Look(rest, faces, s.shape.faces, net, s.frame)
        self.assertAlmostEqual(look.rise(rest)[0], 0)
        up = rest.copy()                                    # the front of the skirt folds up like an umbrella
        front = cloth & ((rest - net.centre) @ s.frame.front > 0) & (rest[:, 1] < net.centre[1])
        up[front, 1] = 2 * net.centre[1] - rest[front, 1]
        self.assertGreater(look.rise(up)[0], 1)
        self.assertGreater(look.inside(up), look.quiet + .5)

    def test_a_second_clip_uses_the_same_net(self):
        self.repair([leg("l"), leg("r"), skirt()])
        nodes = len(glb_animation.skin(self.path)["nodes"])
        report = loose_cloth.repair(self.path, "Kick", 13, 12)
        self.assertTrue(report["cloth"], report)
        self.assertEqual(len(glb_animation.skin(self.path)["nodes"]), nodes)
        self.assertLess(report["leg_through"]["worst"], .01)

    def test_clips_the_model_came_with_get_the_net_too(self):
        report = self.repair([leg("l"), leg("r"), skirt()], extra_clip=True)
        self.assertEqual(report["other_clips"], 1)
        again = loose_cloth.repair(self.path, "Own", 13, 12)
        self.assertLess(again["before"]["leg_through"]["worst"], .02)

    def test_trousers_a_closed_body_and_a_short_hem_stay_as_they_are(self):
        short = tube(0, .19, np.linspace(1.12, .88, 8), lambda p: {"hips": 1})
        for parts in ([leg("l"), leg("r")], [leg("l"), leg("r"), skirt(floor=True)], [leg("l"), leg("r"), short]):
            report = self.repair(parts)
            self.assertFalse(report["cloth"], report)
            self.assertIn("nothing hangs", report["reason"])
            self.assertEqual(self.path.read_bytes(), self.before)

    def test_a_repair_that_does_not_help_is_not_written(self):
        def collapsed(s, net, *_):                          # the threads fall together, so the legs stand out
            return np.tile(net.centre + (net.points - net.centre) * [.5, 1, .5], (s.count, 1, 1, 1))
        with patch.object(loose_cloth, "simulated", collapsed):
            report = self.repair([leg("l"), leg("r"), skirt()])
        self.assertFalse(report["cloth"], report)
        self.assertEqual(self.path.read_bytes(), self.before)

    def test_a_noticeable_rest_is_a_warning(self):
        folder = self.path.parent
        (folder / "glbcheck.json").write_text("{}")
        for key, fine, bad in (("leg_through", .004, .05), ("hem_rise", .2, .9), ("underside_seen", .03, .3)):
            for worst, count in ((fine, 0), (bad, 1)):
                (folder / "mapping.json").write_text(json.dumps({"cloth": {"cloth": True, key: {"worst": worst}}}))
                self.assertEqual(len(rigging.warnings(folder)), count, key)

    def test_the_option_is_a_switch(self):
        job = {"kind": "retarget", "input": "a.glb", "library": "walk"}
        rigging.validate(dict(job, cloth=False))
        with self.assertRaisesRegex(ValueError, "cloth must be boolean"):
            rigging.validate(dict(job, cloth="no"))


if __name__ == "__main__":
    unittest.main()
