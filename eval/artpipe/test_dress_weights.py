"""Weights for clothes on a plain figure made here: a trunk, two arms, sleeves, layers, skirts and a stiff button."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import cloth_bones  # noqa: E402
import dress_weights  # noqa: E402
from cloth_weights import at_most, dress, garment, normals  # noqa: E402


def tube(a, b, radius, around=32, along=40, thick=0.):
    """A tube from a to b. With `thick` it is cloth: a second side further out and closed rims."""
    a, b = np.array(a, float), np.array(b, float); axis = (b - a) / np.linalg.norm(b - a)
    u = np.cross(axis, [0, 1, 0] if abs(axis[1]) < .9 else [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(axis, u)
    turn = np.arange(around) / around * 2 * np.pi; ring = np.cos(turn)[:, None] * u + np.sin(turn)[:, None] * v
    def side(r): return np.concatenate([a + (b - a) * s + ring * r for s in np.linspace(0, 1, along)])
    i = np.arange(around * (along - 1)); j = i // around * around + (i + 1) % around
    t = np.concatenate([np.stack([i, j, i + around], 1), np.stack([j, j + around, i + around], 1)])
    if normals_out(side(radius), t, a, axis) < 0: t = t[:, ::-1]
    if not thick: return side(radius), t
    n = around * along; rims = []
    for k in (0, n - around):
        c = k + np.arange(around); d = k + (np.arange(around) + 1) % around; rims += [np.stack([c, d, c + n], 1), np.stack([d, d + n, c + n], 1)]
    return np.concatenate([side(radius), side(radius + thick)]), np.concatenate([t[:, ::-1], t + n, *rims])


def normals_out(p, t, a, axis):
    away = p - a; away -= np.outer(away @ axis, axis); return (normals(p, t) * away).sum()


def join(*parts):
    p, t, at = [], [], 0
    for q, f in parts: p.append(q); t.append(f + at); at += len(q)
    return np.concatenate(p), np.concatenate(t)


def most(weights): return (weights > 1e-6).sum(1).max()


# Bones: 0 trunk, 1 upper leg, 2 lower leg. The leg bends at z = .5.
LEG = tube((0, 0, 0), (0, 0, 1), .07, along=60)
def leg_weights(p):
    s = np.clip((p[:, 2] - .45) / .1, 0, 1); return np.stack([np.zeros(len(p)), s, 1 - s], 1)


class Garment(unittest.TestCase):
    def test_tight_cloth_bends_with_the_body(self):
        body = (*LEG, leg_weights(LEG[0])); p, t = tube((0, 0, .1), (0, 0, .9), .075, thick=.003)
        self.assertLess(np.abs(garment(p, t, [body]) - leg_weights(p)).max(), .12)

    def test_both_sides_of_the_cloth_move_alike(self):
        body = (*LEG, leg_weights(LEG[0])); p, t = tube((0, 0, .1), (0, 0, .9), .09, thick=.003); w = garment(p, t, [body]); n = len(p) // 2
        self.assertLess(np.abs(w[:n] - w[n:]).max(), 1e-9)

    def test_loose_cloth_has_no_step_where_the_nearest_limb_changes(self):
        """A skirt round two legs. The nearest leg changes in the middle; the weights must pass over evenly."""
        a, b = tube((-.1, 0, 0), (-.1, 0, 1), .06), tube((.1, 0, 0), (.1, 0, 1), .06); q, f = join(a, b)
        w = np.zeros((len(q), 2)); w[:len(a[0]), 0] = 1; w[len(a[0]):, 1] = 1
        p, t = tube((0, 0, .1), (0, 0, .9), .25, around=64); got = garment(p, t, [(q, f, w)])
        step = np.abs(got[t] - got[np.roll(t, 1, 1)]).max()
        self.assertLess(step, .15); self.assertGreater(got[p[:, 0] < -.22, 0].mean(), .6); self.assertGreater(got[p[:, 0] > .22, 1].mean(), .6)

    def test_a_sleeve_follows_the_arm_and_not_the_side_it_touches(self):
        side, arm = tube((0, 0, 0), (0, 0, 1), .1), tube((.19, 0, 0), (.19, 0, 1), .05); q, f = join(side, arm)
        w = np.zeros((len(q), 2)); w[:len(side[0]), 0] = 1; w[len(side[0]):, 1] = 1
        p, t = tube((.19, 0, .1), (.19, 0, .9), .07, thick=.003)            # 2 cm from the arm, closer to the side
        self.assertGreater(garment(p, t, [(q, f, w)])[:, 1].min(), .9)

    def test_the_outer_layer_follows_the_inner_one(self):
        body = (*LEG, leg_weights(LEG[0])); inner, outer = tube((0, 0, .1), (0, 0, .9), .10, thick=.003), tube((0, 0, .1), (0, 0, .9), .11, thick=.003)
        a, b = dress(body, [inner, outer]); n = len(a) // 2
        self.assertLess(np.abs(a[n:] - b[:n]).max(), .1)

    def test_body_points_without_weight_do_not_pull_the_cloth(self):
        w = leg_weights(LEG[0]); holes = w.copy(); holes[::7] = 0; p, t = tube((0, 0, .1), (0, 0, .9), .075, thick=.003)
        got = garment(p, t, [(*LEG, holes)]); np.testing.assert_allclose(got.sum(1), 1); self.assertLess(np.abs(got - garment(p, t, [(*LEG, w)])).max(), .06)
        with self.assertRaisesRegex(ValueError, "has weights"): garment(p, t, [(*LEG, w * 0)])

    def test_a_button_stays_stiff(self):
        body = (*LEG, leg_weights(LEG[0])); cloth = tube((0, 0, .1), (0, 0, .9), .075, thick=.003); dot = tube((.08, 0, .5), (.084, 0, .5), .006, around=12, along=3)
        w = garment(*join(cloth, dot), [body])[len(cloth[0]):]
        self.assertLess(np.ptp(w, axis=0).max(), 1e-9); self.assertGreater(w[0].max(), 0)

    def test_dropping_small_weights_leaves_no_step(self):
        rows = np.array([[.3, .25, .2, .13, .1201], [.3, .25, .2, .1201, .13]]); got = at_most(rows, 4)
        self.assertEqual(most(got), 4); self.assertLess(np.abs(got[0] - got[1]).max(), .03); np.testing.assert_allclose(got.sum(1), 1)


def skirt(gap=0.):
    """A skirt that widens to the hem, seen from the front at -y. With `gap` it is an open coat."""
    turn = np.linspace(gap, 2 * np.pi - gap, 65); turn = turn if gap else turn[:-1]; n = len(turn); rows = np.linspace(1, .2, 40)
    p = np.concatenate([np.stack([np.sin(turn) * r, -np.cos(turn) * r, np.full(n, z)], 1) for z, r in zip(rows, np.linspace(.18, .3, 40))])
    i = np.arange(n * 39); i = i[i % n < n - 1] if gap else i; j = i // n * n + (i + 1) % n
    return p, np.concatenate([np.stack([i, i + n, j], 1), np.stack([j, i + n, j + n], 1)])


class Chains(unittest.TestCase):
    def lay(self, gap=0.):
        p, t = skirt(gap); return p, t, cloth_bones.chains(p, t, np.ones(len(p)), [0, 0, 0], .95, [0, -1, 0], [0, 0, 1])

    def test_chains_lie_on_the_cloth_from_waist_to_hem(self):
        _, _, net = self.lay(); radius = np.hypot(net.joints[..., 0], net.joints[..., 1])
        self.assertLess(np.abs(radius - np.interp(net.joints[..., 2], [.2, 1], [.3, .18])).max(), .02)
        np.testing.assert_allclose(net.joints[:, 0, 2], .95); self.assertLess(np.abs(net.joints[:, -1, 2] - .2).max(), .05)

    def test_only_an_open_coat_is_open(self):
        self.assertFalse(self.lay()[2].open); self.assertTrue(self.lay(.15)[2].open)

    def test_the_two_fronts_of_a_coat_do_not_hold_each_other(self):
        p, _, net = self.lay(.15); held, _ = cloth_bones.share(p, net); left = (p[:, 0] > 0) & (p[:, 0] < .08) & (p[:, 1] < 0)
        self.assertLess(held[left][:, -net.bones:].max(), 1e-9)

    def test_weights_add_up_run_evenly_and_keep_four_bones(self):
        p, t, net = self.lay(); body = np.ones((len(p), 1)); w = cloth_bones.hang(p, body, np.ones(len(p)), net)
        np.testing.assert_allclose(w.sum(1), 1); self.assertLessEqual(most(w), 4); self.assertLess(np.abs(w[t] - w[np.roll(t, 1, 1)]).max(), .35)
        self.assertGreater(w[p[:, 2] > .96, 0].min(), .999); self.assertLess(w[p[:, 2] < .7, 0].max(), 1e-6)

    def test_bones_of_a_chain_hang_from_each_other(self):
        rows = cloth_bones.bones(self.lay()[2], "coat", "pelvis")
        self.assertEqual(len(rows), 24); self.assertEqual(rows[0][3], "pelvis"); self.assertEqual(rows[1][3], rows[0][0]); np.testing.assert_allclose(rows[0][2], rows[1][1])

    def test_no_loose_cloth_is_said(self):
        p, t = tube((0, 0, 1), (0, 0, 2), .2)
        with self.assertRaisesRegex(ValueError, "No loose cloth"): cloth_bones.chains(p, t, np.ones(len(p)), [0, 0, 0], .9, [0, -1, 0], [0, 0, 1])


class Command(unittest.TestCase):
    def test_a_hem_follows_the_shin_and_not_the_foot(self):
        names = ["pelvis", "thigh_l", "calf_l", "foot_l", "ball_l"]; m = dress_weights.hem_follows(dress_weights.roles_of(names), [-1, 0, 1, 2, 3])
        np.testing.assert_allclose(np.array([0, .2, .3, .4, .1]) @ m, [0, .2, .8, 0, 0])

    def test_a_body_in_other_units_is_refused_with_its_height(self):
        p = np.array([[0, 0, 0], [0, 0, 175.]]); w = np.ones((2, 1))
        with self.assertRaisesRegex(ValueError, "Body is 175 m high"): dress_weights.checked_body("Body", p, w)
        with self.assertRaisesRegex(ValueError, "0.0175 m high"): dress_weights.checked_body("Body", p / 1e4, w)
        self.assertEqual(dress_weights.checked_body("Body", p / 100, w), 0)

    def test_a_body_without_weights_is_refused_and_bare_points_are_counted(self):
        p = np.array([[0, 0, 0], [0, 0, 1.], [0, 0, 1.7]])
        with self.assertRaisesRegex(ValueError, "no weights"): dress_weights.checked_body("Body", p, np.zeros((3, 2)))
        self.assertEqual(dress_weights.checked_body("Body", p, np.array([[1, 0], [0, 0], [0, 1.]])), 1)

    def test_wrong_names_and_overwriting_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Not among the garments: Cape"): dress_weights.run("a.blend", "b.blend", "Body", ["Coat"], skirts=["Cape"])
        with self.assertRaisesRegex(ValueError, "new file"): dress_weights.run("a.blend", "a.blend", "Body", ["Coat"])


MAKE = """
import sys; import bpy, numpy as np
z = np.load(sys.argv[-2]); bpy.ops.wm.read_factory_settings(use_empty=True)
arm = bpy.data.armatures.new("Rig"); rig = bpy.data.objects.new("Rig", arm); bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT")
for n, up, x, y in (("pelvis", None, 0, 1.), ("thigh_l", "pelvis", .1, .9), ("calf_l", "thigh_l", .1, .5), ("thigh_r", "pelvis", -.1, .9), ("upperarm_l", "pelvis", .2, 1.4), ("upperarm_r", "pelvis", -.2, 1.4)):
    b = arm.edit_bones.new(n); b.head = (x, 0, y); b.tail = (x, 0, y - .3); b.parent = arm.edit_bones[up] if up else None
bpy.ops.object.mode_set(mode="OBJECT")
for n in ("Body", "Coat"):
    me = bpy.data.meshes.new(n); me.from_pydata(z[n + "p"].tolist(), [], z[n + "t"].tolist()); o = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(o)
    if n == "Body":
        for bone, low, high in (("calf_l", 0, .5), ("thigh_l", .5, .9), ("pelvis", .9, 9)):
            o.vertex_groups.new(name=bone).add([v.index for v in me.vertices if low <= v.co.z < high], 1, "REPLACE")
        o.modifiers.new("Rig", "ARMATURE").object = rig
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
"""
LOOK = """
import sys; import bpy, json
bpy.ops.wm.open_mainfile(filepath=sys.argv[-2]); o = bpy.data.objects["Coat"]; names = [g.name for g in o.vertex_groups]; rows = [[(names[g.group], g.weight) for g in v.groups] for v in o.data.vertices]
open(sys.argv[-1], "w").write(json.dumps({"rows": rows, "rig": o.find_armature().name, "bones": {b.name: b.parent.name if b.parent else None for b in bpy.data.armatures["Rig"].bones}}))
"""


class InBlender(unittest.TestCase):
    def test_the_command_writes_weights_and_chains(self):
        import json
        import subprocess
        import capacity
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder); (here / "make.py").write_text(MAKE); (here / "look.py").write_text(LOOK)
            body = join(tube((.1, 0, 0), (.1, 0, .9), .06), tube((0, 0, .9), (0, 0, 1.5), .15)); q, f = skirt(); q[:, 2] *= 1.3
            np.savez(here / "in.npz", Bodyp=body[0], Bodyt=body[1], Coatp=q, Coatt=f)
            call = lambda script, *a: subprocess.run([*capacity.blender_command(), "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(here / script), "--", *map(str, a)], check=True, capture_output=True)
            call("make.py", here / "in.npz", here / "in.blend"); before = (here / "in.blend").read_bytes()
            told = dress_weights.run(here / "in.blend", here / "out.blend", "Body", ["Coat"], chains={"Coat": (6, 2)})
            call("look.py", here / "out.blend", here / "out.json"); got = json.loads((here / "out.json").read_text())
            self.assertEqual((here / "in.blend").read_bytes(), before)
        self.assertEqual((told["extra_bones"], told["body_points_without_weight"]), (12, 0)); self.assertLessEqual(told["most_bones_per_point"], 4); self.assertEqual(got["rig"], "Rig")
        self.assertEqual(got["bones"]["cloth_coat_01_1"], "pelvis"); self.assertEqual(got["bones"]["cloth_coat_01_2"], "cloth_coat_01_1")
        for row in got["rows"]: self.assertLessEqual(len(row), 4); self.assertAlmostEqual(sum(w for _, w in row), 1, places=3)
        self.assertTrue(any(n.startswith("cloth_coat") for row in got["rows"] for n, _ in row))


if __name__ == "__main__":
    unittest.main()
