"""The whole rig on a made-up adult in the shared base layout, checked by numbers."""

import copy
import os
import pickle
import random
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "tools/artpipe"),
    str(ROOT / "eval/artpipe/samples"),
    str(ROOT / "eval/artpipe"),
]

import glbcheck  # noqa: E402
from test_charbase_outline import staged_archive  # noqa: E402
from capabilities.charrig import export, figure, fold, hip_limit, picture, run, skeleton, skin  # noqa: E402
from capabilities.charrig.skeleton import poses, turn  # noqa: E402


class SmallParts(unittest.TestCase):
    def test_bone_names_follow_vrm(self):
        self.assertEqual(
            [
                export.vrm(n)
                for n in ("pelvis", "eye_l", "clavicle_r", "thumb_01_l", "pinky_03_r")
            ],
            [
                "hips",
                "leftEye",
                "rightShoulder",
                "leftThumbMetacarpal",
                "rightLittleDistal",
            ],
        )

    def test_sheet_camera_shrinks_only_for_a_pose_that_leaves_the_picture(self):
        camera = (4.0, 1.0, 1000.0, 400.0, 600.0, 0.0, 0.0)
        inside = np.array([[-0.5, 0.1, 0], [0.5, 1.9, 0]])
        self.assertEqual(picture.fit(inside, camera, (832, 1216))[2], 1000)
        high = np.r_[inside, [[0, 4.5, 0]]]
        far, up, focal, column, row, *_ = picture.fit(high, camera, (832, 1216))
        self.assertLess(focal, 1000)
        self.assertGreaterEqual(row - focal * (4.5 - up) / far, 11.9)

    def test_painted_piece_shows_its_colours_where_they_belong(self):
        chart = np.zeros((8, 8, 3), np.float32)
        chart[:, 4:] = 200  # the right half is light
        x = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)
        tris = np.array([[0, 1, 2], [0, 2, 3]])
        corners = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)[tris]
        im = picture.picture(
            x,
            tris,
            (40, 40),
            [0, 0, 0],
            2.0,
            paint=(np.zeros(2, int), corners, [chart]),
        )
        self.assertLess(im[:, 3:15].max(), 10)
        self.assertGreater(im[:, 25:37].min(), 100)

    def test_faults_of_the_face_are_named(self):
        good = {"blinkLeft": 0.0, "blinkRight": 0.03, "rest": 0}
        good |= {n: [0, 0] for n in ("smile", "frown", "browUp", "browDown")}
        self.assertEqual(run.face_faults(good), [])
        bad = {**good, "blinkLeft": 0.2, "rest": 7, "frown": [7, 300]}
        self.assertEqual(len(run.face_faults(bad)), 3)

    def test_teeth_behind_a_gap_at_the_corner_move_only_as_far_as_it_takes(self):
        def plate(x0, x1, z, piece):
            corners = [(x0, -0.05, z), (x1, -0.05, z), (x1, 0.05, z), (x0, 0.05, z)]
            return np.array(corners), np.full(4, piece)

        # closed lips with a gap from 24 to 25 mm on both sides, and a row of teeth 27 mm wide to each side close behind them
        parts = [
            plate(*x, 0.1, 0)
            for x in ((-0.08, -0.025), (-0.024, 0.024), (0.025, 0.08))
        ] + [plate(-0.027, 0.027, 0.0995, k) for k in (3, 4, 5)]
        fig = SimpleNamespace(
            points=np.concatenate([p for p, _ in parts]),
            piece=np.concatenate([k for _, k in parts]),
            faces=np.arange(4 * len(parts)).reshape(-1, 4),
        )
        before = fig.points.copy()
        self.assertGreater(run.lips(fig, fig.points, fig)[0], 0)
        percent = run.seat_teeth(fig)
        self.assertTrue(11 <= percent <= 15, percent)
        self.assertEqual(run.lips(fig, fig.points, fig), [0, 0, 0])
        np.testing.assert_array_equal(fig.points[fig.piece == 0], before[fig.piece == 0])
        self.assertEqual(run.seat_teeth(fig), 0)  # hidden teeth stay where they are

    @unittest.skipUnless(sys.platform == "linux", "checks Linux /proc, process niceness and fork")
    def test_the_step_has_one_thread_when_it_starts_its_helpers(self):
        code = """
import os, cv2, numpy as np
from capabilities.charrig import run, worker
def look(_):
    return os.nice(0)
cv2.setNumThreads(1)
for _ in range(2):
    np.ones((900, 900)) @ np.ones((900, 900))
    cv2.resize(np.ones((900, 900, 3)), (700, 700))
    print(len(os.listdir("/proc/self/task")), *run.pool(look, [0, 0]))
"""
        out = run.alone("-c", code, capture_output=True)
        want = f"1 {max(15, os.nice(0))} {max(15, os.nice(0))}\n"
        self.assertEqual(out.stdout, want * 2, out.stderr)

    @unittest.skipUnless(sys.platform == "linux", "rig helpers use Linux fork and prctl")
    def test_a_helper_that_hangs_or_dies_ends_the_step_with_a_sentence(self):
        code = """
import multiprocessing
import os
from multiprocessing.connection import wait
from threading import Event
from capabilities.charrig import run

def expire(lines, seconds):
    assert len(lines) == 1 and seconds == 1
    return []

def expect(work, ready, words):
    run.wait = ready
    try:
        run.pool(work, [60], limit=1)
    except RuntimeError as exc:
        assert words in str(exc), str(exc)
    else:
        raise AssertionError(words)
    assert not multiprocessing.active_children()

expect(lambda _: Event().wait(), expire, 'no result for 1 seconds')
expect(os._exit, lambda lines, _: wait(lines), 'ended without a result (code 60)')
"""
        out = run.alone("-c", code, capture_output=True)
        self.assertEqual(out.returncode, 0, out.stderr)


class Fold(unittest.TestCase):
    def body(self, belly):
        """A barrel with two legs, 1.7 high; belly: how far it stands out over them."""
        high, turn_ = np.meshgrid(np.linspace(0.8, 1.4, 25), np.linspace(0, 2 * np.pi, 48, endpoint=False), indexing="ij")
        out = 0.14 + belly * np.exp(-(((high - 1.0) / 0.12) ** 2)) * np.clip(np.cos(turn_), 0, 1)
        x = np.stack([0.17 * np.sin(turn_), high, out * np.cos(turn_)], -1).reshape(-1, 3)
        k = np.arange(24 * 48).reshape(24, 48)
        on = np.roll(k, -1, 1)
        tris = np.concatenate([np.stack(t, -1).reshape(-1, 3) for t in ((k, on, k + 48), (on, on + 48, k + 48))])
        x = np.r_[x, [[0, 0, 0], [0, 1.7, 0]]]
        names = ["pelvis", "thigh_l", "thigh_r", "spine_01"]
        w = np.zeros((len(x), 4))
        w[:, 0] = 1
        heads = np.array([[0, 0.95, 0], [0.09, 0.92, 0], [-0.09, 0.92, 0], [0, 1.1, 0]])
        return SimpleNamespace(points=x, tris=np.r_[tris, [[0, 1200, 1201]]], weights=w, names=names,
                               at={n: i for i, n in enumerate(names)}, head=lambda n: heads[names.index(n)])

    def test_only_a_belly_that_stands_out_leaves_the_pelvis(self):
        flat, deep = self.body(0), self.body(0.12)
        np.testing.assert_array_equal(fold.ease_belly(flat), flat.weights)
        eased = fold.ease_belly(deep)
        np.testing.assert_allclose(eased.sum(1), 1)
        moved = eased[:, 3]
        self.assertGreater(moved.max(), 0.4)
        self.assertEqual(moved[deep.points[:, 2] < 0].max(), 0)  # the back stays as it is

    def test_a_shape_may_not_cost_what_the_pose_has_without_it(self):
        first = (0.87, 100, 90)
        cost = fold.Fold.cost
        self.assertLess(cost((0.89, 100, 90), first), cost(first, first))
        for worse in ((0.89, 180, 90), (0.89, 100, 140), (0.86, 100, 90)):
            self.assertGreater(cost(worse, first, least=0.87), cost(first, first, least=0.87))


@unittest.skipUnless(staged_archive(), "MPFB2 archive not staged")
class WholeRig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from makers_charrig import plain_figure

        cls.folder = TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.path = plain_figure({}, random.Random(5), Path(cls.folder.name))
        cls.shared = figure.base()
        cls.fig = figure.read(cls.path, cls.shared)
        cls.rest = cls.fig.points.copy()
        # the test process has threads of other tests, so the helpers are started from a fresh one
        code = """
import pickle, sys, cv2
from pathlib import Path
from capabilities.charrig import figure, run
cv2.setNumThreads(1)
shared = figure.base()
fig = figure.read(Path(sys.argv[1]), shared)
made = run.build(fig, shared)
Path(sys.argv[2]).write_bytes(pickle.dumps((fig, *made)))
"""
        made = Path(cls.folder.name) / "made.pickle"
        done = run.alone("-c", code, cls.path, made, capture_output=True)
        if done.returncode:
            raise AssertionError(done.stderr[-2000:])
        cls.fig, cls.body, cls.before, cls.fixes, cls.faces, cls.jaw = pickle.loads(
            made.read_bytes()
        )
        cls.skin = cls.fig.piece == 0
        cls.poses = poses(cls.body)

    def test_layout_is_read_back_point_for_point(self):
        self.assertEqual(int(self.skin.sum()), 13380)
        self.assertEqual(len(self.fig.names), 53)
        np.testing.assert_allclose(
            self.body.points[self.skin], self.rest[self.skin], atol=1e-6
        )

    def cuts(self, x):
        """Crossing surfaces. A hand that meets the other hand or the arm belongs to the pose, not to the skin of the joints."""
        old = self.before
        hands = [
            i
            for i, name in enumerate(old.names)
            if name.startswith(("hand", "thumb", *skeleton.FINGERS))
        ]
        held = (old.weights[:, hands].sum(1) > 0.5)[old.tris].any(1)
        return int((~held[skin.cuts(x, old.tris, old.points)].any(1)).sum())

    def test_deep_bends_cut_less_and_keep_their_volume(self):
        b, old = self.body, self.before
        n, whole = len(old.points), skin.volume(old.points, old.tris)
        for name in (
            "elbows bent",
            "long step",
            "arms up",
            "arms forward",
            "head bowed",
        ):
            now = skin.move(b, self.poses[name], self.fixes)[0][:n]
            was = old.skin(old.matrices(self.poses[name]))
            with self.subTest(name):
                self.assertLessEqual(self.cuts(now), self.cuts(was))
                self.assertGreater(skin.volume(now, old.tris) / whole, 0.93)

    def test_squat_and_bow_get_volume_back_and_cut_no_more(self):
        b, old = self.body, self.before
        n, whole = len(old.points), skin.volume(old.points, old.tris)
        for name in ("squat", "bow"):
            now = skin.move(b, self.poses[name], self.fixes)[0][:n]
            was = old.skin(old.matrices(self.poses[name]))
            with self.subTest(name):
                self.assertGreater(
                    skin.volume(now, old.tris) / whole,
                    min(fold.GOALS[name], skin.volume(was, old.tris) / whole + 0.01),
                )
                self.assertLessEqual(self.cuts(now), self.cuts(was))

    def test_the_hands_pass_each_other_when_both_arms_are_held_out(self):
        b, n = self.body, int(self.skin.sum())
        hands = [
            [
                k
                for k, name in enumerate(b.names)
                if name.endswith(s) and name.startswith(("hand", "thumb", *skeleton.FINGERS))
            ]
            for s in ("_l", "_r")
        ]
        left, right = (b.weights[:n, k].sum(1) > 0.5 for k in hands)
        for name in ("squat", "arms forward"):
            x = skin.move(b, self.poses[name], self.fixes)[0][:n]
            with self.subTest(name):
                self.assertGreater(cKDTree(x[left]).query(x[right])[0].min(), 0.019)
                self.assertLess(b.open[name], 30)

    def test_a_shape_for_two_bends_waits_for_both(self):
        S, keys = self.fixes
        S = {
            **S,
            "fix_trunk_hip_l": (
                np.array([5]),
                np.ones((1, 3)),
                "together",
                ("fix_trunk_bow", "fix_hip_l_112", 0.3),
            ),
        }
        share = lambda q: skin.shares(self.body, (S, keys), q)["fix_trunk_hip_l"]
        self.assertAlmostEqual(share({}), 0, 6)
        self.assertLess(share(self.poses["bow"]), 1e-3)
        self.assertGreater(share(self.poses["squat"]), 0.5)

    def test_a_bowed_head_does_not_bend_the_skull(self):
        on = self.body.weights[:, self.body.at["head"]] > 0.985
        for name, (rows, shift, *_) in self.fixes[0].items():
            if name.startswith("fix_neck"):
                with self.subTest(name):
                    far = np.linalg.norm(shift[on[rows]], axis=1).max(initial=0)
                    self.assertLess(far, 3e-3)

    def test_jaw_bone_and_open_mouth_shape_agree(self):
        rows, shift = self.faces["jawOpen"]
        shape = self.body.points.copy()
        shape[rows] += shift
        bone = skin.move(self.body, {"jaw": turn([1, 0, 0], self.jaw)}, self.fixes)[0]
        self.assertLess(np.linalg.norm(bone - shape, axis=1).max(), 1.5e-3)

    def test_open_mouth_keeps_its_lining_under_the_cheeks(self):
        b, lining = self.body, self.fig.lining
        self.assertTrue(400 < len(lining) < 520)
        rows, shift = self.faces["jawOpen"]
        x = b.points.copy()
        x[rows] += shift
        outer = np.setdiff1d(np.flatnonzero(self.skin), lining)
        out = picture.normals(x, b.tris)[outer]
        far, near = cKDTree(x[outer]).query(x[lining])
        above = ((x[lining] - x[outer][near]) * out[near]).sum(1)[far < 0.01]
        self.assertLess(above.max(), 1e-3)

    def test_no_fold_of_the_lining_hangs_before_the_upper_teeth(self):
        b, fig = self.body, self.fig
        rows, shift = self.faces["jawOpen"]
        x = b.points.copy()
        x[rows] += shift
        up, low = (x[fig.piece == fig.pieces.index(n)] for n in ("teeth_up", "teeth_low"))
        between = (up[:, 1].min() + low[:, 1].max()) / 2
        front = up[np.abs(up[:, 0]) < 0.008]
        here = (np.abs(x[:, 0]) < 0.008) & (x[:, 1] > between) & (x[:, 2] > front[:, 2].max())
        inside = np.zeros(len(x), bool)
        inside[fig.lining] = True
        lip = here & self.skin & ~inside & (x[:, 1] < up[:, 1].max())
        self.assertTrue((here & inside).any() and lip.any())
        self.assertGreater(x[here & inside, 1].min(), x[lip, 1].min() - 1e-3)

    def test_the_front_heel_stands_when_the_walk_changes_feet(self):
        b = self.body
        for t in np.arange(24) / 24:
            q = skeleton.walk(b, t)
            m = b.matrices(q)
            feet = {s: b.skin(m, *skeleton.foot(b, s)) for s in "lr"}
            floor = min(v[:, 1].min() for v in feet.values())
            if t in (0, 0.5):
                front = feet["l" if t == 0 else "r"]
                self.assertEqual(front[:, 2].max(), max(v[:, 2].max() for v in feet.values()))
                sole = front[front[:, 1] < front[:, 1].min() + 0.003]
                self.assertLess(front[:, 1].min() - floor, 0.01)
                self.assertLess(sole[:, 2].mean(), front[:, 2].mean())
            drop = skeleton.ground(b, q)
            low = np.concatenate(list(feet.values()))[:, 1].min() + drop
            self.assertLess(abs(low), 0.01)

    def test_the_arms_swing_calmly_in_the_walk(self):
        b = self.body
        navel = (b.head("spine_01")[1] + b.head("spine_02")[1]) / 2
        for t in np.arange(12) / 12:
            m = b.matrices(skeleton.walk(b, t))
            for s in "lr":
                at = [
                    m[b.at[n], :, :3] @ b.head(n) + m[b.at[n], :, 3]
                    for n in (f"upperarm_{s}", f"lowerarm_{s}", f"hand_{s}")
                ]
                u, v = at[1] - at[0], at[2] - at[1]
                bend = np.degrees(
                    np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
                )
                self.assertTrue(14 < bend < 35, bend)
                hand = b.weights[
                    :,
                    [
                        k
                        for k, x in enumerate(b.names)
                        if x.endswith("_" + s)
                        and x.startswith(
                            ("hand", "thumb", "index", "middle", "ring", "pinky")
                        )
                    ],
                ].sum(1)
                i = np.flatnonzero(hand > 0.8)
                high = b.skin(m, b.points[i], b.weights[i])[:, 1].max()
                self.assertLess(high, m[b.at["spine_01"], 1, 3] + m[b.at["spine_01"], 1, :3] @ b.head("spine_01") + navel - b.head("spine_01")[1])

    def test_blink_shuts_and_stays_outside_the_eyeball(self):
        rows, shift = self.faces["blinkLeft"]
        x = self.body.points.copy()
        x[rows] += shift
        eye = self.fig.eyes[0]
        radius = np.linalg.norm(
            self.body.points[self.fig.piece == 1] - eye, axis=1
        ).mean()
        self.assertGreater(np.linalg.norm(x[rows] - eye, axis=1).min(), radius)

    def test_eyes_shut_and_lips_stay_together_in_smile_and_frown(self):
        run.W.update(body=self.body, both=self.fig.piece > 2, piece=self.fig.piece)
        found = run.face_numbers(self.fig, self.faces)
        for side in ("Left", "Right"):
            self.assertLess(found["blink" + side], 0.03)
        for name in ("smile", "frown", "browUp", "browDown"):
            rest, moved = found[name]
            with self.subTest(name):
                self.assertLessEqual(moved, 1.1 * rest + 40)

    def test_fist_closes_and_the_thumb_lies_over_two_fingers(self):
        b, q = self.body, self.poses["fist"]
        m = b.matrices(skin.complete(b, q))

        def at(name, x=None):
            j = b.at[name]
            return m[j, :, :3] @ (b.heads[j] if x is None else x) + m[j, :, 3]

        for (finger, side), (angles, _) in b.curl.items():
            with self.subTest(finger + side):
                self.assertGreater(sum(angles), 0.85 * 248)
        for side in "lr":
            last = b.head(f"thumb_03_{side}")
            tip = at(
                f"thumb_03_{side}", last + 0.75 * (last - b.head(f"thumb_02_{side}"))
            )
            link = (at(f"middle_02_{side}") + at(f"middle_03_{side}")) / 2
            wide = np.linalg.norm(at(f"index_01_{side}") - at(f"pinky_01_{side}"))
            self.assertLess(np.linalg.norm(tip - link), 0.5 * wide)

    def test_spread_fingers_lie_farther_apart_than_at_rest(self):
        def turned(b):
            """the same figure with its hands turned at the wrists: the palms look forward"""
            c = copy.copy(b)
            c.points, c.heads = b.points.copy(), b.heads.copy()
            hand = ("hand", "thumb", *skeleton.FINGERS)
            for s, sign in skeleton.SIDES:
                own = [k for k, n in enumerate(b.names) if n.startswith(hand) and n.endswith("_" + s)]
                wrist, by = b.head(f"hand_{s}"), turn(b.head(f"hand_{s}") - b.head(f"lowerarm_{s}"), 80 * sign)
                part = b.weights[:, own].sum(1)[:, None]
                c.points += part * ((b.points - wrist) @ by.T + wrist - b.points)
                c.heads[own] = (b.heads[own] - wrist) @ by.T + wrist
            return c

        for name, b in (("hands at the thighs", self.body), ("palms forward", turned(self.body))):
            now = skin.move(b, poses(b)["fingers spread"])[0]
            for side in "lr":
                ends = []
                for f in ("thumb", *skeleton.FINGERS):
                    own = np.flatnonzero(b.weights[:, b.at[f"{f}_03_{side}"]] > 0.5)
                    far = np.linalg.norm(b.points[own] - b.head(f"{f}_02_{side}"), axis=1)
                    ends.append(own[far.argmax()])
                for f, i, j in zip(("thumb", *skeleton.FINGERS), ends, ends[1:]):
                    with self.subTest(name, finger=f, side=side):
                        rest, wide = (np.linalg.norm(x[i] - x[j]) for x in (b.points, now))
                        self.assertGreater(wide, rest + 0.004)

    def test_squat_stops_where_the_belly_lies_on_the_thighs(self):
        b = copy.copy(self.body)
        b.hip = skeleton.Body.hip
        squat = poses(b)["squat"]
        limit = hip_limit.hip_limit(b, squat, self.fixes)
        self.assertEqual(limit, self.body.hip)
        x, hip = b.points, b.head("thigh_l")
        trunk = np.isin(
            b.weights.argmax(1), [b.at[n] for n in ("pelvis", "spine_01", "spine_02")]
        )
        round_ = np.exp(
            -(((x[:, 1] - hip[1] - 0.16) / 0.09) ** 2) - (x[:, 0] / 0.16) ** 2
        )
        fat = copy.copy(b)
        fat.points = x.copy()
        fat.points[:, 2] += 0.12 * round_ * (trunk & (x[:, 2] > hip[2]))
        less = hip_limit.hip_limit(fat, squat, self.fixes)
        self.assertLess(less, limit)
        fat.hip = less
        fat_step = copy.copy(fat)
        fat_step.hip = 50
        lifted = poses(fat_step)["long step"]["thigh_l"]
        np.testing.assert_allclose(lifted, turn([-1, 0, 0], 50), atol=1e-9)
        np.testing.assert_allclose(poses(fat_step)["walk"]["thigh_l"], self.poses["walk"]["thigh_l"])
        now = skin.move(fat, poses(fat)["squat"], self.fixes)[0]
        self.assertLessEqual(hip_limit.Belly(fat).depth(now), hip_limit.TOUCH)

    def test_file_has_bones_shapes_and_the_clip(self):
        frames, at = export.track(self.body, [("blink", {}, run.two("blink"), 0.1)], 24)
        out = Path(self.folder.name) / "rig.glb"
        code = cv2.imencode(".png", np.full((4, 4, 3), 90, np.uint8))[1].tobytes()
        paint = SimpleNamespace(
            image=code,
            mime="image/png",
            sampler=None,
            factor=[1, 1, 1, 1],
            roughness=0.8,
        )
        export.write(
            out,
            self.body,
            self.fixes,
            self.faces,
            self.fig.piece,
            self.fig.pieces,
            frames,
            self.fig.uv,
            self.fig.uv_faces,
            looks={"skin": paint, "eye_l": paint, "eye_r": paint},
        )
        doc, blob, _ = glbcheck._parse_glb_container(out)
        self.assertEqual(len(doc["skins"][0]["joints"]), 62)
        self.assertEqual(len(doc["images"]), 1)  # the same picture is kept once
        looks = {
            m["name"]: figure.look(doc, blob, m["primitives"][0]) for m in doc["meshes"]
        }
        self.assertEqual(looks["skin"].image, code)
        self.assertEqual(looks["eye_r"].image, code)
        self.assertIsNone(looks["tongue"])
        names = doc["meshes"][0]["extras"]["targetNames"]
        for want in (
            "blinkLeft",
            "blinkRight",
            "browUp",
            "browDown",
            "aa",
            "ih",
            "ou",
            "ee",
            "oh",
        ):
            self.assertIn(want, names)
        self.assertEqual(doc["animations"][0]["name"], "check")
        self.assertIn("blink", at)


if __name__ == "__main__":
    unittest.main()
