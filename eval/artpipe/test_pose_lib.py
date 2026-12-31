"""Known-answer fixtures for the COCO-18 idle, exercise, and turntable poses."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import pose_lib


BODY_NAMES = (
    "nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri",
    "r_hip", "r_knee", "r_ank", "l_hip", "l_knee", "l_ank",
)
FACE_NAMES = ("r_eye", "l_eye", "r_ear", "l_ear")
DEFAULT = {
    "nose": (.5, .10), "neck": (.5, .19),
    "r_sho": (.415, .21), "r_elb": (.395, .35), "r_wri": (.38, .48),
    "l_sho": (.585, .21), "l_elb": (.605, .35), "l_wri": (.62, .48),
    "r_hip": (.45, .50), "r_knee": (.45, .71), "r_ank": (.445, .92),
    "l_hip": (.55, .50), "l_knee": (.55, .71), "l_ank": (.555, .92),
}
ARM_NAMES = ("r_elb", "r_wri", "l_elb", "l_wri")
ARMS = {
    "stand_apy": ((.375, .355), (.345, .49), (.625, .355), (.655, .49)),
    "arms_crossed": ((.39, .34), (.54, .40), (.61, .34), (.46, .40)),
    "wave": ((.295, .17), (.285, .04), (.605, .35), (.62, .48)),
    "victory": ((.31, .14), (.245, .03), (.69, .14), (.755, .03)),
    "hands_on_hips": ((.33, .33), (.425, .46), (.67, .33), (.575, .46)),
    "point": ((.395, .35), (.38, .48), (.715, .24), (.845, .22)),
}
BODY = {
    "walk": ((.50, .10), (.50, .19), (.415, .21), (.375, .34), (.345, .45),
             (.585, .21), (.615, .33), (.655, .44), (.45, .50), (.42, .70),
             (.39, .89), (.55, .50), (.57, .72), (.59, .93)),
    "kneel": ((.50, .16), (.50, .25), (.39, .28), (.33, .42), (.35, .54),
              (.61, .28), (.66, .43), (.60, .56), (.44, .58), (.28, .56),
              (.28, .87), (.55, .60), (.57, .88), (.72, .83)),
    "dab": ((.54, .22), (.52, .28), (.44, .30), (.56, .20), (.62, .13),
            (.60, .28), (.64, .34), (.70, .30), (.47, .52), (.45, .72),
            (.44, .92), (.55, .52), (.56, .72), (.57, .92)),
    "contrapposto": ((.48, .11), (.49, .20), (.40, .22), (.365, .36), (.41, .49),
                    (.57, .22), (.595, .36), (.61, .49), (.45, .51), (.42, .72),
                    (.39, .92), (.53, .51), (.55, .71), (.56, .92)),
}
NEUTRAL_FRONT = (
    (.5, .100), (.5, .190), (.415, .210), (.375, .355), (.345, .490), (.585, .210),
    (.625, .355), (.655, .490), (.45, .500), (.450, .710), (.446, .920), (.55, .500),
    (.550, .710), (.554, .920), (.482, .084), (.518, .084), (.460, .094), (.540, .094),
)
NEUTRAL_SIDE_X = (.456, .504, .506, .510, .488, .506, .510, .488, .5, .494, .504, .5, .494, .504, .5, .464, .5, .498)
WAVE_SIDE_X = (.456, .504, .506, .508, .486, .506, .508, .486, .5, .494, .504, .5, .494, .504, .5, .464, .5, .498)


class PoseLibraryTests(unittest.TestCase):
    def test_named_front_poses_have_exact_joint_order_and_positions(self):
        self.assertEqual(pose_lib.COCO18_NAMES, list(BODY_NAMES + FACE_NAMES))
        self.assertEqual(set(pose_lib.POSES), set(ARMS) | set(BODY) | {"sit", "crouch"})
        self.assertEqual(set(pose_lib.WORDS), set(pose_lib.POSES))
        positions = {
            name: tuple(({**DEFAULT, **dict(zip(ARM_NAMES, points))})[joint] for joint in BODY_NAMES)
            for name, points in ARMS.items()
        }
        for name, expected in (positions | BODY).items():
            with self.subTest(pose=name):
                x, y = expected[0]
                face = ((x - .018, y - .016), (x + .018, y - .016), (x - .040, y - .006), (x + .040, y - .006))
                values = [tuple(round(v, 6) for v in point) for point in pose_lib.POSES[name]]
                self.assertEqual(values, [(round(x, 6), round(y, 6), 1.) for x, y in expected + face])

    def test_folded_poses_show_bent_legs_from_every_side(self):
        """A seated thigh lies level and the shin hangs under the knee. The old rig hung both, like a standing leg."""
        views = {name: [pose_lib.POSES[name], pose_lib.project(name, 90), pose_lib.project(name, -60)]
                 for name in ("sit", "crouch")}
        for name, rigs in views.items():
            for rig in rigs:
                with self.subTest(pose=name, nose=rig[0]):
                    legs = [(rig[hip], rig[hip + 1], rig[hip + 2]) for hip in (8, 11)]
                    hip, knee, ankle = max(legs, key=lambda leg: abs(leg[1][0] - leg[0][0]))
                    self.assertGreater(abs(knee[0] - hip[0]), 1.5 * abs(knee[1] - hip[1]))
                    self.assertGreater(ankle[1] - knee[1], 1.5 * abs(ankle[0] - knee[0]))
                    self.assertAlmostEqual(max(p[1] for p in rig), .92, places=5)
        front = pose_lib.project("sit", 0)
        self.assertTrue(all(c == 1 for _, _, c in front))
        self.assertGreater(front[9][1] - front[8][1], .03)     # tilted down, so a thigh toward the viewer keeps a length

    def test_a_named_pose_keeps_its_build_on_every_canvas(self):
        """Shoulders about a fifth of the height apart, on narrow and on wide pictures; never outside the frame."""
        for width, height in ((640, 896), (832, 1216), (1024, 1024), (1216, 832), (512, 1536)):
            for name, points in pose_lib.POSES.items():
                with self.subTest(pose=name, canvas=(width, height)):
                    px = [(x * width, y * height) for x, y, _ in pose_lib.on_canvas(points, width, height, .86)]
                    self.assertTrue(all(0 < x < width and 0 < y < height for x, y in px))
                    torso = (px[8][1] + px[11][1]) / 2 - px[1][1]
                    shoulders = px[5][0] - px[2][0]
                    narrow = .4 if name in ("sit", "crouch") else .5       # turned views show the shoulders narrower
                    self.assertTrue(narrow < shoulders / torso < .75, round(shoulders / torso, 3))

    def test_neutral_turntable_preserves_yaw_handedness_and_local_depth(self):
        project = pose_lib.project
        self.assertEqual(project("stand_apy", 0), [(x, y, 1.) for x, y in NEUTRAL_FRONT])
        radii = [y for _, y in NEUTRAL_FRONT]
        side = [(x, y, 0. if i in (14, 16) else 1.) for i, (x, y) in enumerate(zip(NEUTRAL_SIDE_X, radii))]
        self.assertEqual(project("stand_apy", 90), side)
        self.assertEqual(project("stand_apy", 450), side)
        self.assertEqual(project("stand_apy", -270), side)
        rear = [(round(1 - x, 6), y, 1.) for x, y in NEUTRAL_FRONT]
        for idx in (0, 14, 15):
            rear[idx] = (.5, radii[idx], 0.)
        self.assertEqual(project("stand_apy", 180), rear)
        self.assertEqual(project("stand_apy", -90)[14:], [(.536, .084, 1.), (.5, .084, 0.),
                                                         (.502, .094, 1.), (.5, .094, 0.)])
        three_quarter = project("stand_apy", 45)
        self.assertEqual([three_quarter[i] for i in (0, 3, 5, 7, 15, 16)],
                         [(.468887, .1, 1.), (.418683, .355, 1.), (.564347, .21, 1.),
                          (.601116, .49, 1.), (.487272, .084, 1.), (.5, .094, 0.)])

    def test_generic_pose_reprojects_depth_and_recenters_head_and_neck(self):
        wave = pose_lib.project("wave", 90)
        self.assertEqual([p[0] for p in wave], list(WAVE_SIDE_X))
        self.assertEqual([round(p[1], 6) for p in wave], [.1, .19, .21, .17, .04, .21, .35, .48,
                                              .5, .71, .92, .5, .71, .92, .084, .084, .094, .094])
        self.assertEqual([p[2] for p in wave], [1.] * 14 + [0., 1., 0., 1.])
        self.assertEqual(pose_lib.project("wave", -90)[14:17],
                         [(.536, .084, 1.), (.5, .084, 0.), (.502, .094, 1.)])
        dab = pose_lib.project("dab", 0)
        self.assertEqual(dab[0], (.51, .22, 1.))
        self.assertEqual(dab[1], (.49, .28, 1.))
        self.assertEqual(dab[7], (.67, .30, 1.))
        with self.assertRaisesRegex(ValueError, "Unknown pose 'absent'"):
            pose_lib.project("absent", 45)

    def test_face_visibility_at_turn_boundaries_and_original_confidence(self):
        def confidence(angle, index):
            return pose_lib.project("stand_apy", angle)[index][2]
        for angle, idx, expected in (
            (115, 0, 1.), (116, 0, 0.), (244, 0, 0.), (245, 0, 1.),
            (40, 16, 1.), (41, 16, 0.), (139, 16, 0.), (140, 16, 1.), (140.5, 16, 1.),
            (220, 17, 1.), (221, 17, 0.), (319, 17, 0.), (320, 17, 1.),
            (315, 15, 1.), (105, 15, 1.), (106, 15, 0.), (254, 14, 0.), (255, 14, 1.), (255.5, 14, 1.),
        ):
            with self.subTest(angle=angle, idx=idx):
                self.assertEqual(confidence(angle, idx), expected)
        fixture = list(pose_lib.POSES["wave"])
        fixture[3] = (.02, .4225, 0.)
        fixture[5] = (0., .51, .65)
        fixture[6] = (1., .55, .5)
        with patch.dict(pose_lib.POSES, {"fixture": fixture}):
            projected = pose_lib.project("fixture", 0)
        self.assertEqual(projected[3], (.5, .4225, 0.))
        self.assertEqual(projected[5], (.02, .51, .65))
        self.assertEqual(projected[6], (.98, .55, .5))


if __name__ == "__main__":
    unittest.main()
