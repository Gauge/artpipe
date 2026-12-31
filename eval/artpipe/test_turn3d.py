"""turn3d on a small made picture: a ball (head) on a slab (body) with a dark dot on the ball's nearest point."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.turn3d import plan as turn_plan  # noqa: E402
import turn3d  # noqa: E402
import turn3d_mesh  # noqa: E402

SIZE, BALL = 256, (128, 92, 52)                              # x, y, radius
LIGHT = {"key": {"direction": [-0.6, 0.3, 0.74], "colour": [1, 1, 1], "intensity": 0.8}, "ambient": [0.3, 0.3, 0.3]}


def sky(x, y):
    return np.dstack([np.full_like(x, 190), 70 + x * 0.6, 80 + y * 0.6])


def write_bundle(folder, foot=230):
    """A flat-lit bundle of backdrop, body and head, and a depth picture that fits it."""
    y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
    bx, by, r = BALL
    d2 = (x - bx) ** 2 + (y - by) ** 2
    head = d2 < r * r
    z = np.sqrt(np.maximum(r * r - d2, 0))
    body = (abs(x - bx) < 60) & (y > 130) & (y < foot)
    flat = np.dstack([np.zeros_like(x), np.zeros_like(x), np.ones_like(x)])
    ball = np.dstack([(x - bx) / r, -(y - by) / r, z / r])
    paint = {"sky": sky(x, y),
             "body": np.dstack([np.full_like(x, 60), np.full_like(x, 120), np.full_like(x, 70)]),
             "head": np.dstack([np.full_like(x, 90), np.full_like(x, 130), np.full_like(x, 210)])}
    paint["head"][d2 < 36] = 20
    masks = {"sky": np.ones_like(head), "body": body, "head": head}
    source, layers = np.zeros((SIZE, SIZE, 3), np.float32), []
    for name, mask in masks.items():
        source[mask] = paint[name][mask]
        normal = np.where(head[..., None], ball, flat) if name == "head" else flat
        maps = {"albedo": paint[name], "shading": np.full_like(source, 255), "highlight": np.zeros_like(source),
                "normal": (normal[..., ::-1] * 0.5 + 0.5) * 255, "mask": mask * 255.0}
        files = {}
        for key, value in maps.items():
            files[key] = f"{name}_{key}.png"
            cv2.imwrite(str(folder / files[key]), np.rint(value).astype(np.uint8))
        layers.append({"name": name, "group": [] if name == "sky" else ["figure"], "files": files})
    cv2.imwrite(str(folder / "source.png"), np.rint(source).astype(np.uint8))
    depth = np.where(head, 130 + z, np.where(body, 130, 20))
    cv2.imwrite(str(folder / "depth.png"), depth.astype(np.uint8))
    (folder / "flatlit.json").write_text(json.dumps({"schema": "artpipe.flatlit/1", "canvas": {"width": SIZE, "height": SIZE},
                                                     "files": {"source": "source.png"}, "layers": layers, "light": LIGHT}))


def dot(image):
    """Centre of the dark dot, as x, y."""
    dark = (image[..., :3].max(2) < 60)
    ys, xs = np.nonzero(dark)
    return np.array([xs.mean(), ys.mean()])


class Turn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        write_bundle(cls.folder)
        cls.bundle = turn3d.read_bundle(cls.folder)
        cls.depth = cv2.imread(str(cls.folder / "depth.png"), 0).astype(np.float32)
        cls.scene = turn3d.Scene(cls.bundle, cls.depth, yaw=20, pitch=10)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_rest_pose_is_the_source(self):
        difference = np.abs(self.scene.frame((0, 0)).astype(float) - self.bundle["source"])
        self.assertLess(difference.mean(), 1.5)

    def test_directions(self):
        rest = dot(self.scene.frame((0, 0), relight=False))
        right, left = (dot(self.scene.frame((v, 0), relight=False)) - rest for v in (20, -20))
        down, up = (dot(self.scene.frame((0, v), relight=False)) - rest for v in (10, -10))
        self.assertGreater(right[0], 4)
        self.assertLess(left[0], -4)
        self.assertGreater(down[1], 2)
        self.assertLess(up[1], -2)
        self.assertLess(max(abs(right[1]), abs(left[1]), abs(down[0]), abs(up[0])), 1.5)

    def test_a_flat_figure_is_filled_up_to_a_round_body(self):
        """Drawn cloth without shading: a bar 80 px wide becomes about 40 deep, its outline and deeper relief stay."""
        bar = np.zeros((240, 240), bool)
        bar[20:220, 80:160] = True
        z = turn3d.rounded(np.full(bar.shape, 7, np.float32), bar)
        self.assertAlmostEqual(z[120, 120] - 7, 40, delta=8)
        self.assertLess(z[120, 80:86].max() - 7, 2)
        self.assertGreater(np.diff(z[120, 88:118:6]).min(), 0)
        deep = np.where(bar, 60 * np.sqrt(np.maximum(1 - ((np.arange(240) - 119.5) / 40) ** 2, 0)), 0).astype(np.float32)
        self.assertLess(np.abs(turn3d.rounded(deep, bar) - deep)[120, 100:140].max(), 6)

    def test_the_camera_adds_to_the_turn(self):
        most = max(turn3d.poses(path={})[0], key=lambda p: p[0])
        self.assertAlmostEqual(most[0], 20, delta=.1)
        self.assertGreater(most[2], 1)

    def test_light_stays_fixed(self):
        """Light from the left: turned right the ball's left cheek faces away less, so paint fixed to it changes brightness."""
        fixed, painted = (self.scene.frame((20, 0), relight=on).astype(float).mean(2) for on in (True, False))
        flat = self.scene.frame((-20, 0)).astype(float).mean(2) / np.maximum(self.scene.frame((-20, 0), relight=False).mean(2), 1)
        gain = fixed / np.maximum(painted, 1)
        x, y, r = BALL
        spot = np.s_[y - 24:y - 12, x - 6:x + 6]
        self.assertLess(gain[spot].mean(), 0.97)             # turned away from the light
        self.assertGreater(flat[spot].mean(), 1.02)          # turned towards it
        still = np.s_[8:20, 8:40]
        self.assertAlmostEqual(gain[still].mean(), 1, places=2)

    def test_no_ring_around_the_figure(self):
        """The backdrop fill continues the backdrop's colour."""
        figure = cv2.imread(str(self.folder / "head_mask.png"), 0) + cv2.imread(str(self.folder / "body_mask.png"), 0) > 0
        ring = self.scene.hole & ~figure
        y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
        self.assertLess(np.abs(self.scene.back - sky(x, y))[ring].max(), 10)

    def test_no_dark_ring_without_a_background_layer(self):
        """A cutout's bundle holds only the figure. What the turn uncovers takes the colour of the ground around it."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_bundle(folder)
            doc = json.loads((folder / "flatlit.json").read_text())
            doc["layers"] = doc["layers"][1:]
            (folder / "flatlit.json").write_text(json.dumps(doc))
            scene = turn3d.Scene(turn3d.read_bundle(folder), cv2.imread(str(folder / "depth.png"), 0).astype(np.float32))
            figure = scene.figure
            y, x = np.mgrid[:SIZE, :SIZE].astype(np.float32)
            self.assertLess(np.abs(scene.back - sky(x, y))[scene.hole & ~figure].max(), 10)
            for yaw in (-20, 20):
                away = turn3d._edt(scene.frame((yaw, 0), backdrop=False)[..., 3] < 8) > 2
                off = np.abs(scene.frame((yaw, 0)).astype(np.float32) - sky(x, y))
                self.assertLess(off[away & ~figure].max(), 14)

    def test_a_figure_cut_off_by_the_picture_keeps_that_edge_covered(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_bundle(folder, foot=SIZE)
            scene = turn3d.Scene(turn3d.read_bundle(folder), cv2.imread(str(folder / "depth.png"), 0).astype(np.float32), yaw=20, pitch=10)
        still = scene.frame((0, 0), relight=False).astype(int)
        middle = slice(BALL[0] - 40, BALL[0] + 40)
        for pose in ((0, 10), (0, -10), (20, 10), (-20, -10), (15, 5, 5, 5)):
            frame = scene.frame(pose, relight=False).astype(int)
            with self.subTest(pose=pose):
                self.assertLess(np.abs(frame[-12:, middle] - still[-12:, middle]).max(), 25)
                self.assertGreater(scene.frame(pose, backdrop=False)[-1, middle, 3].min(), 250)

    def test_past_an_edge_the_outline_keeps_its_slope(self):
        y, x = np.mgrid[:80, :80]
        shoulder = (y > 40 - 2 * x).astype(np.float32)                          # wider inside: narrower past the edge
        shoulder[33:, :3] = 1                                                   # a cutout goes flat right at the edge
        at, cover = turn3d.beyond(turn3d.past_edges(shoulder), np.array([(-10.0, v) for v in (30, 40, 60, 78)], np.float32), 80, 80)
        np.testing.assert_allclose(cover, [0, 0, 1, 1], atol=0.01)              # a mirror alone would draw a second shoulder
        self.assertGreater(shoulder[at[2:, 1].astype(int), at[2:, 0].astype(int)].min(), 0)
        start = []
        for column in np.arange(2.0, -6, -1):
            _, cover = turn3d.beyond(turn3d.past_edges(shoulder), np.array([(column, v) for v in range(80)], np.float32), 80, 80)
            start.append(int(np.argmax(cover > 0.5)))
        steps = np.diff(start)
        self.assertTrue((steps >= 0).all() and steps.max() <= 3, start)         # one line, no notch
        self.assertAlmostEqual(start[0], 36, delta=1)
        self.assertEqual(turn3d.past_edges(np.pad(shoulder, 2)), {})

    def test_turning_only_the_head(self):
        scene = turn3d.Scene(self.bundle, self.depth, turn="head", yaw=20, pitch=10, follow=0)
        rest, turned = (scene.frame((v, 0), relight=False).astype(float) for v in (0, 20))
        self.assertLess(np.abs(rest - turned)[190:225, 80:176].mean(), 1)
        self.assertGreater(np.abs(rest - turned)[60:120, 90:166].mean(), 1)
        with self.assertRaises(ValueError):
            turn3d.Scene(self.bundle, self.depth, turn="tail")

    def test_mesh_loaded_back_matches_the_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            facts = turn3d_mesh.export(self.scene, tmp, 20.0, 10.0)
            self.assertLess(facts["error_px"]["three_sliders"], 2)
            back = cv2.imread(str(Path(tmp) / "backdrop.png")).astype(float)
            for pose in ((0, 0), (20, 0), (0, -10), (20, 10), (-12, 6)):
                glb = turn3d_mesh.draw_glb(Path(tmp) / "turn.glb", *pose).astype(float)
                drawn = back + (glb[..., :3] - back) * glb[..., 3:] / 255
                frame = self.scene.frame(pose, relight=False).astype(float)
                self.assertLess(np.abs(drawn - frame).mean(), 3, pose)

    def test_step_writes_its_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            step = {"bundle": str(self.folder / "flatlit.json"), "depth": str(self.folder / "depth.png"),
                    "path": {"seconds": 0.25}}
            self.assertEqual(turn3d.run_step(step, tmp, lambda p: p), Path(tmp) / "preview.png")
            doc = json.loads((Path(tmp) / "turn.json").read_text())
            self.assertEqual((len(doc["frames"]), doc["fps"]), (6, 24))
            for name in [f["file"] for f in doc["frames"]] + ["preview.png", "mesh/turn.glb", "mesh/mesh.json"]:
                self.assertTrue((Path(tmp) / name).is_file(), name)
            self.assertEqual({r["part"] for r in doc["uncovered_px"]}, {"body", "backdrop"})


class Plan(unittest.TestCase):
    def test_a_bundle_of_one_layer_needs_no_figure_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_bundle(folder)
            doc = json.loads((folder / "flatlit.json").read_text())
            doc["layers"] = [{**doc["layers"][-1], "group": []}]
            (folder / "flatlit.json").write_text(json.dumps(doc))
            turn3d.read_bundle(folder)
            doc["layers"] *= 2
            (folder / "flatlit.json").write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "no figure group"):
                turn3d.read_bundle(folder)

    def test_refusals(self):
        for step in ({}, {"angles": [[5, 0]], "path": {}}, {"angles": [[50, 0]]}, {"angles": [[0, 40]]}, {"angles": [5]},
                     {"path": {"speed": 2}}, {"path": {"yaw": 44, "camera": 5}}, {"angles": [[5, 0]], "light": [0, 0, 0]}):
            with self.assertRaises(ValueError, msg=step):
                turn_plan.validate(step)
        turn_plan.validate({"path": {}})
        turn_plan.validate({"angles": [[20, 5], [-45, 0]]})


if __name__ == "__main__":
    unittest.main()
