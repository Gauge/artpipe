import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/dev")]
try:
    import cv2  # noqa: F401
    import numpy as np
    import scipy  # noqa: F401
    import garment_score as score
    import tailor
    MISSING = ""
except ImportError as error:
    MISSING = str(error)


def barrel(radius, low, high, rows, columns=32, caps=False):
    """Four-sided faces round an upright axis, outside out; the caps close it to a small ring filled by one fan of quads."""
    angle = np.linspace(0, 2 * np.pi, columns, endpoint=False)
    levels = [(radius, y) for y in np.linspace(low, high, rows + 1)]
    if caps:
        levels = [(1e-3, low), (radius / 2, low), *levels, (radius / 2, high), (1e-3, high)]
    points = np.array([[r * np.cos(a), y, r * np.sin(a)] for r, y in levels for a in angle])
    k = np.arange(columns)
    quads = [np.stack([i * columns + k, (i + 1) * columns + k, (i + 1) * columns + (k + 1) % columns, i * columns + (k + 1) % columns], 1)
             for i in range(len(levels) - 1)]
    if caps:
        last = (len(levels) - 1) * columns
        for start, turn in ((0, 1), (last, -1)):
            half = columns // 2
            fan = [[start + j, start + j + 1, start + columns - 2 - j, start + columns - 1 - j] for j in range(half - 1)]
            quads.append(np.array(fan)[:, ::turn])
    return points, np.concatenate(quads)


def blocks(solid, grid, rounds=6):
    """The skin of a set of cubes as four-sided faces, outside out, a little smoothed."""
    step, low = grid[1, 0, 0, 0] - grid[0, 0, 0, 0], grid[0, 0, 0]
    full, faces = np.pad(solid, 1), []
    for axis in range(3):
        u, v = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        jump = np.diff(full.astype(int), axis=axis)
        for sign in (-1, 1):
            at = np.argwhere(jump == sign)
            at[:, axis] += 1
            corners = [at, at + u, at + u + v, at + v]
            faces.append(np.stack(corners if sign < 0 else corners[::-1], 1))
    corners, index = np.unique(np.concatenate(faces).reshape(-1, 3), axis=0, return_inverse=True)
    points, quads = low + (corners - 1.5) * step, index.reshape(-1, 4)
    for _ in range(rounds):
        points = points - .5 * (tailor.Cloth(points, quads).lap @ points)
    return points, quads


@unittest.skipIf(MISSING, MISSING)
class Tailor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dummy = barrel(.15, 0, 1.6, 40, caps=True)
        cls.truth = barrel(.20, .5, 1.2, 40)
        solid = cls.dummy[0], tailor.triangles(cls.dummy[1])
        cloth = cls.truth[0], tailor.triangles(cls.truth[1])
        low, high = np.array([-.25, 0, -.25]), np.array([.25, 1.6, .25])
        cls.cameras, cls.pictures = {}, {}
        for yaw in score.ANGLES:
            view = score.View(yaw, low, high, 360)
            cls.cameras[yaw] = tailor.Camera(yaw, view.center, view.scale, view.size)
            depth, body = view.depth(*cloth)[0], view.depth(*solid)[0]
            cls.pictures[yaw] = {"alone": np.isfinite(depth), "seen": depth > body, "depth": depth}
        cls.sheet = tailor.tailor(cls.dummy, cls.cameras, cls.pictures, waist=.9)
        cls.solid = solid

    def test_hidden_view_is_skipped_and_an_empty_set_stops_early(self):
        hidden = dict(seen=np.zeros_like(self.pictures[0]["seen"]))
        with self.assertRaisesRegex(ValueError, "No view shows"):
            tailor.tailor(self.dummy, {0: self.cameras[0]}, {0: hidden}, waist=.9)
        with self.assertWarnsRegex(UserWarning, "17.*no visible"):
            fitted = tailor.tailor(self.dummy, self.cameras | {17: self.cameras[0]},
                                   self.pictures | {17: hidden}, waist=.9)
        np.testing.assert_array_equal(fitted[0], self.sheet[0])

    def test_miniature_perspective_uses_the_same_near_plane_ratio(self):
        cam = tailor.Camera(0, [0, 0, 0], 300, 512, distance=2)
        points = np.array([[.2, 0, 0], [.1, 0, 2.1]])
        xy, z = cam.pixels(points)
        for unit in (100, .01):
            other, depth = cam.resized(unit).pixels(points / unit)
            np.testing.assert_allclose(other, xy)
            np.testing.assert_allclose(depth * unit, z)

    def test_faces_point_outwards(self):
        points, quads = self.dummy
        self.assertGreater((tailor.normals(points, quads) * points * [1, 0, 1]).sum(1)[len(points) // 2], 0)

    def test_the_garment_reaches_its_outline_and_ends(self):
        points = self.sheet[0]
        self.assertAlmostEqual(points[:, 1].min(), .5, delta=.012)
        self.assertAlmostEqual(points[:, 1].max(), 1.2, delta=.012)
        self.assertAlmostEqual(np.hypot(points[:, 0], points[:, 2]).mean(), .20, delta=.006)

    def test_two_openings_and_no_hole(self):
        found = score.compare_openings(self.sheet[:2], self.truth)
        self.assertEqual((found["missing_openings"], found["unwanted_holes"]), (0, 0))

    def test_it_is_a_closed_four_sided_mesh_with_thickness(self):
        points, quads = self.sheet[2]
        tris = tailor.triangles(quads)
        shape = score.shape(points, tris)
        self.assertEqual((shape["pieces"], shape["open_rims"], shape["crossed_edges"]), (1, 0, 0))
        self.assertGreater(score.topology(points, quads)["through_loops"], .99)
        size = tailor.figure_size(*self.dummy) / tailor.NORMAL       # the thickness follows the figure
        self.assertAlmostEqual(score.thickness(points, tris)[1], 3 * size, delta=.4)

    def test_it_stays_clear_of_the_dummy(self):
        self.assertGreater(tailor.Room(*self.dummy)(self.sheet[0]).min(), tailor.GAP)

    def test_a_cuff_line_loses_its_ripples_and_gets_even_steps(self):
        angle = np.linspace(0, 2 * np.pi, 30, endpoint=False)
        ring = np.stack([.06 * np.cos(angle), 0 * angle, .06 * np.sin(angle)], 1)
        rough = ring + np.random.default_rng(0).normal(0, .004, ring.shape)
        line = tailor.smooth_line(rough)
        steps = np.linalg.norm(np.roll(line, -1, 0) - line, axis=1)
        self.assertAlmostEqual(steps.sum(), 2 * np.pi * .06, delta=.03)
        self.assertLess(steps.std() / steps.mean(), .05)
        self.assertLess(np.linalg.norm(line - ring, axis=1).max(), .012)

    def test_a_long_rim_keeps_its_corners(self):
        corner = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
        rim = np.concatenate([corner[i] + (corner[(i + 1) % 4] - corner[i]) * np.linspace(0, 1, 40, endpoint=False)[:, None] for i in range(4)])
        line = tailor.smooth_line(np.roll(rim, 7, 0))
        for point in corner:
            self.assertLess(np.linalg.norm(line - point, axis=1).min(), .012)

    def test_an_arm_in_front_hides_cloth_and_does_not_end_it(self):
        """A bar before the garment covers a strip of it in the front picture; no `alone` picture is given."""
        pictures = {yaw: {"seen": p["seen"].copy()} for yaw, p in self.pictures.items()}
        dummy, cam = self.dummy, self.cameras[0]
        bar = barrel(.03, .3, .8, 12, caps=True)
        points = np.concatenate([dummy[0], bar[0] + [0, 0, .3]])
        quads = np.concatenate([dummy[1], bar[1] + len(dummy[0])])
        for yaw, view in self.cameras.items():
            front = tailor.nearest(view, points, quads)
            pictures[yaw]["seen"] &= ~(front > np.where(np.isfinite(self.pictures[yaw]["depth"]), self.pictures[yaw]["depth"], 9))
        self.assertLess(pictures[0]["seen"].sum(), self.pictures[0]["seen"].sum())
        sheet, faces, _ = tailor.tailor((points, quads), self.cameras, pictures, waist=.9, fine=False)
        found = score.compare_openings((sheet, faces), self.truth)
        self.assertEqual((found["missing_openings"], found["unwanted_holes"]), (0, 0))
        self.assertAlmostEqual(sheet[:, 1].min(), .5, delta=.02)

    def test_hollows_are_spanned_in_a_straight_line(self):
        wide = np.array([[.2, .2], [.1, .25], [.1, .2], [.3, .2]])
        np.testing.assert_allclose(tailor.straight_down(wide)[:, 0], [.2, .2333, .2667, .3], atol=1e-3)
        np.testing.assert_allclose(tailor.straight_down(wide)[:, 1], [.2, .25, .225, .2], atol=1e-3)

    def test_a_hidden_waist_hangs_straight(self):
        points, quads = self.truth
        narrow = points.copy()
        narrow[:, [0, 2]] *= (1 - .3 * np.exp(-((points[:, 1] - .85) / .08) ** 2))[:, None]
        cloth = tailor.Cloth(narrow, quads)
        cloth.span(1.15, tailor.Room(*self.dummy))
        self.assertGreater(np.hypot(*cloth.p[:, [0, 2]].T).min(), .185)

    def test_only_small_patches_inside_the_cloth_are_kept(self):
        points, quads = self.truth
        keep = np.ones(len(quads), bool)
        keep[32 * 20 + 3] = False                                        # inside
        keep[:3] = False                                                  # at the hem
        keep[(np.arange(8, 36)[:, None] * 32 + np.arange(10, 14)).ravel()] = False      # a long slit
        kept = tailor.whole(points, quads, keep)
        self.assertTrue(kept[32 * 20 + 3])
        self.assertFalse(kept[:3].any())
        self.assertEqual((~kept).sum(), 3 + 28 * 4)

    def test_an_open_front_goes_on_between_the_legs(self):
        seen, dummy = np.zeros((200, 100), bool), np.zeros((200, 100), bool)
        seen[20:180, 20:80] = True
        dummy[0:100, 30:70] = True
        dummy[100:200, 30:40] = dummy[100:200, 60:70] = True
        seen[20:100, 45:55] = False                                       # below, the inner side of the back shows
        gap = tailor.opened(seen, dummy, 200)
        self.assertTrue(gap[110:180, 46:54].all())
        self.assertFalse(gap[:, :43].any() | gap[:, 57:].any() | gap[180:].any())
        seen[20:100, 45:55] = True
        self.assertFalse(tailor.opened(seen, dummy, 200).any())

    def test_a_far_camera_draws_without_perspective(self):
        points = self.dummy[0][::7]
        flat = tailor.Camera(45, [0, .8, 0], 200, 360)
        far = tailor.Camera(45, [0, .8, 0], 200, 360, distance=5000)
        np.testing.assert_allclose(flat.pixels(points)[0], far.pixels(points)[0], atol=.05)
        np.testing.assert_allclose(flat.pixels(points)[1], far.pixels(points)[1], atol=1e-3)

    def test_a_near_camera_looks_down(self):
        camera = tailor.Camera(0, [0, .8, 0], 200, 360, distance=4, height=.6, tilt=float(np.degrees(np.arctan(.15))))
        (front, back), (near, far) = camera.pixels(np.array([[.1, 0, .3], [.1, 0, -.3]]))
        self.assertGreater(front[1], back[1] + 5)                       # the far foot stands higher in the picture
        self.assertGreater(front[0], back[0])                           # and closer to the middle
        self.assertGreater(near, far)
        np.testing.assert_allclose(camera.pixels(np.array([[0, .8, 0]]))[0][0], [180, 180], atol=1e-6)
        self.assertAlmostEqual(camera.level(camera.pixels(np.array([[0, .2, 0]]))[0][0, 1]), .2, places=3)
        self.assertGreater(camera.facing(np.array([[0, .8, .2]]), np.array([[0, 0, 1.]]))[0], .95)

    def test_a_garment_is_built_from_pictures_with_perspective(self):
        more = {"distance": 3, "height": .4, "tilt": float(np.degrees(np.arctan(.4 / 3)))}
        cameras = {y: tailor.Camera(y, c.center, c.scale, c.size, **more) for y, c in self.cameras.items()}
        pictures = {}
        for y, c in cameras.items():
            cloth, body = tailor.nearest(c, *self.truth), tailor.nearest(c, *self.dummy)
            pictures[y] = {"seen": (cloth > body) & (cloth > -100)}
        points = tailor.tailor(self.dummy, cameras, pictures, waist=.9)[0]
        middle = points[(points[:, 1] > .6) & (points[:, 1] < 1.1)]
        self.assertAlmostEqual(np.hypot(middle[:, 0], middle[:, 2]).mean(), .20, delta=.012)
        self.assertAlmostEqual(points[:, 1].min(), .5, delta=.03)
        self.assertAlmostEqual(points[:, 1].max(), 1.2, delta=.03)

    def test_the_body_does_not_press_through(self):
        points, quads = self.truth
        angle = np.arctan2(points[:, 2], points[:, 0])
        bumps = .04 * np.exp(-((points[:, 1] - .95) / .04) ** 2) * (np.exp(-((angle - 1.2) / .15) ** 2) + np.exp(-((angle - 1.95) / .15) ** 2))
        body = points.copy()
        body[:, [0, 2]] *= (.8 + bumps / .2)[:, None]
        cloth = tailor.Cloth(body, quads)
        cloth.span(1.2, tailor.Room(*self.dummy))
        wide = np.hypot(*cloth.p[:, [0, 2]].T)
        row = np.abs(cloth.p[:, 1] - .95) < .01
        turn = np.arctan2(cloth.p[row, 2], cloth.p[row, 0])
        front = wide[row][(turn > 1.15) & (turn < 2)]
        self.assertLess(np.ptp(front), .012)                              # 40 mm bumps, spanned across
        self.assertGreater(front.min(), .18)

    def test_no_small_shape_of_the_body_shows_on_the_chest(self):
        points, quads = barrel(.17, .5, 1.5, 100, 96)
        front = points[:, 2] > 0
        plain = points.copy()
        for x in (-.07, .07):       # two pointed bumps, 12 mm high and two fingers wide
            points[:, 2] += front * .012 * np.exp(-np.hypot(points[:, 0] - x, points[:, 1] - 1.1) / .015)
        room = tailor.Room(*barrel(.15, 0, 1.8, 60, 64, caps=True))
        cloth = tailor.Cloth(points.copy(), quads)
        cloth.taut(room, .009, 1.35, .7)

        def rough(p):
            chest = front & (np.abs(p[:, 0]) < .1) & (np.abs(p[:, 1] - 1.1) < .08)
            return np.abs((cloth.lap @ (p - plain))[chest]).max()
        self.assertLess(rough(cloth.p), .1 * rough(points))
        self.assertLess(np.abs(cloth.p - plain)[:, 2].max(), .012)          # taut, not blown up
        self.assertGreater(room(cloth.p).min(), .0085)
        still = (points[:, 1] > 1.4) | (points[:, 1] < .65) | (np.abs(points[:, 0]) > .165)
        self.assertLess(np.abs(cloth.p - points)[still].max(), 1e-4)

    def test_rims_take_drawn_corners(self):
        # A sheet with a step cut into its hem: its rounded corners go back to the drawn ones.
        x, y = np.meshgrid(np.linspace(-.2, .2, 41), np.linspace(.4, 1, 61))
        points = np.stack([x.ravel(), y.ravel(), np.full(x.size, .3)], 1)
        k = (np.arange(60)[:, None] * 41 + np.arange(40)).ravel()
        quads = np.stack([k, k + 1, k + 42, k + 41], 1)
        camera = tailor.Camera(0, [0, .7, 0], 400, 400)
        field = np.zeros((400, 400), bool)
        field[80:320, 120:280] = True                                     # x -0.2..0.2, y 0.4..1.0
        rounded = points.copy()
        for sx in (-1, 1):
            for level, sy in ((.4, 1), (1, -1)):
                near = np.maximum(np.abs(points[:, 0] - sx * .2), np.abs(points[:, 1] - level)) < .025
                rounded[near] += np.array([-sx * .012, sy * .012, 0])
        cloth = tailor.Cloth(rounded, quads)
        far = tailor.Room(*self.dummy)
        cloth.take_edges({0: camera}, {0: tailor.outline_distance(field, 400)}, {0: np.full((400, 400), -1e3)}, far)
        for corner in ([-.2, .4], [.2, .4], [-.2, 1], [.2, 1]):
            self.assertLess(np.linalg.norm(cloth.p[:, :2] - corner, axis=1).min(), .005)

    def test_an_angle_with_less_trust_counts_less(self):
        wrong = dict(self.pictures)
        grown = tailor.nd.binary_dilation(self.pictures[0]["alone"], iterations=8)
        wrong[0] = {**self.pictures[0], "alone": grown}
        width = []
        for trust in (1., .1):
            pictures = {y: {k: v for k, v in p.items() if k != "depth"} for y, p in wrong.items()}
            pictures[0]["trust"] = trust
            p = tailor.tailor(self.dummy, self.cameras, pictures, waist=.9)[0]
            width.append(np.ptp(p[np.abs(p[:, 1] - .8) < .05, 0]))
        self.assertLess(width[1], width[0] - .004)

    def test_a_small_figure_gets_the_same_garment(self):
        small = 1 / 3
        cameras = {y: tailor.Camera(y, c.center * small, c.scale / small, c.size) for y, c in self.cameras.items()}
        pictures = {y: {**p, "depth": p["depth"] * small} for y, p in self.pictures.items()}
        points, quads, (outer, _) = tailor.tailor((self.dummy[0] * small, self.dummy[1]), cameras, pictures, waist=.9 * small)
        np.testing.assert_allclose(points / small, self.sheet[0], atol=1e-6)
        np.testing.assert_allclose(outer / small, self.sheet[2][0], atol=1e-6)

    def test_a_large_head_does_not_change_the_garment(self):
        points, quads = self.dummy
        apart = points[:, 1] > 1.3
        large = points * np.where(apart, 1.44, 1)[:, None] ** [1, 0, 1]
        size = tailor.figure_size(points, quads, apart)
        self.assertAlmostEqual(size, tailor.figure_size(large, quads, apart), places=9)
        self.assertGreater(tailor.figure_size(large, quads), tailor.figure_size(points, quads) * 1.02)
        built = [tailor.tailor((p, quads), self.cameras, self.pictures, waist=.9, apart=apart)[0] for p in (points, large)]
        from scipy.spatial import cKDTree
        self.assertLess(np.percentile(cKDTree(built[0]).query(built[1])[0], 99), .004)

    def test_what_something_else_hides_is_no_end(self):
        pictures = {y: {"seen": p["seen"]} for y, p in self.pictures.items()}
        for y in (90, 270):                                             # a hand before the hem and the side
            hand = np.zeros_like(pictures[y]["seen"])
            rows, columns = np.where(pictures[y]["seen"])
            hand[rows.max() - 45:, :columns.min() + 45] = True
            pictures[y] = {"seen": pictures[y]["seen"] & ~hand, "unknown": hand}
        points, quads, _ = tailor.tailor(self.dummy, self.cameras, pictures, waist=.9)
        found = score.compare_openings((points, quads), self.truth)
        self.assertEqual((found["missing_openings"], found["unwanted_holes"]), (0, 0))
        low = points[points[:, 1] < .6]
        self.assertAlmostEqual(low[:, 1].min(), .5, delta=.02)
        self.assertGreater(np.hypot(low[:, 0], low[:, 2]).min(), .18)

    def test_tucked_cloth_lies_flat_and_ends_where_told(self):
        pictures = {}
        for y, p in self.pictures.items():
            rows = np.array([self.cameras[y].level(r) for r in range(360)])
            under = (rows < .8)[:, None]
            pictures[y] = {"seen": p["seen"] & ~under, "unknown": np.broadcast_to(under, p["seen"].shape)}
        points = tailor.tailor(self.dummy, self.cameras, pictures, waist=.9, tucked=([0, .8, 0], [0, -1, 0], .15))[0]
        wide = np.hypot(points[:, 0], points[:, 2])
        self.assertAlmostEqual(points[:, 1].min(), .65, delta=.02)
        self.assertLess(wide[points[:, 1] < .72].max(), .175)            # the body is .15 wide there
        self.assertGreater(wide[(points[:, 1] > .95) & (points[:, 1] < 1.1)].mean(), .19)

    def test_rings_of_tiny_faces_become_an_even_grid(self):
        count, angle = 16, np.linspace(0, 2 * np.pi, 16, endpoint=False)
        wide = [.3, .25, .2, .15, .1, .05, .04, .03, .02, .01]
        points = np.concatenate([[[w * np.cos(a), w * np.sin(a), 0] for a in angle] for w in wide])
        k, quads = np.arange(count), []
        for i in range(len(wide) - 1):
            quads.append(np.stack([i * count + k, i * count + (k + 1) % count, (i + 1) * count + (k + 1) % count, (i + 1) * count + k], 1))
        inside = (len(wide) - 1) * count
        quads.append(np.array([[inside + j, inside + j + 1, inside + 14 - j, inside + 15 - j] for j in range(7)]))
        p, q = tailor.without_rings(points, np.concatenate(quads))
        face = np.cross(p[q[:, 2]] - p[q[:, 0]], p[q[:, 3]] - p[q[:, 1]])[:, 2]
        self.assertGreater(face.min(), 0)                                # all still face the same way
        self.assertAlmostEqual(face.sum() / 2, 8 * np.sin(np.pi / 8) * .3 ** 2, places=6)      # and no hole is left
        self.assertEqual(len(tailor.rims(q)), 1)
        self.assertLess(len(q), 100)

    def test_trousers_have_two_legs(self):
        grid = np.stack(np.meshgrid(*[np.arange(a, b, .02) for a, b in ((-.3, .3), (-.05, 1.65), (-.25, .25))], indexing="ij"), -1)
        x, y, z = np.moveaxis(grid, -1, 0)
        trunk = np.maximum(np.hypot(x / 1.3, z) - .15, np.maximum(.75 - y, y - 1.6))
        legs = np.minimum(*[np.maximum(np.hypot(x - side, z) - .08, np.maximum(-y, y - .8)) for side in (-.12, .12)])
        solid = np.minimum(trunk, legs) < 0
        points, quads = blocks(solid, grid)
        cloth = np.minimum(np.maximum(np.hypot(x / 1.3, z) - .17, np.maximum(.75 - y, y - 1.)),
                           np.minimum(*[np.maximum(np.hypot(x - side, z) - .11, np.maximum(.2 - y, y - .8)) for side in (-.12, .12)]))
        shell = blocks(cloth < 0, grid)
        cameras = {yaw: tailor.Camera(yaw, [0, .8, 0], 200, 360) for yaw in score.ANGLES}
        pictures = {yaw: {"seen": tailor.nearest(c, *shell) > -100} for yaw, c in cameras.items()}
        joints = [([side, .8, 0], [side, .4, 0], [side, .05, 0]) for side in (.12, -.12)]
        p, q, _ = tailor.tailor((points, quads), cameras, pictures, waist=.9, legs=joints)
        self.assertEqual(len(tailor.rims(q)), 3)                         # a waist and two hems
        for side in (-1, 1):
            leg = p[(p[:, 0] * side > 0) & (p[:, 1] < .5)]
            self.assertAlmostEqual(leg[:, 1].min(), .2, delta=.03)
            self.assertAlmostEqual(np.ptp(leg[:, 0]), .22, delta=.05)
        faces = q[(p[q][:, :, 1] < .6).all(1)]                          # the drawn gap is narrow: they must not cross
        side = [p[np.unique(faces[tailor.parts(faces) == k]), 0] for k in np.unique(tailor.parts(faces))]
        self.assertEqual(len(side), 2)
        self.assertTrue(all((x > 0).all() or (x < 0).all() for x in side))
        size = np.linalg.norm(p[q] - np.roll(p[q], 1, 1), axis=2)
        self.assertLess(size.max(), .08)                                # no long faces between the legs

    def test_wide_strips_of_faces_are_divided(self):
        points, quads = barrel(.3, 0, .1, 4, 12)
        p, q, extra = tailor.split_long(points, quads, points[:, 1], most=.09)
        self.assertLess(np.linalg.norm(p[q] - np.roll(p[q], 1, 1), axis=2).max(), .0901)
        self.assertEqual(len(tailor.rims(q)), 2)
        self.assertTrue(np.allclose(extra, p[:, 1]))
        self.assertTrue((np.diff(np.sort(q, 1), axis=1) > 0).all())     # four different corners everywhere

    def test_a_hole_is_counted(self):
        points, quads = self.truth
        torn = np.delete(quads, 32 * 20 + 3, 0)
        self.assertEqual(score.compare_openings((points, torn), self.truth)["unwanted_holes"], 1)


if __name__ == "__main__":
    unittest.main()
