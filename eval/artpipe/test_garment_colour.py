import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
import garment_colour as gc
import garment_layout as gl
import garment_lines
import garment_steps
from capabilities.retexture import raster
from light_split import decode, encode

SIZE, SCALE = (300, 420), 500
RED, BLUE = np.array([.45, .10, .07]), np.array([.08, .14, .35])


class Camera:
    """Without perspective, level."""

    def __init__(self, yaw):
        a = np.radians(yaw); self.rot = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); self.scale = SCALE

    def pixels(self, points):
        q = points @ self.rot.T; return q[:, :2] * [SCALE, -SCALE] + np.array(SIZE) / 2, q[:, 2]

    def facing(self, points, ways):
        return ways @ self.rot[2]


def tube(round_=48, high=40, radius=.15, height=.6):
    a = np.linspace(0, 2 * np.pi, round_, endpoint=False); y = np.linspace(-height / 2, height / 2, high + 1)
    p = np.stack([np.tile(np.sin(a), high + 1) * radius, np.repeat(y, round_), np.tile(np.cos(a), high + 1) * radius], 1)
    i, j = np.meshgrid(np.arange(round_), np.arange(high)); i, j = i.ravel(), j.ravel(); at = lambda i, j: j * round_ + i % round_
    q = np.stack([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], 1); u = np.stack([i, i + 1, i + 1, i], 1) / round_; v = np.stack([j, j, j + 1, j + 1], 1) / high
    return p, q, np.stack([u, v], -1) * [.96, .96] + .02


def paint(p):
    """Red cloth with a blue band low down."""
    return np.where((p[:, 1:2] < -.1) & (p[:, 1:2] > -.2), BLUE, RED)


def ripple(p, n):
    """Normals of upright folds on the tube."""
    a = np.arctan2(p[:, 0], p[:, 2]); side = np.stack([np.cos(a), 0 * a, -np.sin(a)], 1); m = n + .35 * np.sin(12 * a)[:, None] * side; return m / np.linalg.norm(m, axis=1, keepdims=True)


def photograph(yaw, p, q, extra=None, bend=lambda p, n: n, side=1):
    cam, t = Camera(yaw), gc.triangles(q); n = gc.smooth_ways(p, t, .02)[0]; parts = [(p, t)] + ([extra] if extra else []); own = len(t)
    all_p = np.concatenate([v[0] for v in parts]); all_t = np.concatenate([parts[0][1]] + ([extra[1] + len(p)] if extra else [])); xy, z = cam.pixels(all_p)
    face, b, _, _ = raster.fill(xy[all_t], SIZE, -z[all_t]); rgb = np.full((SIZE[1], SIZE[0], 3), 0.); on = (face >= 0) & (face < own); rgb[face >= own] = [0, 1, 0]
    at, way = [(v[t[face[on]]] * b[on][..., None]).sum(1) for v in (p, n)]; way = bend(at, way); lit = np.maximum(way @ cam.rot.T @ np.array([-.45 * side, .3, .84]), 0) * .7 + .3
    rgb[on] = paint(at) * lit[:, None]; return dict(yaw=yaw, camera=cam, rgb=np.uint8(encode(np.clip(rgb, 0, 1)) * 255), mask=on)


def draw(view):
    """The same picture with flat colours, one hard shadow step, an ink outline and an ink line down the middle of the front."""
    m, (h, w) = view["mask"], view["mask"].shape; y, x = np.mgrid[:h, :w]; inside = m & np.roll(m, 40, 1); down = y - h / 2; band = (down > 50) & (down < 100); rgb = np.where(band[..., None], BLUE, RED) * np.where(inside[..., None], 1, [.55, .5, .6])
    line = (m & ~ndimage.binary_erosion(m, iterations=2)) | (ndimage.binary_dilation(m, iterations=2) & ~m); line |= m & (abs(x - w / 2) < 1.5) if view["yaw"] == 0 else False; rgb[~m] = .5; rgb[line] = .004; return view | {"rgb": np.uint8(encode(rgb) * 255)}


class BakeInputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p, q, uv = tube(28, 20)
        cls.tx = gc.Texels(p, q, uv, np.zeros(len(q), int), (192, 144))
        cls.scene = [(p, gc.triangles(q))]
        cls.front = photograph(0, p, q)
        cls.other = photograph(15, p, q)

    def test_added_paint_cannot_turn_original_into_a_shadow(self):
        def solid(v, colour):
            return v | dict(rgb=np.where(v["mask"][..., None], np.uint8(colour), np.uint8(0)))
        front = solid(self.front, [42, 52, 82])
        late = solid(self.other, [228, 204, 181]) | dict(added=self.other["mask"])
        out = gc.bake(self.tx, [front, late], self.scene)
        self.assertEqual([g["colour"] for g in out["steps"]["base"]], [[42, 52, 82]])
        real = out["source"] == 0
        self.assertTrue(real.any())
        np.testing.assert_array_equal(np.median(out["colour"][real], axis=0), [42, 52, 82])
        self.assertTrue((out["source"] == 1).any())

    def test_drawn_cloth_can_beat_a_shadow_only_in_an_observed_paint(self):
        # The side view fills in the shirt under the arm. Only the front
        # establishes the paint, away from where the arm casts its shadow.
        n = len(self.tx.p)
        shadow = self.tx.p[:, 1] > .1
        face = np.full((2, n), .7, np.float32)
        face[1] *= gc.ADDED
        late = np.zeros_like(face, bool)
        late[1] = True
        gain = np.ones_like(face)
        gain[0, shadow] = 1.5
        rgb = np.full((2, n, 3), .65, np.float32)
        rgb[0] += self.tx.p[:, 1, None] * .03
        rgb[0, shadow] = .12
        for paint, winner in [([.65]*3, 1), ([.3, .65, .7], 0)]:
            rgb[1] = paint
            score = face * gc.paints_shown(self.tx, np.log(rgb), face, late, gain, .005)
            self.assertEqual(np.median(score[:, shadow], axis=1).argmax(), winner)
            self.assertTrue((score[0, self.tx.p[:, 1] < 0] > score[1, self.tx.p[:, 1] < 0]).all())

    def test_added_cloth_cannot_set_the_light_reference(self):
        from unittest.mock import patch
        late = self.other | dict(added=self.other["mask"])
        with patch.object(gc, "unlit", wraps=gc.unlit) as unlit:
            gc.bake(self.tx, [self.front, late], self.scene, light="smooth", folds=False)
        measured = unlit.call_args.args[2]
        self.assertTrue(measured[0].any())
        self.assertFalse(measured[1].any())

    def test_smooth_added_only_has_no_paint_groups(self):
        from unittest.mock import patch
        v = self.front | dict(added=self.front["mask"])
        with patch.object(gc.garment_folds, "paint_groups", side_effect=AssertionError("guessed paint")):
            out = gc.bake(self.tx, [v], self.scene, light="smooth")
        self.assertGreater(out["seen_share"], .25)


    def test_claim_wins_below_one_percent_of_a_piece(self):
        p, q, _ = tube(28, 20)
        v = photograph(30, p, q)
        y, x = np.indices(v["mask"].shape)
        v.update(mask=v["mask"] & (abs(x-150) < 10) & (abs(y-210) < 10),
                 rgb=np.full_like(v["rgb"], [220, 12, 15]))
        clear = gc.seen(self.tx, v, self.scene)[2]
        self.assertTrue(0 < clear.mean() < .01)
        out = gc.bake(self.tx, [self.front, v], self.scene, light=False,
                      claims=[dict(view=30, box=[140, 200, 160, 220])])
        self.assertTrue((out["source"][self.tx.on][clear] == 1).all())
        np.testing.assert_allclose(out["colour"][self.tx.on][clear].mean(0), [220, 12, 15], atol=1)


    def test_alignment_accepts_different_view_sizes(self):
        other = self.other
        pad = other | dict(mask=np.pad(other["mask"], ((0, 5), (0, 0))),
                           rgb=np.pad(other["rgb"], ((0, 5), (0, 0), (0, 0))))
        out = gc.bake(self.tx, [self.front, pad], self.scene, light=False)
        self.assertEqual(set(np.unique(out["source"])), {0, 1, 255})
        self.assertEqual(pad["mask"].shape, (425, 300))

    def test_local_facing_beats_the_piece_name_and_camera_label(self):
        def sources(names, yaws):
            views = [dict(view, yaw=yaw) for view, yaw in zip((self.front, self.other), yaws)]
            return gc.bake(self.tx, views, self.scene, names=names, light=False,
                           lines=False, folds=False, meet=False)["source"]

        plain = sources(None, [0, 15])
        for names, yaws in ((["front"], [0, 15]), (["back"], [165, 180]), (None, [345, 0])):
            np.testing.assert_array_equal(sources(names, yaws), plain)
        # Both pictures cover the overlap. Each sees one side more squarely.
        face = np.stack([view["camera"].facing(self.tx.p, self.tx.even) for view in (self.front, self.other)])
        overlap = (face.min(0) > .6) & (abs(face[0] - face[1]) > .08)
        for k in range(2):
            region = overlap & (face.argmax(0) == k)
            self.assertGreater((plain[self.tx.on][region] == k).mean(), .9)

    def test_alignment_uses_the_same_neighbours_in_either_order(self):
        rng = np.random.default_rng(12)
        texture = rng.random((72, 72, 3), dtype=np.float32)
        pictures = np.stack([np.roll(texture, step, axis=0) for step in (1, -2, 3)])
        xy = np.indices((72, 72)).reshape(2, -1).T + .5
        spots = np.stack([xy] * 3)
        weights = np.ones(spots.shape[:2], np.float32)
        def align(images):
            return gc.garment_meet.meet(images, spots, weights, weights * 0, rounds=((2,), (2,)))

        result = align(pictures)
        self.assertGreater(np.max(abs(result)), .01)
        np.testing.assert_allclose(result, align(pictures[::-1])[::-1], atol=1e-4)

    def test_seam_only_loses_the_excess_from_lighting(self):
        tx = self.tx
        used = np.ones(len(tx.p), bool)
        edge = (tx.on & ~ndimage.binary_erosion(tx.on))[tx.on]
        gain = edge * np.log(1.8)
        plain = np.full(len(gain), np.log(.4))

        def excess(paint, correction):
            return gc.seam_lift(tx, paint, correction, used, gc.SPREAD * tx.width)

        self.assertGreater(np.median(excess(plain + gain, gain)[edge]), .75 * np.log(1.8))
        # A light stripe in the reference survives. A well-compensated
        # shadow stays as bright as its neighbours.
        np.testing.assert_allclose(excess(plain + gain, gain * 0), 0)
        np.testing.assert_allclose(excess(plain, gain), 0, atol=1e-5)
        np.testing.assert_allclose(excess(plain + .04 * edge, gain), 0)
        np.testing.assert_allclose(excess(plain + gain, np.ones_like(gain)), 0, atol=1e-5)
        lifted = plain + 2 * gain
        self.assertTrue(np.all(lifted - excess(lifted, gain) >= plain + gain - 1e-6))

    def test_palette_work_space_is_bounded(self):
        import tracemalloc
        y, x = np.indices((256, 256))
        k = (y*6//256)*8 + x*8//256
        rgb = np.uint8(np.stack([35+50*(k%4), 35+50*(k//4%4), 35+50*(k//16)], -1))
        view = dict(rgb=rgb, mask=np.ones_like(k, bool))
        tracemalloc.start()
        try:
            out, report = garment_steps.flatten([view], np.zeros((1, 8192, 2)), np.zeros((1, 8192), bool))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertEqual(len(report["base"]), 48)
        self.assertLess(peak, 20 * 1024**2)


class Colour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.q, cls.uv = tube(); cls.texels = gc.Texels(cls.p, cls.q, cls.uv, np.zeros(len(cls.q), int), (384, 256)); cls.scene = [(cls.p, gc.triangles(cls.q))]
        cls.views = [photograph(y, cls.p, cls.q) for y in range(0, 360, 45)]

    def error(self, out):
        got = decode(out["colour"][self.texels.on] / 255.); want = paint(self.texels.p); keep = ~out["unseen"][self.texels.on] & (np.abs(np.abs(self.texels.p[:, 1] + .15) - .05) > .02)
        got, want = got[keep], want[keep]; got = got / np.median(got.sum(1) / want.sum(1)); return np.abs(encode(np.clip(got, 0, 1)) - encode(want)).max(1)

    def test_light_is_taken_out_and_paint_stays(self):
        raw, clean = (gc.bake(self.texels, self.views, self.scene, light=v) for v in (False, True))
        self.assertLess(np.percentile(self.error(clean), 95), .04); self.assertLess(self.error(clean).mean(), .5 * self.error(raw).mean()); self.assertGreater(clean["seen_share"], .95)

    def test_what_a_nearer_part_hides_comes_from_other_angles_or_is_marked(self):
        plate = np.array([[-.03, -.32, .2], [.03, -.32, .2], [.03, .32, .2], [-.03, .32, .2]]), np.array([[0, 1, 2], [0, 2, 3]]); scene = [*self.scene, plate]
        out = gc.bake(self.texels, [photograph(0, self.p, self.q, plate)], scene, light=False); on = self.texels.on; behind = on.copy(); behind[on] = (np.abs(self.texels.p[:, 0]) < .025) & (self.texels.p[:, 2] > 0)
        self.assertTrue(out["unseen"][behind].all()); green = out["colour"].astype(int); self.assertFalse((green[..., 1] > green[..., 0].clip(green[..., 2]) + 20).any())
        full = gc.bake(self.texels, [photograph(y, self.p, self.q, plate) for y in range(0, 360, 45)], scene, light=False); self.assertLess(full["unseen"][behind].mean(), .05); self.assertLess(np.percentile(self.error(full), 99), .3)

    def test_one_picture_is_enough_and_guessed_places_count_as_unseen(self):
        view = self.views[0]; out = gc.bake(self.texels, [view], self.scene); self.assertLess(self.error(out).mean(), .05); self.assertLess(out["seen_share"], .5)
        guess = np.zeros(view["mask"].shape, bool); guess[150:200] = True; held = gc.bake(self.texels, [view | {"unknown": guess}], self.scene, light=False); y = self.texels.on.copy(); y[y] = np.abs(view["camera"].pixels(self.texels.p)[0][:, 1] - 175) < 22
        self.assertTrue(held["unseen"][y].all())

    def test_pictures_that_slipped_are_brought_into_line(self):
        rng = np.random.default_rng(1); u = np.kron(rng.random((8, 16)) > .5, np.ones((5, 3))) > 0; tex = lambda p: np.where(u[(np.clip((p[:, 1] + .3) / .6, 0, .999) * 40).astype(int), (np.arctan2(p[:, 0], p[:, 2]) / 2 / np.pi % 1 * 48).astype(int)][:, None], BLUE, RED)
        old = globals()["paint"]; globals()["paint"] = tex
        try: views = [photograph(y, self.p, self.q) for y in range(0, 360, 45)]
        finally: globals()["paint"] = old
        for v, by in zip(views, (0, 8, -6, 4, -8, 6, -4, 6)): v["rgb"], v["mask"] = np.roll(v["rgb"], by, 0), np.roll(v["mask"], by, 0)
        want = encode(tex(self.texels.p)); middle = np.abs(self.texels.p[:, 1]) < .26
        wrong = [(np.abs(gc.bake(self.texels, views, self.scene, meet=m)["colour"][self.texels.on] / 255. - want).max(1) > .12)[middle].mean() for m in (False, True)]; self.assertLess(wrong[1], .7 * wrong[0])

    def test_folds_the_mesh_lacks_go_into_the_normal_map_and_out_of_the_colour(self):
        views = [photograph(y, self.p, self.q, bend=ripple) for y in range(0, 360, 45)]; out = gc.bake(self.texels, views, self.scene); flat = gc.bake(self.texels, views, self.scene, folds=False); want = ripple(self.texels.p, self.texels.n); middle = np.abs(self.texels.p[:, 1]) < .25
        off = lambda n: np.degrees(np.arccos(np.clip((n * want).sum(1), -1, 1)))[middle].mean(); self.assertLess(off(out["ways"]), .7 * off(self.texels.n)); self.assertLess(self.error(out).mean(), self.error(flat).mean())
        on = self.texels.on; self.assertEqual(out["normal"].shape, out["colour"].shape); self.assertGreater(out["normal"][on][:, 2].min(), 127); self.assertTrue(out["folds"]["used"]); self.assertGreater(out["folds"]["seen_twice"], .5)
        plain = gc.bake(self.texels, self.views, self.scene); self.assertTrue(plain["ways"] is None or np.degrees(np.arccos(np.clip((plain["ways"] * self.texels.n).sum(1), -1, 1)))[middle].mean() < 2)

    def test_a_soft_print_is_not_taken_for_folds(self):
        soft = lambda p: RED * np.exp(.15 * np.sin(12 * np.arctan2(p[:, 0], p[:, 2])))[:, None]; old = globals()["paint"]; globals()["paint"] = soft
        try: views = [photograph(y, self.p, self.q) for y in range(0, 360, 45)]
        finally: globals()["paint"] = old
        out = gc.bake(self.texels, views, self.scene); middle = np.abs(self.texels.p[:, 1]) < .25; self.assertTrue(out["ways"] is None or np.degrees(np.arccos(np.clip((out["ways"] * self.texels.n).sum(1), -1, 1)))[middle].mean() < 3)
        got = np.log(decode(out["colour"][self.texels.on] / 255.))[middle, 0]; self.assertGreater(np.corrcoef(got, np.log(soft(self.texels.p))[middle, 0])[0, 1], .8)

    def test_a_mirrored_picture_has_its_light_from_the_other_side(self):
        views = [photograph(y, self.p, self.q, side=-1 if y in (45, 90, 225) else 1) for y in range(0, 360, 45)]; told = [v | {"mirrored": v["yaw"] in (45, 90, 225)} for v in views]
        blind, right = (self.error(gc.bake(self.texels, v, self.scene, meet=False, folds=False)).mean() for v in (views, told)); self.assertLess(right, .6 * blind)
        half = np.zeros((SIZE[1], SIZE[0]), bool); half[:SIZE[1] // 2] = True; mixed = [v | {"rgb": np.where(half[..., None], m["rgb"], v["rgb"]), "mirrored": half if v["yaw"] in (45, 90, 225) else None} for v, m in zip(self.views, views)]        # only the upper half was mirrored
        self.assertLess(self.error(gc.bake(self.texels, mixed, self.scene, meet=False, folds=False)).mean(), .6 * blind)

    def test_cloth_drawn_in_later_paints_only_what_nothing_else_shows(self):
        wrong = self.views[0] | {"rgb": np.where(self.views[0]["mask"][..., None], np.uint8([20, 200, 20]), self.views[0]["rgb"]), "added": np.ones_like(self.views[0]["mask"])}
        out = gc.bake(self.texels, [wrong, *self.views[1:]], self.scene, light=False, meet=False); self.assertLess((out["source"][self.texels.on] == 0).mean(), .02); self.assertGreater(out["seen_share"], .95)
        only = gc.bake(self.texels, [wrong], self.scene, light=False); self.assertGreater(only["seen_share"], .25)
        cloud = np.exp(.4 * np.sin(np.arange(SIZE[1]) / 12))[:, None, None]; full = np.ones((SIZE[1], SIZE[0]), bool); late = [v | {"rgb": np.uint8(encode(np.clip(decode(v["rgb"] / 255.) * cloud, 0, 1)) * 255), "added": full} for v in self.views]; high = self.texels.p[:, 1] > -.05
        rough, even = (np.log(decode(gc.bake(self.texels, v, self.scene, meet=False)["colour"][self.texels.on] / 255.))[high & (self.texels.p[:, 1] < .25), 0].std() for v in ([v | {"added": None} for v in late], late)); self.assertLess(even, .4 * rough)

    def test_a_shadow_one_angle_shows_is_not_painted(self):
        views = [dict(v) for v in self.views]; spot = views[0]["camera"].pixels(np.array([[0, .1, .15]]))[0][0]; h, w = views[0]["mask"].shape; y, x = np.mgrid[:h, :w]; dark = np.hypot(x - spot[0], y - spot[1]) < 22; views[0]["rgb"] = np.where(dark[..., None], np.uint8(views[0]["rgb"] * .55), views[0]["rgb"])
        with_, without = (gc.bake(self.texels, v, self.scene, folds=False, meet=False) for v in (views, self.views)); near = np.linalg.norm(self.texels.p - [0, .1, .15], axis=1) < .025; lum = lambda o: np.median(decode(o["colour"][self.texels.on] / 255.)[near].sum(1)); self.assertGreater(lum(with_) / lum(without), .7)

    def test_taking_the_light_out_never_lifts_cloth_above_its_paint(self):
        n = len(self.texels.p); paint_ = np.tile(RED, (n, 1)).astype(np.float32); dim = self.texels.p[:, 0] > .05; gain = np.where(dim, 1.6, 1.); got = gc.not_above(self.texels, np.where(dim[:, None], paint_ * 1.4, paint_).astype(np.float32), np.ones(n, bool), gain, .01); inner = self.texels.p[:, 0] > .09
        self.assertLess(np.abs(got[inner] / paint_[inner] - 1).max(), .1); self.assertLess(np.abs(got[~dim] / paint_[~dim] - 1).max(), .2)

    def test_a_sewn_part_takes_its_paint_only_from_its_own_mask(self):
        label = (np.arange(len(self.q)) // 48 >= 30).astype(int); tx = gc.Texels(self.p, self.q, self.uv, label, (384, 256)); views = []
        for v in self.views:
            h, w = v["mask"].shape; at = v["camera"].pixels(np.array([[0, .15, 0]]))[0][0]; high = (np.arange(h) < at[1])[:, None] & v["mask"]; rgb = v["rgb"].copy(); rgb[high] = rgb[high][:, ::-1]; views.append(v | dict(rgb=rgb, parts={"collar": high}))
        out = gc.bake(tx, views, self.scene, names=["front", "collar"], folds=False, meet=False); c = decode(out["colour"][tx.on] / 255.); seen = ~out["unseen"][tx.on]; collar = tx.piece == 1; self.assertGreater(seen[collar].mean(), .5); self.assertTrue((c[collar & seen][:, 2] > c[collar & seen][:, 0]).mean() > .99); plain = ~collar & seen & (tx.p[:, 1] > 0); self.assertTrue((c[plain][:, 0] > c[plain][:, 2]).mean() > .99)

    def test_a_piece_seen_nowhere_does_not_stop_the_folds(self):
        label = (np.arange(len(self.q)) // 48 >= 36).astype(int); tx = gc.Texels(self.p, self.q, self.uv, label, (384, 256)); none = np.zeros(self.views[0]["mask"].shape, bool); out = gc.bake(tx, [v | dict(parts={"loop": none}) for v in self.views], self.scene, names=["front", "loop"], meet=False); self.assertTrue(out["unseen"][tx.on][tx.piece == 1].all())

    def test_a_named_angle_decides_inside_its_box(self):
        views = [dict(v) for v in self.views]; views[1] = views[1] | {"rgb": np.where(views[1]["mask"][..., None], np.uint8([250, 250, 20]), views[1]["rgb"])}; box = [100, 100, 200, 160]
        free, held = (gc.bake(self.texels, views, self.scene, light=False, claims=c) for c in (None, [{"view": 0, "box": box}])); xy, z = views[0]["camera"].pixels(self.texels.p)
        spot = self.texels.on.copy(); spot[spot] = (xy[:, 0] > 180) & (xy[:, 0] < 195) & (xy[:, 1] > 110) & (xy[:, 1] < 150) & (z > 0); self.assertTrue((held["source"][spot] == 0).all()); self.assertTrue((free["source"] == 1).any())

    def test_hard_shadow_steps_and_ink_lines_are_told_from_smooth_light_and_taken_out(self):
        views = [draw(v) for v in self.views]; out = gc.bake(self.texels, views, self.scene); self.assertEqual((out["look"]["light"], out["look"]["ink_lines"]), ("steps", True)); self.assertGreater(min(out["look"]["steps"], out["look"]["lines"]), .8)
        self.assertLess(np.percentile(self.error(out), 98), .04); self.assertIsNone(out["normal"]); self.assertTrue((out["lines"][out["colour"].sum(2) > 0] > 0).any())
        self.assertEqual([len(g["shadows"]) for g in out["steps"]["base"]], [1, 1]); smooth = gc.bake(self.texels, self.views, self.scene, meet=False, folds=False); self.assertEqual((smooth["look"]["light"], smooth["look"]["ink_lines"], smooth["lines"]), ("smooth", False, None))

    def test_a_trim_too_thin_for_a_flat_area_keeps_its_colour(self):
        red, shade, gold, pale = [107, 39, 44], [70, 24, 28], [215, 175, 80], [245, 215, 110]; views, spots = [], []
        for edge in (60, 90):
            rgb = np.full((120, 150, 3), red, np.uint8); rgb[:, edge:] = shade; rgb[:, edge] = np.mean([red, shade], 0); rgb[20:22, 10:140] = gold; rgb[22, 10:140] = pale; rgb[50:64, 20:40] = gold
            y, x = np.mgrid[2:118:2, 2:148:2]; views.append(dict(rgb=rgb, mask=np.ones((120, 150), bool))); spots.append(np.stack([x.ravel(), y.ravel()], 1))
        out, report = garment_steps.flatten(views, np.stack(spots), np.ones((2, len(spots[0])), bool)); got = out[0]["rgb"].astype(int)
        self.assertLess(np.abs(got[20:22, 12:138] - gold).max(), 8); self.assertLess(np.abs(got[22, 12:138] - pale).max(), 8); self.assertLess(np.abs(got[80:, 5:145] - red).max(), 8); self.assertEqual(report["base"][0]["shadows"], [shade])
    def test_unseen_cloth_of_a_flat_drawing_gets_one_of_its_paints(self):
        paints = np.float32([[.15, .02, .025], [.68, .43, .08]]); half = self.texels.p[:, 1] > np.median(self.texels.p[:, 1])
        want = paints[half.astype(int)]; used = np.random.default_rng(3).random(len(want)) > .4; got = np.where(used[:, None], want, 0).astype(np.float32); gc.carry_flat(self.texels, got, used, paints[0], paints)
        self.assertTrue(np.isclose(got[:, None], paints[None]).all(-1).any(1).all()); self.assertGreater(np.isclose(got, want).all(1).mean(), .9)
    def test_the_caller_can_say_how_it_was_drawn(self):
        # A camera-relative edge shadow can disappear just by picking a more
        # direct view. Put a shadow at the same cloth height in every camera.
        views = [draw(v) for v in self.views]
        for view in views:
            middle = abs(np.arange(SIZE[1]) - SIZE[1] / 2) < .06 * SCALE
            view["rgb"][view["mask"] & middle[:, None]] = np.uint8(encode(RED * [.55, .5, .6]) * 255)
        out = gc.bake(self.texels, views, self.scene, light="none", lines=False, meet=False)
        self.assertEqual((out["look"]["light"], out["look"]["ink_lines"], out["steps"]), ("none", False, None))
        self.assertGreater(self.error(out).mean(), .02)
        centre = abs(self.texels.p[:, 1]) < .04
        red = decode(out["colour"][self.texels.on][centre] / 255.)[:, 0]
        self.assertAlmostEqual(np.median(red), .55 * RED[0], delta=.01)
        with self.assertRaisesRegex(ValueError, "smooth, steps or none"): gc.bake(self.texels, self.views, self.scene, light="hard")

    def test_the_figures_file_names_details_and_mirrored_parts(self):
        with tempfile.TemporaryDirectory() as d:
            half = np.zeros((SIZE[1], SIZE[0]), np.uint8); half[:100] = 255; Image.fromarray(half).save(Path(d) / "half.png"); (Path(d) / "views.json").write_text(json.dumps(dict(mirrored={"45": True, "90": "half.png"}, detail_counts=[dict(garment="shirt", angle=0, box=[1, 2, 3, 4]), dict(garment="shirt", angle=0), dict(garment="coat", angle=0, box=[5, 6, 7, 8])])))
            claims, mirrored = gc.drawn_facts(d, "shirt", [0, 45, 90])
        self.assertEqual(claims, [dict(view=0, box=[1, 2, 3, 4])]); self.assertEqual((mirrored[0], mirrored[45], int(mirrored[90].sum())), (False, True, 100 * SIZE[0]))
        self.assertLess(gc.roughness("satin"), gc.roughness("wool"))
        with self.assertRaisesRegex(ValueError, "known are"): gc.roughness("glass")


class Lines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p, cls.q, cls.uv = tube(); cls.texels = gc.Texels(cls.p, cls.q, cls.uv, np.zeros(len(cls.q), int), (768, 512)); cls.scene = [(cls.p, gc.triangles(cls.q))]

    def carry(self, strokes, *, trim=None, cover=None):
        """Lines on the cloth; `strokes` {yaw: [(x offset, y from, y to, width)]} upright strokes, x from where the cloth between the two angles lies."""
        views, spots, faces, oks = [], [], [], []
        for yaw in (0, 45):
            v = photograph(yaw, self.p, self.q); xy, f, ok = gc.seen(self.texels, v, self.scene); h, w = v["mask"].shape; y, x = np.mgrid[:h, :w] + .5; at = v["camera"].pixels(np.array([[.0562, 0, .1391]]))[0][0]; ink = np.zeros((h, w), bool)
            for dx, a, b, wide in strokes.get(yaw, ()): ink |= (abs(x - at[0] - dx) < wide / 2) & (y > at[1] + a) & (y < at[1] + b)
            rgb = np.full((h, w, 3), 120, np.uint8)
            if trim: rgb[(x > at[0] + trim[0]) & (x < at[0] + trim[1])] = [230, 190, 60]
            mask = v["mask"].copy()
            if cover and yaw == 0: mask[(y > at[1] + cover[0]) & (y < at[1] + cover[1])] = False
            views.append(v | dict(rgb=rgb, mask=mask, ink=ink & mask)); spots.append(xy); faces.append(f); oks.append(ok & mask[np.clip(xy[:, 1].astype(int), 0, h - 1), np.clip(xy[:, 0].astype(int), 0, w - 1)])
        faces, oks = np.stack(faces).astype(np.float32), np.stack(oks); pixel = 1 / getattr(views[0]["camera"], "scale", 600); source = np.where(oks.any(0), np.where(oks, faces, 0).argmax(0), 255)
        marks, report = garment_lines.on_cloth(self.texels, views, [v["ink"] for v in views], np.stack(spots), faces, oks, oks, source, pixel); return self.texels.picture(marks.astype(np.float32)), report, pixel

    def test_a_traced_line_keeps_its_course_and_width(self):
        for wide in (2, 3, 4, 5):
            ink = np.zeros((80, 60), bool); ink[10:70, 20:20 + wide] = True; ink[40:42, 20:50] = True; lines = garment_lines.trace(ink, 5); long = max(lines, key=lambda v: len(v[0])); self.assertEqual(len(lines), 2); self.assertGreater(np.ptp(long[0][:, 1]), 50); self.assertAlmostEqual(long[1], wide, delta=.5)

    def test_a_line_two_angles_draw_apart_comes_once_and_as_wide_as_drawn(self):
        got, report, pixel = self.carry({0: [(0, -70, 70, 3)], 45: [(5, -70, 70, 3)]}); self.assertEqual((report["kept"], report["same"]), (1, 1)); rows = got[(got > 0).any(1)]; self.assertGreater(len(rows), 80); self.assertTrue((rows.max(1) == 255).all())
        self.assertTrue(all(np.count_nonzero(np.diff(np.r_[0, r > 0])) == 2 for r in rows)); self.assertAlmostEqual(np.median((rows > 0).sum(1)) / self.texels.density / pixel, 3, delta=1)

    def test_a_short_line_of_one_angle_is_a_crease_unless_it_is_long_or_round_a_trim(self):
        short = {0: [(0, -12, 12, 2)]}; self.assertEqual(self.carry(short)[1]["creases"], 1); self.assertFalse(self.carry(short)[0].any()); self.assertEqual(self.carry({0: [(0, -70, 70, 2)]})[1]["kept"], 1); self.assertEqual(self.carry(short, trim=(1, 12))[1]["kept"], 1)

    def test_a_line_along_the_border_of_what_covers_the_garment_is_none(self):
        views = {0: [(x, 21, 23, 14) for x in (-14, 6)]}; self.assertGreater(self.carry(views)[1]["drawn"], 0); self.assertEqual(self.carry(views, cover=(-30, 20))[1]["drawn"], 0)


class Layout(unittest.TestCase):
    def test_pieces_keep_apart_and_the_inside_is_small(self):
        x, y = np.meshgrid(np.arange(6), np.arange(9)); x, y = x.ravel(), y.ravel(); one = np.stack([np.stack([x, x + 1, x + 1, x], 1), np.stack([y, y, y + 1, y + 1], 1)], -1) * .05
        uv = np.concatenate([one, one, one * .5]); label = np.repeat([0, 1, 2], len(x)); size = (512, 512); density = gl.best_density(uv, label, 3, size); at = gl.lay(uv, label, 3, size, density); self.assertIsNotNone(at)
        out, inside = gl.corners(uv, label, at, size, density, 3); w = np.concatenate([out, inside]) * size; self.assertTrue((w >= 0).all() and (w <= 512).all())
        who = np.concatenate([label, label + 3]); taken = np.zeros(size, int)
        for k in range(6): u = w[who == k]; on = raster.fill(np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]]), size)[0] >= 0; self.assertFalse((taken[on] > 0).any()); taken[on] = 1
        self.assertAlmostEqual(np.ptp(w[who == 3][..., 0]) / np.ptp(w[who == 0][..., 0]), gl.INSIDE, 3); self.assertIsNone(gl.lay(uv, label, 3, size, density * 2))

    def test_sewn_parts_are_pieces_of_their_own_and_solids_get_no_inside(self):
        p, q, _ = tube(radius=.2, height=.5); band, bq, _ = tube(high=4, radius=.21, height=.05); band = band + [0, .2, 0]; cube = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * .01 + [0, 0, .21]; cq = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        joints = {k: np.array(v, float) for k, v in dict(upperarml=[.18, .2, 0], upperarmr=[-.18, .2, 0], lowerarml=[.4, .1, 0], lowerarmr=[-.4, .1, 0], handl=[.6, 0, 0], handr=[-.6, 0, 0], upperlegl=[.1, -.2, 0], upperlegr=[-.1, -.2, 0], lowerlegl=[.1, -.6, 0], lowerlegr=[-.1, -.6, 0], footl=[.1, -1, 0], footr=[-.1, -1, 0], neck=[0, .3, 0]).items()}
        P, Q, label, names, seams, ways, solid = gl.sewn_on(p, q, dict(collar=(band, bq), button=(cube, cq)), joints); self.assertEqual((len(P), len(Q)), (len(p) + len(band) + 8, len(q) + len(bq) + 6)); self.assertEqual(names[-3:], ["collar", "button", "button back"]); self.assertEqual(solid.sum(), 6); self.assertTrue((label[len(q):len(q) + len(bq)] == names.index("collar")).all()); self.assertTrue(((seams >= len(p)) & (seams < len(p) + len(band))).all(1).sum() >= 4)
        uv = np.zeros((len(Q), 4, 2)); out = gl.cloth(P, Q, dict(uv=uv, inside=uv, size=(64, 64), solid=solid), 100., .003); outer = out[3] == 0; np.testing.assert_array_equal(out[1][outer], Q); self.assertEqual((out[3] == 1).sum(), len(Q) - 6)

    def test_cloth_gets_its_thickness_and_closed_rims(self):
        p, q, uv = tube(); layout = dict(uv=uv, inside=uv * .1, size=(512, 512)); points, faces, _, kind = gl.cloth(p, q, layout, 500, .004)
        self.assertTrue(np.allclose(np.hypot(*points[len(p):][:, [0, 2]].T), .146, atol=1e-4)); self.assertTrue(np.array_equal(points[:len(p)], p)); self.assertEqual((kind == 2).sum(), 2 * 48); self.assertFalse((gl.edges_of(faces)[1] < 0).any())
        with self.assertRaisesRegex(ValueError, "thickness already"): gl.cloth(points, faces, layout, 500, .004)

    def test_the_same_pieces_at_every_size_and_on_a_squat_figure(self):
        joints = dict(upperarml=[.19, 1.42, 0], lowerarml=[.37, 1.24, 0], handl=[.56, 1.05, 0], upperlegl=[.11, .94, 0], lowerlegl=[.15, .53, 0], footl=[.19, .07, 0], neck=[0, 1.5, 0]); joints |= {k[:-1] + "r": [-v[0], *v[1:]] for k, v in joints.items() if k != "neck"}
        for middle, height, radius, want in ((1.2, .5, .17, {"front", "back"}), (.62, .72, .17, {"front", "back", "waistband"})):
            p, q, _ = tube(radius=radius, height=height); p = p + [0, middle, 0]
            for scale in ([1, 1, 1], [.4] * 3, [2.5] * 3, [1.35, .6, 1.35]):
                label, names, _, _ = gl.panels(p * scale, q, {k: np.array(v) * scale for k, v in joints.items()}); self.assertEqual(set(names), want, scale); self.assertGreater(np.bincount(label).min(), 20)


if __name__ == "__main__":
    unittest.main()
