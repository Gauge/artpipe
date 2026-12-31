"""New textures and texture repairs: rasteriser, bake back, fill, exact shape. The edit model is replaced by one that
returns the views of a known texture, and Blender's unwrap by a plain grid."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

# Two processor threads at most, so that a test run leaves the machine to others. Set before NumPy starts its own.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import registry  # noqa: E402
from capabilities.retexture import mesh, paint, plan, raster, run  # noqa: E402

paint.THREADS = 2
paint.cv2.setNumThreads(2)

FACES = [((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
         ((0, -1, 0), (1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0))]


def box(path, *, uvs=True, picture=None, skin=False, colour=False):
    """A cube with one UV island per side."""
    pos, uv, tris = [], [], []
    for i, (n, u, v) in enumerate(np.array(FACES, float)):
        cx, cy = (i % 3 + 0.5) / 3, (i // 3 + 0.5) / 2
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append(n + a * u + b * v)
            uv.append((cx + a * 0.14, cy - b * 0.21))
        tris += [(4 * i, 4 * i + 1, 4 * i + 2), (4 * i, 4 * i + 2, 4 * i + 3)]
    blob, views, acc = bytearray(), [], []

    def add(a, kind, comp):
        blob.extend(bytes(-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
        blob.extend(a.tobytes())
        acc.append({"bufferView": len(views) - 1, "componentType": comp, "count": len(a), "type": kind})
        if kind == "VEC3":
            acc[-1].update(min=a.min(0).tolist(), max=a.max(0).tolist())
        return len(acc) - 1

    att = {"POSITION": add(np.array(pos, "<f4"), "VEC3", 5126)}
    if uvs:
        att["TEXCOORD_0"] = add(np.array(uv, "<f4"), "VEC2", 5126)
    if colour:
        att["COLOR_0"] = add(np.tile(np.array([[1, 0, 0]], "<f4"), (24, 1)), "VEC3", 5126)
    if skin:
        att["JOINTS_0"] = add(np.zeros((24, 4), "u1"), "VEC4", 5121)
        att["WEIGHTS_0"] = add(np.tile(np.array([[1, 0, 0, 0]], "<f4"), (24, 1)), "VEC4", 5126)
    prim = {"attributes": att, "indices": add(np.array(tris, "<u2").reshape(-1), "SCALAR", 5123)}
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "box"}],
           "meshes": [{"primitives": [prim]}]}
    if skin:
        doc["nodes"][0]["skin"] = 0
        doc["nodes"].append({"name": "root"})
        doc["scenes"][0]["nodes"].append(1)
        doc["skins"] = [{"joints": [1]}]
    if picture is not None:
        import io
        data = io.BytesIO()
        Image.fromarray(picture).save(data, "PNG")
        blob.extend(bytes(-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data.getvalue())})
        blob.extend(data.getvalue())
        doc.update(images=[{"bufferView": len(views) - 1, "mimeType": "image/png"}], textures=[{"source": 0}],
                   materials=[{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}])
        prim["material"] = 0
    blob.extend(bytes(-len(blob) % 4))
    doc.update(accessors=acc, bufferViews=views, buffers=[{"byteLength": len(blob)}])
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)) + struct.pack("<I4s", len(head), b"JSON")
                     + head + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
    return path


def sheet(path, x, y, z):
    """A grey sheet bent about the X axis. Its texture is the sheet laid flat."""
    import trimesh
    n = len(x)
    pos = np.array([(a, b, c) for b, c in zip(y, z) for a in x])
    uv = np.array([(i / (n - 1), j / (n - 1)) for j in range(n) for i in range(n)])
    tris = [t for j in range(n - 1) for i in range(n - 1) for k in [j * n + i]
            for t in ((k, k + 1, k + n + 1), (k, k + n + 1, k + n))]
    look = trimesh.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (384, 384), (120, 120, 120)))
    trimesh.Trimesh(pos, tris, visual=look, process=False).export(path)


def truth(p):
    """A smooth colour for every place in space."""
    return np.clip(128 + 90 * np.asarray(p), 0, 255)


def grid(parts, dest, size):
    """Stand-in for Blender: one cell per triangle."""
    n = sum(len(p.tris) for p in parts)
    side = int(np.ceil(np.sqrt(n)))
    at = np.stack((np.arange(n) % side, np.arange(n) // side), -1)[:, None]
    return (at + np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])[None]) / side


class Retexture(unittest.TestCase):
    def test_join_follows_surface_across_uv_cuts_and_preserves_a_stripe(self):
        from types import SimpleNamespace
        angle = np.linspace(-1., 1., 301)
        points = np.column_stack((np.sin(angle), np.cos(angle), angle*0))
        obj = SimpleNamespace(p=points, f=np.arange(len(angle)), part=np.zeros(len(angle)), extent=2.)
        left = np.full(points.shape, [95, 115, 140], np.float32)
        right = left + 50
        stripe = abs(angle-.04) < .012
        right[stripe] *= .25
        views = [(left, np.where(angle < 0., 1., .05)), (right, np.where(angle >= 0., 1., .05))]
        result, weight = paint.joined(obj, views, 1024)
        self.assertLess(abs(float(result[150, 0]-result[149, 0])), 15)
        self.assertLess(result[stripe].mean(), 65.)
        self.assertGreater(result[angle > .7].mean(), 150.)
        np.testing.assert_allclose(weight, 1.05)

    def test_projection_edges_cannot_cross_walls_or_parts(self):
        from types import SimpleNamespace
        obj = SimpleNamespace(p=np.array([[0, 0, z] for z in (0., .001, .002, .003, .1)]),
                              n=np.array([[0, 0, z] for z in (1., 1., -1., 1., 1.)]),
                              f=np.arange(5), part=np.array([0, 0, 0, 1, 0]), extent=1.)
        rgb = np.zeros((5, 3))
        rgb[0] = [88, 17, 24]
        out, filled = paint.close_edges(obj, rgb, np.arange(5) == 0, 512)
        np.testing.assert_array_equal(filled, [True, True, False, False, False])
        np.testing.assert_array_equal(out[1], rgb[0])

    def test_plain_edge_fades_to_base_without_reviving_a_dark_rim(self):
        from types import SimpleNamespace
        x = np.array([0., .01, .02, .03, .2, 1.])
        obj = SimpleNamespace(p=np.column_stack((x, x*0, x*0)), n=np.tile([0, 0, 1], (len(x), 1)))
        base = np.array([100, 125, 150])
        rgb = np.tile(base.astype(float), (len(x), 1))
        rgb[0] += 15
        rgb[1] = 2
        paint._plain_edge(obj, rgb, np.ones(len(x), bool), x < .02, base)
        self.assertGreater(rgb[2, 0], rgb[3, 0])
        self.assertGreater(rgb[3, 0], base[0])
        np.testing.assert_array_equal(rgb[-1], base)
        np.testing.assert_array_equal(rgb[1], [2, 2, 2])

    def test_named_lining_reaches_visible_inner_walls_and_skips_a_hidden_exterior_strip(self):
        from types import SimpleNamespace
        # Two opposing walls, each with an outside and a recessed inside.
        face = np.array([[-1, 0, 0], [-.8, 0, 0], [.8, 0, 0], [1, 0, 0]])
        flat = np.array([[-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0]])
        obj = SimpleNamespace(p=face, pos=face[:, None], flat=flat, part=np.zeros(4, int), f=np.arange(4))
        mask = paint.lining_mask(obj, np.array([False, False, True, True]))
        np.testing.assert_array_equal(mask, [False, True, True, False])
        self.assertFalse(paint.lining_mask(obj, np.ones(4, bool)).any())

    def test_unseen_colour_removes_directional_shading_per_material(self):
        from types import SimpleNamespace

        angle = np.linspace(-np.pi, np.pi, 400)
        normals = np.column_stack((np.sin(angle), angle*0, np.cos(angle)))
        surface = SimpleNamespace(parts=[SimpleNamespace(material=m) for m in (0, 1, 2, 0)],
                                  part=np.arange(4), f=np.repeat(np.arange(4), 100), n=normals, p=normals)
        surface.n[:100] = normals[::4]
        seen = np.arange(400) < 180
        rgb = np.zeros_like(normals)
        tone = np.array([75, 160, 135])
        light = .18 + .82*np.maximum(surface.n[:100, 2:], 0)
        rgb[:100] = mesh.to_srgb(mesh.to_linear(tone/255)*light)*255
        rgb[100:180] = [15, 7, 3]
        fallback = np.full_like(rgb, [210, 181, 127])
        result = paint.unseen(surface, rgb, seen, fallback)
        np.testing.assert_array_equal(result[seen], rgb[seen])
        np.testing.assert_allclose(result[180], [15, 7, 3], atol=1.)
        np.testing.assert_allclose(result[200], fallback[200], atol=1.)
        np.testing.assert_allclose(result[300], tone, atol=3.)

    def test_named_lining_bakes_colour_and_finish_only_in_unseen_texels(self):
        import glb_maps

        source = box(self.dir / "body.glb", picture=np.full((64, 64, 3), [61, 135, 190], np.uint8))
        model = mesh.load(source)
        model.doc["materials"][0]["name"] = "Glaze"
        model.doc["materials"][0]["pbrMetallicRoughness"].update(metallicFactor=.8, roughnessFactor=.4)

        def views(step, surface, *args):
            return np.full_like(surface.p, 155), surface.p[:, 0] > 0

        load = mesh.load
        with mock.patch.object(mesh, "load", lambda p: model if Path(p) == source else load(p)), \
                mock.patch.object(run, "paint_all", views):
            with self.assertRaisesRegex(ValueError, "Glaze"):
                self.go(source, prompt="paint", inside_material="absent")
            path, facts = self.go(source, size=256, prompt="paint", inside_material="Glaze")
        self.assertTrue(facts["shape_unchanged"])
        maps = glb_maps.read(path)[0]["maps"]
        rgb, finish = np.asarray(maps["base_color"]), np.asarray(maps["orm"])
        self.assertEqual(set(np.unique(rgb[..., 0])), {61, 155})
        np.testing.assert_array_equal(finish[rgb[..., 0] == 61][0], [255, 102, 204])
        np.testing.assert_array_equal(finish[rgb[..., 0] == 155][0], [255, 178, 0])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name, value in (("RING_SIZE", 192), ("SIDE_SIZE", 256), ("NEAR_SIZE", 256)):
            patch = mock.patch.object(run, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def go(self, source, draw=None, look=lambda *a: None, **step):
        dest = self.dir / f"out{len(list(self.dir.iterdir()))}"
        dest.mkdir()
        job = {"kind": "retexture", "id": "t", "seed": 1, "input": str(source), **step}
        plan.validate(job)
        with mock.patch.object(run, "_draw", draw or self.fail), mock.patch.object(run, "unwrap", grid), \
                mock.patch.object(run, "preview", look):
            path = run.run(job, dest, Path, None)
        return path, json.loads((dest / "retexture.json").read_text())

    def painter(self, source, shift=(0, 0), wrong=()):
        """Draws the views of the same model wearing the true colours. Views in `wrong` show another shape."""
        model = mesh.load(source)
        for p in model.parts:
            p.atlas = 0
        for p, uv in zip(model.parts, [grid(model.parts, None, 0)]):
            p.corner_uv = uv
        s = paint.Surface(model, [(512, 512)])
        look = s.pictures(truth(s.p))

        def draw(name, img, prompt, seed, *rest):
            size = img.shape[0]

            def one(view, size):
                if view in wrong:
                    out = np.full((size, size, 3), 236, np.uint8)
                    out[size // 3:size // 2] = (250, 0, 250)
                    return out
                return np.roll(paint.view(s, s.camera(*plan.VIEWS[view], size), look), shift, (0, 1))
            if not name.startswith("ring"):
                return one(name, size)
            t = [one(n, size // 2) for n in run.RING]
            return np.vstack((np.hstack(t[:2]), np.hstack(t[2:])))
        return draw

    def error(self, path):
        model = mesh.load(path)
        for p in model.parts:
            p.atlas, p.corner_uv = 0, p.uv[p.tris]
        s = paint.Surface(model, [(256, 256)])
        return np.abs(run.current(model, s)[:, :3] - truth(s.p)).max(-1)

    def test_views_come_back_to_the_place_they_show(self):
        source = box(self.dir / "a.glb", picture=np.full((64, 64, 3), 90, np.uint8))
        path, facts = self.go(source, self.painter(source), prompt="a dice", size=256)
        err = self.error(path)
        self.assertLess(np.median(err), 4)
        self.assertLess(np.quantile(err, 0.95), 16)
        self.assertGreater(facts["seen"], 0.85)
        self.assertTrue(facts["shape_unchanged"])
        self.assertEqual(facts["new_uvs"], [])

    def test_a_view_that_slid_is_moved_back(self):
        source = box(self.dir / "a.glb", picture=np.full((64, 64, 3), 90, np.uint8))
        path, facts = self.go(source, self.painter(source, shift=(4, -3)), prompt="a dice", size=256)
        self.assertLessEqual(np.abs(np.subtract(facts["views"][0]["shift_px"], [3, -4])).max(), 1)
        self.assertLess(np.median(self.error(path)), 4)

    def test_each_view_gets_the_target_finish_and_reports_what_was_set(self):
        source = box(self.dir / "a.glb")
        draw = self.painter(source)
        prompts = {}

        def note(name, img, prompt, *rest):
            prompts[name] = prompt
            return draw(name, img, prompt, *rest)

        wish = "a grey enamel case with red trim"
        _, facts = self.go(source, note, prompt=wish, size=256, metallic=.25, roughness=.4)
        for name in ("ring", *plan.VIEWS):
            self.assertIn(wish, prompts[name])
            self.assertNotIn("replace grey", prompts[name])
        self.assertEqual(facts["finish"], {"metallic": .25, "roughness": .4})
        self.assertIn("preview.png", facts["review"])

    def test_a_drawing_of_another_shape_gives_no_paint(self):
        source = box(self.dir / "a.glb", picture=np.full((64, 64, 3), 90, np.uint8))
        path, facts = self.go(source, self.painter(source, wrong=("left",)), prompt="a dice", size=256)
        self.assertEqual([v["view"] for v in facts["views"] if not v["used"]], ["left"])
        self.assertLess(np.median(self.error(path)), 4)
        with self.assertRaisesRegex(ValueError, "keep the shape"):
            self.go(source, self.painter(source, wrong=plan.VIEWS), prompt="a dice", size=256)

    def test_a_side_left_in_bare_clay_is_filled_and_drawn_again(self):
        source, asked = box(self.dir / "a.glb", picture=np.full((64, 64, 3), 90, np.uint8)), {}
        draw = self.painter(source)

        def lazy(name, img, *rest):
            asked[name] = img
            out = draw(name.removesuffix("_again"), img, *rest).copy()
            if name == "left":
                out[70:190, 70:190] = (118, 107, 100)
            return out
        path, facts = self.go(source, lazy, prompt="a dice", size=256)
        rows = {v["view"]: v for v in facts["views"]}
        self.assertEqual([n for n, v in rows.items() if v.get("drawn_again")], ["left"])
        self.assertGreater(rows["left"]["bare"], .15)
        self.assertLess(rows["left"]["bare_after"], .02)
        self.assertLess(paint.bare(asked["left_again"]).mean(), .02)    # it was filled before the second drawing
        self.assertLess(np.median(self.error(path)), 4)
        self.assertAlmostEqual(facts["seen"] + facts["from_neighbours"] + facts["from_material"], 1, places=3)
        asked.clear()
        self.go(source, lazy, prompt="a dice", size=256, fill_bare=False)
        self.assertNotIn("left_again", asked)

    def test_a_grey_model_is_not_taken_for_bare(self):
        grey = [(name, (np.full((40, 40, 3), 120, np.uint8), np.ones((40, 40), bool))) for name in plan.VIEWS]
        facts = {"views": [{"view": n} for n in plan.VIEWS]}
        run.cover_bare(None, {}, dict(grey), facts, self.fail)
        self.assertGreater(min(v["bare"] for v in facts["views"]), .9)

    def test_background_cannot_creep_up_a_smooth_highlight(self):
        y, x = np.indices((160, 160))
        radius = np.hypot(x - 80, y - 80)
        outside = radius > 60
        grey = np.full((160, 160, 3), 180, np.uint8)
        self.assertTrue(paint.backdrop(grey, outside).all())
        grey += np.maximum(0, 60 - radius).astype(np.uint8)[..., None]
        background = paint.backdrop(grey, outside)
        self.assertTrue(background[outside].all())
        self.assertFalse(background[radius < 45].any())

    def test_a_figure_takes_its_sides_from_front_and_back(self):
        source, asked = box(self.dir / "a.glb"), {}
        draw = self.painter(source)

        def note(name, img, prompt, *rest):
            asked[name] = (prompt, img)
            return draw(name, img, prompt, *rest)
        self.go(source, note, prompt="a green pilot", size=256)
        plain, asked = asked, {}
        path, _ = self.go(source, note, prompt="a green pilot", size=256, figure=True)
        self.assertIn("pilot", plain["left"][0])
        self.assertNotIn("pilot", asked["left"][0])
        self.assertFalse(np.array_equal(plain["left"][1], asked["left"][1]))    # the sheet's side is not in it
        self.assertLess(np.median(self.error(path)), 6)

    def test_a_model_without_uvs_gets_some_and_keeps_shape_and_skin(self):
        source = box(self.dir / "a.glb", uvs=False, skin=True, colour=True)
        path, facts = self.go(source, self.painter(source), prompt="a dice", size=256)
        self.assertEqual(facts["new_uvs"], ["no UVs"])
        self.assertTrue(facts["shape_unchanged"])
        doc = mesh.load(path).doc
        att = doc["meshes"][0]["primitives"][0]["attributes"]
        self.assertLessEqual({"JOINTS_0", "WEIGHTS_0", "TEXCOORD_0"}, set(att))
        self.assertNotIn("COLOR_0", att)
        self.assertLess(np.median(self.error(path)), 4)

    def test_parts_with_and_without_uvs_share_the_new_ones(self):
        """Used to stop at saving, after the drawing: the part without UVs got set 1 and no set 0."""
        whole = mesh.load(box(self.dir / "a.glb", picture=np.full((64, 64, 3), 120, np.uint8)))
        doc, blob = whole.doc, bytearray(whole.blob)
        first = doc["meshes"][0]["primitives"][0]
        view = doc["bufferViews"][doc["accessors"][first["attributes"]["TEXCOORD_0"]]["bufferView"]]
        at = slice(view["byteOffset"], view["byteOffset"] + view["byteLength"])
        blob[at] = (np.frombuffer(bytes(blob[at]), "<f4") * 3).astype("<f4").tobytes()      # leaves the picture
        plain = {"attributes": {"POSITION": first["attributes"]["POSITION"]}, "indices": first["indices"], "material": 1}
        doc["materials"].append({"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}})
        doc["meshes"].append({"primitives": [plain]})
        doc["nodes"].append({"mesh": 1, "name": "plain", "translation": [3, 0, 0]})
        doc["scenes"][0]["nodes"].append(1)
        head = json.dumps(doc).encode()
        head += b" " * (-len(head) % 4)
        source = self.dir / "mixed.glb"
        source.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)) + struct.pack("<I4s", len(head), b"JSON")
                           + head + struct.pack("<I4s", len(blob), b"BIN\0") + bytes(blob))
        path, facts = self.go(source, lambda name, img, *rest: img, prompt="red", size=256)
        self.assertTrue(facts["shape_unchanged"])
        for part in mesh.load(path).doc["meshes"]:
            self.assertLessEqual({"TEXCOORD_0", "TEXCOORD_1"}, set(part["primitives"][0]["attributes"]))

    def test_repair_changes_only_the_box(self):
        rng = np.random.default_rng(3)
        old = rng.integers(0, 255, (256, 256, 3), np.uint8)
        source = box(self.dir / "a.glb", picture=old)

        def red(name, img, *rest):
            out = img.copy()
            out[64:192, 64:192] = (250, 0, 0)       # the selection fills the middle half, its surroundings stay
            return out
        path, facts = self.go(source, red, prompt="Paint it red", box=[120, 130, 210, 220])     # upper left of the front
        self.assertEqual((facts["mode"], facts["outside_changed"], facts["views"][0]["view"]), ("repair", 0, "front"))
        new = np.asarray(mesh.picture(mesh.load(path), 0)[0])[..., :3]
        changed = (new != old).any(-1)
        y, x = np.nonzero(changed)
        self.assertTrue(((x > 85) & (x < 171) & (y > 128)).all())      # the island of the front
        self.assertGreater(changed.sum(), 200)
        self.assertGreater(new[changed][:, 0].mean(), new[changed][:, 1].mean() + 150)
        self.assertEqual(len(facts["views"]), 1)
        self.assertEqual(run.warnings({}, path.parent), [])

    def test_a_box_stays_on_the_surface_at_its_middle(self):
        depth = np.full((512, 512), 2.0)                        # a backrest
        depth[235:300] = 1.0 + np.linspace(0, .05, 65)[:, None]     # the front of a seat, nearer and a little sloped
        depth[300:] = np.inf
        scale = 200.0
        x0, y0, x1, y1 = run.one_surface(depth, [190, 190, 320, 320], scale)
        self.assertTrue(233 <= y0 and y1 <= 302 and x0 <= 255 < x1, (x0, y0, x1, y1))
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 1, delta=.05)
        self.assertGreater(y1 - y0, 50)
        for whole in ([190, 60, 320, 190], [190, 240, 320, 295], [190, 250, 320, 330]):      # one surface, also with air beside it
            self.assertIs(run.one_surface(depth, whole, scale), whole)

    def test_many_thin_slats_beside_the_middle_count_together(self):
        depth = np.full((300, 300), np.inf)
        depth[:, 96:204] = 5
        for x in (0, 21, 42, 63, 84, 207, 228, 249, 270, 288):      # each is 4 % of the box
            depth[:, x:x + 12] = 5
        depth[:, 93:96] = np.inf
        x0, _, x1, _ = run.one_surface(depth, [0, 0, 300, 300], 100)
        self.assertTrue(96 <= x0 < x1 <= 204, (x0, x1))

    def test_a_repair_must_fit_between_gaps_even_when_the_bars_join_at_both_ends(self):
        depth = np.ones((100, 100))
        depth[10:90, 25:45] = depth[10:90, 55:75] = np.inf
        with self.assertRaisesRegex(ValueError, "one surface"):
            run.one_surface(depth, [0, 0, 100, 100], 100)
        with self.assertRaisesRegex(ValueError, "middle"):
            run.one_surface(depth, [0, 0, 70, 100], 100)
        depth[:, 32:68] = 1
        x0, y0, x1, y1 = run.one_surface(depth, [0, 0, 100, 100], 100)
        self.assertTrue(32 <= x0 <= 50 < x1 <= 68 and y0 <= 50 < y1)

    def test_a_drawing_lies_undistorted_on_flat_slanted_and_curved_surface(self):
        import cv2
        lean, turn = np.radians(40), np.linspace(-1, 1, 33) * np.radians(50)
        v = np.linspace(-1, 1, 33)
        shapes = {"flat": (v, np.zeros(33)), "slanted": (v * np.cos(lean), -v * np.sin(lean)),
                  "curved": (np.sin(turn) / np.radians(50), (np.cos(turn) - 1) / np.radians(50))}
        for name, (y, z) in shapes.items():                     # a sheet two units long along its surface, bent about X
            with self.subTest(surface=name):
                path = self.dir / f"{name}.glb"
                sheet(path, v, y, z)
                stamp = {}

                def draw(_, img, *rest):
                    size = img.shape[0]
                    out, c = img.copy(), size // 2
                    cv2.circle(out, (c, c), size // 7, (230, 20, 20), size // 30)
                    cv2.putText(out, "AB", (c - size // 12, c + size // 24), cv2.FONT_HERSHEY_SIMPLEX, size / 300, (20, 20, 230), size // 85)
                    stamp["it"] = out
                    return out
                dest = self.go(path, draw, prompt="badge", box=[196, 196, 316, 316])[0]
                got = np.asarray(mesh.picture(mesh.load(dest), 0)[0])[..., :3].astype(int)     # the texture is the sheet laid flat
                red = (got[..., 0] > 150) & (got[..., 2] < 90)
                rows, columns = np.flatnonzero(red.any(1)), np.flatnonzero(red.any(0))
                tall, wide = np.ptp(rows) + 1, np.ptp(columns) + 1
                self.assertAlmostEqual(tall / wide, 1, delta=.06)
                cut = got[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1].astype(np.uint8)
                want = stamp["it"].astype(int)
                ring = (want[..., 0] > 150) & (want[..., 2] < 90)
                r, c = np.flatnonzero(ring.any(1)), np.flatnonzero(ring.any(0))
                want = want[r[0]:r[-1] + 1, c[0]:c[-1] + 1].astype(np.uint8)
                want = cv2.resize(want, (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_AREA)
                self.assertGreater(np.corrcoef(cut.ravel(), want.ravel())[0, 1], .9)

    def test_views_vote_on_what_a_named_part_is(self):
        rng = np.random.default_rng(1)
        n = rng.normal(size=(40_000, 3))
        n /= np.linalg.norm(n, axis=1)[:, None]
        ball = mock.Mock(p=n, extent=2.0)
        cap = n[:, 1] > 0.5
        sees = {"front": n[:, 2] > 0.2, "back": n[:, 2] < -0.2, "left": n[:, 0] > 0.2, "right": n[:, 0] < -0.2}
        looks = [(s, s & cap) for s in sees.values()]
        top = n[:, 1] > 0.2
        looks.append((top, top & (np.abs(n[:, 0]) > 0.7)))      # takes the two sides for the cap
        looks.append((n[:, 1] < -0.2, np.zeros(len(n), bool)))
        got = run.agreed(ball, looks)
        self.assertGreater(got[cap].mean(), 0.9)                # with the middle, which only the wrong view sees
        self.assertLess(got[~cap].mean(), 0.05)

    def test_no_prompt_gives_the_preview_and_the_same_file(self):
        source = box(self.dir / "a.glb", picture=np.full((64, 64, 3), 90, np.uint8))
        path, facts = self.go(source, look=run.preview)
        self.assertEqual(path.read_bytes(), source.read_bytes())
        with Image.open(path.parent / "preview.png") as im:
            self.assertEqual(im.size, (3 * plan.TILE, 2 * plan.TILE))

    def test_repair_spread_keeps_seen_texels(self):
        model = mesh.load(box(self.dir / "a.glb"))
        for p in model.parts:
            p.atlas, p.corner_uv = 0, p.uv[p.tris]
        s = paint.Surface(model, [(256, 256)])
        known = s.p[:, 0] < 0.3
        got = paint.spread(s, np.where(known[:, None], truth(s.p), 0).astype(np.float32), known)
        self.assertTrue(np.array_equal(got[known], truth(s.p)[known].astype(np.float32)))
        self.assertGreater(got[~known].min(), 20)

    def test_nearest_triangle_wins(self):
        tri = np.array([[[0, 0], [16, 0], [0, 16]]] * 2, float)
        face, _, hits, near = raster.fill(tri, (16, 16), np.array([[2.0] * 3, [1.0] * 3]))
        self.assertEqual(set(np.unique(face)), {-1, 1})
        self.assertEqual(hits.max(), 2)

    def test_cutout_opacity_is_checked_before_depth(self):
        triangles = np.array([[[0, 0], [8, 0], [0, 8]]] * 2)
        depths = np.array([[2., 2., 2.], [1., 1., 1.]])
        opacity = np.array([[255, 255, 255], [0, 255, 255]])
        face, _, hits, _ = raster.fill(triangles, (8, 8), depths, alpha=opacity)

        self.assertEqual(face[0, 0], 0)
        self.assertEqual(hits[0, 0], 1)
        self.assertEqual(face[0, 5], 1)
        self.assertEqual(hits[0, 5], 2)

    def test_bad_requests_are_refused_at_plan_time(self):
        for bad in ({"box": [0, 0, 10, 10]}, {"prompt": "x", "box": [0, 0, 10, 10], "part": "lid"},
                    {"prompt": "x", "box": [400, 10, 700, 60]}, {"prompt": "x", "box": [5, 5, 5, 9]},
                    {"prompt": "x", "box": []}, {"prompt": "x", "part": ""}, {"prompt": "x", "mask": "  "},
                    {"prompt": "x", "part": "lid", "size": 512}, {"inside_material": "Steel"},
                    {"prompt": "x", "inside_material": ""}, {"prompt": "x", "part": "lid", "inside_material": "Tin"}):
            with self.assertRaises(ValueError, msg=str(bad)):
                registry.validate({"kind": "retexture", "input": "a.glb", **bad})

    def test_stripe_limit_is_stated_in_guide_and_plan_notes(self):
        spec = registry.PLUGINS["retexture"]
        self.assertIn("stripes", spec["doc"].lower())
        self.assertTrue(any("stripes" in item.lower() for item in spec["issues"]))
        notes = plan.plan_notes({"id": "rt", "kind": "retexture", "input": "a.glb",
                                 "prompt": "A wooden bench with red painted stripes along the seat"})
        self.assertEqual(len(notes), 1)
        self.assertIn("break between views", notes[0])
        self.assertEqual(plan.plan_notes({"id": "rt", "kind": "retexture", "input": "a.glb",
                                          "prompt": "A light oak radio with brass knobs"}), [])
        self.assertEqual(plan.plan_notes({"id": "rt", "kind": "retexture", "input": "a.glb",
                                          "mask": "m.png", "prompt": "Add a red stripe"}), [])
        self.assertEqual(plan.plan_notes({"id": "rt", "kind": "retexture", "input": "a.glb",
                                          "prompt": "Plain oak without stripes or bands"}), [])


if __name__ == "__main__":
    unittest.main()
