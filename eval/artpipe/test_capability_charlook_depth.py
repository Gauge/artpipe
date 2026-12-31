"""Depth parts on a small sphere head: each option edits only its own part."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import glbcheck
import registry
from capabilities.charlook import run
from capabilities.charlook.geometry import read
from test_glbcheck import _pack_glb


def sphere(radius, center, rows, cols, top=np.pi):
    """Lat-long patch with equirectangular UVs. top limits the polar angle for a cap."""
    pts, uvs, nrm = [], [], []
    for i in range(rows + 1):
        theta = top * i / rows
        for j in range(cols + 1):
            phi = 2 * np.pi * j / cols - np.pi  # The front faces +Z at u = 0.5.
            n = np.array([np.sin(theta) * np.sin(phi), np.cos(theta), np.sin(theta) * np.cos(phi)])
            pts.append(center + radius * n)
            nrm.append(n)
            uvs.append([j / cols, i / rows])
    tris = []
    for i in range(rows):
        for j in range(cols):
            a, b = i * (cols + 1) + j, i * (cols + 1) + j + 1
            c, d = a + cols + 1, b + cols + 1
            tris += [[a, c, b], [b, c, d]]
    return np.array(pts), np.array(nrm), np.array(uvs), np.array(tris)


def head_glb(path, bag=False):
    """bag adds an inward-facing sphere inside the face, in the Face material, like a mouth bag."""
    blob = bytearray()
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0])],
               nodes=[dict(name="Head", mesh=0, children=[])], meshes=[dict(name="Head", primitives=[])],
               materials=[dict(name="Face"), dict(name="Hair")], accessors=[], bufferViews=[], buffers=[{}])

    def add(values, kind, target):
        while len(blob) % 4:
            blob.append(0)
        data = values.astype("<u4" if kind == 5125 else "<f4")
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=data.nbytes, target=target))
        blob.extend(data.tobytes())
        acc = dict(bufferView=len(doc["bufferViews"]) - 1, componentType=kind, count=len(values),
                   type={1: "SCALAR", 2: "VEC2", 3: "VEC3"}[1 if values.ndim == 1 else values.shape[1]])
        if values.ndim > 1 and values.shape[1] == 3:
            acc.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    center = np.array([0, 1.6, 0])
    face = sphere(.1, center, 14, 24)
    # A nose bump in front of the sphere gives the nose control something to keep.
    p, n, uv, tris = face
    bump = np.exp(-((p[:, 0] / .025) ** 2 + ((p[:, 1] - 1.59) / .03) ** 2)) * (p[:, 2] > 0)
    p = p + n * (.02 * bump)[:, None]
    face = (p, n, uv, tris)
    hair = sphere(.103, center + [0, 0, -.004], 6, 24, top=np.radians(70))
    parts = [(0, face), (1, hair)]
    if bag:
        p, n, uv, tris = sphere(.015, center + [0, -.03, .05], 8, 12)
        parts.append((0, (p, -n, uv, tris[:, [0, 2, 1]])))
    for material, (p, n, uv, tris) in parts:
        doc["meshes"][0]["primitives"].append(dict(material=material, indices=add(tris.ravel(), 5125, 34963),
                                                   attributes=dict(POSITION=add(p, 5126, 34962),
                                                                   NORMAL=add(n, 5126, 34962),
                                                                   TEXCOORD_0=add(uv, 5126, 34962))))
    doc["buffers"][0]["byteLength"] = len(blob)
    path.write_bytes(_pack_glb(doc, bytes(blob)))


DEPTH = {"normal_proxy": 1, "nose_shadow": .8, "cheek_shadow": .4, "threshold_map": "bake", "bake_size": 64,
         "shade_shift": -.2, "hull_width": .004, "palette": 0, "palette_box": [0, 0, 1, .5],
         "shade": "palette", "rim_color": "palette", "outline_color": "palette", "matcap": "palette",
         "ramp": "palette", "hair_shadow": {"casters": ["Hair"], "drop": .01}}


class DepthTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        folder = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "head.glb"
        head_glb(self.source)
        view = Image.new("RGB", (40, 40), (255, 255, 255))
        for box, color in (((5, 5, 35, 12), (245, 200, 170)), ((5, 12, 35, 18), (200, 140, 120)),
                           ((5, 18, 35, 20), (30, 20, 25))):
            view.paste(color, box)
        self.images = [str(self.root / "view.png"), str(self.root / "steps.png")]
        view.save(self.images[0])
        Image.new("RGB", (8, 8), (200, 60, 0)).save(self.images[1])

    def apply(self, name, source, **opts):
        folder = self.root / name
        folder.mkdir()
        step = registry.normalize(dict(kind="charlook", input=str(source), images=self.images, **opts))
        registry.validate(step)
        result = run.run(step, folder, Path, None)
        doc, data, _ = glbcheck._parse_glb_container(result)
        return result, doc, data, json.loads((folder / "look.json").read_text())

    def normals(self, doc, data, prim=0):
        return read(doc, data, doc["meshes"][0]["primitives"][prim]["attributes"]["NORMAL"])

    def test_all_parts_and_their_data(self):
        src, sdata, _ = glbcheck._parse_glb_container(self.source)
        out, doc, data, look = self.apply("all", self.source, materials={"Face": dict(DEPTH, base="#f0c8aa")})
        self.assertEqual(sdata, data[:len(sdata)])
        face = look["materials"]["Face"]
        toon = face["parameters"]["extensions"]["VRMC_materials_mtoon"]
        self.assertEqual(toon["shadingShiftFactor"], -.2)
        self.assertEqual(toon["shadingShiftTexture"]["scale"], -2)
        self.assertIn("matcapTexture", toon)
        self.assertEqual(set(face["parameters"]["extras"]["artpipeDepth"]),
                         {"thresholdTexture", "shadeRampTexture", "hairShadowTexture"})
        tones = face["controls"]["palette_tones"]
        # The design's shading relation lands on the material's own base colour.
        self.assertEqual((tones["design_lit"], tones["lit"], tones["line"]), ("#f5c8aa", "#f0c8aa", "#1e1419"))
        design = np.array([0xc8, 0x8c, 0x78]) / 255, np.array([0xf5, 0xc8, 0xaa]) / 255
        linear = [np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4) for c in design]
        # The design's soft shade keeps its hue relation but deepens to 0.45 of the lit luminance.
        ratio = np.array(tones["shade_ratio"])
        np.testing.assert_allclose(ratio / ratio[0], (linear[0] / linear[1]) / (linear[0][0] / linear[1][0]), atol=2e-3)
        base = ((np.array([0xf0, 0xc8, 0xaa]) / 255 + .055) / 1.055) ** 2.4
        weights = np.array([.2126, .7152, .0722])
        self.assertAlmostEqual(float((base * ratio) @ weights / (base @ weights)), .45, places=2)
        np.testing.assert_allclose(toon["shadeColorFactor"][0], 0.8714 * tones["shade_ratio"][0], atol=2e-3)
        # Proxy normals follow the fitted ellipsoid except where the nose is kept.
        n = self.normals(doc, data)
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
        fit = face["controls"]["proxy_fit"]
        self.assertLess(abs(fit["radii"][0] - .1), .01)
        # Threshold: R (light from +X) is larger on the +X half of the front of the face.
        with Image.open(out.parent / face["maps"]["threshold_map"]) as im:
            a = np.asarray(im, dtype=float)
        self.assertEqual(a.shape, (64, 64, 3))
        self.assertGreater(a[32, 37, 0], a[32, 27, 0])
        self.assertGreater(a[32, 27, 1], a[32, 37, 1])
        with Image.open(out.parent / face["maps"]["hair_shadow"]) as im:
            band = np.asarray(im, dtype=float)
        self.assertGreater(band[20:28].mean(), band[40:].mean() + 50)
        # Hull: separate node, mesh and unlit material, flipped and pushed out by the width.
        hull = look["hulls"]["Face"]
        self.assertEqual(doc["scenes"][0]["nodes"], [0, *hull["nodes"]])
        prim = doc["meshes"][hull["meshes"]["0"]]["primitives"][0]
        shell = read(doc, data, prim["attributes"]["POSITION"])
        p = read(doc, data, doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
        self.assertAlmostEqual(float(np.median(np.linalg.norm(shell - p, axis=1))), .004, places=4)
        np.testing.assert_array_equal(read(doc, data, prim["attributes"]["COLOR_0"])[:, 0], 1)
        flipped = read(doc, data, prim["indices"]).reshape(-1, 3)
        original = read(doc, data, doc["meshes"][0]["primitives"][0]["indices"]).reshape(-1, 3)
        np.testing.assert_array_equal(flipped, original[:, [0, 2, 1]])
        ink = doc["materials"][hull["material"]]
        self.assertIn("KHR_materials_unlit", ink["extensions"])
        self.assertEqual(ink["name"], "Face outline")

    def test_each_part_edit_leaves_the_others(self):
        first, doc, data, look = self.apply("first", self.source, materials={"Face": dict(DEPTH, base="#f0c8aa")})
        hull = look["hulls"]["Face"]

        def same(a, b, *keys):
            for key in keys:
                self.assertEqual(a[key], b[key], key)

        # Normals only: the hull, textures and material stay.
        nose, d2, data2, l2 = self.apply("nose", first, materials={"Face": {"nose_shadow": 0}})
        self.assertFalse(np.allclose(self.normals(doc, data), self.normals(d2, data2)))
        self.assertEqual(doc["meshes"][hull["meshes"]["0"]], d2["meshes"][hull["meshes"]["0"]])
        self.assertEqual(doc["materials"], d2["materials"])
        # Hull width only: face normals and every material stay.
        wide, d3, data3, l3 = self.apply("wide", nose, materials={"Face": {"hull_width": .008}})
        self.assertEqual(d2["meshes"][0], d3["meshes"][0])
        self.assertEqual(d2["materials"], d3["materials"])
        self.assertNotEqual(d2["meshes"][hull["meshes"]["0"]], d3["meshes"][hull["meshes"]["0"]])
        # Replace the threshold map with a drawing: only its texture index moves.
        drawn, d4, data4, l4 = self.apply("drawn", wide, materials={"Face": {"threshold_map": 1}})
        a, b = d3["materials"][0], d4["materials"][0]
        same(a, b, "pbrMetallicRoughness", "extensions")
        self.assertNotEqual(a["extras"]["artpipeDepth"]["thresholdTexture"],
                            b["extras"]["artpipeDepth"]["thresholdTexture"])
        same(a["extras"]["artpipeDepth"], b["extras"]["artpipeDepth"], "shadeRampTexture", "hairShadowTexture")
        self.assertEqual(d3["meshes"], d4["meshes"])
        for key in ("matcap", "ramp", "hair_shadow", "base"):
            path = l3["materials"]["Face"]["maps"][key]
            self.assertEqual((wide.parent / path).read_bytes(), (drawn.parent / path).read_bytes(), key)
        # Turn the hull off and on: the node detaches, then the same node returns.
        off, d5, _, l5 = self.apply("off", drawn, materials={"Face": {"hull_width": 0}})
        self.assertEqual(d5["scenes"][0]["nodes"], [0])
        self.assertNotIn("Face", l5["hulls"])
        self.assertEqual(d4["meshes"][0], d5["meshes"][0])
        on, d6, _, l6 = self.apply("on", off, materials={"Face": {"hull_width": .002}})
        self.assertEqual(d6["scenes"][0]["nodes"], [0, *hull["nodes"]])
        self.assertEqual(l6["hulls"]["Face"]["meshes"], hull["meshes"])
        # Hair shadow off restores the plain face shadow path and leaves normals alone.
        bare, d7, _, l7 = self.apply("bare", on, materials={"Face": {"hair_shadow": {"casters": []}}})
        self.assertNotIn("shadingShiftTexture", d7["materials"][0]["extensions"]["VRMC_materials_mtoon"])
        self.assertNotIn("hairShadowTexture", d7["materials"][0]["extras"]["artpipeDepth"])
        self.assertEqual(d6["meshes"], d7["meshes"])

    def test_palette_follows_its_image_and_explicit_colours_win(self):
        first, doc, _, look = self.apply("first", self.source, materials={"Face": dict(DEPTH, base="#f0c8aa")})
        tone, d2, _, l2 = self.apply("rim", first, materials={"Face": {"rim_color": "#102030"}})
        a, b = (d["materials"][0]["extensions"]["VRMC_materials_mtoon"] for d in (doc, d2))
        self.assertNotEqual(a["parametricRimColorFactor"], b["parametricRimColorFactor"])
        self.assertEqual({k: v for k, v in a.items() if k != "parametricRimColorFactor"},
                         {k: v for k, v in b.items() if k != "parametricRimColorFactor"})
        swap, d3, _, l3 = self.apply("swap", tone, materials={"Face": {"palette": 0, "palette_box": [0, .3, 1, .5]}})
        c = d3["materials"][0]["extensions"]["VRMC_materials_mtoon"]
        self.assertEqual(c["parametricRimColorFactor"], b["parametricRimColorFactor"])
        self.assertNotEqual(c["shadeColorFactor"], b["shadeColorFactor"])
        self.assertNotEqual(c["matcapTexture"], b["matcapTexture"])
        self.assertEqual(d2["meshes"][0], d3["meshes"][0])

    def test_rejections(self):
        step = dict(kind="charlook", input="$rig", seed=1, images=["$a"])
        for bad in [dict(normal_proxy=2), dict(shade_shift=1.5), dict(hull_width=-1), dict(threshold_map="paint"),
                    dict(matcap="bake"), dict(proxy_mesh=0), dict(palette_box=[.5, 0, .2, 1]),
                    dict(hair_shadow={"casters": ["Face"]}), dict(hair_shadow={"casters": ["Hair"], "elevation": 95}),
                    dict(bake_size=8), dict(palette=3)]:
            with self.subTest(bad), self.assertRaises(ValueError):
                registry.validate(dict(step, materials={"Face": bad}))
        with self.assertRaisesRegex(ValueError, "palette image"):
            self.apply("nopalette", self.source, materials={"Face": {"base": "#ffffff", "shade": "palette"}})
        with self.assertRaisesRegex(ValueError, "caster"):
            self.apply("nocaster", self.source, materials={"Face": {"base": "#ffffff",
                                                                     "hair_shadow": {"casters": ["Hat"]}}})

    def test_outline_colour_edit_keeps_hull_geometry(self):
        first, doc, _, look = self.apply("first", self.source, materials={"Face": dict(DEPTH, base="#f0c8aa")})
        hull = look["hulls"]["Face"]
        ink, d2, _, l2 = self.apply("ink", first, materials={"Face": {"outline_color": "#203040"}})
        self.assertEqual(doc["meshes"], d2["meshes"])
        self.assertNotEqual(doc["materials"][hull["material"]], d2["materials"][hull["material"]])
        self.assertEqual(l2["hulls"]["Face"]["color"], d2["materials"][0]["extensions"]["VRMC_materials_mtoon"]["outlineColorFactor"])
        # A new base colour re-derives palette tones on the same palette.
        rebased, d3, _, l3 = self.apply("rebase", ink, materials={"Face": {"base": "#a07050"}})
        self.assertEqual(l3["materials"]["Face"]["controls"]["palette_tones"]["lit"], "#a07050")
        self.assertEqual(doc["meshes"][0], d3["meshes"][0])

    def test_shade_tint_multiplies_base_texture_or_colour(self):
        textured, doc, _, _ = self.apply("tex", self.source, materials={"Face": {"base": 1, "shade_tint": "#808080"}})
        toon = doc["materials"][0]["extensions"]["VRMC_materials_mtoon"]
        self.assertEqual(toon["shadeMultiplyTexture"], doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"])
        np.testing.assert_allclose(toon["shadeColorFactor"], [.2158605] * 3, atol=1e-6)
        flat, d2, _, l2 = self.apply("flat", textured, materials={"Face": {"base": "#ffffff"}})
        np.testing.assert_allclose(d2["materials"][0]["extensions"]["VRMC_materials_mtoon"]["shadeColorFactor"],
                                   [.2158605] * 3, atol=1e-6)
        swapped, d3, _, l3 = self.apply("shade", flat, materials={"Face": {"shade": "#102030"}})
        self.assertNotIn("shade_tint", l3["materials"]["Face"]["controls"])
        with self.assertRaises(ValueError):
            registry.validate(dict(kind="charlook", input="$a", seed=1, materials={"Face": {"shade": "#000000",
                                                                                          "shade_tint": "#ffffff"}}))

    def test_hull_covers_a_material_on_several_meshes(self):
        doc, data, _ = glbcheck._parse_glb_container(self.source)
        cap = doc["meshes"][0]["primitives"].pop()
        doc["meshes"].append(dict(name="Cap", primitives=[dict(cap, material=0)]))
        doc["nodes"].append(dict(name="Cap", mesh=1, translation=[0, .01, 0]))
        doc["scenes"][0]["nodes"].append(1)
        split = self.root / "split.glb"
        split.write_bytes(_pack_glb(doc, bytes(data)))
        out, d2, _, look = self.apply("split", split, materials={"Face": {"base": "#ffffff", "hull_width": .003}})
        hull = look["hulls"]["Face"]
        self.assertEqual(sorted(hull["meshes"]), ["0", "1"])
        self.assertEqual(d2["nodes"][hull["owners"]["1"]]["translation"], [0, .01, 0])
        self.assertEqual(d2["scenes"][0]["nodes"], [0, 1, *hull["nodes"]])

    def test_hull_leaves_out_surfaces_that_face_back_into_the_material(self):
        bagged = self.root / "bag.glb"
        head_glb(bagged, bag=True)
        out, doc, data, look = self.apply("bag", bagged, materials={"Face": {"base": "#ffffff", "hull_width": .003}})
        prims = doc["meshes"][look["hulls"]["Face"]["meshes"]["0"]]["primitives"]
        # The outer face keeps every flipped triangle. The mouth bag sees only itself and has no hull.
        self.assertEqual(len(prims), 1)
        face = doc["meshes"][0]["primitives"][0]
        self.assertEqual(doc["accessors"][prims[0]["indices"]]["count"], doc["accessors"][face["indices"]]["count"])
        kept, d2, _, l2 = self.apply("kept", out, materials={"Face": {"hull_creases": False}})
        self.assertEqual(len(d2["meshes"][l2["hulls"]["Face"]["meshes"]["0"]]["primitives"]), 2)
        self.assertEqual(d2["meshes"][0], doc["meshes"][0])

    def test_palette_shade_keeps_form_contrast_on_dark_bases(self):
        from capabilities.charlook import palette
        colors = [dict(color="#583937", weight=.7), dict(color="#4c2e2c", weight=.2)]
        tones = palette.roles(colors, "#583937")
        lit = palette.oklab(palette.rgb(tones["lit"]))[0]
        shade = palette.oklab(palette.rgb(tones["shade"]))[0]
        self.assertGreaterEqual(lit - shade, palette.SHADE_STEP - .01)
        # A design that already shades deeply keeps its own ratio.
        deep = palette.roles([dict(color="#f0c8aa", weight=.7), dict(color="#a0705a", weight=.2)], "#f0c8aa")
        self.assertEqual(deep["shade"], "#a0705a")


class DepthNumericalContractTests(unittest.TestCase):
    def setUp(self):
        from capabilities.charlook import depth

        self.depth = depth

    def test_ellipsoid_fits_off_center_axes_and_falls_back_for_bad_solutions(self):
        from unittest.mock import patch

        directions, _, _, _ = sphere(1., np.zeros(3), 11, 16)
        center, radii = np.array([.2, .5, -.6]), np.array([.3, .7, 1.1])
        points = center + directions * radii
        expected_center = (points.min(0) + points.max(0)) / 2
        expected_radii = (points.max(0) - points.min(0)) / 2
        fitted = self.depth.fit_ellipsoid(points)
        np.testing.assert_allclose(fitted[0], center, atol=1e-12)
        np.testing.assert_allclose(fitted[1], radii, atol=1e-12)
        for invalid in ([1/12.25, 1/12.25, 1/12.25, 0., 0., 0.], [2., 2., 2., -10., 0., 0.]):
            with self.subTest(coefficients=invalid), patch.object(np.linalg, "lstsq", return_value=(np.array(invalid),)):
                actual = self.depth.fit_ellipsoid(points)
                np.testing.assert_array_equal(actual, [expected_center, expected_radii])
        with patch.object(np.linalg, "lstsq", side_effect=np.linalg.LinAlgError("fixture")):
            np.testing.assert_array_equal(self.depth.fit_ellipsoid(points), [expected_center, expected_radii])

    def test_mesh_proxy_samples_nearest_vertices_across_batches_with_signed_depth(self):
        directions, _, _, _ = sphere(1., np.zeros(3), 8, 12)
        verts = np.array([[2., 1., 4.], [-4., 4., 0.]])
        normals = np.array([[0., 0., 1.], [1., 0., 0.]])
        proxy = self.depth.Proxy(directions * [3., 2., 1.], (verts, normals))
        queries = np.tile([[2.1, 1., 3.8], [-3.4, 4.12, 0.], [2.3, 1.3, 5.4]], (687, 1))
        n, d = proxy.sample(queries)
        np.testing.assert_array_equal(n, np.tile(normals[[0, 1, 0]], (687, 1)))
        np.testing.assert_allclose(d, np.tile([-.1, .3, .7], 687), atol=1e-12)
        self.assertEqual(self.depth.mesh_points({}, b"", []).shape, (0, 3))
        self.assertEqual(self.depth.caster_triangles({}, b"", []).shape, (0, 3, 3))

    def test_proxy_detail_retains_nose_and_cheek_controls_and_painted_mask(self):
        from unittest.mock import Mock

        p = Mock(center=np.zeros(3), radii=np.ones(3))
        points = np.array([[.05, .15, 1.04], [.22, .2, .7], [.42, .05, .8],
                           [.58, .11, .9], [.51, .25, .55], [.37, -.24, .9]])
        target = np.array([[.2, 0, .55], [0, 0, .42], [.48, .5, .26],
                           [.4, -.6, .52], [-.4, -.6, -.03], [.8, .3, .15]])
        p.sample.return_value = (target, np.array([.07, .1, .16, .16, .09, .04]))
        normal = np.tile([0., 1., 0.], (6, 1))
        mask = np.array([0., .2, .02, .3, 0., .8])
        adjust = self.depth.proxy_adjust(p, points, {"normal_proxy": .8, "nose_shadow": .7, "cheek_shadow": .65}, mask)
        expected = [[.219807319, .765702689, .604470128], [0., .756583835, .653896705],
                    [.366539111, .908972028, .198542019], [.233603657, .923690913, .303684754],
                    [-.701195573, -.711026789, -.052589668], [.146650321, .988806150, .027496935]]
        actual = adjust(normal)
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1.)

    def test_uv_samples_and_raster_weights_obey_top_left_centres_and_front_ties(self):
        image = Image.fromarray(np.array([[0, 10, 20, 30], [50, 100, 150, 200], [225, 230, 240, 255]], np.uint8))
        uv = np.array([[0, 0], [.69, .41], [-.2, 1.65], [1.25, -.12], [.999, .999]])
        np.testing.assert_allclose(self.depth.sample(image, uv), np.array([0, 150, 200, 230, 255]) / 255)
        # Positions are relative to a pixel centre, so vertex samples and shared
        # edges stay closed. The last equal-priority island provides the colour.
        coords = (np.array([[0., 0.], [3., 0.], [0., 3.]]) + .5) / 4
        uv = np.tile(coords, (2, 1))
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        values = np.array([[1., 2.], [4., 2.], [1., 5.], [11., 12.], [14., 12.], [11., 15.]])
        front = np.array([1., 1., 1., 1., 2., 0.])
        result, covered = self.depth.raster(4, uv, triangles, values, front)
        np.testing.assert_array_equal(covered, [[True, True, True, True], [True, True, True, False],
                                                [True, True, False, False], [True, False, False, False]])
        np.testing.assert_allclose(result[[0, 0, 2, 3, 3], [0, 2, 0, 0, 3]],
                                   [[11, 12], [13, 12], [1, 4], [1, 5], [0, 0]])
        tiny = (np.array([[.8, .8], [1.3, .8], [.8, 1.3]]) + .5) / 4
        tiny_result, tiny_cover = self.depth.raster(4, tiny, [[0, 1, 2]], np.full((3, 1), .7))
        self.assertEqual(int(tiny_cover.sum()), 1)
        self.assertAlmostEqual(tiny_result[1, 1, 0], .7)
        wide = (np.array([[0., 0.], [10000., 0.], [10000., 10000.]]) + .5) / 4
        _, edge = self.depth.raster(4, wide, [[0, 1, 2]], np.ones((3, 1)))
        self.assertTrue(edge[1, 0])
        self.assertTrue(edge[3, 3])
        self.assertFalse(edge[2, 0])
        epsilon = (np.array([[1., 0.], [10000., 1.], [0., 1.]]) + .5) / 4
        _, edge = self.depth.raster(4, epsilon, [[0, 1, 2]], np.ones((3, 1)))
        self.assertTrue(edge[0, 2])
        self.assertFalse(edge[0, 3])

    def test_dilation_averages_wrapped_neighbors_without_overwriting_covered_texels(self):
        values = np.zeros((4, 4, 1))
        values[0, 0] = 2
        values[0, 2] = 6
        cover = values[..., 0] != 0
        dilated = self.depth.dilate(values, cover, passes=1)
        np.testing.assert_array_equal(dilated[..., 0], [[2, 4, 6, 4], [2, 0, 6, 0], [0, 0, 0, 0], [2, 0, 6, 0]])
        self.assertEqual(np.count_nonzero(values), 2)

    def test_surface_and_caster_read_unindexed_triangles_in_screen_order(self):
        from unittest.mock import patch

        uv = (np.array([[0., 0.], [3., 0.], [0., 3.]]) + .5) / 4
        first = np.array([[0., 0., 1.], [2., 0., 1.], [0., 2., 1.]])
        nearer = first + [0, 0, 1]
        normals = np.tile([0., 0., 1.], (3, 1))
        accessor = [uv, first, nearer, normals]
        prims = [{"attributes": {"TEXCOORD_0": 0, "POSITION": p, "NORMAL": 3}} for p in (1, 2)]
        with patch.object(self.depth, "read", side_effect=lambda _, __, index: accessor[index]):
            depths, covered = self.depth.surface({}, b"", prims, 4, normals=False)
            np.testing.assert_allclose(depths[1, 1], [2/3, 2/3, 2., 0., 0., 0.])
            self.assertTrue(covered[0, 0])
            np.testing.assert_array_equal(self.depth.caster_triangles({}, b"", prims), [first, nearer])
            np.testing.assert_array_equal(self.depth.mesh_points({}, b"", prims), np.concatenate([first, nearer]))

    def test_lighting_threshold_bytes_distinguish_forward_side_and_back_normals(self):
        from unittest.mock import patch

        angles = np.array([[0, 90, -90, 135, -135, 180], [-180, 30, -60, 179, 0, 0]])
        values = np.zeros((2, 6, 6))
        values[..., 3] = np.sin(np.radians(angles))
        values[..., 5] = np.cos(np.radians(angles))
        with patch.object(self.depth, "surface", return_value=(values, np.ones((2, 6), bool))):
            baked = self.depth.threshold({}, b"", [], 6, blur=0)
        np.testing.assert_array_equal(np.asarray(baked), [
            [[128, 128, 0], [255, 0, 0], [0, 255, 0], [128, 0, 0], [0, 128, 0], [0, 0, 0]],
            [[0, 0, 0], [170, 85, 0], [43, 212, 0], [3, 0, 0], [128, 128, 0], [128, 128, 0]],
        ])

    def test_hair_shadow_includes_texel_boundaries_and_tiny_caster_triangles(self):
        from unittest.mock import patch

        values = np.zeros((2, 2, 6))
        values[0, 1, 1] = 1 / 1023
        values[1, 1, :2] = 1
        values[..., 5] = 1
        cover = np.ones((2, 2), bool)
        tiny = 1e-6 / 1023
        cast_left = [[0., 0., .05], [tiny, 0., .05], [0., tiny, .05]]
        cast_right = [[1., 1., .05], [1. - 2 * tiny, 1., .05], [1., 1. - 2 * tiny, .05]]
        with (patch.object(self.depth, "surface", return_value=(values, cover)),
              patch.object(self.depth, "caster_triangles", return_value=np.array([cast_left, cast_right])) as caster):
            result = self.depth.hair_shadow({}, b"", [], [], 2, elevation=0, softness=0)
            np.testing.assert_array_equal(result, [[255, 0], [255, 255]])

            caster.return_value = np.array([[[0., 0., .05], [50 / 1023, 0., .05], [50 / 1023, 50 / 1023, .05]]])
            result = self.depth.hair_shadow({}, b"", [], [], 2, elevation=0, softness=0)
            np.testing.assert_array_equal(result, [[255, 255], [255, 0]])

    def test_hair_shadow_filters_backfaces_and_samples_partial_coverage(self):
        from unittest.mock import patch

        n = 6
        x, y = np.meshgrid(np.linspace(-.08, .08, n), np.linspace(-.07, .07, n))
        values = np.zeros((n, n, 6))
        values[..., 0], values[..., 1] = x, y
        values[..., 2] = .001 + np.abs(x) * .06
        values[..., 3:] = [0., 0., 1.]
        values[0, 2, 3:] = [0., -.5, .2]
        values[3, 2, 3:] = [0., -.1, .15]
        values[4, 3, 3:] = [0., 0., -1.]
        cover = np.ones((n, n), bool)
        cover[-1, -1] = False
        caster = np.array([[[-.081, -.062, .017], [.074, -.041, .04], [-.032, .056, .02]],
                           [[.037, .009, .055], [.069, -.072, .04], [.118, .079, .02]],
                           [[0, .04, .008], [0, .04, .008], [0, .04, .008]]])
        fixture = [
            (35, .011, .013, [[120, 255, 0, 255, 240, 135], [0, 255, 255, 255, 240, 225],
                              [0, 225, 255, 90, 45, 255], [0, 75, 165, 0, 0, 120],
                              [0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 34]]),
            (52, .025, .004, [[60, 195, 0, 195, 210, 135], [75, 225, 255, 180, 135, 180],
                              [30, 165, 210, 90, 60, 150], [0, 90, 75, 30, 0, 90],
                              [0, 30, 30, 0, 0, 30], [0, 0, 0, 0, 0, 41]]),
        ]
        with (patch.object(self.depth, "surface", return_value=(values, cover)),
              patch.object(self.depth, "caster_triangles", return_value=caster) as sheets):
            for elevation, softness, drop, expected in fixture:
                with self.subTest(elevation=elevation):
                    baked = self.depth.hair_shadow({}, b"", [], [], n, elevation=elevation, softness=softness, drop=drop)
                    self.assertEqual((baked.mode, baked.size), ("L", (6, 6)))
                    np.testing.assert_array_equal(np.asarray(baked), expected)
            sheets.return_value = np.zeros((0, 3, 3))
            np.testing.assert_array_equal(self.depth.hair_shadow({}, b"", [], [], n), 0)
