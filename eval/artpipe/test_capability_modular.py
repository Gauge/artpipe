import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import glbcheck
import registry
from capabilities.modular import run
from capabilities.modular.plan import section


class ModularTests(unittest.TestCase):
    def test_sections(self):
        import numpy as np

        for step in json.loads((ROOT / "workflows/artpipe/modular.json").read_text())["steps"]:
            job = registry.normalize(step)
            data = run.layout(job)
            boxes = data["boxes"]
            for i, a in enumerate(boxes):
                for b in boxes[:i]:
                    overlap = np.minimum(a["max"], b["max"]) - np.maximum(a["min"], b["min"])
                    self.assertLessEqual(overlap.min(), 1e-12)
            anchors = data["anchors"]
            offset = np.subtract(anchors["right_front"], [0, 0, 0])
            # +X to +Z maps a back corner to -X. The adjacent front edge lies outside.
            origin = offset + [job["depth"], 0, 0]
            self.assertAlmostEqual(origin[0] - anchors["left_back"][2], job["width"])
            if step["part"] == "door":
                self.assertAlmostEqual(data["clearance"][0], boxes[1]["min"][0]-boxes[0]["max"][0])
            with self.assertRaises(ValueError):
                registry.validate(dict(job, profile={"thickness": job["height"]*2}))

    def build(self, directory, part, **settings):
        step = registry.normalize({**dict(kind="modular", seed=17, part=part, width=3, height=2,
                                         depth=1, bays=2), **settings})
        registry.validate(step)
        directory.mkdir()
        path = run.run(step, directory, Path, None)
        self.assertTrue(run.measure(step, path)["fit"], part)
        return path, json.loads(path.with_suffix(".json").read_text())

    def test_parts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for part in ("floor", "window", "bridge", "fence", "roof", "trim", "sheet", "hull", "blocks"):
                options = {"window": dict(profile={"inset": .4}), "sheet": dict(height=0, profile={"rows": 3}),
                           "hull": dict(bays=1, profile={"subdivisions": 1, "variation": .6, "smooth": True}),
                           "blocks": dict(bays=1, profile={"blocks": [["a", [0, 0, 0], [1, 2, 1]],
                                                                     ["b", [1, 0, 0], [3, 1, 1]]]})}
                path, data = self.build(Path(tmp)/part, part, **options.get(part, {}))
                info = glbcheck.inspect_glb(path, allow_open=part == "sheet")
                topology = info["geometry"]["topology"]
                self.assertEqual(topology["open_edges"] > 0, part == "sheet")
                self.assertEqual(topology["nonmanifold_edges"], 0)
                self.assertIn("TEXCOORD_0", info["geometry"]["attributes"])
                self.assertEqual(data["pivot"], [0, 0, 0])
                if part == "sheet":
                    self.assertEqual(glbcheck._parse_glb_container(path)[0]["accessors"][0]["count"], 12)
            # Decimal widths must lift both inner sides to the same ridge.
            roof, _ = self.build(Path(tmp)/"decimal", "roof", width=.3, height=.2)
            doc, _, _ = glbcheck._parse_glb_container(roof)
            for mesh in doc["meshes"]:
                a = mesh["primitives"][0]["attributes"]["POSITION"]
                self.assertAlmostEqual(doc["accessors"][a]["max"][1], .2)

    def test_snap_anchors_name_the_module_corners(self):
        """Snap anchors mark the module's edges and corners, ready to align two modules."""
        job = registry.normalize(dict(kind="modular", seed=17, part="floor", width=3, height=2,
                                      depth=1, bays=2))
        self.assertEqual(run.layout(job)["anchors"],
                         {"left": [0, 0, .5], "right": [3, 0, .5], "left_back": [0, 0, 1],
                          "right_front": [3, 0, 0], "bottom": [1.5, 0, 0], "top": [1.5, 2, 1]})

    def test_roof_and_gable_report_ridge_anchors(self):
        """A roof or a gable also names the ridge line at its front and back ends."""
        for part in ("roof", "gable"):
            job = registry.normalize(dict(kind="modular", seed=17, part=part, width=4, height=2,
                                          depth=3, bays=1))
            anchors = run.layout(job)["anchors"]
            self.assertIn("ridge_front", anchors)
            self.assertEqual(anchors["ridge_front"], [2, 2, 0])
            self.assertEqual(anchors["ridge_back"], [2, 2, 3])

    def test_floor_bays_tile_the_width_with_their_gap(self):
        """Floor and trim bays run from the left edge to the right, split by the declared gap."""
        job = registry.normalize(dict(kind="modular", seed=17, part="floor", width=3, height=2,
                                      depth=1, bays=2, profile={"gap": .02}))
        boxes = run.layout(job)["boxes"]
        self.assertEqual(boxes[0]["min"][0], 0)
        self.assertEqual(boxes[-1]["max"][0], 3)
        for a, b in zip(boxes, boxes[1:]):
            self.assertAlmostEqual(b["min"][0] - a["max"][0], .02)

    def test_bridge_carries_rails_on_both_sides(self):
        """A bridge stands its posts and rails on the front and back planes of the deck."""
        job = registry.normalize(dict(kind="modular", seed=17, part="bridge", width=3, height=2,
                                      depth=1, bays=2))
        posts = [b["min"][2] for b in run.layout(job)["boxes"] if b["node"].startswith("post")]
        self.assertEqual(sorted(set(posts)), [0, 1 - section(job)[0]])

    def test_window_frame_divides_the_opening(self):
        """Sill and header span the module, posts divide it into bays, and the reported
        opening is what each pane leaves."""
        job = registry.normalize(dict(kind="modular", seed=17, part="window", width=3, height=2,
                                      depth=1, bays=2, profile={"inset": .4}))
        report = run.layout(job)
        boxes = {b["node"]: b for b in report["boxes"]}
        self.assertEqual(boxes["sill"]["min"], [0, 0, 0])
        self.assertEqual(boxes["sill"]["max"], [3, section(job)[0], 1])
        self.assertEqual(sorted(k for k in boxes if k.startswith("post")), ["post0", "post1", "post2"])
        pane = boxes["pane0"]
        self.assertAlmostEqual(report["opening"][0], pane["max"][0] - pane["min"][0])
        self.assertAlmostEqual(report["opening"][1], pane["max"][1] - pane["min"][1])

    def test_door_frame_leaves_the_declared_clearance(self):
        """Jambs stand on the floor up to the header, the clearance is what they leave,
        and every leaf hangs from an alternating edge."""
        job = registry.normalize(dict(kind="modular", seed=17, part="door", width=3, height=2,
                                      depth=1, bays=3))
        report = run.layout(job)
        boxes = {b["node"]: b for b in report["boxes"]}
        self.assertEqual(boxes["left"]["min"], [0, 0, 0])
        self.assertEqual(boxes["right"]["min"], [3 - section(job)[0], 0, 0])
        self.assertEqual(boxes["left"]["max"][1], boxes["header"]["min"][1])
        self.assertAlmostEqual(report["clearance"][0], boxes["right"]["min"][0] - boxes["left"]["max"][0])
        self.assertAlmostEqual(report["clearance"][1], boxes["left"]["max"][1])
        for i in range(3):
            leaf = boxes[f"leaf{i}"]
            hinge = report["anchors"][f"hinge{i}"]
            self.assertAlmostEqual(hinge[0], leaf["min"][0] if i % 2 == 0 else leaf["max"][0])

    def test_stairs_climb_to_the_module_height(self):
        """Each bay adds one riser and one tread, and the last tread meets the top."""
        bays, height, depth = 8, 1.5, 2.2
        job = registry.normalize(dict(kind="modular", seed=17, part="stairs", width=1, height=height,
                                      depth=depth, bays=bays,
                                      profile={"inset": .03, "thickness": .04}))
        boxes = run.layout(job)["boxes"]
        treads = [b for b in boxes if b["node"].startswith("tread")]
        self.assertEqual(len(boxes), 2*bays)
        self.assertEqual(len(treads), bays)
        for i, tread in enumerate(treads):
            self.assertAlmostEqual(tread["max"][1], (i+1)*height/bays)
            self.assertAlmostEqual(tread["min"][2], i*depth/bays)
            self.assertAlmostEqual(tread["max"][2], (i+1)*depth/bays)

    def test_table_top_and_legs_fill_the_module(self):
        """The top spans the whole module and every leg stands under a corner plane."""
        width, height, depth, bays = .6, .4, .5, 2
        job = registry.normalize(dict(kind="modular", seed=17, part="table", width=width,
                                      height=height, depth=depth, bays=bays))
        t = section(job)[0]
        boxes = {b["node"]: b for b in run.layout(job)["boxes"]}
        self.assertEqual(boxes["top"]["min"], [0, height-t, 0])
        self.assertEqual(boxes["top"]["max"], [width, height, depth])
        legs = {k: b for k, b in boxes.items() if k.startswith("leg")}
        self.assertEqual(len(legs), 2*(bays+1))
        pitch = (width-t)/bays
        for i in range(bays+1):
            for j, z in enumerate((0, depth-t)):
                leg = legs[f"leg{i}_{j}"]
                self.assertEqual(leg["min"], [pitch*i, 0, z])
                self.assertEqual(leg["max"], [pitch*i+t, height-t, z+t])

    def test_chamfer_caps_the_cut_and_keeps_its_bounds(self):
        """A chamfer wider than 40% of an extent is capped, so the solid keeps exact bounds."""
        import numpy as np

        low, high = np.array([2., 2., 2.]), np.array([2.1, 2.1, 2.1])
        mesh = run.chamfer(low, high, np.full(3, 1.))
        capped = run.chamfer(low, high, (high-low)*.4)
        np.testing.assert_allclose(mesh.bounds, np.array([low, high]), atol=1e-9)
        self.assertAlmostEqual(mesh.volume, capped.volume)

    def test_wear_defaults_to_none(self):
        """A bevel with no wear cuts every box by the same width, exactly as wear: 0 does."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, _ = self.build(root/"plain", "wall", profile={"inset": .1, "bevel": .05})
            zero, _ = self.build(root/"zero", "wall", profile={"inset": .1, "bevel": .05, "wear": 0})
            self.assertEqual(plain.read_bytes(), zero.read_bytes())

    def test_wear_shortens_each_chamfer(self):
        """profile.wear shortens a box's three chamfer widths and never lengthens them."""
        import numpy as np

        def cuts(wear):
            job = registry.normalize(dict(kind="modular", seed=17, part="blocks", width=1, height=1,
                                          depth=1, bays=1,
                                          profile=dict(bevel=.05, wear=wear,
                                                       blocks=[["a", [0, 0, 0], [1, 1, 1]]])))
            registry.validate(job)
            _, _, mesh = next(iter(run.meshes(job, run.layout(job))))
            return [mesh.vertices[mesh.vertices[:, a] > 0, a].min() for a in range(3)]

        np.testing.assert_allclose(cuts(0), [.05, .05, .05])
        for cut in cuts(1):
            self.assertLess(cut, .05)

    def test_block_nodes_keep_their_own_names(self):
        """A blocks node takes its material from its own name, never a stripped role."""
        with tempfile.TemporaryDirectory() as tmp:
            _, data = self.build(Path(tmp)/"blocks", "blocks", width=2, bays=1,
                                 profile={"blocks": [["slab1", [0, 0, 0], [1, 2, 1]],
                                                     ["slab2", [1, 0, 0], [2, 2, 1]]]})
            self.assertEqual(data["material_ids"], {"slab1": "slab1", "slab2": "slab2"})

    def test_roof_courses_tile_the_depth(self):
        """Each roof course spans its own slice of the depth, front to back."""
        import trimesh as tm

        bays, depth = 2, 3
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.build(Path(tmp)/"roof", "roof", width=4, height=2, depth=depth, bays=bays)
            scene = tm.load_scene(path, process=False)
            for i in range(bays):
                for j in (0, 1):
                    mesh = scene.geometry[scene.graph[f"slope{i}_{j}"][1]]
                    self.assertAlmostEqual(mesh.bounds[0][2], i*depth/bays)
                    self.assertAlmostEqual(mesh.bounds[1][2], (i+1)*depth/bays)

    def test_gable_is_a_centred_triangle(self):
        """The gable's base spans the full width at the floor and its apex sits at the centre."""
        import numpy as np
        import trimesh as tm

        with tempfile.TemporaryDirectory() as tmp:
            path, _ = self.build(Path(tmp)/"gable", "gable", width=4, height=1.5, depth=.2, bays=1)
            verts = tm.load_scene(path, process=False).geometry["gable"].vertices
            base = verts[np.isclose(verts[:, 1], 0), 0]
            self.assertEqual(sorted(set(np.round(base, 6))), [0, 4])
            apex = verts[np.isclose(verts[:, 1], 1.5), 0]
            self.assertAlmostEqual(apex.min(), 2)
            self.assertAlmostEqual(apex.max(), 2)

    def test_hull_subdivisions_choose_the_detail(self):
        """profile.subdivisions sets how finely the hull is tessellated."""
        import trimesh as tm

        with tempfile.TemporaryDirectory() as tmp:
            counts = []
            for sub in (0, 1, 2):
                path, _ = self.build(Path(tmp)/f"h{sub}", "hull", bays=1,
                                     profile={"subdivisions": sub})
                scene = tm.load_scene(path, process=False)
                counts.append(sum(len(g.faces) for g in scene.geometry.values()))
            self.assertLess(counts[0], counts[1])
            self.assertLess(counts[1], counts[2])

    def test_roundness_blends_the_hull_toward_its_box(self):
        """roundness 0 fills the module's box and 1 keeps the sphere; unset means 1."""
        import trimesh as tm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            box, _ = self.build(root/"box", "hull", bays=1, profile={"subdivisions": 1, "roundness": 0})
            ball, _ = self.build(root/"ball", "hull", bays=1, profile={"subdivisions": 1, "roundness": 1})
            plain, _ = self.build(root/"plain", "hull", bays=1, profile={"subdivisions": 1})
            volumes = [tm.load_scene(p, process=False).geometry["hull"].volume for p in (box, ball)]
            self.assertGreater(volumes[0], volumes[1])
            self.assertEqual(plain.read_bytes(), ball.read_bytes())

    def test_extend_and_edit(self):
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            texture = root/"t.png"
            Image.new("RGB", (64, 32), "tan").save(texture)
            settings = dict(piece="partition", maps=[str(texture)],
                            materials={"panel": {"albedo": 0}, "post": {"color": "#655233"}})
            a, first = self.build(root/"a", "wall", grid=.25, texels_per_meter=128, **settings)
            b, second = self.build(root/"b", "window", kit=str(a.with_suffix(".json")))
            self.assertEqual(first["pieces"]["partition"], second["pieces"]["partition"])
            self.assertEqual(first["materials"]["panel"]["metres_per_repeat"], [.5, .25])
            settings["materials"]["panel"]["color"] = "#44aaff"
            c, third = self.build(root/"c", "wall", kit=str(b.with_suffix(".json")), **settings)
            self.assertEqual(second["pieces"]["window"], third["pieces"]["window"])
            self.assertEqual(third["grid"], .25)
            self.assertEqual(third["texels_per_meter"], 128)
            self.assertNotEqual(first["pieces"]["partition"]["sha256"], third["pieces"]["partition"]["sha256"])
            old, new = [glbcheck._parse_glb_container(p) for p in (a, c)]
            self.assertEqual(old[1], new[1])
            self.assertEqual(old[0]["meshes"], new[0]["meshes"])
            with self.assertRaisesRegex(ValueError, "grid"):
                self.build(root/"d", "door", kit=str(b.with_suffix(".json")), width=2.1)
            path, _ = self.build(root/"e", "trim", maps=[str(texture)], materials={
                "trim": {"albedo": 0, "normal": 0, "orm": 0, "band": [.25, .5]}})
            gltf, buf, _ = glbcheck._parse_glb_container(path)
            p = gltf["meshes"][0]["primitives"][0]
            uv = glbcheck._read_accessor_array(p["attributes"]["TEXCOORD_0"], gltf["accessors"],
                                               gltf["bufferViews"], [buf])
            np.testing.assert_array_equal(np.unique(uv[:, 1]), [.25, .5])
            Image.new("RGBA", (8, 8), (32, 64, 96, 128)).save(texture)
            sheet, _ = self.build(root/"f", "sheet", height=0, width=1, texels_per_meter=8,
                                  maps=[str(texture)], materials={"sheet": {"albedo": 0}})
            doc = glbcheck._parse_glb_container(sheet)[0]
            self.assertEqual(doc["materials"][0]["alphaMode"], "BLEND")
            self.assertTrue(doc["materials"][0]["doubleSided"])

    def test_bevel_gable_and_toon(self):
        import numpy as np
        import trimesh as tm

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain, _ = self.build(root/"plain", "wall", profile={"inset": .1})
            same, _ = self.build(root/"same", "wall", profile={"inset": .1, "bevel": 0})
            self.assertEqual(plain.read_bytes(), same.read_bytes())
            counts = {}
            for part, extra in (("door", {}), ("roof", {}), ("blocks", {"blocks": [["a", [0, 0, 0], [3, 2, 1]]]})):
                for seed in (3, 4):
                    path, data = self.build(root/f"{part}{seed}", part, seed=seed, bays=1 if part == "blocks" else 2,
                                            profile=dict(extra, bevel=.05, wear=.8))
                    topology = glbcheck.inspect_glb(path)["geometry"]["topology"]
                    self.assertEqual((topology["open_edges"], topology["nonmanifold_edges"]), (0, 0), part)
                    scene = tm.load_scene(path, process=False)
                    counts.setdefault(part, []).append(sum(len(g.faces) for g in scene.geometry.values()))
                    verts = np.vstack([g.vertices for g in scene.geometry.values()])
                    counts[part].append(verts.round(6).tobytes())
                # Chamfers add faces. Wear varies vertex positions between seeds.
                self.assertGreater(counts[part][0], 12)
                self.assertNotEqual(counts[part][1], counts[part][3])
            path, data = self.build(root/"gable", "gable", bays=1, width=4, height=1.5, depth=.2)
            self.assertEqual(data["anchors"]["ridge_front"], [2, 1.5, 0])
            path, _ = self.build(root/"toon", "wall", materials={"panel": {"color": "#c0a080", "shade": "#604050",
                                                                           "outline": .01, "toony": 1},
                                                                 "post": {"color": "#202020"}})
            doc = glbcheck._parse_glb_container(path)[0]
            toon = {m["name"]: m.get("extensions", {}).get("VRMC_materials_mtoon") for m in doc["materials"]}
            self.assertIsNone(toon["post"])
            self.assertEqual(toon["panel"]["outlineWidthMode"], "worldCoordinates")
            self.assertEqual(doc["extensionsUsed"], ["VRMC_materials_mtoon"])
            for bad in ({"bevel": -1}, {"wear": .5}, {"wear": 2, "bevel": .1}):
                with self.assertRaises(ValueError):
                    registry.validate(dict(kind="modular", part="wall", width=3, height=2, depth=1, profile=bad))
            for bad in ({"toony": 2}, {"outline": float("inf")}):
                with self.assertRaises(ValueError):
                    registry.validate(dict(kind="modular", part="wall", width=3, height=2, depth=1,
                                           materials={"panel": bad}))

    def test_invalid_settings(self):
        for edit in [dict(grid=.3), dict(materials={"floor": {"albedo": 0}}),
                     dict(materials={"floor": {"band": [.8, .7]}}), dict(part="sheet", profile={"rows": 0}),
                     dict(part="hull", profile={"roundness": -1}), dict(part="blocks", profile={"blocks": []})]:
            with self.assertRaises(ValueError):
                registry.validate({**dict(kind="modular", part="floor", width=1, depth=1, height=1), **edit})
