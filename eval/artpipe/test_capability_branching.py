import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import glbcheck
import registry
from capabilities.branching import run


class BranchingTests(unittest.TestCase):
    def test_parent_and_taper(self):
        import numpy as np

        for seed in [13, 42]:
            job = registry.normalize(dict(kind="branching", seed=seed, count=3, distance_px=24))
            pts, parents, radii, _ = run.skeleton(job, np.random.default_rng(seed))
            self.assertEqual(len(pts), len(parents)+1)
            self.assertTrue(np.all(radii > 0))
            for child, parent in enumerate(parents, 1):
                self.assertLess(parent, child)
                self.assertGreater(np.linalg.norm(pts[child]-pts[parent]), 0)
                self.assertLessEqual(radii[child], radii[parent])
            job.update(guide=[[0, 0, 0], [1, .5, 0]], targets=[[1, 1, 1]])
            pts, parents, _, _ = run.skeleton(job, np.random.default_rng(seed))
            self.assertTrue(np.array_equal(pts[-1], job["targets"][0]))
            self.assertEqual(parents[-2], 1)

    def test_replace_card(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), "tan").save(root/"bark.png")
            step = registry.normalize(dict(kind="branching", seed=51, count=2, distance_px=32,
                                           texels_per_meter=48, bark=str(root/"bark.png")))

            def make(name, **options):
                dest = root/name
                dest.mkdir()
                job = dict(step, **options)
                registry.validate(job)
                path = run.run(job, dest, Path, None)
                self.assertTrue(run.measure(job, path)["connected"])
                doc, buf, _ = glbcheck._parse_glb_container(path)
                info = json.loads(path.with_suffix(".json").read_text())
                parts = {}
                for mesh in doc["meshes"]:
                    prim = mesh["primitives"][0]
                    mat = doc["materials"][prim["material"]]
                    self.assertEqual(info["material_ids"][mesh["name"]], mat["name"])
                    if mat["name"] == "branch":
                        self.assertIn("TEXCOORD_0", prim["attributes"])
                    elif options:
                        self.assertTrue(mat["doubleSided"])
                        self.assertEqual(mat["alphaMode"], "MASK")
                    attrs = [*prim["attributes"].values(), prim["indices"]]
                    parts[mesh["name"]] = [glbcheck._read_accessor_array(
                        i, doc["accessors"], doc["bufferViews"], [buf]).tobytes() for i in attrs]
                return info, parts, path.read_bytes(), (dest/"distance.png").read_bytes()

            base = make("solid")
            card = root/"leaf.png"
            src = Image.new("RGBA", (16, 16), "green")
            src.save(card)
            first = make("leaf", foliage=str(card))
            src.paste((0, 0, 0, 0), (0, 0, 14, 14))
            src.save(card)
            second = make("edit", foliage=str(card))
            self.assertEqual(first[0]["branches"], second[0]["branches"])
            self.assertEqual(first[1], second[1])
            self.assertNotEqual(first[2], second[2])
            self.assertNotEqual(first[3], second[3])
            for node, arrays in base[1].items():
                if node.startswith("branch_"):
                    self.assertEqual(arrays, second[1][node])
            Image.new("RGBA", (8, 8)).save(card)
            with self.assertRaisesRegex(ValueError, "alpha cutoff"):
                make("empty", foliage=str(card))

    def test_mixed_kit(self):
        from capabilities.modular import run as modular
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("plant", "roof", "edit"):
                (root/name).mkdir()
            plant = registry.normalize(dict(kind="branching", seed=17, count=1, piece="sapling",
                                            grid=.2, texels_per_meter=64))
            path = run.run(plant, root/"plant", Path, None)
            self.assertTrue(run.measure(plant, path)["connected"])
            roof = registry.normalize(dict(kind="modular", seed=18, part="roof", width=4, height=2, depth=3,
                                           kit=str(path.with_suffix(".json"))))
            frame = modular.run(roof, root/"roof", Path, None)
            source = json.loads(frame.with_suffix(".json").read_text())
            edit = dict(plant, kit=str(frame.with_suffix(".json")), leaf_radius=.24)
            del edit["grid"], edit["texels_per_meter"]
            changed = run.run(edit, root/"edit", Path, None)
            report = json.loads(changed.with_suffix(".json").read_text())
            self.assertEqual((report["grid"], report["texels_per_meter"]), (.2, 64))
            self.assertEqual(report["pieces"]["roof"], source["pieces"]["roof"])
            self.assertNotEqual(report["pieces"]["sapling"]["sha256"], source["pieces"]["sapling"]["sha256"])
            with self.assertRaisesRegex(ValueError, "must match"):
                run.run(dict(edit, grid=.1), root/"edit", Path, None)


class BranchingContractTests(unittest.TestCase):
    """Pin the growth arithmetic, the exported materials and the distant silhouette."""

    def plant(self, root, name, **options):
        import trimesh
        step = registry.normalize(dict(kind="branching", seed=51, count=1, distance_px=32, **options))
        dest = root/name
        dest.mkdir()
        path = run.run(step, dest, Path, None)
        doc, buffer, _ = glbcheck._parse_glb_container(path)
        return dict(step=step, dest=dest, report=json.loads(path.with_suffix(".json").read_text()),
                    doc=doc, buffer=buffer, scene=trimesh.load_scene(path, process=False))

    def geometry(self, plant, node):
        return plant["scene"].geometry[plant["scene"].graph[node][1]]

    def test_targets_and_guides_keep_their_stem_and_order(self):
        import numpy as np
        for height in (3., 2.5):
            targets = [[.6, 1.9, 0], [-.5, 2.2, .3]]
            job = registry.normalize(dict(kind="branching", seed=13, targets=targets, height=height))
            points, parents, radii, leafy = run.skeleton(job, np.random.default_rng(13))
            with self.subTest(height=height):
                self.assertEqual(points[:6].tolist(), [[0., height*i/5, 0.] for i in range(6)])
                self.assertEqual(points[[7, 9]].tolist(), targets)
                self.assertEqual(sorted(leafy), [5, 7, 9])
                self.assertEqual(radii[0], .08*max(height, 2)/3)
                self.assertLess(radii[7], .35*radii[0])

    def test_growth_follows_the_pinned_seed(self):
        import numpy as np
        for shape in ("tree", "conifer", "bush"):
            job = registry.normalize(dict(kind="branching", seed=13, shape=shape))
            first, again, other = (run.skeleton(job, np.random.default_rng(seed))[0] for seed in (13, 13, 14))
            np.testing.assert_array_equal(first, again)
            self.assertFalse(first.shape == other.shape and np.allclose(first, other))

    def fill(self, path, top=1.):
        """Share of the outline around the upper part of both views that the plant covers."""
        import numpy as np
        from PIL import Image
        from scipy.spatial import ConvexHull
        both = np.asarray(Image.open(path)) > 0
        size, shares = both.shape[0], []
        for view in (both[:, :size], both[:, size:]):
            y, x = np.nonzero(view[:int(size*top)])
            corners = np.concatenate([np.column_stack((x+a, y+b)) for a in (0, 1) for b in (0, 1)])
            shares.append(len(x) / ConvexHull(corners).volume)
        return min(shares)

    def grown(self, root, name, **options):
        dest = root/name
        dest.mkdir()
        step = registry.normalize(dict(kind="branching", distance_px=96, **options))
        registry.validate(step)
        path = run.run(step, dest, Path, None)
        self.assertTrue(run.measure(step, path)["connected"])
        return dest, json.loads(path.with_suffix(".json").read_text()), run.measure(step, path)

    def test_crowns_are_closed_and_bare_only_on_request(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in (3, 58):
                for name, top, options in (("tree", .6, dict(height=6, spread=2)), ("bush", 1, dict(height=1.2, spread=.8)),
                                           ("conifer", 1, dict(height=6, spread=1.6, shape="conifer")),
                                           ("light", .6, dict(height=6, spread=2, max_triangles=1500))):
                    dest, report, _ = self.grown(root, f"{name}{seed}", seed=seed, **options)
                    with self.subTest(name=name, seed=seed):
                        self.assertGreater(self.fill(dest/"distance.png", top), dict(conifer=.7, light=.75).get(name, .8))
                        self.assertAlmostEqual(report["size"][1], options["height"], delta=.15*options["height"])
                dest, dead, _ = self.grown(root, f"dead{seed}", seed=seed, height=6, spread=2, leaves=0)
                self.assertEqual((dead["clusters"], [r for r in dead["branches"] if "leaves" in r]), (0, []))
                self.assertLess(self.fill(dest/"distance.png", .6), .5)
                sparse = self.grown(root, f"sparse{seed}", seed=seed, height=6, spread=2, leaves=.3)[1]
                self.assertTrue(10 < sparse["clusters"] < 45, sparse["clusters"])

    def test_clusters_differ_and_a_trunk_widens_at_the_foot(self):
        import numpy as np
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            dest, report, _ = self.grown(Path(tmp), "tree", seed=9, height=5, spread=1.8)
            scene = trimesh.load_scene(dest/"plant.glb", process=False)
            part = lambda node: scene.geometry[scene.graph[node][1]]
            leaves = [part(r["leaves"]) for r in report["branches"] if "leaves" in r]
            sizes = np.array([np.linalg.norm(m.extents) for m in leaves])
            tone = np.array([np.asarray(m.visual.vertex_attributes["color"])[:, 1].mean() for m in leaves])
            self.assertGreater(sizes.max()/sizes.min(), 1.4)
            self.assertGreater(tone.max()/tone.min(), 1.4)
            for m in leaves[:5]:
                self.assertTrue(m.volume > 0)                    # faces look outward
            foot, row = np.asarray(part("branch_1").vertices), report["branches"][0]
            axis = np.subtract(row["end"], row["pivot"])
            along = foot @ axis / (axis @ axis)
            wide = np.linalg.norm(foot - np.outer(along, axis), axis=1)
            self.assertGreater(wide[along < .01].max(), 1.4*wide[along > .45].max())

    def test_a_plant_of_a_few_centimetres_keeps_all_its_wood(self):
        with tempfile.TemporaryDirectory() as tmp:
            for shape in ("tree", "conifer", "bush"):
                _, report, measured = self.grown(Path(tmp), shape, seed=4, shape=shape, height=.05, spread=.02)
                self.assertEqual(measured["triangles"], report["triangles"])

    def test_a_bush_branches_at_the_ground(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, report, _ = self.grown(Path(tmp), "bush", seed=4, height=1, spread=.8)
            self.assertEqual(report["shape"], "bush")
            self.assertGreaterEqual(sum(r["parent"] == 0 for r in report["branches"]), 4)

    def test_triangle_budget_is_kept_or_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for shape in ("tree", "conifer", "bush"):
                for budget in (900, 3000, 30000):
                    _, report, measured = self.grown(root, f"{shape}{budget}", seed=5, shape=shape, max_triangles=budget)
                    self.assertLessEqual(measured["triangles"], budget)
                    self.assertEqual(measured["triangles"], report["triangles"])
            with self.assertRaisesRegex(ValueError, "needs at least"):
                self.grown(root, "none", seed=5, max_triangles=20)
        for bad in (dict(guide=[[0, 0, 0], [0, 1, 0]], shape="tree"), dict(targets=[[1, 1, 1]], shape="bush")):
            with self.assertRaises(ValueError):
                registry.validate(registry.normalize(dict(kind="branching", **bad)))

    def test_trunk_and_shoots_taper_without_steps(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            step = registry.normalize(dict(kind="branching", seed=8, count=30, height=5, spread=1.5))
            plant = json.loads(run.run(step, Path(tmp), Path, None).with_suffix(".json").read_text())
            import trimesh
            scene = trimesh.load_scene(Path(tmp)/"plant.glb", process=False)
            base, end = {}, {}
            for row in plant["branches"]:
                v = np.asarray(scene.geometry[scene.graph[row["node"]][1]].vertices)
                pivot, tip = np.asarray(row["pivot"]), np.asarray(row["end"])
                axis = (tip-pivot)/np.linalg.norm(tip-pivot)
                along = (v-pivot) @ axis
                off = np.linalg.norm(v-pivot-np.outer(along, axis), axis=1)
                base[row["id"]] = off[along < along.max()/2].max()
                end[row["id"]] = off[along > along.max()/2].max()
            trunk = [end[i] for i in range(1, 8)]
            self.assertTrue(all(b < .97*a for a, b in zip(trunk, trunk[1:])), trunk)
            thickest = {}
            for row in plant["branches"]:
                thickest[row["parent"]] = max(thickest.get(row["parent"], 0), base[row["id"]])
                self.assertLess(end[row["id"]], base[row["id"]])
            for parent, radius in thickest.items():
                if parent:
                    self.assertAlmostEqual(radius, end[parent], delta=1e-5)

    def test_wood_and_leaves_follow_the_size_of_the_plant(self):
        small, tall, given = (run.proportions(registry.normalize(dict(kind="branching", shape="tree", **o))) for o in (
            dict(height=1, spread=.4), dict(height=8, spread=3.2), dict(height=8, leaf_radius=.1, radius=.2)))
        self.assertAlmostEqual(tall[0]/small[0], 8)
        self.assertAlmostEqual(tall[1]/small[1], 8)
        self.assertEqual(given, (.2, .1))

    def test_target_on_an_existing_joint_is_rejected(self):
        import numpy as np
        job = registry.normalize(dict(kind="branching", seed=13, count=1))
        job["targets"] = [[0., 0., 0.]]
        with self.assertRaisesRegex(ValueError, "coincides"):
            run.skeleton(job, np.random.default_rng(13))

    def test_limbs_stay_inside_the_base_radius(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            plant = self.plant(Path(tmp), "plant")
            for row in plant["report"]["branches"]:
                vertices = np.asarray(self.geometry(plant, row["node"]).vertices)
                pivot, end = np.asarray(row["pivot"]), np.asarray(row["end"])
                axis = end - pivot
                along = np.clip((vertices-pivot) @ axis, 0., axis @ axis)/(axis @ axis)
                spread = np.linalg.norm(vertices-(pivot+np.outer(along, axis)), axis=1)
                with self.subTest(branch=row["id"]):
                    self.assertLessEqual(float(spread.max()), (1.55 if row["id"] == 1 else 1)*run.proportions(plant["step"])[0] + 1e-6)

    def test_leaf_colours_stay_green_and_opaque(self):
        with tempfile.TemporaryDirectory() as tmp:
            plant = self.plant(Path(tmp), "plant")
            for mesh in plant["doc"]["meshes"]:
                primitive = mesh["primitives"][0]
                if "COLOR_0" not in primitive["attributes"]:
                    continue
                colors = glbcheck._read_accessor_array(primitive["attributes"]["COLOR_0"], plant["doc"]["accessors"],
                                                       plant["doc"]["bufferViews"], [plant["buffer"]])
                for red, green, blue, alpha in colors:
                    self.assertEqual(int(alpha), 255)
                    self.assertGreater(int(green), 1.3*max(int(red), int(blue)))

    def test_branch_material_is_dielectric_under_its_bark(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plain = self.plant(root, "plain")
            wood = next(mat for mat in plain["doc"]["materials"] if mat["name"] == "branch")
            self.assertEqual(wood["pbrMetallicRoughness"]["metallicFactor"], 0.)
            self.assertEqual(wood["pbrMetallicRoughness"]["baseColorFactor"], [41/255, 24/255, 12/255, 1.])
            Image.new("RGB", (8, 8), (20, 100, 60)).save(root/"bark.png")
            coated = self.plant(root, "coated", bark=str(root/"bark.png"))
            bark = next(mat for mat in coated["doc"]["materials"] if mat["name"] == "branch")
            self.assertEqual(bark["pbrMetallicRoughness"]["metallicFactor"], 0.)
            self.assertIn("baseColorTexture", bark["pbrMetallicRoughness"])
            self.assertNotIn("baseColorFactor", bark["pbrMetallicRoughness"])

    def test_foliage_materials_stay_dielectric(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (16, 16), "green").save(root/"leaf.png")
            cards = self.plant(root, "cards", foliage=str(root/"leaf.png"))
            leaf = next(mat for mat in cards["doc"]["materials"] if mat["name"] == "foliage")
            self.assertEqual((leaf["alphaMode"], leaf["alphaCutoff"], leaf["doubleSided"]), ("MASK", .5, True))
            self.assertEqual(leaf["pbrMetallicRoughness"]["metallicFactor"], 0.)
            solid = self.plant(root, "solid")
            neutral = next(mat for mat in solid["doc"]["materials"] if mat["name"] == "foliage")
            self.assertEqual(neutral["pbrMetallicRoughness"], {"metallicFactor": 0})

    def test_export_keeps_normals(self):
        with tempfile.TemporaryDirectory() as tmp:
            plant = self.plant(Path(tmp), "plant")
            for mesh in plant["doc"]["meshes"]:
                self.assertIn("NORMAL", mesh["primitives"][0]["attributes"])

    def test_root_anchor_names_the_first_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = self.plant(Path(tmp), "plant")["report"]
            self.assertEqual(report["anchors"], {"root": report["root"]})
            self.assertEqual(report["root"], report["branches"][0]["pivot"])
            self.assertEqual(report["root"], [0., 0., 0.])

    def test_alpha_at_the_cutoff_counts_as_visible(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGBA", (16, 16), (0, 200, 0, 128)).save(root/"cut.png")
            Image.new("RGBA", (16, 16), (0, 200, 0, 255)).save(root/"opaque.png")
            edge = self.plant(root, "edge", foliage=str(root/"cut.png"))
            solid = self.plant(root, "solid", foliage=str(root/"opaque.png"))
            self.assertEqual((edge["dest"]/"distance.png").read_bytes(),
                             (solid["dest"]/"distance.png").read_bytes())

    def test_foliage_without_alpha_is_fully_opaque(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (16, 16), (0, 200, 0)).save(root/"flat.png")
            Image.new("RGBA", (16, 16), (0, 200, 0, 255)).save(root/"opaque.png")
            flat = self.plant(root, "flat", foliage=str(root/"flat.png"))
            solid = self.plant(root, "solid", foliage=str(root/"opaque.png"))
            self.assertEqual((flat["dest"]/"distance.png").read_bytes(),
                             (solid["dest"]/"distance.png").read_bytes())

    def test_bark_uvs_use_a_square_reference_tile(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            plant = self.plant(Path(tmp), "plant")
            for row in plant["report"]["branches"]:
                uv = np.asarray(self.geometry(plant, row["node"]).visual.uv)
                length = float(np.linalg.norm(np.asarray(row["end"])-np.asarray(row["pivot"])))
                with self.subTest(branch=row["id"]):
                    self.assertAlmostEqual(float(uv[:, 1].max()),
                                           length*plant["report"]["texels_per_meter"]/512, delta=1e-6)

    def test_silhouette_covers_every_solid_in_the_file(self):
        import numpy as np
        import trimesh
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            plant = self.plant(Path(tmp), "plant")
            solids = trimesh.util.concatenate([self.geometry(plant, node)
                                               for node in plant["scene"].graph.nodes_geometry])
            preview, _ = run.silhouette(solids, plant["step"]["distance_px"])
            # The file stores 32-bit positions, so a few pixels may round the other way.
            different = np.asarray(preview) != np.asarray(Image.open(plant["dest"]/"distance.png"))
            self.assertLess(different.sum(), 5)
