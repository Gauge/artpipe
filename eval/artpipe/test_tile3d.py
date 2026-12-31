"""Tile geometry, Artpipe delivery, and a Blender bake."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import contract
import glbcheck
import main
import spatial
import tile3d


TILES = [{"tile": 1, "role": "wall"}, 0,
         {"tile": 3, "role": "edge", "direction": "south"}, {"tile": 2, "role": "ramp"}]


def atlas(path, w=16, h=16, margin=0, spacing=0):
    image = Image.new("RGBA", (2 * (w+margin) + spacing, 2 * (h+margin) + spacing))
    for i, color in enumerate(["#238541", "#aa2a20", "#2057d8", "#c79026"]):
        x = margin + (i % 2) * (w + spacing)
        y = margin + (i // 2) * (h + spacing)
        image.paste(color, (x, y, x+w, y+h))
        for j in range(0, w, 4):
            image.putpixel((x+j, y+1), (240, 240, 240, 255))
    image.save(path)


def read_array(doc, binary, index):
    return glbcheck._read_accessor_array(index, doc["accessors"], doc["bufferViews"], [binary])


class TileTests(unittest.TestCase):
    def setUp(self):
        temp = ROOT / "data/artpipe/tmp"
        temp.mkdir(exist_ok=True, parents=True)
        project = tempfile.TemporaryDirectory(dir=temp)
        self.addCleanup(project.cleanup)
        self.root = Path(project.name)
        self.folder = self.root / "tiles"
        self.source = self.root / "input.png"
        atlas(self.source)
        self.job = {"input": str(self.source.relative_to(ROOT)), "tiles": TILES, "seed": 17}

    def compile(self, **options):
        source = self.source.read_bytes()
        step = dict(self.job, kind="tile3d", id="level", **options)
        glb = tile3d.tile3d(step, self.folder, main.local, None)
        expected = {"tileset.glb", "atlas.png", "tile3d.json"}
        self.assertEqual({p.name for p in self.folder.iterdir()}, expected)
        self.assertEqual(set(contract.outputs(step, {})), expected | {""})
        run = Mock()
        run.done = {step["id"]: {}}
        run.verified.side_effect = lambda name, leaf=glb.name: self.folder / leaf
        self.assertCountEqual([p.name for p in main.Run.delivery(run, step)], expected)
        self.assertEqual(source, self.source.read_bytes())
        # Stair treads share edges between touching boxes. For these tile
        # assemblies, audit the complete GLB and faces.
        stairs = step.get("ramp_style") == "stairs"
        report = glbcheck.inspect_glb(glb, check_quality=not stairs)
        if stairs:
            self.assertGreater(report["geometry"]["topology"]["checked_primitives"], 0)
        self.assertTrue(report["ok"])
        self.assertTrue(report["self_contained"]["ok"])
        self.assertEqual(report["geometry"]["topology"]["degenerate_triangles"], 0)
        self.meta = json.loads((self.folder / "tile3d.json").read_text())
        self.doc, self.blob, _ = glbcheck._parse_glb_container(glb)
        return glb

    def test_atlas_that_does_not_fit_names_the_grid_that_does(self):
        for size, tile, grid in (((288, 135), 16, "margin 0 and spacing 1"), ((692, 692), 21, "margin 2 and spacing 2")):
            with self.assertRaisesRegex(ValueError, grid):
                tile3d.validate({"tiles": [0], "tile_size": tile}, size)

    def test_glb_and_density(self):
        glb = self.compile(pixels_per_unit=8, wall_height=3, collider="trimesh")
        original = {p.name: p.read_bytes() for p in glb.parent.iterdir()}
        self.compile(pixels_per_unit=8, wall_height=3, collider="trimesh")
        for leaf, contents in original.items():
            self.assertEqual((self.folder / leaf).read_bytes(), contents)
        doc = self.doc
        sampler = doc["samplers"][doc["textures"][0]["sampler"]]
        self.assertEqual((sampler["magFilter"], sampler["minFilter"]), (9728, 9728))
        self.assertEqual(self.meta["cell_size"], [2, 3, 2])
        self.assertEqual(len(self.meta["items"]), 4)
        self.assertEqual([len(s["nodes"]) for s in doc["scenes"]], [4, 4])
        collision_names = {doc["nodes"][i]["name"] for i in doc["scenes"][1]["nodes"]}
        self.assertEqual(len(collision_names), 4)
        self.assertTrue(all(n.endswith("-colonly") for n in collision_names))
        for i, node_id in enumerate(doc["scenes"][0]["nodes"]):
            node = doc["nodes"][node_id]
            self.assertEqual(node["translation"], [2*i, 0, 0])
            self.assertEqual(node["mesh"], self.meta["items"][i]["mesh"])
        for item in self.meta["items"]:
            self.assertTrue(doc["meshes"][item["collision_mesh"]]["name"].endswith("-colonly"))
            prim, = doc["meshes"][item["mesh"]]["primitives"]
            attrs = {name: read_array(doc, self.blob, i) for name, i in prim["attributes"].items()}
            pos, normal = attrs["POSITION"], attrs["NORMAL"]
            uv = attrs["TEXCOORD_0"] * 32
            tile = item["tile"]
            origin = np.array([tile % 2, tile // 2]) * 16
            self.assertTrue(np.all((uv >= origin) & (uv <= origin + 16)))
            # Every quad retains the same texel density, including cropped repeats.
            for delta in (1, 3):
                length = np.linalg.norm(pos[delta::4] - pos[::4], axis=1)
                texels = np.linalg.norm(uv[delta::4] - uv[::4], axis=1)
                np.testing.assert_allclose(texels, length * 8, atol=2e-6)
            a, b, c = pos[::4], pos[1::4], pos[2::4]
            self.assertTrue(np.all(np.sum(np.cross(b-a, c-a) * normal[::4], axis=1) > 0))
            if item["role"] == "ramp":
                np.testing.assert_allclose(np.unique(pos[:, 1]), [0, 6/np.sqrt(13), 3])
                self.assertTrue(np.all(normal[:, 1:] > 0))

    def test_padded_rectangular_stairs_and_box(self):
        atlas(self.source, 12, 8, margin=1, spacing=2)
        opts = dict(tile_size=[12, 8], pixels_per_unit=8, margin=1, spacing=2,
                    tiles=[{"tile": 2, "role": "ramp", "direction": "east"}])
        self.compile(**opts, ramp_style="stairs", stair_count=3, texture_filter="linear", collider="box")
        self.assertEqual(self.meta["cell_size"], [1.5, 1, 1])
        self.assertEqual(self.doc["samplers"][0]["minFilter"], 9729)
        self.assertEqual(self.doc["materials"][0]["alphaMode"], "MASK")
        prim = self.doc["meshes"][0]["primitives"][0]
        uv = read_array(self.doc, self.blob, prim["attributes"]["TEXCOORD_0"]) * [28, 20]
        self.assertTrue(np.all(uv >= [1.49999, 11.49999]))
        self.assertTrue(np.all(uv <= [12.50001, 18.50001]))
        pos = read_array(self.doc, self.blob, prim["attributes"]["POSITION"])
        np.testing.assert_allclose(pos.min(0), [-.75, 0, -.5])
        np.testing.assert_allclose(pos.max(0), [.75, 1, .5])
        self.assertEqual(min(pos[pos[:, 0] == .75, 1]), 1)
        self.compile(**opts)
        self.assertEqual(len(self.doc["scenes"]), 1)

    def test_plan_and_validation(self):
        info = main.plan(dict(self.job, goal="tile3d"))
        self.assertEqual(info["needs"], ["cpu"])
        self.assertEqual(main.steer.runtime_packages(info["steps"]), ["PIL", "numpy"])
        self.assertEqual(set(contract.describe()["tile3d"]["defaults"]), set(tile3d.DEFAULTS))
        for option in ({"tile_size": 14}, {"wall_height": -1}, {"pixels_per_unit": True},
                       {"ramp_style": "slide"}, {"collider": "bad"}, {"texture_filter": "auto"},
                       {"margin": -1}, {"spacing": .5}, {"stair_count": 0}, {"extra": None}):
            with self.subTest(option=option), self.assertRaises(ValueError):
                main.validate(dict(self.job, goal="tile3d", **option))
        for tiles in ([], [0, 0], [None], [4], [-1], [True], [{"tile": 0, "role": "bad"}],
                      [{"tile": 1, "direction": "down"}], [{"tile": 0, "elevation": 1}],
                      [{"tile": 0, "floor": 0}], [{"tile": 0, "role": "edge", "floor": 4}]):
            with self.subTest(tiles=tiles), self.assertRaises(ValueError):
                main.plan(dict(self.job, goal="tile3d", tiles=tiles))
        steps = [{"kind": "atlas", "id": "atlas", "frames": [self.job["input"]], "padding": 0},
                 dict(self.job, kind="tile3d", id="level", input="@atlas"),
                 {"kind": "glbcheck", "id": "check", "input": "@level/tileset.glb"}]
        main.validate({"steps": steps})
        with self.assertRaisesRegex(ValueError, "static"):
            main.validate({"steps": steps + [{"kind": "dirsprite", "id": "b", "input": "@level", "require_animation": True}]})

    def test_blender_isometric(self):
        try:
            cmd = capacity.blender_command()
            if len(cmd) > 1 and subprocess.run([cmd[0], "info", "org.blender.Blender"],
                                               capture_output=True, timeout=300).returncode:
                self.skipTest("Blender Flatpak unavailable")
        except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
            self.skipTest(f"Blender unavailable: {exc}")
        path = self.compile(collider="trimesh")
        bake = self.root / "bake"
        bake.mkdir()
        with patch.object(spatial, "ROOT", self.root):
            spatial.bake({"kind": "dirsprite", "directions": 1, "size": 256, "samples": 4, "angle": 45,
                          "elevation": 35.26439, "seed": 17, "preview": False}, bake, path)
        with Image.open(bake / "clips/00/00/frames/0000.png") as image:
            red, green, blue, alpha = np.asarray(image, dtype=float).transpose(2, 0, 1)
        for name, c, a, b in (("floor", green, red, blue), ("wall", red, green, blue),
                              ("ramp", blue, red, green)):
            region = (alpha > 250) & (c > 1.4 * a) & (c > 1.4 * b)
            self.assertGreater(region.sum(), 500, name)


if __name__ == "__main__":
    unittest.main()
