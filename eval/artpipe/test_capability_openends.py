"""A closed sleeve opens at its ends, keeps outside and colours, and gets a thin wall; wrong positions are refused."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.openends import plan, run


@unittest.skipUnless(Path(plan.needs({})["commands"][0]).is_file(), "needs ./art setup --tools fracture")
class OpenEnds(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def make(self, mesh, **step):
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.full((len(mesh.vertices), 2), .5), material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (8, 8), (180, 90, 40))))
        mesh.export(self.dir / "in.glb")
        path = run.run({"input": "in.glb", "ends": "both", "height": 0, "wall": 3, **step}, self.dir, lambda p: self.dir / p, None)
        return path, json.loads((self.dir / "openends.json").read_text())

    def tube(self, hollow=False):
        up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        if hollow:      # a closed double shell, the usual fault: hollow inside, lids on both ends
            outer, inner = trimesh.creation.cylinder(.05, .25, sections=64), trimesh.creation.cylinder(.045, .24, sections=64)
            inner.invert()
            return trimesh.util.concatenate([outer, inner]).apply_transform(up)
        return trimesh.creation.cylinder(.05, .25, sections=64).apply_transform(up)

    def test_drawn_neck_opens_only_the_front_and_top(self):
        # Closed top and open hem.
        from capabilities.fracture.run import manifold
        mf = manifold()
        outer = mf.Manifold.cube((.3, .2, .45), center=True)
        inner = mf.Manifold.cube((.28, .18, .45), center=True).translate((0, 0, -.01))
        raw = (outer - inner).to_mesh()
        mesh = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts)
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        guide = dict(rows=[[0, .3, .7], [.32, .5, .5]], depth=.7)
        path, info = self.make(mesh, ends="top", neckline=guide)
        self.assertTrue(run.measure({}, path)["open"])
        self.assertEqual(info["free_before"]["top"], 0)
        self.assertTrue(info["changed"])
        self.assertEqual(info["neckline"], guide)
        body = trimesh.load(self.dir / "surface.glb", force="mesh")
        self.assertTrue(body.is_watertight)
        self.assertEqual(body.euler_number, 0)
        with self.assertRaises(ValueError):
            plan.validate(dict(ends="both", neckline=guide))
        with self.assertRaises(ValueError):
            plan.validate(dict(ends="top", neckline=dict(depth=.8, rows=guide["rows"][::-1])))

    def test_a_solid_sleeve_becomes_a_tube(self):
        path, info = self.make(self.tube())
        self.assertEqual((info["free_before"], info["was_hollow"]), ({"top": 0, "bottom": 0}, False))
        self.assertTrue(run.measure({}, path)["open"])
        body = trimesh.load(self.dir / "surface.glb", force="mesh")
        body.merge_vertices()
        self.assertTrue(body.is_watertight)
        self.assertEqual(body.euler_number, 0)      # one tube
        tube = np.pi * (.05 ** 2 - .047 ** 2) * .25
        self.assertLess(abs(body.volume / tube - 1), .35)
        np.testing.assert_allclose(np.ptp(body.bounds, 0), [.1, .25, .1], atol=.002)
        scene = trimesh.load(path)
        self.assertEqual(scene.geometry["object"].visual.material.baseColorTexture.getpixel((1, 1))[:3], (180, 90, 40))
        self.assertIn("lining", scene.geometry)

    def test_every_outer_place_keeps_its_own_colour(self):
        """The texture coordinates are made from the place, so each kept point can be checked."""
        mesh = self.tube().subdivide()
        low, size = mesh.bounds[0], np.ptp(mesh.bounds, 0)
        mesh.visual = trimesh.visual.TextureVisuals(uv=((mesh.vertices - low) / size)[:, :2], material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (8, 8), (180, 90, 40))))
        mesh.export(self.dir / "in.glb")
        path = run.run({"input": "in.glb", "ends": "both", "height": 0, "wall": 3}, self.dir, lambda p: self.dir / p, None)
        outside = trimesh.load(path, process=False).geometry["object"]
        np.testing.assert_allclose(outside.visual.uv, ((outside.vertices - low) / size)[:, :2], atol=1e-3)

    def test_one_end_only(self):
        path, info = self.make(self.tube(), ends="top")
        body = trimesh.load(self.dir / "surface.glb", force="mesh")
        body.merge_vertices()
        self.assertEqual(body.euler_number, 2)      # a cup
        self.assertEqual(list(info["free"]), ["top"])

    def test_lids_of_a_hollow_sleeve_go_and_its_wall_stays(self):
        path, info = self.make(self.tube(hollow=True))
        self.assertTrue(info["was_hollow"])
        rim = trimesh.load(self.dir / "surface.glb", force="mesh")
        ring = rim.vertices[rim.vertices[:, 1] > .1245]      # the rim goes all the way round, without notches
        self.assertGreater(len(np.unique(np.round(np.arctan2(ring[:, 2], ring[:, 0]) / (np.pi / 8)))), 15)
        self.assertTrue(run.measure({}, path)["open"])
        (self.dir / "in.glb").write_bytes((self.dir / "surface.glb").read_bytes())
        run.run({"input": "in.glb", "ends": "both", "height": 0, "wall": 3}, self.dir, lambda p: self.dir / p, None)
        self.assertFalse(json.loads((self.dir / "openends.json").read_text())["changed"])      # open already

    def test_a_low_shoe_with_a_thick_sole_is_open_already(self):
        """Its empty room is smaller than its thick sole and toe; it was once hollowed out through sole and vamp."""
        from capabilities.fracture.run import manifold
        mf = manifold()
        block = lambda size, at: mf.Manifold.cube(size).translate(at)
        shoe = block([.09, .10, .28], [0, 0, 0]) - block([.066, .1, .13], [.012, .045, .012]) - block([.066, .03, .19], [.012, .045, .012])      # the room runs on under the vamp
        raw = shoe.to_mesh64()
        path, info = self.make(trimesh.Trimesh(np.asarray(raw.vert_properties)[:, :3], np.asarray(raw.tri_verts).astype(int), process=False), ends="top")
        self.assertFalse(info["changed"])
        self.assertGreater(info["free_before"]["top"], .5)
        after = trimesh.load(self.dir / "surface.glb", force="mesh")
        after.merge_vertices()
        self.assertEqual(after.euler_number, 2)
        self.assertAlmostEqual(after.volume, shoe.volume(), 6)

    def test_refusals(self):
        flat = trimesh.creation.box((.2, .002, .2))
        with self.assertRaisesRegex(ValueError, "no room for a limb"):
            self.make(flat)
        hole = self.tube()
        hole.update_faces(np.arange(len(hole.faces)) > 3)
        with self.assertRaisesRegex(ValueError, "not closed"):
            self.make(hole)


if __name__ == "__main__":
    unittest.main()
