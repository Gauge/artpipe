"""Part-edit commands on closed, named solids with known joints and seams."""

from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "tools/artpipe"),
    str(ROOT / "tools/artpipe/workbench/inside"),
]

import quads as q  # noqa: E402
from workbench import part_edit  # noqa: E402
from workbench.part_edit_scene import EditScene  # noqa: E402


class PartEdit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def model(self, filename, parts, looks=None):
        path = self.folder / filename
        q.write(path, parts, looks)
        return path

    def spec(self, filename, **rows):
        path = self.folder / filename
        path.write_text(json.dumps(rows))
        return path

    def run_edit(self, *args, code=0):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            result = part_edit.main([str(a) for a in args])
        self.assertEqual(result, code, stdout.getvalue())
        return json.loads(stdout.getvalue())

    def grain(self):
        x, y = np.meshgrid(np.arange(128), np.arange(128))
        rgb = np.stack((96 + y // 4, 54 + x // 6, 24 + y // 5), axis=2)
        Image.fromarray(rgb.astype("uint8")).save(self.folder / "color.png")
        Image.new("RGB", (128, 128), (255, 175, 0)).save(self.folder / "orm.png")
        Image.new("RGB", (128, 128), (128, 128, 255)).save(self.folder / "normal.png")
        return {"board": {"name": "wood", "maps": self.folder}}

    def test_add_working_pin_then_remove_and_heal_with_original_grain(self):
        source = self.model(
            "board.glb", {"board": q.block((20, 20, 10), (0, 0, 5))}, self.grain()
        )
        donor = self.model("donor.glb", {"plug": q.block((8, 8, 6), (0, 0, 3))})
        fingerprint = sha256(source.read_bytes()).hexdigest()
        joint = self.spec(
            "joint.json",
            joints={
                "peg": {
                    "at": [0, 0, 10],
                    "axis": [0, 0, 1],
                    "parent": "board",
                    "diameter_mm": 8,
                    "source": {"diameter_mm": 4},
                    "mate": {
                        "kind": "pin",
                        "radius": 2,
                        "depth": 5,
                        "engagement": 2,
                        "clearance": 0.2,
                    },
                }
            },
        )
        plan = self.spec(
            "apart.json",
            remove=[{"parts": ["knob"], "move_mm": [0, 0, 22]}],
            leave=["board"],
        )
        assembled = self.folder / "added.glb"
        result = self.run_edit(
            "add",
            source,
            donor,
            assembled,
            "--part",
            "knob",
            "--joint",
            "peg",
            "--spec",
            joint,
            "--apart",
            plan,
        )
        self.assertEqual(result["scale"], 2.0)
        self.assertEqual(result["apart"]["status"], "pass")
        looked = EditScene(assembled)
        self.assertEqual(looked.parent(looked.find("knob")), looked.find("board"))
        edits = {row["part"]: row for row in result["edited"]}
        self.assertTrue(edits["board"]["closed"])
        self.assertLess(edits["board"]["volume_mm3"], 3990)
        self.assertGreater(edits["knob"]["volume_change_mm3"], 30)

        keep = self.spec("keep.json", hosts=["board"])
        retained = self.folder / "retained.glb"
        self.run_edit("remove", assembled, retained, "--part", "knob", "--spec", keep)
        socket = EditScene(retained)
        self.assertAlmostEqual(
            part_edit.describe("board", socket.geometry(socket.find("board")))[
                "volume_mm3"
            ],
            edits["board"]["volume_mm3"],
            places=3,
        )
        heal = self.spec(
            "heal.json",
            edits=[
                {
                    "part": "board",
                    "mode": "fill",
                    "shape": {
                        "kind": "cylinder",
                        "at": [0, 0, 7.2],
                        "radius": 2.5,
                        "length": 5.6,
                    },
                    "appearance": {"donor": [5, 4, 10], "normal": [0, 0, 1]},
                }
            ],
        )
        healed = self.folder / "healed.glb"
        repair = self.run_edit(
            "remove", assembled, healed, "--part", "knob", "--spec", heal
        )
        self.assertAlmostEqual(repair["edited"][0]["volume_mm3"], 4000, places=2)
        restored = EditScene(healed)
        self.assertNotIn(
            "knob", [restored.nodes[i].get("name") for i in restored.active()]
        )
        patch = next(
            m for m in restored.doc["materials"] if m["name"] == "wood · continued"
        )
        tex = patch["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        self.assertGreater(np.std(np.asarray(restored.texture(tex))[:, :, 0]), 0.5)
        failed = self.run_edit(
            "remove",
            assembled,
            assembled,
            "--part",
            "knob",
            "--force",
            "--spec",
            keep,
            code=2,
        )
        self.assertIn("input paths", failed["why"])
        self.assertEqual(sha256(source.read_bytes()).hexdigest(), fingerprint)

    def test_replace_keeps_parent_and_child(self):
        source = self.model(
            "original.glb",
            {
                "root": q.block((20, 20, 6)),
                "part": q.block((4, 4, 2), (0, 0, 4)),
                "child": q.block((1, 1, 1), (0, 0, 5.5)),
            },
        )
        doc = EditScene(source)
        doc.doc["scenes"][0]["nodes"] = [0]
        doc.nodes[0]["children"] = [1]
        doc.nodes[1]["children"] = [2]
        nested = self.folder / "nested.glb"
        doc.write(nested)
        donor = self.model("piece.glb", {"other": q.block((7, 4, 3), (0, 0, 1.5))})
        donor_doc = EditScene(donor)
        original = donor_doc.geometry(0)[0]
        normal = original.attrs["NORMAL"]
        across = np.cross(normal, np.eye(3)[np.argmin(abs(normal), axis=-1)])
        original.attrs["TANGENT"] = np.concatenate(
            (across, np.ones((*across.shape[:2], 1))), axis=-1
        )
        donor_doc.set_mesh(0, [original])
        donor_doc.nodes[0]["scale"] = [-1, 1, 1]
        mirrored = self.folder / "mirrored.glb"
        donor_doc.write(mirrored)
        output = self.folder / "changed.glb"
        result = self.run_edit(
            "replace",
            nested,
            mirrored,
            output,
            "--part",
            "part",
            "--at",
            0,
            0,
            3,
            "--axis",
            0,
            0,
            1,
        )
        self.assertAlmostEqual(result["part"]["volume_mm3"], 84, places=3)
        asset = EditScene(output)
        self.assertEqual(asset.parent(asset.find("part")), asset.find("root"))
        self.assertEqual(asset.parent(asset.find("child")), asset.find("part"))
        tangents = asset.geometry(asset.find("part"))[0].attrs["TANGENT"]
        self.assertTrue(np.all(tangents[..., 3] == -1))
        expected = EditScene(mirrored).geometry(0)[0].attrs["TANGENT"]
        np.testing.assert_allclose(tangents, expected, atol=1e-6)

    def test_fit_bounds_seats_a_differently_shaped_cover(self):
        target = self.model("original.glb", {"cover": q.block((4, 5, 2), (0, 0, 4))})
        donor = self.model("donor.glb", {"lid": q.block((8, 7, 3), (0, 0, 15))})
        result = self.run_edit("replace", target, donor, self.folder / "fitted.glb",
                               "--part", "cover", "--fit-bounds")
        self.assertEqual(result["fit"]["status"], "pass")
        self.assertEqual(result["part"]["bounds_mm"], [[-2, -2.5, 3], [2, 2.5, 5]])

    def test_material_edit_does_not_touch_shared_mesh_or_binary_data(self):
        path = self.model("original.glb", {"body": q.block((4, 4, 4)),
                                          "piece": q.block((4, 4, 4), (8, 0, 0))})
        before = EditScene(path)
        before.nodes[before.find("piece")]["mesh"] = before.nodes[before.find("body")]["mesh"]
        source = self.folder / "shared.glb"
        before.write(source)
        material = {"baseColorFactor": [.1, .2, .3, 1], "metallicFactor": .7, "roughnessFactor": .25}
        spec = self.spec("finish.json", material=material)
        output = self.folder / "finish.glb"
        self.run_edit("material", source, output, "--part", "piece", "--spec", spec)
        after = EditScene(output)
        body = after.nodes[after.find("body")]["mesh"]
        piece = after.nodes[after.find("piece")]["mesh"]
        self.assertEqual(after.doc["meshes"][body], before.doc["meshes"][body])
        self.assertNotEqual(body, piece)
        changed = after.doc["meshes"][piece]["primitives"][0]
        self.assertEqual(after.doc["materials"][changed["material"]]["pbrMetallicRoughness"], material)
        self.assertEqual(after.buffer.data, before.buffer.data)

    def test_region_finish_retains_geometry_and_texture_bindings(self):
        source = self.model("textured.glb", {"board": q.block((12, 8, 10))}, self.grain())
        spec = self.spec("region.json", material={"roughnessFactor": .2},
                         region={"box_mm": [[-7, -5, 4], [7, 5, 6]]})
        output = self.folder / "refinished.glb"
        record = self.run_edit("material", source, output, "--part", "board", "--spec", spec)
        before, after = EditScene(source), EditScene(output)
        before_batch, = before.geometry(before.find("board"))
        ordinary, edited = after.geometry(after.find("board"))
        self.assertEqual(record["changed_triangles"], 2)
        self.assertTrue(np.allclose(edited.points[:, :, 2], 5))
        before_triangles = {tuple(face.ravel()) for face in before_batch.points}
        after_triangles = {tuple(face.ravel()) for batch in (ordinary, edited) for face in batch.points}
        self.assertEqual(before_triangles, after_triangles)
        source_look = before.doc["materials"][before_batch.material]
        edited_look = after.doc["materials"][edited.material]
        self.assertEqual(after.doc["materials"][ordinary.material], source_look)
        self.assertEqual(edited_look["normalTexture"], source_look["normalTexture"])
        self.assertEqual(edited_look["pbrMetallicRoughness"],
                         source_look["pbrMetallicRoughness"] | {"roughnessFactor": .2})
        for original, retained in zip(before.doc["images"], after.doc["images"], strict=True):
            self.assertEqual(before.view_bytes(original["bufferView"]), after.view_bytes(retained["bufferView"]))
        mesh = after.doc["meshes"][after.nodes[after.find("board")]["mesh"]]
        for primitive in mesh["primitives"]:
            for key, accessor in before.doc["meshes"][0]["primitives"][0]["attributes"].items():
                np.testing.assert_array_equal(before.read(accessor), after.read(primitive["attributes"][key]))

    def test_reveal_clones_maps_without_changing_closed_geometry(self):
        source = self.model(
            "painted.glb",
            {"board": q.block((40, 20, 10)), "fitting": q.block((4, 4, 2), (0, 0, 6))},
            self.grain(),
        )
        settings = self.spec(
            "reveal.json",
            hosts=["board"],
            edits=[
                {
                    "part": "board",
                    "mode": "reveal",
                    "shape": {"kind": "box", "at": [0, 0, 5], "size": [8, 8, 4]},
                    "appearance": {"clone_offset": [7, 0, 0], "feather_mm": 2},
                }
            ],
        )
        destination = self.folder / "revealed.glb"
        result = self.run_edit(
            "remove", source, destination, "--part", "fitting", "--spec", settings
        )
        changed = result["edited"][0]
        self.assertTrue(changed["closed"])
        self.assertGreater(changed["continued_texels"], 0)
        self.assertEqual(changed["volume_change_mm3"], 0)
        original, edited = EditScene(source), EditScene(destination)
        old = original.geometry(original.find("board"))[0]
        new = edited.geometry(edited.find("board"))[0]
        np.testing.assert_allclose(old.points, new.points, atol=1e-6)
        np.testing.assert_allclose(old.attrs["TEXCOORD_0"], new.attrs["TEXCOORD_0"])

        def color(scene, batch):
            look = scene.doc["materials"][batch.material]["pbrMetallicRoughness"]
            return scene.texture(look["baseColorTexture"]["index"]).convert("RGB")

        delta = np.any(
            np.asarray(color(original, old)) != np.asarray(color(edited, new)), axis=-1
        )
        self.assertGreater(delta.sum(), 0)
        self.assertLess(delta.sum(), delta.size // 10)

    def test_split_loose_and_explicit_closed_cutter(self):
        source = self.model(
            "blocks.glb",
            {
                "left": q.block((10, 10, 10), (-6, 0, 0)),
                "right": q.block((10, 10, 10), (6, 0, 0)),
            },
        )
        asset = EditScene(source)
        asset.set_mesh(0, asset.geometry(0) + asset.geometry(1))
        asset.remove_mesh(1)
        joined = self.folder / "joined.glb"
        asset.write(joined)
        output = self.folder / "loose.glb"
        names = self.spec("loose.json", names=["left_part", "right_part"])
        result = self.run_edit(
            "split", joined, output, "--by", "loose", "--spec", names
        )
        self.assertEqual(
            [p["part"] for p in result["parts"]], ["left_part", "right_part"]
        )
        for piece in result["parts"]:
            self.assertTrue(piece["closed"])
            self.assertAlmostEqual(piece["volume_mm3"], 1000, places=3)
        spec = self.spec(
            "cutter.json",
            cuts=[{"shape": {"kind": "box", "at": [-1, 0, 0], "size": [10, 16, 16]}}],
        )
        cut = self.run_edit(
            "split",
            source,
            self.folder / "cut.glb",
            "--part",
            "left",
            "--by",
            "cut",
            "--spec",
            spec,
        )
        for half in cut["parts"]:
            self.assertTrue(half["closed"])
            self.assertAlmostEqual(half["volume_mm3"], 500, places=3)

    def test_remove_preserves_a_surviving_static_morph(self):
        base = self.model("two.glb", {"lid": q.block((4, 4, 2)),
                                      "body": q.block((6, 8, 4), (0, 0, -3))})
        asset = EditScene(base)
        node = asset.find("body")
        mesh = asset.doc["meshes"][asset.nodes[node]["mesh"]]
        primitive = mesh["primitives"][0]
        offsets = np.zeros_like(asset.read(primitive["attributes"]["POSITION"]))
        offsets[:, 1] = .003
        primitive["targets"] = [{"POSITION": asset.accessor(offsets, bounds=True)}]
        mesh["weights"] = [.8]
        source, output = self.folder / "morphed.glb", self.folder / "body only.glb"
        asset.buffer.write(source, asset.doc)

        self.run_edit("remove", source, output, "--part", "lid")
        edited = EditScene(output)
        mesh = edited.doc["meshes"][edited.nodes[edited.find("body")]["mesh"]]
        self.assertEqual(mesh["weights"], [.8])
        accessor = mesh["primitives"][0]["targets"][0]["POSITION"]
        np.testing.assert_array_equal(edited.read(accessor), offsets)

    def test_remove_preserves_sparse_data_on_a_surviving_part(self):
        base = self.model("two.glb", {"lid": q.block((4, 4, 2)),
                                      "body": q.block((6, 8, 4), (0, 0, -3))})
        asset = EditScene(base)
        mesh = asset.doc["meshes"][asset.nodes[asset.find("body")]["mesh"]]
        attr = mesh["primitives"][0]["attributes"]["TEXCOORD_0"]
        index_bytes = bytes([1])
        value_bytes = np.array([.25, .75], dtype="<f4").tobytes()
        asset.doc["accessors"][attr]["sparse"] = {
            "count": 1,
            "indices": {"bufferView": asset.buffer.append(index_bytes), "componentType": 5121},
            "values": {"bufferView": asset.buffer.append(value_bytes)},
        }
        source, output = self.folder / "sparse.glb", self.folder / "body.glb"
        asset.buffer.write(source, asset.doc)

        self.run_edit("remove", source, output, "--part", "lid")
        edited = EditScene(output)
        mesh = edited.doc["meshes"][edited.nodes[edited.find("body")]["mesh"]]
        attr = mesh["primitives"][0]["attributes"]["TEXCOORD_0"]
        sparse = edited.doc["accessors"][attr]["sparse"]
        self.assertEqual(edited.view_bytes(sparse["indices"]["bufferView"]), index_bytes)
        self.assertEqual(edited.view_bytes(sparse["values"]["bufferView"]), value_bytes)

    def test_remove_support_preserves_child_and_rejects_open_host(self):
        source = self.model(
            "three.glb",
            {
                "platform": q.block((24, 18, 3)),
                "post": q.block((3, 3, 10), (0, 0, 6.5)),
                "lamp": q.block((5, 5, 2), (0, 0, 12.5)),
            },
        )
        original = EditScene(source)
        original.doc["scenes"][0]["nodes"] = [0, 1]
        original.nodes[1]["children"] = [2]
        original.nodes[1]["translation"] = [0.003, 0, 0]
        hinged = self.folder / "hinged.glb"
        original.write(hinged)
        before = EditScene(hinged).geometry(2)[0].points
        fingerprint = sha256(hinged.read_bytes()).digest()
        output = self.folder / "no-post.glb"
        result = self.run_edit("remove", hinged, output, "--part", "post")
        self.assertTrue(any("child parts: lamp" in note for note in result["notes"]))
        edited = EditScene(output)
        self.assertNotIn("mesh", edited.nodes[edited.find("post", mesh=False)])
        np.testing.assert_array_equal(
            edited.geometry(edited.find("lamp"))[0].points, before
        )
        self.assertEqual(sha256(hinged.read_bytes()).digest(), fingerprint)

        candidate = EditScene(hinged)
        platform = candidate.geometry(0)[0]
        candidate.set_mesh(0, [platform.take(np.arange(1, len(platform.points)))])
        opened = self.folder / "open.glb"
        candidate.write(opened)
        plan = self.spec("hosts.json", hosts=["platform"])
        failed = self.folder / "would-be-open.glb"
        result = self.run_edit(
            "remove", opened, failed, "--part", "post", "--spec", plan, code=2
        )
        self.assertIn("platform' is open", result["why"])
        self.assertFalse(failed.exists())

    def test_split_with_curved_cutter_keeps_inputs(self):
        source = self.model("stone.glb", {"slab": q.block((20, 20, 6))})
        cutter = self.model(
            "cutter.glb",
            {"punch": q.turned([(0, -5), (6, -5), (6, 5), (0, 5)], count=36)},
        )
        plan = self.spec(
            "curved.json",
            cuts=[{"shape": {"kind": "mesh", "path": cutter.name, "part": "punch"}}],
        )
        before = [sha256(path.read_bytes()).digest() for path in (source, cutter, plan)]
        output = self.folder / "split.glb"
        result = self.run_edit("split", source, output, "--by", "cut", "--spec", plan)
        parts = result["parts"]
        self.assertEqual(len(parts), 2)
        self.assertTrue(all(part["closed"] for part in parts))
        self.assertAlmostEqual(sum(p["volume_mm3"] for p in parts), 2400, places=2)
        self.assertGreater(min(p["triangles"] for p in parts), 72)
        for path, fingerprint in zip((source, cutter, plan), before):
            result = self.run_edit(
                "split", source, path, "--by", "cut", "--spec", plan, "--force", code=2
            )
            self.assertIn("input paths", result["why"])
            self.assertEqual(sha256(path.read_bytes()).digest(), fingerprint)

    def test_cut_keeps_a_sealed_void_or_names_the_void_it_crosses(self):
        outer = q.block((20, 20, 20))
        cavity = q.flipped(q.block((4, 4, 4), at=(-4, 0, 0)))
        source = self.model("hollow.glb", {"body": q.joined(outer, cavity)})
        cuts = (
            {"plane": {"at": [3, 0, 0], "normal": [1, 0, 0]}},
            {"shape": {"kind": "box", "at": [-5, 0, 0], "size": [16, 22, 22]}},
        )
        for index, cut in enumerate(cuts):
            with self.subTest(cut=cut):
                plan = self.spec("cut.json", cuts=[cut])
                output = self.folder / f"kept-{index}.glb"
                outcome = self.run_edit("split", source, output, "--by", "cut", "--spec", plan)
                self.assertEqual(len(outcome["parts"]), 2)
                self.assertAlmostEqual(sum(part["volume_mm3"] for part in outcome["parts"]), 8000 - 64, places=3)
                result = EditScene(output)
                inward = []
                for node in result.active():
                    if "mesh" in result.nodes[node]:
                        faces = np.concatenate([batch.points for batch in result.geometry(node)])
                        shells = part_edit.whole(faces).split()
                        inward.extend((shell, shells) for shell in shells if shell.volume < 0)
                (negative, enclosing), = inward
                outer_shell, = [shell for shell in enclosing if shell.volume > 0]
                self.assertTrue((outer_shell.bounds[0] < negative.bounds[0]).all())
                self.assertTrue((outer_shell.bounds[1] > negative.bounds[1]).all())
                self.assertAlmostEqual(negative.volume, -64, places=3)
                np.testing.assert_allclose(negative.bounds, [[-6, -2, -2], [-2, 2, 2]], atol=1e-5)

        plane = {"plane": {"at": [-4, 0, 0], "normal": [1, 0, 0]}}
        cutter = {"shape": {"kind": "box", "at": [-8, 0, 0], "size": [8, 22, 22]}}
        for index, sequence in enumerate(([plane], [cutter], [cuts[0], plane])):
            with self.subTest(cuts=sequence):
                plan = self.spec("through.json", cuts=sequence)
                output = self.folder / f"refused-{index}.glb"
                result = self.run_edit("split", source, output, "--by", "cut", "--spec", plan, code=2)
                self.assertIn(f"cut {len(sequence)} opens or crosses sealed void 1", result["why"])
                self.assertIn("body:", result["why"])
                self.assertIn("[-4.0, 0.0, 0.0] mm", result["why"])
                self.assertFalse(output.exists())

    def test_oblique_split_uses_one_patch_shared_by_both_sides(self):
        source = self.model(
            "board.glb", {"board": q.block((200, 150, 20))}, self.grain()
        )
        plan = self.spec(
            "plane.json", cuts=[{"plane": {"at": [0, 0, 0], "normal": [1, 2, 4]}}]
        )
        output = self.folder / "split.glb"
        result = self.run_edit("split", source, output, "--by", "cut", "--spec", plan)
        scene = EditScene(output)
        charts = []
        for row in result["parts"]:
            cut = next(
                batch
                for batch in scene.geometry(scene.find(row["part"]))
                if scene.doc["materials"][batch.material]["name"] == "wood · continued"
            )
            uv = cut.attrs["TEXCOORD_0"].reshape(-1, 2)
            self.assertTrue(np.all((uv >= 0) & (uv <= 1)))
            charts.append(
                dict(zip(map(tuple, cut.points.reshape(-1, 3)), map(tuple, uv)))
            )
        self.assertEqual(charts[0], charts[1])
        material = scene.doc["materials"][cut.material]
        texture = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        sampler = scene.doc["textures"][texture]["sampler"]
        self.assertEqual(scene.doc["samplers"][sampler]["wrapS"], 33071)
        patch = np.asarray(scene.texture(texture)).astype(int)
        self.assertTrue((np.diff(patch[..., 1], axis=1) >= 0).all())
        self.assertTrue((np.diff(patch[..., 0], axis=0) >= 0).all())

    def test_selected_sharp_and_material_seams(self):
        source = self.model(
            "lathed.glb",
            {"piece": q.turned([(0, -8), (7, -8), (7, 0), (2, 1), (2, 8), (0, 8)])},
        )
        item = EditScene(source)
        body = item.geometry(0)[0]
        top = body.points[:, :, 2].mean(axis=1) > 0
        first = body.take(np.flatnonzero(~top))
        second = body.take(np.flatnonzero(top))
        second.material = item.add_material({"name": "cap"})
        item.set_mesh(0, [first, second])
        colored = self.folder / "border.glb"
        item.write(colored)
        for method, model in (("material", colored), ("sharp", source)):
            with self.subTest(method=method):
                result = self.run_edit("suggest", model, "--by", method)
                seam = next(
                    seam["id"]
                    for seam in result["seams"]
                    if "normal" in seam and abs(seam["at"][2]) < 0.01
                )
                failed = self.run_edit(
                    "split",
                    model,
                    self.folder / "missing-seam.glb",
                    "--by",
                    method,
                    code=2,
                )
                self.assertIn("choose one or more seam IDs", failed["why"])
                split = self.run_edit(
                    "split",
                    model,
                    self.folder / (method + ".glb"),
                    "--by",
                    method,
                    "--seam",
                    seam,
                )
                self.assertTrue(all(p["closed"] for p in split["parts"]))
                self.assertEqual(len(split["parts"]), 2)


if __name__ == "__main__":
    unittest.main()
