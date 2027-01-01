"""Regression cases for reviewed split orders and generated surfaces."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_workbench_parts import turned
from workbench import ballots, complete, membrane, parts3d, separate, uncover
from workbench.part_edit_scene import Batch
from workbench.regroup import some_triangles


class Faces(SimpleNamespace):
    def __len__(self):
        return len(self.area)


class PartReview(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def order(self, tool, **fields):
        path = self.root / "order.json"
        path.write_text(json.dumps({"model": "model.glb", **fields}))
        return tool.read_order(path)

    def test_single_name_and_phrase_are_not_lists_of_characters(self):
        self.assertEqual(self.order(separate, parts="lid", nodes="pot")["parts"], {"lid": ["lid"]})
        split = self.order(separate, parts=[{"name": "lid", "words": "round top"}], nodes="pot")
        self.assertEqual((split["parts"], split["nodes"]), ({"lid": ["round top"]}, ["pot"]))
        self.assertEqual(self.order(complete, without="small knob")["without"], ["small knob"])
        with self.assertRaisesRegex(ValueError, "reserved"):
            self.order(separate, parts=["lid"], rest="lid")

    def test_equal_masks_keep_both_hypotheses(self):
        both, pixels = np.ones((4, 2)), np.ones(4)
        np.testing.assert_array_equal(ballots.unnest(both, np.array([.8, .8]), pixels), both)
        self.assertFalse(ballots.unnest(both, np.array([.9, .5]), pixels)[:, 1].any())

    def test_repeated_camera_and_mask_on_a_different_part_do_not_count(self):
        hit = ballots.Ballot(np.array([0, 1]), np.ones(2), np.full(2, 120),
                             np.array([[1., 0.], [0., 0.]]), np.ones(2))
        self.assertEqual(separate.view_support([hit, hit], [(0, 0), (360, 0)], np.array([0, 1]), [[0], [1]]), [1, 0])
        self.assertEqual(separate.view_support([hit, hit], [(0, 0), (90, 0)], np.array([0, 1]), [[0], [1]]), [2, 0])

    def test_point_only_prompt_is_sent_only_to_the_named_view(self):
        split = self.order(separate, parts=[{"name": "lid", "points": [[1, 3, 5]]}])
        unnamed = self.order(separate, parts=[{"points": [[1, 3, 5]]}])
        self.assertEqual(unnamed["points"], {"part_1": {1: [[3, 5]]}})
        output = self.root / "asks"
        picture = np.zeros((12, 12, 4), dtype=np.uint8)
        received = []

        def fake(batches, **_):
            received.extend(batches)
            return [{"parts": []} for _ in batches]

        self.assertEqual(split["parts"], {"lid": []})
        self.assertEqual(separate.masks([picture, picture], split["parts"], output, segmenter=fake,
                                        points={1: {"lid": split["points"]["lid"][1]}}), [{}, {}])
        self.assertEqual([row["parts"] for row in received], [{"lid": {"points": [[3, 5]], "singular": True}}])

    def test_order_can_pair_rims_that_were_open_before(self):
        turned(self.root / "model.glb")
        order = self.order(complete, holes={"1": {"way": "bridge", "with": 2}})
        scene = parts3d.EditScene(self.root / "model.glb")
        node = scene.find("thing")
        _, _, _, batch = next(iter(parts3d.Whole(self.root / "model.glb").batches))
        keep = ~((batch.points[:, :, 2].min(1) >= 20 - 1e-4) & (batch.points[:, :, 2].max(1) <= 30 + 1e-4))
        self.assertLess(keep.sum(), len(keep))
        scene.set_mesh(node, [Batch(batch.points[keep], {k: a[keep] for k, a in batch.attrs.items()}, batch.material)])
        scene.write(self.root / "gap.glb")
        whole = parts3d.Whole(self.root / "gap.glb")
        kept, _ = complete.plan(order, whole)
        self.assertEqual([(hole.way, hole.partner.number) for hole in kept], [("bridge", 2), ("bridge", 1)])
        points, faces, rim, _ = complete.sheet_for(whole, kept, False, whole.tri)
        self.assertGreater(len(points), len(rim))
        complete.fits(whole, kept[0], points, faces, rim, kept)

    def test_loft_carries_corners_even_with_differently_sampled_rims(self):
        a = np.array([[0., 0., 0.], [3., 0., 0.], [4., 0., 0.],
                      [4., 2., 0.], [0., 2., 0.], [0., 1.5, 0.]])
        b = np.array([[0., 0., 8.], [4., 0., 8.], [4., 1., 8.], [4., 2., 8.],
                      [1., 2., 8.], [0., 2., 8.]]) + [1., 0., 0.]
        points, _, _ = membrane.loft(a, b[::-1], np.array([0., 0., 1.]),
                                     lambda _, at, chord: chord, 4, 12)
        inside = points[len(a) + len(b):]
        x = inside[:, 0] - inside[:, 2] / 8
        y = inside[:, 1]
        error = np.minimum.reduce((abs(x), abs(x - 4), abs(y), abs(y - 2)))
        self.assertLess(error.max(), 1e-8)

    def test_sleeve_chart_selects_the_inner_skin_when_the_faces_point_in(self):
        outside = np.array([[[4., 0., 0.], [4., 1., 0.], [4., 0., 2.]]])
        inside = outside[:, ::-1]
        for row, sign in ((outside, 1), (inside, -1)):
            chart = complete.Chart(row, np.array([0., 0., 1.]), np.zeros(3))
            self.assertEqual(chart.radial_side, sign)
            self.assertEqual(np.sign(chart.place(row)[1]).tolist(), [[sign] * 3])
            self.assertGreater(chart.radial(np.array([[4., 0., 0.]]))[0, 0] * sign, .99)

    def test_weak_name_does_not_become_a_cut_part_and_unseen_keeps_a_name(self):
        (self.root / "model.glb").write_bytes(b"synthetic")
        order = self.order(separate, parts=["body", "handle"], unsure="best")
        folder = Path(order["out"])
        folder.mkdir()
        (folder / "proposal.json").write_text(json.dumps({
            "model_sha256": parts3d.file_hash(order["model"]), "names": ["body", "handle"],
            "selection": separate.selection(order), "not_found": ["handle"],
        }))
        np.savez(folder / "proposal.npz", label=np.array([0, 1, 1]), patch=np.arange(3),
                 unsure=np.array([False, False, True]), hidden=np.array([False, False, True]))
        model = Faces(area=np.ones(3), centre=np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]]))
        labels, names, _, _ = separate.decided(order, folder, model)
        self.assertEqual([names[i] for i in labels], ["body", "unsure", "body"])

    def test_unseen_detached_surface_stays_unsure_even_when_tiny(self):
        (self.root / "model.glb").write_bytes(b"synthetic")
        order = self.order(separate, parts="lid")
        whole = Faces(area=np.array([1., .0001]), pairs=np.empty((0, 2), int), centre=np.zeros((2, 3)),
                      points=np.zeros((2, 3)), shell=np.zeros(2, int), check_opaque=lambda: None)
        with (patch.object(parts3d, "Whole", return_value=whole), patch.object(parts3d, "Eye", return_value=SimpleNamespace(order=np.arange(2))),
              patch.object(parts3d, "cameras", return_value=[]), patch.object(separate, "masks", return_value=[]),
              patch.object(separate, "save_views"),
              patch.object(separate, "face_colour"), patch.object(separate, "apart"), patch.object(separate, "sheet"), patch.object(ballots, "questions", return_value=[]),
              patch.object(separate, "name_all", return_value=(np.array([0, 0]), np.array([.9, 0.]),
                                                              np.array([False, True]), np.zeros((2, 1))))):
            separate.propose(order)
        with np.load(Path(order["out"]) / "proposal.npz") as proposal:
            np.testing.assert_array_equal(proposal["unsure"], [False, True])

    def test_switching_to_an_equal_size_node_requires_a_new_proposal(self):
        turned(self.root / "model.glb")
        order = self.order(separate, parts=["lid"], nodes=["thing"])
        folder = Path(order["out"])
        whole = parts3d.Whole(order["model"])
        label = np.zeros(len(whole), int)
        folder.mkdir()
        np.savez(folder / "proposal.npz", label=label, patch=label, unsure=label.astype(bool))
        (folder / "proposal.json").write_text(json.dumps({
            "model_sha256": hashlib.sha256(whole.path.read_bytes()).hexdigest(), "names": ["lid"],
            "selection": {"parts": {"lid": ["lid"]}, "rest": "rest", "nodes": ["thing"],
                          "views": [list(v) for v in separate.VIEWS], "engine": "sam3",
                          "border": separate.STIFF, "doubt": separate.DOUBT, "closer": 2},
        }))
        separate.decided(order, folder, whole)
        for changed in ({**order, "nodes": ["other"]}, {**order, "parts": {"lid": ["a different phrase"]}}):
            with self.assertRaisesRegex(ValueError, "run separate.py propose again"):
                separate.decided(changed, folder, whole)

    def test_explicit_patch_is_protected_from_automatic_trimming(self):
        label = np.array([0, 1, 1])
        patch_ids = np.array([0, 1, 2])
        whole = SimpleNamespace(area=np.ones(3))
        with patch.object(separate, "join_specks", return_value=label), patch.object(
            separate, "trim_lips", return_value=(np.array([1, 0, 1]), 2 / 3)
        ):
            got, moved = separate.clean_border(whole, label, patch_ids, {0}, unsure_label=1)
        np.testing.assert_array_equal(got, label)
        self.assertEqual(moved, 0)

    def test_duplicate_open_sheets_do_not_prove_a_cut(self):
        turned(self.root / "model.glb", open_top=True)
        scene = parts3d.EditScene(self.root / "model.glb")
        first = scene.find("thing")
        other = scene.add_node("copy")
        scene.nodes[other]["mesh"] = scene.nodes[first]["mesh"]
        scene.write(self.root / "sheets.glb")
        holes = complete.find_holes(parts3d.Whole(self.root / "sheets.glb"))
        self.assertEqual([h.way for h in holes], ["open", "open"])

    def test_three_shared_sides_do_not_close_the_fourth(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        square = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]])
        scene.set_mesh(scene.find("thing"), [Batch(square[[[0, 1, 2], [0, 2, 3]]], {}, None)])
        sides = [np.stack((square[i + 1], square[i], square[i] + [0, 0, 10])) for i in range(3)]
        scene.set_mesh(scene.add_node("side"), [Batch(np.stack(sides), {}, None)])
        scene.write(self.root / "partial.glb")
        whole = parts3d.Whole(self.root / "partial.glb")
        holes = complete.find_holes(whole)
        floor = next(h for h in holes if whole.names[h.node] == "thing")
        self.assertEqual(floor.way, "open")
        self.assertIn("only part", floor.why)

    def test_mesh_with_two_nodes_of_the_same_name_is_ambiguous(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        first = scene.find("thing")
        other = scene.add_node("other")
        scene.nodes[other].update(name="thing", mesh=scene.nodes[first]["mesh"])
        scene.write(self.root / "duplicates.glb")
        with self.assertRaisesRegex(ValueError, "same mesh name.*thing"):
            parts3d.Whole(self.root / "duplicates.glb")

    def test_transparent_primitive_is_rejected_before_visibility_claims(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        prim = scene.doc["meshes"][scene.nodes[scene.find("thing")]["mesh"]]["primitives"][0]
        prim["material"] = scene.add_material({"name": "glass", "alphaMode": "BLEND"})
        scene.write(self.root / "glass.glb")
        with self.assertRaisesRegex(ValueError, "glass.*transparent"):
            complete.load(self.order(complete, model="glass.glb"))

    def test_paint_uses_each_materials_texture_address_modes(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        scene.doc["samplers"].extend([{"wrapS": 33071}, {"wrapS": 33648}])
        image = Image.fromarray(np.array([[[255, 0, 0], [0, 0, 255]]], np.uint8))
        batches = []
        for coord, sampler in ((1.25, 0), (-.25, 1)):
            info = {"index": scene.add_texture(image, sampler)}
            material = scene.add_material({"pbrMetallicRoughness": {"baseColorTexture": info}})
            batches.append(Batch(np.zeros((1, 3, 3)), {"TEXCOORD_0": np.tile([coord, .5], (1, 3, 1))}, material))
        colours = complete.Paint(scene, batches).read(np.array([0, 1]), np.full((2, 3), 1 / 3))
        np.testing.assert_allclose(colours[:, :3], [[0, 0, 1], [1, 0, 0]], atol=1e-6)

    def test_added_cap_preserves_the_old_primitives_and_shared_texture(self):
        turned(self.root / "model.glb", open_top=True)
        scene = parts3d.EditScene(self.root / "model.glb")
        node = scene.find("thing")
        mesh = scene.doc["meshes"][scene.nodes[node]["mesh"]]
        prim = mesh["primitives"][0]
        count = len(scene.geometry(node)[0].points)
        rows = [some_triangles(scene, prim, np.arange(first, count, 2)) for first in range(2)]
        material = scene.doc["materials"][rows[0]["material"]]
        pbr = material["pbrMetallicRoughness"]
        rows[1]["material"] = scene.add_material({**material, "pbrMetallicRoughness": {**pbr, "roughnessFactor": .2}})
        mesh["primitives"] = rows
        scene.write(self.root / "multi.glb")
        order = self.order(complete, model="multi.glb", holes={"1": "flat"})
        with patch.object(complete, "views"):
            answer = complete.fill(order)
        before = parts3d.Whole(self.root / "multi.glb")
        after = parts3d.Whole(self.root / "multi_complete" / answer["result"])
        self.assertEqual(answer["open_edges"], {"thing": 0})
        self.assertEqual(len(after.batches), 3)
        for original, kept in zip(before.batches, after.batches):
            old, new = original[-1], kept[-1]
            np.testing.assert_array_equal(old.points, new.points)
            np.testing.assert_array_equal(old.attrs["TEXCOORD_0"], new.attrs["TEXCOORD_0"])
            old_pbr = before.scene.doc["materials"][old.material]["pbrMetallicRoughness"]
            new_pbr = after.scene.doc["materials"][new.material]["pbrMetallicRoughness"]
            self.assertEqual(old_pbr, new_pbr)
            index = old_pbr["baseColorTexture"]["index"]
            self.assertEqual(before.scene.texture(index).tobytes(), after.scene.texture(index).tobytes())

    def test_numbered_fill_cannot_use_a_sheet_for_a_different_crop(self):
        turned(self.root / "model.glb", open_top=True)
        order = self.order(complete)
        with patch.object(complete, "picture_of_holes"):
            complete.propose(order)
        changed = self.order(complete, holes={"1": "flat"}, cut_out=[
            {"part": "thing", "triangles": [{"first": 0, "count": 5}]}])
        with patch.object(complete, "views"), self.assertRaisesRegex(ValueError, "run complete.py propose again"):
            complete.fill(changed)

    def test_fill_does_not_replace_a_file_created_while_drawing(self):
        turned(self.root / "model.glb")
        out = self.root / "result"
        target = out / "complete.png"

        def draw(before, after, order, path, *args):
            target.write_bytes(b"someone else's picture")
            path.write_bytes(b"new render")

        with patch.object(complete, "views", draw), self.assertRaisesRegex(ValueError, "complete.png"):
            complete.fill(self.order(complete, out="result"))
        self.assertEqual(target.read_bytes(), b"someone else's picture")
        self.assertEqual(list(out.iterdir()), [target])

    def test_reproposal_updates_the_changed_model_but_preserves_unrelated_files(self):
        source = self.root / "model.glb"
        out = self.root / "proposal"
        turned(source, open_top=True)
        first = complete.propose(self.order(complete, out="proposal"))
        self.assertTrue(first["holes"])
        keep = out / "keep.txt"
        keep.write_bytes(b"original")
        turned(self.root / "new.glb")
        cut = [{"part": "thing", "triangles": [{"first": 0, "count": 1}]}]
        changed = self.order(complete, model="new.glb", out="proposal", cut_out=cut, flaps="keep")
        second = complete.propose(changed)
        self.assertNotEqual(first["selection"], second["selection"])
        self.assertEqual(json.loads((out / "holes.json").read_text())["selection"], second["selection"])
        complete.propose(changed)
        self.assertEqual(keep.read_bytes(), b"original")
        with self.assertRaisesRegex(ValueError, "before_proposal.glb"):
            complete.propose(self.order(complete, model="proposal/before_proposal.glb", out="proposal", cut_out=cut))
        with self.assertRaisesRegex(ValueError, "holes.png"):
            complete.propose(self.order(complete, out="proposal", pictures={"1": "proposal/holes.png"}))
        (out / "holes.png").write_bytes(b"hand edited")
        before = (out / "holes.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "holes.png"):
            complete.propose(changed)
        self.assertEqual((out / "holes.png").read_bytes(), b"hand edited")
        self.assertEqual((out / "holes.json").read_bytes(), before)

    def test_older_numbered_proposal_can_be_used_when_no_part_was_removed(self):
        turned(self.root / "model.glb", open_top=True)
        order = self.order(complete, flaps="keep")
        with patch.object(complete, "picture_of_holes"):
            proposal = complete.propose(order)
        number = str(proposal["holes"][0]["hole"])
        fill = self.order(complete, flaps="remove", holes={number: "flat"})
        with patch.object(complete, "views"):
            answer = complete.fill(fill)
            self.assertEqual(answer["open_edges"], {"thing": 0})
            proposal["selection"].pop("flaps")
            old = self.root / "old"
            old.mkdir()
            (old / "holes.json").write_text(json.dumps(proposal))
            answer = complete.fill({**fill, "out": str(old)})
        self.assertEqual(answer["open_edges"], {"thing": 0})

    def test_generated_face_must_meet_the_rim_in_opposite_directions(self):
        rim = np.array([0, 1, 2])
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        good = np.array([[2, 1, 0]])
        complete.check_sheet(points, good, [rim])
        with self.assertRaisesRegex(ValueError, "rim|surface"):
            complete.check_sheet(points, good[:, ::-1], [rim])
        with self.assertRaisesRegex(ValueError, "rim|surface"):
            complete.check_sheet(points, np.repeat(good, 2, axis=0), [rim])

    def test_single_triangle_cannot_be_closed_by_doubling_its_face(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        scene.set_mesh(scene.find("thing"), [Batch(np.array([[[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]]]), {}, None)])
        scene.write(self.root / "triangle.glb")
        with patch.object(complete, "views"), self.assertRaisesRegex(ValueError, "doubles a face"):
            complete.fill(self.order(complete, model="triangle.glb", holes={"1": "flat"}))

    def test_cut_out_joined_to_an_existing_opening_stays_open(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        square = np.array([[0., 0., 0.], [10., 0., 0.], [10., 10., 0.], [0., 10., 0.]])
        scene.set_mesh(scene.find("thing"), [Batch(square[[[0, 1, 2], [0, 2, 3]]], {}, None)])
        scene.write(self.root / "open.glb")
        order = self.order(complete, model="open.glb", cut_out=[{"part": "thing", "triangles": [{"first": 1, "count": 1}]}])
        with patch.object(complete, "picture_of_holes"):
            proposal = complete.propose(order)
        self.assertEqual([h["way"] for h in proposal["holes"]], ["open"])

    def test_welding_does_not_collapse_a_valid_small_model(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        node = scene.find("thing")
        scene.nodes[node]["scale"] = [1e-7] * 3
        scene.write(self.root / "small.glb")
        whole = parts3d.Whole(self.root / "small.glb")
        self.assertEqual(len(np.unique(whole.faces[0])), 3)
        self.assertGreater(len(whole.edges), 100)

    def test_repaint_leaves_unselected_staying_meshes_in_the_visibility_test(self):
        turned(self.root / "model.glb")
        scene = parts3d.EditScene(self.root / "model.glb")
        first = scene.find("thing")
        for name in ("guard", "removed"):
            node = scene.add_node(name)
            scene.nodes[node]["mesh"] = scene.nodes[first]["mesh"]
        scene.write(self.root / "assembly.glb")
        order = self.order(complete, model="assembly.glb", parts="thing", without="removed", repaint="uncovered")
        whole = complete.load(order)
        with patch.object(parts3d, "Eye"), patch.object(uncover, "Seen") as seen:
            seen.return_value.hidden = np.zeros(len(whole), bool)
            uncover.repaint(order, whole, self.root, [first])
        self.assertEqual([whole.names[n] for n in seen.call_args.args[2][0]], ["thing", "guard"])

    def test_large_number_of_specks_preserves_explicit_patch(self):
        count = 12_000
        area = np.ones(count)
        area[0] = count
        pairs = np.column_stack((np.zeros(count - 1, int), np.arange(1, count)))
        whole = Faces(area=area, pairs=pairs, seam=np.arange(count - 1), edge_length=np.ones(count - 1))
        labels = np.ones(count, int)
        labels[0] = 0
        expected = np.zeros(count, int)
        expected[1] = 1
        np.testing.assert_array_equal(separate.join_specks(whole, labels, np.arange(count), {1}), expected)

    def test_rim_distance_spans_more_than_one_block_of_edges(self):
        rim = np.column_stack((np.arange(136), np.zeros(136)))
        rim = np.vstack((rim, [135, 10], [0, 10]))
        points = np.array([[0., 4.], [134.95, 4.], [65., .05], [65., 4.]])
        np.testing.assert_array_equal(membrane.away_from_rim(points, rim, .1), points[-1:])


if __name__ == "__main__":
    unittest.main()
