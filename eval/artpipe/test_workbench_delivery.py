"""Round-trip rigid nodes and verify reported picture differences without a renderer."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from test_workbench import a, block, closed, ready
from projection import uv_overlap
from refbrief import sha256
from spatial import GLBuffer
from workbench.delivery import bake, check_uv_plan, fill_tangents, keep_scene, main, parse, reduce
from workbench.delivery_review import animation_integrity, feature_clearance, metrics, motion, plan, score, switches
from workbench.posed import Model


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.folder = Path(workspace.name)

    def test_blender_mesh_order_does_not_reorder_rigid_animation(self):
        shapes = {
            "mount": a.part(block(-10, -5, 0, 12, 10, 2)),
            "arm": a.part(block(-1, -1, 2, 2, 2, 25)),
        }
        source, output = self.folder / "source.glb", self.folder / "output.glb"
        ready = [{"arm": a.turn((1, 0, 0), (0, 0, 2), angle)} for angle in (0, 15, 40)]
        a.write(source, shapes, ready)
        a.write(output, dict(reversed(list(shapes.items()))))
        keep_scene(source, output)
        old, new = Model(source), Model(output)
        self.assertEqual(list(old.parts), list(new.parts))
        self.assertEqual(new.clips, old.clips)
        for expect, actual in zip(old.moments(9), new.moments(9), strict=True):
            for i in expect:
                np.testing.assert_array_equal(expect[i], actual[i])

    def test_camera_focal_length_stays_fixed_as_distance_changes(self):
        source = self.folder / "source.glb"
        a.write(source, {"case": a.part(block(-50, -20, 0, 100, 40, 60))})
        options = SimpleNamespace(distances=[.25, .5, 1.0], fov=45, view_size=128, close_size=None, render_samples=4, close_samples=6,
                                  focus=None, light_steps=3, edge_error=2, difference=6)
        groups, details = plan(Model(source), options)
        self.assertEqual([len(group) for group in groups], [12] * 3)
        self.assertEqual(len(details), 6)
        self.assertEqual(len({view["focal_px"] for group in groups for view in group}), 1)
        self.assertAlmostEqual(np.linalg.norm(np.asarray(groups[1][0]["eye"]) - groups[0][0]["eye"]), .25)
        self.assertLess(groups[2][0]["border"][2] - groups[2][0]["border"][0],
                        groups[0][0]["border"][2] - groups[0][0]["border"][0])
        self.assertNotEqual(details[0]["sun_direction_camera"], details[1]["sun_direction_camera"])
        self.assertEqual(details[0]["samples"], 6)

    def test_reports_shift_and_largest_colour_patch(self):
        source, output = self.folder / "source.png", self.folder / "output.png"
        before = np.zeros((64, 64, 4), np.uint8)
        before[12:50, 12:50] = [128, 128, 128, 255]
        after = np.roll(before, 2, axis=1)
        after[25:32, 25:32] = [255, 20, 5, 255]
        Image.fromarray(before).save(source)
        Image.fromarray(after).save(output)
        good = dict(view="same", **metrics(source, source))
        changed = dict(view="shift", **metrics(source, output))
        self.assertEqual(changed["silhouette_px"], 2)
        self.assertGreater(changed["largest_patch_delta_e"], 20)
        self.assertTrue(all(25 <= x < 32 for x in changed["largest_patch_xy"]))
        comparison = score([good, changed], SimpleNamespace(edge_error=2, difference=6))
        self.assertFalse(comparison["passes"])
        self.assertEqual(comparison["colour_view"], "shift")

    def test_switch_does_not_compare_a_different_paint_as_a_shape_error(self):
        def evidence(delta, offset):
            return {"visible": True, "clipped": False, "view": "front", "silhouette_px": offset,
                    "silhouette_xy": None, "largest_patch_xy": [10, 10], "largest_patch_delta_e": delta}

        level = {"triangles": 1000, "part_order_matches_master": True,
                 "glbcheck": {"errors": []}, "khronos": {"status": "pass"},
                 "distances": [
                     {"distance_m": dist, "views": [evidence(25, offset)],
                      "appearance": {"views": [evidence(delta, 0)]}}
                     for dist, delta, offset in ((1., 2., 4.), (2., 5., 1.), (4., 8., 0.), (8., 2., 0.))
                 ]}
        args = SimpleNamespace(distances=(1., 2., 4., 8.), difference=6, edge_error=2)
        self.assertEqual([row["level"] for row in switches([level], args)], [None, None, None, 0])
        self.assertEqual(level["nearest_measured_pass_m"], 8.)

    def test_repairs_one_missing_tangent_from_its_uv_triangle(self):
        arrays = [
            np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4"),
            np.array([[0, 0, 1]] * 3, dtype="<f4"),
            np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4"),
            np.array([[0, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype="<f4"),
        ]
        buffer = GLBuffer()
        accessors = [{"bufferView": buffer.append(a.tobytes())} for a in arrays]
        attrs = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "TANGENT": 3}
        doc = {"accessors": accessors, "bufferViews": buffer.views, "meshes": [{"primitives": [{"attributes": attrs}]}]}
        model = SimpleNamespace(doc=doc, read=arrays.__getitem__)
        self.assertEqual(fill_tangents(model, buffer), 1)
        offset = buffer.views[3]["byteOffset"]
        repaired = np.frombuffer(buffer.data, "<f4", offset=offset).reshape(-1, 4)
        np.testing.assert_array_equal(repaired, [[1, 0, 0, 1]] * 3)

    def test_clear_screw_sweep_rejects_a_lateral_pivot_error(self):
        def clear(path, plan_file, threads):
            return {"status": "pass", "tolerance_mm": .3, "issues": [], "not_checked": []}

        plan_file = {"remove": [{"part": "stud", "screw": {
            "axis": [0, 0, 1], "at_mm": [0, 0, 0], "turns": 2, "pitch_mm": 3}}]}
        frame = np.eye(4)
        frame[:3, 3] = [.125, .02, 0]
        model = SimpleNamespace(nodes=[{"name": "stud", "mesh": 0}], rest=[frame], active={0})
        result = motion(clear, None, model, plan_file, 1)
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["screw_axis_alignment"]["status"], "fail")
        self.assertEqual(result["issues"][0]["axis_offset_mm"], 125)
        frame[0, 3] = 0
        result = motion(clear, None, model, plan_file, 1)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["screw_pivots"][0]["pivot_offset_mm"], 20)

    @unittest.skipUnless(ready(closed.blender), "portable Blender and bubblewrap required")
    def test_bake_does_not_publish_an_unregistered_part(self):
        master, low, out = (self.folder / name for name in ("master.glb", "low.glb", "baked"))
        stud = a.part(block(-4, -4, 22, 8, 8, 6))
        a.write(master, {"case": a.part(block(-45, -20, 0, 90, 40, 20)), "stud": stud})
        a.write(low, {"case": a.part(block(135, -20, 0, 90, 40, 20)), "stud": stud})
        options = dict(size=128, padding=2, packing="atlas", chart=58, samples=1, cage=.02, recipe=None,
                       max_miss_fraction=.5, max_fallback_fraction=.05, max_part_fallback_fraction=.5)
        with self.assertRaisesRegex(ValueError, "Projection did not qualify"):
            bake(master, [low], out, options)
        result = json.loads((out / "bake.json").read_text())[0]["projection"]
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "fail")
        self.assertGreater(result["fallback_fraction"], .95)
        self.assertEqual(result["parts"][0]["status"], "not checked")
        self.assertEqual(result["parts"][0]["hit_fraction"], 0)
        self.assertGreater(result["parts"][1]["hit_fraction"], 0)
        self.assertLess(result["parts"][1]["unfilled_texels"], result["unfilled_texels"])
        self.assertFalse((out / "model.glb").exists())

    def test_packed_target_binding_and_interior_overlap(self):
        target = self.folder / "packed.glb"
        target.write_bytes(b"packed GLB bytes")
        options = {"uv_plan": [{"set": "atlas"}], "target_sha256": sha256(target)}
        check_uv_plan([target], options)
        target.write_bytes(b"same names and part order with new UV bytes")
        with self.assertRaisesRegex(ValueError, "UV plan does not match"):
            check_uv_plan([target], options)
        square = np.array([[[0., 0.], [1., 0.], [0., 1.]], [[1., 0.], [1., 1.], [0., 1.]]])
        self.assertEqual(uv_overlap(square, 32)["status"], "pass")
        self.assertGreater(uv_overlap(square[[0, 0]], 32)["overlap_texels"], 400)

    def test_rest_pose_match_cannot_hide_changed_motion(self):
        shapes = {"stud": a.part(block(-2, -2, 10, 4, 4, 5))}
        first, second = self.folder / "10mm.glb", self.folder / "40mm.glb"
        a.write(first, shapes, [{"stud": a.move()}, {"stud": a.move(0, 0, 10)}])
        a.write(second, shapes, [{"stud": a.move()}, {"stud": a.move(0, 0, 40)}])
        master, changed = Model(first), Model(second)
        np.testing.assert_array_equal(master.rest[0], changed.rest[0])
        result = animation_integrity(master, changed)
        self.assertTrue(result["required"])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(animation_integrity(master, master)["status"], "pass")

    def test_closeup_failure_and_unchecked_bore_are_visible_to_the_selector(self):
        level = {"triangles": 1000, "part_order_matches_master": True, "glbcheck": {"errors": []},
                 "khronos": {"status": "pass"}, "closeups": {"shape_passes": True, "colour_passes": False},
                 "colour_jumps": {"status": "pass"},
                 "distances": [{"distance_m": .4, "views": [{"view": "side", "visible": True, "clipped": False,
                    "silhouette_px": 0, "silhouette_xy": None, "largest_patch_delta_e": 0, "largest_patch_xy": [4, 4]}]}]}
        args = SimpleNamespace(distances=(.4,), difference=6, edge_error=2, require_closeups=False)
        self.assertEqual(switches([level], args)[0]["level"], 0)
        self.assertEqual(level["closeup_qualification"], "fail")
        self.assertEqual(feature_clearance(None, None)["status"], "not checked")
        args.require_closeups = True
        self.assertIsNone(switches([level], args)[0]["level"])
        level["closeups"] = {"status": "not checked", "shape_passes": False, "colour_passes": False}
        level["movement"] = {"status": "not checked", "required": False}
        level["khronos"] = {"status": "not checked", "reason": "validator unavailable"}
        self.assertIsNone(switches([level], args)[0]["level"])
        self.assertEqual(level["closeup_qualification"], "not checked")
        args.require_closeups = False
        self.assertEqual(switches([level], args)[0]["level"], 0)

    @unittest.skipUnless(ready(closed.blender), "portable Blender and bubblewrap required")
    def test_reduce_keeps_long_names_and_skips_inactive_nodes(self):
        source = self.folder / "source.glb"
        name = "case-" + "é" * 40
        shapes = {name: a.part(block(-45, -20, 0, 90, 40, 20)), "stud": a.part(block(-4, -4, 22, 8, 8, 6))}
        a.write(source, shapes, [{"stud": a.move()}, {"stud": a.move(0, 0, 10)}])
        doc, data = parse(source)
        # Put an inactive duplicate before the active roots to exercise index remapping.
        doc["nodes"].insert(0, {"name": name, "mesh": 0})
        doc["scenes"][0]["nodes"] = [i + 1 for i in doc["scenes"][0]["nodes"]]
        for clip in doc["animations"]:
            for row in clip["channels"]:
                row["target"]["node"] += 1
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(data), doc["bufferViews"]
        buffer.write(source, doc)
        [result], _ = reduce(source, [24], self.folder / "reduced", keep=("*",))
        master, level = Model(source, scene_only=True), Model(result)
        self.assertEqual(list(level.parts), [name, "stud"])
        self.assertEqual(len(level.nodes), 2)
        self.assertEqual(animation_integrity(master, level)["status"], "pass")

    @unittest.skipUnless(ready(closed.blender), "portable Blender and bubblewrap required")
    def test_reduce_retains_the_authored_iridescence_and_map_bytes(self):
        source = self.folder / "finish.glb"
        a.write(source, {"case": a.part(block(-20, -10, 0, 40, 20, 12))})
        doc, data = parse(source)
        buffer = GLBuffer()
        buffer.data, buffer.views = bytearray(data), doc["bufferViews"]
        image = io.BytesIO()
        Image.new("RGB", (4, 4), (115, 100, 235)).save(image, format="PNG")
        pixels = image.getvalue()
        extension = "KHR_materials_iridescence"
        finish = {"iridescenceFactor": .83, "iridescenceIor": 1.45,
                  "iridescenceThicknessMinimum": 120, "iridescenceThicknessMaximum": 340,
                  "iridescenceThicknessTexture": {"index": 0}}
        doc["images"] = [{"bufferView": buffer.append(pixels), "mimeType": "image/png"}]
        doc["samplers"] = [{"wrapS": 33071, "wrapT": 33648}]
        doc["textures"] = [{"source": 0, "sampler": 0}]
        primitive = doc["meshes"][0]["primitives"][0]
        primitive["attributes"]["TEXCOORD_0"] = len(doc["accessors"])
        count = doc["accessors"][primitive["attributes"]["POSITION"]]["count"]
        uv = np.zeros((count, 2), "<f4")
        positions = Model(source).parts["case"][0]
        uv[:len(positions)] = (positions[:, :2] - positions[:, :2].min(0)) / .05
        doc["accessors"].append({"bufferView": buffer.append(uv.tobytes(), 34962),
                                 "componentType": 5126, "count": count, "type": "VEC2"})
        doc["materials"] = [{"name": "glaze", "extensions": {extension: finish}}]
        primitive["material"] = 0
        doc["extensionsUsed"] = [extension]
        buffer.write(source, doc)
        [result], _ = reduce(source, [12], self.folder / "reduced", keep=("*",))
        level, data = parse(result)
        self.assertEqual(level["extensionsUsed"], [extension])
        self.assertEqual(level["materials"], doc["materials"])
        self.assertEqual(level["textures"], doc["textures"])
        self.assertEqual(level["samplers"], doc["samplers"])
        view = level["bufferViews"][level["images"][0]["bufferView"]]
        start = view["byteOffset"]
        self.assertEqual(data[start:start + view["byteLength"]], pixels)

    def test_assess_validates_foreign_mesh_and_accessor_indices_before_reading(self):
        source = self.folder / "source.glb"
        a.write(source, {"case": a.part(block(-45, -20, 0, 90, 40, 20))})
        for kind, detail in (("mesh-type", "nodes[0].mesh"), ("mesh-index", "nodes[0].mesh"),
                             ("accessor-span", "accessors[0] byte span"), ("scene-child", "children")):
            with self.subTest(kind=kind):
                doc, data = parse(source)
                if kind == "mesh-type":
                    doc["nodes"][0]["mesh"] = "0"
                elif kind == "mesh-index":
                    doc["nodes"][0]["mesh"] = len(doc["meshes"])
                elif kind == "accessor-span":
                    doc["accessors"][0]["count"] *= 100
                else:
                    doc["nodes"][0]["children"] = [-1]
                malformed = self.folder / f"{kind}.glb"
                buffer = GLBuffer()
                buffer.data, buffer.views = bytearray(data), doc["bufferViews"]
                buffer.write(malformed, doc)
                master = source if kind == "accessor-span" else malformed
                extras = ["--appearance", str(malformed)] if kind == "accessor-span" else []
                with mock.patch("workbench.delivery.Model") as model, redirect_stdout(io.StringIO()) as console:
                    status = main(["assess", str(master), "--level", str(source), "--distances", ".4",
                                   "--out", str(self.folder / "review"), *extras])
                model.assert_not_called()
                report = json.loads(console.getvalue())
                self.assertEqual(status, 1)
                self.assertFalse(report["ok"])
                self.assertIn(malformed.name, report["error"])
                self.assertIn(detail, report["error"])
