"""Use saved GLBs and the caller's edit order to check protected records."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from spatial import GLBuffer  # noqa: E402
from workbench.part_edit_scene import EditScene  # noqa: E402
from workbench.sight import from_glb, to_glb  # noqa: E402
from workbench.verify_edit import main  # noqa: E402

LEFT = [[-10, 0, 0], [-8, 0, 0], [-10, 0, 2]]
RIGHT = [[10, 0, 0], [12, 0, 0], [10, 0, 2]]
PATCH = [[10, 1, 0], [12, 1, 0], [10, 1, 2]]
WHITE, RED = [1., 1., 1., 1.], [1., .2, .2, 1.]


class VerifyEditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def model(self, name, nodes, *, inactive_parent=False):
        data = GLBuffer()
        doc = {"asset": {"version": "2.0"}, "scenes": [{"nodes": list(range(len(nodes)))}],
               "nodes": [], "meshes": [], "materials": [], "accessors": [], "textures": [], "images": []}

        def attribute(values, size):
            values = np.asarray(values, dtype="<f4")
            index = len(doc["accessors"])
            doc["accessors"].append({"bufferView": data.append(values.tobytes()), "componentType": 5126,
                                     "count": len(values), "type": f"VEC{size}"})
            return index

        for node, triangles in nodes.items():
            index = len(doc["meshes"])
            doc["nodes"].append({"name": node, "mesh": index})
            primitives = []
            for triangle, colour, image in triangles:
                pbr = {"baseColorFactor": colour}
                attrs = {"POSITION": attribute(to_glb(triangle), 3)}
                if image is not None:
                    picture = io.BytesIO()
                    Image.new("RGB", (2, 2), image).save(picture, format="PNG")
                    doc["images"].append({"mimeType": "image/png", "bufferView": data.append(picture.getvalue())})
                    doc["textures"].append({"source": len(doc["images"]) - 1})
                    pbr["baseColorTexture"] = {"index": len(doc["textures"]) - 1}
                    attrs["TEXCOORD_0"] = attribute([[0, 0], [1, 0], [0, 1]], 2)
                doc["materials"].append({"pbrMetallicRoughness": pbr})
                primitives.append({"attributes": attrs, "material": len(doc["materials"]) - 1})
            doc["meshes"].append({"primitives": primitives})
        if inactive_parent:
            doc["nodes"].append({"children": [0], "translation": [0.01, 0, 0]})
        data.write(self.root / name, doc)

    def run_order(self, status, regions=(), *, parts=None, **options):
        path = self.root / "order.json"
        path.write_text(json.dumps({
            "version": 1, "before": "before.glb", "after": "after.glb",
            "parts": parts if parts is not None else [{"id": "body", "before": ["body"], "after": ["body"]}],
            "regions": list(regions), **options,
        }))
        out = io.StringIO()
        with redirect_stdout(out):
            code = main([str(path)])
        result = json.loads(out.getvalue())
        self.assertEqual(result["status"], status, result)
        self.assertEqual(code, {"pass": 0, "fail": 1, "not checked": 2}[status])
        return result

    def test_split_keeps_protected_winding_world_positions_and_textured_colour(self):
        image = (103, 14, 45)
        self.model("before.glb", {"body": [(LEFT, WHITE, image), (RIGHT, RED, None)]})
        self.model("after.glb", {"right": [(RIGHT[1:] + RIGHT[:1], RED, None)], "left": [(LEFT, WHITE, image)]})
        before = (self.root / "before.glb").read_bytes()
        after = (self.root / "after.glb").read_bytes()
        result = self.run_order("pass", parts=[{"id": "body", "before": ["body"], "after": ["left", "right"]}])
        self.assertEqual(result["checks"]["colour"]["matched_protected_triangles"], 2)
        self.assertEqual(before, (self.root / "before.glb").read_bytes())
        self.assertEqual(after, (self.root / "after.glb").read_bytes())

    def test_protected_opposite_winding_fails_with_triangle_location(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT[::-1], WHITE, None)]})
        row = self.run_order("fail")["issues"][0]
        self.assertEqual(row["part"], "body")
        self.assertEqual(row["channel"], "shape")
        self.assertEqual(row["location"]["triangle"], 0)
        self.assertEqual(len(row["location"]["at_mm"]), 3)

    def test_local_shape_and_colour_change_passes_and_records_independent_provenance(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (RIGHT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None), (PATCH, RED, None)]})
        region = {"id": "fill", "part": "body", "box_mm": [[9, -2, -1], [13, 2, 3]],
                  "allow": ["shape", "colour"], "shape": "generated", "colour": "inferred"}
        result = self.run_order("pass", [region])
        self.assertEqual(result["regions"][0], {**region, "after_triangles": 1, "crossing_triangles": 0})
        region["allow"] = ["shape"]
        result = self.run_order("not checked", [region])
        self.assertEqual(result["checks"]["shape"]["status"], "pass")
        self.assertIn("no matching", result["issues"][0]["why"])

    def test_boundary_crossing_is_unchecked(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (RIGHT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None), (PATCH, WHITE, None)]})
        row = {"id": "fill", "part": "body", "box_mm": [[9, -1, -1], [11, 2, 3]],
               "allow": ["shape", "colour"], "shape": "generated"}
        result = self.run_order("not checked", [row])
        self.assertIn("crosses", result["issues"][0]["why"])
        self.assertEqual(result["regions"][0]["crossing_triangles"], 1)

    def test_provenance_alone_does_not_authorize_a_colour_change(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (RIGHT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None), (RIGHT, RED, None)]})
        row = {"id": "finish", "part": "body", "triangles": [{"node": "body", "first": 1, "count": 1}],
               "colour": "generated"}
        result = self.run_order("fail", [row])
        self.assertEqual(result["issues"][0]["location"]["triangle"], 1)
        self.assertEqual(result["issues"][0]["channel"], "colour")
        row["allow"] = ["colour"]
        self.run_order("fail", [row])
        row["before_triangles"] = row["triangles"]
        result = self.run_order("pass", [row])
        self.assertEqual(result["checks"]["shape"]["matched_protected_triangles"], 2)

    def test_repacked_texture_is_not_checked(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, (7, 15, 20))]})
        self.model("after.glb", {"body": [(LEFT, WHITE, (7, 15, 21))]})
        result = self.run_order("not checked")
        self.assertEqual(result["checks"]["shape"]["status"], "pass")
        self.assertIn("texture payload changed", result["issues"][0]["why"])

    def test_sidedness_is_a_protected_base_colour_binding(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (RIGHT, RED, None)]})
        scene = EditScene(self.root / "before.glb")
        scene.doc["materials"][1]["doubleSided"] = True
        scene.write(self.root / "after.glb")
        row = self.run_order("fail")["issues"][0]
        self.assertEqual(row["channel"], "colour")
        self.assertEqual(row["location"]["triangle"], 1)

    def test_texture_repack_does_not_hide_a_factor_change(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, (7, 15, 20))]})
        self.model("after.glb", {"body": [(LEFT, RED, (7, 15, 21))]})
        self.assertEqual(self.run_order("fail")["checks"]["shape"]["status"], "pass")

    def test_negative_indices_are_refused(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        scene = EditScene(self.root / "before.glb")
        prim = scene.doc["meshes"][0]["primitives"][0]
        prim["indices"] = scene.accessor([0, 1, 2], indices=True)
        accessor = scene.doc["accessors"][prim["indices"]]
        accessor["componentType"] = 5122
        accessor["bufferView"] = scene.buffer.append(np.array([0, 1, -1], dtype="<i2").tobytes())
        scene.write(self.root / "after.glb")
        self.assertIn("indices", self.run_order("not checked")["why"])

    def test_sub_rounding_geometry_is_not_certified_as_unchanged(self):
        self.model("before.glb", {"body": [(np.array(LEFT) * 1e-8, WHITE, None)]})
        self.model("after.glb", {"body": [(np.array(RIGHT) * 1e-8, WHITE, None)]})
        self.assertIn("rounding", self.run_order("not checked")["why"])

    def test_mirrored_anisotropic_node_matches_an_equivalent_baked_winding(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        scene = EditScene(self.root / "before.glb")
        scene.nodes[0]["scale"] = [-2, .5, 3]
        baked = (to_glb(LEFT) * [-2, .5, 3])[::-1]
        self.model("after.glb", {"body": [(from_glb(baked), WHITE, None)]})
        scene.write(self.root / "mirrored.glb")
        self.run_order("pass", before="mirrored.glb")

    def test_articulated_inputs_and_repeated_mesh_names_are_explicitly_refused(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)], "other": [(RIGHT, RED, None)]})
        for key in ("animations", "skins"):
            scene = EditScene(self.root / "before.glb")
            scene.doc[key] = [{}]
            scene.write(self.root / f"{key}.glb")
            self.assertIn("static GLB", self.run_order("not checked", after=f"{key}.glb")["why"])
        scene = EditScene(self.root / "before.glb")
        scene.nodes[1]["name"] = "body"
        scene.write(self.root / "duplicate.glb")
        self.assertIn("unique", self.run_order("not checked", after="duplicate.glb")["why"])

    def test_singular_scale_cannot_pass_on_an_unchanged_plane(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        scene = EditScene(self.root / "before.glb")
        scene.nodes[0]["scale"] = [1, 1, 0]
        scene.write(self.root / "after.glb")
        self.assertIn("nonsingular", self.run_order("not checked")["why"])

    def test_large_world_coordinates_keep_a_resolvable_geometry_change(self):
        far = np.array(LEFT) * 1000. + [1e9, 0, 0]
        self.model("before.glb", {"body": [(far, WHITE, None)]})
        self.model("after.glb", {"body": [(far + [250., 0, 0], WHITE, None)]})
        result = self.run_order("fail")
        self.assertEqual(result["checks"]["shape"]["status"], "fail")

    def test_after_range_can_label_addition_without_authorizing_removal(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (RIGHT, WHITE, None)]})
        row = {"id": "patch", "part": "body", "triangles": [{"node": "body", "first": 2, "count": 1}],
               "allow": ["shape", "colour"], "shape": "generated", "colour": "generated"}
        self.model("after.glb", {"body": [(LEFT, WHITE, None), (RIGHT, WHITE, None), (PATCH, RED, None)]})
        self.run_order("pass", [row])
        row["triangles"][0]["first"] = 1
        self.model("after.glb", {"body": [(LEFT, WHITE, None), (PATCH, RED, None)]})
        self.run_order("fail", [row])
        row["before_triangles"] = row["triangles"]
        self.run_order("pass", [row])

    def test_missing_part_mapping_and_out_of_bounds_range_are_unchecked(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None)], "extra": [(RIGHT, WHITE, None)]})
        self.assertIn("omitted", self.run_order("not checked")["why"])
        row = {"id": "patch", "part": "body", "triangles": [{"node": "body", "first": 1, "count": 1}]}
        result = self.run_order("not checked", [row],
                                parts=[{"id": "body", "before": ["body"], "after": ["body", "extra"]}])
        self.assertIn("exceeds", result["why"])

    def test_a_root_with_a_parent_outside_the_active_scene_is_refused(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None)]}, inactive_parent=True)
        result = self.run_order("not checked")
        self.assertIn("root with a parent", result["why"])

    def test_conflicting_provenance_and_unmeasured_protection_do_not_pass(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        self.model("after.glb", {"body": [(LEFT, WHITE, None)]})
        box = {"id": "a", "part": "body", "box_mm": [[-15, -1, -1], [0, 1, 3]], "shape": "seen"}
        result = self.run_order("not checked", [box, {**box, "id": "b", "shape": "generated"}])
        self.assertIn("conflicting", result["why"])
        self.run_order("not checked", [{**box, "allow": ["shape", "colour"]}])

    def test_optional_position_budget_is_bounded_and_default_keeps_exact_records(self):
        self.model("before.glb", {"body": [(LEFT, WHITE, None)]})
        self.model("after.glb", {"body": [(np.array(LEFT) + [.00004, 0, 0], WHITE, None)]})
        self.run_order("fail")
        result = self.run_order("pass", position_tolerance_mm=.0001)
        self.assertAlmostEqual(result["max_aligned_corner_mm"], .00004, places=7)
        self.run_order("fail", position_tolerance_mm=.00001)

    def test_bounded_rebase_does_not_borrow_a_corner_from_a_nearby_face(self):
        adjoining = [[-9.99995, 0, 0], [-11, 0, 1], [-12, 0, 0]]
        rebased = [[-9.99996, 0, 0], LEFT[1], LEFT[2]]
        self.model("before.glb", {"body": [(LEFT, WHITE, None), (adjoining, RED, None)]})
        self.model("after.glb", {"body": [(rebased, WHITE, None), (adjoining, RED, None)]})
        result = self.run_order("pass", position_tolerance_mm=.0001)
        self.assertEqual(result["checks"]["colour"]["matched_protected_triangles"], 2)


if __name__ == "__main__":
    unittest.main()
