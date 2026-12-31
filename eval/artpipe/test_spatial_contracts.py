"""Offline graph and scene delivery checks for shared spatial commands."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import spatial


class SpatialContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "source.png"
        image = Image.new("RGBA", (6, 4), (20, 91, 190, 255))
        image.putpixel((0, 0), (0, 0, 0, 0))
        image.save(self.source)

    def test_trellis_graph_uses_alpha_reference_and_preserves_shape_uv_stages(self):
        load = Mock(return_value=Mock(side_effect=lambda role: [role, 0]))
        with patch.object(spatial.profiles, "loader", load):
            opaque = self.root / "opaque.png"
            Image.new("RGBA", (2, 2), (1, 2, 3, 255)).save(opaque)
            with self.assertRaisesRegex(ValueError, "^mesh matte alpha needs a transparent background$"):
                spatial.trellis({"matte": "alpha"}, opaque)
            for bad in ({"resolution": 768}, {"material": "invalid"}):
                with self.assertRaisesRegex(ValueError, "^mesh needs resolution 512 or 1024"):
                    spatial.trellis(bad, self.source)
            graph = spatial.trellis({"material": "clay", "resolution": 1024}, "@source", self.root / "surface.glb")
        self.assertEqual([(n["class_type"], n["inputs"].get("multiplier")) for n in graph.values()
                          if n["class_type"] == "RescaleCFG"], [("RescaleCFG", .7), ("RescaleCFG", .5)])
        self.assertEqual([n["inputs"]["mask"] for n in graph.values() if n["class_type"] == "InvertMask"], [["1", 1]])
        upsample, = [n["inputs"] for n in graph.values() if n["class_type"] == "Trellis2UpsampleStage"]
        self.assertEqual(upsample["target_resolution"], 1024)
        smooth = [n["inputs"]["crease_angle"] for n in graph.values() if n["class_type"] == "MeshSmoothNormals"]
        self.assertEqual(smooth, [180., 180.])
        self.assertEqual(list(graph.values())[-1]["inputs"]["filename_prefix"], "artpipe/mesh")

    def test_card_layout_names_depths_and_exact_frustum_scales(self):
        near = self.root / "near.png"
        Image.new("RGBA", (6, 4), (0, 0, 0, 0)).save(near)
        source = self.source
        parts, scene = spatial.card_layout({"height": 4., "spacing": 2., "crop": .5}, [source, near], eye=4.)
        self.assertEqual([p.name for p in parts], ["01 source", "02 near"])
        self.assertEqual([p.translation for p in parts], [(0, 0, -2.), (0, 0, -0.)])
        self.assertEqual([p.scale for p in parts], [(9., 6., 1), (6., 4., 1)])
        self.assertEqual([p["relative_motion"] for p in scene["layers"]], [2 / 3, 1.])
        self.assertEqual(scene["viewport_pixels"], [3, 2])
        self.assertEqual(scene["pan_limit_xy"], [1.5, 1.])
        with self.assertRaisesRegex(ValueError, r"crop in \(0, 1\]"):
            spatial.card_layout({"crop": 1.25}, [near])

    def test_blender_launcher_prepares_environment_under_runtime_root(self):
        packaged = ["flatpak", "run", "fixture.Blender"]
        with patch.object(spatial, "runtime_home", self.root), \
                patch.object(spatial.capacity, "blender_command", return_value=packaged.copy()) as build, \
                patch.object(spatial.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
            spatial.run_blender(self.root, "test_scene.py", Path("second"))
        base = self.root / "data/artpipe/blender"
        variables = build.call_args.kwargs["env"]
        self.assertEqual(variables["TMPDIR"], str(base / "tmp"))
        self.assertEqual(variables["XDG_CONFIG_HOME"], str(base / "config"))
        self.assertEqual(variables["BLENDER_USER_CONFIG"], str(base / "config"))
        self.assertEqual(run.call_args.args[0][:4], ["flatpak", "run", f"--filesystem={self.root}", "fixture.Blender"])
        self.assertEqual(run.call_args.args[0][-3:], ["--", str(self.root), "second"])
        self.assertTrue((self.root / "blender.log").exists())

    def test_meshprep_and_bake_validate_embedded_assets_before_dispatch(self):
        fixture = {
            "action_readiness": {"animation_count": 0, "skin_count": 0, "morph_target_primitives": 0},
        }
        data = {"meshes": [{"primitives": [{"targets": [1]}]}]}
        with patch("glbcheck.inspect_glb", return_value=fixture), patch.object(spatial, "glb_info", return_value=data):
            with self.assertRaisesRegex(ValueError, "^low must be a static mesh$"):
                spatial.prepare_meshprep({"low": "low.glb"}, self.root, Path("high.glb"))
        job = {"kind": "meshprep", "input": "high.glb", "decal": "collar.png"}
        with patch.object(spatial, "meshprep", return_value=self.root / "prop.glb") as run, \
                patch.object(spatial, "_maybe_glbpack"):
            spatial.spatial(job, self.root, self.root.joinpath, None)
        self.assertEqual(run.call_args.args[0]["decal"], str(self.root / "collar.png"))
        with patch.object(spatial, "glb_info", return_value={"images": [{"uri": "external.png"}]}):
            with self.assertRaisesRegex(ValueError, "^Provide a self-contained GLB with embedded resources$"):
                spatial.bake({"kind": "dirsprite"}, self.root, Path("prop.glb"))

    def test_rear_render_is_required_even_when_geometry_and_projection_pass(self):
        data = {"geometry": {"attributes": ["NORMAL", "TEXCOORD_0"], "topology": {
            "open_edges": 0, "nonmanifold_edges": 0, "degenerate_triangles": 0,
        }}, "bounds": {"min": [-1, 0, -1], "max": [1, 2, 1], "size": [2, 2, 2]},
            "images": {"items": [{"size": [8, 8]}] * 3}}
        material = {"materials": [{"normalTexture": {"index": 1}, "occlusionTexture": {"index": 2},
                                   "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                            "metallicRoughnessTexture": {"index": 2}}}]}
        (self.root / "projection.json").write_text('{"raw":{"codes":[]}}')
        Image.new("RGBA", (4, 3)).save(self.root / "rear.png")
        with patch("glbcheck.inspect_glb", return_value=data), patch.object(spatial, "glb_info", return_value=material), \
                patch("projection.inspect_projection", return_value={"codes": []}):
            with self.assertRaisesRegex(ValueError, "^PROJECTION_REAR_EMPTY: empty rear render$"):
                spatial.check_meshprep(self.root, {"max_triangles": 1024, "height": 2, "texture_size": 8})
        report = json.loads((self.root / "projection.json").read_text())
        self.assertEqual((report["ok"], report["codes"]), (True, []))

    def test_reconstruction_check_keeps_stage_receipt_and_open_surface_default(self):
        mesh = self.root / "raw.glb"
        mesh.write_bytes(b"test fixture")
        stages = [{"stage": "reduce", "triangles": 4, "ok": True, "codes": []}]

        def reduce(dest, name):
            self.assertEqual((dest, name), (self.root, "mesh_scene.py"))
            (dest / "surface.glb").write_bytes(b"reduced")
            (dest / "stages.json").write_text(json.dumps(stages))

        geo = {"triangles": 4, "vertices": 5, "topology": {"open_edges": 0}, "attributes": ["POSITION"]}
        with patch.object(spatial, "trellis", return_value={}), patch.object(spatial, "run_blender", side_effect=reduce), \
                patch("glbcheck._inspect", return_value=({"geometry": geo, "images": {"items": []}}, [])) as inspect, \
                patch("mesh_quality.quality_codes", return_value=[]), patch.object(spatial, "glb_info", return_value={}):
            out = spatial._reconstruct({"material": "clay", "faces": 4}, self.root, self.source, lambda graph: mesh)
        inspect.assert_called_once_with(self.root / "surface.glb", allow_open=False)
        self.assertEqual(out.read_bytes(), b"reduced")
        report = json.loads((self.root / "mesh.json").read_text())
        self.assertEqual((report["selected_stage"], report["target_met"], report["ok"]), (0, True, True))
        self.assertEqual(report["stages"], [stages[0], {"stage": "clay", "triangles": 4, "topology": {"open_edges": 0},
                                                       "codes": [], "ok": True}])
