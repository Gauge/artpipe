"""Small, offline mesh and covered-surface regression fixtures."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import main
import mesh_quality as quality
import projection
import spatial


def setUpModule():
    """How much memory other programs leave free on this machine must not decide."""
    unittest.enterModuleContext(mock.patch("host_info._physical_ram_mib", return_value=64000))


def BARE():
    """Skip the cutout: these cases have no picture on disk."""
    return mock.patch.object(spatial, "_subject", side_effect=lambda job, dest, source, render: spatial.Subject(source))

class MeshQualityTests(unittest.TestCase):
    def test_top_patch_needs_concentrated_contact_with_the_cube(self):
        z = np.linspace(-.5, .5, 10001)
        self.assertFalse(quality.top_patch(z)["flat"])
        z[-50:] = .5
        patch = quality.top_patch(z)
        self.assertTrue(patch["flat"])
        self.assertAlmostEqual(patch["share"], 50 / 2001, places=5)
        self.assertFalse(quality.top_patch(z - .01)["flat"])

    def test_grid_budget_and_volume(self):
        self.assertEqual(quality.face_target({}), 16000)
        self.assertEqual(quality.face_target({"resolution": 1024}), 64000)
        self.assertEqual(quality.face_target({"resolution": 1024, "faces": 15000}), 15000)
        self.assertIn("MESH_VOLUME", quality.volume_warning(.079, .1))
        self.assertIsNone(quality.volume_warning(.081, .1))

    def test_thin_shell_when_even_the_coarse_fill_is_hollow(self):
        self.assertIn("thin", quality.volume_warning(.01352, .01478, 3.16, 1/512))
        self.assertIsNone(quality.volume_warning(.04221, .043, 1.54, 1/512))

    def test_closed_flakes_only_near_the_surface(self):
        # A fleck, a long chain link, a loose button, a substantial stud and an open card.
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
        f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int32)
        points = np.vstack([v * 100, v + [101, 0, 0], v * [1, 13, 1] + [0, 101, 0],
                            v + [0, 0, 120], v * 6 + [0, 0, 101], v - 2])
        faces = np.vstack([f + i * 4 for i in range(6)])[:-1]
        self.assertAlmostEqual(quality.mesh_volume(v, f), 1/6)
        remove, count = quality.flake_vertices(points, faces, 1)
        self.assertEqual(count, 1)
        self.assertEqual(list(remove), [4, 5, 6, 7])

    def test_finishing_timeout_keeps_decode_and_reports_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "asset"
            dest.mkdir()
            (dest.parent / "manifest.json").touch()
            decoded = dest / "decoded.glb"
            with decoded.open("wb") as f:
                f.truncate(100 * 1024**2)
            for opened in (False, True):
                job = {"kind": "mesh", "allow_open": opened, "seed": 1}
                with (mock.patch("host_info._physical_ram_mib", return_value=2048),
                      mock.patch("comfy_server.holder", return_value={"held": True}),
                      mock.patch("time.monotonic", side_effect=[0, 600]),
                      mock.patch("time.sleep") as sleep):
                    if opened:
                        with self.assertRaisesRegex(ValueError, "16384.*2048.*art recover.*manifest.json"):
                            spatial._wait_for_finishing(job, dest)
                    else:
                        self.assertIn("2048", spatial._wait_for_finishing(job, dest))
                    sleep.assert_not_called()
                    self.assertTrue(decoded.exists())
            decoded.write_bytes(b"small")
            with mock.patch("host_info._physical_ram_mib", return_value=4608):
                self.assertIsNone(spatial._wait_for_finishing({"allow_open": True}, dest))

    def test_finishing_takes_back_what_the_own_idle_server_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "decoded.glb").write_bytes(b"small")
            for holder, cached, asks in ((None, 3000, 1), (None, 2000, 0), ({"pid": 1}, 3000, 0)):
                with (self.subTest(holder=holder, cached=cached), mock.patch("sys.stderr", io.StringIO()),
                      mock.patch("host_info._physical_ram_mib", side_effect=[2048, 4608]), mock.patch("time.sleep"),
                      mock.patch("comfy_server.holder", return_value=holder),
                      mock.patch("comfy_server.releasable_ram_mib", return_value=cached),
                      mock.patch("comfy_server.unload_own") as unload):
                    self.assertIsNone(spatial._wait_for_finishing({}, dest))
                    self.assertEqual(unload.call_count, asks)

    def test_card_ticket_reserves_the_model_passes_not_the_finishing(self):
        import job_fit
        import steer
        host = {"ram_mib": 65536, "ram_available_mib": 4096,
                "device_resolution": {"device": {"vram_mib": 16384, "free_mib": 16384}}}
        step = {"kind": "mesh", "input": "picture.png", "id": "asset", "resolution": 1024}
        for job in (step, dict(step, allow_open=True)):
            row, = job_fit.rows([job], host, [], steer.backend, measurements=[{"id": "asset", "peak_mib": 9000}])
            self.assertEqual(row["ram_reservation_mib"], 21504)
        row, = job_fit.rows([step], host, [], steer.backend, measurements=[{"id": "asset", "peak_mib": 9000}])
        self.assertIn("mesh finishing", row["reason"])
        row, = job_fit.rows([step], host, [], steer.backend, measurements=[{"id": "asset", "peak_mib": 9000}], comfy_cache_mib={"ram": 4096})
        self.assertNotIn("mesh finishing", row["reason"])

    def test_mesh_finishing_is_budgeted_before_any_render(self):
        import job_fit
        import steer
        import ways
        for resolution, need in ((512, 5120), (1024, 8192)):
            step = {"kind": "mesh", "input": "picture.png", "id": "asset", "resolution": resolution}
            opened = dict(step, allow_open=True)
            self.assertEqual(job_fit.mesh_finishing_mib(opened), 16384 if resolution == 512 else 53248)
            self.assertEqual(job_fit.mesh_finishing_mib(dict(opened, remesh=True)), need)
            host = {"ram_mib": need - 1, "ram_available_mib": need - 1,
                    "device_resolution": {"device": {"vram_mib": 16384, "free_mib": 16384}}}
            row, = job_fit.rows([step], host, [], steer.backend)
            self.assertEqual((row["finishing_ram_mib"], row["verdict"]), (need, "never"))
            host["ram_mib"] = 32768
            row, = job_fit.rows([step], host, [], steer.backend)
            self.assertEqual(row["verdict"], "here")
            with self.assertRaisesRegex(ValueError, "mesh finishing"):
                ways.require_card([step], dict(host, ram_mib=need - 1), [])
            ways.require_card([step], host, [])
            with (mock.patch("host_info._physical_ram_mib", side_effect=[need - 1, need]),
                  mock.patch("time.sleep") as sleep, mock.patch("sys.stderr", io.StringIO()) as log):
                with tempfile.TemporaryDirectory() as tmp:
                    with (Path(tmp) / "decoded.glb").open("wb") as f:
                        f.truncate(100 * 1024**2)
                    spatial._wait_for_finishing(step, Path(tmp))
                sleep.assert_called_once()
                self.assertIn("mesh finishing", log.getvalue())

    def test_dense_decode_uses_only_referenced_points_in_blender_axes(self):
        import struct
        xyz = np.array([[0, 0, 0], [1, 2, 3], [0, 1, 0], [5, 5, 5]], "<f4")
        faces = np.array([[0, 1, 2]], "<u4")
        raw = xyz.tobytes() + faces.tobytes()
        doc = {"nodes": [{"mesh": 0}], "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1}]}],
            "bufferViews": [{"buffer": 0, "byteLength": 48},
                            {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
            "accessors": [{"bufferView": 0, "type": "VEC3", "componentType": 5126, "count": 4},
                          {"bufferView": 1, "type": "SCALAR", "componentType": 5125, "count": 3}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "decoded.glb"
            def write():
                header = json.dumps(doc).encode()
                header += b" " * (-len(header) % 4)
                path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28+len(header)+len(raw),
                                             len(header), b"JSON") + header +
                                 struct.pack("<I4s", len(raw), b"BIN\0") + raw)
            write()
            points, indices = quality.dense_decode(path)
            np.testing.assert_array_equal(points[indices], [[[0, 0, 0], [1, -3, 2], [0, 0, 1]]])
            self.assertEqual(len(points), 3)
            doc["nodes"][0]["scale"] = [2, 1, 1]
            write()
            with self.assertRaises(ValueError):
                quality.dense_decode(path)

    @classmethod
    def setUpClass(cls):
        (ROOT / "data/artpipe/tmp").mkdir(parents=True, exist_ok=True)

    def setUp(self):
        self.xyz = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])

    def test_welded_seams_and_winding(self):
        pos = self.xyz[self.faces].reshape(-1, 3)
        indices = np.arange(12).reshape(-1, 3)
        topo = quality.topology_summary(pos, indices)
        self.assertEqual(topo["components"], 1)
        self.assertEqual(quality.quality_codes(topo, 4, strict=True), [])
        indices[1] = indices[1, ::-1]
        topo = quality.topology_summary(pos * 1000, indices)
        self.assertEqual(topo["winding_conflicts"], 3)
        self.assertIn("MESH_WINDING", quality.quality_codes(topo, 4))

    def test_degenerate_and_reversed_duplicates(self):
        tri = np.vstack((self.faces, [0, 1, 2], [0, 0, 1]))
        topo = quality.topology_summary(self.xyz, tri)
        self.assertEqual(topo["duplicate_triangles"], 1)
        self.assertEqual(topo["nonmanifold_edges"], 3)
        self.assertEqual(topo["degenerate_triangles"], 1)
        codes = quality.quality_codes(topo, 6, allow_open=True)
        self.assertTrue({"MESH_OVERLAP", "MESH_DEGENERATE", "MESH_NONMANIFOLD"} <= set(codes))
        empty = quality.topology_summary(self.xyz, tri[-1:])
        self.assertIn("MESH_EMPTY", quality.quality_codes(empty, 1))

    def test_intentionally_open_boundary(self):
        topo = quality.topology_summary(self.xyz, self.faces[:-1])
        self.assertEqual(quality.quality_codes(topo, 3, strict=True), ["MESH_TORN"])
        self.assertEqual(quality.quality_codes(topo, 3, allow_open=True, strict=True), [])
        fields = contract.describe()["mesh"]
        self.assertFalse(fields["defaults"]["allow_open"])
        optional = {"input", "front", "left", "back", "right", "glbpack", "offload", "variant", "weight_dtype"}
        self.assertEqual(set(fields["fields"]) - optional, set(fields["defaults"]))
        self.assertTrue(optional.isdisjoint(fields["defaults"]))
        spec = {"goal": "reconstruct", "input": "$source", "allow_open": True}
        steps = main.validate(spec, slots={})["steps"]
        self.assertTrue(all(s["allow_open"] for s in steps))
        self.assertIn("blender", main.steer.resources(steps))
        with self.assertRaisesRegex(ValueError, "allow_open"):
            main.validate({**spec, "allow_open": "yes"}, slots={})

    def test_reduction_only_discards_tiny_collapsed_shells(self):
        # A valid solid and the two coincident faces of a collapsed satellite.
        pos = np.vstack((self.xyz, .5 + self.xyz[:3] * .001))
        faces = np.vstack((self.faces, [5, 6, 4], [6, 5, 4]))
        topo = quality.topology_summary(pos, faces)
        self.assertEqual(quality.quality_codes(topo, 6, strict=True), ["MESH_OVERLAP"])
        drop = quality.collapsed_islands(pos, faces)
        self.assertCountEqual(drop, [4, 5, 6])
        kept = faces[~np.isin(faces, drop).any(axis=1)]
        self.assertEqual(quality.quality_codes(quality.topology_summary(pos, kept), len(kept), strict=True), [])
        for other in (faces[:-1], np.vstack((faces, [4, 0, 1])), np.vstack((faces[:-1], faces[-2]))):
            self.assertFalse(quality.collapsed_islands(pos, other))
        self.assertFalse(quality.collapsed_islands(pos, np.array([[0, 1, 2], [2, 1, 0]])))

    def test_fill_enclosed_void_but_preserve_exterior(self):
        wall = np.zeros((9, 9, 9), bool)
        wall[2:7, 2:7, 2:7] = True
        wall[3:6, 3:6, 3:6] = False
        self.assertFalse(quality.exterior(wall)[4, 4, 4])
        wall[4, 4, 6] = False
        np.testing.assert_array_equal(quality.exterior(wall), ~wall)

    def test_detect_fragmentation_and_silhouette_loss(self):
        before = {"bbox_size": [1, 1, 1], "topology": {"components": 1}}
        after = {"bbox_size": [1, .5, 1], "topology": {"components": 20}}
        self.assertEqual(quality.regression_codes(before, before), [])
        self.assertEqual(quality.regression_codes(before, after), ["MESH_BOUNDS", "MESH_FRAGMENTED"])

    def test_decode_and_texture_are_separate(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
            source = Path(temp) / "object.png"
            Image.new("RGBA", (4, 4), (120, 50, 10, 255)).save(source)
            settings = {"kind": "mesh", "seed": 21, "matte": "auto"}
            raw = spatial.trellis(settings, source)
            surface = Path(temp) / "surface.glb"
            pbr = spatial.trellis(settings, source, surface)
            def find(graph, kind):
                return next(n["inputs"] for n in graph.values() if n["class_type"] == kind)
            dense = find(raw, "SaveGLB")["mesh"][0]
            self.assertEqual(raw[dense]["class_type"], "VaeDecodeShapeTrellis")
            self.assertEqual(find(pbr, "Load3DAdvanced")["model_file"], str(surface))
            self.assertEqual(find(pbr, "VaeDecodeTextureTrellis")["shape_subdivides"], [dense, 1])
            self.assertEqual(find(pbr, "KSampler")["seed"], find(raw, "KSampler")["seed"])

    def test_mesh_preflight_reads_shared_alpha(self):
        import comfy_graphs
        with tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
            home = Path(temp)
            source = "output/artpipe/run/cutout/pass-01.png"
            (home / source).parent.mkdir(parents=True)
            image = Image.new("RGBA", (4, 4))
            image.putpixel((2, 2), (10, 20, 30, 255))
            image.save(home / source)
            with mock.patch.multiple(comfy_graphs, runtime_home=home, code_root=home / "checkout"):
                graph = comfy_graphs.build({"kind": "mesh", "input": source})
            types = {node["class_type"] for node in graph.values()}
            self.assertIn("InvertMask", types)
            self.assertNotIn("RemoveBackground", types)

    def test_mesh_preflight_validates_headless_viewport(self):
        import comfy_graphs
        schema = {"Load3DAdvanced": {"input": {"required": {
            "model_file": ["COMBO", {"options": ["none"]}], "viewport_state": ["LOAD_3D", {}],
            "width": ["INT"], "height": ["INT"]}}}}
        for material, paint in (("pbr", "BakeTextureFromVoxel"), ("vertex", "PaintMesh"), ("clay", None)):
            graph = comfy_graphs.build({"kind": "mesh", "input": "@source", "material": material})
            loader = {k: v for k, v in graph.items() if v["class_type"] == "Load3DAdvanced"}
            self.assertEqual(bool(loader), material != "clay")
            if paint:
                self.assertIn(paint, [v["class_type"] for v in graph.values()])
                self.assertFalse(comfy_graphs.validate_graph(loader, schema, "asset"))
                node, = loader.values()
                node["inputs"]["viewport_state"] = "bad"
                error, = comfy_graphs.validate_graph(loader, schema, "asset")
                self.assertEqual(error["cause"], "type_mismatch")
        for field, cls in (("viewport_state", "Other"), ("other", "Load3DAdvanced")):
            self.assertTrue(comfy_graphs._input_error({}, ["LOAD_3D"], {}, {}, field, cls))

    def test_failed_conditioning_stops_before_texturing(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
            dest = Path(temp)
            decoded = dest / "pass-01.glb"
            decoded.write_bytes(b"input")
            render = mock.Mock(return_value=decoded)
            spatial.write_json(dest/"stages.json", [{"stage": "repair", "ok": False, "codes": ["MESH_TORN"]}])
            with (mock.patch.object(spatial, "trellis", return_value={}), BARE(),
                  mock.patch.object(spatial, "run_blender"),
                  self.assertRaises(quality.QualityError)):
                spatial.spatial({"kind":"mesh", "input":"source.png"}, dest, Path, render)
            render.assert_called_once()
            self.assertEqual((dest/"decoded.glb").read_bytes(), b"input")
            self.assertFalse(json.loads((dest/"mesh.json").read_text())["ok"])

    def test_material_pass_checks_attribute_and_triangle_loss(self):
        topo = quality.topology_summary(self.xyz, self.faces)
        for material, expected in (("pbr", "MESH_TEXTURE_MISSING"), ("vertex", "MESH_COLOR_MISSING")):
            with self.subTest(material=material), tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
                dest = Path(temp)
                raw, surface, output = (dest / name for name in ("pass-01.glb", "surface.glb", "pass-02.glb"))
                for path in (raw, surface, output):
                    path.touch()
                stages = [{"triangles": 4, "ok": True}, {"triangles": 2, "ok": False}]
                spatial.write_json(dest/"stages.json", stages)
                def inspection(path, **kwargs):
                    geometry = {"topology": topo, "vertices": 4, "triangles": 4 if path == surface else 3,
                                "attributes": ["POSITION", "NORMAL"]}
                    return {"geometry": geometry, "images": {"items": []}}, []
                with (mock.patch.object(spatial, "trellis", return_value={}), BARE(),
                      mock.patch.object(spatial, "glb_info", return_value={}),
                      mock.patch("glbcheck._inspect", side_effect=inspection),
                      mock.patch.object(spatial, "run_blender"), self.assertRaises(quality.QualityError)):
                    spatial.spatial({"kind":"mesh", "input":"a.png", "material":material},
                                    dest, Path, mock.Mock(side_effect=[raw, output]))
                audit = json.loads((dest/"mesh.json").read_text())
                self.assertFalse(audit["ok"])
                self.assertEqual(audit["selected_stage"], 0)
                self.assertEqual(audit["codes"], [expected, "MESH_FACE_LOSS"])
                self.assertTrue(surface.exists())

    def test_rejected_reduction_explains_target_miss(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
            dest = Path(temp)
            raw = dest / "pass-01.glb"
            raw.touch()
            (dest / "surface.glb").touch()
            stages = [{"triangles": 4, "ok": True, "removed_flakes": 3, "repair_cells": 512,
                       "volume_256": 1., "volume": .6, "warning": quality.volume_warning(.6, 1.)},
                      {"triangles": 2, "ok": False, "codes": ["MESH_OVERLAP"]}]
            spatial.write_json(dest/"stages.json", stages)
            geometry = {"topology": quality.topology_summary(self.xyz, self.faces), "vertices": 4,
                        "triangles": 4, "attributes": ["POSITION", "NORMAL"]}
            inspection = {"geometry": geometry, "images": {"items": []}}, []
            with (mock.patch.object(spatial, "trellis", return_value={}),
                  mock.patch.object(spatial, "glb_info", return_value={}),
                  mock.patch("glbcheck._inspect", return_value=inspection),
                  mock.patch.object(spatial, "run_blender")):
                spatial._reconstruct({"material": "clay", "faces": 2}, dest, "source.png",
                                     mock.Mock(return_value=raw))
            audit = json.loads((dest/"mesh.json").read_text())
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["target_triangles"], 2)
            self.assertEqual(audit["removed_flakes"], 3)
            self.assertIn("MESH_VOLUME", audit["warnings"][0])
            self.assertFalse(audit["target_met"])
            self.assertEqual(audit["target_miss_codes"], ["MESH_OVERLAP"])

    def test_json_cli_exposes_codes(self):
        out = io.StringIO()
        with (mock.patch.object(main, "main", side_effect=quality.QualityError(["MESH_TORN"], "Crease")),
              redirect_stdout(out)):
            self.assertEqual(main.cli(), 1)
        self.assertEqual(json.loads(out.getvalue())["codes"], ["MESH_TORN"])

        codes = ["MESH_TORN", "MESH_EMPTY"]
        out = io.StringIO()
        with (mock.patch.object(main, "main", side_effect=quality.QualityError(codes, "Crease")),
              redirect_stdout(out)):
            self.assertEqual(main.cli(), 1)
        result = json.loads(out.getvalue())
        self.assertEqual(result["codes"], codes)
        self.assertEqual(result["error"], "MESH_TORN, MESH_EMPTY: Crease")

    def test_glb_staged_through_loopback(self):
        import comfy_graphs
        for field, filename, valid in (("model_file", "shape.glb", True), ("model_file", "shape.OBJ", False),
                                       ("another", "shape.glb", False)):
            issue = comfy_graphs._input_error(filename, [["old.glb"]], {}, {}, field, "Load3DAdvanced")
            self.assertEqual(issue is None, valid)
        with tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
            source = Path(temp) / "surface.glb"
            source.write_bytes(b"mesh data")
            name = main.sha(source) + ".glb"
            response = {"name": name, "subfolder": "3d/artpipe"}
            with (mock.patch.object(main, "api", return_value=response) as upload,
                  mock.patch.object(main, "runtime_path", return_value=Path(temp) / "absent")):
                self.assertEqual(main.stage(source, model=True), "3d/artpipe/" + name)
                self.assertEqual(upload.call_args.args[0], "/upload/image")
                self.assertIn(b"mesh data", upload.call_args.args[1])
                with self.assertRaisesRegex(ValueError, "raster"):
                    main.stage(source)


    def test_multiple_mesh_surfaces_keep_seeds_and_paths(self):
        for count in (2, 3, 5):
            with self.subTest(count=count), tempfile.TemporaryDirectory(dir=ROOT/"data/artpipe/tmp") as temp:
                dest = Path(temp)
                seen = []
                def reconstruct(job, folder, source, render, subject):
                    self.assertEqual(job["batch_size"], 1)
                    seen.append(job["seed"])
                    result = dest / f"pass-{len(seen):02d}.glb"
                    result.write_text(str(job["seed"]))
                    return result
                job = {"kind": "mesh", "seed": 17, "input": "source.png", "batch_size": count}
                with BARE(), mock.patch.object(spatial, "_reconstruct", side_effect=reconstruct):
                    first = spatial.spatial(job, dest, Path, mock.Mock())
                self.assertEqual(first, dest / "pass-01.glb")
                self.assertEqual(seen, list(range(17, 17+count)))
                self.assertEqual([int((f / first.name).read_text()) for f in contract.batch_dirs(dest, count)], seen)


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.triangles = np.array([[[0.,0,0], [1,0,0], [0,1,0]], [[0.,0,0], [3,0,0], [0,3,0]]])
        self.uvs = np.array([[[0.,0], [.5,0], [0,.5]], [[.5,.5], [1,.5], [.5,1]]])

    def test_area_weighted_over_covered_pixels(self):
        blue = np.full((8,8), 255)
        blue[4:,4:] = 0
        ao = 255-blue
        audit = projection.projection_audit(self.triangles, self.uvs, blue, ao)
        self.assertTrue(audit["ok"])
        audit = projection.projection_audit(self.triangles, self.uvs, blue, ao,
                                            limits={"max_negative_z_fraction": .01, "max_zero_ao_fraction": .05})
        self.assertAlmostEqual(audit["negative_z_fraction"], .9)
        self.assertAlmostEqual(audit["zero_ao_fraction"], .1)
        self.assertEqual(audit["codes"], ["PROJECTION_NEGATIVE_Z", "PROJECTION_ZERO_AO"])

    def test_padding_excluded_and_projection_misses_rejected(self):
        channel = np.full((8,8), 255)
        channel[:4,4:] = 0
        self.assertTrue(projection.projection_audit(self.triangles, self.uvs, channel, channel)["ok"])
        miss = np.zeros_like(channel, dtype=bool)
        miss[4:,4:] = True
        audit = projection.projection_audit(self.triangles, self.uvs, channel, channel, miss)
        self.assertTrue(audit["ok"])
        audit = projection.projection_audit(self.triangles, self.uvs, channel, channel, miss,
                                            limits={"max_miss_fraction": .05})
        self.assertEqual(audit["codes"], ["PROJECTION_MISSED"])
        with self.assertRaisesRegex(ValueError, "MESH_UV_EMPTY"):
            projection.projection_audit(self.triangles, self.uvs * 0., channel, channel)

    def test_replace_opposite_samples_without_crossing_gutters(self):
        coverage = np.array([[True, True, False, True]])
        rejected = np.array([[False, True, False, True]])
        values = np.array([[7, 0, 8, 0]])
        normals = values * 2
        unfilled = projection.replace_rejected(coverage, rejected, (values, normals), 2)
        np.testing.assert_array_equal(unfilled, [[False, False, False, True]])
        np.testing.assert_array_equal(values, [[7, 7, 8, 0]])
        np.testing.assert_array_equal(normals, values * 2)

    def test_unrecovered_area_can_fail_even_when_raw_misses_pass(self):
        # Equal-size UV islands, unequal surface areas. Valid paint is also black.
        channel = np.full((8, 8), 255)
        for scale in (1, 2, 3, 5, 8, 9, 10, 11, 15, 30):
            expected = 1 / (1 + scale**2)
            codes = ["PROJECTION_FALLBACK"] if expected > .01 else []
            with self.subTest(scale=scale):
                triangles = np.array([self.triangles[0], self.triangles[0] * scale])
                misses = np.zeros_like(channel, bool)
                misses[:4, :4] = True
                coverage = np.zeros_like(misses)
                audit = projection.projection_audit(triangles, self.uvs, channel, channel, misses, coverage)
                self.assertTrue(audit["ok"])
                unfilled = projection.replace_rejected(coverage, misses, (np.zeros_like(channel),), 2)
                projection.audit_fallback(audit, triangles, self.uvs, unfilled)
                self.assertEqual(audit["unfilled_texels"], 10)
                self.assertEqual(audit["fallback_triangles"], 1)
                self.assertAlmostEqual(audit["fallback_fraction"], expected)
                self.assertTrue(audit["ok"])
                projection.audit_fallback(audit, triangles, self.uvs, unfilled, max_fraction=expected)
                self.assertTrue(audit["ok"])
                projection.audit_fallback(audit, triangles, self.uvs, unfilled, max_fraction=.01)
                self.assertEqual(audit["codes"], codes)
                self.assertEqual(audit["ok"], not codes)
