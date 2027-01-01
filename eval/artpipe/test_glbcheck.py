"""Offline unit tests for tools/artpipe/glbcheck.py.

Run with:
  PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/data/artpipe/tmp" PYTHONPATH=tools/artpipe \
    comfyui/.venv/bin/python -B -m unittest discover -s eval/artpipe -p test_glbcheck.py
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools/artpipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools/artpipe"))

import glbcheck


def _pack_glb(doc: dict, bin_blob: bytes | None = None) -> bytes:
    json_bytes = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)
    chunks = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    if bin_blob is not None:
        padded = bin_blob + b"\x00" * (-len(bin_blob) % 4)
        chunks += struct.pack("<I4s", len(padded), b"BIN\x00") + padded
    total = 12 + len(chunks)
    return struct.pack("<4sII", b"glTF", 2, total) + chunks


def _tiny_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (4, 4), (64, 180, 220, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _minimal_triangle_doc_and_bin(
    *,
    mode: int = 4,
    indexed: bool = True,
    with_animation: bool = False,
    anim_times: tuple[float, ...] = (0.0, 0.5),
    with_skin: bool = False,
    extra_nodes: int = 1,
    positions: tuple[float, ...] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
) -> tuple[dict, bytearray]:
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:
            v["target"] = target
        views.append(v)
        blob.extend(data)
        return len(views) - 1

    vcount = len(positions) // 3
    pos_bv = add_view(struct.pack(f"<{len(positions)}f", *positions), 34962)
    xs = positions[0::3]
    ys = positions[1::3]
    zs = positions[2::3]
    pos_acc = len(accessors)
    accessors.append(
        {
            "bufferView": pos_bv,
            "componentType": 5126,
            "count": vcount,
            "type": "VEC3",
            "min": [min(xs), min(ys), min(zs)],
            "max": [max(xs), max(ys), max(zs)],
        }
    )

    nrm_bv = add_view(struct.pack(f"<{3 * vcount}f", *([0.0, 0.0, 1.0] * vcount)), 34962)
    nrm_acc = len(accessors)
    accessors.append(
        {"bufferView": nrm_bv, "componentType": 5126, "count": vcount, "type": "VEC3"}
    )

    prim: dict = {"attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc}, "mode": mode}

    if indexed:
        idx_vals = tuple(range(vcount))
        idx_bv = add_view(struct.pack(f"<{len(idx_vals)}H", *idx_vals), 34963)
        idx_acc = len(accessors)
        accessors.append(
            {"bufferView": idx_bv, "componentType": 5123, "count": len(idx_vals), "type": "SCALAR"}
        )
        prim["indices"] = idx_acc

    nodes: list[dict] = [
        {"name": f"MeshNode_{i}", "mesh": 0, "translation": [float(i), 0.0, 0.0]}
        for i in range(extra_nodes)
    ]
    doc: dict = {
        "asset": {"version": "2.0", "generator": "test_glbcheck"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": [{"name": "TriMesh", "primitives": [prim]}],
        "bufferViews": views,
        "accessors": accessors,
        "buffers": [{"byteLength": 0}],
    }

    target_node = 0
    if with_skin:
        j_bv = add_view(struct.pack(f"<{4 * vcount}B", *([0, 0, 0, 0] * vcount)), 34962)
        w_bv = add_view(struct.pack(f"<{4 * vcount}f", *([1.0, 0.0, 0.0, 0.0] * vcount)), 34962)
        j_acc = len(accessors)
        accessors.append(
            {"bufferView": j_bv, "componentType": 5121, "count": vcount, "type": "VEC4"}
        )
        w_acc = len(accessors)
        accessors.append(
            {"bufferView": w_bv, "componentType": 5126, "count": vcount, "type": "VEC4"}
        )
        prim["attributes"]["JOINTS_0"] = j_acc
        prim["attributes"]["WEIGHTS_0"] = w_acc

        ident = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ]
        ibm_bv = add_view(struct.pack("<16f", *ident))
        ibm_acc = len(accessors)
        accessors.append(
            {"bufferView": ibm_bv, "componentType": 5126, "count": 1, "type": "MAT4"}
        )
        joint_idx = len(nodes)
        nodes.append({"name": "RootJoint"})
        doc["scenes"][0]["nodes"].append(joint_idx)
        nodes[0]["skin"] = 0
        doc["skins"] = [{"joints": [joint_idx], "skeleton": joint_idx, "inverseBindMatrices": ibm_acc}]
        target_node = joint_idx

    if with_animation:
        t_bv = add_view(struct.pack(f"<{len(anim_times)}f", *anim_times))
        t_acc = len(accessors)
        accessors.append(
            {
                "bufferView": t_bv,
                "componentType": 5126,
                "count": len(anim_times),
                "type": "SCALAR",
                "min": [min(anim_times)],
                "max": [max(anim_times)],
            }
        )
        vals = []
        for idx in range(len(anim_times)):
            vals.extend([float(idx), 0.0, 0.0])
        v_bv = add_view(struct.pack(f"<{len(vals)}f", *vals))
        v_acc = len(accessors)
        accessors.append(
            {"bufferView": v_bv, "componentType": 5126, "count": len(anim_times), "type": "VEC3"}
        )
        doc["animations"] = [
            {
                "name": "Walk",
                "samplers": [{"input": t_acc, "output": v_acc, "interpolation": "LINEAR"}],
                "channels": [{"sampler": 0, "target": {"node": target_node, "path": "translation"}}],
            }
        ]

    doc["buffers"][0]["byteLength"] = len(blob)
    return doc, blob


class GlbCheckTests(unittest.TestCase):
    def setUp(self):
        tmp_root = ROOT / "data/artpipe/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tmp_root)
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name)

    def _write_fixture(self, name: str, raw: bytes) -> Path:
        p = self.tmp / name
        p.write_bytes(raw)
        return p

    def test_signed_bytes_matrix_padding_and_triangle_index_order(self):
        import numpy as np

        rows = [{"bufferView": 0, "componentType": 5120, "type": "VEC2", "count": 2}]
        arrays = glbcheck._read_accessor_array(0, rows, [{"buffer": 0, "byteLength": 4}],
                                               [bytes([255, 127, 128, 0])])
        np.testing.assert_array_equal(arrays, [[-1, 127], [-128, 0]])
        self.assertEqual([glbcheck._element_byte_size("MAT3", size) for size in (1, 2, 4)], [12, 24, 36])
        self.assertEqual([glbcheck._element_byte_size("MAT2", size) for size in (1, 2, 4)], [8, 8, 16])
        strip = glbcheck._triangle_indices(5, np.array([0, 1, 2, 3, 4]))
        np.testing.assert_array_equal(strip, [[0, 1, 2], [1, 3, 2], [2, 3, 4]])
        np.testing.assert_array_equal(glbcheck._triangle_indices(4, np.array([2, 4, 5, 1])), [[2, 4, 5]])

    def test_node_matrix_recovery_and_rotated_hierarchy_bounds(self):
        import numpy as np

        errors = []
        result = glbcheck._node_local_matrix({"matrix": [float("nan")] * 16}, 2, errors)
        np.testing.assert_array_equal(result, np.eye(4))
        self.assertEqual(errors, ["nodes[2].matrix contains non-finite values."])
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["nodes"][0]["translation"] = [1, 2, 3]
        doc["nodes"].append({"children": [0], "rotation": [0, 0, .5, .5], "scale": [2, 3, 1]})
        doc["scenes"][0]["nodes"] = [1]
        report = glbcheck.inspect_glb(self._write_fixture("rotated.glb", _pack_glb(doc, blob)))
        self.assertEqual(report["bounds"], {"min": [-9., 2., 3.], "max": [-6., 4., 3.], "size": [3., 2., 0.]})

    def test_strip_indices_reference_must_fall_within_the_accessor_table(self):
        doc, blob = _minimal_triangle_doc_and_bin(mode=5)
        path = self._write_fixture("strip.glb", _pack_glb(doc, blob))
        result = glbcheck.inspect_glb(path)
        self.assertEqual(result["geometry"]["draw_calls"], 1)
        doc["meshes"][0]["primitives"][0]["indices"] = len(doc["accessors"])
        path.write_bytes(_pack_glb(doc, blob))
        with self.assertRaisesRegex(ValueError, r"indices references invalid accessor 3\."):
            glbcheck.inspect_glb(path)

    def test_skin_reports_root_and_animation_requirements(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, with_skin=True)
        path = self._write_fixture("rig.glb", _pack_glb(doc, blob))
        checked = glbcheck.inspect_glb(path, require_animation=True, require_skin=True)
        self.assertIn("skin", checked)
        doc["skins"][0]["skeleton"] = 0
        path.write_bytes(_pack_glb(doc, blob))
        with self.assertRaisesRegex(ValueError, "^Skin skeleton must be an ancestor of all joints$"):
            glbcheck.inspect_glb(path, require_skin=True)
        doc["skins"][0]["skeleton"] = 1
        doc["animations"][0]["channels"][0]["target"]["node"] = 0
        path.write_bytes(_pack_glb(doc, blob))
        with self.assertRaisesRegex(ValueError, "^Expected animation targeting skin joints$"):
            glbcheck.inspect_glb(path, require_animation=True, require_skin=True)

    def test_control_bones_beside_the_body_need_only_a_common_node(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, with_skin=True)
        skin, control = doc["skins"][0], len(doc["nodes"])
        joint = skin["joints"][0]
        doc["nodes"] += [{"name": "Foot target"}, {"name": "Armature", "children": [joint, control]}]
        skin["joints"].append(control)
        for key in ("inverseBindMatrices", "skeleton"):
            skin.pop(key, None)
        above = doc["nodes"].index(doc["nodes"][-1])
        scene = [n for n in doc["scenes"][0]["nodes"] if n != joint]
        path = self._write_fixture("control.glb", b"")
        doc["scenes"][0]["nodes"] = [*scene, above]
        path.write_bytes(_pack_glb(doc, blob))
        self.assertIn("skin", glbcheck.inspect_glb(path, require_skin=True))
        doc["nodes"][above]["children"] = [joint]
        doc["scenes"][0]["nodes"] = [*scene, above, control]
        path.write_bytes(_pack_glb(doc, blob))
        with self.assertRaisesRegex(ValueError, "one common node above"):
            glbcheck.inspect_glb(path, require_skin=True)

    def test_meshopt_fallback_buffers_and_bounds_are_reported_without_decompression(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["nodes"][0]["translation"] = [2, 4, 6]
        doc["extensionsUsed"] = ["EXT_meshopt_compression"]
        doc["buffers"].append({"byteLength": 36, "extensions": {"EXT_meshopt_compression": {"fallback": True}}})
        view = doc["bufferViews"][0]
        view.update(buffer=1, extensions={"EXT_meshopt_compression": {
            "buffer": 0, "byteOffset": 0, "byteLength": 36, "byteStride": 12, "count": 3, "mode": "ATTRIBUTES",
        }})
        report = glbcheck.inspect_glb(self._write_fixture("compressed.glb", _pack_glb(doc, blob)), check_quality=False)
        self.assertEqual(report["bounds"], {"min": [2., 4., 6.], "max": [3., 5., 6.], "size": [1., 1., 0.]})
        self.assertEqual(report["geometry"]["compressed_primitives"], 1)
        self.assertIn("buffers[1] is an EXT_meshopt_compression fallback buffer; compressed bufferViews were not decoded.",
                      report["limitations"])

    def test_world_bounds_include_compressed_and_uncompressed_primitives_in_one_mesh(self):
        import copy

        doc, blob = _minimal_triangle_doc_and_bin()
        doc["nodes"][0]["translation"] = [2, 4, 6]
        doc["extensionsUsed"] = ["EXT_meshopt_compression"]
        doc["buffers"].append({"byteLength": 36, "extensions": {"EXT_meshopt_compression": {"fallback": True}}})
        view = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 1, "byteLength": 36, "byteStride": 12, "extensions": {
            "EXT_meshopt_compression": {"buffer": 0, "byteOffset": 0, "byteLength": 36,
                                       "byteStride": 12, "count": 3, "mode": "ATTRIBUTES"},
        }})
        acc = len(doc["accessors"])
        doc["accessors"].append(dict(doc["accessors"][0], bufferView=view, min=[10, 2, 0], max=[11, 3, 0]))
        primitives = doc["meshes"][0]["primitives"]
        compressed = copy.deepcopy(primitives[0])
        compressed["attributes"]["POSITION"] = acc
        primitives.append(compressed)
        report = glbcheck.inspect_glb(self._write_fixture("mixed.glb", _pack_glb(doc, blob)), check_quality=False)
        self.assertEqual(report["geometry"]["compressed_primitives"], 1)
        self.assertEqual(report["bounds"], {"min": [2., 4., 6.], "max": [13., 7., 6.], "size": [11., 3., 0.]})
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["bufferViews"][0]["extensions"] = {}
        doc["extensionsUsed"] = ["EXT_meshopt_compression"]
        report = glbcheck.inspect_glb(self._write_fixture("plain.glb", _pack_glb(doc, blob)))
        self.assertEqual(report["geometry"]["compressed_primitives"], 0)
        self.assertEqual(report["geometry"]["topology"]["checked_primitives"], 1)
        self.assertFalse(any("sparse POSITION" in line for line in report["limitations"]))

    def test_node_errors_report_exact_invalid_camera_and_child(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["nodes"][0].update(camera=2, children=[False])
        report, errors = glbcheck._inspect(self._write_fixture("camera.glb", _pack_glb(doc, blob)))
        self.assertEqual(errors, ["nodes[0].camera index 2 is out of range.",
                                  "nodes[0].children contains out-of-range node index False."])
        self.assertFalse(report["ok"])

    def test_animation_structure_skips_malformed_samplers_and_reports_duration(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, anim_times=(0., .5000014))
        path = self._write_fixture("action.glb", _pack_glb(doc, blob))
        report = glbcheck.inspect_glb(path, require_animation=True)
        row, = report["action_readiness"]["animations"]
        self.assertEqual((row["start_seconds"], row["end_seconds"], row["duration_seconds"]), (0., .500001, .500001))
        for field, bad, error in (
            ("interpolation", "BOGUS", "interpolation 'BOGUS' is invalid."),
            ("input", 999, "input accessor 999 is invalid."),
            ("output", 999, "output accessor 999 is invalid."),
        ):
            with self.subTest(field=field):
                anim = doc["animations"][0]
                good, = anim["samplers"]
                anim["samplers"] = [dict(good, **{field: bad})]
                path.write_bytes(_pack_glb(doc, blob))
                report, errors = glbcheck._inspect(path)
                self.assertEqual(errors, ["animations[0].samplers[0]." + error])
                row, = report["action_readiness"]["animations"]
                self.assertEqual((row["max_keyframes"], row["duration_seconds"], row["usable"]), (0, 0., False))
                anim["samplers"] = [good]
        doc["animations"][0]["channels"] = {}
        path.write_bytes(_pack_glb(doc, blob))
        with self.assertRaisesRegex(ValueError, r"must define 'channels' and 'samplers' arrays\."):
            glbcheck.inspect_glb(path)

    def test_morph_channel_without_node_has_no_morph_count(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True)
        anim, = doc["animations"]
        anim["channels"][0]["target"] = {"path": "weights"}
        output = doc["accessors"][anim["samplers"][0]["output"]]
        output.update(type="SCALAR", count=1)
        report = glbcheck.inspect_glb(self._write_fixture("target-less.glb", _pack_glb(doc, blob)))
        row, = report["action_readiness"]["animations"]
        self.assertEqual((row["issues"], row["targeted_nodes"], row["usable"]), (
            ["Animation channels do not target any scene node."], 0, False,
        ))
        anim["channels"][0]["target"]["node"] = 0
        doc["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 1}]
        with self.assertRaisesRegex(ValueError, "^animations\\[0\\].channels\\[0\\] weights output count 1 != expected 2\\.$"):
            glbcheck.inspect_glb(self._write_fixture("morph-count.glb", _pack_glb(doc, blob)))

    def test_module_contract_and_validate(self):
        self.assertEqual(glbcheck.REQUIRED, "input")
        self.assertEqual(
            glbcheck.FIELDS.split(),
            ["input", "max_triangles", "require_animation", "require_skin", "allow_open", "compare", "stl_scale"],
        )
        # Valid parameter combinations (including @step refs and core metadata keys)
        glbcheck.validate({"id": "chk", "kind": "glbcheck", "seed": 42, "input": "@prop"})
        glbcheck.validate(
            {"input": "input/prop.glb", "max_triangles": 16000, "require_animation": False}
        )
        glbcheck.validate({"input": "@mesh", "max_triangles": None, "require_animation": True})
        # Lightweight preflight: core checks REQUIRED separately, valid params alone succeed
        glbcheck.validate({"max_triangles": 500, "require_animation": False})

        bad_jobs = [
            "not-a-dict",
            {"input": ""},
            {"input": "   "},
            {"input": 123},
            {"input": "a.glb", "max_triangles": 0},
            {"input": "a.glb", "max_triangles": -10},
            {"input": "a.glb", "max_triangles": True},
            {"input": "a.glb", "max_triangles": 12.5},
            {"input": "a.glb", "max_triangles": "100"},
            {"input": "a.glb", "require_animation": 1},
            {"input": "a.glb", "require_animation": "true"},
            {"input": "a.glb", "require_animation": None},
            {"input": "a.glb", "require_skin": 1},
            {"input": "a.glb", "unknown_flag": True},
            {"input": "a.glb", "allow_open": 1},
            {"input": "a.glb", "compare": "b.fbx", "stl_scale": .1},
            {"input": "a.glb", "compare": "b.stl", "stl_scale": float("nan")},
            {"input": "a.glb", "stl_scale": 1},
        ]
        for job in bad_jobs:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {job!r}"):
                glbcheck.validate(job)

    def test_large_overlapping_mesh_fails_with_counts_and_codes(self):
        # Exercise the previous skip boundary without a large coordinate buffer.
        doc, blob = _minimal_triangle_doc_and_bin()
        count = 200_001
        acc = doc["accessors"][-1]
        view = doc["bufferViews"][acc["bufferView"]]
        blob.extend(struct.pack("<3H", 0, 1, 2) * (count-1))
        view["byteLength"] = count * 6
        acc["count"] = count * 3
        doc["buffers"][0]["byteLength"] = len(blob)
        path = self._write_fixture("dense.glb", _pack_glb(doc, bytes(blob)))
        glbcheck.glbcheck({"input": str(path)}, self.tmp, Path, None)
        report = json.loads((self.tmp / "glbcheck.json").read_text())
        self.assertTrue(report["ok"])
        self.assertIn("MESH_OVERLAP", report["codes"])
        self.assertIn("MESH_NONMANIFOLD", report["codes"])
        topo = report["geometry"]["topology"]
        self.assertEqual(topo["checked_primitives"], 1)
        self.assertEqual(topo["skipped_primitives"], 0)
        self.assertEqual(topo["duplicate_triangles"], count-1)
        self.assertEqual(topo["nonmanifold_edges"], 3)

    def test_open_surface_policy(self):
        verts = tuple(coord for i in range(5) for pt in ((i,0,0), (i,1,0), (i+.5,0,0)) for coord in pt)
        doc, blob = _minimal_triangle_doc_and_bin(positions=verts)
        path = self._write_fixture("open.glb", _pack_glb(doc, bytes(blob)))
        with self.assertRaisesRegex(ValueError, "MESH_TORN"):
            glbcheck.inspect_glb(path)
        self.assertTrue(glbcheck.inspect_glb(path, allow_open=True)["ok"])

    def test_flaws_the_source_already_had_are_no_errors(self):
        def strip(name, n):
            verts = tuple(coord for i in range(n) for pt in ((i,0,0), (i,1,0), (i+.5,0,0)) for coord in pt)
            doc, blob = _minimal_triangle_doc_and_bin(positions=verts)
            return self._write_fixture(name, _pack_glb(doc, bytes(blob)))
        small, large = strip("small.glb", 5), strip("large.glb", 9)
        report, errors, kept = glbcheck.inspect_kept(large, [large])
        self.assertEqual((errors, kept, report["codes"]), ([], True, ["MESH_TORN"]))
        _, errors, kept = glbcheck.inspect_kept(large, [small])
        self.assertRegex(errors[0], "MESH_TORN")
        self.assertFalse(kept)
        self.assertTrue(glbcheck.inspect_kept(large, [large], max_triangles=1)[1])  # other errors stay
        was = {p: glbcheck._inspect(p, check_quality=False)[0] for p in (small, large)}
        self.assertEqual(glbcheck.new_flaws(was[large], was[large]["geometry"]["topology"]), set())
        self.assertEqual(glbcheck.new_flaws(was[large], was[small]["geometry"]["topology"]), {"MESH_TORN"})

    def test_welds_material_boundaries_within_a_mesh(self):
        doc, blob = _minimal_triangle_doc_and_bin(positions=(0,0,0, 1,0,0, 0,1,0, 0,0,1))
        primitives = doc["meshes"][0]["primitives"]
        # Split a tetrahedron across two draw calls sharing a POSITION accessor.
        doc["materials"] = [{}, {}]
        prim = primitives.pop()
        for i, faces in enumerate(((0,2,1, 0,1,3), (1,2,3, 2,0,3))):
            view = {"buffer": 0, "byteOffset": len(blob), "byteLength": 12}
            blob.extend(struct.pack("<6H", *faces))
            primitives.append(dict(prim, indices=len(doc["accessors"]), material=i))
            doc["accessors"].append({"bufferView": len(doc["bufferViews"]), "type": "SCALAR",
                                     "componentType": 5123, "count": 6})
            doc["bufferViews"].append(view)
        doc["buffers"][0]["byteLength"] = len(blob)
        path = self._write_fixture("split.glb", _pack_glb(doc, bytes(blob)))
        topo = glbcheck.inspect_glb(path)["geometry"]["topology"]
        self.assertEqual((topo["checked_primitives"], topo["components"], topo["open_edges"]), (2, 1, 0))

    def test_synthetic_multipart_prop_budget_and_readonly(self):
        doc, blob = _minimal_triangle_doc_and_bin(
            positions=(0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5, 0.0)
        )
        doc["materials"] = [{"name": "Painted body"}]
        prim = dict(doc["meshes"][0]["primitives"][0], material=0)
        doc["meshes"] = [{"name": f"Part_{i}", "primitives": [dict(prim)]} for i in range(6)]
        doc["nodes"] = [{"name": f"Node_{i}", "mesh": i} for i in range(6)]
        doc["scenes"] = [{"nodes": list(range(6))}]
        prop = self._write_fixture("multipart_prop.glb", _pack_glb(doc, bytes(blob)))

        before_sha = hashlib.sha256(prop.read_bytes()).hexdigest()
        report = glbcheck.inspect_glb(prop, max_triangles=10, require_animation=False)
        after_sha = hashlib.sha256(prop.read_bytes()).hexdigest()
        self.assertEqual(before_sha, after_sha)
        self.assertTrue(report["ok"])
        self.assertTrue(report["self_contained"]["ok"])
        self.assertEqual(report["geometry"]["triangles"], 6)
        self.assertEqual(report["geometry"]["meshes"], 6)
        self.assertEqual(report["materials"]["count"], 1)
        self.assertFalse(report["action_readiness"]["ready"])
        self.assertTrue(report["budget"]["within_budget"])
        self.assertEqual(report["budget"]["headroom"], 4)
        self.assertAlmostEqual(report["bounds"]["size"][1], 0.5, places=3)
        self.assertTrue(any("draw calls" in w for w in report["warnings"]))
        self.assertTrue(report["limitations"])

        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(prop, max_triangles=4)
        self.assertIn("Triangle budget exceeded", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(prop, require_animation=True)
        self.assertIn("Action readiness", str(ctx.exception))

    def test_synthetic_unlit_textured_card_scene(self):
        quad = (-0.5, -0.5, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5, 0.0, -0.5, 0.5, 0.0)
        doc, blob = _minimal_triangle_doc_and_bin(mode=5, indexed=False, positions=quad)
        while len(blob) % 4:
            blob.append(0)
        uv_off = len(blob)
        uv_data = struct.pack("<8f", 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0)
        blob.extend(uv_data)
        uv_bv = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": uv_off, "byteLength": len(uv_data), "target": 34962}
        )
        uv_acc = len(doc["accessors"])
        doc["accessors"].append(
            {"bufferView": uv_bv, "componentType": 5126, "count": 4, "type": "VEC2"}
        )

        png_bytes = _tiny_png_bytes()
        img_views = []
        for _ in range(2):
            while len(blob) % 4:
                blob.append(0)
            off = len(blob)
            blob.extend(png_bytes)
            img_views.append(len(doc["bufferViews"]))
            doc["bufferViews"].append({"buffer": 0, "byteOffset": off, "byteLength": len(png_bytes)})

        doc["buffers"][0]["byteLength"] = len(blob)
        doc["extensionsUsed"] = ["KHR_materials_unlit"]
        doc["images"] = [
            {"name": f"card_{i}", "bufferView": bv, "mimeType": "image/png"}
            for i, bv in enumerate(img_views)
        ]
        doc["textures"] = [{"source": i} for i in range(2)]
        doc["materials"] = [
            {
                "name": f"mat_{i}",
                "extensions": {"KHR_materials_unlit": {}},
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {"baseColorTexture": {"index": i}},
            }
            for i in range(2)
        ]
        base_prim = dict(doc["meshes"][0]["primitives"][0])
        base_prim["attributes"] = dict(base_prim["attributes"], TEXCOORD_0=uv_acc)
        doc["meshes"] = [
            {"name": f"card_{i}", "primitives": [dict(base_prim, material=i)]}
            for i in range(2)
        ]
        doc["cameras"] = [
            {"type": "perspective", "perspective": {"yfov": 0.7, "znear": 0.1, "zfar": 100.0}}
        ]
        doc["nodes"] = [
            {"name": "card_0", "mesh": 0, "translation": [0.0, 0.0, -2.0]},
            {"name": "card_1", "mesh": 1, "translation": [0.0, 0.0, 0.0]},
            {"name": "camera", "camera": 0, "translation": [0.0, 0.0, 5.0]},
        ]
        doc["scenes"] = [{"nodes": [0, 1, 2]}]

        scene_glb = self._write_fixture("card_scene.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(scene_glb, max_triangles=100, require_animation=False)
        self.assertTrue(report["ok"])
        self.assertEqual(report["geometry"]["triangles"], 4)
        self.assertEqual(report["images"]["count"], 2)
        self.assertEqual(report["scene"]["cameras"], 1)
        self.assertIn("KHR_materials_unlit", report["extensions"]["used"])
        for img in report["images"]["items"]:
            self.assertEqual(img["size"], [4, 4])
            self.assertEqual(img["mime_type"], "image/png")

    def test_step_runner_writes_report_without_render(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        fixture = self._write_fixture("step_input.glb", _pack_glb(doc, bytes(blob)))
        step = {
            "id": "prop_check",
            "kind": "glbcheck",
            "input": str(fixture),
            "max_triangles": 16,
            "require_animation": False,
        }
        glbcheck.validate(step)

        dest = self.tmp / "step_out"
        dest.mkdir()

        def resolve(path_str: str) -> Path:
            return Path(path_str)

        def no_render(_graph):
            raise AssertionError("glbcheck must be offline and never call render")

        result_path = glbcheck.glbcheck(step, dest, resolve, no_render)
        self.assertEqual(result_path, dest / "glbcheck.json")
        self.assertTrue(result_path.is_file())
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertTrue(saved["ok"])
        self.assertEqual(saved["geometry"]["triangles"], 1)

    def test_animated_and_skinned_action_readiness(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, with_skin=True)
        p = self._write_fixture("skinned_walk.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(p, max_triangles=10, require_animation=True)
        self.assertTrue(report["ok"])
        ar = report["action_readiness"]
        self.assertTrue(ar["ready"])
        self.assertEqual(ar["valid_animation_count"], 1)
        self.assertEqual(ar["skin_count"], 1)
        self.assertEqual(ar["joint_count"], 1)
        self.assertEqual(ar["skinned_primitives"], 1)
        self.assertTrue(ar["animations"][0]["targets_skin"])
        self.assertAlmostEqual(ar["animations"][0]["duration_seconds"], 0.5, places=5)

    def test_zero_duration_animation_fails_require_animation(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True, anim_times=(0.0, 0.0))
        p = self._write_fixture("static_pose.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(p, require_animation=False)
        self.assertFalse(report["action_readiness"]["ready"])
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p, require_animation=True)
        self.assertIn("zero duration", str(ctx.exception).lower())

    def test_multiple_animations_warns(self):
        doc, blob = _minimal_triangle_doc_and_bin(with_animation=True)
        doc["animations"].append(dict(doc["animations"][0], name="Run"))
        p = self._write_fixture("multi_anim.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(p, require_animation=True)
        self.assertTrue(report["action_readiness"]["ready"])
        self.assertTrue(any("one action per GLB" in w for w in report["warnings"]))

    def test_instanced_triangles_budget(self):
        doc, blob = _minimal_triangle_doc_and_bin(extra_nodes=4)
        p = self._write_fixture("instanced.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(p, max_triangles=4)
        self.assertEqual(report["geometry"]["triangles"], 1)
        self.assertEqual(report["geometry"]["instanced_triangles"], 4)
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p, max_triangles=2)
        self.assertIn("instanced triangles", str(ctx.exception))

    def test_triangle_strip_and_fan_and_non_indexed(self):
        quad = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0)
        for mode in (5, 6):
            doc, blob = _minimal_triangle_doc_and_bin(mode=mode, indexed=False, positions=quad)
            p = self._write_fixture(f"mode_{mode}.glb", _pack_glb(doc, bytes(blob)))
            r = glbcheck.inspect_glb(p)
            self.assertEqual(r["geometry"]["triangles"], 2)

    def test_embedded_data_uri_buffer_and_image_pass(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        b64_buf = base64.b64encode(bytes(blob)).decode("ascii")
        doc["buffers"][0]["uri"] = f"data:application/octet-stream;base64,{b64_buf}"
        b64_png = base64.b64encode(_tiny_png_bytes()).decode("ascii")
        doc["images"] = [{"name": "swatch", "uri": f"data:image/png;base64,{b64_png}"}]
        p = self._write_fixture("data_uri.glb", _pack_glb(doc, None))
        report = glbcheck.inspect_glb(p)
        self.assertTrue(report["self_contained"]["ok"])
        self.assertEqual(report["self_contained"]["data_uri_buffers"], 1)
        self.assertEqual(report["images"]["items"][0]["size"], [4, 4])

    def test_external_buffer_and_image_fail_actionable_and_write_report(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["buffers"][0]["uri"] = "external.bin"
        p_buf = self._write_fixture("ext_buf.glb", _pack_glb(doc, None))
        dest = self.tmp / "ext_buf_out"
        dest.mkdir()
        with self.assertRaises(ValueError) as ctx:
            glbcheck.glbcheck({"input": str(p_buf)}, dest, Path, lambda _: None)
        self.assertIn("External buffer URI", str(ctx.exception))
        diag = json.loads((dest / "glbcheck.json").read_text(encoding="utf-8"))
        self.assertFalse(diag["ok"])
        self.assertFalse(diag["self_contained"]["ok"])

        doc2, blob2 = _minimal_triangle_doc_and_bin()
        doc2["images"] = [{"uri": "textures/albedo.png"}]
        p_img = self._write_fixture("ext_img.glb", _pack_glb(doc2, bytes(blob2)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_img)
        self.assertIn("External image URI", str(ctx.exception))

    def test_invalid_containers_and_geometry_errors(self):
        bad_magic = self._write_fixture("bad_magic.glb", b"NOPE" + b"\x00" * 24)
        with self.assertRaises(ValueError):
            glbcheck.inspect_glb(bad_magic)

        truncated = self._write_fixture("short.glb", b"glTF\x02\x00\x00\x00")
        with self.assertRaises(ValueError):
            glbcheck.inspect_glb(truncated)

        # Length mismatch
        doc, blob = _minimal_triangle_doc_and_bin()
        valid = _pack_glb(doc, bytes(blob))
        trailing = self._write_fixture("trailing.glb", valid + b"\x00\x00\x00\x00")
        with self.assertRaises(ValueError):
            glbcheck.inspect_glb(trailing)

        # Non-finite vertex coordinates (NaN)
        doc_nan, blob_nan = _minimal_triangle_doc_and_bin()
        # Overwrite first float in BIN with NaN
        blob_nan[0:4] = struct.pack("<f", float("nan"))
        p_nan = self._write_fixture("nan_pos.glb", _pack_glb(doc_nan, bytes(blob_nan)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_nan)
        self.assertIn("NaN or Inf", str(ctx.exception))

        # Out-of-range vertex index
        doc_oob, blob_oob = _minimal_triangle_doc_and_bin()
        idx_acc = doc_oob["accessors"][doc_oob["meshes"][0]["primitives"][0]["indices"]]
        idx_off = doc_oob["bufferViews"][idx_acc["bufferView"]]["byteOffset"]
        blob_oob[idx_off : idx_off + 2] = struct.pack("<H", 99)
        p_oob = self._write_fixture("oob_idx.glb", _pack_glb(doc_oob, bytes(blob_oob)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_oob)
        self.assertIn("out of range", str(ctx.exception))

        # Node hierarchy cycle
        doc_cyc, blob_cyc = _minimal_triangle_doc_and_bin()
        doc_cyc["nodes"][0]["children"] = [0]
        p_cyc = self._write_fixture("cycle.glb", _pack_glb(doc_cyc, bytes(blob_cyc)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_cyc)
        self.assertIn("Cycle", str(ctx.exception))

        # Non-monotonic animation timestamps
        doc_tm, blob_tm = _minimal_triangle_doc_and_bin(with_animation=True, anim_times=(1.0, 0.5))
        p_tm = self._write_fixture("bad_time.glb", _pack_glb(doc_tm, bytes(blob_tm)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_tm)
        self.assertIn("monotonically", str(ctx.exception))

        # Empty meshes (0 triangles)
        doc_empty = {"asset": {"version": "2.0"}, "meshes": [], "nodes": []}
        p_empty = self._write_fixture("empty.glb", _pack_glb(doc_empty, None))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_empty)
        self.assertIn("no triangle geometry", str(ctx.exception))

        # Missing BIN chunk when buffers[0] omits uri
        doc_nobin, _ = _minimal_triangle_doc_and_bin()
        p_nobin = self._write_fixture("no_bin.glb", _pack_glb(doc_nobin, None))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_nobin)
        self.assertIn("no BIN chunk", str(ctx.exception))

        # Missing path raises FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            glbcheck.inspect_glb(self.tmp / "does_not_exist.glb")

        # Corrupt container via glbcheck() writes diagnostic report before raising
        dest_bad = self.tmp / "bad_container_out"
        dest_bad.mkdir()
        with self.assertRaises(ValueError):
            glbcheck.glbcheck({"input": str(bad_magic)}, dest_bad, Path, lambda _: None)
        diag_bad = json.loads((dest_bad / "glbcheck.json").read_text(encoding="utf-8"))
        self.assertFalse(diag_bad["ok"])
        self.assertTrue(diag_bad["errors"])

    def test_ktx2_image_reports_limitation_and_corrupt_png_fails(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        while len(blob) % 4:
            blob.append(0)
        ktx_off = len(blob)
        ktx_stub = b"\xabKTX 20\xbb\r\n\x1a\n" + b"\x00" * 16
        blob.extend(ktx_stub)
        bv_idx = len(doc["bufferViews"])
        doc["bufferViews"].append(
            {"buffer": 0, "byteOffset": ktx_off, "byteLength": len(ktx_stub)}
        )
        doc["buffers"][0]["byteLength"] = len(blob)
        doc["images"] = [{"bufferView": bv_idx, "mimeType": "image/ktx2"}]
        p_ktx = self._write_fixture("ktx2.glb", _pack_glb(doc, bytes(blob)))
        r = glbcheck.inspect_glb(p_ktx)
        self.assertEqual(r["images"]["items"][0]["size"], None)
        self.assertTrue(any("KTX2" in lim for lim in r["limitations"]))

        doc["images"] = [{"bufferView": bv_idx, "mimeType": "image/png"}]
        p_bad_png = self._write_fixture("bad_png.glb", _pack_glb(doc, bytes(blob)))
        with self.assertRaises(ValueError) as ctx:
            glbcheck.inspect_glb(p_bad_png)
        self.assertIn("could not be decoded", str(ctx.exception))

    def test_draco_extension_reports_limitation_and_checks_budget(self):
        doc, blob = _minimal_triangle_doc_and_bin()
        doc["extensionsUsed"] = ["KHR_draco_mesh_compression"]
        doc["extensionsRequired"] = ["KHR_draco_mesh_compression"]
        doc["meshes"][0]["primitives"][0]["extensions"] = {
            "KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {"POSITION": 0}}
        }
        p = self._write_fixture("draco_meta.glb", _pack_glb(doc, bytes(blob)))
        report = glbcheck.inspect_glb(p, max_triangles=5)
        self.assertEqual(report["geometry"]["compressed_primitives"], 1)
        self.assertEqual(report["geometry"]["triangles"], 1)
        self.assertTrue(any("compressed buffers" in lim for lim in report["limitations"]))


if __name__ == "__main__":
    unittest.main()
