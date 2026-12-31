"""Offline numeric regression checks for tools/artpipe/lathe_scene.py (no Blender, no writes).

Run with:
  PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/data/artpipe/tmp" PYTHONPATH=tools/artpipe \
    comfyui/.venv/bin/python -B -m unittest discover -s eval/artpipe -p test_lathe.py
"""

from __future__ import annotations

import json
import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
LATHE_SCRIPT = ROOT / "tools/artpipe/lathe_scene.py"


class _Vector:
    """Minimal mathutils.Vector test double for offline frame-math checks."""

    def __init__(self, coords):
        self.x, self.y, self.z = (float(c) for c in coords)

    def __iter__(self):
        return iter((self.x, self.y, self.z))

    def __add__(self, other):
        return _Vector((self.x + other.x, self.y + other.y, self.z + other.z))

    def __sub__(self, other):
        return _Vector((self.x - other.x, self.y - other.y, self.z - other.z))

    def __mul__(self, scalar):
        return _Vector((self.x * scalar, self.y * scalar, self.z * scalar))

    __rmul__ = __mul__

    def dot(self, other):
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other):
        return _Vector(
            (
                self.y * other.z - self.z * other.y,
                self.z * other.x - self.x * other.z,
                self.x * other.y - self.y * other.x,
            )
        )

    def normalized(self):
        length = math.sqrt(self.dot(self))
        if length == 0.0:
            return _Vector((0.0, 0.0, 0.0))
        return _Vector((self.x / length, self.y / length, self.z / length))


def _tri_area(a, b, c) -> float:
    va, vb, vc = _Vector(a), _Vector(b), _Vector(c)
    cross = (vb - va).cross(vc - va)
    return 0.5 * math.sqrt(cross.dot(cross))


def _mesh_tri_stats(verts, faces, eps: float = 1e-12) -> tuple[int, int, float]:
    total = 0
    zero = 0
    min_area = float("inf")
    for face in faces:
        for k in range(1, len(face) - 1):
            area = _tri_area(verts[face[0]], verts[face[k]], verts[face[k + 1]])
            total += 1
            if area <= eps:
                zero += 1
            if area < min_area:
                min_area = area
    return total, zero, min_area


def _run_lathe_scene(job: dict) -> tuple[list[tuple[str, list, list]], dict]:
    """Execute actual tools/artpipe/lathe_scene.py in memory with stubbed bpy/mathutils."""
    captured: list[tuple[str, list, list]] = []

    class FakeMesh:
        def __init__(self, name):
            self.name = name
            self.polygons = []
            self.materials = []

        def from_pydata(self, verts, edges, faces):
            captured.append((self.name, verts, faces))

        def update(self):
            pass

    class FakeObj:
        def __init__(self, name, data):
            self.name = name
            self.data = data
            self.location = (0.0, 0.0, 0.0)

    class FakeMat:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.diffuse_color = None
            sockets = {
                k: types.SimpleNamespace(default_value=None)
                for k in (
                    "Base Color",
                    "Metallic",
                    "Roughness",
                    "Emission Color",
                    "Emission Strength",
                )
            }
            self.node_tree = types.SimpleNamespace(
                nodes={"Principled BSDF": types.SimpleNamespace(inputs=sockets)}
            )

    fake_bpy = types.ModuleType("bpy")
    fake_bpy.ops = types.SimpleNamespace(
        object=types.SimpleNamespace(
            select_all=lambda **_: None, delete=lambda **_: None
        ),
        wm=types.SimpleNamespace(save_as_mainfile=lambda **_: None),
        export_scene=types.SimpleNamespace(gltf=lambda **_: None),
    )
    fake_bpy.context = types.SimpleNamespace(
        scene=types.SimpleNamespace(
            collection=types.SimpleNamespace(
                objects=types.SimpleNamespace(link=lambda _obj: None)
            )
        )
    )
    fake_bpy.data = types.SimpleNamespace(
        materials=types.SimpleNamespace(new=FakeMat),
        meshes=types.SimpleNamespace(new=FakeMesh),
        objects=types.SimpleNamespace(new=FakeObj),
    )
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = _Vector

    source = LATHE_SCRIPT.read_text(encoding="utf-8")
    orig_read_text = Path.read_text

    def fake_read_text(path_obj, *args, **kwargs):
        if path_obj.name == "lathe.json":
            return json.dumps(job)
        return orig_read_text(path_obj, *args, **kwargs)

    ns = {"__name__": "__main__", "__file__": str(LATHE_SCRIPT)}
    with (
        mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}),
        mock.patch.object(sys, "argv", ["blender", "--", "/virtual-dest"]),
        mock.patch.object(Path, "read_text", fake_read_text),
    ):
        exec(compile(source, str(LATHE_SCRIPT), "exec"), ns)
    return captured, ns


class LatheTubeRegressionTests(unittest.TestCase):
    def _example_step(self, name: str) -> dict:
        doc = json.loads((ROOT / "workflows/artpipe" / f"lathe-{name}.json").read_text(encoding="utf-8"))
        return doc["steps"][0]

    def test_named_colors_override_normalized_roles(self):
        job = {"profile": [[0, 0.1], [1, 0.2]], "sides": 8,
               "body": "#808080", "metal": "#B0B0B0", "glow": "#FFFFFF",
               "materials": {"body": {"color": "#FF0000"}, "metal": {"color": "#00FF00"},
                             "glow": {"color": "#0000FF"}}}
        _, scene = _run_lathe_scene(job)
        for role, expected in (("body", [1, 0, 0]), ("metal", [0, 1, 0]), ("glow", [0, 0, 1])):
            with self.subTest(role=role):
                self.assertEqual(scene["get_material"](role).diffuse_color[:3], expected)
        _, scene = _run_lathe_scene({**job, "body": "#00FFFF", "materials": {"body": {"roughness": 0.3}}})
        self.assertEqual(scene["get_material"]("body").diffuse_color[:3], [0, 1, 1])

    def test_no_builtin_shapes_in_scene_script(self):
        source = LATHE_SCRIPT.read_text(encoding="utf-8")
        for token in ("lantern", "flask", "vase"):
            self.assertNotIn(token, source.lower())
        with self.assertRaisesRegex(ValueError, "profile or parts"):
            _run_lathe_scene({"height": 0.5, "sides": 40})

    def test_lantern_example_has_no_zero_area_triangles(self):
        meshes, _ = _run_lathe_scene(self._example_step("lantern"))
        self.assertEqual(len(meshes), 56)

        total_tris = 0
        total_zero = 0
        tube_counts = {"Hinge": 0, "Crossing wire": 0}
        for name, verts, faces in meshes:
            tris, zero, min_area = _mesh_tri_stats(verts, faces)
            total_tris += tris
            total_zero += zero
            self.assertEqual(
                zero,
                0,
                f"Mesh {name!r} produced {zero} zero-area triangles (min_area={min_area:.3e})",
            )
            if name in tube_counts:
                tube_counts[name] += 1
                # The denser round caps have shorter outer fan triangles.
                self.assertGreater(min_area, 6e-7 if name == "Hinge" else 1e-6)

        self.assertEqual(total_tris, 14860)
        self.assertEqual(total_zero, 0)
        self.assertEqual(tube_counts, {"Hinge": 4, "Crossing wire": 2})

    def test_flask_and_vase_examples_have_no_zero_area_triangles(self):
        expected = {"vase": (6, 3496), "flask": (23, 5268)}
        for name, (exp_meshes, exp_tris) in expected.items():
            meshes, _ = _run_lathe_scene(self._example_step(name))
            self.assertEqual(len(meshes), exp_meshes)
            total_tris = 0
            for part_name, verts, faces in meshes:
                tris, zero, _ = _mesh_tri_stats(verts, faces)
                total_tris += tris
                self.assertGreater(tris, 0)
                self.assertEqual(zero, 0, f"{name}:{part_name} had zero-area triangles")
            self.assertEqual(total_tris, exp_tris)

    def test_tube_handles_near_parallel_axis_and_turns(self):
        captured, ns = _run_lathe_scene({"profile": [[0, 0.2], [1, 0.2]], "height": 1.0, "sides": 8})
        tube_fn = ns["tube"]
        metal = ns["get_material"]("metal")

        paths = [
            ("along_pos_y", [(0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.2, 0.0)], False),
            ("along_neg_y", [(0.0, 0.2, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.0)], False),
            ("along_pos_z", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, 0.2)], False),
            (
                "right_angle_bends",
                [(0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.2, 0.2, 0.0), (0.2, 0.2, 0.2), (0.2, 0.0, 0.2)],
                False,
            ),
            (
                "tilted_loop",
                [
                    (0.2 * math.cos(t), 0.2 * math.sin(t), 0.1 * math.cos(t))
                    for t in (math.tau * i / 16 for i in range(16))
                ],
                True,
            ),
        ]
        for label, pts, loop in paths:
            start = len(captured)
            tube_fn(label, pts, 0.02, metal, loop=loop)
            self.assertEqual(len(captured), start + 1)
            _, verts, faces = captured[-1]
            tris, zero, min_area = _mesh_tri_stats(verts, faces)
            self.assertGreater(tris, 0, label)
            self.assertEqual(zero, 0, f"{label} produced zero-area triangles")
            self.assertGreater(min_area, 1e-6, label)

    def test_tube_facets_are_relative_to_height_or_explicit(self):
        for points, radius, loop in (([[0, 0, 0], [0, 0, 1]], .002, False),
                                     ([[0, 0, 0], [0, .3, .4], [.2, .5, .4]], .025, False),
                                     ([[.3, 0, 0], [0, .3, 0], [-.3, 0, 0], [0, -.3, 0]], .09, True)):
            tube = dict(type="tube", radius=radius, points=points, loop=loop)
            for height in (.25, 2.):
                (auto, manual), _ = _run_lathe_scene(dict(height=height, parts=[tube, dict(tube, sides=18)]))
                n = len(auto[1]) // len(points)
                self.assertGreaterEqual(n, 12)
                self.assertLessEqual(math.dist(*auto[1][:2]), .005*height)
                self.assertEqual(len(manual[1]), 18*len(points))
                self.assertEqual(_mesh_tri_stats(auto[1], auto[2])[1], 0)


if __name__ == "__main__":
    unittest.main()
