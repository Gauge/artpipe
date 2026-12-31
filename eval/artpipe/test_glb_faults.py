"""Faults that leave a GLB readable. A sound box with skin and clip stays silent, each planted fault is named."""
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import glbcheck

KIND = {"<f4": 5126, "<u2": 5123, "|u1": 5121}
SHAPE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}


def picture(color=(200, 90, 40), size=16, kind="PNG"):
    out = io.BytesIO()
    Image.effect_noise((size, size), 40).convert("RGB").point(lambda v: v // 2 + color[0] // 4).save(out, kind)
    return out.getvalue()


class Box:
    """A box of six separate sides on two joints. Tests change its arrays or its document, then write it."""

    def __init__(self):
        pos, normal, uv, tri = [], [], [], []
        for axis in range(3):
            for side in (-1, 1):
                a, b = [(1, 2), (2, 0), (0, 1)][axis]
                start = len(pos)
                for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    p, n = np.zeros(3), np.zeros(3)
                    p[axis], p[a], p[b], n[axis] = side, u, v, side
                    pos.append(p / 2 + [0, .5, 0])
                    normal.append(n)
                    uv.append([(u + 1) / 2, (v + 1) / 2])
                for t in ((0, 1, 2), (0, 2, 3)):
                    tri.append([start + i for i in (t if side > 0 else t[::-1])])
        high = (np.array(pos)[:, 1] > .5).astype("f4")
        turn = np.radians(np.linspace(0, 40, 9)) / 2
        inverse = np.tile(np.eye(4, dtype="<f4"), (2, 1, 1))
        inverse[1, 3, 1] = -.5
        self.data = {
            "POSITION": np.array(pos, "<f4"), "NORMAL": np.array(normal, "<f4"), "TEXCOORD_0": np.array(uv, "<f4"),
            "JOINTS_0": np.tile(np.array([0, 1, 0, 0], "|u1"), (24, 1)),
            "WEIGHTS_0": np.stack([1 - high, high, 0 * high, 0 * high], 1).astype("<f4"),
            "index": np.array(tri, "<u2").reshape(-1, 1), "inverse": inverse.reshape(2, 16),
            "time": np.linspace(0, 1, 9, dtype="<f4").reshape(-1, 1),
            "turn": np.stack([0 * turn, 0 * turn, np.sin(turn), np.cos(turn)], 1).astype("<f4")}
        self.picture, self.bounds = picture(), None
        slot = {name: i for i, name in enumerate(self.data)}
        self.doc = {
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0, "skin": 0}, {"children": [2]}, {"name": "upper", "translation": [0, .5, 0]}],
            "meshes": [{"primitives": [{"attributes": {k: slot[k] for k in slot if k.isupper()},
                                        "indices": slot["index"], "material": 0}]}],
            "skins": [{"joints": [1, 2], "inverseBindMatrices": slot["inverse"]}],
            "animations": [{"name": "bend", "samplers": [{"input": slot["time"], "output": slot["turn"]}],
                            "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "textures": [{"source": 0}], "images": [{"mimeType": "image/png"}]}

    def write(self, path):
        doc, blob, views, accessors = json.loads(json.dumps(self.doc)), b"", [], []
        for name, a in self.data.items():
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes})
            entry = {"bufferView": len(views) - 1, "componentType": KIND[a.dtype.str], "count": len(a), "type": SHAPE[a.shape[1]]}
            if name in ("POSITION", "time"):
                low, high = self.bounds or (a.min(axis=0), a.max(axis=0))
                entry |= {"min": [float(v) for v in np.nan_to_num(low)[:a.shape[1]]],
                          "max": [float(v) for v in np.nan_to_num(high)[:a.shape[1]]]}
            accessors.append(entry)
            blob += a.tobytes() + b"\0" * (-a.nbytes % 4)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(self.picture)})
        doc["images"][0]["bufferView"] = len(views) - 1
        blob += self.picture + b"\0" * (-len(self.picture) % 4)
        doc |= {"bufferViews": views, "accessors": accessors, "buffers": [{"byteLength": len(blob)}]}
        head = json.dumps(doc).encode()
        head += b" " * (-len(head) % 4)
        raw = struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(blob), b"BIN\0") + blob
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(raw)) + raw)
        return path


def fill(name, value, rows=slice(None)):
    return lambda box: box.data[name].__setitem__(rows, value)


def node(index, **values):
    return lambda box: box.doc["nodes"][index].update(values)


def material(**values):
    return lambda box: box.doc["materials"][0].update(values)


def rigid(box):
    """The same box without bones, whose size and place then count."""
    del box.doc["nodes"][0]["skin"], box.doc["skins"], box.doc["animations"]
    for key in ("JOINTS_0", "WEIGHTS_0"):
        del box.doc["meshes"][0]["primitives"][0]["attributes"][key]


def both(*steps):
    return lambda box: [step(box) for step in steps]


def cut(box):
    box.picture = picture(size=64)
    box.picture = box.picture[:len(box.picture) // 2]


def jpeg(box):
    box.picture = picture(kind="JPEG")


def swapped(box):
    material(normalTexture={"index": 0})(box)


def shuffled(box):
    box.data["inverse"][:] = box.data["inverse"][::-1].copy()
    box.data["inverse"][:, 13] *= 20


ERRORS = {
    "NORMAL contains NaN": fill("NORMAL", np.nan, slice(2, 3)),
    "TEXCOORD_0 contains NaN": fill("TEXCOORD_0", np.inf, slice(2, 3)),
    "damaged": cut,
    "is image/jpeg, but": jpeg,
    "asks for texture 7": material(emissiveTexture={"index": 7}),
    "reads TEXCOORD_1": material(emissiveTexture={"index": 0, "texCoord": 1}),
    "alphaMode 'GLASS'": material(alphaMode="GLASS"),
    "shows no mesh": lambda box: box.doc["scenes"][0].update(nodes=[1]),
    "do not add up to 1": fill("WEIGHTS_0", .3),
    "asks for joint 9": fill("JOINTS_0", 9),
    "bind matrices contain NaN": fill("inverse", np.nan, slice(1, 2)),
    "contains NaN or infinite values on 1 channel": fill("turn", np.nan, slice(4, 5)),
    "holds a fixed matrix": lambda box: box.doc["nodes"].__setitem__(2, {"matrix": np.eye(4).ravel().tolist()}),
}
WARNINGS = {
    "have length 0": fill("NORMAL", 0),
    "opposite ways on 100%": lambda box: np.negative(box.data["NORMAL"], out=box.data["NORMAL"]),
    "UVs lie on one point": fill("TEXCOORD_0", .5),
    "fully transparent": material(alphaMode="MASK", alphaCutoff=1.5),
    "does not hold normals": swapped,
    "scale of 0": both(rigid, node(0, scale=[1, 0, 1])),
    "m long": both(rigid, node(0, scale=[5000] * 3)),
    "from the origin": both(rigid, node(0, translation=[9000, 0, 0])),
    "wrong bounds": lambda box: setattr(box, "bounds", ([0, 0, 0], [.1, .1, .1])),
    "cannot be opened without ACME_mesh": lambda box: box.doc.update(extensionsRequired=["ACME_mesh"], extensionsUsed=["ACME_mesh"]),
    "no skin is attached": lambda box: box.doc["nodes"][0].pop("skin"),
    "distorts": shuffled,
    "does not move anything": lambda box: fill("turn", box.data["turn"][3])(box),
    "has no length": fill("time", 0),
    "do not have length 1": lambda box: np.multiply(box.data["turn"], 2, out=box.data["turn"]),
    "jump away for a single key": fill("turn", [1, 0, 0, 0], slice(4, 5)),
    "counts in seconds": lambda box: (np.multiply(box.data["time"], 9000, out=box.data["time"]),
                                      box.data.update(time=np.linspace(0, 9000, 12, dtype="<f4").reshape(-1, 1),
                                                      turn=np.resize(box.data["turn"], (12, 4)))),
}


class GlbFaultTests(unittest.TestCase):
    def setUp(self):
        room = tempfile.TemporaryDirectory()
        self.addCleanup(room.cleanup)
        self.path = Path(room.name) / "box.glb"

    def look(self, change=lambda box: None):
        box = Box()
        change(box)
        return glbcheck._inspect(box.write(self.path), check_quality=False, deep=True)

    def test_a_sound_file_stays_silent(self):
        for change in (lambda box: None, rigid):
            report, errors = self.look(change)
            self.assertEqual((errors, report["warnings"]), ([], []))

    def test_each_fault_is_named(self):
        for table, wrong in ((ERRORS, True), (WARNINGS, False)):
            for text, change in table.items():
                with self.subTest(text):
                    report, errors = self.look(change)
                    self.assertTrue(any(text in line for line in report["warnings"] + errors), report["warnings"] + errors)
                    self.assertEqual(bool(errors), wrong, errors)

    def test_other_blocks_do_not_pay_for_the_deep_look(self):
        box = Box()
        fill("NORMAL", 0)(box)
        report = glbcheck.inspect_glb(box.write(self.path), check_quality=False)
        self.assertEqual(report["warnings"], [])

    def test_a_held_pose_beside_a_moving_clip_is_fine(self):
        def pose(box):
            box.data["pose"] = box.data["turn"][:1].repeat(9, axis=0)
            box.doc["animations"].append({"name": "hold", "samplers": [{"input": 7, "output": 9}],
                                          "channels": [{"sampler": 0, "target": {"node": 2, "path": "rotation"}}]})
        self.assertEqual(self.look(pose)[0]["warnings"], [])

    def test_open_is_not_torn(self):
        def grid(holes):
            n = 90
            y, x = np.mgrid[:n, :n]
            pos = np.stack([x, 0 * x, y], 2).reshape(-1, 3).astype("<f4") / n
            a = (y[:-1, :-1] * n + x[:-1, :-1]).ravel()
            tri = np.stack([a, a + n, a + 1, a + 1, a + n, a + n + 1], 1)
            if holes:
                tri = tri[np.random.default_rng(1).random(len(tri)) > .3]

            def change(box):
                rigid(box)
                box.data["POSITION"], box.data["index"] = pos, tri.reshape(-1, 1).astype("<u2")
                prim = box.doc["meshes"][0]["primitives"][0]
                prim["attributes"] = {"POSITION": prim["attributes"]["POSITION"]}
                del prim["material"], box.doc["materials"]
            return change
        self.assertEqual(self.look(grid(False))[0]["codes"], ["MESH_OPEN"])
        report, _ = self.look(grid(True))
        self.assertIn("MESH_TORN", report["codes"])
        self.assertTrue(any("is torn" in line for line in report["warnings"]))

    def test_the_step_looks_deep(self):
        box = Box()
        fill("NORMAL", 0)(box)
        box.write(self.path)
        glbcheck.glbcheck({"input": "box"}, self.path.parent, lambda _: self.path, None)
        self.assertIn("have length 0", json.loads((self.path.parent / "glbcheck.json").read_text())["warnings"][0])



class MeshprepInputTests(unittest.TestCase):
    """meshprep names the fault of its input instead of a failed Blender run."""

    def look(self, change):
        import spatial
        with tempfile.TemporaryDirectory() as folder:
            box = Box()
            rigid(box)
            change(box)
            return spatial.input_faults(box.write(Path(folder) / "prop.glb"))

    def test_sound_prop_is_silent(self):
        self.assertEqual(self.look(lambda box: None), ([], []))

    def test_unusable_file_stops_before_blender(self):
        with self.assertRaisesRegex(ValueError, "Input: .*asks for texture 77"):
            self.look(material(pbrMetallicRoughness={"baseColorTexture": {"index": 77}}))

    def test_normals_that_the_bake_replaces_do_not_stop_it(self):
        self.look(fill("NORMAL", np.nan, 3))

    def test_effects_that_one_opaque_material_cannot_hold_are_named(self):
        said, _ = self.look(material(alphaMode="MASK", extensions={"KHR_materials_sheen": {}}))
        self.assertIn("sheen, transparency", " ".join(said))


if __name__ == "__main__":
    unittest.main()
