import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import character_files as files
from rigging import write_glb


class CharacterFilesTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("view_090.png", "view_270.png", "profile.png", "dressed.png", "bare.png",
                     "coat.png", "seen.png", "rebuilt.png", "colour.png"):
            Image.new("L", (24, 32)).save(self.root / name)
        self.views = self.doc("views", views=[
            self.view(90, "left", "view_090.png"), self.view(270, "right", "view_270.png"),
            self.view(112.5, "left", "profile.png")])
        self.layers = self.doc("layers", garments=["coat"], views=[{
            "angle": 112.5, "states": ["dressed.png", "bare.png"], "pieces": {
                "coat": {"picture": "coat.png", "seen": "seen.png", "rebuilt": "rebuilt.png"}}}])
        self.body = self.doc("body", version="v2", dummy="block", npz="dummy.npz", glb="dummy.glb",
                             cameras=[{"angle": v["angle"], "focal_pixels": 30} for v in self.views["views"]],
                             joints=[{"name": "root", "position": [0, 0, 0], "parent": None}],
                             fitted_views=[{key: v[key] for key in ("angle", "file", "digest")} | {"after": None}
                                           for v in self.views["views"]], assumed={})
        self.clothes = self.doc("clothes", body_version="v2", garments=[{
            "name": "coat", "mesh": "dummy.glb", "parts": ["collar"], "textures": {"colour": "colour.png"}}])
        self.points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype="<f4")
        self.save_block()
        self.save_mesh(self.points)

    def doc(self, kind, **fields):
        return {"schema": f"artpipe.character_{kind}/1", "figure": "Engineer", **fields}

    def view(self, angle, side, name):
        return {"angle": angle, "side": side, "file": name, "size": [24, 32], "height": 30,
                "ground": 31, "axis": 12, "scale": 21.5, "digest": files.digest(self.root / name),
                "exclude": [], "mended": [], "invented": []}

    def save_block(self, **extra):
        np.savez(self.root / "dummy.npz", points=self.points, faces=[[0, 1, 2]], weights=[[1.]] * 3,
                 joints=["root"], joint_places=[[0, 0, 0]], parents=[-1], **extra)

    def save_mesh(self, points):
        data = points.tobytes()
        write_glb(self.root / "dummy.glb",
                  {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(data)}],
                   "bufferViews": [{"buffer": 0, "byteLength": len(data)}],
                   "accessors": [{"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": len(points)}],
                   "meshes": [{"name": "Dummy", "primitives": [{"attributes": {"POSITION": 0}}]}]}, data)

    def verify(self, kind, **related):
        return files.check(getattr(self, kind), self.root / f"{kind}.json", **related)

    def assert_fault(self, kind, text, **related):
        result = self.verify(kind, **related)
        self.assertEqual(len(result), 1, result)
        self.assertIn(str(self.root / f"{kind}.json"), result[0])
        self.assertIn(text, result[0])
        self.assertIn(", so ", result[0])
        self.assertTrue(result[0].endswith("."))

    def test_round_trip_and_no_overwrite(self):
        for kind, options in (("views", {}), ("layers", {}), ("body", {"views": self.views}),
                              ("clothes", {"body": self.body})):
            with self.subTest(kind=kind):
                path = self.root / f"{kind}.json"
                doc = getattr(self, kind)
                self.assertEqual(self.verify(kind, **options), [])
                self.assertEqual(files.write(path, doc, **options), path)
                self.assertEqual(files.read(path), doc)
                with self.assertRaises(FileExistsError):
                    files.write(path, doc, **options)

    def test_changed_view_digest(self):
        self.views["views"][0]["digest"] = "0" * 64
        self.assert_fault("views", "wrong digest")

    def test_left_and_right_exchanged(self):
        left, right, _ = self.views["views"]
        left["file"], right["file"] = right["file"], left["file"]
        faults = self.verify("views")
        self.assertEqual(len(faults), 2, faults)
        self.assertTrue(all("correct left and right picture labels" in fault for fault in faults))

    def test_explicit_capture_angle_allows_fractional_and_elevated_views(self):
        high = self.view(90.5, "left", "view_090.png")
        high.update(source_angle=90.5, elevation=10)
        low = dict(high, elevation=-10)
        self.views["views"] = [high, low]
        self.assertEqual(self.verify("views"), [])

    def test_body_fitted_to_older_views(self):
        Image.new("L", (24, 32), 255).save(self.root / "profile.png")
        self.views["views"][2]["digest"] = files.digest(self.root / "profile.png")
        self.assert_fault("body", "older copy of 'profile.png'", views=self.views)

    def test_takeoff_fit_has_its_own_digest_and_source(self):
        self.body["fitted_views"][2].update(after="coat", file="bare.png",
                                             digest=files.digest(self.root / "bare.png"))
        self.assertEqual(self.verify("body", views=self.views, layers=self.layers), [])
        Image.new("L", (24, 32), 255).save(self.root / "bare.png")
        self.assert_fault("body", "older copy of 'bare.png'", views=self.views, layers=self.layers)

    def test_legacy_takeoff_digest_identifies_the_named_state(self):
        (self.root / "takeoff/skirt").mkdir(parents=True)
        takeoff = self.root / "takeoff/takeoff.json"
        takeoff.write_text(json.dumps({"angles": {"090": {}}}))
        state = self.root / "takeoff/without_shawl_apron_090.png"
        Image.new("L", (24, 32), 255).save(state)
        version = self.root / "body/v1"
        version.mkdir(parents=True)
        params = version / "params.json"
        params.write_text(json.dumps({"figure": self.root.name, "inputs": {
            "view_090.png": files.digest(state)[:16]}}))
        fit, = files.read(params)["fitted_views"]
        self.assertEqual((fit["angle"], fit["after"], fit["file"]),
                         (90, "apron", "takeoff/without_shawl_apron_090.png"))

    def test_block_contains_private_points_in_array(self):
        self.save_block(hidden_points=self.points.copy())
        self.assert_fault("body", "keep fitted points private", views=self.views)

    def test_block_contains_private_points_in_glb(self):
        points = self.points.copy()
        points[0, 0] = 0.25
        self.save_mesh(points)
        self.assert_fault("body", "vertices outside the published block", views=self.views)

    def test_clothes_body_version(self):
        current = dict(self.body, version="v3")
        self.assert_fault("clothes", "refit the garments", body=current)

    def test_missing_mask(self):
        (self.root / "rebuilt.png").unlink()
        self.assert_fault("layers", "coat rebuilt mask")

    def test_legacy_views_and_pilot_keep_evidence_separate(self):
        path = self.root / "views.json"
        old = {"figure": "Engineer", "size": [24, 32], "mirrored": {"90": True}, "mended_hair": "Recorded",
               "views": [{"angle": 90, "file": "view_090.png", "box": [0, 1, 20, 30], "ground": 31},
                         {"angle": 112, "file": "profile.png", "box": [0, 1, 20, 31], "axis_column": 11}]}
        path.write_text(json.dumps(old))
        lifted = files.read(path)
        self.assertEqual(lifted["views"][0]["exclude"], ["*"])
        self.assertEqual(lifted["views"][0]["ground"], 31)
        self.assertEqual(lifted["views"][1]["ground"], 31)
        self.assertEqual(lifted["views"][1]["height"], 30)
        self.assertEqual(lifted["views"][1]["axis"], 11)
        self.assertIsNone(lifted["views"][1]["digest"])
        self.assertEqual(lifted["legacy_notes"]["mended_hair"], "Recorded")
        self.assertEqual(json.loads(path.read_text()), old)

    def test_legacy_layer_unknown_is_not_rebuilt(self):
        path = self.root / "B-045/garments.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"garments": [{"garment": "coat", "taken_off_in": 1,
                         "final": "/old/coat.png", "map": "/old/seen.png", "unknown_mask": "/old/unknown.png"}]}))
        doc = files.read(path, root=self.root)
        self.assertEqual(doc["views"][0]["angle"], 45)
        self.assertEqual(doc["views"][0]["pieces"]["coat"], {
            "picture": "B-045/coat.png", "seen": "B-045/seen.png", "unknown": "B-045/unknown.png"})

    def test_legacy_takeoff_keeps_different_state_names(self):
        for figure, first, cut, garment in (("D", "jacket", "trousers", "trousers"),
                                             ("H", "shawl", "skirt", "dress")):
            folder = self.root / figure
            (folder / "takeoff" / cut).mkdir(parents=True)
            path = folder / "takeoff/takeoff.json"
            path.write_text(json.dumps({"angles": {"000": {"axis_column": 12}}}))
            view, = files.read(path)["views"]
            self.assertEqual(view["states"][:2], ["view_000.png", f"takeoff/without_{first}_000.png"])
            self.assertEqual(view["pieces"][garment]["picture"], f"takeoff/{cut}/000.png")
            self.assertNotIn("seen", view["pieces"][garment])

    def test_legacy_body_keeps_fit_prefixes_and_cameras(self):
        version = self.root / "body/v1"
        version.mkdir(parents=True)
        (self.root / "dummy.npz").rename(version / "body.npz")
        (self.root / "dummy.glb").rename(version / "body.glb")
        (version / "camera.json").write_text(json.dumps({"views": {"90": {"focal_pixels": 30}}}))
        path = version / "params.json"
        path.write_text(json.dumps({"figure": "Engineer", "version": "v1",
                                    "inputs": {"view_090.png": self.views["views"][0]["digest"][:16]}}))
        doc = files.read(path)
        self.assertEqual(doc["cameras"], [{"angle": 90.0, "focal_pixels": 30}])
        self.assertEqual(doc["fitted_views"][0]["digest"], self.views["views"][0]["digest"][:16])
        self.assertEqual(doc["joints"][0]["name"], "root")

    def test_path_escape_rejected(self):
        doc = copy.deepcopy(self.layers)
        doc["views"][0]["pieces"]["coat"]["seen"] = "../seen.png"
        self.assertIn("missing or outside the project",
                      files.check(doc, self.root / "layers.json")[0])


if __name__ == "__main__":
    unittest.main()
