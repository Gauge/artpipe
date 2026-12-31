"""Exact frame metadata imports, projections and serialization."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.animmeta import core
import flipbook


class AnimMetadataCore(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        Image.new("RGBA", (12, 8)).save(self.root / "sheet.png")

    def load(self, doc, name="input.json"):
        path = self.root / name
        path.write_text(json.dumps(doc))
        return core.load_sheet(path)

    def atlas(self):
        return {"meta": {"name": "walk", "image": "sheet.png", "size": {"w": 12, "h": 8},
                         "blend": "additive", "loop": False, "pixels_per_unit": 10,
                         "frameTags": [{"name": "Walk", "from": 0, "to": 2, "direction": "pingpong"}],
                         "events": [{"frame": 1, "tag": "Step", "data": {"side": "left"}}]},
                "frames": [
                    {"frame": {"x": 1 + i * 3, "y": 2, "w": 2, "h": 3}, "filename": f"view{i}.png", "duration": d,
                     "sourceSize": {"w": 4, "h": 6}, "sourceOffset": {"x": 1, "y": 2}, "trimmed": True,
                     "pivot": {"x": .25, "y": .75}}
                    for i, d in enumerate([30, 50, 70])
                ]}

    def test_canonical_load_removes_path_hints_and_reports_its_schema(self):
        path = self.root / "broken.json"
        path.write_text("[]")
        with self.assertRaisesRegex(ValueError, "^expected JSON object in broken.json$"):
            core.read_json(path)
        data = self.load({"schema": core.SCHEMA, "image": "sheet.png", "size": [12, 8],
                          "page_paths": ["unused.png"], "frames": [{"page": 0}],
                          "timeline": {"durations_ms": [40]}})
        self.assertNotIn("page_paths", data)
        self.assertEqual((data["source_schema"], data["image_path"], data["durations_ms"]),
                         (core.SCHEMA, self.root / "sheet.png", [40]))
        for name, size in (("sheet.png", [11, 8]), ("other.png", [12, 8])):
            with self.subTest(name=name, size=size), self.assertRaisesRegex(ValueError, "^First page must match"):
                self.load({"schema": core.SCHEMA, "image": "sheet.png", "size": [12, 8],
                           "pages": [{"image": name, "size": size}], "frames": [{"page": 0}],
                           "timeline": {"durations_ms": [40]}})

    def test_timeline_events_and_atlas_metadata_are_preserved_exactly(self):
        data = self.load(self.atlas(), "atlas.json")
        self.assertEqual((data["name"], data["source_schema"], data["blend"], data["loop"]),
                         ("walk", "artpipe.atlas.v1", "additive", False))
        self.assertEqual(data["timeline"], {"unit": "ms", "count": 3, "fps": 20., "duration_ms": 150,
                                           "duration_s": .15, "uniform": False, "durations_ms": [30, 50, 70],
                                           "starts_ms": [0, 30, 80], "ends_ms": [30, 80, 150]})
        self.assertEqual(data["frames"][1], {"filename": "view1.png", "page": 0, "rect": [4, 2, 2, 3],
                                            "pivot": [.25, .75], "source_size": [4, 6], "offset": [1, 2],
                                            "rotated": False, "trimmed": True})
        self.assertEqual(data["events"], [{"frame": 1, "tag": "Step", "time_ms": 30, "data": {"side": "left"}}])
        self.assertEqual(data["frameTags"], [{"name": "Walk", "from": 0, "to": 2,
                                             "direction": "pingpong", "loop": False}])
        self.assertEqual(core._timeline([1])["fps"], 1000.)
        self.assertEqual(core._timeline([2000], fps_hint=.75)["fps"], .75)
        for invalid in ([0], [True], [2.5]):
            with self.assertRaisesRegex(ValueError, "invalid frame duration"):
                core._timeline(invalid)
        self.assertFalse(core._num(True))
        self.assertFalse(core._num(float("inf")))
        self.assertFalse(core._num("numeric"))
        without_blend = self.atlas()
        del without_blend["meta"]["blend"]
        del without_blend["meta"]["loop"]
        del without_blend["frames"][0]["pivot"]
        fallback = self.load(without_blend)
        self.assertEqual((fallback["blend"], fallback["loop"], fallback["frames"][0]["pivot"]),
                         ("normal", True, [.5, .5]))

    def test_dirsprite_overrides_direction_socket_events_and_first_frame_offset(self):
        self.load(self.atlas(), "atlas.json")
        doc = {"schema": "artpipe.dirsprite.v1", "directions": [{"index": 3, "angle": 90, "source": 1,
                                                               "mirror_x": True}],
               "frameTags": [{"name": "Other", "from": 0, "to": 1}],
               "clips": [{"count": 2, "durations_ms": [41, 60], "root_motion": [[.1, .2, .3, 9], None],
                          "directions": [{"sockets": {"tip": [[2, 3], [.4, .2]]}}]}]}
        data = self.load(doc, "dirsprite.json")
        self.assertEqual(data["source_schema"], "artpipe.dirsprite.v1")
        self.assertEqual(data["directions"], [{"id": "03", "index": 3, "angle": 90., "source": 1,
                                               "mirror_x": True, "vector": [1., 0., 0.]}])
        self.assertEqual(data["durations_ms"], [41, 60, 70])
        self.assertEqual(data["root_motion"], [[.1, .2, .3, 9.], None, None])
        self.assertEqual(data["frameTags"][0]["name"], "Other")
        self.assertEqual(data["sockets"]["tip"], [{"x": .5, "y": .5, "angle": 0., "visible": True},
                                                {"x": .4, "y": .2, "angle": 0., "visible": True}, None])

    def test_animexport_load_uses_keys_but_preserves_explicit_frame_overrides(self):
        doc = {"schema": "artpipe.animexport.v1", "image": "sheet.png", "size": [12, 8],
               "frames": [{"rect": [1, 2, 3, 4]}, {"rect": [5, 2, 3, 4]}], "origin": "bottom-left",
               "durations_ms": [45, 60], "root_motion": [[1, 2, 3, 4], None],
               "frameTags": [{"name": "Explicit", "from": 0, "to": 1, "direction": "reverse"}],
               "clips": [{"name": "Run", "direction": "E", "angle": 90, "loop": False, "keys": [
                   {"frame": 0, "duration_ms": 10, "root_motion": [9, 8, 7, 6]},
                   {"frame": 1, "duration_ms": 20, "events": [{"tag": "Step", "data": {"i": 4}}],
                    "root_motion": [2, 4, 6, 8]},
               ]}]}
        data = self.load(doc)
        self.assertEqual((data["source_schema"], data["origin"], data["loop"]), ("artpipe.animexport.v1", "bottom-left", False))
        self.assertEqual(data["durations_ms"], [45, 60])
        self.assertEqual(data["root_motion"], [[1., 2., 3., 4.], [2., 4., 6., 8.]])
        self.assertEqual(data["events"], [{"frame": 1, "tag": "Step", "time_ms": 45, "data": {"i": 4}}])
        self.assertEqual(data["frameTags"][0]["name"], "Explicit")
        self.assertEqual(data["directions"], [{"id": "E", "index": 0, "angle": 90.,
                                              "mirror_x": False, "vector": [1., 0., 0.]}])

    def test_flipbook_bottom_left_pages_offsets_and_metadata(self):
        doc = {"schema": flipbook.SCHEMA, "name": "fixture", "image": "sheet.png", "atlas_size": [12, 8],
               "uvs": [[.25, .25, .5, .75]], "origin": "bottom-left", "pivot": [.2, .25],
               "source_sizes": [[6, 9]], "source_offsets": [[2, 1]], "timeline": {"durations_ms": [40]},
               "blend": "add", "loop": False, "annotations": [{"events": ["Marked"]}]}
        data = self.load(doc)
        self.assertEqual((data["name"], data["blend"], data["loop"]), ("fixture", "add", False))
        self.assertEqual(data["frames"], [{"page": 0, "filename": "0000.png", "rect": [3, 2, 3, 4],
                                          "pivot": [.2, .75], "source_size": [6, 9], "offset": [2, 4],
                                          "rotated": False, "trimmed": False}])
        self.assertEqual(data["events"], [{"frame": 0, "tag": "Marked", "time_ms": 0}])
        self.assertEqual(self.load({k: v for k, v in doc.items() if k != "blend"})["blend"], "normal")
        with self.assertRaisesRegex(ValueError, "^Invalid page index in frame 0$"):
            self.load(dict(doc, page_indices=[1]))

    def test_override_normalized_values_and_project_asymmetric_mirrored_metadata(self):
        source = core.apply_overrides(self.load(self.atlas()), {
            "durations_ms": [20, 40, 60], "sockets": {"tip": [{"x": .2, "y": .35}, None, None]},
            "hitboxes": {"touch": [{"x": .1, "y": .3, "w": .2, "h": .4, "kind": "hit"}, None, None]},
            "root_motion": [[.25, 0, 1, 24], None, None],
        })
        self.assertEqual(source["timeline"]["starts_ms"], [0, 20, 60])
        self.assertEqual(source["sockets"]["tip"][0], {"x": .2, "y": .35, "angle": 0., "visible": True})
        target = self.load(self.atlas())
        result, mapping = core.project_metadata(source, target, frame_map=[
            {"source": 0, "flip_x": True, "offset": [.1, .2], "scale": [.5, .75]}, 1, None,
        ])
        self.assertEqual(result["durations_ms"], [20, 40, 70])
        self.assertEqual((mapping[2]["offset"], mapping[2]["scale"]), ([0., 0.], [1., 1.]))
        self.assertEqual(result["sockets"]["tip"], [{"x": .8, "y": .4625, "angle": 180., "visible": True}, None, None])
        self.assertEqual(result["hitboxes"]["touch"], [{"x": .75, "y": .425, "w": .1, "h": .3,
                                                       "kind": "hit", "active": True}, None, None])
        self.assertEqual(result["root_motion"], [[-.25, 0., 1., -24.], None, None])
        self.assertEqual(result["events"], [{"frame": 1, "tag": "Step", "time_ms": 20, "data": {"side": "left"}}])
        self.assertEqual(result["frameTags"][0]["to"], 1)
        mirrored = {"offset": [0., 0.], "scale": [1., 1.], "flip_x": True}
        self.assertEqual(core._transform_socket({"x": .2, "y": .35}, mirrored)["angle"], 180.)
        self.assertEqual(core._transform_hitbox({"x": 0., "y": 0., "w": .123456789, "h": .2}, mirrored)["w"], .123457)
        for i, frame in enumerate(target["frames"]):
            frame["filename"] = f"other{i}.png"
        target["frames"].append(dict(target["frames"][-1], filename="other3.png"))
        target["durations_ms"].append(100)
        projected, mapping = core.project_metadata(source, target)
        self.assertEqual([row["source"] for row in mapping], [0, 1, 2, None])
        self.assertEqual(projected["durations_ms"], [20, 40, 60, 100])
        target["frames"].pop()
        with self.assertRaisesRegex(ValueError, r"^frame_map source 3 out of range 0\.\.2$"):
            core.project_metadata(source, target, frame_map=[0, 1, 3])

    def test_outputs_preserve_pingpong_order_and_disambiguate_duplicate_clips(self):
        data = self.load(self.atlas())
        data["directions"] = [{"id": "I", "vector": [3., 0., 4.]},
                              {"id": "Z", "vector": [0., 0., 0.]}]
        data["frames"][0]["rotated"] = True
        del data["frames"][1]["trimmed"]
        data["sockets"] = {"tip": [{"x": .4, "y": .5, "angle": 0., "visible": True}, None, None]}
        data["hitboxes"] = {"short": [None]}
        data["frameTags"].append(dict(data["frameTags"][0]))
        asset = core.build_asset25d(data, {"source": "fixture"})
        export = core.emit_animexport(data)
        view, = export["clips"][:1]
        self.assertEqual(view["vector"], [0, 0])
        self.assertEqual([key["frame"] for key in view["keys"]], [0, 1, 2, 1])
        self.assertEqual([key["time_ms"] for key in view["keys"]], [0, 30, 80, 150])
        self.assertEqual((export["files"], export["sockets"]), (["sheet.png"], data["sockets"]))
        self.assertTrue(all("hitboxes" not in key for key in view["keys"]))
        self.assertEqual(asset["directions"], [{"id": "I", "vector": [.6, 0., .8]}, {"id": "Z", "vector": [0., 0., 0.]}])
        self.assertEqual([clip["name"] for clip in asset["clips"]], ["Walk", "Walk_1"])
        self.assertEqual(asset["frames"][0], {"page": 0, "rect": [1, 2, 2, 3], "pivot": [.25, .75],
                                              "source_size": [4, 6], "offset": [1, 2], "rotated": True})
        animated = core.emit_atlas(data)
        self.assertTrue(animated["frames"][0]["rotated"])
        self.assertTrue(animated["frames"][0]["trimmed"])
        self.assertFalse(animated["frames"][1]["trimmed"])
        self.assertEqual(animated["frames"][0]["frame"]["x"], 1)
        self.assertEqual(animated["meta"]["name"], "walk")
        data["frames"][0]["rotated"] = False
        bulletin = core.emit_flipbook(core.emit_atlas(data), data)
        self.assertEqual(bulletin["annotations"][1], {"events": data["events"]})
        data["frameTags"] = []
        fallback, = core.build_asset25d(data, {})["clips"]
        self.assertEqual([key["frame"] for key in fallback["keys"]], [0, 1, 2])
