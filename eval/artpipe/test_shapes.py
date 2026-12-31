import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import shapes


class ShapeTests(unittest.TestCase):
    def test_recursive_checks_include_array_index_and_dynamic_key_in_errors(self):
        rule = {"groups": {"*": [{"tag": ("str", "null"), "point": "num[2]", "shown?": "bool"}]}}
        valid = {"groups": {"fx": [dict(tag=None, point=[0, 2.5]), dict(tag="mark", point=[1.25, -3], shown=False)]}}
        self.assertIsNone(shapes.validate({"scene": valid, "other": True}, {"scene": rule, "missing": "int"}))
        self.assertIsNone(shapes.check({"groups": {}}, rule, "scene"))
        for value, message in [
            (3, "scene must be an object with groups, found 3"),
            ({}, "scene needs groups, found an empty object"),
            ({"groups": {"fx": {}}}, "scene.groups.fx must be a list, found an empty object"),
            ({"groups": {"fx": [{"tag": None}]}}, "scene.groups.fx[0] needs point, found an object with tag"),
            ({"groups": {"fx": [{"tag": True, "point": [0, 1]}]}}, "scene.groups.fx[0].tag must match one of text or null, found true"),
            ({"groups": {"fx": [{"tag": None, "point": [0]}]}}, "scene.groups.fx[0].point must be num[2] (a list of 2 numbers), found a list [0]"),
            ({"groups": {"fx": [{"tag": None, "point": [0, True]}]}}, "scene.groups.fx[0].point[1] must be num (a number), found true"),
            ({"groups": {"fx": [{"tag": None, "point": [0, 1], "shown?": False}]}},
             "scene.groups.fx[0].shown? is not supported, use tag, point, shown"),
            ({"groups": {"fx": [{"tag": None, "point": [0, 1], "extra": False}]}},
             "scene.groups.fx[0].extra is not supported, use tag, point, shown"),
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError) as raised:
                shapes.check(value, rule, "scene")
            self.assertEqual(str(raised.exception), message)

    def test_scalar_types_vectors_and_one_of_have_distinct_rules(self):
        for value, rule in [(True, "bool"), (15, "int"), (1, "num"), (0.2, "num"), (None, "null"),
                            (" field ", "str"), ({}, "any"), ([0, 3], "int[2]"), (None, ("int", "null"))]:
            with self.subTest(value=value, rule=rule):
                self.assertIsNone(shapes.check(value, rule, "value"))
        for value, rule in [(True, "int"), (False, "num"), (1, "bool"), (0, "null"), (3, "str"), ("  ", "str"),
                            (math.nan, "num"), (math.inf, "num"), (-math.inf, "num"), ((1, 2), "num[2]"),
                            ([1., 2], "int[2]"), ({"a?": 2}, {"a?": "int"}), ({"other": True}, {"*": "num"})]:
            with self.subTest(value=value, rule=rule), self.assertRaisesRegex(ValueError, "^value"):
                shapes.check(value, rule, "value")
        rule = {"clips": [("str", {"from": "int", "anchor?": ("num[2]", "null")})], "map": {"*": "bool"}}
        self.assertEqual(shapes.describe(rule), {
            "clips": [{"oneOf": ["str", {"from": "int", "anchor?": {"oneOf": ["num[2]", "null"]}}]}],
            "map": {"*": "bool"},
        })

    def test_shared_legacy_nested_fields_are_described_with_their_actual_types(self):
        nested = {kind: shapes.describe(rule) for kind, rule in shapes.LEGACY.items()}
        self.assertEqual(set(nested), {
            "layers", "diorama", "animate", "rig", "retarget", "animexport", "dirsprite", "image", "background",
            "character", "portrait", "icon", "prop", "texture", "illustration", "pose", "edit", "repair", "img2img",
        })
        events = [{"frame": "int", "tag": "str"}]
        clip = {"name": "str", "fps?": "num", "start?": "int", "end?": "int", "frames?": "int",
                "root_motion?": "str", "root?": "str", "loop?": "bool", "events?": events}
        self.assertEqual(nested["dirsprite"], {"events": events, "clips": [{"oneOf": ["str", clip]}]})
        self.assertEqual(nested["retarget"], {
            "contacts": [{"joint": "str", "start": "int", "end": "int", "target?": "num[3]", "blend?": "int"}],
            "bone_map": {"*": "str"},
        })
        self.assertEqual(nested["animexport"], {"clips": [{"name": "str", "from": "int", "to": "int",
                                                          "direction?": "str", "vector?": "num[2]", "loop?": "bool"}]})
        self.assertEqual(nested["rig"], {
            "rigid_parts": {"*": "str"}, "morph_targets": [{"name": "str", "input": "str", "pairs?": ["int[2]"]}],
            "template": [{"name": "str", "parent": {"oneOf": ["int", "null"]}, "head": "num[3]", "tail": "num[3]"}],
        })
        channels = {"x?": "num", "y?": "num", "angle?": "num", "sx?": "num", "sy?": "num", "opacity?": "num"}
        self.assertEqual(nested["animate"], {"parts": [{
            "name": "str", "input": "str", "parent?": {"oneOf": ["null", "str"]},
            "at?": "num[2]", "pivot?": "num[2]", "crop?": "num[4]", "ease?": "str", "keys?": [{"frame": "int", **channels}], **channels,
        }]})
        self.assertEqual(nested["layers"], {"layers": [{"oneOf": ["str", {
            "input?": "str", "image?": "str", "name?": "str", "at?": "num[2]", "x?": "int", "y?": "int",
            "z?": "num", "opacity?": "num", "visible?": "bool", "blend?": "str",
            "group?": {"oneOf": ["str", ["str"]]}, "groups?": ["str"], "group_ids?": ["int"], "mask?": "str", "protect?": "str", "alpha?": "str",
        }]}]})
        self.assertEqual(nested["diorama"], {"proxies": [{"oneOf": [
            {"type": "str", "near": "num", "far": "num", "x?": "num", "y?": "num"},
            {"type": "str", "distance": "num", "rect?": "num[4]"},
        ]}]})
        common = {"mask": "str", "reference?": "str", "control?": "str", "weight?": "num", "strength?": "num", "prompt?": "str"}
        sdxl = {**common, "role?": "str", "reference_fit?": "str", "control_type?": "str", "controlnet?": "str"}
        for kind in ("image", "background", "character", "portrait", "icon", "prop", "texture", "illustration"):
            self.assertEqual(nested[kind], {"regions": [{"oneOf": [{"box": "int[4]", "prompt": "str", "strength?": "num"}, sdxl]}]})
        self.assertEqual(nested["pose"], {"regions": [sdxl]})
        recolor = [{"name": "str", "mask": "str", "color?": "str", "palette?": ["str"],
                    "preserve_luminance?": "bool", "shift?": "num[3]"}]
        self.assertEqual(nested["edit"], {"regions": [common], "recolor": recolor})
        self.assertEqual(nested["repair"], {"recolor": recolor})
        self.assertEqual(nested["img2img"], {"recolor": recolor})

    def test_animation_frames_ease_opacity_and_parent_chain_validation(self):
        root = dict(name="body", parent=None, opacity=1, keys=[dict(frame=0, opacity=0), dict(frame=23)])
        arm = dict(name="arm", parent="body", ease="linear", keys=[dict(frame=2, opacity=1)])
        hand = dict(name="hand", parent="arm", ease="hold")
        self.assertIsNone(shapes.animation(dict(parts=[hand, arm, root])))
        for parts, message in [
            ([], "Use a nonempty list of parts with unique names"),
            ([root, root.copy()], "Use a nonempty list of parts with unique names"),
            ([root | {"keys": [{"frame": -1}]}], "body needs unique key frames in range"),
            ([root | {"keys": [{"frame": 24}]}], "body needs unique key frames in range"),
            ([root | {"keys": [{"frame": 3}, {"frame": 3}]}], "body needs unique key frames in range"),
            ([root | {"ease": "bounce"}], "ease must be smooth, linear or hold"),
            ([root | {"opacity": 1.25}], "opacity must be in 0..1"),
            ([root | {"keys": [{"frame": 2, "opacity": -.1}]}], "opacity must be in 0..1"),
            ([hand], "Unknown parent or cycle at arm"),
            ([arm, root | {"parent": "arm"}], "Unknown parent or cycle at arm"),
        ]:
            with self.subTest(parts=parts), self.assertRaises(ValueError) as raised:
                shapes.animation(dict(parts=parts))
            self.assertEqual(str(raised.exception), message)
