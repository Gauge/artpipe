import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import registry
from capabilities.cardrig import run

TEMPLATE = [{"name": "base", "parent": None, "head": [0, 0, 0], "tail": [0, 0, 1]},
            {"name": "tip", "parent": 0, "head": [0, 0, 1], "tail": [0, 0, 2]}]
CARD = {"bone": "tip", "center": [0, 0, 1.5], "size": [0.8, 1.0],
        "stroke": [[0.5, 0.0], [0.5, 1.0]], "color": "#258E83", "width": 0.4}
KEYS = [["tip", 0, 0, 0, 0], ["tip", 4, 10, 0, 0]]
TEMPLATE_STEP = {"kind": "cardrig", "template": TEMPLATE, "cards": [CARD], "keys": KEYS}
RIG_STEP = {"kind": "cardrig", "rig": "rig.glb", "cards": [CARD]}


class CardRigTests(unittest.TestCase):
    def test_card_references_and_textures(self):
        from capabilities.cardrig.run import paint

        step = {"kind": "cardrig", **registry.PLUGINS["cardrig"]["example"]}
        registry.validate(step)
        card = step["cards"][0]
        self.assertEqual(paint(card, 32).getchannel("A").getextrema(), (0, 255))
        with self.assertRaisesRegex(ValueError, "bone"):
            registry.validate(dict(step, cards=[dict(card, bone="missing")]))
        with self.assertRaisesRegex(ValueError, "index"):
            registry.validate(dict(step, cards=[dict(bone="tip", size=[1, 1], center=[0, 0, 0], image=0)]))

    def test_a_painted_stroke_has_soft_edges_in_one_colour(self):
        import numpy as np

        ring = dict(CARD, stroke=[[.5, .9], [.2, .5], [.5, .1], [.8, .5], [.5, .9]], width=.14)
        image = np.array(run.paint(ring, 96))
        self.assertEqual(len(np.unique(image[..., :3].reshape(-1, 3), axis=0)), 1)
        self.assertGreater(np.count_nonzero((image[..., 3] > 0) & (image[..., 3] < 255)), 100)
        turned = np.array(run.paint(dict(ring, stroke=ring["stroke"][2:] + ring["stroke"][1:3]), 96))
        self.assertLess(np.abs(image[..., 3].astype(int) - turned[..., 3]).mean(), 1)   # joined where it began, too

    def test_template_and_rig_are_alternatives(self):
        with self.assertRaisesRegex(ValueError, "template or a rig"):
            registry.validate({"kind": "cardrig", "cards": [CARD]})
        with self.assertRaisesRegex(ValueError, "template or a rig"):
            registry.validate(dict(TEMPLATE_STEP, rig="rig.glb"))

    def test_template_is_validated_as_a_rig(self):
        with self.assertRaisesRegex(ValueError, "template bone"):
            registry.validate(dict(TEMPLATE_STEP, template=[dict(TEMPLATE[0], extra=1)] + TEMPLATE[1:]))

    def test_a_template_step_needs_keys(self):
        with self.assertRaisesRegex(ValueError, "template needs keys"):
            registry.validate({"kind": "cardrig", "template": TEMPLATE, "cards": [CARD]})

    def test_keys_are_optional_for_a_rig(self):
        registry.validate(RIG_STEP)

    def test_empty_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonempty keys"):
            registry.validate(dict(RIG_STEP, keys=[]))

    def test_keys_and_clip_are_alternatives(self):
        with self.assertRaisesRegex(ValueError, "nonempty keys or a clip"):
            registry.validate(dict(TEMPLATE_STEP, clip="walk"))

    def test_a_key_must_be_a_bone_frame_xyz_list(self):
        for bad in (7, [5, 0, 0, 0, 0]):
            with self.assertRaisesRegex(ValueError, "expected unique"):
                registry.validate(dict(TEMPLATE_STEP, keys=[bad]))

    def test_key_bones_must_come_from_the_template(self):
        with self.assertRaisesRegex(ValueError, "expected unique"):
            registry.validate(dict(TEMPLATE_STEP, keys=[["elbow", 0, 0, 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_key_frames_must_be_integers(self):
        with self.assertRaisesRegex(ValueError, "expected unique"):
            registry.validate(dict(TEMPLATE_STEP,
                                   keys=[["tip", 0, 0, 0, 0], ["tip", 2.5, 0, 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_key_angles_may_be_negative(self):
        registry.validate(dict(TEMPLATE_STEP, keys=[["tip", 0, -15, 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_key_coordinates_must_be_numbers(self):
        with self.assertRaisesRegex(ValueError, "expected unique"):
            registry.validate(dict(TEMPLATE_STEP, keys=[["tip", 0, "x", 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_key_bone_and_frame_pairs_are_unique(self):
        with self.assertRaisesRegex(ValueError, "expected unique"):
            registry.validate(dict(TEMPLATE_STEP,
                                   keys=[["tip", 0, 0, 0, 0], ["tip", 0, 10, 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_the_action_starts_at_zero_and_ends_later(self):
        with self.assertRaisesRegex(ValueError, "key at zero"):
            registry.validate(dict(TEMPLATE_STEP, keys=[["base", 0, 0, 0, 0], ["tip", 0, 0, 0, 0]]))
        with self.assertRaisesRegex(ValueError, "key at zero"):
            registry.validate(dict(TEMPLATE_STEP, keys=[["tip", 2, 0, 0, 0], ["tip", 4, 0, 0, 0]]))

    def test_at_least_one_card_is_required(self):
        with self.assertRaisesRegex(ValueError, "at least one card"):
            registry.validate(dict(TEMPLATE_STEP, cards=[]))

    def test_a_card_must_be_an_object(self):
        with self.assertRaisesRegex(ValueError, "card needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=["tip"]))

    def test_a_card_bone_must_be_a_name(self):
        with self.assertRaisesRegex(ValueError, "card needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, bone=7)]))

    def test_card_size_must_be_a_pair(self):
        with self.assertRaisesRegex(ValueError, "card needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, size=[1.0])]))

    def test_an_image_card_indexes_the_images(self):
        registry.validate(dict(TEMPLATE_STEP, images=["card.png"],
                               cards=[{"bone": "tip", "center": [0, 0, 1.5], "size": [0.8, 1.0], "image": 0}]))

    def test_an_image_card_takes_no_extra_key(self):
        with self.assertRaisesRegex(ValueError, "image must index"):
            registry.validate(dict(TEMPLATE_STEP, images=["card.png"],
                                   cards=[{"bone": "tip", "center": [0, 0, 1.5], "size": [0.8, 1.0],
                                           "image": 0, "note": 1}]))

    def test_a_stroke_card_takes_no_extra_key(self):
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, note=1)]))

    def test_a_stroke_needs_at_least_two_points(self):
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[0.5, 0.5]])]))
        registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[0.25, 0.5], [0.75, 0.5]])]))

    def test_stroke_points_are_pairs(self):
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[0.5, 0.5], [0.5, 0.5, 0.5]])]))

    def test_stroke_points_stay_within_zero_and_one(self):
        registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[0.0, 0.5], [1.0, 0.5]])]))
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[0.5, 0.5], [1.5, 0.5]])]))
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, stroke=[[-0.5, 0.5], [0.5, 0.5]])]))

    def test_a_stroke_colour_must_be_hex_text(self):
        with self.assertRaisesRegex(ValueError, "stroke needs"):
            registry.validate(dict(TEMPLATE_STEP, cards=[dict(CARD, color=7)]))


class CardRigArtifactTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "rendered"
        self.dest.mkdir()
        self.stroke = dict(bone="root", center=[0, 0, 0], size=[.8, .6], stroke=[[.14, .72], [.5, .21], [.86, .72]],
                           color="#913a03", width=.42)
        self.step = dict(cards=[self.stroke], size=19, fps=24, seed=93, angle=26, elevation=18, samples=4)

    def test_strokes_use_the_long_axis_scale_and_curve_joint_with_a_one_texel_minimum(self):
        painted = run.paint(self.stroke, 19)
        self.assertEqual((painted.mode, painted.size, painted.getchannel("A").getbbox()), ("RGBA", (38, 28), (1, 0, 37, 24)))
        self.assertEqual(painted.getpixel((18, 1)), (145, 58, 3, 255))
        self.assertEqual(painted.getpixel((0, 0)), (145, 58, 3, 0))
        self.assertGreater(painted.getpixel((5, 19))[3], 200)
        self.assertAlmostEqual(sum(painted.getchannel("A").tobytes()) / 255, 443, delta=20)
        line = run.paint(self.stroke | {"size": [1, 1], "stroke": [[0, .5], [1, .5]], "width": .01}, 6)
        self.assertEqual(line.size, (12, 12))
        self.assertAlmostEqual(sum(line.getchannel("A").tobytes()) / 255, 12, delta=1)
        for size, expected in [([1, 100], (1, 12)), ([100, 1], (12, 1))]:
            with self.subTest(size=size):
                thin = run.paint(self.stroke | {"size": size, "stroke": [[0, 0], [1, 1]], "width": .01}, 6)
                self.assertEqual(thin.size, expected)
                self.assertEqual(thin.getchannel("A").getbbox(), (0, 0, *expected))
                self.assertEqual(thin.getpixel((expected[0]-1, expected[1]-1))[:3], (145, 58, 3))

    def test_bind_and_bake_keep_source_options_and_convert_image_cards_to_rgba(self):
        thumbnail = self.root / "portrait.png"
        Image.new("L", (3, 2), 81).save(thumbnail)
        step = self.step | {
            "rig": "input.glb", "images": [thumbnail.name], "clip": "idle",
            "cards": [self.stroke, dict(bone="root", center=[1, 0, 0], size=[2, 1], image=0)],
        }
        checked = []
        path = self.dest / "cards.glb"

        def inspect(target, **options):
            checked.append((target, options))
            if target == path:
                self.assertEqual(path.read_bytes(), b"fixture glb")
            return {"action_readiness": {"animation_count": 2}}

        def blender(folder, script):
            self.assertEqual((folder, script), (self.dest, "capabilities/cardrig/scene.py"))
            self.assertEqual(json.loads((folder / "bind.json").read_text()), step | {"rig": str(self.root / "input.glb")})
            with Image.open(folder / "card-0.png") as authored, Image.open(folder / "card-1.png") as photo:
                self.assertEqual((authored.mode, authored.size, authored.getpixel((18, 1))), ("RGBA", (38, 28), (145, 58, 3, 255)))
                self.assertEqual((photo.mode, photo.size, photo.getpixel((1, 1))), ("RGBA", (3, 2), (81, 81, 81, 255)))
            (folder / "blender.log").write_text("fixture blender completed")
            path.write_bytes(b"fixture glb")

        with (
            patch.object(run.glbcheck, "inspect_glb", side_effect=inspect),
            patch.object(run.spatial, "run_blender", side_effect=blender) as render,
            patch.object(run.spatial, "bake") as bake,
        ):
            self.assertEqual(run.run(step, self.dest, self.root.joinpath, None), path)
        self.assertEqual(checked, [
            (self.root / "input.glb", {"require_skin": True, "require_animation": True}),
            (path, {"require_skin": True, "require_animation": True}),
        ])
        render.assert_called_once()
        bake.assert_called_once_with(dict(kind="dirsprite", directions=1, passes=["albedo", "normal", "depth"],
                                          size=19, fps=24, seed=93, angle=26, elevation=18, samples=4 * run.RAYS, clips=["idle"]),
                                     self.dest, path)
        self.assertFalse((self.dest / "blender.log").exists())
        self.assertEqual((self.dest / "bind.log").read_text(), "fixture blender completed")
        self.assertEqual(step["rig"], "input.glb")

    def test_unanimated_rig_can_receive_keys_and_empty_cards_fail_before_rendering(self):
        Image.new("RGBA", (1, 2), (228, 31, 19, 0)).save(self.root / "empty.png")
        card = dict(bone="root", center=[0, 0, 0], size=[1, 1], image=0)
        keyed = self.step | {"rig": "rig.glb", "keys": [["root", 0, 0, 0, 0], ["root", 9, 0, 10, 0]],
                             "cards": [self.stroke, card], "images": ["empty.png"]}
        with (
            patch.object(run.glbcheck, "inspect_glb", return_value={"action_readiness": {"animation_count": 1}}) as inspect,
            patch.object(run.spatial, "run_blender") as render,
        ):
            with self.assertRaisesRegex(ValueError, "^supply keys only for an unanimated rig$"):
                run.run(keyed, self.dest, self.root.joinpath, None)
            inspect.assert_called_once_with(self.root / "rig.glb", require_skin=True, require_animation=False)
            inspect.return_value = {"action_readiness": {"animation_count": 0}}
            with self.assertRaisesRegex(ValueError, "^empty card 1$"):
                run.run(keyed, self.dest, self.root.joinpath, None)
            render.assert_not_called()
        self.assertFalse((self.dest / "bind.json").exists())
        self.assertTrue((self.dest / "card-0.png").is_file())
        self.assertFalse((self.dest / "card-1.png").exists())

    def test_template_goes_directly_to_binding_without_source_glb_inspection(self):
        step = self.step | {"template": [{"name": "root"}], "keys": [["root", 0, 0, 0, 0], ["root", 1, 0, 1, 0]]}
        def bind(folder, script):
            (folder / "blender.log").write_text("ok")
        with (
            patch.object(run.glbcheck, "inspect_glb") as inspect,
            patch.object(run.spatial, "run_blender", side_effect=bind),
            patch.object(run.spatial, "bake"),
        ):
            path = run.run(step, self.dest, self.root.joinpath, None)
        inspect.assert_called_once_with(path, require_skin=True, require_animation=True)
        self.assertEqual(json.loads((self.dest / "bind.json").read_text()), step)

    def test_asset_contract_transforms_camera_vectors_and_preserves_timing_maps_and_labels(self):
        matrix = [[.8, 0, .6], [-.36, .8, .48], [-.48, -.6, .64]]
        (self.dest / "dirsprite.json").write_text(json.dumps({
            "directions": [{"camera_to_world": matrix}, {"camera_to_world": [[0, 0, 1], [0, 1, 0], [1, 0, 0]]}],
            "clips": [{"name": "twist", "loop": False}, {"name": "ignored", "loop": True}],
            "camera": {"pixels_per_unit": 27.5}, "durations_ms": [30, 40], "pivot": [.125, .75],
        }))
        (self.dest / "atlas.json").write_text(json.dumps({
            "meta": {"size": {"w": 120, "h": 90}},
            "frames": [{"frame": {"x": 5, "y": 7, "w": 24, "h": 31}}, {"frame": {"x": 36, "y": 11, "w": 22, "h": 30}}],
        }))
        self.assertEqual(run.asset(self.step, self.dest / "folder-card.glb", {"origin": 7}), {
            "schema": run.asset25d.VERSION,
            "pages": [{"image": "atlas.png", "size": [120, 90], "alpha": "straight", "maps": {
                "albedo": {"path": "albedo.png", "color_space": "srgb"},
                "normal": {"path": "normal.png", "color_space": "linear", "space": "view", "y": "up"},
                "depth": {"path": "depth.png", "color_space": "linear", "encoding": "linear", "near": 0},
            }}],
            "frames": [{"page": 0, "rect": [5, 7, 24, 31]}, {"page": 0, "rect": [36, 11, 22, 30]}],
            "pivot": [.125, .75], "pixels_per_unit": 27.5,
            "directions": [{"id": "view", "vector": [.6, .64, -.48]}],
            "clips": [{"name": "twist", "direction": "view", "loop": False,
                       "keys": [{"frame": 0, "duration_ms": 30}, {"frame": 1, "duration_ms": 40}]}],
            "attachments": {"rig": "folder-card.glb", "camera": "dirsprite.json", "atlas": "atlas.json"},
            "provenance": {"origin": 7},
        })
