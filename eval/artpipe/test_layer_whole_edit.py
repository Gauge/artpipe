"""Quarter-based falling particle detection and scene-reflection refusal tests."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

from layer_join_effect import separate_joined
from layer_whole_edit import particles, quarters, stitch_quarters
from capabilities.layershadow import plan as shadow_plan, run as shadow_run
from test_layer_effect_geometry import mirrored_scene


class FallingAndSceneReflectionTests(unittest.TestCase):
    def test_quarter_overlap_and_dense_status(self):
        shape = (100, 160)
        masks = []
        for x0, y0, x1, y1 in quarters(shape):
            mask = np.zeros((2 * (y1 - y0), 2 * (x1 - x0)), np.uint8)
            mask[2 * (50 - y0):2 * (52 - y0), 2 * (79 - x0):2 * (81 - x0)] = 255
            masks.append(mask)
        restored = stitch_quarters(shape, masks)
        self.assertTrue((restored[50:52, 79:81] >= 128).all())
        self.assertEqual(np.count_nonzero(restored >= 128), 4)
        original = np.full((*shape, 4), 255, np.uint8)
        _, result = particles(original, [], dense=True)
        self.assertEqual(result["status"], "not done")

    def test_scene_reflection_keeps_original_receiver(self):
        source, clean, actor, reflection, foot = mirrored_scene()
        stack, facts = separate_joined(source, clean, actor, caster_matte=actor.astype(np.float32),
                                       proposal=reflection, role="reflection", contact=(80, foot),
                                       reflection_scope="scene")
        self.assertEqual(facts["status"], "not done")
        self.assertEqual(facts["issues"], ["scene reflection is not separable"])
        self.assertEqual(len(stack.layers), 1)
        np.testing.assert_array_equal(stack.composite(), source)
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            Image.fromarray(source).save(dest / "source.png")
            step = {"engine": "joined_edit", "effect": "reflection", "reflection_scope": "scene", "input": "source.png"}
            shadow_plan.validate(step)
            shadow_run.run(step, dest / "result", lambda name: dest / name, None)
            doc = json.loads((dest / "result/shadows.json").read_text())
            self.assertEqual(doc["issues"], facts["issues"])
            for name in ("tree.json", "shadow_support.png", "supports/index.json"):
                self.assertTrue((dest / "result" / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
