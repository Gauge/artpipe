import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.fracture import run as fracture
from capabilities.meshdetail import run as detail
from capabilities.mocap import tracking


class GeometryAuditTests(unittest.TestCase):
    def test_fracture_refuses_point_cloud(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "points.glb"
            trimesh.Scene(trimesh.points.PointCloud(np.eye(3))).export(path)
            with self.assertRaisesRegex(ValueError, "triangles"):
                fracture.coat(path)

    def test_rejects_empty_degenerate_and_misindexed_detail(self):
        triangle = np.array([[0, 1, 2]])
        good = np.eye(3)
        self.assertTrue(np.isfinite(detail.smooth_normals(good, triangle)).all())
        for vertices, faces in ((good, triangle[:0]), (good, triangle + 1), (good, triangle - 1),
                                (good * 0, triangle), (good * np.nan, triangle)):
            with self.subTest(vertices=vertices, faces=faces), self.assertRaisesRegex(ValueError, "mesh"):
                detail.smooth_normals(vertices, faces)

    def test_pose_worker_refuses_incomplete_landmarks(self):
        session = Mock()
        ort = SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Mock(return_value=session))
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, onnxruntime=ort),
              patch.object(tracking.model_registry, "resolve", return_value={"components": [{"path": "model"}]})):
            folder = Path(tmp)
            for i in range(2):
                Image.new("RGB", (8, 8), "grey").save(folder / f"{i}.png")
            for count in (0, 5):
                session.run.return_value = np.zeros((count, 5)), np.ones(1), None, None, np.zeros((count, 3))
                with self.subTest(count=count), self.assertRaisesRegex(ValueError, "landmarks"):
                    tracking.estimate({"fps": 12}, folder, folder)

    def test_texture_repair_rejects_failed_edit_before_projecting_colour(self):
        from capabilities.retexture import run as texture

        given = np.full((64, 64, 3), 80, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            output = folder / "edit.png"
            for result in [Image.new("RGB", (1, 1), "red"), Image.new("RGB", (64, 64), "black"), None]:
                if result is None:
                    output.write_bytes(b"")
                else:
                    result.save(output)
                with self.subTest(result=result), self.assertRaisesRegex(ValueError, "texture edit"):
                    texture._draw("side", given, "paint", 17, folder, Path, lambda graph: output)
            Image.fromarray(given).save(output)
            restored = texture._draw("side", given, "paint", 17, folder, Path, lambda graph: output)
            np.testing.assert_array_equal(restored, given)

    def test_generated_diorama_depth_rejects_black_or_collapsed_maps_only_from_model(self):
        import diorama

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            path = dest / "map.png"
            job = dict(input=str(dest / "source.png"), resolution=700, invert=False)
            Image.new("RGB", (64, 64), "grey").save(job["input"])
            for size, value in [((64, 64), 0), ((1, 1), 127)]:
                Image.new("L", size, value).save(path)
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, "depth"):
                    diorama._depth(job, dest, Path, lambda graph: path, (64, 64))
                supplied = diorama._depth(dict(job, depth=str(path)), dest, Path, None, (64, 64))
                np.testing.assert_allclose(supplied, value / 255)

    def test_diorama_does_not_paste_failed_inpaint_over_hidden_pixels(self):
        import diorama

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            src, raw = dest / "source.png", dest / "model.png"
            image = Image.new("RGB", (64, 64), "grey")
            image.save(src)
            mask = np.zeros((64, 64), bool)
            mask[16:32, 16:32] = True
            job = dict(diorama.DEFAULTS, fill="inpaint", feather=0)
            for i, (size, color) in enumerate([((64, 64), "black"), ((1, 1), "red")]):
                Image.new("RGB", size, color).save(raw)
                with self.subTest(size=size), self.assertRaisesRegex(ValueError, "inpaint"):
                    diorama._repair(job, dest, src, image, mask, {}, i, lambda graph: raw)
