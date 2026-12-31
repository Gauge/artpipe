"""Verify UniRig's coordinate conversion without loading weights or PyTorch."""

from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class UniRigPredictionTests(unittest.TestCase):
    def test_normalisation_and_joint_denormalisation(self):
        mesh = SimpleNamespace(bounds=np.array([[4, 0, 2], [8, 2, 6]]), extents=np.array([4, 2, 4]),
                               vertices=np.array([[4, 0, 2], [8, 2, 6], [4, 2, 6]]),
                               faces=np.array([[0, 1, 2]]), vertex_normals=np.ones((3, 3)),
                               face_normals=np.ones((1, 3)), apply_transform=Mock())
        load_scene = Mock(return_value=SimpleNamespace(to_geometry=lambda: mesh))
        transform = object()
        rotate = Mock(return_value=transform)
        float32 = object()
        torch = SimpleNamespace(set_num_threads=Mock(), manual_seed=Mock(), inference_mode=nullcontext,
                                tensor=Mock(side_effect=lambda values, dtype: values), float32=float32)
        sampled = SimpleNamespace(vertices=[[0, 0, 0]], normals=[[0, 1, 0]])
        sampler = Mock()
        sampler.sample.return_value = sampled
        sampler_mix = Mock(return_value=sampler)
        sampler_cfg = Mock(return_value="mix-settings")
        joints = SimpleNamespace(names=["body", "tip"], parents=[None, np.int64(0)],
                                 joints=np.array([[0, 0, 0], [0, .5, 0]]),
                                 tails=np.array([[0, .5, 0], [.5, .5, 1]]))
        model = Mock()
        model.generate.return_value = joints
        imports = {
            "torch": torch,
            "trimesh": SimpleNamespace(load_scene=load_scene, transformations=SimpleNamespace(rotation_matrix=rotate)),
            "box": SimpleNamespace(Box=object()), "transformers": SimpleNamespace(OPTConfig=object()),
            "src.data.sampler": SimpleNamespace(SamplerMix=sampler_mix, SamplerConfig=sampler_cfg),
            "src.model.unirig_ar": SimpleNamespace(UniRigAR=object()),
            "src.tokenizer.parse": SimpleNamespace(TokenizerConfig=object(), get_tokenizer=object()),
        }
        spec = importlib.util.spec_from_file_location("unirig_predict", ROOT / "tools/artpipe/unirig_predict.py")
        worker = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, imports), patch.object(sys, "path", sys.path[:]):
            spec.loader.exec_module(worker)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            job = {"input": "model.glb", "threads": 2, "seed": 2**32 + 9}
            (dest / "rig.json").write_text(json.dumps(job))
            checkpoint = dest / "unused.ckpt"
            with (patch.object(worker, "load_model", return_value=model) as load_model,
                  patch.object(worker.np.random, "seed") as numpy_seed,
                  patch.object(worker.random, "seed") as std_seed):
                worker.predict(dest, checkpoint)
            load_model.assert_called_once_with(checkpoint, dest)
            torch.set_num_threads.assert_called_once_with(2)
            torch.manual_seed.assert_called_once_with(job["seed"])
            std_seed.assert_called_once_with(job["seed"])
            numpy_seed.assert_called_once_with(9)
            load_scene.assert_called_once_with("model.glb", allow_remote=False, skip_materials=True)
            rotate.assert_called_once_with(np.pi / 2, [1, 0, 0])
            mesh.apply_transform.assert_called_once_with(transform)
            sampler_cfg.assert_called_once_with("mix", 65536, 8192, {})
            sampler_mix.assert_called_once_with("mix-settings")
            asset = sampler.sample.call_args.args[0]
            np.testing.assert_array_equal(asset.vertices, [[-1, -.5, -1], [1, .5, 1], [-1, .5, 1]])
            np.testing.assert_array_equal(asset.faces, [[0, 1, 2]])
            self.assertEqual(asset.vertex_groups, {})
            model.generate.assert_called_once_with(sampled.vertices, sampled.normals,
                                                  cls="articulationxl", max_new_tokens=2048, num_beams=15,
                                                  do_sample=True, top_k=5, top_p=.95,
                                                  repetition_penalty=3., temperature=1.5)
            self.assertEqual(json.loads((dest / "prediction.json").read_text()), [
                dict(name="body", parent=None, head=[6., 1., 4.], tail=[6., 2., 4.]),
                dict(name="tip", parent=0, head=[6., 2., 4.], tail=[7., 2., 6.]),
            ])
