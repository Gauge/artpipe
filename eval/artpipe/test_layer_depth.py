"""layer_depth: on the CPU it hides the GPU and takes no lease; on the GPU it still takes one."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import numpy  # noqa: E402,F401  (loaded before sys.modules is patched)
import layer_depth  # noqa: E402


class Lease(unittest.TestCase):
    def leases(self, device):
        """Run the worker with stand-in models and count the leases it asks for."""
        taken = []

        @contextlib.contextmanager
        def gpu(job, *_, warm_weights):
            self.assertEqual(warm_weights, (tmp,))
            taken.append(job["model"])
            yield

        torch, model = mock.MagicMock(), mock.MagicMock()
        torch.cuda.is_available.return_value = True
        fakes = {"torch": torch, "transformers": model, "broker_runner": types.SimpleNamespace(gpu=gpu)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, fakes):
            job = Path(tmp) / "job.json"
            job.write_text(json.dumps({"images": [], "model": tmp, "out": tmp, "priority": 1, "device": device}))
            self.assertEqual(layer_depth._worker(job), 0)
        return taken

    def test_cpu_takes_no_lease(self):
        self.assertEqual(self.leases("cpu"), [])

    def test_gpu_takes_one(self):
        self.assertEqual(self.leases("cuda"), ["depth-anything-v2-small"])

    def test_depth_uses_the_displayed_orientation(self):
        from PIL import Image

        torch, models = mock.MagicMock(), mock.MagicMock()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, {"torch": torch, "transformers": models}):
            picture = Path(tmp) / "picture.jpg"
            photo = Image.new("RGB", (35, 21))
            exif = photo.getexif()
            exif[274] = 6
            photo.save(picture, exif=exif)
            job = Path(tmp) / "job.json"
            job.write_text(json.dumps({"images": [str(picture)], "model": tmp, "out": tmp, "priority": 1, "device": "cpu"}))
            depth = mock.MagicMock()
            depth.__getitem__.return_value.float.return_value.cpu.return_value.numpy.return_value = numpy.zeros((35, 21))
            torch.nn.functional.interpolate.return_value = depth
            self.assertEqual(layer_depth._worker(job), 0)
            processor = models.AutoImageProcessor.from_pretrained.return_value
            self.assertEqual(processor.call_args.kwargs["images"].size, (21, 35))
            self.assertEqual(torch.nn.functional.interpolate.call_args.kwargs["size"], (35, 21))

    def test_cpu_worker_cannot_see_the_gpu(self):
        import segment
        import worker_run
        seen = {}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "model.safetensors").write_bytes(b"")
            with mock.patch.object(layer_depth, "model_dir", return_value=Path(tmp)), \
                    mock.patch.object(segment, "ml_python", return_value="python"), \
                    mock.patch.object(worker_run, "run", side_effect=lambda cmd, env, name: seen.update(env)):
                layer_depth.estimate([], device="cpu")
        self.assertEqual(seen["CUDA_VISIBLE_DEVICES"], "")


if __name__ == "__main__":
    unittest.main()
