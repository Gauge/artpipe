"""Exercise the offline voice worker with a deterministic model substitute."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import qvoice
import registry  # noqa: F401  qvoice.main imports it, and it needs the real host_info


class QvoiceTests(unittest.TestCase):
    def test_cpu_voice_uses_local_weights_and_writes_timed_cue(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            waves = [[.125, -.25, .25, 0.]]
            model = Mock()
            model.generate_custom_voice.return_value = waves, 8
            load = Mock(return_value=model)
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=lambda: False),
                float32=object(), bfloat16=object(), inference_mode=contextlib.nullcontext,
                set_num_threads=Mock(), manual_seed=Mock(),
            )
            write = Mock()
            host = Mock(return_value=("cpu", None))
            resolve = Mock(return_value=None)
            modules = {
                "torch": torch, "soundfile": SimpleNamespace(write=write),
                "host_info": SimpleNamespace(resolve_runtime_device=host),
                "setup_settings": SimpleNamespace(configured_gpu_device=lambda **_: None),
                "qwen_env": SimpleNamespace(POINTER="qvoice-pointer", resolve=resolve),
                "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)),
            }
            job = {"device": "cpu", "text": "Bonjour", "voice": "Alex", "language": "French",
                   "instruction": "softly", "seed": 19}
            with (patch.dict(sys.modules, modules), patch.object(qvoice, "runtime_home", dest),
                  patch.object(sys, "argv", ["qvoice.py", str(dest)]),
                  patch.object(sys, "stdin", io.StringIO(json.dumps(job))),
                  patch.dict(qvoice.os.environ, {"ARTPIPE_QWEN_THREADS": "3"}),
                  contextlib.redirect_stderr(io.StringIO()) as report):
                qvoice.main()
            host.assert_called_once_with("cpu", cuda_count=0, configured=None)
            resolve.assert_called_once_with(dest, None)
            torch.set_num_threads.assert_called_once_with(3)
            torch.manual_seed.assert_called_once_with(19)
            load.assert_called_once_with(str(dest / "models/voice/qwen"), local_files_only=True,
                                         dtype=torch.float32, device_map="cpu", attn_implementation="sdpa")
            model.generate_custom_voice.assert_called_once_with(
                text="Bonjour", language="French", speaker="Alex", instruct="softly", max_new_tokens=1024,
            )
            write.assert_called_once_with(dest / "take.wav", waves[0], 8, subtype="FLOAT")
            self.assertEqual(json.loads((dest / "cues.json").read_text()), [
                {"text": "Bonjour", "start": 0, "end": .5, "voice": "Alex", "language": "French", "device": "cpu"},
            ])
            status = json.loads(report.getvalue())
            self.assertEqual({k: v for k, v in status.items() if k != "qwen_seconds"},
                             {"device": "cpu", "attention": "sdpa", "flash_calls": 0, "cases": [], "kernel_checks": []})

    def test_device_helpers_respect_availability_and_gpu_ordinal(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 4
        cuda.mem_get_info.return_value = (7 * 2**20 + 5, 8 * 2**20)
        torch = SimpleNamespace(cuda=cuda)
        self.assertEqual(qvoice._cuda_count(torch), 4)
        self.assertEqual(qvoice._free_vram_mib(torch, 0), 7)
        cuda.mem_get_info.assert_called_once_with()
        cuda.mem_get_info.reset_mock()
        self.assertEqual(qvoice._free_vram_mib(torch, 2), 7)
        cuda.mem_get_info.assert_called_once_with(2)
        cuda.is_available.return_value = False
        self.assertEqual(qvoice._cuda_count(torch), 0)

    def test_a_kernel_of_another_pytorch_falls_back_in_a_take_and_is_told_by_the_probe(self):
        """The FlashAttention kernel fits one PyTorch build. On another one a take uses SDPA by itself."""
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            (dest / "flash_attn").mkdir()
            cuda = Mock()
            cuda.is_available.return_value = True
            cuda.device_count.return_value = 1
            cuda.get_device_capability.return_value = (12, 0)
            cuda.mem_get_info.return_value = (12288 * 2**20, 16384 * 2**20)
            model = Mock()
            model.generate_custom_voice.return_value = ([[.1, .2]], 8)
            load = Mock(return_value=model)
            modules = {
                "torch": SimpleNamespace(cuda=cuda, bfloat16="bf16", float32="fp32", set_num_threads=Mock(), manual_seed=Mock(),
                                         inference_mode=contextlib.nullcontext),
                "soundfile": SimpleNamespace(write=Mock()),
                "host_info": SimpleNamespace(resolve_runtime_device=Mock(return_value=("cuda:0", 0))),
                "setup_settings": SimpleNamespace(configured_gpu_device=lambda **_: "cuda:0"),
                "qwen_env": SimpleNamespace(POINTER="qvoice-pointer", resolve=Mock(return_value=dest), cases=lambda: [{}]),
                "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)),
            }
            (dest / "qvoice-pointer").write_text("{}")
            broken = OSError("undefined symbol")
            for probe in (False, True):
                with self.subTest(probe=probe), contextlib.ExitStack() as mocks:
                    report = io.StringIO()
                    for item in (patch.dict(sys.modules, modules), patch.object(qvoice, "runtime_home", dest),
                                 patch.object(sys, "argv", ["qvoice.py", str(dest)] + ([str(dest)] if probe else [])),
                                 patch.object(sys, "path", sys.path[:]), patch.dict(qvoice.os.environ),
                                 patch.object(sys, "stdin", io.StringIO(
                                     '{"device":"cuda","text":"Go","voice":"Ryan","language":"English","instruction":""}')),
                                 patch.object(qvoice, "render_lock", return_value=contextlib.nullcontext()),
                                 patch.object(qvoice, "_flash", side_effect=broken), contextlib.redirect_stderr(report)):
                        mocks.enter_context(item)
                    qvoice.os.environ.pop("ARTPIPE_GPU_PRIORITY", None)
                    if probe:
                        with self.assertRaisesRegex(RuntimeError, "undefined symbol.*rerun with --sox-only"):
                            qvoice.main()
                    else:
                        qvoice.main()
                        self.assertEqual(load.call_args.kwargs["attn_implementation"], "sdpa")
                        self.assertEqual(json.loads(report.getvalue())["attention"], "sdpa")

    def test_gpu_probe_rejects_insufficient_memory_before_model_load(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            (dest / "flash_attn").mkdir()
            cuda = Mock()
            cuda.is_available.return_value = True
            cuda.device_count.return_value = 3
            cuda.get_device_capability.return_value = (8, 6)
            cuda.mem_get_info.return_value = (4096 * 2**20, 8192 * 2**20)
            resolve = Mock(return_value=("cuda:2", 2))
            load = Mock()
            modules = {
                "torch": SimpleNamespace(cuda=cuda), "soundfile": SimpleNamespace(write=Mock()),
                "host_info": SimpleNamespace(resolve_runtime_device=resolve),
                "setup_settings": SimpleNamespace(configured_gpu_device=lambda **_: "cuda:0"),
                "qwen_env": SimpleNamespace(POINTER="qvoice-pointer", resolve=Mock(return_value=None)),
                "qwen_tts": SimpleNamespace(Qwen3TTSModel=SimpleNamespace(from_pretrained=load)),
            }
            from residency import voice_weights

            warm_weights = tuple(dest / path for path in voice_weights("qwen"))
            for probe, priority in ((True, None), (False, "1"), (False, None)):
                with self.subTest(probe=probe, priority=priority):
                    argv = ["qvoice.py", str(dest)] + ([str(dest)] if probe else [])
                    leased = False

                    @contextlib.contextmanager
                    def lease(value=None):
                        nonlocal leased
                        self.assertFalse(leased)
                        leased = True
                        try:
                            yield value
                        finally:
                            leased = False

                    def memory(_ordinal):
                        self.assertTrue(leased)
                        return (4096 * 2**20, 8192 * 2**20)

                    cuda.mem_get_info.side_effect = memory
                    broker = Mock(return_value=lease((None, Mock(), None, None)))
                    with (patch.dict(sys.modules, {**modules, "broker_runner": SimpleNamespace(gpu=broker)}),
                          patch.object(qvoice, "runtime_home", dest),
                          patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path[:]),
                          patch.dict(qvoice.os.environ),
                          patch.object(sys, "stdin", io.StringIO('{"device":"cuda:2","text":"test"}')),
                          patch.object(qvoice, "render_lock", return_value=lease()) as lock):
                        qvoice.os.environ.pop("ARTPIPE_GPU_PRIORITY", None)
                        if priority:
                            qvoice.os.environ["ARTPIPE_GPU_PRIORITY"] = priority
                        with self.assertRaisesRegex(RuntimeError, r"cuda:2 requires 6144 MiB free VRAM \(4096 MiB free\)"):
                            qvoice.main()
                    if probe:
                        lock.assert_called_once_with(vram_mib=6144)
                        broker.assert_not_called()
                    elif priority:
                        lock.assert_not_called()
                        self.assertEqual(broker.call_args.args[0]["resources"]["vram_mib"], 6144)
                        self.assertEqual(broker.call_args.kwargs["warm_weights"], warm_weights)
                    else:
                        lock.assert_called_once_with(warm_weights=warm_weights, vram_mib=6144)
                        broker.assert_not_called()
                    resolve.assert_called_once_with("cuda:2", cuda_count=3, configured="cuda:0")
                    cuda.mem_get_info.assert_called_once_with(2)
                    cuda.get_device_capability.assert_not_called()
                    load.assert_not_called()
                    resolve.reset_mock()
                    cuda.mem_get_info.reset_mock()
