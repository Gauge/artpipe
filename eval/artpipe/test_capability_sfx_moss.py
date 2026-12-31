from contextlib import contextmanager, redirect_stdout
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import main
import installation
import model_registry
from capabilities.sfx_moss import infer
from capabilities.sfx_moss.plan import frames


class MossTests(unittest.TestCase):
    def test_loop_planning_uses_the_exact_frame_budget(self):
        from capabilities.sfx_moss import plan

        self.assertEqual(set(plan.PROMPT_FACTS), {"moss"})
        self.assertEqual(plan.needs({"device": "cpu"}), {"group": "cpu"})
        self.assertEqual(plan.frames({"seconds": .1, "loop": True}), (4800, 1200))
        self.assertEqual(plan.frames({"seconds": 1, "loop": True}), (48000, 3840))
        self.assertEqual(plan.frames({"seconds": 1, "loop": False}), (48000, 0))
        plan.validate({"seconds": 30, "loop": False, "trim_db": -30})
        plan.validate({"seconds": 30, "loop": False, "trim_start": True})
        plan.validate({"seconds": 29.92, "loop": True})
        with self.assertRaisesRegex(ValueError, r"MOSS supports 30 seconds including loop overlap; longest direct sfx_moss loop is 29\.92 s \(ambienceloop up to 14\.96 s\)"):
            plan.validate({"seconds": 29.92003, "loop": True})
        with self.assertRaisesRegex(ValueError, "^trim_db is for one-shots[.] Loops keep their length$"):
            plan.validate({"seconds": 1, "loop": True, "trim_db": -30})
        with self.assertRaisesRegex(ValueError, "^trim_start is for one-shots[.] Loops keep their length$"):
            plan.validate({"seconds": 1, "loop": True, "trim_start": True})
        with self.assertRaisesRegex(ValueError, "^use either trim_start or trim_db, not both$"):
            plan.validate({"seconds": 1, "loop": False, "trim_start": True, "trim_db": -30})

    def test_installer_has_every_pin(self):
        db = model_registry.Registry()
        pins = db.groups["moss"]
        self.assertTrue(all(installation.source(db, row) for row in pins))
        self.assertEqual({row["path"].split("/")[0] for row in pins}, {"models", "packages"})
        for row in pins:
            name = db.component(row)["id"]
            self.assertEqual(db.resolve(name)["components"][0]["path"], row["path"])

    def test_selection_and_exact_duration(self):
        brief = {"goal": "foley", "prompt": "train", "seed": 42}
        self.assertEqual(main.validate(brief)["steps"][0]["kind"], "sfx")
        for seconds in (.05, 1.375, 30):
            step = main.validate(dict(brief, engine="moss", seconds=seconds))["steps"][0]
            self.assertEqual(step["kind"], "sfx_moss")
            self.assertEqual(frames(dict(step, loop=False)), (round(seconds * 48000), 0))
        with self.assertRaises(ValueError):
            main.validate(dict(brief, engine="moss", seconds=30, loop=True))
        with self.assertRaises(ValueError):
            main.validate(dict(brief, engine="moss", seconds=31))

    def test_ambience_reuses_the_existing_loop_and_checks(self):
        for seconds in (2, 5, 12):
            steps = main.validate({"goal": "ambienceloop", "engine": "moss", "device": "cpu",
                                   "prompt": "Wind in long grass", "seconds": seconds})["steps"]
            self.assertEqual([s["kind"] for s in steps], ["sfx_moss", "audioloop", "wavcheck"])
            self.assertGreater(steps[0]["seconds"], seconds)
            self.assertEqual(steps[1]["seconds"], seconds)

    def test_loop_run_renders_search_margin_so_leading_silence_is_excluded(self):
        import wave
        from capabilities.sfx_moss import run as moss_run

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            seen_frames = []

            def fake_worker(cmd, *, input, text, env, stdout, stderr):
                payload = json.loads(input)
                n = int(payload["frames"])
                seen_frames.append(n)
                t = np.arange(n, dtype=np.float32) / 48000.0
                wave_f32 = (0.35 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)
                # First 0.70 s is nearly silent, just like sfx_moss-1
                wave_f32[: int(0.70 * 48000)] = 0.0
                (dest / "wave.f32").write_bytes(wave_f32.astype("<f4").tobytes())
                return SimpleNamespace(returncode=0)

            with patch.object(moss_run.subprocess, "run", side_effect=fake_worker):
                wav_path = moss_run.run(
                    {"seconds": 2.0, "loop": True, "device": "cpu", "prompt": "steady brook", "seed": 19},
                    dest,
                    Path,
                    None,
                )

            # Should request search slack beyond length + blend (capped at 30 s) so audioloop skips the 0.70 s gap
            self.assertGreater(seen_frames[0], 96000 + 3840)
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnframes(), 96000)
                pcm = np.frombuffer(wf.readframes(96000), dtype="<i2").astype(np.float32) / 32768.0
            head_rms = float(np.sqrt(np.mean(pcm[: int(0.25 * 48000)] ** 2)))
            self.assertGreater(head_rms, 0.20)


class MossInferenceContractTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "step-3"
        self.dest.mkdir()
        st_vae = self.root / "models/moss/vae/diffusion_pytorch_model.safetensors"
        st_vae.parent.mkdir(parents=True)
        st_vae.write_bytes(b"st")
        st_vae.with_suffix(".json").write_text("{}")
        self.step = dict(device="cpu", seed=714, prompt="Dry leaves brushing a window", frames=4801,
                         steps=8, cfg=3.75, sigma_shift=2.125)
        self.values = np.array([.25, -.75, .125, .5], dtype=np.float32)
        self.waveform = self.tensor((1, 1, 4))
        self.pipe = Mock(return_value=self.waveform, sample_rate=48000)
        self.factory = Mock()
        self.factory.from_pretrained.return_value = self.pipe
        self.cuda = SimpleNamespace(
            is_available=Mock(return_value=False),
            device_count=Mock(return_value=3),
            mem_get_info=Mock(return_value=(12000 * 2**20, 16000 * 2**20)),
            max_memory_allocated=Mock(return_value=8151 * 2**20 + 456),
        )
        self.torch = Mock(cuda=self.cuda, bfloat16=object())

    def tensor(self, shape):
        value = np.resize(self.values, shape)
        class Waveform:
            def __init__(self, data):
                self.data = data
                self.shape = data.shape

            def __getitem__(self, key):
                return Waveform(self.data[key])

            def float(self):
                return Waveform(self.data.astype(np.float32))

            def cpu(self):
                return self

            def numpy(self):
                return self.data

        return Waveform(value)

    def execute(self, **step):
        import host_info
        import setup_settings

        stdout = io.StringIO()
        events = []

        @contextmanager
        def lease(*args, **kwargs):
            events.append("lease")
            yield
            events.append("release")

        def pipeline():
            events.append("import")
            return self.factory

        with (
            patch.dict(sys.modules, {"torch": self.torch}),
            patch.dict(os.environ, {"MOSS_THREADS": "3"}),
            patch.object(infer, "runtime_home", self.root),
            patch.object(sys, "stdin", io.StringIO(json.dumps(self.step | step))),
            patch.object(sys, "argv", ["infer.py", str(self.dest)]),
            patch.object(infer, "pipeline", side_effect=pipeline),
            patch.object(infer, "gpu", side_effect=lease) as gpu,
            patch.object(infer, "time", SimpleNamespace(monotonic=Mock(side_effect=[10., 12.34521, 20., 22.67891]))),      # its own clock: other threads read the real one
            patch.object(host_info, "resolve_runtime_device", wraps=host_info.resolve_runtime_device) as resolve,
            patch.object(setup_settings, "configured_gpu_device", return_value="cuda:1") as configured,
            patch.object(infer, "print", create=True, wraps=print) as printed,
            redirect_stdout(stdout),
        ):
            infer.main()
        configured.assert_called_once_with(home=self.root)
        return SimpleNamespace(events=events, gpu=gpu, resolve=resolve, text=stdout.getvalue(), printed=printed)

    def test_worker_entrypoint_prepends_the_tools_folder(self):
        before = [str(self.root), *sys.path]
        with patch.object(sys, "path", before.copy()):
            runpy.run_path(infer.__file__)
            self.assertEqual(sys.path, [str(Path(infer.__file__).resolve().parents[2]), *before])

    def test_pipeline_loads_pinned_wheels_and_only_the_audio_inference_subset(self):
        package = self.root / "packages" / "moss"
        package.mkdir(parents=True)
        wheel = package / "descript_audiotools-0.7.2-py2.py3-none-any.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr("audiotools/ml/layers/base.py", "class BaseModel:\n    tag = 'inference'\n")
        source = package / "moss_soundeffect_v2"
        source.mkdir()
        (source / "__init__.py").write_text(
            "from audiotools import AudioSignal\nfrom audiotools.ml import BaseModel\n"
            "class MossSoundEffectPipeline(BaseModel):\n    audio_type = AudioSignal\n", encoding="utf-8")
        before = sys.path.copy()
        with patch.object(infer, "runtime_home", self.root), patch.object(sys, "path", before.copy()), patch.dict(sys.modules):
            pipeline = infer.pipeline()
            self.assertEqual(sys.path, [str(package / name) for name in (
                "diffusers-0.43.0-py3-none-any.whl", "ftfy-6.3.1-py3-none-any.whl", "wcwidth-0.9.6-py3-none-any.whl",
            )] + before)
            self.assertEqual((pipeline.__name__, pipeline.__module__, pipeline.tag, pipeline.audio_type),
                             ("MossSoundEffectPipeline", "moss_soundeffect_v2", "inference", object))
            self.assertIs(sys.modules["moss_soundeffect_v2"].MossSoundEffectPipeline, pipeline)
            self.assertEqual(sys.modules["audiotools"].__name__, "audiotools")
            self.assertEqual(sys.modules["audiotools.ml"].BaseModel.__module__, "audiotools.ml")

    def test_vae_loader_uses_safetensors_only_and_disables_pickle(self):
        package = self.root / "packages" / "moss"
        package.mkdir(parents=True)
        wheel = package / "descript_audiotools-0.7.2-py2.py3-none-any.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr(
                "audiotools/ml/layers/base.py",
                "import torch\n"
                "class BaseModel:\n"
                "    @classmethod\n"
                "    def _load_package(cls, path, package_name=None):\n"
                "        raise AssertionError('unguarded _load_package must never run')\n"
                "    @classmethod\n"
                "    def load(cls, location, *args, **kwargs):\n"
                "        return torch.load(location, 'cpu')\n",
            )
        source = package / "moss_soundeffect_v2"
        source.mkdir()
        (source / "__init__.py").write_text(
            "from audiotools.ml import BaseModel\n"
            "class MossSoundEffectPipeline(BaseModel):\n"
            "    def __init__(self, sample_rate=48000, latent_dim=128):\n"
            "        self.sample_rate = sample_rate\n"
            "        self.latent_dim = latent_dim\n"
            "        self.loaded = None\n"
            "        self.strict = None\n"
            "    def load_state_dict(self, state_dict, strict=False):\n"
            "        self.loaded = state_dict\n"
            "        self.strict = strict\n",
            encoding="utf-8",
        )
        vae_dir = self.root / "models" / "moss" / "vae"
        st_file = vae_dir / "diffusion_pytorch_model.safetensors"
        expected_weight = [0.25, -0.5, 1.0]
        st_file.write_text(json.dumps({"tensors": {"weight": expected_weight}}), encoding="utf-8")
        (vae_dir / "config.json").write_text(json.dumps({"latent_dim": 128}), encoding="utf-8")
        (vae_dir / "diffusion_pytorch_model.json").write_text(
            json.dumps({"kwargs": {"sample_rate": 48000, "latent_dim": 64, "unused_flag": True}}),
            encoding="utf-8",
        )

        fake_st_torch = SimpleNamespace(
            load_file=lambda path, device="cpu": json.loads(Path(path).read_text(encoding="utf-8"))["tensors"],
        )
        fake_st = SimpleNamespace(torch=fake_st_torch)
        fake_torch = SimpleNamespace(load=Mock(side_effect=AssertionError("torch.load must never be called")))

        with (
            patch.object(infer, "runtime_home", self.root),
            patch.object(sys, "path", sys.path.copy()),
            patch.dict(sys.modules, {"torch": fake_torch, "safetensors": fake_st, "safetensors.torch": fake_st_torch}),
        ):
            cls = infer.pipeline()
            with self.assertRaisesRegex(RuntimeError, "torch.package pickle archives are disabled"):
                cls._load_package(str(st_file))

            loaded = cls.load(str(vae_dir / "ignored_legacy.pth"), strict=True)
            self.assertEqual((loaded.sample_rate, loaded.latent_dim, loaded.strict), (48000, 64, True))
            self.assertEqual(loaded.loaded["weight"], expected_weight)
            fake_torch.load.assert_not_called()

            st_file.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "./art install sfx_moss"):
                cls.load(str(st_file))

    def test_cpu_uses_exact_duration_seed_and_little_endian_mono_samples(self):
        call = self.execute()
        call.gpu.assert_not_called()
        call.resolve.assert_called_once_with("cpu", cuda_count=0, configured="cuda:1")
        self.cuda.device_count.assert_not_called()
        self.cuda.mem_get_info.assert_not_called()
        self.cuda.max_memory_allocated.assert_not_called()
        self.torch.set_num_threads.assert_called_once_with(3)
        self.torch.manual_seed.assert_called_once_with(714)
        self.factory.from_pretrained.assert_called_once_with(self.root / "models/moss", device="cpu", torch_dtype=self.torch.bfloat16)
        self.pipe.assert_called_once_with(prompt=self.step["prompt"], seconds=.2, num_inference_steps=8,
                                         cfg_scale=3.75, sigma_shift=2.125, seed=714)
        self.assertEqual((self.dest / "wave.f32").read_bytes(), self.values.astype("<f4").tobytes())
        self.assertEqual(call.events, ["import"])
        self.assertEqual(call.text, "Import seconds 2.35\nLoad and inference seconds 2.68\n")
        self.assertEqual(call.printed.call_args_list[0].kwargs, {"flush": True})

    def test_cuda_checks_real_ordinals_and_holds_the_requested_lease_during_generation(self):
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 2
        self.pipe.engine = SimpleNamespace(vram_management_enabled=False)
        for ordinal in (0, 1):
            self.pipe.engine.vram_management_enabled = False
            self.cuda.mem_get_info.reset_mock()
            self.cuda.max_memory_allocated.reset_mock()
            with self.subTest(ordinal=ordinal):
                call = self.execute(device=f"cuda:{ordinal}", frames=4800)
                self.assertTrue(self.pipe.engine.vram_management_enabled)
                call.resolve.assert_called_once_with(f"cuda:{ordinal}", cuda_count=2, configured="cuda:1")
                call.gpu.assert_called_once_with(
                    {"model": "moss", "transient": True, "step": "step-3", "resources": {"vram_mib": 12000, "estimated": True}},
                    0, None, warm_weights=infer.weight_files(self.root))
                self.assertEqual(call.events, ["import", "lease", "release"])
                self.assertEqual(call.text, "Import seconds 2.35\nLoad and inference seconds 2.68\nPeak allocated MiB 8151\n")
                self.cuda.mem_get_info.assert_called_once_with(*([ordinal] if ordinal else []))
                self.cuda.max_memory_allocated.assert_called_once_with(*([ordinal] if ordinal else []))
                self.assertEqual(self.pipe.call_args.kwargs["seconds"], .1)
        self.cuda.mem_get_info.return_value = (11999 * 2**20, 16000 * 2**20)
        self.factory.from_pretrained.reset_mock()
        with self.assertRaisesRegex(RuntimeError, r"MOSS v2 on cuda:1 requires ~12000 MiB free VRAM \(11999 MiB free\)"):
            self.execute(device="cuda:1")
        self.factory.from_pretrained.assert_not_called()

    def test_device_count_fallbacks_and_bad_waveforms(self):
        with self.assertRaisesRegex(ValueError, "no CUDA GPU detected"):
            self.execute(device="cuda")
        self.factory.from_pretrained.assert_not_called()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 1
        self.execute(device="cuda:0")
        self.cuda.device_count.return_value = "unknown"
        call = self.execute(device="cuda:0")
        call.resolve.assert_called_once_with("cuda:0", cuda_count=1, configured="cuda:1")
        self.torch.cuda = SimpleNamespace(is_available=lambda: True, mem_get_info=self.cuda.mem_get_info,
                                         max_memory_allocated=self.cuda.max_memory_allocated)
        call = self.execute(device="cuda:0")
        call.resolve.assert_called_once_with("cuda:0", cuda_count=1, configured="cuda:1")
        self.torch.cuda.is_available = lambda: False
        call = self.execute()
        call.resolve.assert_called_once_with("cpu", cuda_count=0, configured="cuda:1")
        for sample_rate, shape in [(44100, (1, 1, 4)), (48000, (1, 2, 4)), (48000, (2, 1, 4))]:
            self.pipe.sample_rate = sample_rate
            self.pipe.return_value = self.tensor(shape)
            with self.subTest(rate=sample_rate, shape=shape), self.assertRaisesRegex(
                ValueError, "^Expected a single 48 kHz mono waveform$"
            ):
                self.execute()


class MossDispatchTests(unittest.TestCase):
    def test_worker_contract_exports_exact_loop_overlap_and_cleans_intermediate_samples(self):
        from capabilities.sfx_moss import run
        import subprocess

        step = {"seconds": .125, "loop": True, "seed": 15, "prompt": "wind against fabric", "device": "cpu"}
        samples = np.linspace(-.3, .6, 13500, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            output = dest / "loop.wav"

            def infer(cmd, **options):
                self.assertEqual(cmd, [sys.executable, "-B", "-s", str(Path(run.__file__).with_name("infer.py")), str(dest)])
                self.assertEqual(json.loads(options["input"]), step | {"frames": 13500})
                self.assertEqual((options["text"], options["stderr"]), (True, subprocess.STDOUT))
                self.assertEqual(options["stdout"].name, str(dest / "moss.log"))
                options["stdout"].write("fixture imported\n")
                env = options["env"]
                self.assertEqual({key: env.get(key) for key in ("HF_HUB_OFFLINE", "TORCHDYNAMO_DISABLE",
                                                               "MOSS_THREADS", "TOKENIZERS_PARALLELISM")},
                                 {"HF_HUB_OFFLINE": "1", "TORCHDYNAMO_DISABLE": "1", "MOSS_THREADS": "2",
                                  "TOKENIZERS_PARALLELISM": "false"})
                (dest / "wave.f32").write_bytes(samples.astype("<f4").tobytes())
                return SimpleNamespace(returncode=0)

            def save(pcm, config, out, length, overlap, **options):
                self.assertEqual(pcm.dtype, np.float32)
                np.testing.assert_array_equal(pcm, samples[:, None])
                self.assertEqual((config, out, length, overlap), (step | {"kind": "sfx"}, dest, 6000, 1500))
                self.assertEqual(options, {"metadata": {"engine": "moss", "seed": 15}})
                return output

            with (
                patch.object(run.capacity, "threads", return_value=2) as threads,
                patch.object(run.subprocess, "run", side_effect=infer),
                patch.object(run.sound, "_export", side_effect=save),
            ):
                self.assertEqual(run.run(step, dest, None, None), output)
            threads.assert_called_once_with(8)
            self.assertEqual((dest / "moss.log").read_text(), "fixture imported\n")
            self.assertFalse((dest / "wave.f32").exists())

    def test_failed_worker_names_the_log_and_stops_before_exporting(self):
        from capabilities.sfx_moss import run

        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            with (
                patch.object(run.subprocess, "run", return_value=SimpleNamespace(returncode=5)),
                patch.object(run.sound, "_export") as export,
                self.assertRaises(ValueError) as raised,
            ):
                run.run({"seconds": .125, "loop": False, "seed": 15, "device": "cpu"}, dest, None, None)
            self.assertEqual(str(raised.exception), f"MOSS worker exited 5, see {dest / 'moss.log'}")
            export.assert_not_called()

    def test_gpu_worker_warms_the_selected_model_components_in_load_order(self):
        from capabilities.sfx_moss import run

        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            for rel, payload in (
                ("models/moss/text_encoder/model-00001-of-00002.safetensors", b"a" * 16),
                ("models/moss/text_encoder/model-00002-of-00002.safetensors", b"b" * 12),
                ("models/moss/transformer/diffusion_pytorch_model.safetensors", b"c" * 20),
                ("models/moss/vae/diffusion_pytorch_model.safetensors", b"d" * 10),
            ):
                target = home / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)

            text_first, text_second, transformer = (home / rel for rel in run.WEIGHT_SHARDS)
            st_vae = home / run.SAFETENSORS_VAE
            self.assertEqual(run.weight_files(home), (text_first, text_second, st_vae, transformer))

    def test_a_copy_with_only_the_pickle_needs_new_files_and_changes_none(self):
        from capabilities.sfx_moss import run

        rows = {r["path"]: r for r in json.loads(Path(run.__file__).with_name("install.lock.json").read_text())}
        self.assertEqual(rows["models/moss/vae/config.json"]["bytes"], 169)      # the file such a copy has: a changed one stops the install
        self.assertTrue({run.SAFETENSORS_VAE, run.SAFETENSORS_VAE.replace(".safetensors", ".json")} <= rows.keys())
        self.assertFalse([path for path in rows if path.endswith(".pth")])

    def test_moss_loop_cap_names_longest_working_length_at_plan(self):
        import main

        with self.assertRaisesRegex(ValueError, r"32\.08 s.*14\.96 s"):
            main.validate({"goal": "ambienceloop", "prompt": "Wind in grass", "seconds": 16, "engine": "moss"})
        ok = main.validate({"goal": "ambienceloop", "prompt": "Wind in grass", "seconds": 14.96, "engine": "moss"})
        self.assertEqual(ok["steps"][0]["kind"], "sfx_moss")

        with self.assertRaisesRegex(ValueError, r"29\.92 s.*14\.96 s"):
            main.validate({"steps": [{"id": "s", "seed": 1, "kind": "sfx_moss", "prompt": "Rain", "seconds": 30, "loop": True}]})
        ok_direct = main.validate({"steps": [{"id": "s", "seed": 1, "kind": "sfx_moss", "prompt": "Rain", "seconds": 29.92, "loop": True}]})
        self.assertEqual(ok_direct["steps"][0]["seconds"], 29.92)
