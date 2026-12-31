"""MOSS v2 process. Import and prepare the pipeline before claiming the GPU."""
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from zipimport import zipimporter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paths import runtime_home
from broker_runner import gpu
import comfy_server
from registry import PLUGINS
from capabilities.sfx_moss.run import SAFETENSORS_VAE, weight_files


def _load_safetensors_vae(path: Path) -> tuple[dict, dict]:
    from safetensors.torch import load_file

    shape = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["kwargs"]
    return load_file(str(path), device="cpu"), {"kwargs": dict(shape)}


def vae_file(home: Path) -> Path:
    """The VAE and the file that names its layers. A copy from before 1.0 has only the pickle."""
    path = Path(home) / SAFETENSORS_VAE
    for needed in (path, path.with_suffix(".json")):
        if not needed.is_file():
            raise FileNotFoundError(f"MOSS safetensors VAE missing at {needed}. Run ./art install sfx_moss")
    return path


def _safe_vae_weights(location, home: Path) -> tuple[dict, dict]:
    """Load the pinned safetensors DAC VAE directly; never open pickle files."""
    del location
    return _load_safetensors_vae(vae_file(home))


def _install_safe_loader(base_cls):
    """Replace descript_audiotools BaseModel's unguarded pickle and torch.load path."""

    @classmethod
    def _disabled_package(cls, *args, **kwargs):
        raise RuntimeError("torch.package pickle archives are disabled")

    @classmethod
    def _safe_load(cls, location, *args, package_name=None, strict=False, **kwargs):
        del package_name
        state_dict, metadata = _safe_vae_weights(location, runtime_home)
        init_kwargs = dict(metadata.get("kwargs") or {})
        init_kwargs.update(kwargs)
        sig = inspect.signature(cls)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            allowed = set(sig.parameters)
            init_kwargs = {k: v for k, v in init_kwargs.items() if k in allowed}
        model = cls(*args, **init_kwargs)
        model.load_state_dict(state_dict, strict=strict)
        model.metadata = {"kwargs": init_kwargs}
        return model

    base_cls._load_package = _disabled_package
    base_cls.load = _safe_load


def pipeline():
    """Use only the inference subset of the pinned audio tools distribution."""
    package = runtime_home / "packages/moss"
    sys.path[:0] = [str(package / name) for name in (
        "diffusers-0.43.0-py3-none-any.whl", "ftfy-6.3.1-py3-none-any.whl",
        "wcwidth-0.9.6-py3-none-any.whl")]
    # The DAC loader needs BaseModel. The full audiotools initializer imports
    # training, notebook and evaluation packages. AudioSignal is a type hint
    # for the unused file codec, never a waveform on the tensor inference path.
    wheel = package / "descript_audiotools-0.7.2-py2.py3-none-any.whl"
    importer = zipimporter(str(wheel / "audiotools/ml/layers"))
    module = ModuleType("audiotools.ml")
    exec(importer.get_code("base"), module.__dict__)
    _install_safe_loader(module.BaseModel)
    audio = ModuleType("audiotools")
    audio.AudioSignal = object
    sys.modules.update({"audiotools": audio, "audiotools.ml": module})
    # Load this exact package without probing the content drive on every import.
    name = "moss_soundeffect_v2"
    spec = importlib.util.spec_from_file_location(name, package / name / "__init__.py")
    moss = importlib.util.module_from_spec(spec)
    sys.modules[name] = moss
    spec.loader.exec_module(moss)
    return moss.MossSoundEffectPipeline


def main():
    started = time.monotonic()
    import torch
    torch.set_num_threads(int(os.environ["MOSS_THREADS"]))
    step = json.load(sys.stdin)
    dest = Path(sys.argv[1])
    factory = pipeline()
    print("Import seconds", round(time.monotonic() - started, 2), flush=True)
    req_device = step["device"]
    spec = PLUGINS["sfx_moss"]
    need = spec["resources"].get("vram_mib") or spec.get("engines", {}).get("moss", {}).get("vram_mib_est") or 12000
    import host_info
    import setup_settings
    raw_cnt = torch.cuda.device_count() if (torch.cuda.is_available() and hasattr(torch.cuda, "device_count")) else (1 if torch.cuda.is_available() else 0)
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
    if req_device != "cpu" and cuda_cnt <= 0:
        raise ValueError(
            f"MOSS v2 requires a CUDA GPU with ~{need} MiB VRAM (no CUDA GPU detected). "
            "Options: use default Stable Audio 3 on a GPU host, or explicitly pass device='cpu' with small steps "
            "(e.g. steps=8, ~65 s load+generate after ~430 s cold import; 100 steps on CPU takes >10 min)."
        )
    dev_str, ordinal = host_info.resolve_runtime_device(
        req_device,
        cuda_count=cuda_cnt,
        configured=setup_settings.configured_gpu_device(home=runtime_home),
    )
    on_gpu = dev_str != "cpu"
    vae_file(runtime_home)
    from contextlib import nullcontext
    request = {"model": "moss", "transient": True, "step": dest.name,
               "resources": {"vram_mib": need, "estimated": True}}
    priority = int(os.environ.get("ARTPIPE_GPU_PRIORITY") or 0)
    warm = weight_files(runtime_home)
    with gpu(request, priority, None, warm_weights=warm) if on_gpu else nullcontext():
        if on_gpu:
            def _probe_free_mib():
                free_b, _ = torch.cuda.mem_get_info() if not ordinal else torch.cuda.mem_get_info(ordinal)
                return int(free_b) // 2**20

            free_mib = comfy_server.make_room(_probe_free_mib, need)
            if free_mib < need:
                raise RuntimeError(
                    f"MOSS v2 on {dev_str} requires ~{need} MiB free VRAM ({free_mib} MiB free). "
                    "Options: use default Stable Audio 3, free GPU memory, or explicitly pass device='cpu' with small steps."
                )
        started = time.monotonic()
        torch.manual_seed(step["seed"])
        pipe = factory.from_pretrained(runtime_home / "models/moss", device=dev_str,
                                       torch_dtype=torch.bfloat16)
        engine = getattr(pipe, "engine", None)
        if on_gpu and isinstance(getattr(engine, "vram_management_enabled", None), bool):
            engine.vram_management_enabled = True
        waveform = pipe(prompt=step["prompt"], seconds=math.ceil(step["frames"] / 4800) / 10,
                        num_inference_steps=step["steps"], cfg_scale=step["cfg"],
                        sigma_shift=step["sigma_shift"], seed=step["seed"])
        if pipe.sample_rate != 48000 or waveform.shape[:2] != (1, 1):
            raise ValueError("Expected a single 48 kHz mono waveform")
        waveform[0, 0].float().cpu().numpy().astype("<f4").tofile(dest / "wave.f32")
        print("Load and inference seconds", round(time.monotonic() - started, 2))
        if on_gpu:
            peak = torch.cuda.max_memory_allocated() if not ordinal else torch.cuda.max_memory_allocated(ordinal)
            import step_measure

            step_measure.peak(step_measure.process_peak(torch, ordinal or 0))
            print("Peak allocated MiB", peak // 2**20)


if __name__ == "__main__":
    main()
