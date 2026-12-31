"""Short-lived offline speech worker. Imports are isolated from ComfyUI."""
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import comfy_server
from paths import runtime_home
from render_lock import render_lock


def _flash(calls, test, checks):
    # Match Transformers' kernel integration, loading only our pinned local build.
    import torch
    import flash_attn
    from transformers.integrations.flash_attention import flash_attention_forward
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if test:
        generator = torch.Generator(device="cuda").manual_seed(73)
        # Compare BF16 rounding against a separate FP32 reference on small inputs.
        eps = torch.finfo(torch.bfloat16).eps
        for n, d in ((1, 64), (7, 128), (16, 64), (31, 128)):
            for causal in (True, False):
                qkv = [torch.randn((1, n, 2, d), dtype=torch.bfloat16, device="cuda",
                                   generator=generator) for _ in range(3)]
                ref = [t.cpu().float().transpose(1, 2) for t in qkv]
                expected = torch.nn.functional.scaled_dot_product_attention(*ref, is_causal=causal)
                actual = flash_attn.flash_attn_func(*qkv, causal=causal).transpose(1, 2).cpu().float()
                torch.testing.assert_close(actual, expected, atol=2 * eps, rtol=2 * eps)
                checks.append({"length": n, "dim": d, "causal": causal,
                               "max_abs_error": float((actual - expected).abs().max())})

    def forward(*args, **kwargs):
        calls[0] += 1
        return flash_attention_forward(*args, implementation=flash_attn, **kwargs)

    lazy_import_flash_attention(flash_attn, force_import=True)
    name = "local_flash_attention_2"
    ALL_ATTENTION_FUNCTIONS.register(name, forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, ALL_MASK_ATTENTION_FUNCTIONS["flash_attention_2"])
    return name


def _cuda_count(torch) -> int:
    if not torch.cuda.is_available():
        return 0
    if hasattr(torch.cuda, "device_count"):
        cnt = torch.cuda.device_count()
        if isinstance(cnt, int):
            return cnt
    return 1


def _free_vram_mib(torch, ordinal: int) -> int:
    free_b, _ = torch.cuda.mem_get_info() if ordinal == 0 else torch.cuda.mem_get_info(ordinal)
    return int(free_b) // 2**20


def main():
    started = time.monotonic()
    import soundfile
    import torch
    import host_info
    import setup_settings

    job = json.load(sys.stdin)
    req_device = job.get("device", "auto")
    if req_device not in ("cpu", "cuda", "auto") and not (
        isinstance(req_device, str) and req_device.startswith("cuda:") and req_device[5:].isdigit()
    ):
        raise ValueError("device must be auto, cuda, cuda:N or cpu")
    testing = len(sys.argv) == 3
    dev_str, ordinal = host_info.resolve_runtime_device(
        req_device,
        cuda_count=_cuda_count(torch),
        configured=setup_settings.configured_gpu_device(home=runtime_home),
    )
    mode = "cpu" if dev_str == "cpu" else "cuda"
    import qwen_env
    pointer = runtime_home / qwen_env.POINTER
    addons = Path(sys.argv[2]) if testing else qwen_env.resolve(
        runtime_home, pointer.read_bytes() if pointer.is_file() else None)
    if addons:
        os.environ["PATH"] = str(addons / "bin") + os.pathsep + os.environ["PATH"]
    priority = None if testing else os.environ.get("ARTPIPE_GPU_PRIORITY")
    from registry import PLUGINS
    required_mib = PLUGINS["voice"]["engines"]["qwen"]["vram_mib"]
    with contextlib.ExitStack() as stack:
        if testing and mode == "cuda":
            stack.enter_context(render_lock(vram_mib=required_mib))
            free_mib = comfy_server.make_room(lambda: _free_vram_mib(torch, ordinal or 0), required_mib)
            if free_mib < required_mib:
                raise RuntimeError(
                    f"Qwen probe on {dev_str} requires {required_mib} MiB free VRAM ({free_mib} MiB free); "
                    "free GPU memory before running ./art comfy voice."
                )
        elif mode == "cuda":
            from residency import voice_weights

            weights = voice_weights("qwen")
            warm_weights = tuple(runtime_home / path for path in weights)
            if priority is not None:
                from broker_runner import gpu
                dest = Path(sys.argv[1])
                request = {"model": "qwen", "step": dest.name, "manifest": str(dest.parent / "manifest.json"),
                           "weights": weights, "transient": True,
                           "resources": {"vram_mib": required_mib, "source": "bench_budget", "estimated": True}}
                _, heartbeat, _, _ = stack.enter_context(
                    gpu(request, int(priority), None, warm_weights=warm_weights))
                heartbeat({})
            else:
                stack.enter_context(render_lock(warm_weights=warm_weights, vram_mib=required_mib))
            free_mib = comfy_server.make_room(lambda: _free_vram_mib(torch, ordinal or 0), required_mib)
            if free_mib < required_mib:
                raise RuntimeError(
                    f"Qwen voice on {dev_str} requires {required_mib} MiB free VRAM ({free_mib} MiB free). "
                    "Options: pass device='cpu' (slower FP32 inference), use engine='kokoro' (CPU ONNX), or free GPU memory."
                )
        flash = False
        if addons and (addons / "flash_attn").is_dir() and mode == "cuda":
            cap = (torch.cuda.get_device_capability(ordinal) if ordinal is not None
                   and hasattr(torch.cuda, "get_device_capability") else None)
            flash = isinstance(cap, tuple) and len(cap) >= 2 and isinstance(cap[0], int) and cap >= (8, 0)
            if flash:
                sys.path.insert(0, str(addons))
            elif testing:
                raise RuntimeError("FlashAttention requires an NVIDIA GPU with compute capability SM >= 8.0; use --sox-only for SDPA")
        from qwen_tts import Qwen3TTSModel
        imported = time.monotonic()
        calls, checks = [0], []
        if flash and mode == "cuda":
            try:
                attention = _flash(calls, testing, checks)
            except Exception as exc:
                if testing:
                    raise RuntimeError(f"FlashAttention kernel bundle failed to load ({exc}); rerun with --sox-only for SDPA") from exc
                attention = "sdpa"
        else:
            attention = "sdpa"
        torch.set_num_threads(int(os.environ.get("ARTPIPE_QWEN_THREADS", "8")))
        torch.manual_seed(job.get("seed", 42))
        loading = time.monotonic()
        model = Qwen3TTSModel.from_pretrained(
            str(runtime_home / "models/voice/qwen"),
            local_files_only=True,
            dtype=torch.bfloat16 if mode == "cuda" else torch.float32,
            device_map=dev_str if mode == "cuda" else "cpu",
            attn_implementation=attention,
        )
        ready = time.monotonic()
        rows = []
        jobs = [job] + (qwen_env.cases()[1:] if testing else [])
        for index, line in enumerate(jobs):
            start = time.monotonic()
            before = calls[0]
            if index:
                torch.manual_seed(line["seed"])
            voice = line.get("voice", "Ryan")
            language = line.get("language", "English")
            with torch.inference_mode():
                waves, rate = model.generate_custom_voice(
                    text=line["text"], language=language, speaker=voice,
                    instruct=line.get("instruction", ""), max_new_tokens=1024,
                )
            if index == 0:
                dest = Path(sys.argv[1])
                soundfile.write(dest / "take.wav", waves[0], rate, subtype="FLOAT")
                cue = {"text":line["text"], "start":0, "end":len(waves[0]) / rate,
                       "voice":voice, "language":language, "device":mode}
                (dest / "cues.json").write_text(json.dumps([cue], ensure_ascii=False, indent=2) + "\n")
                completed = time.monotonic()
            if testing:
                import numpy as np
                rows.append(dict(voice=voice, language=language, seed=line["seed"],
                                 seconds=round(time.monotonic() - start, 3),
                                 duration=round(len(waves[0]) / rate, 3), flash_calls=calls[0] - before,
                                 ok=bool(np.isfinite(waves[0]).all() and np.any(waves[0]))))
        from step_measure import lease_result, peak, process_peak

        if mode == "cuda" and lease_result.get() is not None:
            peak(process_peak(torch, ordinal or 0))
        print(json.dumps({"qwen_seconds": {"imports": round(imported - started, 3),
                          "device_and_queue": round(loading - imported, 3),
                          "load": round(ready - loading, 3),
                          "first_render": round(completed - ready, 3)},
                          "device": mode, "attention": attention, "flash_calls": calls[0],
                          "cases": rows, "kernel_checks": checks}),
              file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
