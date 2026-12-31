"""Offline SDXL inference. Run only in the isolated packages/mvadapter interpreter."""

import contextlib
import json
import math
import sys
import time
from pathlib import Path


# Four 768px views on a 16 GB GPU reserved 11462 MiB at the peak.
# Allow 826 MiB above reserve for the CUDA context and workload variation.
BLOCK_OFFLOAD_VRAM_MIB = 11462 + 826


def camera_channels(angles, elevation):
    """MV-Adapter orthographic conditioning: view direction and unit camera position.

    The camera faces the origin with Z up. At azimuth 0 it sits on -Y. The
    six channels are spatially constant, so no mesh rendering stack is needed.
    """
    tilt = math.radians(elevation)
    rows = []
    for angle in angles:
        yaw = math.radians(angle)
        pos = (math.sin(yaw) * math.cos(tilt), -math.cos(yaw) * math.cos(tilt), math.sin(tilt))
        rows.append([(1 - x) / 2 for x in pos] + [(1 + x) / 2 for x in pos])
    return rows


def _strip_opaque_backdrop(source):
    """If an opaque reference sits on a uniform studio backdrop, flood-fill the border to transparent."""
    from collections import deque
    import numpy as np
    from PIL import Image

    arr = np.asarray(source, dtype=np.uint8)
    h, w = arr.shape[:2]
    if h < 8 or w < 8:
        return source
    pad = max(1, min(4, h // 16, w // 16))
    border = np.concatenate([
        arr[:pad, :, :3].reshape(-1, 3),
        arr[h - pad :, :, :3].reshape(-1, 3),
        arr[:, :pad, :3].reshape(-1, 3),
        arr[:, w - pad :, :3].reshape(-1, 3),
    ], axis=0).astype(np.float32)
    bg = np.median(border, axis=0)
    bdist = np.linalg.norm(border - bg, axis=-1)
    p90 = float(np.percentile(bdist, 90))
    if p90 > 24.0:
        return source
    dist = np.linalg.norm(arr[:, :, :3].astype(np.float32) - bg, axis=-1)
    tol = max(22.0, min(48.0, p90 * 2.4 + 14.0))
    cand = dist <= tol
    visited = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if cand[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if cand[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        if cy > 0 and cand[cy - 1, cx] and not visited[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and cand[cy + 1, cx] and not visited[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and cand[cy, cx - 1] and not visited[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and cand[cy, cx + 1] and not visited[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))
    fg_ratio = 1.0 - float(visited.mean())
    if not (0.01 <= fg_ratio <= 0.90):
        return source
    out = arr.copy()
    soft = np.clip((dist - tol * 0.7) / max(1.0, tol * 0.45), 0.0, 1.0)
    out[:, :, 3] = np.where(visited, (soft * 32.0).astype(np.uint8), 255)
    out[:, :, 3] = np.where(visited & (dist <= tol * 0.85), 0, out[:, :, 3])
    return Image.fromarray(out, mode="RGBA")


def reference_image(path, side, share=0.8):
    import depth_map
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        source = depth_map.eight_bit(ImageOps.exif_transpose(raw)).convert("RGBA")
    alpha = source.getchannel("A")
    if alpha.getextrema()[0] >= 250:
        source = _strip_opaque_backdrop(source)
        alpha = source.getchannel("A")
    box = alpha.point(lambda a: 255 if a >= 16 else 0).getbbox() or alpha.getbbox()
    if not box:
        raise ValueError("Empty reference alpha")
    # The model draws a subject larger than its reference, so leave more room than the views need.
    limit = int(side * share)
    subject = source.crop(box)
    scale = limit / max(subject.size)
    # Keep even a one-pixel-wide silhouette visible after downsampling.
    size = tuple(max(1, round(dim * scale)) for dim in subject.size)
    subject = subject.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), (127, 127, 127))
    canvas.paste(subject, ((side - subject.width) // 2, (side - subject.height) // 2), subject)
    return canvas


class ReferenceWriter:
    """Preserve MV-Adapter's output dictionary across Accelerate device transfers.

    Accelerate rebuilds mappings recursively. A plain writer object instead
    forwards each assignment to the dictionary retained by the pipeline.
    """
    def __init__(self, cache, readers):
        self.cache = cache
        self.readers = readers

    def __setitem__(self, name, tensor):
        # MV-Adapter also writes cross-attention states that it never reads.
        if name in self.readers:
            self.cache[name] = tensor


def preserve_reference_cache(unet):
    readers = {name for name, proc in unet.attn_processors.items() if proc.use_ref}
    if not readers:
        raise RuntimeError("MV-Adapter has no reference attention processors")

    def before_offload(module, args, kwargs):
        controls = kwargs.get("cross_attention_kwargs") or {}
        cache = controls.get("cache_hidden_states")
        if cache is not None:
            controls["cache_hidden_states"] = ReferenceWriter(cache, readers)

    unet.register_forward_pre_hook(before_offload, with_kwargs=True)


def load_pipeline(checkpoint, models, count, torch):
    from mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl import MVAdapterI2MVSDXLPipeline
    from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
    from safetensors.torch import load

    # Read sequentially into RAM so a cold disk cannot stall the shared GPU
    # slot on thousands of page faults when the UNet first moves to CUDA.
    pipe = MVAdapterI2MVSDXLPipeline.from_single_file(
        checkpoint, config=str(models / "sdxl"), local_files_only=True,
        torch_dtype=torch.float16, add_watermarker=False, disable_mmap=True,
    )
    pipe.scheduler = ShiftSNRScheduler.from_scheduler(
        pipe.scheduler, shift_mode="interpolated", shift_scale=8.0,
    )
    pipe.init_custom_adapter(num_views=count, copy_attn_weights=False)
    adapter = models / "mvadapter_i2mv_sdxl.safetensors"
    pipe.load_custom_adapter(load(adapter.read_bytes()), weight_name=adapter.name)
    preserve_reference_cache(pipe.unet)
    pipe.unet.eval().to(dtype=torch.float16)
    pipe.cond_encoder.eval().to(dtype=torch.float16)
    pipe.vae.enable_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def configure(pipe, mode, device):
    if mode == "model":
        pipe.enable_model_cpu_offload(device=device)
        pipe.cond_encoder.to(device)
    else:
        from accelerate import cpu_offload

        # Keep VAE upcasting intact. The reference pass uses it before the UNet.
        pipe.vae.to(device)
        for module in (pipe.text_encoder, pipe.text_encoder_2, pipe.cond_encoder):
            cpu_offload(module, execution_device=device)
        pipe.unet.enable_group_offload(onload_device=device, num_blocks_per_group=1)


def generate(stack, options, reference, dest, package, models, checkpoint):
    from render_lock import render_lock

    sys.path.insert(0, str(Path(package) / "source"))
    import torch

    n, side = options["views"], options["resolution"]
    image = reference_image(reference, side, options.get("reference_share", 0.8))
    # Read and construct the CPU pipeline before taking the shared GPU slot.
    # The process exit stack holds the lock through all CUDA work and cleanup.
    pipe = load_pipeline(checkpoint, Path(models), n, torch)
    target_mib = math.ceil(9500 + n * (side / 768) ** 2 * 700)
    if options["offload"] == "model":
        lease = render_lock(vram_mib=target_mib)
    else:
        lease = render_lock(vram_mib=BLOCK_OFFLOAD_VRAM_MIB, starts_short=True)
    stack.enter_context(lease)
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"MV-Adapter needs a CUDA GPU. Model offload estimates {target_mib} MiB for these views. "
            f"offload='block' is budgeted at {BLOCK_OFFLOAD_VRAM_MIB} MiB for four 768px views."
        )
    import host_info
    import setup_settings
    raw_cnt = torch.cuda.device_count() if hasattr(torch.cuda, "device_count") else 1
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else 1
    dev_str, _ = host_info.resolve_runtime_device(
        "cuda", cuda_count=cuda_cnt, configured=setup_settings.configured_gpu_device(), gpu_required=True
    )
    device = torch.device(dev_str)
    def free_mib():
        return torch.cuda.mem_get_info(device)[0] // 2**20

    if options["unload_idle"]:
        import comfy_server

        free = comfy_server.make_room(free_mib, target_mib)
    else:
        free = free_mib()
    mode = options["offload"]
    if mode not in ("model", "block"):
        raise ValueError(f"MV-Adapter offload must be 'model' or 'block', got {mode!r}")
    if mode == "model" and isinstance(free, (int, float)) and free < target_mib:
        raise RuntimeError(
            f"MV-Adapter offload='model' requires {target_mib} MiB free VRAM on {dev_str} ({int(free)} MiB free). "
            f"offload='block' is budgeted at {BLOCK_OFFLOAD_VRAM_MIB} MiB for four 768px views. "
            "Set unload_idle=true to release cached weights when ComfyUI is idle, or free GPU memory."
        )
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(options["seed"])
    configure(pipe, mode, device)
    cameras = torch.tensor(camera_channels(options["angles"], options["elevation"]))
    with torch.inference_mode():
        images = pipe(
            prompt=options["prompt"], negative_prompt=options["negative"],
            width=side, height=side, num_inference_steps=options["steps"],
            guidance_scale=options["cfg"], num_images_per_prompt=n,
            control_image=cameras[:, :, None, None].expand(n, 6, side, side),
            reference_image=image, reference_conditioning_scale=options["strength"],
            generator=torch.Generator(device=device).manual_seed(options["seed"]),
        ).images
    inference_seconds = round(time.monotonic() - started, 3)
    folder = Path(dest) / "frames"
    folder.mkdir()
    for index, view in enumerate(images):
        view.convert("RGBA").save(folder / f"{index:04d}.png")
    from step_measure import peak, process_peak

    allocated = math.ceil(torch.cuda.max_memory_allocated(device) / 2**20)
    reserved = math.ceil(torch.cuda.max_memory_reserved(device) / 2**20)
    peak(process_peak(torch, device))
    return dict(offload=mode, free_before_mib=free, inference_seconds=inference_seconds,
                peak_allocated_mib=allocated, peak_reserved_mib=reserved)


if __name__ == "__main__":
    # -I excludes the script directory. Only add our own modules and the pinned package.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    with contextlib.ExitStack() as stack, contextlib.redirect_stdout(sys.stderr):
        stats = generate(stack, **json.load(sys.stdin))
    print(json.dumps(stats, separators=(",", ":")))
