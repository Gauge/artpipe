"""Train ViTMatte-S's decoder on new procedural mattes. Checkpoints contain tensors only."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[3] / "tools/artpipe"), str(HERE.parent / "layers")]
from layer_matte import make_trimap as trimap_from_mask
SEED = 781329
SIDE = 256


def make_trimap(alpha, rng):
    """Simulate rough supports with correlated contour errors and uncertain soft edges."""
    import cv2
    import numpy as np
    from scipy import ndimage

    mask = alpha >= rng.uniform(62, 178)
    if not mask.any():
        mask = alpha > 4
    # Offsets vary gradually along a contour and can remove subpixel strands.
    shifts = cv2.resize(rng.uniform(-3, 3, (6, 6)).astype(np.float32), mask.shape[::-1],
                        interpolation=cv2.INTER_LINEAR)
    if mask.any() and not mask.all():
        signed = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        mask = signed + shifts + rng.uniform(-2, 2) > 0
    return trimap_from_mask(mask, int(rng.integers(3, 10)))


def place(rgba, rng):
    """Resize straight RGBA through premultiplied colour and place on a blank tile."""
    import cv2
    import numpy as np

    h, w = rgba.shape[:2]
    span = int(rng.integers(132, SIDE - 12))
    target = max(1, round(w * span / max(h, w))), max(1, round(h * span / max(h, w)))
    pm = rgba.astype(np.float32) / 255
    pm[..., :3] *= pm[..., 3:4]
    pm = cv2.resize(pm, target, interpolation=cv2.INTER_AREA)
    pm[..., :3] /= np.maximum(pm[..., 3:4], 1e-8)
    x = int(rng.integers(3, SIDE - target[0] - 2))
    y = int(rng.integers(3, SIDE - target[1] - 2))
    out = np.zeros((SIDE, SIDE, 4), np.uint8)
    out[y:y + target[1], x:x + target[0]] = np.rint(np.clip(pm, 0, 1) * 255).astype(np.uint8)
    return out, [x, y, *target]


def prepare(args):
    import cv2
    import numpy as np
    import layer_scenes

    sys.path.insert(0, str(args.soft_recipes.resolve()))
    import layer_soft

    cv2.setNumThreads(1)
    # Skip fixed SVG assets, which cannot be regenerated with a new seed.
    specs = [s for s in layer_soft.ELEMENT_SPECS if s.source_kind == "procedural" and not s.holdout and "ccby" not in s.id
             and not s.builder.startswith("svg_") and not s.builder.endswith("_svg")]
    if not specs:
        raise ValueError("No seeded softkeys development recipes")
    args.data.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.data.with_suffix(".partial.npy")
    contents = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                         shape=(args.samples, SIDE, SIDE, 5))
    sources = []
    for i in range(args.samples):
        seed = SEED + i
        rng = np.random.default_rng(seed)
        if i % 3:
            recipe = specs[(i + i // 3) % len(specs)]
            spec = replace(recipe, seed=seed)
            fg, a = layer_soft.generate_element(spec, cache_3d=temporary.parent)
            rgba = np.dstack((fg, a))
            style, recipe_name = spec.style, recipe.id
        else:
            source_style = layer_scenes.STYLES[(i // 3) % len(layer_scenes.STYLES)]
            edge = layer_scenes.EDGES[(i // 5) % len(layer_scenes.EDGES)]
            case = layer_scenes.scene_case(seed, style=source_style, edge=edge)
            layers = [l for l in case.truth.layers if l.role != "background" and l.blend == "normal"]
            target = layers[int(rng.integers(len(layers)))].rgba
            ys, xs = np.nonzero(target[..., 3])
            rgba = target[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            style = {"flat": "flat_vector", "cel": "cel_anime", "soft": "painterly",
                     "textured": "painterly"}.get(source_style, source_style)
            recipe_name = f"scene_case/{source_style}/{edge}"
        target, pos = place(rgba, rng)
        alpha = target[..., 3]
        x, y, w, h = pos
        fg = target[:, :, :3]
        kind = ("plain", "busy", "close")[(i // 7) % 3]
        plate, _ = layer_soft.make_background(kind, style, fg[y:y+h, x:x+w], alpha[y:y+h, x:x+w],
                                                pos, (SIDE, SIDE), seed, assets_home=None)
        source = (fg.astype(np.uint16) * alpha[..., None] +
                  plate.astype(np.uint16) * (255 - alpha[..., None]) + 127) // 255
        contents[i, ..., :3] = source
        contents[i, ..., 3] = make_trimap(alpha, rng)
        contents[i, ..., 4] = alpha
        sources.append({"seed": seed, "recipe": recipe_name, "style": style, "background": kind})
        if (i + 1) % 40 == 0:
            print(f"Prepared {i + 1}/{args.samples}", flush=True)
    contents.flush()
    del contents
    os.replace(temporary, args.data)
    args.data.with_suffix(".json").write_text(json.dumps({"samples": sources}, indent=1) + "\n")


def fit(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor
    from broker_runner import gpu

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    samples = np.load(args.data, mmap_mode="r", allow_pickle=False)
    if samples.dtype != np.uint8 or samples.shape[1:] != (SIDE, SIDE, 5) or not len(samples):
        raise ValueError("Expected a prepared uint8 training array")
    with args.data.open("rb") as f:
        data_digest = hashlib.file_digest(f, "sha256").hexdigest()
    with (args.base / "model.safetensors").open("rb") as f:
        weight_digest = hashlib.file_digest(f, "sha256").hexdigest()
    settings = {"base": weight_digest, "data": data_digest, "batch": str(args.batch), "lr": str(args.lr)}
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "state.safetensors"
    lease_job = {"model": "vitmatte-small-decoder-training", "task": args.out.name,
                 "transient": True, "resources": {"vram_mib": 4600, "source": "decoder_training_budget"}}
    lease = gpu(lease_job, 1, lambda: None, poll_interval=2) if device.type == "cuda" else nullcontext()

    with lease:
        start = time.monotonic()
        if device.type == "cuda":
            os.environ["ARTPIPE_BROKER_HELD"] = "1"
            torch.cuda.reset_peak_memory_stats(device)
        model = VitMatteForImageMatting.from_pretrained(args.base, local_files_only=True,
                                                        use_safetensors=True).to(device)
        model.backbone.requires_grad_(False).eval()
        model.decoder.train()
        trainable = dict(model.decoder.named_parameters())
        optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.01)
        first = 0
        if state_path.exists():
            with safe_open(state_path, framework="pt", device="cpu") as state:
                metadata = state.metadata()
                if any(metadata[k] != v for k, v in settings.items()):
                    raise ValueError("Checkpoint settings or inputs differ")
                first = int(metadata["step"])
                model.decoder.load_state_dict({k.removeprefix("decoder."): state.get_tensor(k)
                                               for k in state.keys() if k.startswith("decoder.")})
                for name, parameter in trainable.items():
                    prefix = f"adam.{name}."
                    optimizer.state[parameter] = {
                        k.removeprefix(prefix): state.get_tensor(k).to(
                            "cpu" if k.endswith(".step") else device)
                        for k in state.keys() if k.startswith(prefix)
                    }

        def save(step):
            tensors = {f"decoder.{k}": v.detach().cpu().contiguous() for k, v in model.decoder.state_dict().items()}
            for name, parameter in trainable.items():
                for key, value in optimizer.state[parameter].items():
                    tensors[f"adam.{name}.{key}"] = value.detach().cpu().contiguous()
            path = state_path.with_suffix(".tmp")
            save_file(tensors, str(path), metadata={**settings, "step": str(step)})
            os.replace(path, state_path)

        print(json.dumps({"device": str(device), "resume_step": first, "samples": len(samples)}), flush=True)
        step = first
        while step < args.steps and time.monotonic() - start < args.seconds - 30:
            rng = np.random.default_rng(SEED + step)
            batch = torch.from_numpy(samples[rng.integers(len(samples), size=args.batch)].copy()).to(device)
            rgb = batch[..., :3].permute(0, 3, 1, 2).float() / 127.5 - 1
            tri = batch[:, None, ..., 3].float() / 255
            truth = batch[:, None, ..., 4].float() / 255
            # Same four channels as VitMatteImageProcessor. RGB is normalised and trimap is rescaled.
            inputs = torch.cat((rgb, tri), dim=1).contiguous()
            features = model.backbone(inputs).feature_maps[-1]
            alpha = model.decoder(features, inputs)
            weight = torch.where((tri > 0) & (tri < 1), 1.0, 0.03)
            error = F.smooth_l1_loss(alpha, truth, reduction="none", beta=0.08)
            grad_error = (alpha - truth).diff(dim=-1).abs() * weight[..., 1:]
            grad_error_y = (alpha - truth).diff(dim=-2).abs() * weight[..., 1:, :]
            loss = ((error * weight).sum() + 0.3 * (grad_error.sum() + grad_error_y.sum())) / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if step % args.checkpoint_every == 0:
                save(step)
            if step % 10 == 0 or step == first + 1:
                print(json.dumps({"step": step, "loss": float(loss.detach()),
                                  "seconds": round(time.monotonic() - start, 2)}), flush=True)
        if step > first:
            save(step)
        export = args.out / f"step-{step:05d}"
        if not export.exists():
            staging = args.out / f".step-{step:05d}"
            model.save_pretrained(staging, safe_serialization=True)
            proc = VitMatteImageProcessor.from_pretrained(args.base, local_files_only=True)
            proc.save_pretrained(staging)
            os.replace(staging, export)
        peak = round(torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None
        print(json.dumps({"step": step, "export": str(export), "peak_allocated_mib": peak,
                          "seconds": round(time.monotonic() - start, 2)}), flush=True)


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    data = modes.add_parser("prepare")
    data.add_argument("--soft-recipes", type=Path, required=True)
    data.add_argument("--data", type=Path, required=True)
    data.add_argument("--samples", type=int, default=720)
    train = modes.add_parser("fit")
    train.add_argument("--base", type=Path, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    train.add_argument("--threads", type=int, default=4)
    train.add_argument("--batch", type=int, default=4)
    train.add_argument("--steps", type=int, default=480)
    train.add_argument("--seconds", type=int, default=2300, choices=range(40, 2641), metavar="40..2640")
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()
    (fit if args.mode == "fit" else prepare)(args)


if __name__ == "__main__":
    main()
