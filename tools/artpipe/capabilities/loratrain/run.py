"""Train one LoRA with ComfyUI's built-in trainer and pin its settings in the file metadata."""
import json
import shutil
import struct
import time
from pathlib import Path

from PIL import Image

import model_profiles
import visual
from paths import runtime_path
from step_cache import sha
from .plan import base_job, single_image_note, train_index

SETTINGS = ("engine", "steps", "rank", "learning_rate", "batch_size", "megapixels", "trigger", "offloading", "seed")


def samples(dataset):
    """(image, caption) pairs of the train split, in index order."""
    config, index = train_index(dataset)
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    pairs = [(index.parent / row["file_name"], row["text"].strip()) for row in rows]
    if not pairs or any(not text for _, text in pairs):
        raise ValueError("every training image needs a caption")
    sizes = []
    for path, _ in pairs:
        with Image.open(path) as image:
            sizes.append(image.size)
    if len(set(sizes)) != 1:
        usual = max(sorted(set(sizes)), key=sizes.count)
        raise ValueError(f"training images differ in size {sorted(set(sizes))}. Crop them to one size in the loraprep step, "
                         f'for example "buckets": [{list(usual)}]')
    return config, pairs


def caption(step, text):
    return f"{step['trigger']} {text}" if step.get("trigger") else text


def graph(step, pairs, prefix):
    g = visual.Graph()
    load = model_profiles.loader(base_job(step), g)
    model, clip, vae = load("denoiser"), load("encoder"), load("vae")
    latents = conds = first = None
    for path, text in pairs:
        image = g.load(path)
        first = first or image
        scaled = g("ImageScaleToTotalPixels", image=image, upscale_method="lanczos",
                   megapixels=step["megapixels"], resolution_steps=16)
        latent = g("VAEEncode", vae=vae, pixels=scaled)
        cond = g("CLIPTextEncode", clip=clip, text=caption(step, text))
        # One conditioning entry per image, in the same order as the latent batch.
        latents = latent if latents is None else g("LatentBatch", samples1=latents, samples2=latent)
        conds = cond if conds is None else g("ConditioningCombine", conditioning_1=conds, conditioning_2=cond)
    train = g("TrainLoraNode", model=model, latents=latents, positive=conds,
              batch_size=step["batch_size"], grad_accumulation_steps=1, steps=step["steps"],
              learning_rate=step["learning_rate"], rank=step["rank"], optimizer="AdamW",
              loss_function="MSE", seed=step["seed"], training_dtype="bf16", lora_dtype="bf16",
              quantized_backward=False, algorithm="LoRA", gradient_checkpointing=True,
              # Depth 1 is the whole denoiser, which saves nothing. Depth 2 checkpoints each block.
              checkpoint_depth=2, offloading=step["offloading"], existing_lora="[None]",
              bucket_mode=False, bypass_mode=True)
    g("SaveLoRA", lora=train, prefix=prefix)
    # The runner collects one saved image per pass. Keep the first sample as the pass record.
    return g.save(first)


def stamp(path, metadata):
    """Rewrite the safetensors header with string metadata. Tensor bytes stay as they are."""
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="np") as weights:
            if not weights.keys():
                raise ValueError("No tensors in the trained LoRA")
    except SafetensorError as error:
        raise ValueError(f"Invalid trained LoRA: {error}") from error
    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    if data.count(b"\x00", 8 + size) == len(data) - 8 - size:
        raise ValueError("The trained LoRA has only zero weights")
    header = json.loads(data[8:8 + size])
    header["__metadata__"] = {**header.get("__metadata__", {}),
                              **{k: v if isinstance(v, str) else json.dumps(v) for k, v in metadata.items()}}
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + data[8 + size:])


def run(step, dest, resolve, render):
    dataset = resolve(step["dataset"])
    config, pairs = samples(dataset)
    prefix = f"artpipe/{dest.parent.name}/{dest.name}/lora"
    started = time.monotonic()
    render(graph(step, pairs, prefix))
    folder = runtime_path(Path("comfyui/output") / Path(prefix).parent)
    saved = sorted(folder.glob("lora_*.safetensors"))
    if len(saved) != 1:
        raise RuntimeError(f"Expected one saved LoRA in {folder}, found {len(saved)}")
    target = dest / "lora.safetensors"
    shutil.move(runtime_path(saved[0]), target)
    record = {
        "base": model_profiles.model_id(base_job(step)), "settings": {k: step.get(k) for k in SETTINGS},
        "dataset": {"path": step["dataset"], "sha256": sha(dataset), "base": config.get("base"),
                    "images": [{"file": p.name, "sha256": sha(p), "caption": caption(step, t)} for p, t in pairs]},
        "trainer": "ComfyUI TrainLoraNode (lora, AdamW, MSE, bf16, gradient checkpointing, bypass)",
    }
    if notes := single_image_note(step, len(pairs)):
        record["warnings"] = notes
    stamp(target, {"artpipe": record})
    record.update(seconds=round(time.monotonic() - started, 1), sha256=sha(target), bytes=target.stat().st_size)
    (dest / "train.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return target


def warnings(step, dest):
    return json.loads((dest / "train.json").read_text(encoding="utf-8")).get("warnings", [])
