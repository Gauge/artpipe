"""Offline ACE-Step 1.5 source conditioning, in the separate packages/acestep process.

The pinned server exposes cover conditioning only. Lego needs the actual source
latent, a task-specific instruction and a generation mask, not cover codes.
Use the pinned core's model classes read-only, without loading any custom nodes.
"""
import contextlib
import json
import math
import site
import sys
import time
from pathlib import Path

from acestep import HOP, REPAINT_INSTRUCTION, STEM_INSTRUCTION, model_key
import comfy_server
from model_profiles import relative_file
from paths import runtime_path
from render_lock import render_lock


def instruction(track, text=None):
    if text is not None:
        return text.replace("{track}", track.upper()) if track else text
    if track:
        return STEM_INSTRUCTION.format(track=track.upper())
    return REPAINT_INSTRUCTION


def encode_text(clip, params, track, text_override=None):
    # Replace just the DiT instruction. Keep native metadata and lyric tokenization.
    params = dict(params, generate_audio_codes=False, keyscale=model_key(params["keyscale"]))
    if track and track not in ("vocals", "backing_vocals"):
        params.update(lyrics="[Instrumental]", language="unknown")
    caption = params.pop("tags")
    tokens = clip.tokenize(caption, **params)
    tokenizer = clip.tokenizer
    text = (f"# Instruction\n{instruction(track, text_override)}\n\n# Caption\n{caption}\n\n"
            f"# Metas\n{tokenizer._metas_to_cap(**params)}\n<|endoftext|>\n<|endoftext|>")
    tokens["qwen3_06b"] = tokenizer.qwen3_06b.tokenize_with_weights(text, disable_weights=True)
    return clip.encode_from_tokens(tokens, return_dict=True)


def sample(model, embeddings, source, silence, mask, seed, lego):
    """Flow-matching Euler sampler with fixed context and masked source injection."""
    import torch
    from comfy import model_management

    model_management.load_model_gpu(model)
    dit = model.model.diffusion_model
    device = model.load_device
    dtype = model.model.get_dtype_inference()
    source, silence = source.to(device, dtype), silence.to(device, dtype)
    mask = mask.to(device)
    text, lyrics = (embeddings[k].to(device, dtype) for k in ("cond", "conditioning_lyrics"))
    timbre = silence[:, :750]
    cond, _ = dit.encoder(text_hidden_states=text, lyric_hidden_states=lyrics,
                          refer_audio_acoustic_hidden_states_packed=timbre,
                          refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long))
    src = source if lego else torch.where(mask, silence, source)
    context = torch.cat((src, mask.expand_as(source).to(dtype)), dim=-1)
    steps = 32 if lego else 8
    if lego:
        cond = torch.cat((cond, dit.null_condition_emb.to(cond).expand_as(cond)))
        context = context.expand(2, -1, -1)
    noise = torch.randn(source.shape, generator=torch.Generator().manual_seed(seed)).to(device)
    x = noise
    times = model.model.model_sampling.sigma(torch.linspace(1, 0, steps + 1, device=device))
    for t, nxt in zip(times, times[1:]):
        ts = t.expand(len(cond))
        velocity = dit.decoder(hidden_states=x.to(dtype).expand(len(cond), -1, -1),
                               timestep=ts, timestep_r=ts, attention_mask=None,
                               encoder_hidden_states=cond, encoder_attention_mask=None,
                               context_latents=context).float()
        if lego:
            positive, negative = velocity.chunk(2)
            velocity = negative + 6 * (positive - negative)
        x = x + (nxt - t) * velocity
        if not lego:
            x = torch.where(mask, x, (1 - nxt) * source + nxt * noise)
    return x.movedim(-1, 1)


def weight_paths(weights):
    return {slot: runtime_path(relative_file(slot, name)) for slot, name in weights.items()}


def load_components(weights, lego):
    from comfy import sd, utils
    from comfy.supported_models_base import ClipTarget
    from comfy.text_encoders.ace15 import ACE15Tokenizer, te

    paths = weight_paths(weights)
    split = "checkpoint" not in weights
    path = paths["encoder" if split else "checkpoint"]
    state, metadata = utils.load_torch_file(str(path), return_metadata=True)
    # Edits use the source audio instead of generated semantic codes. Avoid
    # loading the AIO's unused 3.7 GB autoregressive model alongside the DiT.
    if split:
        encoder = {"qwen3_06b.transformer." + k: v for k, v in state.items()}
    else:
        encoder = {k.removeprefix("text_encoders."): v for k, v in state.items()
                   if k.startswith("text_encoders.qwen3_06b.")}
    if not encoder:
        raise ValueError("ACE-Step edits require the Turbo AIO text encoder")
    # The pinned CLIP option hooks use getattr with this name even when
    # generate_audio_codes=False. Point them at the sole loaded encoder.
    target = ClipTarget(ACE15Tokenizer, te(lm_model="qwen3_06b"))
    clip = sd.CLIP(target, parameters=utils.calculate_parameters(encoder),
                   state_dict=encoder, disable_dynamic=True)
    if split:
        model = None
        state, metadata = utils.load_torch_file(str(paths["vae"]), return_metadata=True)
        vae = sd.VAE(sd=state, metadata=metadata)
    else:
        model, _, vae, _ = sd.load_state_dict_guess_config(
            state, output_model=not lego, output_clip=False, metadata=metadata, disable_dynamic=True)
    del state, encoder
    if lego:
        model = sd.load_diffusion_model(str(paths["lego"]), disable_dynamic=True)
    return model, clip, vae


def run(spec, dest, device):
    import numpy as np
    import torch

    torch.set_num_threads(spec["threads"])
    torch.manual_seed(spec["params"]["seed"])
    lego = bool(spec["stems"])
    model, clip, vae = load_components(spec["weights"], lego)
    from comfy.ldm.ace.ace_step15 import get_silence_latent

    started = time.monotonic()
    frames = math.ceil(spec["length"] / HOP)
    audio = torch.zeros(1, frames * HOP, 2)
    data = np.fromfile(dest / "source.f32", "<f4").reshape(-1, 2)
    audio[0, :len(data)] = torch.from_numpy(data)
    source = vae.encode(audio).movedim(1, -1)
    if source.shape[1] != frames:
        raise ValueError("unexpected ACE-Step VAE latent length")
    silence = get_silence_latent(frames, device).movedim(1, -1)
    mask = torch.zeros(1, frames, 1, dtype=torch.bool)
    start, end = spec["span"]
    mask[:, start // HOP:math.ceil(end / HOP)] = True
    for track, seed in (spec["stems"] or {"": spec["params"]["seed"]}).items():
        embeddings = encode_text(clip, spec["params"], track, spec.get("instruction"))
        latent = sample(model, embeddings, source, silence, mask, seed, lego)
        decoded = vae.decode(latent).float().cpu().numpy()[0, :spec["length"]]
        decoded.astype("<f4").tofile(dest / (f"stem_{track}.f32" if track else "edit.f32"))
    return round(time.monotonic() - started, 3)


def main():
    spec = json.load(sys.stdin)
    dest = Path(sys.argv[1])
    core = runtime_path("comfyui")
    # The worker environment owns its dependencies first. Resolve the pinned
    # core and its existing tensor libraries without reinstalling them.
    sys.path.extend([str(core), *site.getsitepackages([str(core / ".venv")])])
    import torch
    from comfy.cli_args import args

    import host_info
    import setup_settings

    raw_cnt = torch.cuda.device_count() if (torch.cuda.is_available() and hasattr(torch.cuda, "device_count")) else (1 if torch.cuda.is_available() else 0)
    cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
    dev_str, ordinal = host_info.resolve_runtime_device(
        spec["device"],
        cuda_count=cuda_cnt,
        configured=setup_settings.configured_gpu_device(),
    )
    with contextlib.ExitStack() as stack:
        if dev_str == "cpu":
            device = "cpu"
            args.cpu = True
        else:
            files = weight_paths(spec["weights"])
            warm = (files["checkpoint"],) if "checkpoint" in files else (files["encoder"], files["vae"], files["lego"])
            stack.enter_context(render_lock(vram_mib=8192, warm_weights=warm))
            def _read_free():
                fb, _ = torch.cuda.mem_get_info() if not ordinal else torch.cuda.mem_get_info(ordinal)
                return int(fb) // 2**20
            free_mib = comfy_server.make_room(_read_free, 8192)
            if free_mib < 8192:
                raise RuntimeError(
                    f"ACE-Step source edits on {dev_str} require 8192 MiB free VRAM ({free_mib} MiB free). "
                    "Options: pass device='cpu' or free GPU memory."
                )
            if ordinal and hasattr(torch.cuda, "set_device"):
                torch.cuda.set_device(ordinal)
            device = "cuda"
        with torch.inference_mode():
            seconds = run(spec, dest, device)
        peak = (
            (torch.cuda.max_memory_allocated() if not ordinal else torch.cuda.max_memory_allocated(ordinal))
            if device == "cuda" else 0
        )
        if device == "cuda":
            import step_measure

            step_measure.peak(step_measure.process_peak(torch, ordinal or 0))
        stats = {"device": dev_str if device == "cuda" else "cpu", "inference_seconds": seconds,
                 "peak_allocated_bytes": peak}
        (dest / "inference.json").write_text(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
