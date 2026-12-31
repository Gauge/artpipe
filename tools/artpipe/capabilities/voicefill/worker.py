"""Isolated Qwen3-TTS 0.6B Base voice-clone synthesis worker for `voicefill`."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys

import capacity
import comfy_server
from paths import runtime_home
import qvoice
from render_lock import render_lock
from step_measure import lease_result, peak, process_peak

REQUIRED_VRAM_MIB = 4096


def synthesize_one(job: dict, folder: Path) -> dict:
    import numpy as np
    import soundfile
    import torch
    from qwen_tts import Qwen3TTSModel

    device = job["device"]
    torch.set_num_threads(capacity.threads(8))
    model_dir = runtime_home / "models/voice/base"
    lease = render_lock(warm_weights=(model_dir, model_dir / "speech_tokenizer"), vram_mib=REQUIRED_VRAM_MIB) if device == "cuda" else nullcontext()
    with lease:
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("voicefill device='cuda' requested, but CUDA is unavailable; pass device='cpu'")
            free_mib = comfy_server.make_room(lambda: qvoice._free_vram_mib(torch, 0), REQUIRED_VRAM_MIB)
            if free_mib < REQUIRED_VRAM_MIB:
                raise RuntimeError(
                    f"voicefill on cuda requires {REQUIRED_VRAM_MIB} MiB free VRAM ({free_mib} MiB free); "
                    "pass device='cpu' or free GPU memory."
                )
        with torch.inference_mode():
            torch.manual_seed(int(job["seed"]))
            model = Qwen3TTSModel.from_pretrained(
                str(model_dir),
                local_files_only=True,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map="cuda:0" if device == "cuda" else "cpu",
                attn_implementation="sdpa",
            )
            wav, sr = soundfile.read(job["path"], dtype="float32", always_2d=True)
            prompt = model.create_voice_clone_prompt(
                ref_audio=(wav.mean(axis=1), sr),
                ref_text=job["transcript"],
            )
            embedding = prompt[0].ref_spk_embedding.float().flatten()
            synth_text = job["replace"].strip()
            if synth_text and synth_text[-1] not in ".!?…,:;。！？":
                synth_text = synth_text + "."
            torch.manual_seed(int(job["seed"]))
            waves, out_rate = model.generate_voice_clone(
                text=synth_text,
                language=job["language"],
                voice_clone_prompt=prompt,
            )
            wave_1d = np.asarray(waves[0], dtype=np.float32).reshape(-1)
            if not np.isfinite(wave_1d).all() or len(wave_1d) < 72:
                raise ValueError("Invalid voice output from Qwen3-TTS Base")
            speech_emb = model.model.extract_speaker_embedding(audio=wave_1d, sr=out_rate).float().flatten()
            similarity = round(float(torch.cosine_similarity(embedding, speech_emb, dim=0).item()), 5)
            if device == "cuda" and lease_result.get() is not None:
                peak(process_peak(torch))

    wave_1d.astype("<f4").tofile(folder / "_worker_wave.f32")
    result = {"sample_rate": int(out_rate), "frames": int(len(wave_1d)), "similarity": similarity}
    (folder / "_worker_result.json").write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    job = json.load(sys.stdin)
    synthesize_one(job, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
