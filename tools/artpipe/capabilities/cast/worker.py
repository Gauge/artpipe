"""One reusable anchor prompt, a single offline ASR pass and per-line comparisons."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

from .plan import CODES
import capacity
from paths import runtime_home
from render_lock import render_lock
from step_measure import lease_result, peak, process_peak


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def phones(text, language):
    if not text.strip():
        return []
    voice = {"zh": "cmn", "en": "en-us"}.get(language, language)
    # eSpeak spells kanji as generic letters. Compare the recognized text instead.
    if language == "ja":
        return [c for c in text if c.isalnum()]
    ipa = subprocess.run(["espeak-ng", "--stdin", "-q", "--ipa=1", "-v", voice],
                         input=text, text=True, check=True, capture_output=True).stdout
    return [sound for word in unicodedata.normalize("NFC", ipa).split()
            for sound in word.split("_") if sound]


def seed_for(seed, line_id):
    return int.from_bytes(hashlib.sha256(f"{seed}/{line_id}".encode()).digest()[:4], "big")


def synthesize(job, folder, rows):
    import numpy as np
    import soundfile
    import torch
    from qwen_tts import Qwen3TTSModel
    from sound import _decode, _export

    device = job["device"]
    torch.set_num_threads(capacity.threads(8))
    model_dir = runtime_home / "models/voice/base"
    # The same model as voicefill, with the same budget.
    lease = render_lock(warm_weights=(model_dir, model_dir / "speech_tokenizer"), vram_mib=4096, starts_short=True) if device == "cuda" else nullcontext()
    with lease, torch.inference_mode():
        torch.manual_seed(job["seed"])
        model = Qwen3TTSModel.from_pretrained(
            str(model_dir), local_files_only=True,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="cuda:0" if device == "cuda" else "cpu", attn_implementation="sdpa")
        wav, sr = soundfile.read(job["path"], dtype="float32", always_2d=True)
        prompt = model.create_voice_clone_prompt(ref_audio=(wav.mean(axis=1), sr), ref_text=job["transcript"])
        embedding = prompt[0].ref_spk_embedding.float().flatten()
        (folder / "lines").mkdir()
        for row in rows:
            torch.manual_seed(row["seed"])
            waves, rate = model.generate_voice_clone(text=row["text"], language=row["language"],
                                                     voice_clone_prompt=prompt)
            wave = np.asarray(waves[0], dtype=np.float32).reshape(-1)
            if not np.isfinite(wave).all() or len(wave) < 72:
                raise ValueError(f"Invalid voice output for {row['id']}")
            speech = model.model.extract_speaker_embedding(audio=wave, sr=rate).float().flatten()
            row["similarity"] = round(torch.cosine_similarity(embedding, speech, dim=0).item(), 5)
            samples = _decode(["-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", "pipe:0"],
                              1, wave.astype("<f4").tobytes())
            take = _export(samples, {"kind": "take"}, folder, len(samples), 0)
            take.rename(folder / row["file"])
            (folder / "audio.json").unlink()
        if device == "cuda" and lease_result.get() is not None:
            peak(process_peak(torch))


def compare(model, row, path):
    import numpy as np
    from sound import _decode
    from scipy.signal import resample_poly

    lang = CODES[row["language"]]
    pcm = _decode(["-i", str(path)], 1)[:, 0]
    if len(pcm) < 72:
        raise ValueError("Speech is too short to compare")
    samples = resample_poly(pcm, 1, 3)
    segments, _ = model.transcribe(samples, language=lang, beam_size=3, vad_filter=False)
    heard = "".join(s.text for s in segments).strip()
    expected, observed = [phones(t, lang) for t in (row["text"], heard)]
    if not expected:
        raise ValueError("No pronunciation units in " + row["text"])
    duration = len(pcm) / 48000
    power = float(np.mean(pcm ** 2))
    if power <= 0:
        raise ValueError("Silent speech")
    # Normalized autocorrelation over voiced 40 ms frames, 70–400 Hz.
    pitches = []
    for i in range(0, len(samples) - 639, 320):
        frame = samples[i:i + 640]
        frame = frame - frame.mean()
        if np.mean(frame ** 2) < power * 0.1:
            continue
        corr = np.correlate(frame, frame, "full")[639:]
        peak = 40 + int(corr[40:229].argmax())
        if corr[peak] > 0.4 * corr[0]:
            pitches.append(16000 / peak)
    row.update(heard=heard, units="characters" if lang == "ja" else "IPA",
               expected=expected, observed=observed, phone_error=round(distance(expected, observed) / len(expected), 4),
               seconds=round(duration, 3), rms_dbfs=round(float(10 * np.log10(power)), 2),
               units_per_second=round(len(expected) / duration, 2),
               pitch_hz=round(float(np.median(pitches)), 2) if pitches else None)


def main(job, folder):
    from faster_whisper import WhisperModel

    anchor = dict(source=job["anchor"], sha256=job["digest"], language=job["language"], text=job["transcript"])
    rows = [dict(line, language=line.get("language", job["language"]),
                 file=f"lines/{line['id']}.wav", seed=seed_for(job["seed"], line["id"])) for line in job["lines"]]
    synthesize(job, folder, rows)
    model = WhisperModel(str(runtime_home / "models/audioqa/faster-whisper-large-v3-turbo"),
                         device="cpu", compute_type="int8", cpu_threads=capacity.threads(8), local_files_only=True)
    compare(model, anchor, job["path"])
    for row in rows:
        compare(model, row, folder / row["file"])
        row["delta"] = {key: round(row[key] - anchor[key], 4)
                        for key in ("rms_dbfs", "units_per_second", "pitch_hz", "phone_error")
                        if row[key] is not None and anchor[key] is not None and
                        (key not in ("units_per_second", "phone_error") or anchor["units"] == row["units"])}
    report = {"speaker": job["speaker"], "anchor": anchor, "lines": rows}
    (folder / "cast.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                      encoding="utf-8")


if __name__ == "__main__":
    main(json.load(sys.stdin), Path(sys.argv[1]))
