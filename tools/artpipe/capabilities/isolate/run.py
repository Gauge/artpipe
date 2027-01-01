"""CPU speech enhancement or four-part music separation."""
import json
import os
from pathlib import Path
import wave

import numpy as np

from paths import runtime_home
from wavcheck import read_wav16
from .plan import MUSIC, engine


def _model_path(rel):
    primary = runtime_home / "models" / rel
    if primary.is_file():
        return primary
    for entry in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep):
        if entry:
            cand = Path(entry) / rel
            if cand.is_file():
                return cand
    dev = os.environ.get("ARTPIPE_DEV_ROOT")
    if dev:
        for sub in ("models", "runtime/weights/models"):
            cand = Path(dev) / sub / rel
            if cand.is_file():
                return cand
    return primary


def files(step, *names):
    """The model files a step reads. Without one of them it stops before any work and names the install command."""
    paths = [_model_path(name) for name in names]
    if gone := [name for name, path in zip(names, paths) if not path.is_file()]:
        import ways
        ways.stop(step, f"models/{gone[0]} is not installed", ways.to_install(step))
    return paths


def enhance(session, samples, rate):
    from scipy import signal

    # GTCRN takes unscaled real/imaginary FFT pairs, with fresh state per channel.
    x = signal.resample_poly(samples, 16000, rate)
    window = np.sqrt(signal.windows.hann(512, sym=False))
    padded = np.pad(x, (256, 512))
    result = np.zeros_like(padded)
    state = {i.name: np.zeros(i.shape, np.float32) for i in session.get_inputs()[1:]}
    for start in range(0, len(x) + 256, 256):
        block = slice(start, start + 512)
        spec = np.fft.rfft(padded[block] * window)
        frame = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)
        out, *caches = session.run(None, {"mix": frame[None, :, None, :], **state})
        state = dict(zip(state, caches, strict=True))
        bins = out[0, :, 0]
        result[block] += window * np.fft.irfft(bins[:, 0] + 1j * bins[:, 1])
    return signal.resample_poly(result[256:256 + len(x)], rate, 16000)[:len(samples)]


def separate(mix, voice):
    from scipy import ndimage, signal

    if voice.shape != mix.shape:
        raise ValueError("Voice separation shape differs from the mix")
    residual = mix - voice
    # Link the soft masks across channels to preserve stereo position.
    _, _, z = signal.stft(np.pad(residual.T, ((0, 0), (0, 1024))), nperseg=1024)
    magnitude = np.linalg.norm(z, axis=0)
    sustained = ndimage.median_filter(magnitude, (1, 17)) ** 2
    transient = ndimage.median_filter(magnitude, (17, 1)) ** 2
    mask = sustained / (sustained + transient + 1e-20)
    harmonic = signal.istft(z * mask, nperseg=1024)[1].T[:len(mix)]
    return {"voice": voice, "harmonic": harmonic, "percussive": residual - harmonic}


def sdr(clean, estimate):
    if not np.any(clean):
        raise ValueError("Need a non-silent clean voice reference")
    return float(20 * np.log10(np.linalg.norm(clean) / max(np.linalg.norm(clean - estimate), 1e-12)))


def music(session, mix, rate, window=343980):
    """Run the embedded STFT model in 7.8 s windows with 25% overlap."""
    from scipy.signal import resample_poly

    x = resample_poly(mix.astype(np.float32), 44100, rate, axis=0).T
    if len(x) == 1:
        x = np.repeat(x, 2, axis=0)
    center, scale = x.mean(), max(float(x.std()), 1e-8)
    x = (x - center) / scale
    length = x.shape[1]
    out = np.zeros((len(MUSIC), 2, length), np.float32)
    weights = np.zeros(length, np.float32)
    ramp = np.arange(1, window + 1, dtype=np.float32)
    ramp = np.minimum(ramp, ramp[::-1])
    for start in range(0, length, window * 3 // 4):
        stop = min(length, start + window)
        pad = window - (stop - start)
        left = pad // 2
        chunk = np.pad(x[:, start:stop], ((0, 0), (left, pad - left)))
        y, = session.run(["sources"], {"mix": chunk[None]})
        if y.shape != (1, len(MUSIC), 2, window):
            raise ValueError(f"Unexpected separation window shape {y.shape}")
        keep = slice(left, left + stop - start)
        # Start the crossfade at the first real sample even in a padded final window.
        weight = ramp[:stop - start]
        out[:, :, start:stop] += y[0, :, :, keep] * weight
        weights[start:stop] += weight
        if stop == length:
            break
    if not out.any() and x.any():
        raise ValueError("Music separation returned only silence for a non-silent mix")
    out = out / weights * scale + center / len(MUSIC)
    if mix.shape[1] == 1:
        out = out.mean(axis=1, keepdims=True)
    return {name: resample_poly(y.T, rate, 44100, axis=0)[:len(mix)]
            for name, y in zip(MUSIC, out, strict=True)}


def rms(y):
    return float(np.sqrt(np.mean(y*y)))


def lag(clean, estimate):
    from scipy import signal
    corr = sum(signal.correlate(a, b, method="fft") for a, b in zip(estimate.T, clean.T))
    return int(np.argmax(abs(corr))) + 1 - len(estimate) if np.any(corr) else None


def compare(clean, decoded, mix):
    """Fit known parts jointly at zero lag. Do not alter the estimates."""
    basis = np.column_stack([clean[k].ravel() for k in MUSIC])
    active = sum(bool(np.any(x)) for x in clean.values())
    rows = {}
    for i, name in enumerate(MUSIC):
        ref, y = clean[name], decoded[name]
        gains, _, rank, _ = np.linalg.lstsq(basis, y.ravel(), rcond=None)
        unexplained = y.ravel() - basis @ gains
        gains[i] = 0
        interference = rms(basis @ gains)
        level = rms(ref)
        rows[name] = dict(reference_rms=level, artifact_rms=rms(unexplained),
                          bleed_rms=interference if rank == active else None,
                          bleed_db=float(20*np.log10(interference/level))
                          if rank == active and interference and level else None,
                          input_sdr_db=sdr(ref, mix) if level else None,
                          sdr_db=sdr(ref, y) if level else None,
                          lag_samples=lag(ref, y) if level else None)
    return dict(reference_sum_error_rms=rms(sum(clean.values()) - mix), stems=rows,
                sdr_db=min((row["sdr_db"] for row in rows.values() if row["sdr_db"] is not None),
                           default=None))


def export(dest, stems, rate, mix, clean=None, engine=None):
    if any(y.shape != mix.shape for y in stems.values()):
        raise ValueError("Separated stem shape differs from the mix")
    peak = max(np.max(np.abs(y)) for y in stems.values())
    gain = float(32766 / max(32766, peak * 32768))
    decoded = {}
    for name, y in stems.items():
        if not np.isfinite(y).all():
            raise ValueError("Non-finite separation")
        pcm = np.rint(y * (32768 * gain)).astype("<i2")
        with wave.open(str(dest / (name + ".wav")), "wb") as f:
            f.setparams((pcm.shape[1], 2, rate, len(pcm), "NONE", ""))
            f.writeframes(pcm.tobytes())
        decoded[name] = pcm / (32768 * gain)
    residual = sum(decoded.values()) - mix
    report = {"sample_rate": rate, "frames": len(mix), "channels": mix.shape[1], "gain": gain,
              "reconstruction_peak_error": float(np.abs(residual).max()),
              "sum_residual_rms": rms(residual),
              "mode": "music" if "drums" in decoded else "speech", "engine": engine,
              "rms": {k: rms(y) for k, y in decoded.items()},
              "cosine": {}}
    for a, y in decoded.items():
        for b, z in decoded.items():
            if a < b:
                norm = np.linalg.norm(y) * np.linalg.norm(z)
                report["cosine"][a + "_" + b] = float(np.sum(y*z)/norm) if norm else None
    if isinstance(clean, dict):
        report.update(compare(clean, decoded, mix))
    elif clean is not None:
        y = decoded["voice"]
        report.update(input_sdr_db=sdr(clean, mix), sdr_db=sdr(clean, y), lag_samples=lag(clean, y))
    (dest / "isolation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return dest / "voice.wav"


def cpu_session(path, threads):
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def threads(default):
    raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    return max(1, int(raw)) if raw.isdigit() else default


def denoiser(step):
    """One channel and its rate in, the 48 kHz model's speech out, at the same clock."""
    from . import deepfilternet3

    model, auxiliary = files(step, "deepfilternet3/deepfilter.onnx", "deepfilternet3/deepfilter-auxiliary.bin")
    session, parts = cpu_session(model, threads(1)), deepfilternet3.load_auxiliary(auxiliary)
    return lambda x, rate, **limit: deepfilternet3.enhance_channel(session, x, rate, *parts, **limit)


def run(step, dest, resolve, render):
    pcm, rate = read_wav16(resolve(step["input"]))
    mix = pcm / 32768

    def reference(path):
        ref, hz = read_wav16(resolve(path))
        if rate != hz or pcm.shape != ref.shape:
            raise ValueError("Reference must match mix rate, channels and length")
        return ref / 32768

    step = {"kind": "isolate", **step}
    name = engine(step)
    if step.get("mode") == "music":
        refs = None
        if "references" in step:
            refs = {k: reference(p) for k, p in zip(MUSIC, step["references"], strict=True)}
        if name == "bsroformer":
            weights, config = files(step, "mini_bs_roformer/model.safetensors", "mini_bs_roformer/config.json")
            import torch
            from . import bsroformer

            torch.set_num_threads(threads(4))
            stems = bsroformer.separate_music(bsroformer.load_model(weights, config), mix, rate)
        else:
            stems = music(cpu_session(*files(step, "demucs/htdemucs.onnx"), threads(4)), mix, rate)
        return export(dest, stems, rate, mix, refs, name)
    clean = reference(step["reference"]) if "reference" in step else None
    if name == "deepfilternet3":
        speech = denoiser(step)
    else:
        session = cpu_session(*files(step, "gtcrn/gtcrn_simple.onnx"), 1)

        def speech(x, rate):
            return enhance(session, x, rate)
    voice = np.stack([speech(x, rate) for x in mix.T], axis=1)
    return export(dest, separate(mix, voice), rate, mix, clean, name)


def measure(step, path):
    return json.loads((path.parent / "isolation.json").read_text())
