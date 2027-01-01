"""CPU 52-ARKit speech-to-blendshape inference using wav2arkit_cpu ONNX (Apache-2.0)."""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from paths import code_root, runtime_home

SAMPLE_RATE = 16000
FPS = 30.0
# wav2arkit_cpu anticipates acoustic speech energy by ~67 ms (2 frames at 30 fps).
ALIGN_SHIFT_FRAMES = 2
QUIET_RMS_THRESHOLD = 0.05   # -26 dBFS
TARGET_ACTIVE_RMS = 0.10     # -20 dBFS
SILENCE_BIAS_CAP = 0.10

ARKIT_52 = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)
ARKIT_INDEX = {name: i for i, name in enumerate(ARKIT_52)}

# Paired/shorthand targets used on Artpipe hm08/charrig heads when L/R ARKit splits are absent.
PAIR_ALIASES: dict[str, tuple[str, ...]] = {
    "blinkLeft": ("eyeBlinkLeft",),
    "blinkRight": ("eyeBlinkRight",),
    "mouthUpperUp": ("mouthUpperUpLeft", "mouthUpperUpRight"),
    "mouthLowerDown": ("mouthLowerDownLeft", "mouthLowerDownRight"),
    "mouthPress": ("mouthPressLeft", "mouthPressRight"),
    "mouthSmile": ("mouthSmileLeft", "mouthSmileRight"),
    "mouthFrown": ("mouthFrownLeft", "mouthFrownRight"),
    "mouthStretch": ("mouthStretchLeft", "mouthStretchRight"),
    "noseSneer": ("noseSneerLeft", "noseSneerRight"),
    "browUp": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "browDown": ("browDownLeft", "browDownRight"),
}


def model_path(rel: str = "wav2arkit/wav2arkit_cpu.onnx") -> Path:
    for root in (runtime_home / "models", code_root / "models"):
        cand = root / rel
        if cand.is_file():
            return cand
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
    return runtime_home / "models" / rel


def load_session(onnx_path: Path | None = None):
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()

    path = onnx_path or model_path()
    if not path.is_file():
        raise FileNotFoundError(f"Missing wav2arkit ONNX model at {path}")
    data_path = path.with_name(path.name + ".data")
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing wav2arkit ONNX external weights at {data_path}")
    opts = ort.SessionOptions()
    raw_t = os.environ.get("OMP_NUM_THREADS", "").strip()
    opts.intra_op_num_threads = max(1, int(raw_t)) if raw_t.isdigit() else 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _normalize_quiet_speech(a16: np.ndarray) -> np.ndarray:
    """Boost very quiet recordings (< -26 dBFS active RMS) toward -20 dBFS without clipping."""
    win = 400  # 25 ms at 16 kHz
    if len(a16) < win:
        return a16
    n_blocks = len(a16) // win
    blocks = a16[: n_blocks * win].reshape(n_blocks, win)
    f_rms = np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)
    peak_rms = float(f_rms.max())
    if peak_rms <= 1e-5:
        return a16
    active = f_rms[f_rms > 0.1 * peak_rms]
    active_rms = float(np.sqrt(np.mean(active * active))) if len(active) else 0.0
    if 1e-5 < active_rms < QUIET_RMS_THRESHOLD:
        peak = float(np.max(np.abs(a16)))
        gain = min(TARGET_ACTIVE_RMS / active_rms, 0.95 / (peak + 1e-9))
        return (a16 * gain).astype(np.float32)
    return a16


def _silence_bias(session) -> np.ndarray:
    """Measure the model's resting output on digital silence so silent frames return to neutral."""
    cached = getattr(session, "_artpipe_silence_bias", None)
    if cached is not None:
        return cached
    zeros = np.zeros((1, SAMPLE_RATE // 2), dtype=np.float32)
    raw = np.clip(session.run(None, {"audio_waveform": zeros})[0][0].astype(np.float64), 0.0, 1.0)
    bias = np.minimum(np.median(raw, axis=0), SILENCE_BIAS_CAP)
    try:
        setattr(session, "_artpipe_silence_bias", bias)
    except AttributeError:
        pass
    return bias


def _silence_gate(a16: np.ndarray, n_frames: int) -> np.ndarray:
    """Smooth [0, 1] activity gate at 30 fps that closes curves cleanly during silent intervals."""
    hop = SAMPLE_RATE / FPS
    e30 = np.array([
        math.sqrt(float(np.mean(a16[int(i * hop) : min(len(a16), int((i + 1) * hop))] ** 2)) + 1e-12)
        for i in range(n_frames)
    ], dtype=np.float64)
    if n_frames >= 3:
        e30 = np.convolve(e30, [0.25, 0.5, 0.25], mode="same")
    thresh = max(0.003, 0.03 * float(np.percentile(e30, 95)))
    gate = np.clip((e30 - 0.5 * thresh) / (1.5 * thresh + 1e-9), 0.0, 1.0)
    if n_frames >= 2:
        # Dilate by 1 frame on each side so attack and release closures stay smooth.
        gate = np.maximum.reduce([gate, np.r_[gate[1:], 0.0], np.r_[0.0, gate[:-1]]])
    return gate


def predict(session, pcm: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Run wav2arkit on PCM16 audio -> (times [T], blendshapes [T, 52]) clipped to [0, 1]."""
    from scipy.signal import resample_poly

    duration = len(pcm) / rate
    if duration < 0.05:
        raise ValueError("wav2arkit requires at least 50 ms of audio")
    mono = pcm.astype(np.float32).mean(axis=1) / 32768.0
    if not np.isfinite(mono).all():
        raise ValueError("Audio contains non-finite samples")
    if rate != SAMPLE_RATE:
        g = math.gcd(SAMPLE_RATE, rate)
        a16 = resample_poly(mono, SAMPLE_RATE // g, rate // g).astype(np.float32)
    else:
        a16 = mono
    if len(a16) < 400:
        a16 = np.pad(a16, (0, 400 - len(a16)))

    a16_in = _normalize_quiet_speech(a16)
    raw = session.run(None, {"audio_waveform": a16_in[None, :]})[0][0]
    if raw.ndim != 2 or raw.shape[1] != len(ARKIT_52):
        raise ValueError(f"Unexpected wav2arkit output shape {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("wav2arkit produced non-finite blendshapes")

    bs = np.clip(raw.astype(np.float64), 0.0, 1.0)
    bs = np.maximum(0.0, bs - _silence_bias(session)[None, :])
    if ALIGN_SHIFT_FRAMES > 0 and len(bs) > ALIGN_SHIFT_FRAMES:
        shifted = np.zeros_like(bs)
        shifted[ALIGN_SHIFT_FRAMES:] = bs[:-ALIGN_SHIFT_FRAMES]
        bs = shifted
    gate = _silence_gate(a16, len(bs))
    bs = bs * gate[:, None]

    n_frames = bs.shape[0]
    times = np.arange(n_frames, dtype=np.float64) / FPS
    keep = times < duration - 1e-5
    if not np.any(keep):
        times = np.array([0.0, duration], dtype=np.float64)
        bs = np.vstack([bs[0], bs[-1]])
    else:
        times = times[keep]
        bs = bs[keep]
        times = np.append(times, duration)
        bs = np.vstack([bs, bs[-1]])
    mask = np.r_[True, np.diff(times.astype("<f4")) > 0]
    return times[mask], bs[mask]


def map_to_targets(
    times: np.ndarray,
    bs: np.ndarray,
    head_targets: set[str],
    expressions: dict[str, list[list[float]]] | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    """Map 52 ARKit curves onto matching morph targets on the head, preserving caller expressions."""
    expr = expressions or {}
    curves: dict[str, np.ndarray] = {}
    for name, col in ARKIT_INDEX.items():
        if name in head_targets and name not in expr:
            curves[name] = bs[:, col]

    for alias, sources in PAIR_ALIASES.items():
        if alias in head_targets and alias not in expr and alias not in curves:
            if not any(s in curves for s in sources):
                curves[alias] = np.mean([bs[:, ARKIT_INDEX[s]] for s in sources], axis=0)

    has_mouth = any(
        n == "jawOpen" or n.startswith("mouth") for n in curves
    )
    if not has_mouth:
        found = ", ".join(sorted(head_targets)[:8]) or "none"
        raise ValueError(
            f"Head has no ARKit mouth blendshapes for wav2arkit (found: {found}); "
            "use a head with ARKit shapes or the default Rhubarb engine."
        )

    notes = []
    if len(curves) < 6:
        notes.append(
            f"Head matched only {len(curves)} ARKit shapes ({', '.join(sorted(curves))}); "
            "full 52-ARKit heads give richer whole-face motion."
        )

    if expr:
        duration = float(times[-1])
        expr_arrays = {}
        for name, points in expr.items():
            if points[-1][0] > duration:
                raise ValueError(f"{name} key outside audio")
            t_e, y_e = zip(*points)
            expr_arrays[name] = (np.asarray(t_e, dtype=np.float64), np.asarray(y_e, dtype=np.float64))
        union = np.array(sorted(set(times.tolist()) | {v for t_e, _ in expr_arrays.values() for v in t_e.tolist()}))
        union = union[np.r_[True, np.diff(union.astype("<f4")) > 0]]
        curves = {n: np.interp(union, times, row) for n, row in curves.items()}
        for name, (t_e, y_e) in expr_arrays.items():
            curves[name] = np.interp(union, t_e, y_e)
        times = union

    return times, curves, notes


def measure_lip_gap(glb_path: Path, t_grid: np.ndarray, clip_name: str = "Face") -> dict:
    """Measure upper-to-lower inner-lip distance (mm) over time on the deformed GLB mesh itself."""
    import glbcheck
    from . import shapes

    head = shapes.Head(glb_path)
    doc, blob = head.doc, head.blob
    starts = np.r_[0, np.cumsum([p["count"] for p in head.parts])]
    by_mesh: dict[int, list[int]] = {}
    for k, part in enumerate(head.parts):
        by_mesh.setdefault(part["mesh"], []).append(k)

    best = None
    for mi, part_ids in by_mesh.items():
        mesh = doc["meshes"][mi]
        tn = mesh.get("extras", {}).get("targetNames", [])
        if not tn:
            continue
        # Find the morph target that produces the largest downward mouth-opening (-Y) shift
        jaw_i = next((i for i, n in enumerate(tn) if n.lower() in ("jawopen", "jaw")), None)
        if jaw_i is None:
            continue
        v_ids = np.concatenate([np.arange(starts[k], starts[k + 1]) for k in part_ids])
        p0 = head.points[v_ids]
        dj = np.zeros_like(p0)
        off = 0
        for k in part_ids:
            part = head.parts[k]
            prim = mesh["primitives"][part["prim"]]
            n = part["count"]
            if jaw_i < len(prim.get("targets", [])) and "POSITION" in prim["targets"][jaw_i]:
                sl = slice(starts[k], starts[k + 1])
                dj[off : off + n] = np.einsum("nij,nj->ni", head.turns[sl], head.values(prim["targets"][jaw_i]["POSITION"]))
            off += n
        min_dy = float(dj[:, 1].min())
        if min_dy >= -1e-4:
            continue
        if best is None or len(p0) > best[0]:
            best = (len(p0), mi, part_ids, tn, p0, dj, jaw_i)
    if best is None:
        raise ValueError("No mouth-opening morph found on exported GLB")

    _, mi, part_ids, tn, P0, DJ, jaw_i = best
    mesh = doc["meshes"][mi]
    min_dy = float(DJ[:, 1].min())
    moving_dn = np.flatnonzero(DJ[:, 1] <= 0.65 * min_dy)
    cx = float(np.median(P0[moving_dn, 0]))
    mouth_w = float(np.percentile(P0[moving_dn, 0], 95) - np.percentile(P0[moving_dn, 0], 5))
    x_tol = max(0.004, 0.12 * mouth_w)
    mid_dn = moving_dn[np.abs(P0[moving_dn, 0] - cx) <= x_tol]
    z_front = float(np.percentile(P0[mid_dn, 2], 70))
    front_dn = mid_dn[P0[mid_dn, 2] >= z_front - 0.005]
    y_lower_rim = float(np.max(P0[front_dn, 1]))
    lower_idx = front_dn[P0[front_dn, 1] >= y_lower_rim - 0.0015]

    static_up = np.flatnonzero(
        (np.abs(P0[:, 0] - cx) <= x_tol)
        & (np.abs(DJ[:, 1]) <= 0.15 * abs(min_dy))
        & (P0[:, 1] >= y_lower_rim - 1e-4)
        & (P0[:, 1] <= y_lower_rim + 0.035)
        & (P0[:, 2] >= float(np.mean(P0[lower_idx, 2])) - 0.010)
    )
    if not len(static_up):
        raise ValueError("Could not locate upper inner lip vertices above lower lip rim")
    y_upper_rim = float(np.min(P0[static_up, 1]))
    upper_idx = static_up[P0[static_up, 1] <= y_upper_rim + 0.0015]

    sel = np.concatenate([upper_idx, lower_idx])
    n_u = len(upper_idx)
    K = len(tn)
    deltas = np.zeros((K, len(sel), 3), dtype=np.float64)
    off = 0
    for k in part_ids:
        part = head.parts[k]
        prim = mesh["primitives"][part["prim"]]
        n = part["count"]
        in_p = (sel >= off) & (sel < off + n)
        if in_p.any():
            loc_ids = sel[in_p] - off
            sl = slice(starts[k], starts[k + 1])
            turns_p = head.turns[sl][loc_ids]
            for ki, tgt in enumerate(prim.get("targets", [])):
                if "POSITION" in tgt:
                    deltas[ki, in_p] = np.einsum("nij,nj->ni", turns_p, head.values(tgt["POSITION"])[loc_ids])
        off += n

    clip = next(c for c in doc["animations"] if c.get("name") == clip_name)
    ch = next(c for c in clip["channels"] if doc["nodes"][c["target"]["node"]].get("mesh") == mi)
    samp = clip["samplers"][ch["sampler"]]
    t_k = glbcheck._read_accessor_array(samp["input"], doc["accessors"], doc["bufferViews"], [blob]).astype(np.float64)
    W_k = glbcheck._read_accessor_array(samp["output"], doc["accessors"], doc["bufferViews"], [blob]).reshape(len(t_k), K).astype(np.float64)
    W = np.column_stack([np.interp(t_grid, t_k, W_k[:, ki]) for ki in range(K)])

    pu0 = P0[upper_idx].mean(axis=0)
    pl0 = P0[lower_idx].mean(axis=0)
    du = deltas[:, :n_u, :].mean(axis=1)
    dl = deltas[:, n_u:, :].mean(axis=1)
    pu_t = pu0[None, :] + W @ du
    pl_t = pl0[None, :] + W @ dl
    rest_dy = float(pu0[1] - pl0[1])
    gap_mm = np.maximum(0.0, (pu_t[:, 1] - pl_t[:, 1]) - rest_dy) * 1000.0
    ref_open_mm = float((du[jaw_i, 1] - dl[jaw_i, 1]) * 1000.0)
    return {
        "gap_mm": gap_mm,
        "rest_gap_mm": round(rest_dy * 1000.0, 3),
        "ref_open_mm": round(ref_open_mm, 3),
        "upper_count": int(len(upper_idx)),
        "lower_count": int(len(lower_idx)),
    }
