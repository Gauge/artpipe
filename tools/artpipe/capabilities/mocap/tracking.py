"""Infer image and hip-centred landmarks with the OpenCV Zoo pose landmark network."""
from tempfile import TemporaryDirectory

import capacity
import depth_map
import model_registry
from paths import runtime_path
import vid2sheet


def estimate(step, source, dest):
    import numpy as np
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    from PIL import Image

    weights = model_registry.resolve("mediapipe-pose")["components"][0]
    config = ort.SessionOptions()
    config.intra_op_num_threads = capacity.threads(4)
    session = ort.InferenceSession(str(runtime_path(weights["path"])), sess_options=config,
                                   providers=["CPUExecutionProvider"])
    frames = []
    with TemporaryDirectory(dir=dest) as tmp:
        from pathlib import Path
        paths = vid2sheet._extract(source, Path(tmp), step, step["fps"])
        if len(paths) < 2:
            raise ValueError("Need at least two sampled frames")
        for index, path in enumerate(paths):
            with Image.open(path) as frame:
                w, h = frame.size
                side = max(w, h)
                left, top = (w-side)//2, (h-side)//2
                crop = depth_map.eight_bit(frame).convert("RGB").crop((left, top, left+side, top+side))
                pixels = np.asarray(crop.resize((256, 256)), dtype=np.float32) / 255
            xy, score, _, _, xyz = session.run(None, {"input_1": pixels[None]})
            if (xy.size < 33 * 5 or xy.size % 5 or xyz.size < 33 * 3 or xyz.size % 3 or score.size != 1
                    or not all(np.isfinite(a).all() for a in (xy, score, xyz))):
                raise ValueError(f"Invalid pose landmarks for frame {index}")
            points = xy.reshape(-1, 5)[:33]
            uv = (points[:, :2]*side/256 + [left, top]) / [w, h]
            visibility = 1 / (1 + np.exp(-points[:, 3].clip(-80, 80)))
            world = xyz.reshape(-1, 3)[:33] * [1, -1, -1]
            frames.append(dict(time_s=index/step["fps"], confidence=float(score.item()),
                               uv=uv.tolist(), visibility=visibility.tolist(), xyz=world.tolist()))
    return frames


def legs_unseen(frames):
    """True when the picture ends below the hips. The model then still reports sure legs, folded up beside the body."""
    import numpy as np

    y = np.median([np.array(f["uv"])[:, 1] for f in frames], axis=0)
    shoulders, hips, ankles = (y[[a, a+1]].mean() for a in (11, 23, 27))
    torso = hips - shoulders
    return bool(torso > .2 and hips + 1.2*torso > 1 and ankles < hips - .1*torso)


def interpolate(frames, confidence, smoothing):
    import numpy as np

    valid = [i for i, f in enumerate(frames) if f["confidence"] >= confidence]
    if len(valid) < 2:
        raise ValueError(f"Only {len(valid)} confident poses. Check full-body framing or confidence")
    values = np.array([f["xyz"] for f in frames])
    for i, frame in enumerate(frames):
        frame["interpolated"] = i not in valid
    times = np.arange(len(values))
    result = np.stack([np.interp(times, valid, axis[valid])
                       for axis in values.reshape(len(values), -1).T], axis=1).reshape(values.shape)
    if smoothing:
        # Offline, symmetric exponential kernel. Reflect about the endpoint
        # values so a steady reach has no phase lag, including its last pose.
        radius = min(len(result)-1, int(np.ceil(np.log(1e-4) / np.log(smoothing))))
        weights = smoothing ** np.abs(np.arange(-radius, radius+1))
        padded = np.pad(result, ((radius, radius), (0, 0), (0, 0)), mode="reflect", reflect_type="odd")
        windows = np.lib.stride_tricks.sliding_window_view(padded, len(weights), axis=0)
        result = windows @ (weights / weights.sum())
    return result
