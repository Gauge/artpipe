"""Small offline CPU model plumbing for fast diagnostics."""

import json


def assets(group, *names):
    from hand_check import model_dirs

    for path in model_dirs():
        files = tuple(path / group / name for name in names)
        if all(file.is_file() for file in files):
            return files
    return None


def session(path):
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def pixels(rgb, config):
    import numpy as np
    from PIL import Image

    image = Image.fromarray(rgb)
    size = config["size"]
    resample = Image.Resampling(config.get("resample", 3))
    if "shortest_edge" in size:
        w, h = image.size
        edge = size["shortest_edge"]
        scaled = (max(1, round(w * edge / min(w, h))), max(1, round(h * edge / min(w, h))))
        image = image.resize(scaled, resample)
        if crop := config.get("crop_size"):
            cw, ch = crop["width"], crop["height"]
            x, y = (scaled[0] - cw) // 2, (scaled[1] - ch) // 2
            image = image.crop((x, y, x + cw, y + ch))
    else:
        image = image.resize((size["width"], size["height"]), resample)
    a = np.asarray(image, dtype=np.float32) * config.get("rescale_factor", 1 / 255)
    mean = np.array(config["image_mean"], np.float32)
    std = np.array(config["image_std"], np.float32)
    return np.ascontiguousarray(((a - mean) / std).transpose(2, 0, 1)[None])


def config(path):
    return json.loads(path.read_text(encoding="utf-8"))
