"""Does the subject of a film stay what it was in the first frame?

Wan now and then lets a subject collapse: a frog turns into a red ball half way through its jump. Every other frame or so is
compared with the first one by its DINOv3 embedding, on the processor. A somersault recovers, a collapse does not, so only a
film that stays unlike its first frame up to the end is suspect. Its subject is then cut out, because one that left a picture
whose background is still the same is no collapse either."""
import json
import math
import os
from pathlib import Path
import sys
import tempfile

LIMIT = .6      # cosine to the first frame
LOOKS = 16      # frames compared at most, besides the first
EDGE = .05      # share of a picture side the subject covers more than in the first frame when it is on its way out
SECONDS = 15    # one check on the processor: 10 to 12 s measured with 33 frames, 4 threads
CUTTERS = ("birefnet", "feynobg")     # on the processor, two pictures: 30 s and 2.2 GiB, 90 s and 4.2 GiB


def picks(count):
    """The frames to compare: the first, then evenly spread ones up to the last."""
    step = max(1, math.ceil((count - 1) / LOOKS))
    return sorted({*range(0, count, step), count - 1})


def suspects(likeness):
    """The compared frames from which on the film stays unlike its first frame, up to the end. One frame alone may be a blur."""
    start = len(likeness)
    while start > 1 and likeness[start - 1] < LIMIT:
        start -= 1
    return list(range(start, len(likeness))) if len(likeness) - start > 1 else []


def verdict(frames, likeness, gone=False):
    """`gone`: the subject is out of the picture, or on its way out, where the film stops looking like its first frame."""
    low = suspects(likeness)
    return {"checked": True, "ok": gone or not low, "likeness": round(min(likeness[1:]), 3),
            **({"frame": frames[low[0]]} if low else {}), **({"left_picture": True} if low and gone else {})}


def out_of_picture(first, later):
    """Compare two alpha masks: is the subject gone, or does less of it show because it runs over a side of the picture?

    A mask that reaches a side and grows is a picture falling apart, not a subject on its way out."""
    def edge(mask):
        seen = mask > 127
        return max(seen[:, :3].any(1).mean(), seen[:, -3:].any(1).mean(), seen[:3].any(0).mean(), seen[-3:].any(0).mean())

    left = (later > 127).mean() / max((first > 127).mean(), 1e-6)
    return bool(left < .1 or (left < 1 and edge(later) > edge(first) + EDGE))


def without_subject(views, masks):
    """Both views with grey wherever either of them shows the subject, so that only the background is compared."""
    import numpy as np
    from PIL import Image, ImageFilter

    size = views[0].shape[1::-1]
    both = np.maximum(*(np.asarray(Image.fromarray(mask).resize(size).filter(ImageFilter.MaxFilter(9))) for mask in masks)) > 64
    return [np.where(both[..., None], np.uint8([128, 128, 128, 255]), view) for view in views]


def look(folder):
    """Compare the PNG frames in `folder`. The film stays usable when the check cannot run, and the result says why."""
    import dircheck
    import segment
    import worker_run

    paths = sorted(Path(folder).glob("*.png"))
    weights = dircheck.find_dinov3_weights()
    if weights is None:
        return {"checked": False, "ok": True, "why": "the DINOv3 weights are not installed (./art install --component dinov3.vit-l)"}
    frames = picks(len(paths))
    try:
        with tempfile.TemporaryDirectory(dir=Path(folder).parent, prefix="subject-") as tmp:
            request, response = Path(tmp) / "request.json", Path(tmp) / "response.json"
            request.write_text(json.dumps({"files": [str(paths[i]) for i in frames], "weights": str(weights),
                                           "cutter": _cutter()}), encoding="utf-8")
            entry = ("import sys; sys.path.insert(0, sys.argv[1]); from film_subject import _worker; _worker(*sys.argv[2:])")
            worker_run.run([str(segment.ml_python()), "-I", "-B", "-c", entry, str(Path(__file__).resolve().parent),
                            str(request), str(response)], os.environ, "film subject")
            answer = json.loads(response.read_text(encoding="utf-8"))
    except (RuntimeError, OSError, ValueError) as error:
        return {"checked": False, "ok": True, "why": str(error)[:200]}
    return verdict(frames, **answer)


def _cutter():
    """(engine, weights) of an installed engine that finds the subject, or None. Without one a leaving subject counts as lost."""
    import cutout

    for engine in CUTTERS:
        try:
            return engine, str(cutout.find_weights(engine))
        except FileNotFoundError:
            continue
    return None


def _worker(request, response):
    import numpy as np
    from PIL import Image
    import torch

    import capacity
    import dircheck

    torch.set_num_threads(capacity.threads(4))
    data = json.loads(Path(request).read_text(encoding="utf-8"))
    views = []
    for file in data["files"]:
        with Image.open(file) as image:
            views.append(np.asarray(image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC).convert("RGBA")))
    found, _ = dircheck._compute_dinov3_embeddings(views, Path(data["weights"]), device_pref="cpu")
    found = np.asarray(found, dtype=np.float64)
    likeness = [float(row @ found[0]) for row in found]
    low, gone = suspects(likeness), False
    if low and data["cutter"]:
        import cutout

        engine, weights = data["cutter"]
        masks = [Path(request).with_name(f"mask-{i}.png") for i in range(2)]
        cutout._run_neural_worker_inproc({
            "engine": engine, "weights": weights, "device": "cpu", "priority": 0, "resolution": 512, "use_broker": False,
            "items": [{"input": data["files"][i], "out_mask": str(mask)} for i, mask in zip((0, low[0]), masks)]})
        masks = [np.asarray(Image.open(mask).convert("L")) for mask in masks]
        if out_of_picture(*masks):
            pair = without_subject([views[0], views[low[0]]], masks)
            scene, _ = dircheck._compute_dinov3_embeddings(pair, Path(data["weights"]), device_pref="cpu")
            gone = float(np.dot(*np.asarray(scene, dtype=np.float64))) >= LIMIT
    Path(response).write_text(json.dumps({"likeness": likeness, "gone": gone}), encoding="utf-8")


def warnings(dest):
    """What happened to the subject, in words, for the result of the step."""
    file = Path(dest) / "subject.json"
    if not file.is_file():
        return []
    report = json.loads(file.read_text(encoding="utf-8"))
    takes = report["takes"]
    kept = next(take for take in takes if take["seed"] == report["seed"])
    if not kept["checked"]:
        return [f"Not checked whether the subject holds together: {kept['why']}."]
    if not kept["ok"]:
        return [f"The subject falls apart from about frame {kept['frame']} in each of {len(takes)} takes. This is the best one, "
                f"seed {kept['seed']}. Try another seed, a fuller scene in the picture or engine a14b."
                if len(takes) > 1 else
                f"The subject falls apart from about frame {kept['frame']} with seed {kept['seed']}. Try another seed."]
    if len(takes) > 1:
        return [f"The subject fell apart from about frame {takes[0]['frame']} with seed {takes[0]['seed']}, so the film was drawn "
                f"again. This take, seed {kept['seed']}, holds."]
    return []
