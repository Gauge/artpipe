"""Worker that tags gallery images with the local models. Run by `feed_tags.Tagger`, never imported by the server.

    python -I feed_tagger.py --home HOME --db FEED.sqlite3 < jobs.json > results.jsonl

Reads a JSON list of {path, mtime, illustration} on stdin and writes one JSON line per image:
{path, mtime, sha, pixel, data}. `sha` is the file's SHA-256, `pixel` the review log's pixel hash. `data` holds
{tags, chars, caption, objects, model}. A result without `data` means that content was tagged before. An `error` line
with `retry` set is transient (no GPU yet) and is not remembered.

Models: Florence-2 on the GPU, taken through the shared broker at the lowest priority, writes a caption and, for pictures
that are not illustrations, object labels. The WD tagger (ONNX, CPU only in this install) tags illustrations. CPU use stays
inside 6 cores: the process is pinned, nice'd, and each library gets 2-3 threads.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

VOCAB = json.loads((Path(__file__).with_name("feed_vocab.json")).read_text(encoding="utf8"))
ILLUSTRATION = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(w) for w in VOCAB["illustration"]) + r")(?![a-z0-9])")
WD_DIR, FLORENCE_DIR = "models/wd-swinv2-tagger-v3-r8", "models/florence-2-large-r8"
PRIORITY = -2  # below regression batteries (-1) and every ordinary job
NEED_MIB = 3000
CPUS = 6
LONG_SIDE = 1024
TAG_MIN, CHAR_MIN, TAG_MAX = 0.35, 0.85, 40


def emit(row):
    print(json.dumps(row), flush=True)


def limit_cpus():
    try:
        cpus = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(cpus[-CPUS:]))
        os.nice(10)
    except (AttributeError, OSError):
        pass


def load_image(path):
    """(full-size pixel hash, RGB image no larger than LONG_SIDE on its long side)."""
    from PIL import Image
    with Image.open(path) as im:
        im.seek(0)
        im.load()
        rgba = im.convert("RGBA")
    pixel = hashlib.sha256(f"{rgba.size[0]}x{rgba.size[1]}:".encode())
    pixel.update(rgba.tobytes())
    flat = Image.new("RGB", rgba.size, (255, 255, 255))
    flat.paste(rgba, mask=rgba.getchannel("A"))
    if max(flat.size) > LONG_SIDE:
        scale = LONG_SIDE / max(flat.size)
        flat = flat.resize((max(1, round(flat.width * scale)), max(1, round(flat.height * scale))), Image.LANCZOS)
    return pixel.hexdigest(), flat


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wd_session(home):
    import csv
    import numpy as np
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    folder = Path(home) / WD_DIR
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 3, 1
    session = ort.InferenceSession(str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"])
    with open(folder / "selected_tags.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return session, [r["name"].replace("_", " ") for r in rows], np.array([int(r["category"]) for r in rows])


def wd_tags(session, names, cats, image):
    import numpy as np
    from PIL import Image
    side = max(image.size)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    arr = np.asarray(square.resize((448, 448), Image.BICUBIC), np.float32)[..., ::-1][None].copy()
    probs = session.run(None, {session.get_inputs()[0].name: arr})[0][0]
    skip = set(VOCAB["ignore_tags"])
    general = [(names[i], float(probs[i])) for i in range(len(names)) if cats[i] == 0 and probs[i] >= TAG_MIN and names[i] not in skip]
    chars = [(names[i], float(probs[i])) for i in range(len(names)) if cats[i] == 4 and probs[i] >= CHAR_MIN]
    general.sort(key=lambda t: -t[1])
    chars.sort(key=lambda t: -t[1])
    return [n for n, _ in general[:TAG_MAX]], [n for n, _ in chars[:3]]


def make_room(need):
    """Wait until `need` MiB of GPU memory is free, asking the shared ComfyUI to drop cached models once if it is idle."""
    import gc
    import time
    import torch
    import art_config
    deadline, asked = time.monotonic() + 120, False
    while True:
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] // 2**20 >= need:
            return
        if not asked:
            try:
                import urllib.request
                info = art_config.comfy()
                busy = False
                if info["local"]:
                    queue = json.loads(urllib.request.urlopen(info["url"] + "/queue", timeout=5).read().decode())
                    busy = bool(queue.get("queue_running") or queue.get("queue_pending"))
                    if not busy:
                        art_config.free_local_comfy(timeout=15)
                asked = True
            except Exception:
                asked = True
        if time.monotonic() > deadline:
            raise TimeoutError(f"only {torch.cuda.mem_get_info()[0] // 2**20} MiB of GPU memory free, need {need}")
        time.sleep(2)


def florence_cpu(home):
    """Read Florence-2 into RAM. The slow disk read happens before the GPU lease, so it never holds up a render."""
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    folder = str(Path(home) / FLORENCE_DIR)
    model = Florence2ForConditionalGeneration.from_pretrained(folder, dtype=torch.float16).eval()
    return model, AutoProcessor.from_pretrained(folder)


def florence(model, processor):
    import torch
    model.to("cuda")

    def run(task, image):
        inputs = processor(text=task, images=image, return_tensors="pt").to("cuda", torch.float16)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=64, num_beams=2, do_sample=False)
        return processor.post_process_generation(processor.batch_decode(out, skip_special_tokens=False)[0],
                                                 task=task, image_size=image.size)[task]
    return run, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--db", required=True)
    args = ap.parse_args()
    limit_cpus()
    jobs = json.load(sys.stdin)
    known = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True, timeout=30)
    ready = []
    for job in jobs:
        try:
            sha = file_sha(job["path"])
            if known.execute("SELECT 1 FROM tags WHERE sha=?", (sha,)).fetchone():
                pixel, _ = load_image(job["path"])
                emit(dict(path=job["path"], mtime=job["mtime"], sha=sha, pixel=pixel))
                continue
            pixel, image = load_image(job["path"])
            ready.append((job, sha, pixel, image))
        except Exception as exc:
            emit(dict(path=job["path"], mtime=job["mtime"], error=f"{type(exc).__name__}: {exc}"))
    if not ready:
        return
    import torch
    if not torch.cuda.is_available():
        for job, *_ in ready:
            emit(dict(path=job["path"], mtime=job["mtime"], error="no GPU", retry=True))
        return
    from broker_runner import gpu
    try:
        weights = florence_cpu(args.home)
        wd = wd_session(args.home) if any(job.get("illustration") for job, *_ in ready) else None
    except Exception as exc:
        for job, *_ in ready:
            emit(dict(path=job["path"], mtime=job["mtime"], error=f"models: {type(exc).__name__}: {exc}"[:200], retry=True))
        return
    lease = {"model": "feed-tagger", "transient": True, "task": "gallery:feed-tagger",
             "resources": {"vram_mib": NEED_MIB, "estimated": True}}
    run, model, finished = None, weights[0], set()
    rows = []
    try:
        with gpu(lease, PRIORITY, None):
            make_room(NEED_MIB)
            run, model = florence(*weights)
            try:
                for job, sha, pixel, image in ready:
                    finished.add(job["path"])
                    try:
                        caption = str(run("<CAPTION>", image)).strip()
                        illustration = bool(job.get("illustration")) or bool(ILLUSTRATION.search(caption.lower()))
                        labels = [] if illustration else run("<OD>", image).get("labels") or []
                        objects = list(dict.fromkeys(str(x).strip().lower() for x in labels if str(x).strip()))[:20]
                        rows.append((dict(path=job["path"], mtime=job["mtime"], sha=sha, pixel=pixel,
                                          data=dict(tags=[], chars=[], caption=caption, objects=objects,
                                                    model="wd+florence" if illustration else "florence")),
                                     image if illustration else None))
                    except torch.cuda.OutOfMemoryError:
                        rows.append((dict(path=job["path"], mtime=job["mtime"],
                                          error="GPU out of memory", retry=True), None))
                        torch.cuda.empty_cache()
                    except Exception as exc:
                        rows.append((dict(path=job["path"], mtime=job["mtime"],
                                          error=f"{type(exc).__name__}: {exc}"), None))
            finally:
                model.to("cpu")
                del model, run, weights
                torch.cuda.empty_cache()
    except Exception as exc:
        for job, sha, pixel, _ in ready:
            if job["path"] not in finished:
                rows.append((dict(path=job["path"], mtime=job["mtime"],
                                  error=f"lease: {type(exc).__name__}: {exc}"[:200], retry=True), None))
    for row, image in rows:
        if image is not None:
            try:
                wd = wd or wd_session(args.home)
                row["data"]["tags"], row["data"]["chars"] = wd_tags(*wd, image)
            except Exception as exc:
                row = dict(path=row["path"], mtime=row["mtime"], error=f"{type(exc).__name__}: {exc}")
        emit(row)


if __name__ == "__main__":
    main()
