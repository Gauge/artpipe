"""Text reading for the generate bench: does a lettering brief show the words it asked for?

`text_read` is a learned reading (Florence-2 OCR, installed locally, MIT), so it is validated like the SigLIP readings: the bench
plants a render of another word for the same brief and the harness demotes the reading if it misses the catch or false-fail bar. The
value is the number of requested words the OCR did not find (0 = every word found); a word counts as found when an OCR token is the
same after lower-casing and dropping punctuation, or one edit away for words of five letters or more. Reads are cached by file digest.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools/artpipe"))
import paths as art_paths  # noqa: E402

MODEL_DIR = "models/florence-2-large-ft"
_MODEL: dict = {}


def cache_dir() -> Path:
    d = art_paths.runtime_home / "output/blocks/generate/ocr"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _model():
    if "m" not in _MODEL:
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        device = "cuda" if torch.cuda.is_available() and not os.environ.get("GEN_EMBED_CPU") else "cpu"
        folder = art_paths.runtime_home / MODEL_DIR
        model = Florence2ForConditionalGeneration.from_pretrained(str(folder), dtype=torch.float16 if device == "cuda" else torch.float32)
        _MODEL.update(m=model.to(device).eval(), p=AutoProcessor.from_pretrained(str(folder)), d=device)
    return _MODEL["m"], _MODEL["p"], _MODEL["d"]


def _digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:20]


def read_image(im) -> str:
    """OCR text of a PIL image (uncached)."""
    import torch
    model, proc, device = _model()
    task = "<OCR>"
    inp = proc(text=task, images=im.convert("RGB"), return_tensors="pt").to(device, model.dtype)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=64, num_beams=3, do_sample=False)
    return proc.post_process_generation(proc.batch_decode(out, skip_special_tokens=False)[0], task=task, image_size=im.size)[task]


def read(source) -> str:
    """OCR text of an image path or an RGB array, cached by the digest of its pixels."""
    from PIL import Image
    if isinstance(source, str):
        data = Path(source).read_bytes()
        key = _digest(data)
        im = None
    else:
        im = Image.fromarray(source)
        key = _digest(im.tobytes() + str(im.size).encode())
    f = cache_dir() / f"{key}.json"
    if f.is_file():
        return json.loads(f.read_text())["text"]
    text = read_image(im if im is not None else Image.open(source))
    f.write_text(json.dumps({"text": text}) + "\n")
    return text


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _within_one(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def missing_words(want: str, got: str) -> int:
    """How many of the requested words the OCR text did not show."""
    tokens = [t for t in (_norm(x) for x in got.split()) if t]
    glued = _norm(got)
    miss = 0
    for w in (x for x in (_norm(y) for y in want.split()) if x):
        near = (lambda t: _within_one(w, t)) if len(w) >= 5 else (lambda t: t == w)
        if not (any(near(t) for t in tokens) or (len(w) >= 3 and w in glued)):
            miss += 1
    return miss


def check(brief: dict, source) -> dict:
    n = missing_words(brief["text"], read(source))
    return {"name": "text_read", "value": n, "op": "<=", "limit": 0, "pass": n <= 0}
