"""SigLIP readings for the generate bench: does the image show the brief's subject, and is it in the brief's style?

Both are learned readings, so they are validated like any other check: the bench plants wrong-subject and wrong-style images and the
harness demotes a reading that misses the catch or false-fail bar (`advisory_unvalidated`).

- `prompt_match`: rank of the brief's subject noun among every noun of that subject kind (tune and held), by SigLIP image-text
  similarity. Passes at rank 0 or 1 (top two of sixteen). Zero-shot; nothing is fitted.
- `text_read` (lettering briefs; `gtext.py`): Florence-2 OCR finds every requested word. Planted: a render of another word.
- `style_match_<style>`: a logistic regression on image embeddings, fitted on the tuning renders only (label = the style the brief asked for),
  scored top-1. Tuning rows read out-of-fold predictions (folds by brief), held-out rows the frozen model. Fitting on renders labelled
  by the prompt means it measures "looks like what this prompt style produces across engines", not an external style truth; the report says so.

Embeddings are cached by file digest under the render store, so a rescoring never re-reads a model.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import gbriefs  # noqa: E402
import paths as art_paths  # noqa: E402

MODEL_DIR = "models/siglip-so400m-patch14-384-9fdffc5"
PROMPT_RANK_MAX = 1
STYLE_RANK_MAX = 2  # top 3 of 20 style groups; a 20-way reading is looser than the 8-way one it replaced
THREADS = 8
_MODEL = {}


def root() -> Path:
    return art_paths.runtime_home / "output/blocks/generate"


def cache_dir() -> Path:
    d = root() / "embeddings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _digest(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:20]


def _model():
    if "m" not in _MODEL:
        import torch
        from transformers import AutoProcessor, SiglipModel
        torch.set_num_threads(THREADS)
        folder = art_paths.runtime_home / MODEL_DIR
        device = "cuda" if torch.cuda.is_available() and not os.environ.get("GEN_EMBED_CPU") else "cpu"
        model = SiglipModel.from_pretrained(str(folder), use_safetensors=True, local_files_only=True).eval()
        if device == "cuda":
            model = model.half()
        _MODEL.update(m=model.to(device), p=AutoProcessor.from_pretrained(str(folder), local_files_only=True), d=device)
    return _MODEL["m"], _MODEL["p"], _MODEL["d"]


def _feat(out):
    return getattr(out, "pooler_output", out)


def array_embeddings(arrays: list, raw: bool = False) -> np.ndarray:
    """SigLIP image embeddings of RGB uint8 arrays (not cached: a plant or a control made in memory); unit length unless `raw`."""
    from PIL import Image
    import torch
    if not arrays:
        return np.zeros((0, 1152), np.float32)
    model, proc, device = _model()
    out = []
    for s in range(0, len(arrays), 16):
        px = proc(images=[Image.fromarray(a) for a in arrays[s:s + 16]], return_tensors="pt")["pixel_values"].to(device)
        if device == "cuda":
            px = px.half()
        with torch.no_grad():
            e = _feat(model.get_image_features(pixel_values=px)).float().cpu().numpy()
        out.append(e if raw else e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9))
    return np.concatenate(out).astype(np.float32)


def image_embeddings(paths: list) -> np.ndarray:
    """Unit-length SigLIP image embeddings, one row per path, cached by file digest."""
    from PIL import Image
    out = [None] * len(paths)
    todo = []
    for i, p in enumerate(paths):
        f = cache_dir() / f"{_digest(p)}.npy"
        if f.is_file():
            out[i] = np.load(f)
        else:
            todo.append((i, p, f))
    if todo:
        import torch
        model, proc, device = _model()
        for s in range(0, len(todo), 16):
            part = todo[s:s + 16]
            ims = [Image.open(p).convert("RGB") for _, p, _ in part]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            if device == "cuda":
                px = px.half()
            with torch.no_grad():
                e = _feat(model.get_image_features(pixel_values=px)).float().cpu().numpy()
            e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
            for (i, _, f), row in zip(part, e):
                np.save(f, row.astype(np.float32))
                out[i] = row.astype(np.float32)
    return np.stack(out) if out else np.zeros((0, 1152), np.float32)


def raw_embeddings(paths: list) -> np.ndarray:
    """Raw (unnormalised) SigLIP image embeddings, the form `tune_metrics.siglip_reference_match` centres; cached by file digest."""
    from PIL import Image
    import torch
    d = root() / "embeddings_raw"
    d.mkdir(parents=True, exist_ok=True)
    out = [None] * len(paths)
    todo = []
    for i, p in enumerate(paths):
        f = d / f"{_digest(p)}.npy"
        if f.is_file():
            out[i] = np.load(f)
        else:
            todo.append((i, p, f))
    if todo:
        model, proc, device = _model()
        for s in range(0, len(todo), 16):
            part = todo[s:s + 16]
            px = proc(images=[Image.open(p).convert("RGB") for _, p, _ in part], return_tensors="pt")["pixel_values"].to(device)
            if device == "cuda":
                px = px.half()
            with torch.no_grad():
                e = _feat(model.get_image_features(pixel_values=px)).float().cpu().numpy()
            for (i, _, f), row in zip(part, e):
                np.save(f, row.astype(np.float32))
                out[i] = row.astype(np.float32)
    return np.stack(out)


def ref_check(cand_raw: np.ndarray, ref_raw: np.ndarray) -> dict:
    """Does the render match the reference it was made from? The existing SigLIP reference match (`tune_metrics`)."""
    import tune_metrics
    m = tune_metrics.siglip_reference_match(cand_raw, ref_raw)
    return {"name": "ref_match", "value": m["cosine"], "op": ">=", "limit": m["limit"], "pass": m["pass"]}


def text_embeddings(texts: list[str]) -> np.ndarray:
    key = hashlib.sha1(json.dumps(texts).encode()).hexdigest()[:20]
    f = cache_dir() / f"text_{key}.npy"
    if f.is_file():
        return np.load(f)
    import torch
    model, proc, device = _model()
    with torch.no_grad():
        t = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(device)
        e = _feat(model.get_text_features(input_ids=t["input_ids"])).float().cpu().numpy()
    e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    np.save(f, e.astype(np.float32))
    return e.astype(np.float32)


def noun_embeddings(subject: str):
    nouns = gbriefs.all_nouns(subject)
    return nouns, text_embeddings([f"an image of {n}" for n in nouns])


def prompt_name(brief: dict) -> str:
    """`prompt_match` decides for most subjects. A role or phrase noun (gardener, two chefs cooking together): zero-shot SigLIP ranks them
    poorly even on clean renders, so that reading is `prompt_match_role` and stays advisory (`suite.ADVISORY`)."""
    if brief["subject"] in gbriefs.NO_PROMPT_MATCH:
        return None
    return "prompt_match_role" if brief["subject"] in gbriefs.ROLE_SUBJECTS else "prompt_match"


def prompt_rank(img_emb: np.ndarray, brief: dict) -> int:
    nouns, t = noun_embeddings(brief["subject"])
    sims = t @ img_emb
    return int((sims > sims[nouns.index(brief["noun"])]).sum())


# ---------------------------------------------------------------- style model

def model_path() -> Path:
    return root() / "style_model.json"


def fit_style(embeddings: np.ndarray, styles: list[str], groups: list[str], folds: int = 4) -> dict:
    """Logistic regression on unit embeddings; out-of-fold probabilities by group (a brief id) for the training rows."""
    from sklearn.linear_model import LogisticRegression
    classes = list(gbriefs.STYLES)
    y = np.array([classes.index(s) for s in styles])
    uniq = sorted(set(groups))
    fold_of = {g: i % folds for i, g in enumerate(sorted(uniq, key=lambda g: hashlib.sha1(g.encode()).hexdigest()))}
    oof = np.zeros((len(y), len(classes)))
    for k in range(folds):
        te = np.array([fold_of[g] == k for g in groups])
        clf = LogisticRegression(C=10.0, max_iter=2000).fit(embeddings[~te], y[~te])
        probs = np.zeros((int(te.sum()), len(classes)))
        probs[:, clf.classes_] = clf.predict_proba(embeddings[te])
        oof[te] = probs
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(embeddings, y)
    return {"classes": classes, "coef": clf.coef_.round(5).tolist(), "intercept": clf.intercept_.round(5).tolist(),
            "n": int(len(y)), "oof_accuracy": round(float((oof.argmax(1) == y).mean()), 4), "oof": oof}


def predict(model: dict, emb: np.ndarray) -> np.ndarray:
    z = np.asarray(model["coef"]) @ emb + np.asarray(model["intercept"])
    z = z - z.max()
    p = np.exp(z)
    return p / p.sum()


def load_model():
    p = model_path()
    return json.loads(p.read_text()) if p.is_file() else None


def style_rank(model: dict, emb: np.ndarray, brief: dict, key: str | None = None) -> int:
    probs = (model.get("oof") or {}).get(key)
    probs = np.asarray(probs) if probs is not None else predict(model, emb)
    want = model["classes"].index(brief["style"])
    return int((probs > probs[want]).sum())


def extra_checks(paths: list, briefs: list[dict], keys: list[str], embs=None, sources=None) -> list[list[dict]]:
    """prompt_match (a noun brief), text_read (a lettering brief) and style_match (when a style model exists) for each image.
    `sources` are the images themselves (paths or arrays) when `paths` holds placeholders."""
    embs = image_embeddings(paths) if embs is None else embs
    model = load_model()
    out = []
    for n, (e, b, k) in enumerate(zip(embs, briefs, keys)):
        c = []
        if prompt_name(b):
            c.append({"name": prompt_name(b), "value": prompt_rank(e, b), "op": "<=", "limit": PROMPT_RANK_MAX})
        if b.get("text"):
            import gtext
            c.append(gtext.check(b, (sources or paths)[n]))
        if model and b["style"] in model["classes"]:
            c.append({"name": f"style_match_{b['style']}", "value": style_rank(model, e, b, k), "op": "<=", "limit": STYLE_RANK_MAX})
        for x in c:
            x["pass"] = x["value"] <= x["limit"]
        out.append(c)
    return out


def r1_tune_briefs() -> list[dict]:
    """Round 1's tuning briefs (tuning data again: their renders train the style model), ids prefixed `r1` so no fold mixes them with round 2's."""
    f = root() / "r1_manifest.json"
    if not f.is_file():
        return []
    return [{**c["brief"], "id": "r1" + c["brief"]["id"]} for c in json.loads(f.read_text())["cases"]
            if c["brief"]["split"] == "tune" and c["brief"]["style"] in gbriefs.STYLES]


def fit_from_store(split: str = "tune") -> dict:
    """Fit the style model on every stored render of the split's briefs (plus round 1's tuning briefs) and write it (oof by render key)."""
    sys.path.insert(0, str(HERE))
    import suite
    store = suite.RenderStore()
    src = store.sources(list(gbriefs.briefs(split)) + (r1_tune_briefs() if split == "tune" else []))
    seen, uniq = set(), []
    for s in src:  # a render two recipes share counts once
        if s["path"] not in seen and not s["brief"].get("ref_of"):
            seen.add(s["path"])
            uniq.append(s)
    src = uniq
    embs = image_embeddings([s["path"] for s in src])
    fit = fit_style(embs, [s["brief"]["style"] for s in src], [s["brief"]["id"] for s in src])
    oof = {s["key"]: fit["oof"][i].round(5).tolist() for i, s in enumerate(src)}
    fit["oof"] = oof
    fit["split"] = split
    model_path().write_text(json.dumps(fit) + "\n")
    return {k: v for k, v in fit.items() if k not in ("coef", "intercept", "oof")}


if __name__ == "__main__":
    print(json.dumps(fit_from_store(sys.argv[1] if len(sys.argv) > 1 else "tune")))
