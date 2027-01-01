"""SigLIP embeddings and spherical k-means for the gap corpus (CPU or GPU; no downloads, local safetensors only).

    python gap_embed.py embed  [--root DIR] [--threads N] [--gpu]     # corpus.jsonl -> embeddings/siglip.npy + ids
    python gap_embed.py cluster [--root DIR] [-k 48]                  # embeddings -> clusters.json
Also importable: `embed_images(paths)`, `embed_texts(texts)`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import paths

DEFAULT_ROOT = str(paths.runtime_home / "data/artpipe/civitai/gap_corpus")
MODEL_DIR = os.environ.get("GAP_SIGLIP") or str(paths.runtime_home / "models/siglip-so400m-patch14-384-9fdffc5")
_M: dict = {}


def _model(gpu: bool = False, threads: int = 8):
    if "m" not in _M:
        import torch
        from transformers import AutoProcessor, SiglipModel
        torch.set_num_threads(threads)
        dev = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        m = SiglipModel.from_pretrained(MODEL_DIR, use_safetensors=True, local_files_only=True).eval()
        if dev == "cuda":
            m = m.half()
        _M.update(m=m.to(dev), p=AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True), d=dev)
    return _M["m"], _M["p"], _M["d"]


def _feat(out):
    return getattr(out, "pooler_output", out)


def embed_images(paths: list[Path], gpu: bool = False, threads: int = 8, batch: int = 16) -> np.ndarray:
    import torch
    from PIL import Image
    m, p, dev = _model(gpu, threads)
    out = []
    for i in range(0, len(paths), batch):
        ims = []
        for path in paths[i:i + batch]:
            try:
                im = Image.open(path)
                im.seek(0)
                ims.append(im.convert("RGB"))
            except Exception:
                ims.append(Image.new("RGB", (384, 384), (128, 128, 128)))
        inp = p(images=ims, return_tensors="pt")
        pix = inp["pixel_values"].to(dev)
        if dev == "cuda":
            pix = pix.half()
        for attempt in range(40):  # the GPU is shared with other jobs: wait for room instead of failing
            try:
                with torch.no_grad():
                    f = _feat(m.get_image_features(pixel_values=pix)).float()
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                import time
                time.sleep(15)
        else:
            raise RuntimeError("GPU stayed full")
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        if (i // batch) % 10 == 0:
            print(f"embed {i + len(ims)}/{len(paths)}", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 1152), np.float32)


def embed_texts(texts: list[str], gpu: bool = False, threads: int = 8) -> np.ndarray:
    import torch
    m, p, dev = _model(gpu, threads)
    out = []
    for i in range(0, len(texts), 64):
        inp = p(text=texts[i:i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.no_grad():
            f = _feat(m.get_text_features(input_ids=inp["input_ids"].to(dev))).float()
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(out)


def kmeans(x: np.ndarray, k: int, iters: int = 60, seed: int = 0, restarts: int = 6,
           init: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Spherical k-means (cosine) with k-means++ seeding (or the given unit centroids as the one start); returns labels and centroids."""
    best = (-1.0, None, None)
    if init is not None:
        restarts = 1
    for r in range(restarts):
        rng = np.random.default_rng(seed + r)
        if init is not None:
            c = np.array(init, dtype=np.float32)
        else:
            c = [x[rng.integers(len(x))]]
            for _ in range(k - 1):
                d = 1 - np.max(x @ np.array(c).T, axis=1)
                d = np.clip(d, 1e-9, None) ** 2
                c.append(x[rng.choice(len(x), p=d / d.sum())])
            c = np.array(c)
        for _ in range(iters):
            lab = np.argmax(x @ c.T, axis=1)
            new = np.zeros_like(c)
            for j in range(k):
                mem = x[lab == j]
                new[j] = mem.mean(0) if len(mem) else x[rng.integers(len(x))]
            new /= np.linalg.norm(new, axis=1, keepdims=True)
            if np.allclose(new, c, atol=1e-6):
                c = new
                break
            c = new
        lab = np.argmax(x @ c.T, axis=1)
        score = float(np.mean(np.max(x @ c.T, axis=1)))
        if score > best[0]:
            best = (score, lab, c)
    return best[1], best[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "cluster", "embed-list", "bench"])
    ap.add_argument("--list", help="embed-list: text file of image paths, one per line")
    ap.add_argument("--out", help="embed-list: output .npy")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("-k", type=int, default=48)
    a = ap.parse_args()
    from owned_paths import check_tree
    root = Path(a.root)
    if a.cmd == "bench":
        # Our own images, for the coverage comparison: bench renders, validation sets, Civitai-derived tuning references.
        c = paths.runtime_home
        exts = (".png", ".jpg", ".jpeg", ".webp")

        def walk(d: Path) -> list[str]:
            return sorted(str(Path(r) / f) for r, _, fs in os.walk(d) for f in fs if f.lower().endswith(exts))

        groups = {"generate_bench": walk(c / "output/blocks/generate/renders")}
        val = []
        for d in ("objects", "scenes", "textures", "pixelchars", "tiles", "pixelgen", "pixel", "sheet", "corpus", "lineart_keys"):
            val += walk(c / "data/artpipe/validation" / d)
        chars = walk(c / "data/artpipe/validation/chars")
        import random
        random.Random(3).shuffle(chars)
        groups["validation"] = val + chars[:300]
        groups["civitai_refs"] = [p for d in ("style_exemplars/images", "unusual", "reaction_corpus/cases", "canary_refs")
                                  for p in walk(c / "data/artpipe/civitai" / d)]
        files = [p for g in groups.values() for p in g]
        names = [g for g, v in groups.items() for _ in v]
        out = root / "bench"
        check_tree(out)
        out.mkdir(exist_ok=True)
        (out / "index.json").write_text(json.dumps({"groups": names, "paths": files}))
        print({g: len(v) for g, v in groups.items()}, flush=True)
        e = embed_images([Path(p) for p in files], gpu=a.gpu, threads=a.threads)
        np.save(out / "siglip.npy", e.astype(np.float16))
        print("saved", e.shape)
        return
    if a.cmd == "embed-list":
        from owned_paths import unused
        if not a.out or not a.list:
            ap.error("embed-list requires --list and --out")
        unused(a.out if str(a.out).endswith(".npy") else str(a.out) + ".npy")
        files = [Path(x) for x in Path(a.list).read_text().split("\n") if x.strip()]
        e = embed_images(files, gpu=a.gpu, threads=a.threads)
        np.save(a.out, e.astype(np.float16))
        print("saved", e.shape)
        return
    rows = [json.loads(line) for line in (root / "corpus.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("file")]
    emb_dir = root / "embeddings"
    check_tree(emb_dir)
    emb_dir.mkdir(exist_ok=True)
    if a.cmd == "embed":
        # Reuse vectors already computed for an image id (earlier corpus versions), embed only the rest.
        cache: dict[int, np.ndarray] = {}
        for ids_p, npy_p in ((emb_dir / "ids.json", emb_dir / "siglip.npy"), (root / "v1/ids.json", root / "v1/siglip.npy")):
            if ids_p.is_file() and npy_p.is_file():
                for i, v in zip(json.loads(ids_p.read_text()), np.load(npy_p)):
                    cache.setdefault(i, v)
        todo = [r for r in rows if r["id"] not in cache]
        print(len(cache), "cached;", len(todo), "to embed", flush=True)
        if todo:
            new = embed_images([root / r["file"] for r in todo], gpu=a.gpu, threads=a.threads)
            for r, v in zip(todo, new):
                cache[r["id"]] = v
        e = np.stack([cache[r["id"]] for r in rows])
        np.save(emb_dir / "siglip.npy", e.astype(np.float16))
        (emb_dir / "ids.json").write_text(json.dumps([r["id"] for r in rows]))
        print("saved", e.shape)
    else:
        e = np.load(emb_dir / "siglip.npy").astype(np.float32)
        lab, cen = kmeans(e, a.k)
        (emb_dir / f"kmeans{a.k}.json").write_text(json.dumps({"k": a.k, "labels": lab.tolist(), "centroids": cen.tolist()}))
        print(np.bincount(lab, minlength=a.k).tolist())


if __name__ == "__main__":
    main()
