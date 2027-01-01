"""Style-encoder round: which image encoder separates the 8 canonical styles without a reference?

Runs on the balanced Civitai style exemplars (`data/artpipe/civitai/style_exemplars/manifest.json`,
8 styles x 16 images, subjects balanced character/object/scene) and reports, per encoder:

- leave-one-out kNN style accuracy (k=5, cosine), per style and per subject;
- subject leakage: the same kNN predicting the subject instead of the style (high = clusters by subject);
- cross-subject accuracy: neighbours restricted to other subjects (style must transfer across content);
- zero-shot accuracy from text prompts (CLIP ViT-H and SigLIP only);
- wrong-style catch at a 10% clean false-fail threshold, the deciding rule for checks.

Encoders: DINOv3 ViT-L CLS (baseline), DINOv3 patch-feature statistics (Gram-style channel
mean/std), OpenCLIP ViT-H/14 image embedding, SigLIP so400m image embedding, and a hand-made
pixel-statistics baseline. CSD is not included because its published weights are pickled `.pth`.

Usage (ComfyUI venv python, which has torch and transformers):
    python eval/artpipe/style_encoders.py --home RUNTIME_HOME [--device cpu]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

PROMPTS = {
    "photoreal": "a photograph",
    "semi_real": "a semi-realistic digital painting",
    "painterly": "a painterly artwork with visible brush strokes",
    "cel_anime": "an anime illustration with cel shading",
    "flat_vector": "a flat vector illustration",
    "line_art": "black and white line art",
    "pixel_art": "pixel art",
    "toon_3d": "a stylized 3D cartoon render",
}


def _images(manifest: Path) -> tuple[list[dict], list[Path]]:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    base = manifest.parent
    rows = doc["exemplars"]
    return rows, [base / r["local_path"] for r in rows]


def _np(o):
    """transformers 5 returns an output object from get_*_features; older versions return the tensor."""
    o = getattr(o, "pooler_output", o)
    return o.float().cpu().numpy()


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def enc_dinov3(paths, home, device):
    import tune_metrics

    feats = tune_metrics.extract_dinov3_features(paths, home=home, device_pref=device, batch_size=16)
    cls = np.stack([f["cls"] for f in feats]).astype(np.float64)
    stats = []
    for f in feats:
        p = f["patches"].astype(np.float64)  # (layers, tokens, dim)
        p = p.reshape(-1, p.shape[-2], p.shape[-1]) if p.ndim == 3 else p[None]
        stats.append(np.concatenate([np.concatenate([lay.mean(0), lay.std(0)]) for lay in p]))
    stats = np.stack(stats)
    stats = (stats - stats.mean(0)) / np.maximum(stats.std(0), 1e-6)
    return {"dinov3_cls": cls, "dinov3_patch_stats": stats}


def enc_pixel(paths):
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            rgb = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        hsv = np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).convert("HSV"), dtype=np.float32) / 255.0
        gray = rgb.mean(-1)
        gx, gy = np.abs(np.diff(gray, axis=1)), np.abs(np.diff(gray, axis=0))
        q = (rgb * 7).round().astype(np.int32)
        colours = len(np.unique(q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]))
        feat = [
            *np.histogram(hsv[..., 1], bins=8, range=(0, 1))[0] / gray.size,
            *np.histogram(hsv[..., 2], bins=8, range=(0, 1))[0] / gray.size,
            *np.histogram(np.concatenate([gx.ravel(), gy.ravel()]), bins=8, range=(0, 0.5))[0] / (gx.size + gy.size),
            colours / 512.0, float((gx > 0.25).mean()), float((gy > 0.25).mean()), float(gray.std()),
        ]
        out.append(feat)
    x = np.asarray(out, dtype=np.float64)
    return {"pixel_stats": (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)}


def enc_clip_vith(paths, home, device):
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import CLIPConfig, CLIPModel, CLIPTokenizer

    sys.path.insert(0, str(home / "comfyui"))
    import comfy.utils as cu

    sd = load_file(str(home / "models/clip_vision/ViT-H-14_laion2b_s32b_b79k.safetensors"))
    vis = {k: v for k, v in sd.items() if k.startswith("visual.")}
    txt = {k: v for k, v in sd.items() if not k.startswith("visual.")}
    import comfy.clip_vision as cv

    vis = cv.convert_to_transformers(vis, "visual.")
    txt = {("" if k in ("logit_scale",) else "") + k: v for k, v in txt.items()}
    logit = txt.pop("logit_scale")
    tmap = {"token_embedding.weight": "text_model.embeddings.token_embedding.weight",
            "positional_embedding": "text_model.embeddings.position_embedding.weight",
            "ln_final.weight": "text_model.final_layer_norm.weight",
            "ln_final.bias": "text_model.final_layer_norm.bias"}
    for a, b in tmap.items():
        txt[b] = txt.pop(a)
    txt = cu.clip_text_transformers_convert(txt, "", "")
    cfg = CLIPConfig(
        text_config={"hidden_size": 1024, "intermediate_size": 4096, "num_attention_heads": 16, "num_hidden_layers": 24,
                     "vocab_size": 49408, "max_position_embeddings": 77, "hidden_act": "gelu", "projection_dim": 1024,
                     "eos_token_id": 49407, "bos_token_id": 49406, "pad_token_id": 0},
        vision_config={"hidden_size": 1280, "intermediate_size": 5120, "num_attention_heads": 16, "num_hidden_layers": 32,
                       "patch_size": 14, "image_size": 224, "hidden_act": "gelu", "projection_dim": 1024},
        projection_dim=1024,
    )
    model = CLIPModel(cfg)
    state = {**vis, **txt, "logit_scale": logit}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "position_ids" not in m]
    if missing or unexpected:
        raise RuntimeError(f"CLIP ViT-H conversion: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval().to(device)
    tok = CLIPTokenizer.from_pretrained(str(home / "comfyui/comfy/sd1_tokenizer"))
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    embs = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            batch = []
            for p in paths[i:i + 16]:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    s = 224 / min(im.size)
                    im = im.resize((max(224, round(im.width * s)), max(224, round(im.height * s))), Image.Resampling.BICUBIC)
                    l, t = (im.width - 224) // 2, (im.height - 224) // 2
                    arr = (np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255.0 - mean) / std
                batch.append(torch.from_numpy(arr.transpose(2, 0, 1)))
            embs.append(_np(model.get_image_features(pixel_values=torch.stack(batch).to(device))))
        ids = tok(list(PROMPTS.values()), padding="max_length", max_length=77, truncation=True, return_tensors="pt")
        temb = _np(model.get_text_features(input_ids=ids["input_ids"].to(device)))
    return {"clip_vith": np.concatenate(embs).astype(np.float64)}, {"clip_vith": temb.astype(np.float64)}


def enc_siglip(paths, home, device, folder="models/siglip-so400m-patch14-384-9fdffc5"):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, SiglipModel

    path = str(home / folder)
    model = SiglipModel.from_pretrained(path, use_safetensors=True).eval().to(device)
    proc = AutoProcessor.from_pretrained(path)
    embs = []
    with torch.no_grad():
        for i in range(0, len(paths), 8):
            ims = []
            for p in paths[i:i + 8]:
                with Image.open(p) as im:
                    ims.append(im.convert("RGB"))
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
            embs.append(_np(model.get_image_features(pixel_values=px)))
        t = proc(text=[f"This is {v}." for v in PROMPTS.values()], padding="max_length", max_length=64, return_tensors="pt")
        temb = _np(model.get_text_features(input_ids=t["input_ids"].to(device)))
    return {"siglip_so400m": np.concatenate(embs).astype(np.float64)}, {"siglip_so400m": temb.astype(np.float64)}


def evaluate(x: np.ndarray, styles: list[str], subjects: list[str], k: int = 5) -> dict:
    x = _unit(x)
    sim = x @ x.T
    np.fill_diagonal(sim, -np.inf)
    n = len(styles)
    style_set = sorted(set(styles))
    sty = np.array(styles)
    sub = np.array(subjects)

    def knn_vote(i, mask, labels):
        idx = np.where(mask)[0]
        top = idx[np.argsort(-sim[i, idx])[:k]]
        votes = {}
        for j in top:
            votes[labels[j]] = votes.get(labels[j], 0) + sim[i, j]
        return max(votes, key=votes.get)

    every = np.ones(n, dtype=bool)
    pred = [knn_vote(i, every, sty) for i in range(n)]
    pred_sub = [knn_vote(i, every, sub) for i in range(n)]
    pred_x = [knn_vote(i, sub != sub[i], sty) for i in range(n)]
    acc = float(np.mean([p == s for p, s in zip(pred, styles)]))

    # Check rule: claimed style score = mean of top-3 similarities to that style's exemplars, minus the
    # best other style's score. Clean claims use the true style; wrong claims use each other style.
    def score(i, claim):
        same = np.where((sty == claim) & (np.arange(n) != i))[0]
        s_claim = np.sort(sim[i, same])[-3:].mean()
        others = [np.sort(sim[i, np.where(sty == o)[0]])[-3:].mean() for o in style_set if o != claim]
        return s_claim - max(others)

    clean = np.array([score(i, styles[i]) for i in range(n)])
    wrong = np.array([score(i, o) for i in range(n) for o in style_set if o != styles[i]])
    thr = float(np.quantile(clean, 0.10))
    per_style = {s: round(float(np.mean([p == s for p, t in zip(pred, styles) if t == s])), 4) for s in style_set}
    per_subject = {u: round(float(np.mean([p == t for p, t, uu in zip(pred, styles, subjects) if uu == u])), 4)
                   for u in sorted(set(subjects))}
    return {
        "knn_k": k,
        "loo_style_top1": round(acc, 4),
        "loo_subject_top1": round(float(np.mean([p == s for p, s in zip(pred_sub, subjects)])), 4),
        "cross_subject_style_top1": round(float(np.mean([p == s for p, s in zip(pred_x, styles)])), 4),
        "per_style_top1": per_style,
        "per_subject_style_top1": per_subject,
        "check_threshold_at_10pct_clean_ff": round(thr, 5),
        "clean_false_fail": round(float(np.mean(clean < thr)), 4),
        "wrong_style_catch": round(float(np.mean(wrong < thr)), 4),
        "worst_style": min(per_style, key=per_style.get),
    }


def zero_shot(img: np.ndarray, txt: np.ndarray, styles: list[str]) -> dict:
    names = list(PROMPTS)
    s = _unit(img) @ _unit(txt).T
    pred = [names[i] for i in s.argmax(1)]
    return {
        "zero_shot_top1": round(float(np.mean([p == t for p, t in zip(pred, styles)])), 4),
        "per_style": {n: round(float(np.mean([p == n for p, t in zip(pred, styles) if t == n])), 4) for n in names},
    }


def _held_out(home: Path, sets: list[str], styles: set[str]) -> tuple[list[dict], list[Path]]:
    rows, paths = [], []
    for name in sets:
        m = home / "data/artpipe/validation" / name / "manifest.json"
        doc = json.loads(m.read_text(encoding="utf-8"))
        for c in doc.get("cases") or doc.get("characters") or []:
            img = c.get("image") or c.get("clean_image")
            if c.get("style") in styles and img and (m.parent / img).is_file():
                rows.append({"set": name, "id": c.get("id"), "style": c["style"], "subject": c.get("subject", "character")})
                paths.append(m.parent / img)
    return rows, paths


def transfer(gallery: np.ndarray, g_styles: list[str], probe: np.ndarray, p_styles: list[str], k: int = 5) -> dict:
    """Exemplar gallery -> held-out probes: kNN style accuracy and the 10%-false-fail check rule."""
    sim = _unit(probe) @ _unit(gallery).T
    gs = np.array(g_styles)
    names = sorted(set(g_styles))

    def claim_score(i, claim):
        s_claim = np.sort(sim[i, gs == claim])[-3:].mean()
        return s_claim - max(np.sort(sim[i, gs == o])[-3:].mean() for o in names if o != claim)

    pred = []
    for i in range(len(p_styles)):
        top = np.argsort(-sim[i])[:k]
        votes = {}
        for j in top:
            votes[gs[j]] = votes.get(gs[j], 0) + sim[i, j]
        pred.append(max(votes, key=votes.get))
    clean = np.array([claim_score(i, p_styles[i]) for i in range(len(p_styles))])
    wrong = np.array([claim_score(i, o) for i in range(len(p_styles)) for o in names if o != p_styles[i]])
    thr = float(np.quantile(clean, 0.10))
    return {
        "n": len(p_styles),
        "knn_top1": round(float(np.mean([a == b for a, b in zip(pred, p_styles)])), 4),
        "per_style_top1": {n: round(float(np.mean([a == n for a, b in zip(pred, p_styles) if b == n])), 4) for n in names if n in p_styles},
        "clean_false_fail": round(float(np.mean(clean < thr)), 4),
        "wrong_style_catch": round(float(np.mean(wrong < thr)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--held-out", nargs="*", default=["objects", "scenes", "chars"],
                    help="validation sets generated from style prompts, used as held-out probes")
    args = ap.parse_args()
    home = Path(args.home).resolve()
    manifest = home / "data/artpipe/civitai/style_exemplars/manifest.json"
    rows, paths = _images(manifest)
    h_rows, h_paths = _held_out(home, args.held_out, {r["style"] for r in rows})
    n_ex = len(paths)
    paths = paths + h_paths
    styles = [r["style"] for r in rows]
    subjects = [r["subject"] for r in rows]
    feats, texts, timing = {}, {}, {}
    steps = [("pixel", lambda: (enc_pixel(paths), {})),
             ("dinov3", lambda: (enc_dinov3(paths, home, args.device), {})),
             ("clip_vith", lambda: enc_clip_vith(paths, home, args.device)),
             ("siglip", lambda: enc_siglip(paths, home, args.device))]
    cache_dir = home / "output/tuning/style_encoder_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name, fn in steps:
        if name in args.skip:
            continue
        cpath = cache_dir / f"{name}_{len(paths)}.npz"
        t0 = time.perf_counter()
        if cpath.is_file():
            with np.load(cpath) as z:
                f = {k[2:]: z[k] for k in z.files if k.startswith("f_")}
                t = {k[2:]: z[k] for k in z.files if k.startswith("t_")}
        else:
            f, t = fn()
            np.savez(cpath, **{f"f_{k}": v for k, v in f.items()}, **{f"t_{k}": v for k, v in t.items()})
        timing[name] = round(time.perf_counter() - t0, 2)
        feats.update(f)
        texts.update(t)
        print(json.dumps({"encoder": name, "seconds": timing[name]}), flush=True)
    if "clip_vith" in feats and "dinov3_patch_stats" in feats:
        feats["clip_vith+dinov3_patch_stats"] = np.concatenate([_unit(feats["clip_vith"]), _unit(feats["dinov3_patch_stats"])], axis=1)
    h_styles = [r["style"] for r in h_rows]
    results = {}
    for name, x_all in feats.items():
        x, xh = x_all[:n_ex], x_all[n_ex:]
        results[name] = evaluate(x, styles, subjects)
        if h_rows:
            results[name]["held_out_transfer"] = transfer(x, styles, xh, h_styles)
        if name in texts:
            results[name]["zero_shot"] = zero_shot(x, texts[name], styles)
            if h_rows:
                results[name]["held_out_zero_shot"] = zero_shot(xh, texts[name], h_styles)
    doc = {
        "schema": "artpipe.style_encoder_round/1",
        "exemplars": len(rows),
        "styles": sorted(set(styles)),
        "subjects": {u: subjects.count(u) for u in sorted(set(subjects))},
        "held_out": {"sets": args.held_out, "n": len(h_rows), "styles": {st: h_styles.count(st) for st in sorted(set(h_styles))}},
        "device": args.device,
        "encoder_seconds": timing,
        "rule": "a check may decide only with >=90% wrong-style catch at <=10% clean false-fail",
        "results": results,
    }
    out = Path(args.out) if args.out else home / "output/tuning/style_encoders.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: v.get(m) for m in ("loo_style_top1", "loo_subject_top1", "cross_subject_style_top1", "wrong_style_catch")}
                      | ({"zero_shot": v["zero_shot"]["zero_shot_top1"], "held_out_zero_shot": v.get("held_out_zero_shot", {}).get("zero_shot_top1")} if "zero_shot" in v else {})
                      | ({"held_out_knn": v["held_out_transfer"]["knn_top1"], "held_out_catch": v["held_out_transfer"]["wrong_style_catch"]} if "held_out_transfer" in v else {})
                      for k, v in results.items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
