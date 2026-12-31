"""Style-encoder round 5: CSD, SigLIP and Gram-matrix style similarity on the balanced style exemplars.

Adds to `style_encoders.py` (same 128 exemplars, same 58 held-out probes, same cache dir):
- CSD ViT-L style embedding (safetensors port, own loader; the downloaded modeling file is never run);
- Gram matrices of VGG19 relu1_1..relu4_1 (classic style transfer statistic; torchvision weights as safetensors);
- SigLIP so400m image embedding (cached from round 4).

Besides the gallery rules of round 4 it reports a pairwise rule, the one a "match this style" check
needs: pick the similarity threshold that rejects 10% of same-style pairs, then report the share of
different-style pairs rejected (catch) and accepted (false match). Pairs are also split by subject
(same-style pairs across different subjects against different-style pairs across different subjects).

Usage (python with torch + transformers):
    python -I eval/artpipe/style_encoders_r5.py --home RUNTIME_HOME [--device cuda]
GPU work runs under one broker lease (model group `style-encoders`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_encoders as se  # noqa: E402


def enc_csd(paths, home, device):
    import torch
    from PIL import Image
    from safetensors.torch import load_file

    sd = load_file(str(home / "models/csd-vit-l-bigshanedogg/model.safetensors"))
    width, layers, heads, patch = 1024, 24, 16, 14

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.MultiheadAttention(width, heads, batch_first=True)
            self.ln_1 = torch.nn.LayerNorm(width)
            self.ln_2 = torch.nn.LayerNorm(width)
            self.mlp = torch.nn.ModuleDict({"c_fc": torch.nn.Linear(width, 4 * width), "c_proj": torch.nn.Linear(4 * width, width)})

        def forward(self, x):
            h = self.ln_1(x)
            x = x + self.attn(h, h, h, need_weights=False)[0]
            h = self.mlp["c_fc"](self.ln_2(x))
            return x + self.mlp["c_proj"](h * torch.sigmoid(1.702 * h))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, width, patch, patch, bias=False)
            self.class_embedding = torch.nn.Parameter(torch.zeros(width))
            self.positional_embedding = torch.nn.Parameter(torch.zeros(257, width))
            self.ln_pre = torch.nn.LayerNorm(width)
            self.blocks = torch.nn.ModuleList([Block() for _ in range(layers)])
            self.ln_post = torch.nn.LayerNorm(width)

        def forward(self, x):
            x = self.conv1(x).flatten(2).transpose(1, 2)
            x = torch.cat([self.class_embedding.expand(x.shape[0], 1, -1), x], 1) + self.positional_embedding
            x = self.ln_pre(x)
            for b in self.blocks:
                x = b(x)
            return self.ln_post(x[:, 0])

    net = Net()
    mapped = {}
    for k, v in sd.items():
        if k.startswith("backbone."):
            k = k[len("backbone."):].replace("transformer.resblocks.", "blocks.")
            mapped[k] = v
    miss, unexp = net.load_state_dict(mapped, strict=False)
    if miss or unexp:
        raise RuntimeError(f"CSD load: missing={miss[:5]} unexpected={unexp[:5]}")
    net.eval().to(device)
    style, content = sd["last_layer_style"].float().to(device), sd["last_layer_content"].float().to(device)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    outs, outc = [], []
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
            f = net(torch.stack(batch).to(device))
            outs.append((f @ style).float().cpu().numpy())
            outc.append((f @ content).float().cpu().numpy())
    return {"csd_style": np.concatenate(outs).astype(np.float64), "csd_content": np.concatenate(outc).astype(np.float64)}, {}


def enc_gram(paths, home, device, size=256):
    import torch
    import torchvision
    from PIL import Image
    from safetensors.torch import load_file

    vgg = torchvision.models.vgg19().features
    sd = {k[len("features."):]: v for k, v in load_file(str(home / "models/vgg19-tv-in1k/model.safetensors")).items() if k.startswith("features.")}
    vgg.load_state_dict(sd)
    vgg.eval().to(device)
    taps = {1: "relu1_1", 6: "relu2_1", 11: "relu3_1", 20: "relu4_1"}
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    rows = []
    with torch.no_grad():
        for p in paths:
            with Image.open(p) as im:
                a = np.asarray(im.convert("RGB").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
            x = (torch.from_numpy(a).permute(2, 0, 1)[None].to(device) - mean) / std
            parts = []
            for i, layer in enumerate(vgg[:21]):
                x = layer(x)
                if i in taps:
                    f = x[0].flatten(1)
                    g = (f @ f.T) / f.shape[1]
                    iu = torch.triu_indices(g.shape[0], g.shape[0], device=device)
                    v = g[iu[0], iu[1]]
                    parts.append((v / v.norm().clamp_min(1e-9)).float().cpu().numpy())
            rows.append(np.concatenate(parts))
    return {"gram_vgg19": np.stack(rows).astype(np.float64)}, {}


def pairwise(x, styles, subjects, ff=0.10):
    x = se._unit(x)
    sim = x @ x.T
    iu = np.triu_indices(len(x), 1)
    s = sim[iu]
    same = np.array(styles)[iu[0]] == np.array(styles)[iu[1]]
    diffsub = np.array(subjects)[iu[0]] != np.array(subjects)[iu[1]]

    def rule(mask_same, mask_diff):
        a, b = s[mask_same], s[mask_diff]
        thr = float(np.quantile(a, ff))
        return {"threshold": round(thr, 5), "clean_false_fail": round(float(np.mean(a < thr)), 4),
                "catch": round(float(np.mean(b < thr)), 4), "false_match": round(float(np.mean(b >= thr)), 4),
                "auc": round(float(np.mean(a[:, None] > b[None, ::max(1, len(b) // 400)]) + 0.5 * np.mean(a[:, None] == b[None, ::max(1, len(b) // 400)])), 4),
                "n_same": int(mask_same.sum()), "n_diff": int(mask_diff.sum())}

    return {"all_pairs": rule(same, ~same), "cross_subject_pairs": rule(same & diffsub, ~same & diffsub)}


@contextlib.contextmanager
def lease(device):
    if device == "cpu" or os.environ.get("ARTPIPE_NO_LEASE"):
        yield
        return
    import broker_runner
    job = {"model": "style-encoders", "task": "style encoder round 5", "resources": {}}
    with broker_runner.gpu(job, 1, None) as (_lease, hb, _cancelled, result):
        yield
        result["ok"] = True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    args = ap.parse_args()
    home = Path(args.home).resolve()
    rows, paths = se._images(home / "data/artpipe/civitai/style_exemplars/manifest.json")
    h_rows, h_paths = se._held_out(home, ["objects", "scenes", "chars"], {r["style"] for r in rows})
    n_ex = len(paths)
    paths = paths + h_paths
    styles, subjects = [r["style"] for r in rows], [r["subject"] for r in rows]
    h_styles = [r["style"] for r in h_rows]
    cache = home / "output/tuning/style_encoder_cache"
    feats, timing = {}, {}
    steps = [("siglip", None), ("csd", enc_csd), ("gram", enc_gram)]
    with lease(args.device):
        for name, fn in steps:
            cpath = cache / f"{name}_{len(paths)}.npz"
            t0 = time.perf_counter()
            if cpath.is_file():
                with np.load(cpath) as z:
                    f = {k[2:]: z[k] for k in z.files if k.startswith("f_")}
            else:
                f, t = fn(paths, home, args.device)
                np.savez(cpath, **{f"f_{k}": v for k, v in f.items()})
            timing[name] = round(time.perf_counter() - t0, 2)
            feats.update(f)
    results = {}
    for name, x_all in feats.items():
        x, xh = x_all[:n_ex], x_all[n_ex:]
        r = se.evaluate(x, styles, subjects)
        r["held_out_transfer"] = se.transfer(x, styles, xh, h_styles)
        r["pairwise_exemplars"] = pairwise(x, styles, subjects)
        r["pairwise_held_out"] = pairwise(xh, h_styles, [h["subject"] for h in h_rows])
        results[name] = r
    doc = {"schema": "artpipe.style_encoder_round/2", "exemplars": n_ex, "held_out": len(h_rows), "device": args.device,
           "encoder_seconds": timing, "rule": "decides only with >=90% wrong-style catch at <=10% clean false-fail",
           "results": results}
    out = Path(args.out) if args.out else home / "output/tuning/r5/style_encoders_r5.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for k, v in results.items():
        print(k, "gallery catch", v["wrong_style_catch"], "held-out", v["held_out_transfer"]["wrong_style_catch"],
              "pair all", v["pairwise_exemplars"]["all_pairs"]["catch"], "pair cross-subject", v["pairwise_exemplars"]["cross_subject_pairs"]["catch"],
              "heldout pair", v["pairwise_held_out"]["all_pairs"]["catch"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
