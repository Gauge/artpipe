"""Round 6 feature extraction for a list of images: existing encoders plus crop-level CSD and DINOv3 patch pools.

Usage: python -I eval/artpipe/style_extract_r6.py --home HOME --list paths.txt --name NAME [--encoders a,b]
Writes HOME/output/tuning/r6/cache/NAME_<encoder>.npz. One broker lease (model group `style-encoders`).
Encoders: siglip, clip, dinov3, csd, gram, csdcrops (3x3 grid of native-scale 224 crops through CSD).
"""
from __future__ import annotations

import argparse, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe")); sys.path.insert(0, str(ROOT / "eval/artpipe"))
import style_encoders as se  # noqa: E402
import style_encoders_r5 as r5  # noqa: E402


def enc_csdcrops(paths, home, device, grid=3, crop=224, short=672):
    """CSD style/content embedding of a grid x grid set of crops cut from the image at a fixed short side."""
    import torch
    from PIL import Image
    # reuse the network from r5.enc_csd by calling it on crop files is awkward: rebuild via a patched preprocess
    from safetensors.torch import load_file
    src = (home / "models/csd-vit-l-bigshanedogg/model.safetensors")
    # build net by running enc_csd on a single dummy to get closure? simpler: copy-construct
    net, style, content = _csd_net(src, device)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32); std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    out_s, out_c = [], []
    with torch.no_grad():
        for p in paths:
            with Image.open(p) as im:
                im = im.convert("RGB"); s = short / min(im.size)
                im = im.resize((max(crop, round(im.width * s)), max(crop, round(im.height * s))), Image.Resampling.BICUBIC)
                xs = np.linspace(0, im.width - crop, grid).round().astype(int); ys = np.linspace(0, im.height - crop, grid).round().astype(int)
                batch = [torch.from_numpy(((np.asarray(im.crop((x, y, x + crop, y + crop)), dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1)) for y in ys for x in xs]
            f = net(torch.stack(batch).to(device))
            out_s.append((f @ style).float().cpu().numpy()); out_c.append((f @ content).float().cpu().numpy())
    return {"csdcrops_style": np.stack(out_s), "csdcrops_content": np.stack(out_c)}, {}


def _csd_net(src, device):
    import torch
    from safetensors.torch import load_file
    sd = load_file(str(src)); width, layers, heads, patch = 1024, 24, 16, 14

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.MultiheadAttention(width, heads, batch_first=True)
            self.ln_1 = torch.nn.LayerNorm(width); self.ln_2 = torch.nn.LayerNorm(width)
            self.mlp = torch.nn.ModuleDict({"c_fc": torch.nn.Linear(width, 4 * width), "c_proj": torch.nn.Linear(4 * width, width)})

        def forward(self, x):
            h = self.ln_1(x); x = x + self.attn(h, h, h, need_weights=False)[0]
            h = self.mlp["c_fc"](self.ln_2(x)); return x + self.mlp["c_proj"](h * torch.sigmoid(1.702 * h))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = torch.nn.Conv2d(3, width, patch, patch, bias=False)
            self.class_embedding = torch.nn.Parameter(torch.zeros(width)); self.positional_embedding = torch.nn.Parameter(torch.zeros(257, width))
            self.ln_pre = torch.nn.LayerNorm(width); self.blocks = torch.nn.ModuleList([Block() for _ in range(layers)]); self.ln_post = torch.nn.LayerNorm(width)

        def forward(self, x):
            x = self.conv1(x).flatten(2).transpose(1, 2)
            x = torch.cat([self.class_embedding.expand(x.shape[0], 1, -1), x], 1) + self.positional_embedding
            x = self.ln_pre(x)
            for b in self.blocks:
                x = b(x)
            return self.ln_post(x[:, 0])

    net = Net(); mapped = {k[len("backbone."):].replace("transformer.resblocks.", "blocks."): v for k, v in sd.items() if k.startswith("backbone.")}
    net.load_state_dict(mapped); net.eval().to(device)
    return net, sd["last_layer_style"].float().to(device), sd["last_layer_content"].float().to(device)



def _siglip_like(paths, home, device, folder, auto, key, crops=False, grid=3):
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    path = str(home / folder)
    model = AutoModel.from_pretrained(path, use_safetensors=True, torch_dtype=torch.float16).eval().to(device)
    proc = AutoProcessor.from_pretrained(path)
    out = []
    with torch.no_grad():
        for p in paths:
            with Image.open(p) as im:
                im = im.convert("RGB")
                if crops:
                    c = 384; s = 2 * c / min(im.size)
                    im = im.resize((max(c, round(im.width * s)), max(c, round(im.height * s))), Image.Resampling.BICUBIC)
                    xs = np.linspace(0, im.width - c, grid).round().astype(int); ys = np.linspace(0, im.height - c, grid).round().astype(int)
                    ims = [im.crop((x, y, x + c, y + c)) for y in ys for x in xs]
                else:
                    ims = [im]
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device, torch.float16)
            f = model.get_image_features(pixel_values=px)
            f = getattr(f, "pooler_output", f).float().cpu().numpy()
            out.append(f if crops else f[0])
    return {key: np.stack(out).astype(np.float64)}, {}


def enc_siglip2(paths, home, device):
    return _siglip_like(paths, home, device, "models/siglip2-so400m-patch14-384-r6", None, "siglip2_so400m")


def enc_siglipcrops(paths, home, device):
    return _siglip_like(paths, home, device, "models/siglip-so400m-patch14-384-9fdffc5", None, "siglipcrops", crops=True)


ENCODERS = {"siglip2": enc_siglip2, "siglipcrops": enc_siglipcrops, "siglip": se.enc_siglip, "clip": se.enc_clip_vith, "dinov3": se.enc_dinov3, "csd": r5.enc_csd, "gram": r5.enc_gram, "csdcrops": enc_csdcrops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", required=True); ap.add_argument("--list", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--encoders", default="siglip,clip,dinov3,csd,gram,csdcrops"); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); home = Path(a.home)
    paths = [Path(l.strip()) for l in Path(a.list).read_text().splitlines() if l.strip()]
    cache = home / "output/tuning/r6/cache"; cache.mkdir(parents=True, exist_ok=True)
    with r5.lease(a.device):
        for name in a.encoders.split(","):
            cp = cache / f"{a.name}_{name}.npz"
            if cp.is_file():
                continue
            t = time.perf_counter(); fn = ENCODERS[name]
            r = fn(paths, home, a.device)
            f = r[0] if isinstance(r, tuple) else r
            np.savez(cp, **{f"f_{k}": v for k, v in f.items()}); print(name, round(time.perf_counter() - t, 1), {k: v.shape for k, v in f.items()}, flush=True)


main()
