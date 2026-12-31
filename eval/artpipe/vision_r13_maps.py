"""Round 13 phase B2: anomaly and structure maps as highlights.

``jobs``     one comfygraph step per image on the same generator (Klein 4B): SDEdit re-noise/denoise of the original at
             three strengths with two fixed seeds, and inpaint reconstruction of an 8x8 checkerboard of tiles in two passes
             (even tiles, odd tiles), so every tile is rebuilt once from its neighbours.
``analyse``  per-tile maps (SDEdit change, inpaint error, the round-12 subject+edges rank, depth discontinuity), then per map:
             share of labelled flaws inside its top tiles, and how hot clean images look.
``highlight`` request files that show the VLM the original with the top map regions boxed, or the top regions as crops.

Text conditioning only (no reference latent), so the generator's own prior decides what to rewrite.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402

GRID = 8
STRENGTHS = (0.25, 0.4, 0.55)
SEEDS = (101, 202)
SDE_STEPS = 8
INPAINT_DENOISE = 0.9


def checker(w: int, h: int, parity: int) -> Image.Image:
    a = np.zeros((h, w), np.uint8)
    for gy in range(GRID):
        for gx in range(GRID):
            if (gx + gy) % 2 == parity:
                a[gy * h // GRID:(gy + 1) * h // GRID, gx * w // GRID:(gx + 1) * w // GRID] = 255
    return Image.fromarray(a).convert("RGB")


def graph(prompt: str, w: int, h: int, prefix: str) -> tuple[dict, dict]:
    """Klein SDEdit x (strengths x seeds) plus two checkerboard inpaint passes; returns (graph, save map)."""
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "flux2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "klein-4b-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}},
        "7": {"class_type": "VAEEncode", "inputs": {"pixels": ["6", 0], "vae": ["3", 0]}},
        "8": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": 1.0}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "Flux2Scheduler", "inputs": {"steps": SDE_STEPS, "width": w, "height": h}},
    }
    save = {}
    n = 20

    def branch(latent, denoise, seed, name):
        nonlocal n
        a, b, c, d, e = (str(n + k) for k in range(5))
        g[a] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": ["10", 0], "denoise": denoise}}
        g[b] = {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}}
        g[c] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": [b, 0], "guider": ["8", 0], "sampler": ["9", 0], "sigmas": [a, 1], "latent_image": latent}}
        g[d] = {"class_type": "VAEDecode", "inputs": {"samples": [c, 0], "vae": ["3", 0]}}
        g[e] = {"class_type": "SaveImage", "inputs": {"images": [d, 0], "filename_prefix": f"{prefix}/{name}"}}
        save[f"{name}.png"] = e
        n += 5

    for s in STRENGTHS:
        for seed in SEEDS:
            branch(["7", 0], s, seed, f"sde_{int(s * 100)}_{seed}")
    for parity, node in (("even", "11"), ("odd", "12")):
        g[node] = {"class_type": "LoadImageMask", "inputs": {"image": "placeholder.png", "channel": "red"}}
        m = str(int(node) + 2)
        g[m] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["7", 0], "mask": [node, 0]}}
        branch([m, 0], INPAINT_DENOISE, SEEDS[0], f"inp_{parity}")
    return g, save


def jobs(rows: list[dict], home: Path, out: Path) -> dict:
    steps = []
    for e in rows:
        im = Image.open(e["path"])
        w, h = im.size
        if w % 16 or h % 16:
            raise ValueError(f"{e['id']}: {w}x{h} is not a multiple of 16")
        d = out / e["id"]
        d.mkdir(parents=True, exist_ok=True)
        for p in (0, 1):
            checker(w, h, p).save(d / f"mask_{'even' if p == 0 else 'odd'}.png")
        prompt = e["recipe"]["job_step"]["prompt"]
        g, save = graph(prompt, w, h, f"r13b2/{e['id']}")
        (d / "graph.api.json").write_text(json.dumps(g, indent=1))
        rel = lambda p: str(Path(p).resolve().relative_to(home.resolve()))  # noqa: E731
        steps.append({"id": f"{e['id']}__maps", "kind": "comfygraph", "graph": rel(d / "graph.api.json"),
                      "files": [rel(e["path"]), rel(d / "mask_even.png"), rel(d / "mask_odd.png")],
                      "set": {"6.image": {"file": 0}, "11.image": {"file": 1}, "12.image": {"file": 2}}, "save": save})
    return {"steps": steps}


# ------------------------------------------------------------------ maps
def _grey(im: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(im.convert("L").resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255.0


def _rgb(im: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(im.convert("RGB").resize(size, Image.BILINEAR).filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255.0


def tile_mean(a: np.ndarray, grid: int = GRID) -> np.ndarray:
    h, w = a.shape[:2]
    return np.array([[a[gy * h // grid:(gy + 1) * h // grid, gx * w // grid:(gx + 1) * w // grid].mean() for gx in range(grid)] for gy in range(grid)])


def change_map(orig: Image.Image, other: Image.Image, side: int = 512) -> np.ndarray:
    s = (side, round(side * orig.height / orig.width))
    return np.abs(_rgb(orig, s) - _rgb(other, s)).mean(axis=2)


def depth_disc(depth: np.ndarray) -> np.ndarray:
    d = (depth - depth.min()) / max(1e-6, float(np.ptp(depth)))
    gy, gx = np.gradient(d)
    return np.hypot(gx, gy)


def top_tiles(m: np.ndarray, frac: float) -> list[tuple[int, int]]:
    k = max(1, round(m.size * frac))
    idx = np.argsort(m, axis=None)[::-1][:k]
    return [(int(i // m.shape[1]), int(i % m.shape[1])) for i in idx]


def tile_box(gy: int, gx: int, grid: int = GRID) -> list[float]:
    return [gx / grid, gy / grid, (gx + 1) / grid, (gy + 1) / grid]


def flaw_in_tiles(region, tiles: list[tuple[int, int]], need: float = 0.5) -> bool:
    """at least `need` of the flaw box area lies inside the union of the tiles"""
    x0, y0, x1, y1 = region
    area = max(1e-9, (x1 - x0) * (y1 - y0))
    cov = 0.0
    for gy, gx in tiles:
        b = tile_box(gy, gx)
        cov += max(0.0, min(x1, b[2]) - max(x0, b[0])) * max(0.0, min(y1, b[3]) - max(y0, b[1]))
    return cov / area >= need


def peak(m: np.ndarray) -> float:
    """how much the hottest tile stands out from the image's own tiles (robust z)"""
    med = float(np.median(m))
    mad = float(np.median(np.abs(m - med))) or 1e-6
    return (float(m.max()) - med) / (1.4826 * mad)


def boxed(img_path: str, boxes: list[list[float]], out: Path) -> Path:
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    lw = max(3, im.width // 200)
    for b in boxes:
        d.rectangle([b[0] * im.width, b[1] * im.height, b[2] * im.width, b[3] * im.height], outline=(255, 0, 0), width=lw)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


def merge_boxes(tiles: list[tuple[int, int]]) -> list[list[float]]:
    """adjacent top tiles merged into connected boxes (bounding box per 4-connected group)"""
    left = set(tiles)
    out = []
    while left:
        stack = [left.pop()]
        grp = []
        while stack:
            t = stack.pop()
            grp.append(t)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u = (t[0] + dy, t[1] + dx)
                if u in left:
                    left.remove(u)
                    stack.append(u)
        ys = [t[0] for t in grp]; xs = [t[1] for t in grp]
        out.append([min(xs) / GRID, min(ys) / GRID, (max(xs) + 1) / GRID, (max(ys) + 1) / GRID])
    return out


HIGHLIGHT_NOTE = ("Image 1 shows the whole picture with red boxes drawn on it. The boxes mark areas an automatic check found unusual; "
                  "they are not part of the picture and may be harmless. Look closely inside each box first, then at the rest.")


def highlight_prompt() -> str:
    return V.neutral_prompt().replace("Image 1 shows the whole picture.", HIGHLIGHT_NOTE, 1)


def depth_maps(paths: list[str], model_dir: str, threads: int = 4) -> dict:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    torch.set_num_threads(threads)
    proc = AutoImageProcessor.from_pretrained(model_dir)
    model = AutoModelForDepthEstimation.from_pretrained(model_dir).eval()
    out = {}
    for p in paths:
        im = Image.open(p).convert("RGB")
        with torch.no_grad():
            d = model(**proc(images=im, return_tensors="pt")).predicted_depth[0].numpy()
        out[p] = d
    return out


def rank_map(path: str, subject: np.ndarray | None) -> np.ndarray:
    import vision_r13_variants as VV
    im = Image.open(path).convert("L")
    s = 384 / max(im.size)
    g = np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR), np.float32) / 255.0
    edges = VV.edge_density(g)
    if subject is None or subject.shape != g.shape:
        subject = np.ones_like(g)
    return tile_mean((VV.pct_rank(subject + 1e-6 * edges) + VV.pct_rank(edges)) / 2)


def item_maps(e: dict, outs: dict[str, str], subject: np.ndarray | None, depth: np.ndarray | None) -> dict:
    """8x8 tile maps for one image. outs: save name -> rendered file."""
    o = Image.open(e["path"]).convert("RGB")
    maps = {"rank": rank_map(e["path"], subject), "edges": None}
    import vision_r13_variants as VV
    g = np.asarray(o.convert("L").resize((384, round(384 * o.height / o.width))), np.float32) / 255.0
    maps["edges"] = tile_mean(VV.edge_density(g))
    for s in STRENGTHS:
        ch = [tile_mean(change_map(o, Image.open(outs[f"sde_{int(s * 100)}_{seed}.png"]))) for seed in SEEDS if f"sde_{int(s * 100)}_{seed}.png" in outs]
        if ch:
            maps[f"sde{int(s * 100)}"] = np.mean(ch, axis=0)
            maps[f"sde{int(s * 100)}_min"] = np.min(ch, axis=0)
    if "inp_even.png" in outs and "inp_odd.png" in outs:
        ev = tile_mean(change_map(o, Image.open(outs["inp_even.png"])))
        od = tile_mean(change_map(o, Image.open(outs["inp_odd.png"])))
        par = np.add.outer(np.arange(GRID), np.arange(GRID)) % 2
        maps["inpaint"] = np.where(par == 0, ev, od)
    if depth is not None:
        maps["depth"] = tile_mean(depth_disc(depth))
    return {k: v for k, v in maps.items() if v is not None}


class Dino:
    """DINOv2 (with registers) patch features on CPU; cosine distance per patch between two images."""

    def __init__(self, model_dir: str, threads: int = 4):
        import torch
        from transformers import AutoModel
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = AutoModel.from_pretrained(model_dir).eval()
        self.regs = int(getattr(self.model.config, "num_register_tokens", 0))

    def feats(self, im: Image.Image, long_side: int = 560) -> np.ndarray:
        s = long_side / max(im.size)
        w, h = max(14, round(im.width * s / 14) * 14), max(14, round(im.height * s / 14) * 14)
        a = np.asarray(im.convert("RGB").resize((w, h), Image.BICUBIC), np.float32) / 255.0
        a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = self.torch.from_numpy(a.transpose(2, 0, 1)[None].copy())
        with self.torch.no_grad():
            tok = self.model(pixel_values=x).last_hidden_state[0, 1 + self.regs:].numpy()
        f = tok.reshape(h // 14, w // 14, -1)
        return f / (np.linalg.norm(f, axis=2, keepdims=True) + 1e-6)

    @staticmethod
    def distance(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
        return 1.0 - (fa * fb).sum(axis=2)


def edge_map(im: Image.Image, side: int = 512) -> np.ndarray:
    import vision_r13_variants as VV
    g = _grey(im, (side, round(side * im.height / im.width)))
    return VV.edge_density(g)


ENHANCE = {"sde25": ("sde_25_101.png", "sde_25_202.png"), "sde40": ("sde_40_101.png", "sde_40_202.png"),
           "sde55": ("sde_55_101.png", "sde_55_202.png"), "up2x": ("up2x",)}


def diff_maps(e: dict, outs: dict[str, str], dino: "Dino | None") -> dict:
    """per enhancement: pixel, edge and DINO difference tile maps, each also divided by local complexity (edge density)."""
    o = Image.open(e["path"]).convert("RGB")
    eo = edge_map(o)
    cx = tile_mean(eo)
    norm = cx + float(np.median(cx)) + 1e-6
    fo = dino.feats(o) if dino else None
    maps = {}
    for name, files in ENHANCE.items():
        paths = [outs[f] for f in files if f in outs]
        if not paths:
            continue
        pix, edg, dn = [], [], []
        for p in paths:
            en = Image.open(p).convert("RGB")
            pix.append(tile_mean(change_map(o, en)))
            edg.append(tile_mean(np.abs(eo - edge_map(en))))
            if dino:
                dn.append(tile_mean(Dino.distance(fo, dino.feats(en))))
        for kind, vals in (("pix", pix), ("edge", edg), ("dino", dn)):
            if vals:
                m = np.mean(vals, axis=0)
                maps[f"{name}_{kind}"] = m
                maps[f"{name}_{kind}_n"] = m / norm
    return maps


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def summarise(rows: list[dict], maps: dict[str, dict], fracs=(0.1, 0.2, 0.3)) -> dict:
    names = sorted({k for m in maps.values() for k in m})
    res = {}
    for name in names:
        r = {}
        for f in fracs:
            cov = {"all": [0, 0]}
            for e in rows:
                if e["id"] not in maps or name not in maps[e["id"]]:
                    continue
                tiles = top_tiles(np.asarray(maps[e["id"]][name]), f)
                for fl in e["flaws"]:
                    inn = flaw_in_tiles(fl["region"], tiles)
                    for key in ("all", fl.get("class", "?")):
                        cov.setdefault(key, [0, 0]); cov[key][0] += inn; cov[key][1] += 1
            r[f"top{int(f * 100)}"] = {k: f"{v[0]}/{v[1]}" for k, v in cov.items()}
        pk_f = [peak(np.asarray(maps[e["id"]][name])) for e in rows if e["role"] == "flawed" and name in maps.get(e["id"], {})]
        pk_c = [peak(np.asarray(maps[e["id"]][name])) for e in rows if e["role"] == "clean" and name in maps.get(e["id"], {})]
        thr = float(np.median(pk_f)) if pk_f else None
        r["peak_auroc_flawed_vs_clean"] = round(auroc(pk_f, pk_c), 3) if pk_c else None
        r["clean_hot_at_flawed_median"] = f"{sum(p >= thr for p in pk_c)}/{len(pk_c)}" if thr is not None else None
        res[name] = r
    return res


UPSCALE_DENOISE = 0.35
UPSCALE_SEED = 303


def upscale_graph(items: list[tuple[str, str, int, int]], prefix: str) -> tuple[dict, dict]:
    """generative 2x hi-res pass for several images in one graph: lanczos 2x, Klein SDEdit at UPSCALE_DENOISE (text
    conditioning, 8-step schedule at 2x size), back to the original size. items: (name, prompt, w, h); LoadImage nodes
    are "L<k>" in item order."""
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "flux2"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "klein-4b-vae.safetensors"}},
        "9": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "RandomNoise", "inputs": {"noise_seed": UPSCALE_SEED}},
    }
    save = {}
    for k, (name, prompt, w, h) in enumerate(items):
        p = f"u{k}_"
        g[f"L{k}"] = {"class_type": "LoadImage", "inputs": {"image": "placeholder.png"}}
        g[p + "up"] = {"class_type": "ImageScale", "inputs": {"image": [f"L{k}", 0], "upscale_method": "lanczos", "width": 2 * w, "height": 2 * h, "crop": "disabled"}}
        g[p + "enc"] = {"class_type": "VAEEncode", "inputs": {"pixels": [p + "up", 0], "vae": ["3", 0]}}
        g[p + "txt"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": prompt}}
        g[p + "zero"] = {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": [p + "txt", 0]}}
        g[p + "guide"] = {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": [p + "txt", 0], "negative": [p + "zero", 0], "cfg": 1.0}}
        g[p + "sched"] = {"class_type": "Flux2Scheduler", "inputs": {"steps": SDE_STEPS, "width": 2 * w, "height": 2 * h}}
        g[p + "split"] = {"class_type": "SplitSigmasDenoise", "inputs": {"sigmas": [p + "sched", 0], "denoise": UPSCALE_DENOISE}}
        g[p + "samp"] = {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["8", 0], "guider": [p + "guide", 0], "sampler": ["9", 0], "sigmas": [p + "split", 1], "latent_image": [p + "enc", 0]}}
        g[p + "dec"] = {"class_type": "VAEDecode", "inputs": {"samples": [p + "samp", 0], "vae": ["3", 0]}}
        g[p + "down"] = {"class_type": "ImageScale", "inputs": {"image": [p + "dec", 0], "upscale_method": "lanczos", "width": w, "height": h, "crop": "disabled"}}
        g[p + "save"] = {"class_type": "SaveImage", "inputs": {"images": [p + "down", 0], "filename_prefix": f"{prefix}/{name}"}}
        save[f"{name}.png"] = p + "save"
    return g, save


def upscale_jobs(rows: list[dict], home: Path, out: Path, per_step: int = 11) -> dict:
    rel = lambda p: str(Path(p).resolve().relative_to(home.resolve()))  # noqa: E731
    steps = []
    for s in range(0, len(rows), per_step):
        chunk = rows[s:s + per_step]
        items = []
        for e in chunk:
            w, h = Image.open(e["path"]).size
            items.append((f"up2x_{e['id']}", e["recipe"]["job_step"]["prompt"], w, h))
        g, save = upscale_graph(items, f"r13up/{s // per_step}")
        d = out / f"upscale_{s // per_step}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "graph.api.json").write_text(json.dumps(g, indent=1))
        steps.append({"id": f"upscale_{s // per_step}", "kind": "comfygraph", "graph": rel(d / "graph.api.json"),
                      "files": [rel(e["path"]) for e in chunk], "set": {f"L{k}.image": {"file": k} for k in range(len(chunk))}, "save": save})
    return {"steps": steps}


DIFF_PROMPT = ("Image 1 is a crop of a picture. Image 2 is the same area after an automatic quality enhancement that redraws detail; "
               "the enhancement tends to redraw places where the picture is implausible. First say in one sentence what differs between "
               "image 1 and image 2. Then decide whether image 1 contains an irregularity in this area: something wrong in the original, "
               "such as a part that is extra, missing, merged, detached or wrongly shaped, broken lettering, or a hand or limb that is wrong. "
               "A difference alone is not an irregularity; style, sharpness and colour changes are not irregularities.\n"
               "Report irregularities of image 1 only, with kind one of: " + ", ".join(k for k in V.CHECKLIST if k not in ("missing_element", "wrong_element")) + ". "
               "For each give kind, image (1), box [x0,y0,x1,y1] in image 1 on a 0-1000 scale, severity (1 minor, 2 clear, 3 severe), "
               "confidence (0 to 1), evidence (one short sentence). End your reply with the JSON object {\"findings\": [...]} "
               "(an empty list if image 1 has no irregularity here); write no braces before it.")


def enh_requests(rows: list[dict], enhanced: dict[str, str], maps: dict, map_name: str, top_regions: int = 2, frac: float = 0.1,
                 tag: str = "up2x", whole: bool = True) -> list[dict]:
    """(1) the enhanced image reviewed whole with the neutral and typed prompts; (2) spot-the-difference pairs: original and
    enhanced crops of the hottest map regions (top `frac` tiles merged into boxes, padded), asked whether the original is wrong."""
    import vision_r13_prompts as P
    out = []
    for e in rows:
        en = enhanced.get(e["id"])
        if not en:
            continue
        for pid in (("neutral", "typed") if whole else ()):
            out.append({"rid": f"{e['id']}:e_{tag}:{pid}", "item": e["id"], "variant": f"e_{tag}", "prompt_id": pid,
                        "prompt": P.PROMPTS[pid], "brief": "", "images": [{"path": en}]})
        m = maps.get(e["id"], {}).get(map_name)
        if m is None:
            continue
        boxes = merge_boxes(top_tiles(np.asarray(m), frac))
        boxes.sort(key=lambda b: -float(np.asarray(m)[int(b[1] * GRID):int(np.ceil(b[3] * GRID)), int(b[0] * GRID):int(np.ceil(b[2] * GRID))].max()))
        for k, b in enumerate(boxes[:top_regions]):
            pad = 0.5 / GRID
            r = [max(0.0, b[0] - pad), max(0.0, b[1] - pad), min(1.0, b[2] + pad), min(1.0, b[3] + pad)]
            out.append({"rid": f"{e['id']}:pair_{tag}{k}:diff", "item": e["id"], "variant": f"pair_{tag}{k}", "prompt_id": "diff", "prompt": DIFF_PROMPT,
                        "brief": "", "images": [{"path": e["path"], "region": r, "crop": True}, {"path": en, "region": r, "crop": True}]})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("jobs")
    j.add_argument("--set", required=True, type=Path)
    j.add_argument("--home", required=True, type=Path)
    j.add_argument("--out", required=True, type=Path)
    j.add_argument("--job", required=True, type=Path)
    u = sub.add_parser("upscale-jobs")
    u.add_argument("--set", required=True, type=Path)
    u.add_argument("--home", required=True, type=Path)
    u.add_argument("--out", required=True, type=Path)
    u.add_argument("--job", required=True, type=Path)
    q = sub.add_parser("enh-requests")
    q.add_argument("--set", required=True, type=Path)
    q.add_argument("--maps", required=True, type=Path)
    q.add_argument("--map", required=True)
    q.add_argument("--upscale-run", required=True, type=Path)
    q.add_argument("--sde-manifest", default="", help="combined-run manifests (comma list) for SDEdit pairs")
    q.add_argument("--sde-file", default="sde_40_101.png")
    q.add_argument("--sde-map", default="sde40_edge")
    q.add_argument("--out", required=True, type=Path)
    s = sub.add_parser("analyse")
    s.add_argument("--set", required=True, type=Path)
    s.add_argument("--manifest", required=True, help="one or more combined-run manifests, comma separated")
    s.add_argument("--subjects", type=Path, help="vision_r13_variants subject cache (ID.npy)")
    s.add_argument("--depth-model")
    s.add_argument("--dino-model")
    s.add_argument("--upscale-run", type=Path, help="manifest of the generative upscale run (files up2x_ID.png)")
    s.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "enh-requests":
        ups = {p.name[len("up2x_"):-4]: str(p) for p in a.upscale_run.parent.glob("*/up2x_*.png")}
        rows, maps = V.load_set(a.set), json.loads(a.maps.read_text())
        reqs = enh_requests(rows, ups, maps, a.map)
        if a.sde_manifest:  # pairs against the SDEdit enhancement too (hot regions from its own map, no whole-image review)
            import vision_r13_gen as GEN
            sde = {i: str(d / a.sde_file) for i, d in GEN.all_dirs(a.sde_manifest).items() if (d / a.sde_file).exists()}
            reqs += enh_requests(rows, sde, maps, a.sde_map, tag=a.sde_map.split("_")[0], whole=False)
        a.out.write_text(json.dumps(reqs))
        print(json.dumps({"requests": len(reqs), "out": str(a.out)}))
    elif a.cmd == "upscale-jobs":
        job = upscale_jobs(V.load_set(a.set), a.home, a.out)
        a.job.write_text(json.dumps(job, indent=1))
        print(json.dumps({"steps": len(job["steps"]), "job": str(a.job)}))
    elif a.cmd == "analyse":
        rows = V.load_set(a.set)
        import vision_r13_gen as GEN
        dirs = GEN.all_dirs(a.manifest)
        dep = depth_maps([e["path"] for e in rows], a.depth_model) if a.depth_model else {}
        dino = Dino(a.dino_model) if a.dino_model else None
        ups = {p.name[len("up2x_"):-4]: str(p) for p in a.upscale_run.parent.glob("*/up2x_*.png")} if a.upscale_run else {}
        maps = {}
        for e in rows:
            d = dirs.get(e["id"])
            outs = {p.name: str(p) for p in d.glob("*.png")} if d else {}
            sp = a.subjects / f"{e['id']}.npy" if a.subjects else None
            subj = np.load(sp) if sp and sp.exists() else None
            m = item_maps(e, outs, subj, dep.get(e["path"]))
            if e["id"] in ups:
                outs["up2x"] = ups[e["id"]]
            m.update(diff_maps(e, outs, dino))
            maps[e["id"]] = {k: np.round(v, 5).tolist() for k, v in m.items()}
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "maps.json").write_text(json.dumps(maps))
        summ = summarise(rows, maps)
        (a.out / "maps_summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps(summ, indent=1))
    elif a.cmd == "jobs":
        job = jobs(V.load_set(a.set), a.home, a.out)
        a.job.write_text(json.dumps(job, indent=1))
        print(json.dumps({"steps": len(job["steps"]), "job": str(a.job)}))


if __name__ == "__main__":
    main()
