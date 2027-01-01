"""Experiment 2, part by part: text-prompted parts (CLIPSeg RD64 refined) in reference and render, compared per part in the
abstraction views (presence, normalised colour, area share of the subject, edge density).

Parts come from the reference's item list (r12: the labelled description of the reference; r8: generic character parts), so the
same names are looked up in both images. CLIPSeg runs on CPU (352 px), a few seconds per image for all its items.

Usage: python -I parts.py build --truth TRUTH.json --set r12|r8 --maps MAPS_DIR --clipseg DIR --labels LABELS.jsonl --out ROWS.json [--threads 16]
       then views.py --eval ROWS.json (same row format, measures in "m")
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import views as V  # noqa: E402

GENERIC = ["hair", "face", "hands", "shirt or jacket", "trousers or skirt", "shoes or boots", "belt", "hat or helmet", "bag or weapon"]


class Seg:
    def __init__(self, folder, threads):
        import torch
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor
        torch.set_num_threads(threads)
        self.torch = torch
        self.proc = CLIPSegProcessor.from_pretrained(folder, local_files_only=True)
        self.model = CLIPSegForImageSegmentation.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()

    def __call__(self, rgb, items, size):
        img = Image.fromarray(rgb)
        with self.torch.inference_mode():
            inp = self.proc(text=items, images=[img] * len(items), padding=True, return_tensors="pt")
            logits = self.model(**inp).logits
        p = self.torch.sigmoid(logits).reshape(len(items), *logits.shape[-2:]).numpy()
        import cv2
        return np.stack([cv2.resize(x, size, interpolation=cv2.INTER_LINEAR) for x in p])


def part_feats(F, probs):
    """Per item: presence (max prob inside the subject), mask, area share, normalised mean colour and chroma histogram."""
    out = []
    m = F["mask"]; sub_area = max(1.0, float(m.sum()))
    for p in probs:
        pm = p * m
        pres = float(np.percentile(pm[m], 99)) if m.any() else 0.0
        thr = max(0.25, 0.5 * pres)
        mk = (pm >= thr)
        n = int(mk.sum())
        col = F["labn"][mk] if n >= 20 else None
        edges = float((F["edges"] & mk).sum() / max(1.0, math.sqrt(n))) if n >= 20 else None
        out.append({"pres": pres, "area": n / sub_area, "col": None if col is None else np.median(col, 0), "cols": col, "edges": edges})
    return out


def pair_parts(R, C, PR, PC):
    m = {}
    drops, cold, areas, edg, hists = [], [], [], [], []
    for a, b in zip(PR, PC):
        if a["pres"] < 0.3:
            continue                      # the reference itself does not show this item clearly
        drops.append(a["pres"] - b["pres"])
        if a["col"] is not None and b["col"] is not None:
            cold.append(float(np.linalg.norm((a["col"] - b["col"])[1:])))   # chroma only: lighting moves L
            cen, _ = V.kmeans(V.sub(a["cols"], 2000), 4)
            hists.append(V.tv(V.hist_over(V.sub(a["cols"], 2000), cen), V.hist_over(V.sub(b["cols"], 2000), cen)))
            areas.append(abs(math.log((b["area"] + 0.003) / (a["area"] + 0.003))))
            if a["edges"] is not None and b["edges"] is not None:
                edg.append(abs(math.log((b["edges"] + 0.05) / (a["edges"] + 0.05))))
    m["part_presence_drop"] = max(drops) if drops else None
    m["part_chroma_max"] = max(cold) if cold else None
    m["part_hist_max"] = max(hists) if hists else None
    m["part_area_max"] = max(areas) if areas else None
    m["part_edges_max"] = max(edg) if edg else None
    m["part_n"] = len(drops)
    return m


def build(a):
    truth = json.loads(Path(a.truth).read_text())
    items_of = {}
    for l in open(a.labels):
        r = json.loads(l)
        if r["role"] == "reference":
            items_of[r["family"]] = [s[:70] for s in r["description"]["items"]][:10]
    seg = Seg(a.clipseg, a.threads)
    maps = Path(a.maps)
    cache = {}
    rows = []
    for i, t in enumerate(truth):
        if a.set == "r12":
            rk, ck, fam = Path(t["ref"]).stem, t["id"], Path(t["ref"]).stem
            items = items_of.get(fam) or GENERIC
        else:
            rk, ck = "r8ref__" + Path(t["ref"]).stem, "r8__" + t["id"].replace(":", "__")
            items = GENERIC
        def get(key, path):
            if key not in cache:
                F = V.image_feats(path, maps / f"{key}.npz")
                h, w = F["mask"].shape
                F["parts"] = part_feats(F, seg(F["rgb"], items, (w, h)))
                cache[key] = F
            return cache[key]
        R, C = get(rk, t["ref"]), get(ck, t["cand"])
        pm = pair_parts(R, C, R["parts"], C["parts"])
        rows.append({k: t[k] for k in ("id", "style", "subject", "cond", "defect", "kinds", "gate", "plant")} | {"m": pm})
        cache.pop(ck, None)
        if i % 20 == 0:
            print(i, len(truth), flush=True)
    Path(a.out).write_text(json.dumps(rows))
    print("rows", len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("--truth"); ap.add_argument("--set", default="r12"); ap.add_argument("--maps"); ap.add_argument("--clipseg")
    ap.add_argument("--labels"); ap.add_argument("--out"); ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    build(a)


if __name__ == "__main__":
    main()
