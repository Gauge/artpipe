"""Round 8: open-vocabulary part finder (Florence-2 phrase grounding) as the region source for non-figure-specific checks.

For each image it grounds "hair" and "hand" (any subject: swap the phrases), embeds each box crop with SigLIP, and a pair feature is the
reference-vs-candidate crop cosine plus part counts. Weights: florence-community/Florence-2-large (safetensors, MIT, native transformers code).
Usage: python -I reviewer_florence_r8.py --home HOME --jobs JOBS.json --out ROWS.json
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PHRASES = {"hair": "hair", "hand": "hand"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration, SiglipModel
    home = Path(a.home); jobs = json.loads(Path(a.jobs).read_text()); paths = sorted({j[k] for j in jobs for k in ("ref", "cand")})
    fd = home / "models/florence-2-large-r8"
    fm = Florence2ForConditionalGeneration.from_pretrained(str(fd), dtype=torch.float16).to("cuda").eval(); fp = AutoProcessor.from_pretrained(str(fd))
    sd = home / "models/siglip-so400m-patch14-384-9fdffc5"
    sm = SiglipModel.from_pretrained(str(sd), use_safetensors=True, local_files_only=True, dtype=torch.float16).eval().to("cuda"); sp = AutoProcessor.from_pretrained(str(sd), local_files_only=True)
    centre = np.array(json.loads((ROOT / "workflows/artpipe/tuning/siglip_match.json").read_text())["centre"], np.float32)
    D = {}
    for i, p in enumerate(paths):
        im = Image.open(p).convert("RGB"); d = {}
        for k, ph in PHRASES.items():
            task = "<CAPTION_TO_PHRASE_GROUNDING>"
            inp = fp(text=task + ph, images=im, return_tensors="pt").to("cuda", torch.float16)
            with torch.no_grad():
                g = fm.generate(**inp, max_new_tokens=64, num_beams=2, do_sample=False)
            res = fp.post_process_generation(fp.batch_decode(g, skip_special_tokens=False)[0], task=task, image_size=im.size)[task]
            boxes = [b for b in res.get("bboxes", []) if (b[2] - b[0]) > 12 and (b[3] - b[1]) > 12]
            d[k + "_n"] = len(boxes)
            if boxes:
                b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])); d[k + "_area"] = (b[2] - b[0]) * (b[3] - b[1]) / (im.width * im.height)
                px = sp(images=[im.crop(tuple(int(v) for v in b))], return_tensors="pt")["pixel_values"].to("cuda").half()
                with torch.no_grad():
                    f = sm.get_image_features(pixel_values=px); f = getattr(f, "pooler_output", f).float().cpu().numpy()[0] - centre
                d[k + "_emb"] = (f / (np.linalg.norm(f) + 1e-9)).tolist()
        D[p] = d
        if i % 25 == 0:
            print(i, len(paths), flush=True)
    rows = []
    for j in jobs:
        r, c = D[j["ref"]], D[j["cand"]]; row = {"id": j["id"]}
        for k in PHRASES:
            row[f"flo_{k}_lost"] = int(c[k + "_n"] < r[k + "_n"]); row[f"flo_{k}_n"] = c[k + "_n"]
            row[f"flo_{k}_cos"] = float(np.dot(r[k + "_emb"], c[k + "_emb"])) if k + "_emb" in r and k + "_emb" in c else math.nan
            row[f"flo_{k}_area"] = abs(math.log((c.get(k + "_area", 1e-3) + 1e-4) / (r.get(k + "_area", 1e-3) + 1e-4)))
        rows.append(row)
    Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
