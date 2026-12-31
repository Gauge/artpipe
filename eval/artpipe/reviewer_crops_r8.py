"""Round 8: side-by-side crops for UNALIGNED pairs (each side cropped with its own keypoints), from checks' descriptors.
Writes DIR/manifest.json in the format reviewer_crops_r7 asks (use `--unaligned` there for the matching wording).
Usage: python -I reviewer_crops_r8.py --desc DESC.json --jobs JOBS.json --out DIR
"""
import argparse, json, sys, zlib
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reviewer_checks_r8 import dec  # noqa: E402


def pair_img(a, b, tall):
    ca, cb = a.resize((max(8, int(a.width * tall / a.height)), tall), Image.LANCZOS), b.resize((max(8, int(b.width * tall / b.height)), tall), Image.LANCZOS)
    out = Image.new("RGB", (ca.width + cb.width + 8, tall), (255, 255, 255)); out.paste(ca, (0, 0)); out.paste(cb, (ca.width + 8, 0)); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--desc", required=True); ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    D = json.loads(Path(a.desc).read_text(), object_hook=dec)["desc"]; jobs = json.loads(Path(a.jobs).read_text()); d = Path(a.out); d.mkdir(parents=True, exist_ok=True); man = {}
    cache = {}
    def img(p):
        if p not in cache:
            cache.clear(); cache[p] = Image.open(p).convert("RGB")
        return cache[p]
    for j in jobs:
        r, c = D[j["ref"]], D[j["cand"]]; ri, ci = Image.open(j["ref"]).convert("RGB"), Image.open(j["cand"]).convert("RGB"); files = {}
        files["body"] = [pair_img(ri, ci, 768)]; files["accents"] = [pair_img(ri, ci, 768)]
        files["hair"] = [pair_img(ri.crop(r["head_box"]), ci.crop(c["head_box"]), 384)] if "head_box" in r and "head_box" in c else []
        files["hands"] = [pair_img(ri.crop(r["hands"][0]["box"]), ci.crop(c["hands"][0]["box"]), 256)] if r["hands"] and c["hands"] else []
        names = {}
        for q, ims in files.items():
            names[q] = []
            for k, im in enumerate(ims):
                f = f"{zlib.crc32(j['id'].encode())}_{q}{k}.png"; im.save(d / f); names[q].append(f)
        man[j["id"]] = {"label": j["label"], "gate": j["gate"], "case_idx": j["case_idx"], "crops": names}
    (d / "manifest.json").write_text(json.dumps(man)); print(len(man))


if __name__ == "__main__":
    main()
