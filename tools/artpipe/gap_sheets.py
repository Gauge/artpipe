"""Contact sheets of rated-safe corpus images for a visual look.

    python gap_sheets.py clusters [--per 4] [--cols 8]    # sheets/clusters_NN.jpg: one row per cluster, nearest-to-centroid first
    python gap_sheets.py pairs [--per 12]                 # sheets/pairs_NN.jpg: original | our render, with engine and cluster
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

from PIL import Image, ImageDraw

import gap_embed

T = 208  # thumbnail box


def thumb(path: Path) -> Image.Image:
    im = Image.open(path)
    im.seek(0)
    im = im.convert("RGB")
    im.thumbnail((T, T))
    box = Image.new("RGB", (T, T), (30, 30, 30))
    box.paste(im, ((T - im.width) // 2, (T - im.height) // 2))
    return box


def cmd_clusters(root: Path, per: int, cols: int) -> None:
    cl = json.loads((root / "clusters.json").read_text())
    files = {json.loads(line)["id"]: json.loads(line)["file"] for line in (root / "corpus.jsonl").read_text().splitlines()}
    out = root / "sheets"
    out.mkdir(exist_ok=True)
    clusters = cl["clusters"]
    for s in range(0, len(clusters), per):
        group = clusters[s:s + per]
        sheet = Image.new("RGB", (cols * T, len(group) * (T + 16)), (0, 0, 0))
        d = ImageDraw.Draw(sheet)
        for r, c in enumerate(group):
            y = r * (T + 16)
            d.text((4, y + 2), f"cluster {c['cluster']}  n={c['n']}  families {[f for f, _ in c['families'][:3]]}  words {c['words'][:6]}", fill=(255, 255, 0))
            ids = c["near_ids"][:cols - 2] + c["heavy_ids"][:2]
            for i, iid in enumerate(ids[:cols]):
                sheet.paste(thumb(root / files[iid]), (i * T, y + 16))
        sheet.save(out / f"clusters_{s // per:02d}.jpg", quality=82)
    print(len(clusters), "clusters ->", out)


def cmd_pairs(root: Path, per: int) -> None:
    sc = json.loads((root / "repro_scores.json").read_text())["rows"]
    files = {json.loads(line)["id"]: json.loads(line)["file"] for line in (root / "corpus.jsonl").read_text().splitlines()}
    out = root / "sheets"
    out.mkdir(exist_ok=True)
    cols = 3
    for s in range(0, len(sc), per):
        group = sc[s:s + per]
        rows = (len(group) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (2 * T + 6), rows * (T + 16)), (0, 0, 0))
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(group):
            x, y = (i % cols) * (2 * T + 6), (i // cols) * (T + 16)
            d.text((x + 2, y + 2), f"{r['id']} c{r['cluster']} {r['engine']} sim={r['sim']:.2f} nn={r['sim_vs_cluster']:.2f}", fill=(255, 255, 0))
            sheet.paste(thumb(root / files[r["id"]]), (x, y + 16))
            if r.get("render"):
                sheet.paste(thumb(Path(r["render"])), (x + T, y + 16))
        sheet.save(out / f"pairs_{s // per:02d}.jpg", quality=82)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["clusters", "pairs"])
    ap.add_argument("--root", default=gap_embed.DEFAULT_ROOT)
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--cols", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.root)
    cmd_clusters(root, a.per, a.cols) if a.cmd == "clusters" else cmd_pairs(root, a.per)


if __name__ == "__main__":
    main()
