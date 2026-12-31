"""Round 14: figure detections for per-figure crops (SAM 3 text prompts through artpipe's segment block, one engine load).

SAM 3 finds each vocabulary phrase (person, animal, creature, robot, vehicle by default) and returns one box per phrase found;
several instances of a phrase share a box. The segment block takes its own GPU ticket at the given priority.

Run with the ML interpreter (comfyui/.venv/bin/python -I). Output: {item id: [{"label", "box" 0-1, "score"}]}.
Usage: PY -I vision_r14_figs.py --set SET.json --out figs.json --work DIR [--vocab person,animal,...] [--priority 1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

VOCAB = ("person", "animal", "creature", "robot", "vehicle")


def boxes(doc: dict) -> list[dict]:
    w, h = doc["size"]
    out = []
    for p in doc.get("parts", []):
        if p.get("found") and p.get("box"):
            x0, y0, x1, y1 = p["box"]
            out.append({"label": p["name"], "box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                        "score": p.get("confidence")})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--vocab", default=",".join(VOCAB)); ap.add_argument("--priority", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=60)
    a = ap.parse_args(argv)
    import segment
    rows = json.loads(Path(a.set).read_text())
    out_p = Path(a.out)
    res = json.loads(out_p.read_text()) if out_p.is_file() else {}
    todo = [r for r in rows if r["id"] not in res]
    vocab = [v.strip() for v in a.vocab.split(",") if v.strip()]
    for k in range(0, len(todo), a.chunk):
        part = todo[k:k + a.chunk]
        batch = [{"image": r["path"], "out": str(Path(a.work) / r["id"]), "vocabulary": vocab} for r in part]
        docs = segment.segment_batch(batch, engine="sam3", device="cuda", priority=a.priority)
        for r, doc in zip(part, docs):
            res[r["id"]] = boxes(doc) if isinstance(doc, dict) and doc.get("size") else []
        out_p.write_text(json.dumps(res, indent=1))
        print(json.dumps({"done": len(res), "of": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
