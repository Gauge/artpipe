"""Round 6 reviewer bench (images downscaled to 640 px: latency on the shared endpoint): does a vision reviewer catch planted defects the automatic gates miss, at <= 10% false fails?

Pairs (original, candidate): candidate = a planted known-bad of a validation character (pose, proportions, hands, hair, accents),
or a clean candidate (the original, re-saved as JPEG q90). The reviewer (`vlm_client`, role `vision`) sees both images and answers
{"defect": bool, "kind": text}. Reported per defect gate and severity: share flagged; and the share of clean candidates flagged.
Automatic gates on the same pairs (`tune_metrics`: render health, DINOv3 cosine >= 0.42, Oklab distance <= 0.34) show what they miss.
Rule to ship: catch >= 0.90 on planted defects at false-fail <= 0.10. Results append to a JSON-lines file, so a run resumes.
Usage: python -I eval/artpipe/reviewer_bench_r6.py --home HOME --out FILE [--chars N] [--clean N]
Endpoint settings come from the environment (ARTPIPE_VLM_*; keys by reference only).
"""
from __future__ import annotations

import argparse, io, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

PROMPT = ("Image 1 is the original. Image 2 is a candidate copy of it. Does image 2 show any visible defect relative to image 1: "
          "changed pose, distorted proportions, altered or missing hands, changed colours, mottled hair, missing or changed accessories? "
          'Reply with JSON only: {"defect": true or false, "kind": "short text"}')


SINGLE = ("Look at this character image. Does it show any visible defect: distorted body proportions, a changed or unnatural pose, "
          "altered, malformed or missing hands, mottled or blotchy hair colour, or missing or mismatched accessories? "
          'Reply with JSON only: {"defect": true or false, "kind": "short text"}')


def pick_cases(home: Path, n: int):
    V = home / "data/artpipe/validation/chars"
    cases = json.loads((V / "manifest.json").read_text())["cases"]
    seen, order = set(), []
    for c in cases:
        if c["style"] not in seen:
            seen.add(c["style"]); order.append(c)
    order += [c for c in cases if c not in order]
    return V, order[:n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["pair", "single"], default="pair"); ap.add_argument("--chars", type=int, default=6); ap.add_argument("--clean", type=int, default=16); a = ap.parse_args()
    import vlm_client
    from PIL import Image
    home = Path(a.home); V, cases = pick_cases(home, a.chars)
    out = Path(a.out); done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.is_file() else set()
    tmp = Path(a.out).with_suffix(".jpg_dir"); tmp.mkdir(exist_ok=True)
    jobs = []
    for c in cases:
        orig = V / c["clean_image"]
        for b in c["known_bad"]:
            if b.get("applicable", True):
                jobs.append({"id": f"{c['id']}:{b['id']}", "case": c["id"], "style": c["style"], "orig": orig, "cand": V / b["image"], "label": "bad", "gate": b["gate"], "severity": b["severity"]})
    for c in (cases * 3)[: a.clean]:
        jp = tmp / f"{c['id']}_{len([j for j in jobs if j['label'] == 'clean'])}.jpg"
        with Image.open(V / c["clean_image"]) as im:
            im.convert("RGB").save(jp, quality=90) if a.mode == "pair" else im.convert("RGB").save(jp.with_suffix(".png"))
        if a.mode == "single":
            jp = jp.with_suffix(".png")
        jobs.append({"id": f"{c['id']}:clean{jp.stem[-2:]}", "case": c["id"], "style": c["style"], "orig": V / c["clean_image"], "cand": jp, "label": "clean", "gate": "clean", "severity": ""})
    with out.open("a") as fh:
        for j in jobs:
            if j["id"] in done:
                continue
            try:
                thumbs = []
                for k, src in enumerate((j["orig"], j["cand"]) if a.mode == "pair" else (j["cand"],)):
                    t = tmp / f"{abs(hash(str(src)))}_{k}.png"
                    if not t.is_file():
                        with Image.open(src) as im:
                            im = im.convert("RGB"); im.thumbnail((640, 640)); im.save(t)
                    thumbs.append(str(t))
                r = vlm_client.ask_json(PROMPT if a.mode == "pair" else SINGLE, thumbs, max_tokens=4000, cache=True)
                flag = bool(r.get("defect")) if isinstance(r, dict) else None
                kind = str(r.get("kind", ""))[:120] if isinstance(r, dict) else ""
            except Exception as e:  # recorded, never hidden
                flag, kind = None, f"error: {type(e).__name__}"
            fh.write(json.dumps({**{k: v for k, v in j.items() if k not in ("orig", "cand")}, "flag": flag, "kind": kind}) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
