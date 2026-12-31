"""Round 13: ask a vision model about a list of requests and write findings mapped back to the original image.

A request file is JSON: [{"rid": unique id, "item": image id, "variant": name, "prompt": "neutral" | text,
  "brief": optional, "images": [{"path": file, "region": [x0,y0,x1,y1] of the original in 0-1 (default whole),
  "mirror": false, "note": "what this image shows", "crop": false, "side": optional long side in px}]}]
"region" says which part of the original the file shows (files are usually cut already); with "crop": true the runner
cuts that region out of the file itself before sending (confirmation crops, spot-the-difference pairs).
The first image is the main one; findings name the image they were seen in and are mapped back to the
original's 0-1 coordinates through that image's region (and un-mirrored). Output: OUT.jsonl, one row per request,
resumable (rows without an error are kept).

Endpoint: --env FILE (KEY=VALUE, prefix --prefix, default ARTPIPE_VLM) or --url/--model for a keyless local server.
Usage: python -I vision_r13_ask.py --requests R.json --out OUT.jsonl --env data/artpipe/vlm.env --workers 2 [--side 1024]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402


from vision_findings import to_whole  # noqa: E402


def build_prompt(req: dict) -> str:
    p = req.get("prompt", "neutral")
    notes = [f"image {k + 2} is {im.get('note', 'a crop')}" for k, im in enumerate(req["images"][1:])]
    if p == "neutral":
        return V.neutral_prompt(req.get("brief", ""), notes)
    return p.replace("{notes}", "; ".join(notes)).replace("{brief}", req.get("brief", ""))


def crop_region(img, region: list):
    """the 0-1 region of an image, at native pixels"""
    w, h = img.size
    x0, y0, x1, y1 = region
    return img.crop((int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, round(x1 * w)), max(int(y0 * h) + 1, round(y1 * h))))


def run_one(ep: dict, req: dict, a) -> dict:
    from PIL import Image
    t0 = time.time()
    rec = {"rid": req["rid"], "item": req["item"], "variant": req.get("variant"), "prompt_id": req.get("prompt_id", "neutral"), "error": None}
    try:
        urls, regions, mirrors = [], [], []
        for k, im in enumerate(req["images"]):
            with Image.open(im["path"]) as img:
                side = int(im.get("side") or (a.side if k == 0 else a.tile_side))      # a request may ask for its own long side (native sends)
                urls.append(V.data_url(crop_region(img, im["region"]) if im.get("crop") else img, side))
            regions.append(im.get("region") or [0, 0, 1, 1]); mirrors.append(bool(im.get("mirror")))
        samp = {k: req[k] for k in ("seed", "top_p", "top_k", "temperature") if k in req}
        if samp:
            rec["sampling"] = dict(samp)
        txt, use = V.chat(ep, build_prompt(req), urls, a.max_tokens, a.timeout, not a.think, samp.pop("temperature", a.temperature), extra=samp)
        rec["tokens"] = use.get("completion_tokens")
        r = V.parse_any(txt)
        if r is None:
            rec["error"] = "unparsed"; rec["raw"] = txt[-400:]
        else:
            fs = []
            for x in r.get("findings", []) or []:
                if not isinstance(x, dict):
                    continue
                kind = str(x.get("kind", ""))
                fs.append({"kind": kind, "box": to_whole(x, regions, mirrors) if x.get("box") else None, "severity": x.get("severity"),
                           "confidence": x.get("confidence"), "evidence": str(x.get("evidence", ""))[:240], "image": x.get("image")})
            rec["findings"] = fs
            for key in ("verdict", "answer", "description"):
                if key in r:
                    rec[key] = r[key] if not isinstance(r[key], str) else r[key][:600]
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    rec["secs"] = round(time.time() - t0, 2)
    return rec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--env"); ap.add_argument("--prefix", default="ARTPIPE_VLM")
    ap.add_argument("--url"); ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--side", type=int, default=1024); ap.add_argument("--tile-side", type=int, default=768)
    ap.add_argument("--max-tokens", type=int, default=6000); ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--think", action="store_true"); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    ep = V.endpoint(a.env, a.prefix) if a.env else {"url": "", "model": "local", "key": ""}
    if a.url:
        ep["url"] = a.url
    if a.model:
        ep["model"] = a.model
    reqs = json.loads(Path(a.requests).read_text())
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    done.add(r["rid"])
    todo = [r for r in reqs if r["rid"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    t0 = time.time(); n_err = 0
    with out.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(lambda r: run_one(ep, r, a), todo):
            n_err += bool(rec["error"])
            fh.write(json.dumps(rec) + "\n"); fh.flush()
    print(json.dumps({"out": str(out), "asked": len(todo), "errors": n_err, "secs": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
