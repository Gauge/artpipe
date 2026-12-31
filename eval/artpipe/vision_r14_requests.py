"""Round 14: build request files (vision_r13_ask.py format) for the r13 47-flaw set and the r14 labelled set.

  orig    --set SET --prompt blind|context          one look at the original (1024 px)
  crops   --set SET --crops CROPS.json [--context]  whole picture + one native-resolution crop per request
  native  --set SET --model qwen4|qwen3-vl-4b       native resolution up to the model's pixel cap: whole, or 2-4 large tiles
          CROPS.json: {item: [{"kind": "figure"|"busy", "label": str, "box": [x0,y0,x1,y1] 0-1}]}

A set row needs id and path; context uses "request" (the brief request) and "gen_prompt" (cleaned generation prompt), or for
the r13 set "brief" and recipe.job_step.prompt.

Usage: python -I vision_r14_requests.py orig --set set.json --prompt context --out R.json [--think]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r14 as R  # noqa: E402


def context_of(row: dict) -> tuple[str, str]:
    """(request, generation prompt) of a set row, both cleaned"""
    if "request" in row or "gen_prompt" in row:
        return R.clean_prompt(row.get("request", "")), R.clean_prompt(row.get("gen_prompt", ""))
    step = (row.get("recipe") or {}).get("job_step") or {}
    req = R.clean_prompt(row.get("brief", ""))
    gen = R.clean_prompt(step.get("prompt", "")) if step.get("prompt") else req
    return req, gen


def native_side(path: str, model: str) -> int:
    """long side that sends the image at native pixels, downscaled only to fit the model's pixel cap (never upsampled)"""
    import math
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
    return math.floor(max(w, h) * min(1.0, math.sqrt(R.CAPS_MP[model] * 1e6 / (w * h))))


def orig_requests(rows: list[dict], prompt: str, tag: str = "", native: str = "") -> list[dict]:
    """native: a model name (qwen4, qwen3-vl-4b) sends the whole image at native size up to that model's pixel cap"""
    out = []
    for e in rows:
        if prompt == "blind":
            text = R.typed_blind()
        else:
            req, gen = context_of(e)
            text = R.typed_context(req, gen)
        out.append({"rid": f"{e['id']}:orig:{prompt}{tag}", "item": e["id"], "variant": "orig", "prompt_id": prompt,
                    "prompt": text, "images": [{"path": e["path"], **({"side": native_side(e["path"], native)} if native else {})}]})
    return out


def crop_requests(rows: list[dict], crops: dict, context: bool, tag: str = "") -> list[dict]:
    out = []
    for e in rows:
        req, gen = context_of(e) if context else ("", "")
        for k, c in enumerate(crops.get(e["id"], [])):
            note = (f"part of the {c['label']}" if c.get("part") else f"the {c['label']}") if c.get("kind") == "figure" else "a busy, detailed area"
            pid = f"crop_{c.get('kind', 'crop')}" + ("_ctx" if context else "")
            out.append({"rid": f"{e['id']}:{c.get('kind', 'crop')}{k}:{pid}{tag}", "item": e["id"], "variant": f"{c.get('kind', 'crop')}{k}",
                        "prompt_id": pid, "prompt": R.typed_crop(note, req, gen),
                        "images": [{"path": e["path"]}, {"path": e["path"], "region": c["box"], "crop": True, "note": note}]})
    return out


def native_requests(rows: list[dict], model: str, tag: str = "") -> list[dict]:
    """whole image at native size if it fits the model's pixel cap, else 2-4 large native tiles (vision_r14.native_tiles)"""
    import math
    from PIL import Image
    cap = R.CAPS_MP[model]
    out = []
    for e in rows:
        with Image.open(e["path"]) as im:
            w, h = im.size
        tiles = R.native_tiles(w, h, cap)
        for n, t in enumerate(tiles):
            tw, th = (t[2] - t[0]) * w, (t[3] - t[1]) * h
            side = math.floor(max(tw, th) * min(1.0, math.sqrt(cap * 1e6 / (tw * th))))
            img = {"path": e["path"], "side": side}
            if len(tiles) > 1:
                img.update(region=t, crop=True, note=f"part {n + 1} of {len(tiles)}")
            out.append({"rid": f"{e['id']}:native{n}:{model}{tag}", "item": e["id"], "variant": f"native{n}", "prompt_id": "typed_native",
                        "prompt": R.typed_tile(n + 1, len(tiles)), "images": [img], "src_px": [w, h], "tiles": len(tiles)})
    return out


def vote_requests(rows: list[dict], n: int, native: str, tag: str = "", temperature: float = 0.6) -> list[dict]:
    """n independent thinking samples of the blind look (Qwen's thinking sampling: temperature 0.6, top-p 0.95, top-k 20, one
    seed per sample); scored with vision_r14_score --vote k (k of n looks agree) or k=1 (union)"""
    out = []
    for s in range(1, n + 1):
        for r in orig_requests(rows, "blind", tag, native):
            out.append({**r, "rid": f"{r['rid']}:s{s}", "variant": f"s{s}", "temperature": temperature, "top_p": 0.95, "top_k": 20,
                        "seed": 1400 + s})
    return out


def examples_block(examples: list[dict]) -> str:
    lines = [f"Images 2 to {len(examples) + 1} are worked examples from other pictures, shown only to calibrate what counts as an "
             "irregularity. They are not part of the picture under review: report findings for image 1 only."]
    for k, ex in enumerate(examples):
        if ex.get("findings"):
            fs = "; ".join(f"{f['kind']}: {f['evidence']} (box {f['box']})" for f in ex["findings"])
            lines.append(f"- Image {k + 2}: {fs}.")
        else:
            lines.append(f"- Image {k + 2}: no irregularities. {ex.get('why', '')}".rstrip())
    return "\n".join(lines)


def examples_requests(rows: list[dict], examples: list[dict], native: str, tag: str = "", ex_side: int = 768) -> list[dict]:
    """the blind look with worked examples (images outside the labelled set, verified at full resolution) after the picture under
    review, which stays image 1 so its boxes map as in every other arm"""
    block = examples_block(examples)
    base = R.typed_blind()
    cut = base.index("If you find nothing")
    text = base[:cut] + block + "\n" + base[cut:]
    out = []
    for r in orig_requests(rows, "blind", tag, native):
        imgs = r["images"] + [{"path": ex["path"], "side": ex_side, "note": "a worked example from another picture"} for ex in examples]
        out.append({**r, "rid": r["rid"].replace(":orig:blind", ":examples"), "variant": "examples", "prompt_id": "examples",
                    "prompt": text, "images": imgs})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["orig", "crops", "native", "vote", "examples"])
    ap.add_argument("--model", default="qwen4", help="native: pixel cap of qwen4 or qwen3-vl-4b")
    ap.add_argument("--set", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default="blind", choices=["blind", "context"])
    ap.add_argument("--crops"); ap.add_argument("--context", action="store_true")
    ap.add_argument("--native", default="", help="orig: send at native resolution up to this model's cap (qwen4 | qwen3-vl-4b)")
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--examples", help="vote/examples: JSON list of worked examples")
    ap.add_argument("--tag", default=""); ap.add_argument("--ids", help="file with one id per line (a split)")
    a = ap.parse_args(argv)
    rows = json.loads(Path(a.set).read_text())
    if isinstance(rows, dict):
        rows = rows.get("items") or list(rows.values())
    if a.ids:
        keep = {x.strip() for x in Path(a.ids).read_text().split() if x.strip()}
        rows = [r for r in rows if r["id"] in keep]
    if a.mode == "orig":
        reqs = orig_requests(rows, a.prompt, a.tag, a.native)
    elif a.mode == "vote":
        reqs = vote_requests(rows, a.samples, a.native, a.tag)
    elif a.mode == "examples":
        reqs = examples_requests(rows, json.loads(Path(a.examples).read_text()), a.native, a.tag)
    elif a.mode == "native":
        reqs = native_requests(rows, a.model, a.tag)
    else:
        reqs = crop_requests(rows, json.loads(Path(a.crops).read_text()), a.context, a.tag)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(reqs, indent=1))
    print(json.dumps({"out": a.out, "requests": len(reqs)}))


if __name__ == "__main__":
    main()
