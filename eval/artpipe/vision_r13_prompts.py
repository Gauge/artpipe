"""Round 13 phases D and E: review-prompt variants, fixation conditions and the held-out split.

Prompts keep the round-12 output schema (kind from vision_r13.CHECKLIST, image, box 0-1000, severity, confidence, evidence),
so every run scores with the same matcher.

Prompts (no hint about where or what the flaw is):
  neutral   round-12 prompt, verbatim
  typed     the same kinds, each with concrete checks (count fingers, read every word letter by letter, follow every edge)
  twopass   describe-then-judge in one call: an inventory of figures, parts and text first, then the JSON
  strict    precision-first: report only what a careful viewer would call a mistake; style and taste are not defects
Fixation conditions (hints; oracle ones use the labelled region or type, and clean controls get a decoy so suggestibility shows):
  crop      whole picture plus a zoomed crop of the flaw region (clean: of the top-ranked tile)
  region    whole picture plus a question about one box (clean: the top-ranked tile box)
  typehint  whole picture plus "it may contain a <type> defect" (clean: the type of a flawed image's flaw, rotated)
  tiles     whole picture plus the top three tiles (no oracle; the round-12 abstraction view)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402

from vision_findings import CHECKS, JSON_TAIL, SCHEMA, STYLE_RULE, typed  # noqa: E402

KINDS = list(CHECKS)


def _imgs(notes: str) -> str:
    return "Image 1 shows the whole picture." + (f" The other images are zoomed full-resolution crops of parts of it: {notes}." if notes else "")


def twopass() -> str:
    kinds = ", ".join(KINDS)
    return (f"Inspect the picture closely. {_imgs('')}\n"
            "Step 1, inventory: write short lines listing every figure, every hand (with its finger count), every limb, each distinct object and its parts, "
            "and every piece of visible text transcribed exactly as drawn.\n"
            "Step 2, judge: for each inventory line ask whether it is complete, counted right, attached right, spelled as intended and physically possible.\n"
            f"Then give the irregularities. Kinds: {kinds}.\n{SCHEMA}{STYLE_RULE}\n"
            "End your reply with the JSON object {\"findings\": [...]} (an empty list if nothing is wrong); write no braces before it.")


def strict() -> str:
    items = "\n".join(f"- {V.CHECKLIST[k]}" for k in KINDS)
    return (f"You are checking a picture before release. {_imgs('')}\n"
            f"Report only mistakes that a careful viewer would agree are mistakes and could point to, from these kinds:\n{items}\n"
            "Do not report taste, style choices, simplification, softness, or anything you are unsure is wrong; a clean picture should get an empty list.\n"
            f"{SCHEMA}{JSON_TAIL}")


PROMPTS = {"neutral": "neutral", "typed": typed(), "twopass": twopass(), "strict": strict()}


def box1000(b) -> list[int]:
    return [round(v * 1000) for v in b]


def region_prompt(box) -> str:
    return (V.neutral_prompt().replace("List every irregularity you can find",
            f"Look especially closely at the area inside box {box1000(box)} (0-1000 scale of image 1): is anything wrong there? Then list every irregularity you can find", 1))


def typehint_prompt(kind_text: str) -> str:
    return V.neutral_prompt().replace("List every irregularity you can find", f"This picture may contain a defect of this sort: {kind_text}. List every irregularity you can find", 1)


TYPE_TEXT = {"hands": "a hand with the wrong fingers", "limbs": "an extra, missing or wrongly joined limb", "face": "a distorted face",
             "anatomy": "a body part that is wrong", "parts": "a duplicated, merged or extra object part", "text": "garbled or misspelled lettering",
             "geometry": "shapes or perspective that do not connect", "physics": "something physically impossible, such as floating or unsupported parts"}


def split(rows: list[dict], seed: int = 13) -> dict:
    """stratified dev/test halves: flawed by first flaw type, clean separately."""
    rnd = random.Random(seed)
    groups: dict[str, list[str]] = {}
    for e in rows:
        g = "clean" if e["role"] == "clean" else e["flaws"][0]["type"]
        groups.setdefault(g, []).append(e["id"])
    dev, test = [], []
    for g in sorted(groups):
        ids = sorted(groups[g]); rnd.shuffle(ids)
        h = (len(ids) + 1) // 2
        dev += ids[:h]; test += ids[h:]
    return {"dev": sorted(dev), "test": sorted(test)}


def requests(rows: list[dict], variants: list[dict], prompts: list[str], fixations: list[str]) -> list[dict]:
    var = {}
    for v in variants:
        var.setdefault(v["item"], {})[v["variant"]] = v
    flawed_types = [e["flaws"][0]["type"] for e in rows if e["role"] == "flawed"]
    out = []
    for n, e in enumerate(rows):
        whole = {"path": e["path"]}
        for p in prompts:
            out.append({"rid": f"{e['id']}:orig:{p}", "item": e["id"], "variant": "orig", "prompt_id": p, "prompt": PROMPTS[p], "brief": "", "images": [whole]})
        vs = var.get(e["id"], {})
        tile1 = vs.get("tile_1")
        fl = e["flaws"][0] if e["flaws"] else None
        for fx in fixations:
            rid = f"{e['id']}:orig:fx_{fx}"
            base = {"rid": rid, "item": e["id"], "variant": "orig", "prompt_id": f"fx_{fx}", "brief": ""}
            if fx == "crop":
                c = vs.get("zoom_f0") if fl else tile1
                if not c:
                    continue
                out.append({**base, "prompt": "neutral", "images": [whole, {"path": c["path"], "region": c["region"], "note": "a zoomed crop"}]})
            elif fx == "region":
                box = fl["region"] if fl else (tile1 or {}).get("region")
                if not box:
                    continue
                out.append({**base, "prompt": region_prompt(box), "images": [whole]})
            elif fx == "typehint":
                t = fl["type"] if fl else flawed_types[n % len(flawed_types)]
                out.append({**base, "prompt": typehint_prompt(TYPE_TEXT[t]), "images": [whole]})
            elif fx == "tiles":
                ts = [vs[k] for k in ("tile_1", "tile_2", "tile_3") if k in vs]
                out.append({**base, "prompt": "neutral", "images": [whole] + [{"path": t["path"], "region": t["region"], "note": f"crop {i + 1}"} for i, t in enumerate(ts)]})
    return out


CONFIRM = ("This is a zoomed crop of a picture. Another reviewer reported an irregularity of kind {kind} inside box {box} of this crop "
           "(0-1000 scale): \"{evidence}\"\nLook closely at that area. Is the reported irregularity really there, i.e. is the picture wrong "
           "at that spot (not a matter of style, simplification or taste)? If yes, return it as one finding with kind, image (1), box "
           "[x0,y0,x1,y1] in this crop on a 0-1000 scale, severity (1 minor, 2 clear, 3 severe), confidence (0 to 1), evidence (one short "
           "sentence saying what you see). If it is not really wrong, return an empty list. Reply with JSON only: {{\"findings\": [...]}}")


def confirm_requests(rows: list[dict], looks: list[dict], tag: str) -> list[dict]:
    """one request per proposed finding: a crop around its box (padded, at least a quarter of the short side) and the claim"""
    import vision_r13_variants as VV
    from PIL import Image
    paths = {e["id"]: e["path"] for e in rows}
    out = []
    for lk in looks:
        if lk["item"] not in paths:
            continue
        w, h = Image.open(paths[lk["item"]]).size
        for k, f in enumerate(lk["findings"]):
            b = f["box"]
            crop = VV.flaw_crop(b, w, h, pad=0.6, min_frac=0.3)
            cw, ch = crop[2] - crop[0], crop[3] - crop[1]
            inner = [round(1000 * (b[0] - crop[0]) / cw), round(1000 * (b[1] - crop[1]) / ch), round(1000 * (b[2] - crop[0]) / cw), round(1000 * (b[3] - crop[1]) / ch)]
            prompt = CONFIRM.format(kind=f.get("kind", "?"), box=inner, evidence=str(f.get("evidence", "")).replace('"', "'")[:200])
            out.append({"rid": f"{lk['item']}:confirm:{tag}:{lk['variant']}:{lk['prompt']}:{k}", "item": lk["item"], "variant": f"confirm_{lk['prompt']}",
                        "prompt_id": "confirm", "prompt": prompt, "brief": "", "images": [{"path": paths[lk["item"]], "region": crop, "crop": True}],
                        "proposal": {"model": lk["model"], "variant": lk["variant"], "prompt": lk["prompt"], "index": k, "finding": f}})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, type=Path)
    ap.add_argument("--variants", required=True, type=Path)
    ap.add_argument("--prompts", default="typed,twopass,strict")
    ap.add_argument("--fixations", default="crop,region,typehint,tiles")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split-out", type=Path)
    a = ap.parse_args(argv)
    rows = V.load_set(a.set)
    reqs = requests(rows, json.loads(a.variants.read_text()), [p for p in a.prompts.split(",") if p], [f for f in a.fixations.split(",") if f])
    a.out.write_text(json.dumps(reqs))
    if a.split_out:
        a.split_out.write_text(json.dumps(split(rows), indent=1))
    print(json.dumps({"requests": len(reqs), "out": str(a.out)}))


if __name__ == "__main__":
    main()
