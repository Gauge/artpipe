"""Round 14 vision accuracy study: shared pieces (prompt cleaning, review prompts with request context, crop requests).

Prompts keep the round-12/13 output schema (kind, image, box 0-1000, severity, confidence, evidence), so every run scores
with the same strict matcher (vision_r13.finding_hits: kind, place and evidence).

Context prompts follow "see first, then compare": the model first inspects the picture on its own with the typed checklist,
and only then reads what was asked for, using it to know what each thing is meant to be (counts, intended words, parts).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
from vision_findings import CHECKS, JSON_TAIL, SCHEMA, STYLE_RULE, typed  # noqa: E402

# ---------------------------------------------------------------- prompt cleaning
_LORA = re.compile(r"<[^<>]{0,200}>")                       # <lora:name:0.6>, <hypernet:...>, embeddings in angle brackets
_WEIGHT = re.compile(r":\s*-?\d+(?:\.\d+)?\s*(?=[)\]])")    # (term:1.3) -> (term)
_SCORE = re.compile(r"\b(?:score_\d+(?:_up)?|source_\w+|rating_\w+|BREAK|masterpiece|best quality|high quality|highres|absurdres|"
                    r"newest|very aesthetic|aesthetic|amazing quality|ultra detailed|8k|4k|uhd|hdr|embedding:\S+)\b", re.I)
_EMB = re.compile(r"\b\w*(?:neg|negative|_v\d+_neg|easynegative|aidxl\w*)\b", re.I)


def clean_prompt(text: str, max_chars: int = 900) -> str:
    """subject and style terms of a generation prompt: LoRA/embedding tags, weights, score/quality tags and BREAK removed,
    brackets dropped, whitespace and commas collapsed. Negatives are never passed in."""
    t = str(text or "")
    t = _LORA.sub(" ", t)
    t = _WEIGHT.sub("", t)
    t = t.replace("\\(", "(").replace("\\)", ")")
    t = re.sub(r"[()\[\]{}]", " ", t)
    t = _SCORE.sub(" ", t)
    t = _EMB.sub(" ", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s*,\s*(,\s*)*", ", ", t)
    t = re.sub(r"\s+([.;:!?])", r"\1", t)
    t = t.strip(" ,.;")
    if len(t) > max_chars:
        cut = t[:max_chars]
        t = cut[: cut.rfind(" ")] if " " in cut else cut
    return t


# ---------------------------------------------------------------- prompts
KINDS_CTX = dict(CHECKS, wrong_element="the picture contradicts the request: a wrong count, a requested word spelt differently, a part that is not what was asked for")


def _items(checks: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in checks.items())


def typed_blind() -> str:
    """round-13 typed checklist, verbatim"""
    return typed()


def context_block(request: str = "", gen_prompt: str = "") -> str:
    parts = []
    if request:
        parts.append(f"What was asked for: {request}")
    if gen_prompt and gen_prompt.strip() != (request or "").strip():
        parts.append(f"Generation prompt (subject and style terms): {gen_prompt}")
    return "\n".join(parts)


def typed_context(request: str = "", gen_prompt: str = "") -> str:
    """see first, then compare: the checklist on the picture alone, then the request as a statement of intent."""
    ctx = context_block(request, gen_prompt)
    return ("Inspect the picture closely. Image 1 shows the whole picture.\n"
            "Step 1, look first: before reading what was asked for, work through each check in turn on the picture itself:\n"
            f"{_items(CHECKS)}\n"
            "Step 2, then compare: read what the picture was made from (below). Use it only to learn what each thing is meant to be: "
            "how many of something there should be, which words should be written, what a part or object is. Report a difference when the "
            "picture shows something the request rules out, such as a word spelt differently from the request, a wrong count, or a part that "
            "is not what was asked for. Do not report something just because you expected it from the request; report what you see in the picture. "
            "Details the request does not determine are not irregularities.\n"
            f"{ctx}\n"
            f"Kinds: {', '.join(KINDS_CTX)}.\n{SCHEMA}{STYLE_RULE}\n{JSON_TAIL}")


def typed_crop(note: str, request: str = "", gen_prompt: str = "") -> str:
    """whole picture plus one full-resolution crop; the checklist applied to the crop with the whole for context."""
    ctx = context_block(request, gen_prompt)
    cmp_ = ("\nThen compare with what the picture was made from (below), using it only to learn what each thing is meant to be "
            "(counts, intended words, what a part is); report what the picture rules out, not what you expected.\n" + ctx + "\n") if ctx else "\n"
    return ("Inspect the picture closely. Image 1 shows the whole picture. Image 2 is a zoomed full-resolution crop of part of it: "
            f"{note}. The crop's edges cut the picture; something cut by the crop edge is not an irregularity.\n"
            "Look at image 2 closely, using image 1 to see how its parts continue. Work through each check in turn:\n"
            f"{_items(CHECKS)}{cmp_}"
            f"Kinds: {', '.join(KINDS_CTX if ctx else CHECKS)}.\n{SCHEMA}{STYLE_RULE}\n{JSON_TAIL}")


# ---------------------------------------------------------------- crops
def pad_box(box, pad: float = 0.12, min_side: float = 0.0) -> list[float]:
    """0-1 box grown by `pad` of its size on each side (and to at least min_side), clipped to the image."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    x0, x1 = x0 - w * pad, x1 + w * pad
    y0, y1 = y0 - h * pad, y1 + h * pad
    if min_side:
        if x1 - x0 < min_side:
            c = (x0 + x1) / 2; x0, x1 = c - min_side / 2, c + min_side / 2
        if y1 - y0 < min_side:
            c = (y0 + y1) / 2; y0, y1 = c - min_side / 2, c + min_side / 2
    return [round(max(0.0, x0), 4), round(max(0.0, y0), 4), round(min(1.0, x1), 4), round(min(1.0, y1), 4)]


def box_area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def figure_crops(dets: list[dict], max_crops: int = 3, min_area: float = 0.01, whole_area: float = 0.8, merge_iou: float = 0.5) -> list[dict]:
    """choose up to max_crops figure crops from detections [{label, box 0-1, score}]: highest score first, drop tiny ones, drop
    near-whole-image boxes (the whole picture is image 1 already), drop boxes mostly inside a chosen one."""
    from vision_findings import iou
    out: list[dict] = []
    for d in sorted(dets, key=lambda d: -float(d.get("score", 0))):
        b = d["box"]
        a = box_area(b)
        if a < min_area:
            continue
        cb = pad_box(b, 0.12, 0.12)
        if box_area(cb) > whole_area:
            continue
        inside = False
        for o in out:
            ob = o["box"]
            ix = max(0.0, min(cb[2], ob[2]) - max(cb[0], ob[0])) * max(0.0, min(cb[3], ob[3]) - max(cb[1], ob[1]))
            if iou(cb, ob) >= merge_iou or ix >= 0.8 * box_area(cb):
                inside = True
                break
        if not inside:
            out.append({"label": d.get("label", "figure"), "box": cb, "score": d.get("score")})
        if len(out) >= max_crops:
            break
    return out


# ---------------------------------------------------------------- crop budgets (owner 2026-12-20: same budget for both sources)
def busy_windows(tiles, k: int, win: int = 4, max_iou: float = 0.25) -> list[list[float]]:
    """k crop windows of win x win cells on the r13 busy-area tile grid (G x G mean priorities), greedy by summed priority with
    overlap suppression. Every window is the same size (win/G of each side), so busy and figure crops can be compared per budget."""
    from vision_findings import iou
    g = len(tiles)
    cand = []
    for i in range(g - win + 1):
        for j in range(g - win + 1):
            s = sum(tiles[y][x] for y in range(i, i + win) for x in range(j, j + win))
            cand.append((s, [j / g, i / g, (j + win) / g, (i + win) / g]))
    cand.sort(key=lambda c: -c[0])
    out: list[list[float]] = []
    for _, b in cand:
        if all(iou(b, o) <= max_iou for o in out):
            out.append([round(v, 4) for v in b])
        if len(out) >= k:
            break
    return out


def split_box(b, overlap: float = 0.1) -> list[list[float]]:
    """two overlapping halves along the long side (top/left first)"""
    x0, y0, x1, y1 = b
    if y1 - y0 >= x1 - x0:
        m, d = (y0 + y1) / 2, (y1 - y0) * overlap / 2
        return [[x0, y0, x1, round(m + d, 4)], [x0, round(m - d, 4), x1, y1]]
    m, d = (x0 + x1) / 2, (x1 - x0) * overlap / 2
    return [[x0, y0, round(m + d, 4), y1], [round(m - d, 4), y0, x1, y1]]


def figure_budget(dets: list[dict], k: int, max_area: float = 0.45) -> list[dict]:
    """k crops from figure detections: distinct figures (figure_crops, whole-image boxes allowed) by score; a crop larger than
    max_area of the image is split in halves along its long side; then the largest crop is split until there are k crops.
    No detection gives no crops (the per-figure source does not apply to that image)."""
    figs = figure_crops(dets, max_crops=k, whole_area=1.01)
    crops: list[dict] = []
    for f in figs:
        if box_area(f["box"]) > max_area:
            crops += [{"label": f["label"], "part": True, "box": b} for b in split_box(f["box"])]
        else:
            crops.append(dict(f))
    while crops and len(crops) < k:
        i = max(range(len(crops)), key=lambda n: box_area(crops[n]["box"]))
        big = crops.pop(i)
        crops[i:i] = [{"label": big["label"], "part": True, "box": b} for b in split_box(big["box"])]
    return crops[:k]


# ---------------------------------------------------------------- native-resolution sends (owner 2026-12-20)
CAPS_MP = {"qwen4": 3.6, "qwen3-vl-4b": 2.1}


def native_tiles(w: int, h: int, cap_mp: float, overlap: float = 0.1) -> list[list[float]]:
    """regions (0-1) that each fit the model's pixel cap at native resolution: the whole image if it fits, else 2 tiles along the
    long side, else a 2x2 grid (tiles overlap by `overlap` of their size). A 2x2 tile still over the cap is sent downscaled to it."""
    cap = cap_mp * 1e6
    if w * h <= cap:
        return [[0.0, 0.0, 1.0, 1.0]]
    o = overlap / 2
    if w >= h:
        two = [[0.0, 0.0, 0.5 + o, 1.0], [0.5 - o, 0.0, 1.0, 1.0]]
    else:
        two = [[0.0, 0.0, 1.0, 0.5 + o], [0.0, 0.5 - o, 1.0, 1.0]]
    if (0.5 + o) * w * h <= cap:
        return two
    return [[x0, y0, x1, y1] for (y0, y1) in ((0.0, 0.5 + o), (0.5 - o, 1.0)) for (x0, x1) in ((0.0, 0.5 + o), (0.5 - o, 1.0))]


def typed_tile(n: int, of: int) -> str:
    """the typed checklist for one large native-resolution tile of a picture"""
    where = "Image 1 shows the whole picture." if of == 1 else (f"Image 1 is part {n} of {of} of a larger picture, at full resolution. "
                                                                 "Its edges cut the picture; something cut by the edge is not an irregularity.")
    return typed().replace("Image 1 shows the whole picture.", where, 1)
