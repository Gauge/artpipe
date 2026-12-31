"""Round 13 vision study: shared pieces (set file, endpoint client, the round-12 review prompt, finding matching).

The real-flaw set is a JSON list (output/tuning/r13/set.json, built by vision_r13_set.py). Each entry:
  id, source (r12_broad | r12_new | civitai_repro), path, role (flawed | clean), style, subject, recipe {...},
  flaws: [{region: [x0,y0,x1,y1] in 0-1 of the image, type, severity (major|minor), note}], verified (who looked).

Endpoints come from an env file (KEY=VALUE lines: *_URL, *_MODEL, *_KEY_FILE, optional *_KEY_PATH as a dot path inside a JSON
key file). The key is read from its file only to send a request; it is never printed, logged or written.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
from vision_findings import centre_in, iou, parse_any  # noqa: E402

# ---------------------------------------------------------------- flaw types
TYPES = ("hands", "limbs", "face", "anatomy", "parts", "text", "geometry", "physics")
# round-12 checklist kinds -> r13 types they can confirm
KIND_TYPES = {
    "hands_fingers": {"hands", "anatomy", "limbs"},
    "limbs_body": {"limbs", "anatomy", "hands", "parts"},
    "face": {"face", "anatomy"},
    "artifact": {"parts", "geometry", "text"},
    "geometry_perspective": {"geometry", "physics", "parts"},
    "texture_pattern": {"geometry", "parts"},
    "merged_or_duplicated_parts": {"parts", "limbs", "anatomy", "hands", "geometry", "physics"},
    "lettering": {"text"},
    "missing_element": {"parts", "limbs", "anatomy"},
    "wrong_element": {"parts", "limbs", "anatomy", "text"},
}

# ---------------------------------------------------------------- round-12 neutral prompt
CHECKLIST = {
    "hands_fingers": "hands_fingers (wrong number, length or joining of fingers; hands merged with objects)",
    "limbs_body": "limbs_body (extra, missing, bent or merged arms, legs or body parts)",
    "face": "face (misplaced, asymmetric or distorted eyes, nose, mouth or ears)",
    "artifact": "artifact (smears, blotches, noise, broken edges, stray marks)",
    "geometry_perspective": "geometry_perspective (impossible shapes, warped or inconsistent perspective, parts that do not connect)",
    "texture_pattern": "texture_pattern (repeating or tiling patterns that break, melted or inconsistent texture)",
    "merged_or_duplicated_parts": "merged_or_duplicated_parts (objects fused together, duplicated or floating parts)",
    "lettering": "lettering (misspelled, garbled, cut-off or missing letters)",
    "missing_element": "missing_element (something the brief states that is not in the image)",
    "wrong_element": "wrong_element (something that contradicts the brief, such as a wrong count or wrong object)",
}
RULES = ("Not irregularities: colour shifts that follow from the scene lighting; details the brief does not determine; the chosen style, pose, angle, framing or background. "
         "Report missing_element or wrong_element only when the brief states something that the image lacks or contradicts.")


def neutral_prompt(brief: str = "", crop_notes: list[str] | None = None, order: list[str] | None = None) -> str:
    """the round-12 no-reference prompt, verbatim, so r12 results and r13 results compare."""
    order = order or [k for k in CHECKLIST if brief or k not in ("missing_element", "wrong_element")]
    items = "\n".join(f"- {CHECKLIST[k]}" for k in order)
    crop_notes = crop_notes or []
    imgs = "Image 1 shows the whole picture." + (" The other images are zoomed full-resolution crops of parts of it: " + "; ".join(crop_notes) + "." if crop_notes else "")
    b = f"\nBrief the picture was made from: {brief}" if brief else ""
    return (f"Inspect the picture closely. {imgs}{b}\nList every irregularity you can find, checking each of these in turn:\n{items}\n"
            "For each irregularity give: kind (a name from the list), image (the number of the image where you see it), box [x0,y0,x1,y1] in that image on a 0-1000 scale, "
            "severity (1 minor, 2 clear, 3 severe), confidence (0 to 1), evidence (one short sentence saying what you see).\n"
            f"{RULES}\nIf you find nothing, return an empty list. Reply with JSON only: {{\"findings\": [{{\"kind\": \"...\", \"image\": 1, \"box\": [0,0,0,0], \"severity\": 1, \"confidence\": 0.5, \"evidence\": \"...\"}}]}}")


# ---------------------------------------------------------------- endpoint
def read_env(path: str | Path) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def endpoint(env_file: str | Path, prefix: str = "ARTPIPE_VLM") -> dict:
    """{url, model, key} from an env file. Artpipe's own client resolves the key; nothing here opens a key file."""
    import vlm_client

    e = read_env(env_file)
    names = ("URL", "MODEL", "KEY_FILE", "KEY_PATH")
    before = {f"ARTPIPE_VLM_{n}": os.environ.pop(f"ARTPIPE_VLM_{n}", None) for n in names}
    try:
        os.environ.update({f"ARTPIPE_VLM_{n}": e[f"{prefix}_{n}"] for n in names if e.get(f"{prefix}_{n}")})
        key = vlm_client.key("vision") if e.get(f"{prefix}_KEY_FILE") else ""
    finally:
        for name, value in before.items():
            os.environ.pop(name, None)
            if value is not None:
                os.environ[name] = value
    return {"url": e.get(f"{prefix}_URL", ""), "model": e.get(f"{prefix}_MODEL", ""), "key": key}


def data_url(img, side: int) -> str:
    im = img.copy()
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def chat(ep: dict, prompt: str, images: list[str], max_tokens: int = 8000, timeout: int = 1800, nothink: bool = True, temperature: float = 0.0,
         extra: dict | None = None) -> tuple[str, dict]:
    """one chat completion; `extra` adds sampling fields (seed, top_p, top_k) to the request body."""
    content = [{"type": "image_url", "image_url": {"url": u}} for u in images] + [{"type": "text", "text": prompt}]
    body = {"model": ep["model"], "max_tokens": max_tokens, "temperature": temperature, "messages": [{"role": "user", "content": content}]}
    body.update(extra or {})
    if nothink:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    h = {"Content-Type": "application/json"}
    if ep.get("key"):
        h["Authorization"] = "Bearer " + ep["key"]
    req = urllib.request.Request(ep["url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=h)
    last = None
    for attempt in range(3):
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
            return (r["choices"][0]["message"].get("content") or ""), r.get("usage", {})
        except Exception as exc:          # transient: busy server, dropped tunnel
            last = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{type(last).__name__}: {str(last)[:120]}")


# ---------------------------------------------------------------- geometry and matching (boxes in 0-1 of the whole image)
def near(a, b, pad: float = 0.03) -> bool:
    """overlap or one centre inside the other (with a small pad for tight boxes on small flaws)."""
    bp = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad]
    ap = [a[0] - pad, a[1] - pad, a[2] + pad, a[3] + pad]
    return iou(a, b) >= 0.05 or centre_in(a, bp) or centre_in(b, ap)


TEXT_CUES = [("text", "letter", "spell", "word", "label", "garbl", "illegib", "writ", "script", "glyph", "character", "numer", "digit", "price",
              "title", "font", "logo", "plate", "caption", "symbol", "scribbl", "badge", "nonsens", "gibberish")]


TEXT_NOT = ("backward", "mirror", "revers")       # a mirrored view reads backwards; that is not a lettering flaw


def evidence_ok(f: dict, flaw: dict) -> bool:
    """the finding's evidence names the flaw: each cue group (a tuple of word stems) has a stem in the evidence text.
    Cues come from the set (per flaw); text flaws fall back to TEXT_CUES; a flaw without cues accepts any evidence."""
    cues = flaw.get("cues") or (TEXT_CUES if flaw["type"] == "text" else [])
    ev = str(f.get("evidence", "")).lower()
    if flaw["type"] == "text" and any(s in ev for s in TEXT_NOT):
        return False
    return all(any(s in ev for s in group) for group in cues)


def finding_hits(f: dict, flaw: dict, loose_kind: bool = False, evidence: bool = True) -> bool:
    """a model finding confirms a labelled flaw: compatible kind (unless loose), its box near the flaw region and (unless
    evidence=False) its evidence naming the flaw. A finding without a box never counts (location is part of finding a flaw).
    Location and kind alone credit wrong-reason findings (a "watercolour smears" box over a misspelt label)."""
    if not f.get("box"):
        return False
    if not loose_kind and flaw["type"] not in KIND_TYPES.get(f.get("kind", ""), set()):
        return False
    if evidence and not evidence_ok(f, flaw):
        return False
    return near(f["box"], flaw["region"])


def load_set(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text())
