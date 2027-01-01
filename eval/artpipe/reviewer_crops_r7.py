"""Round 7: narrow yes/no VLM questions on native-resolution crops, shown side by side with the matching reference crop.

Per (original, candidate) pair: head crop, one crop per hand, whole figure. Four questions (hair, hands, body, accessories); a pair is
flagged when any answers "differs". Backends: an OpenAI-compatible endpoint (--url/--model) or an in-process transformers model (--hf DIR).
Crops come from DWPose keypoints of the original (a general box finder would replace it for non-figure subjects: open-vocabulary detector or SAM).
Usage: make crops: python -I reviewer_crops_r7.py --home HOME --make DIR [--chars 10] [--variants 4]   (ARTPIPE_EXTRA_MODELS=models parent of detail/)
       ask:        python -I reviewer_crops_r7.py --crops DIR --out FILE.jsonl (--url U --model M | --hf DIR) [--limit N]
"""
from __future__ import annotations

import argparse, base64, io, json, os, sys, time, zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image, ImageDraw
try:
    import reviewer_tools_r7 as T  # noqa: E402   (only needed to make crops)
except Exception:
    T = None

LEAD = 'Left: the original. Right: a candidate copy. '
QUESTIONS = {
    "hair": LEAD + 'Do the two differ in hair colour or hair texture (different hue, patchy or mottled colouring)? Reply with JSON only: {"differs": true or false}',
    "hands": LEAD + 'Do the two differ in the hand (missing, a different colour, different fingers)? Reply with JSON only: {"differs": true or false}',
    "body": LEAD + 'Do the two differ in body pose or proportions (limb positions, leg length, torso length)? Reply with JSON only: {"differs": true or false}',
    "accents": LEAD + 'Is any accessory or small accent item missing or changed on the right compared with the left? Reply with JSON only: {"differs": true or false}',
}


LEAD_U = 'Left: the reference design. Right: a new render of the same character, possibly in a different pose or crop. '
QUESTIONS_U = {
    "hair": LEAD_U + 'Is the hair on the right a different colour than on the left, or patchy or mottled? Reply with JSON only: {"differs": true or false}',
    "hands": LEAD_U + 'Is the hand on the right malformed, missing fingers, or a different colour than on the left? Reply with JSON only: {"differs": true or false}',
    "body": LEAD_U + 'Does the figure on the right have distorted body proportions (limbs or torso too long or short) compared with the left? Reply with JSON only: {"differs": true or false}',
    "accents": LEAD_U + 'Is any accessory or small accent item missing or changed in colour on the right compared with the left? Reply with JSON only: {"differs": true or false}',
}


def side_by_side(a, b, box, tall):
    x0, y0, x1, y1 = box
    ca, cb = Image.fromarray(a[y0:y1, x0:x1]), Image.fromarray(b[y0:y1, x0:x1])
    s = tall / ca.height; size = (max(8, int(ca.width * s)), tall)
    ca, cb = ca.resize(size, Image.LANCZOS), cb.resize(size, Image.LANCZOS)
    out = Image.new("RGB", (size[0] * 2 + 8, tall), (255, 255, 255)); out.paste(ca, (0, 0)); out.paste(cb, (size[0] + 8, 0))
    return out


def crops(det, orig, cand):
    """{question: [side-by-side images]} for one pair (candidate registered onto the original's canvas)."""
    if orig.shape != cand.shape:
        cand = T.register(orig, cand)
    h, w = orig.shape[:2]; p = det(orig, fallback_box=(0, 0, w, h)); b = p["body"]
    H = float(np.ptp(np.nonzero(T.figure_mask(orig))[0])) or h
    out = {"body": [side_by_side(orig, cand, (0, 0, w, h), 768)], "accents": [side_by_side(orig, cand, (0, 0, w, h), 768)]}
    if "nose" in b:
        r = 0.09 * H; cx, cy = b["nose"]; bx = T.box_around([(cx - r, cy - 1.6 * r), (cx + r, cy + r)], 0, orig.shape)
        out["hair"] = [side_by_side(orig, cand, bx, 384)] if bx else []
    else:
        out["hair"] = []
    hs = []
    for key, wr in (("l_hand", "l_wrist"), ("r_hand", "r_wrist")):
        bx = T.box_around(p[key], 18, orig.shape) if p.get(key) else (T.box_around([b[wr]], 0.06 * H, orig.shape) if wr in b else None)
        if bx:
            hs.append(side_by_side(orig, cand, bx, 256))
    out["hands"] = hs
    return out


def pairs(home, chars, variants):
    V = home / "data/artpipe/validation/chars"
    cases = json.loads((V / "manifest.json").read_text())["cases"]
    seen, order = set(), []
    for c in cases:
        if c["style"] not in seen:
            seen.add(c["style"]); order.append(c)
    order += [c for c in cases if c not in order]
    for ci, c in enumerate(order[:chars]):
        orig = np.asarray(Image.open(V / c["clean_image"]).convert("RGB"))
        for bd in c["known_bad"]:
            if bd.get("applicable", True):
                yield f"{c['id']}:{bd['id']}", "bad", bd["gate"], ci, orig, np.asarray(Image.open(V / bd["image"]).convert("RGB"))
        names = ["clean_jpeg90", "clean_shift2", "clean_rescale97", "clean_noise"][:variants]
        for k, v in T.variants(V / c["clean_image"], None).items():
            if k in names:
                yield f"{c['id']}:{k}", "clean", "clean", ci, orig, np.asarray(v)


def b64(im):
    buf = io.BytesIO(); im.save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def endpoint_backend(a):
    import urllib.request
    from reviewer_bench_r7 import key_from_env
    url = a.url or os.environ["ARTPIPE_VLM_URL"]; model = a.model or os.environ["ARTPIPE_VLM_MODEL"]; key = key_from_env(a.key_env) if (not a.url or a.key_env) else ""
    def ask(prompt, im):
        body = {"model": model, "max_tokens": a.max_tokens, "temperature": 0.0,
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(im)}}, {"type": "text", "text": prompt}]}]}
        if a.nothink:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + key} if key else {})}
        r = json.loads(urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=h), timeout=a.timeout).read())
        return r["choices"][0]["message"].get("content") or ""
    return ask, lambda: {}


def hf_backend(a):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.hf); model = AutoModelForImageTextToText.from_pretrained(a.hf, dtype=torch.float16).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    def ask(prompt, im):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=a.max_tokens, do_sample=False)
        return proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return ask, lambda: {"gpu_peak_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20)}


def parse(text):
    a, b = text.find("{"), text.rfind("}")
    try:
        v = json.loads(text[a:b + 1])["differs"]
        return v if isinstance(v, bool) else str(v).strip().lower() == "true"
    except Exception:
        return None


def make(a):
    """Write the side-by-side crops once (DWPose on the CPU) so every model is asked about identical images."""
    import refpose
    det = refpose.DWPose(threads=8); d = Path(a.make); d.mkdir(parents=True, exist_ok=True); man = {}
    for pid, label, gate, ci, orig, cand in pairs(Path(a.home), a.chars, a.variants):
        files = {}
        for q, ims in crops(det, orig, cand).items():
            files[q] = []
            for k, im in enumerate(ims):
                f = f"{abs(zlib.crc32(pid.encode())) % 10 ** 9}_{q}{k}.png"; im.save(d / f); files[q].append(f)
        man[pid] = {"label": label, "gate": gate, "case_idx": ci, "crops": files}
    (d / "manifest.json").write_text(json.dumps(man))
    print(len(man), "pairs")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home"); ap.add_argument("--out")
    ap.add_argument("--url"); ap.add_argument("--model"); ap.add_argument("--key-env"); ap.add_argument("--hf")
    ap.add_argument("--make"); ap.add_argument("--crops"); ap.add_argument("--unaligned", action="store_true")
    ap.add_argument("--chars", type=int, default=10); ap.add_argument("--variants", type=int, default=4); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=48); ap.add_argument("--timeout", type=int, default=600); ap.add_argument("--nothink", action="store_true")
    a = ap.parse_args()
    if a.make:
        return make(a)
    ask, mem = hf_backend(a) if a.hf else endpoint_backend(a)
    cdir = Path(a.crops); man = json.loads((cdir / "manifest.json").read_text())
    out = Path(a.out); done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.is_file() else set(); n = 0
    with out.open("a") as fh:
        for pid, m in man.items():
            if pid in done:
                continue
            if a.limit and n >= a.limit:
                break
            n += 1; t0 = time.time(); ans = {}; err = None
            try:
                for q, files in m["crops"].items():
                    vals = [parse(ask((QUESTIONS_U if a.unaligned else QUESTIONS)[q], Image.open(cdir / f).convert("RGB"))) for f in files]
                    ans[q] = None if any(v is None for v in vals) else any(vals) if vals else False
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:80]}"
            fh.write(json.dumps({"id": pid, "label": m["label"], "gate": m["gate"], "case_idx": m["case_idx"], "answers": ans,
                                 "flag": (None if err or any(v is None for v in ans.values()) else any(ans.values())),
                                 "secs": round(time.time() - t0, 1), "error": err, **mem()}) + "\n"); fh.flush()


if __name__ == "__main__":
    main()
