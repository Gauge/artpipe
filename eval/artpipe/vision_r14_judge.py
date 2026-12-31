"""Round 14: verify review findings with a yes/no judge look, and read a calibrated confidence from the answer token's logprobs.

build   one judge request per finding (exact duplicates dropped): image 1 is
        the whole picture (native up to the model's pixel cap, else downscaled as an overview), image 2 the reported area at native
        pixels (box padded to at least 15% of the picture). The prompt quotes the finding and asks for one word, yes or no.
run     think off: classifier shape (max_tokens 1, top logprobs), P(yes) = the yes forms' share of the yes and no forms in the
        next-token distribution. Think on: the answer word after full thinking (1 or 0; the Halo serves logprobs only in the
        one-token classifier shape).
score   keeps findings whose P(yes) reaches each threshold and scores them with the strict matcher (vision_r14_score), so the
        catch and false-flag rates at every threshold come from the same looks.

A judge never passes an image: it only removes findings (a filter on what a reviewer reported).

Usage:
  python -I vision_r14_judge.py build --set SET --runs RUN1.jsonl[,RUN2] --model qwen4|qwen3-vl-4b --out JUDGE_REQ.json [--ids FILE]
  python -I vision_r14_judge.py run --requests JUDGE_REQ.json --out JUDGE.jsonl (--env ENV | --url URL --model NAME) [--think] [--workers 3]
  python -I vision_r14_judge.py score --set SET --judge JUDGE.jsonl [--ids FILE] [--thresholds 0,0.3,0.5,0.7,0.9]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402
import vision_r14 as R  # noqa: E402
import vision_r14_score as S  # noqa: E402

YES = ("yes", "Yes", "YES", " yes", " Yes")
NO = ("no", "No", "NO", " no", " No")


def judge_prompt(f: dict) -> str:
    return ("Image 1 is a whole picture. Image 2 is a close-up of one area of it, at full resolution.\n"
            f"A reviewer reported this possible flaw in that area: kind \"{f.get('kind', '')}\"; \"{f.get('evidence', '')}\".\n"
            "Look carefully at image 2 first, then at image 1 for context. Is the reported flaw real and clearly visible as described: "
            "a mistake a careful viewer would point to, not the chosen style, simplification, pose, framing or deliberate fantasy?\n"
            "Answer with one word: yes or no.")


def pad_min(box, minside: float = 0.15, pad: float = 0.04):
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    for lo, hi, k in ((x0, x1, 0), (y0, y1, 1)):
        if hi - lo < minside:
            c = (lo + hi) / 2
            lo, hi = c - minside / 2, c + minside / 2
        if k == 0:
            x0, x1 = lo, hi
        else:
            y0, y1 = lo, hi
    return [round(max(0.0, x0), 4), round(max(0.0, y0), 4), round(min(1.0, x1), 4), round(min(1.0, y1), 4)]


def build(rows: list[dict], runs: list[str], model: str) -> list[dict]:
    from PIL import Image
    looks = [S.read_looks(p) for p in runs]
    cap = R.CAPS_MP[model] * 1e6
    out = []
    for e in rows:
        fs = []
        for li, lk in enumerate(looks):
            for look in lk.get(e["id"], []):
                fs += [dict(f, look=li) for f in look["findings"] if f.get("box")]
        if not fs:
            continue
        with Image.open(e["path"]) as im:
            w, h = im.size
        side = math.floor(max(w, h) * min(1.0, math.sqrt(cap / (w * h))))
        seen = set()
        for k, f in enumerate(fs):            # every finding gets its own look, so threshold 0 reproduces the reviewer's run exactly
            key = (tuple(round(v, 3) for v in f["box"]), f.get("evidence", ""))
            if key in seen:
                continue
            seen.add(key)
            box = f["box"]
            reg = pad_min(box)
            cw, ch = (reg[2] - reg[0]) * w, (reg[3] - reg[1]) * h
            cside = math.floor(max(cw, ch) * min(1.0, math.sqrt(cap / 2 / max(1.0, cw * ch))))
            out.append({"rid": f"{e['id']}:judge{k}", "item": e["id"], "variant": f"judge{k}",
                        "finding": {"kind": f.get("kind"), "box": box, "evidence": f.get("evidence", ""), "severity": f.get("severity"),
                                    "look": f["look"]},
                        "prompt": judge_prompt(f),
                        "images": [{"path": e["path"], "side": side}, {"path": e["path"], "region": reg, "crop": True, "side": cside}]})
    return out


def p_yes(choice: dict) -> tuple[float | None, str]:
    """P(yes) over the first yes/no answer token's top logprobs, and the answer word"""
    txt = (choice.get("message", {}).get("content") or "").strip()
    m = re.search(r"\b(yes|no)\b", txt.lower())
    word = m.group(1) if m else (txt.lower().strip(" .!\"'*`").split()[0] if txt else "")
    for t in ((choice.get("logprobs") or {}).get("content") or []):
        tops = {x["token"]: x["logprob"] for x in (t.get("top_logprobs") or [])}
        tops.setdefault(t["token"], t["logprob"])
        y = sum(math.exp(v) for k, v in tops.items() if k in YES)
        n = sum(math.exp(v) for k, v in tops.items() if k in NO)
        if y + n > 0 and (t["token"] in YES + NO):
            return y / (y + n), word
    return (1.0 if word.startswith("yes") else 0.0 if word.startswith("no") else None), word


def ask(ep: dict, req: dict, think: bool, max_tokens: int, timeout: int, cls_tokens: int = 1) -> dict:
    from PIL import Image
    t0 = time.time()
    urls = []
    for im in req["images"]:
        with Image.open(im["path"]) as img:
            urls.append(V.data_url(img.crop((int(im["region"][0] * img.size[0]), int(im["region"][1] * img.size[1]),
                                             int(im["region"][2] * img.size[0]), int(im["region"][3] * img.size[1])))
                                   if im.get("crop") else img, int(im["side"])))
    content = [{"type": "image_url", "image_url": {"url": u}} for u in urls] + [{"type": "text", "text": req["prompt"]}]
    body = {"model": ep["model"], "max_tokens": max_tokens, "temperature": 0.0, "messages": [{"role": "user", "content": content}]}
    if not think:     # classifier shape: one forward pass, the next-token distribution (the only logprobs the Halo serves)
        body.update(max_tokens=cls_tokens, logprobs=True, top_logprobs=10, chat_template_kwargs={"enable_thinking": False})
    h = {"Content-Type": "application/json"}
    if ep.get("key"):
        h["Authorization"] = "Bearer " + ep["key"]
    rec = {k: req[k] for k in ("rid", "item", "variant", "finding")}
    try:
        r = json.loads(urllib.request.urlopen(urllib.request.Request(ep["url"].rstrip("/") + "/chat/completions",
                                                                     data=json.dumps(body).encode(), headers=h), timeout=timeout).read())
        p, word = p_yes(r["choices"][0])
        rec.update(p_yes=p, answer=word, tokens=(r.get("usage") or {}).get("completion_tokens"), error=None if p is not None else "no answer")
    except Exception as exc:
        rec.update(p_yes=None, error=f"{type(exc).__name__}: {str(exc)[:160]}")
    rec["secs"] = round(time.time() - t0, 2)
    return rec


def run(reqs: list[dict], out: Path, ep: dict, think: bool, workers: int, max_tokens: int, timeout: int, cls_tokens: int = 1) -> dict:
    done = set()
    if out.is_file():
        done = {json.loads(x)["rid"] for x in out.read_text().splitlines() if x.strip() and not json.loads(x).get("error")}
    todo = [r for r in reqs if r["rid"] not in done]
    lock = threading.Lock()
    with ThreadPoolExecutor(workers) as ex, open(out, "a") as fh:
        for rec in ex.map(lambda q: ask(ep, q, think, max_tokens, timeout, cls_tokens), todo):
            with lock:
                fh.write(json.dumps(rec) + "\n"); fh.flush()
    return {"asked": len(todo), "out": str(out)}


def as_run(judged: list[dict], thr: float, ids: list[str]) -> str:
    """write the findings kept at a threshold as a one-look run file (vision_r13_ask format) for the scorer; every id gets a
    look, so images whose findings were all removed (or that had none) still count"""
    by: dict[str, list] = {i: [] for i in ids}
    for j in judged:
        by.setdefault(j["item"], [])
        if j.get("p_yes") is None or j["p_yes"] >= thr:      # an unanswered judge look removes nothing
            by[j["item"]].append({k: j["finding"][k] for k in ("kind", "box", "evidence", "severity")})
    fh = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    for item, fs in by.items():
        fh.write(json.dumps({"rid": f"{item}:judged", "item": item, "variant": "judged", "error": None, "findings": fs,
                             "secs": sum(j["secs"] for j in judged if j["item"] == item)}) + "\n")
    fh.close()
    return fh.name


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "run", "score"])
    ap.add_argument("--set"); ap.add_argument("--runs"); ap.add_argument("--model", default="qwen4"); ap.add_argument("--ids")
    ap.add_argument("--requests"); ap.add_argument("--out"); ap.add_argument("--env"); ap.add_argument("--url")
    ap.add_argument("--think", action="store_true"); ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=32768); ap.add_argument("--timeout", type=int, default=2400)
    ap.add_argument("--cls-tokens", type=int, default=1, help="think off: answer tokens allowed (the Halo serves logprobs only at 1; "
                    "a local model that opens with a format token needs a few); P(yes) comes from the first yes/no token")
    ap.add_argument("--judge"); ap.add_argument("--thresholds", default="0,0.1,0.3,0.5,0.7,0.9")
    a = ap.parse_args(argv)
    if a.mode == "build":
        rows = S.select(json.loads(Path(a.set).read_text()), "all", a.ids)
        reqs = build(rows, a.runs.split(","), a.model)
        Path(a.out).write_text(json.dumps(reqs, indent=1))
        print(json.dumps({"requests": len(reqs), "items": len({r["item"] for r in reqs})}))
    elif a.mode == "run":
        ep = V.endpoint(a.env) if a.env else {"url": a.url, "model": a.model or "local", "key": ""}
        if a.url:
            ep["url"] = a.url
        print(json.dumps(run(json.loads(Path(a.requests).read_text()), Path(a.out), ep, a.think, a.workers, a.max_tokens, a.timeout, a.cls_tokens)))
    else:
        rows = S.select(json.loads(Path(a.set).read_text()), "all", a.ids)
        judged = {}
        for x in Path(a.judge).read_text().splitlines():
            if x.strip():
                j = json.loads(x)
                if j["rid"] not in judged or judged[j["rid"]].get("error"):
                    judged[j["rid"]] = j
        jl = list(judged.values())
        for t in [float(x) for x in a.thresholds.split(",")]:
            p = as_run(jl, t, [r["id"] for r in rows])
            r = S.score(rows, [S.read_looks(p)], 1, 1)
            Path(p).unlink()
            print(f"P(yes) >= {t:.2f}", json.dumps({k: r[k] for k in r if k in ("caught", "major", "clean_flagged", "false_per_clean", "false_per_flawed", "by_class")}))


if __name__ == "__main__":
    main()
