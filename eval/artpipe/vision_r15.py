"""Round 15: which local vision setup should review pictures, measured on agreed flaw labels.

  build  request file: whole picture (--mode whole), whole picture plus one native crop per request (--mode crops --crops C.json),
         each with an optional generation prompt (--context), sampled --samples times
  ask    stateless requests to an OpenAI-style endpoint; every answer is written the moment it arrives, a restart asks only the rest
  score  regimes NAME=RUN[,RUN...][@VOTE] against the labels, with and without lettering, with bootstrap ranges over pictures

The prompt is deliberately short: find the flaws, type and box. Thinking is never capped: the token limit is far above any
real answer, and an answer that hits it is an error, not a clean picture.

A finding matches a label by same type and overlap 0.2 or half of the smaller box,
neighbouring types at 0.4. Findings on a place only one labeller marked count neither way. Unanswered pictures are listed, never clean.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_r13 as V  # noqa: E402
import vision_r14 as R14  # noqa: E402
from vision_r13_ask import crop_region  # noqa: E402
from vision_r14_score import wilson  # noqa: E402

RELATED = {frozenset(p) for p in (("hands", "limbs"), ("hands", "anatomy"), ("limbs", "anatomy"), ("face", "anatomy"),
                                  ("parts", "artifact"), ("parts", "geometry"), ("geometry", "physics"))}


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / s if s > 0 else 0.0


def same_flaw(a, b):
    if a["type"] == b["type"]:
        return _iou(a["box"], b["box"]) >= 0.2 or _inside(a["box"], b["box"]) >= 0.5
    return frozenset((a["type"], b["type"])) in RELATED and _iou(a["box"], b["box"]) >= 0.4

TYPES = ("text", "hands", "face", "limbs", "anatomy", "parts", "geometry", "physics", "artifact")
CAPS_MP = {"qwen4": 3.6, "qwen3-vl-4b": 2.1, "gemma4-31b": 3.6, "glm46v": 3.6}
MAX_TOKENS = 131072
ASK = "Find the flaws in this picture."
ANY = "Does this picture have any flaws? Many pictures have none."
CROP = "Image 1 is the whole picture. Image 2 is a close-up of part of it. Find the flaws in image 2."
CROP_ANY = "Image 1 is the whole picture. Image 2 is a close-up of part of it. Does image 2 show any flaws? Many pictures have none."
JUDGE = ("Image 1 is the whole picture. Image 2 is a close-up of part of it. Someone says image 2 shows this flaw: %s: %s.\n"
         'Look closely. Is it really a flaw? Reply with JSON only: {"flaw": true} or {"flaw": false}.')
TAIL = ('\nReply with JSON only: {"flaws": [{"type": "' + "|".join(TYPES) + '", "box": [x1, y1, x2, y2], "note": "a few words"}]}. '
        'Box values run from 0 to 1000 across %s. If there are no flaws, reply {"flaws": []}.')


# ---------------------------------------------------------------- requests
OBVIOUS = ('"note": "a few words"', '"note": "a few words", "obvious": 1 to 10')


def prompt(crop: bool = False, context: str = "", first: str = ASK, obvious: bool = False) -> str:
    ctx = f"\nIt was made from this prompt: {context}" if context else ""
    tail = TAIL.replace(*OBVIOUS) if obvious else TAIL
    return ((CROP_ANY if first == ANY else CROP) if crop else first) + ctx + tail % ("image 2" if crop else "the picture")


def native_side(size, model: str) -> int:
    """long side at native pixels, reduced only to fit the model's pixel cap"""
    w, h = size
    return math.floor(max(w, h) * min(1.0, math.sqrt(CAPS_MP[model] * 1e6 / (w * h))))


def build(rows: list[dict], model: str, samples: int = 1, crops: dict | None = None, context: bool = False, first: str = ASK,
          obvious: bool = False) -> list[dict]:
    """samples come in rounds, so the first round over all pictures is a complete single look"""
    out = []
    for s in range(1, samples + 1):
        for e in rows:
            ctx = R14.clean_prompt(e.get("gen_prompt") or e.get("request") or "") if context else ""
            whole = {"path": e["path"], "side": native_side(e["size"], model)}
            tag = ("ctx" if context else "blind") + f":s{s}"
            if crops is None:
                out.append({"rid": f"{e['id']}:whole:{tag}", "item": e["id"], "look": "whole", "sample": s, "seed": 1500 + s,
                            "prompt": prompt(context=ctx, first=first, obvious=obvious), "images": [whole]})
                continue
            for k, box in enumerate(crops.get(e["id"], [])):
                size = ((box[2] - box[0]) * e["size"][0], (box[3] - box[1]) * e["size"][1])
                out.append({"rid": f"{e['id']}:crop{k}:{tag}", "item": e["id"], "look": f"crop{k}", "sample": s, "seed": 1500 + s,
                            "prompt": prompt(True, ctx, first, obvious), "images": [whole, {"path": e["path"], "region": box, "side": native_side(size, model)}]})
    return out


def judge_requests(rows: list[dict], run: dict, model: str, skip=()) -> list[dict]:
    """one request per finding of a finder run: is this claimed flaw real?"""
    out = []
    for e in rows:
        for (_, look, s), r in sorted(run.get(e["id"], {}).items()):
            for n, f in enumerate(r["findings"]):
                if not f.get("box") or f["type"] in skip:
                    continue
                b = R14.pad_box(f["box"], 0.3, 0.15)
                size = ((b[2] - b[0]) * e["size"][0], (b[3] - b[1]) * e["size"][1])
                out.append({"rid": f"{r['rid']}#{n}", "item": e["id"], "look": look, "sample": s, "seed": 1500, "judge": True,
                            "prompt": JUDGE % (f["type"], f["note"] or f["said"]),
                            "images": [{"path": e["path"], "side": native_side(e["size"], model)}, {"path": e["path"], "region": b, "side": native_side(size, model)}]})
    return out


def keep_judged(finder: list[dict], judged: list[dict], skip=()) -> list[dict]:
    """finder rows with only the findings the judge confirmed. A finding without a verdict makes the row an error, so it is never read as
    clean; a finding without a box cannot be judged and stays. Judge time is added to the picture."""
    says = {r["rid"]: r for r in judged if not r.get("error")}
    out = []
    for r in finder:
        if r.get("error"):
            continue
        r, keep = dict(r), []
        for n, f in enumerate(r["findings"]):
            v = says.get(f"{r['rid']}#{n}")
            if f["type"] in skip:
                keep.append(f)
                continue
            if f.get("box") and v is None:
                r["error"] = "not judged"
                break
            if v:
                r["secs"] += v["secs"]; r["tokens"] = (r.get("tokens") or 0) + (v.get("tokens") or 0)
            if v is None or v["real"]:
                keep.append(f)
        out.append(r | {"findings": keep})
    return out


def confirmed(finder: list[dict], others: list[dict], need: int, skip=("text",)) -> list[dict]:
    """finder rows where a non-text finding stays only when at least `need` of the other runs (each one or more whole-picture samples) report the
    same place. A picture one of the others did not answer becomes an error. Their time is added."""
    by = defaultdict(list)
    for run in others:
        for r in run:
            if not r.get("error"):
                by[r["item"]].append(r)
    want = max((len(v) for v in by.values()), default=0)
    out = []
    for r in finder:
        if r.get("error"):
            continue
        o = by[r["item"]]
        r = dict(r, secs=r["secs"] + sum(x["secs"] for x in o), tokens=(r.get("tokens") or 0) + sum(x.get("tokens") or 0 for x in o))
        if len(o) < want:
            r["error"] = "not confirmed"
        r["findings"] = [f for f in r["findings"] if f["type"] in skip or not f.get("box")
                         or sum(any(g.get("box") and match(g, {"type": f["type"], "region": f["box"]}) for g in x["findings"]) for x in o) >= need]
        out.append(r)
    return out


# ---------------------------------------------------------------- asking
def map_box(box, region, swap: bool = False):
    try:
        b = [min(1000.0, max(0.0, float(v))) / 1000 for v in box]
        if len(b) != 4:
            return None
    except (TypeError, ValueError):
        return None
    if swap:        # models trained on [y1, x1, y2, x2]
        b = [b[1], b[0], b[3], b[2]]
    x0, y0, x1, y1 = region
    xs, ys = sorted((b[0], b[2])), sorted((b[1], b[3]))
    return [round(x0 + xs[0] * (x1 - x0), 4), round(y0 + ys[0] * (y1 - y0), 4), round(x0 + xs[1] * (x1 - x0), 4), round(y0 + ys[1] * (y1 - y0), 4)]


def parse(text: str, region, swap: bool = False):
    """list of findings, or None when the answer is not the asked JSON (never read as clean)"""
    v = V.parse_any(text)
    if isinstance(v, dict):
        v = v.get("flaws", v.get("findings"))
    if not isinstance(v, list):
        return None
    out = []
    for f in v:
        if not isinstance(f, dict):
            return None
        t = str(f.get("type", "")).lower().strip()
        out.append({"type": t if t in TYPES else "other", "said": t, "box": map_box(f.get("box") or f.get("bbox_2d") or [], region, swap),
                    "note": str(f.get("note", ""))[:240]} | ({"obvious": f["obvious"]} if isinstance(f.get("obvious"), (int, float)) else {}))
    return out


def ask_one(ep: dict, q: dict, a) -> dict:
    from PIL import Image
    t0 = time.time()
    rec = {k: q.get(k) for k in ("rid", "item", "look", "sample")} | {"at": time.strftime("%F %T"), "error": None}
    try:
        content = []
        for im in q["images"]:
            with Image.open(im["path"]) as img:
                part = crop_region(img, im["region"]) if im.get("region") else img
                content.append({"type": "image_url", "image_url": {"url": V.data_url(part, im["side"])}})
        content.append({"type": "text", "text": q["prompt"]})
        body = {"model": ep["model"], "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                "seed": q["seed"] + 100 * q.get("retry", 0), "messages": [{"role": "user", "content": content}]}
        if not a.think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        h = {"Content-Type": "application/json"} | ({"Authorization": "Bearer " + ep["key"]} if ep.get("key") else {})
        req = urllib.request.Request(ep["url"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=h)
        r = json.loads(urllib.request.urlopen(req, timeout=a.timeout).read())
        ch = r["choices"][0]
        txt = ch["message"].get("content") or ""
        rec |= {"tokens": r.get("usage", {}).get("completion_tokens"), "in_tokens": r.get("usage", {}).get("prompt_tokens"), "finish": ch.get("finish_reason")}
        rec["raw"] = txt[-20000:]
        if q.get("judge"):
            v = V.parse_any(txt)
            rec["real"] = v.get("flaw") if isinstance(v, dict) else None
            fs = [] if isinstance(rec["real"], bool) else None
        else:
            fs = parse(txt, q["images"][-1].get("region") or [0, 0, 1, 1], a.swap)
        if ch.get("finish_reason") == "length" or fs is None:
            rec["error"] = "cut" if ch.get("finish_reason") == "length" else "unparsed"
        else:
            rec["findings"] = fs
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
    rec["secs"] = round(time.time() - t0, 2)
    return rec


def rows_of(path) -> list[dict]:
    """all complete lines; a line cut by a power loss is dropped"""
    out = []
    p = Path(path)
    for line in p.read_text(errors="replace").splitlines() if p.is_file() else []:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


class Shared:
    """the router's /health while others use the same engine: counts their requests beside ours, and starts at most `share` of ours
    for `calm` seconds after another request was seen, at most `low` after any request had to wait. With `profile`, none starts while
    the router has another profile loaded, switches or does not answer: a request for ours would make it switch back"""
    def __init__(self, url: str, most: int, share: int = 0, low: int = 3, slots: int = 8, every: float = 5, calm: float = 600, profile: str = ""):
        self.profile, self.right = profile, not profile
        self.url, self.most, self.low, self.slots, self.every, self.calm = url, most, low, slots, every, calm
        self.share, self.met = share or most, float("-inf")
        self.mine, self.waited, self.seen, self.cond, self.stop = 0, float("-inf"), [], threading.Condition(), threading.Event()

    def look(self) -> None:
        before = self.mine
        try:
            d = json.loads(urllib.request.urlopen(self.url, timeout=4).read())
            running, queued = int(d["running"]), int(d["queued"])
        except Exception:       # no reading: nothing to count, the requests themselves show a dead server
            self.right = not self.profile
            return
        self.right = not self.profile or (d.get("profile") == self.profile and bool(d.get("loaded")) and not d.get("switching"))
        with self.cond:
            now = time.time()
            if queued or running > self.slots:
                self.waited = now
            others = max(0, running + queued - max(before, self.mine))      # one of ours may end while the answer travels
            if others:
                self.met = now
            self.seen.append((now, others, queued))
            self.cond.notify_all()

    def watch(self) -> None:
        while not self.stop.wait(self.every):
            self.look()

    def limit(self) -> int:
        now = time.time()
        if not self.right:
            return 0
        return min(self.most, self.low if now - self.waited < self.calm else self.share if now - self.met < self.calm else self.most)

    def run(self, fn, *args) -> dict:
        if self.profile:        # a reading older than a few seconds is not enough here
            self.look()
        with self.cond:
            while self.mine >= self.limit():
                self.cond.wait(self.every)
            self.mine += 1
        t0 = time.time()
        try:
            rec = fn(*args)
        finally:
            with self.cond:
                self.mine -= 1; self.cond.notify_all()
        with self.cond:
            near = [(o, q) for t, o, q in self.seen if t >= t0]
        return rec | {"others": round(sum(o for o, _ in near) / len(near), 2) if near else None,
                      "others_max": max((o for o, _ in near), default=None), "queued_max": max((q for _, q in near), default=None)}


def ask(a) -> None:
    ep = V.endpoint(a.env) if a.env else {"url": a.url, "model": a.model, "key": ""}
    if a.env:       # the key of the env file with another address or served model
        ep = ep | {k: v for k, v in (("url", a.url), ("model", a.model if a.model != "local" else "")) if v}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_file() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with out.open("a") as fh:
            fh.write("\n")
    lock = threading.Lock()
    reqs = json.loads(Path(a.requests).read_text())
    t0 = time.time()
    shared = Shared(a.health, a.workers, a.share, profile=a.profile) if a.health else None
    if shared:
        shared.look(); threading.Thread(target=shared.watch, daemon=True).start()
    one = (lambda *x: shared.run(ask_one, *x)) if shared else ask_one
    halt = Path(str(out) + ".stop")      # touch it: the running requests finish, no new one starts; the next start removes it
    halt.unlink(missing_ok=True)
    start = lambda *x: None if halt.exists() else one(*x)  # noqa: E731
    for n in range(a.passes):
        old = rows_of(out)
        ok = {r["rid"] for r in old if not r.get("error")}
        tries = defaultdict(int)
        for r in old:
            tries[r["rid"]] += r.get("error") in ("unparsed", "cut")
        todo = [q | {"retry": tries[q["rid"]]} for q in reqs if q["rid"] not in ok and tries[q["rid"]] < 3]
        if not todo:
            break
        if n:
            time.sleep(20)
        with out.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(start, ep, q, a) for q in todo]):
                if f.result():
                    with lock:
                        fh.write(json.dumps(f.result()) + "\n"); fh.flush()
        if halt.exists():
            break
    ok = {r["rid"] for r in rows_of(out) if not r.get("error")}
    print(json.dumps({"out": str(out), "done": sum(q["rid"] in ok for q in reqs), "of": len(reqs), "secs": round(time.time() - t0)}), flush=True)


# ---------------------------------------------------------------- scoring
def match(f: dict, flaw: dict) -> bool:
    return bool(f.get("box")) and same_flaw({"type": f["type"], "box": f["box"]}, {"type": flaw["type"], "box": flaw["region"]})


def looks_of(path) -> dict:
    """{item: {(file, look, sample): row}} of answered looks"""
    out = defaultdict(dict)
    for r in rows_of(path):
        if not r.get("error"):
            out[r["item"]][(str(path), r["look"], r["sample"])] = r
    return out


def merged(looks: list[dict], vote: int = 1) -> list[dict]:
    """findings of several looks: one per place (same rule as the labels), kept when at least `vote` samples report it"""
    groups: list[list[dict]] = []
    for r in looks:
        for f in r["findings"]:
            if not f.get("box"):
                f = f | {"box": None}
            f = f | {"_s": r["sample"]}
            g = next((g for g in groups if f["box"] and g[0]["box"] and match(f, {"type": g[0]["type"], "region": g[0]["box"]})), None)
            if g is None:
                groups.append([f])
            else:
                g.append(f)
    return [g[0] | {"votes": len({x["_s"] for x in g}), "same": g} for g in groups if len({x["_s"] for x in g}) >= vote]


def hits(f: dict, flaw: dict) -> bool:
    """any of the reports merged into this place matches"""
    return any(match(x, flaw) for x in f.get("same", [f]))


def tally(e: dict, fs: list[dict], types) -> dict:
    """counts of one picture for the flaw types in `types`"""
    fs = [f for f in fs if f["type"] in types or f["type"] == "other"]
    flaws = [x for x in e["flaws"] if x["type"] in types]
    t = {"clean": not e["flaws"], "flawed": bool(flaws), "flagged": bool(fs), "n": len(flaws), "hit": 0, "place": 0, "major": 0, "major_hit": 0,
         "by": defaultdict(lambda: [0, 0]), "false": 0, "single": 0, "extra": 0}
    for x in flaws:
        h = any(hits(f, x) for f in fs)
        t["hit"] += h; t["by"][x["type"]][0] += h; t["by"][x["type"]][1] += 1
        t["place"] += any(f.get("box") and same_flaw({"type": 0, "box": f["box"]}, {"type": 0, "box": x["region"]}) for f in fs)
        if x.get("severity") == "major":
            t["major"] += 1; t["major_hit"] += h
    for f in fs:
        if any(hits(f, x) for x in e["flaws"]):
            continue
        if any(f.get("box") and V.near(f["box"], x["region"], 0.0) for x in e.get("single", [])):
            t["single"] += 1
        else:
            t["extra"] += 1
    t["false"] = t["extra"] if t["clean"] else 0
    t["caught_image"] = t["hit"] > 0
    return t


def ratio(ts, num, den, boots: int = 1000, seed: int = 15) -> dict:
    """num/den summed over pictures, with a 95% bootstrap range that resamples pictures (flaws in one picture are not independent)"""
    ps = [(num(t), den(t)) for t in ts]
    ps = [p for p in ps if p[1]]
    k, n = sum(p[0] for p in ps), sum(p[1] for p in ps)
    if not n:
        return {"k": 0, "n": 0, "rate": None, "ci": None}
    if all(p[1] == 1 and p[0] in (0, 1) for p in ps):
        return {"k": k, "n": n, "rate": round(k / n, 3), "ci": wilson(k, n)}
    rng = random.Random(seed)
    v = []
    for _ in range(boots):
        s = rng.choices(ps, k=len(ps))
        v.append(sum(p[0] for p in s) / sum(p[1] for p in s))
    v.sort()
    return {"k": k, "n": n, "rate": round(k / n, 3), "ci": (round(v[int(0.025 * boots)], 3), round(v[int(0.975 * boots)], 3))}


def score(rows: list[dict], runs: list[dict], vote: int = 1, expect: int = 1) -> dict:
    """expect: looks every picture must have answered; a picture with fewer is left out and listed as missing"""
    done, secs, toks, missing = [], [], [], []
    for e in rows:
        lk = [r for run in runs for r in run.get(e["id"], {}).values()]
        if len(lk) < expect:
            missing.append(e["id"]); continue
        done.append((e, merged(lk, vote)))
        secs.append(sum(r["secs"] for r in lk)); toks.append(sum(r.get("tokens") or 0 for r in lk))
    out = {"images": len(done), "missing": missing, "secs_per_image": round(sum(secs) / len(secs), 1) if secs else None,
           "tokens_per_image": round(sum(toks) / len(toks)) if toks else None}
    for name, types in (("all", set(TYPES)), ("no_text", set(TYPES) - {"text"}), ("text", {"text"})):
        ts = [tally(e, fs, types) for e, fs in done]
        fl, cl = [t for t in ts if t["flawed"]], [t for t in ts if t["clean"]]
        one = lambda t: 1  # noqa: E731
        by = {}
        for ty in sorted(types):
            by[ty] = ratio(fl, lambda t: t["by"][ty][0], lambda t: t["by"][ty][1])
        out[name] = {"flaws_caught": ratio(fl, lambda t: t["hit"], lambda t: t["n"]), "major_caught": ratio(fl, lambda t: t["major_hit"], lambda t: t["major"]),
                     "right_place_any_type": ratio(fl, lambda t: t["place"], lambda t: t["n"]),
                     "flawed_images_caught": ratio(fl, lambda t: int(t["caught_image"]), one), "flawed_images_flagged": ratio(fl, lambda t: int(t["flagged"]), one),
                     "clean_images_flagged": ratio(cl, lambda t: int(t["flagged"]), one), "false_per_clean": ratio(cl, lambda t: t["false"], one),
                     "unlabelled_per_flawed": ratio(fl, lambda t: t["extra"], one), "single_marks_per_flawed": ratio(fl, lambda t: t["single"], one), "by_type": by}
    return out


def gate(rows: list[dict], runs: list[dict], need: int = 1, expect: int = 0) -> dict:
    """the reviewer as a gate: a picture is rejected when at least `need` looks report any flaw. Only pictures with every expected look count."""
    want = expect or max((sum(len(r.get(e["id"], {})) for r in runs) for e in rows), default=0)
    ts, missing = [], 0
    for e in rows:
        lk = [r for run in runs for r in run.get(e["id"], {}).values()]
        if not lk or len(lk) < want:
            missing += 1; continue
        ts.append({"ok": sum(bool(r["findings"]) for r in lk) < need, "flawed": bool(e["flaws"]), "secs": sum(r["secs"] for r in lk),
                   "major": any(f.get("severity") == "major" for f in e["flaws"]), "rest": any(f["type"] != "text" for f in e["flaws"]),
                   "hands": any(f["type"] in ("hands", "limbs", "anatomy", "face") for f in e["flaws"])})
    acc = [t for t in ts if t["ok"]]
    share = lambda of, key: ratio(of, lambda t: int(t[key]), lambda t: 1)  # noqa: E731
    return {"pictures": len(ts), "missing": missing, "looks": want, "accepted": share(ts, "ok"), "clean_accepted": share([t for t in ts if not t["flawed"]], "ok"),
            **{k: share(acc, k) for k in ("flawed", "major", "rest", "hands")}, **{f"before_{k}": share(ts, k) for k in ("flawed", "major", "rest", "hands")},
            "renders_per_accepted": round(len(ts) / len(acc), 2) if acc else None,
            "secs_per_accepted": round(sum(t["secs"] for t in ts) / len(acc), 1) if acc else None}


def gate_line(name: str, g: dict) -> str:
    return (f"{name}: {g['pictures']} pictures ({g['missing']} without all {g['looks']} looks); accepted {cell(g['accepted'])}; clean ones accepted {cell(g['clean_accepted'])}\n"
            f"   among accepted: any flaw {cell(g['flawed'])}, major {cell(g['major'])}, not text {cell(g['rest'])}, body {cell(g['hands'])}\n"
            f"   before the gate: any {g['before_flawed']['rate']}, major {g['before_major']['rate']}, not text {g['before_rest']['rate']}, body {g['before_hands']['rate']}; "
            f"{g['renders_per_accepted']} pictures and {g['secs_per_accepted']} look seconds per accepted one")


def chance(rows: list[dict], runs: list[dict], seed: int = 15) -> list[dict]:
    """control: every picture gets the findings of another flawed picture, so what still matches is luck"""
    ids = [e["id"] for e in rows if e["flaws"] and any(e["id"] in r for r in runs)]
    k = random.Random(seed).randrange(1, max(2, len(ids)))
    move = dict(zip(ids, ids[k:] + ids[:k]))
    return [{i: run.get(move.get(i, i), {}) for i in {*run, *ids}} for run in runs]


def cell(r: dict) -> str:
    return "-" if r["rate"] is None else f"{r['k']}/{r['n']} {r['rate']:.2f} ({r['ci'][0]:.2f}-{r['ci'][1]:.2f})"


def table(name: str, s: dict) -> str:
    out = [f"## {name}: {s['images']} pictures, {len(s['missing'])} missing, {s['secs_per_image']} s and {s['tokens_per_image']} tokens per picture (sum of looks)"]
    for part in ("all", "no_text", "text"):
        p = s[part]
        out.append(f"[{part}] " + "; ".join(f"{k} {cell(p[k])}" for k in p if k != "by_type"))
    out.append("[types] " + "; ".join(f"{k} {cell(v)}" for k, v in s["all"]["by_type"].items() if v["n"]))
    return "\n".join(out)


def select(path, ids=None) -> list[dict]:
    rows = json.loads(Path(path).read_text())
    keep = set(Path(ids).read_text().split()) if ids else None
    return [r for r in rows if keep is None or r["id"] in keep]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--set", required=True); b.add_argument("--ids"); b.add_argument("--out", required=True)
    b.add_argument("--model", required=True, choices=sorted(CAPS_MP)); b.add_argument("--samples", type=int, default=1)
    b.add_argument("--crops"); b.add_argument("--context", action="store_true")
    b.add_argument("--any", action="store_true", help="ask whether there are flaws instead of telling the model to find them")
    b.add_argument("--judge", help="finder run: build one yes/no request per finding")
    b.add_argument("--obvious", action="store_true", help="also ask how obvious each flaw is, 1 to 10")
    b.add_argument("--not-text", action="store_true", help="--judge: leave lettering findings alone")
    j = sub.add_parser("keep", help="finder run + judge run -> run with the confirmed findings")
    j.add_argument("--run", required=True); j.add_argument("--judge"); j.add_argument("--out", required=True)
    j.add_argument("--confirm", help="other runs, comma separated: non-text findings stay when --need of their looks agree; text stays")
    j.add_argument("--whole-coords", action="store_true", help="crop run whose model gave its boxes in image 1: read them that way")
    j.add_argument("--need", type=int, default=1)
    j.add_argument("--not-text", action="store_true"); j.add_argument("--min-obvious", type=float, default=0)
    k = sub.add_parser("ask")
    k.add_argument("--requests", required=True); k.add_argument("--out", required=True)
    k.add_argument("--env"); k.add_argument("--url", default=""); k.add_argument("--model", default="local")
    k.add_argument("--workers", type=int, default=6); k.add_argument("--think", action="store_true"); k.add_argument("--swap", action="store_true")
    k.add_argument("--temperature", type=float, default=0.6); k.add_argument("--top-p", type=float, default=0.95); k.add_argument("--top-k", type=int, default=20)
    k.add_argument("--max-tokens", type=int, default=MAX_TOKENS); k.add_argument("--timeout", type=int, default=10800); k.add_argument("--passes", type=int, default=4)
    k.add_argument("--health", default="", help="router /health address: record the requests of others, and drop to 3 of ours when one has to wait")
    k.add_argument("--share", type=int, default=0, help="with --health: at most this many of ours while others use the engine")
    k.add_argument("--profile", default="", help="with --health: wait while the router has any other profile loaded")
    g = sub.add_parser("gate", help="flaw rate among the pictures a setup lets through")
    g.add_argument("--set", required=True); g.add_argument("--ids"); g.add_argument("--regime", action="append", required=True, help="NAME=RUN[,RUN...][@LOOKS THAT REJECT]")
    s = sub.add_parser("score")
    s.add_argument("--set", required=True); s.add_argument("--ids"); s.add_argument("--json")
    s.add_argument("--regime", action="append", required=True, help="NAME=RUN[,RUN...][@VOTE]")
    s.add_argument("--chance", action="store_true", help="also print the luck control")
    a = ap.parse_args(argv)
    if a.cmd == "ask":
        return ask(a)
    if a.cmd == "keep":
        rs = keep_judged(rows_of(a.run), rows_of(a.judge), ("text",) if a.not_text else ()) if a.judge else rows_of(a.run)
        if a.whole_coords:
            rs = [r | {"findings": parse(r["raw"], [0, 0, 1, 1])} for r in rs if not r.get("error")]
            rs = [r | ({"error": "unparsed"} if r["findings"] is None else {}) for r in rs]
        if a.confirm:
            rs = confirmed(rs, [rows_of(f) for f in a.confirm.split(",")], a.need)
        for r in rs:        # a finding without the number stays
            r["findings"] = [f for f in r.get("findings") or [] if (a.not_text and f["type"] == "text") or f.get("obvious", 99) >= a.min_obvious]
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rs))
        return
    rows = select(a.set, a.ids)
    if a.cmd == "build":
        q = judge_requests(rows, looks_of(a.judge), a.model, ("text",) if a.not_text else ()) if a.judge else build(rows, a.model, a.samples, json.loads(Path(a.crops).read_text()) if a.crops else None, a.context, ANY if a.any else ASK, a.obvious)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(q))
        return print(json.dumps({"out": a.out, "requests": len(q)}))
    if a.cmd == "gate":
        for spec in a.regime:
            name, rest = spec.split("=", 1)
            files, _, need = rest.partition("@")
            print(gate_line(name, gate(rows, [looks_of(f) for f in files.split(",")], int(need or 1))))
        return
    res = {}
    for spec in a.regime:
        name, rest = spec.split("=", 1)
        vote = 1
        if "@" in rest:
            rest, v = rest.rsplit("@", 1); vote = int(v)
        runs = [looks_of(f) for f in rest.split(",")]
        res[name] = score(rows, runs, vote, max(len(runs), vote))
        print(table(name, res[name]))
        if a.chance:
            c = score(rows, chance(rows, runs), vote, max(len(runs), vote))
            print("[chance] " + "; ".join(f"{p} {cell(c[p]['flaws_caught'])}" for p in ("all", "no_text", "text")))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
