"""Round 7 reviewer bench: the r6 planted-defect cases against any OpenAI-compatible vision endpoint, in parallel, with timing.

Same cases and prompts as reviewer_bench_r6 (pair: original + candidate; single: candidate only). Per call it records the flag, the
seconds, the token usage and any error (never hidden). Bars: planted defects caught >= 0.90 at false fails <= 0.10 on clean candidates.
Endpoint: --url/--model, or the ARTPIPE_VLM_* settings when --url is omitted (key by reference: ARTPIPE_VLM_KEY_FILE/_PATH, or --key-env NAME).
Usage: run:     python -I reviewer_bench_r7.py run --home HOME --out FILE [--url U --model M] [--mode pair|single] [--chars N] [--clean N] [--workers K] [--nothink]
       summary: python -I reviewer_bench_r7.py summary FILE...
"""
from __future__ import annotations

import argparse, base64, io, json, os, statistics, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
from reviewer_bench_r6 import PROMPT, SINGLE, pick_cases  # noqa: E402


UNALIGNED = ("Image 1 is the reference design of a character. Image 2 is a new render of the same character, possibly in a different pose, angle or crop. "
             "Pose, angle and background may differ. Does image 2 show a defect relative to the design: distorted body proportions, malformed or missing hands, "
             "mottled or blotchy hair colour, changed colours, or missing or changed accessories? "
             'Reply with JSON only: {"defect": true or false, "kind": "short text"}')


def key_from_env(name):
    if name and os.environ.get(name):
        return os.environ[name]
    import vlm_client   # parses the key file the endpoint settings point to (never printed)
    return vlm_client._key() or ""


def thumb_url(path, side):
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB"); im.thumbnail((side, side)); buf = io.BytesIO(); im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def request(url, model, key, prompt, imgs, max_tokens, timeout, nothink):
    content = [{"type": "image_url", "image_url": {"url": u}} for u in imgs] + [{"type": "text", "text": prompt}]
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.0, "messages": [{"role": "user", "content": content}]}
    if nothink:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = "Bearer " + key
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=h)
    r = json.loads(urllib.request.urlopen(req, timeout=timeout).read())
    return (r["choices"][0]["message"].get("content") or ""), r.get("usage", {})


def parse(text):
    a, b = text.find("{"), text.rfind("}")
    if a < 0 or b < a:
        return None
    try:
        return json.loads(text[a:b + 1])
    except Exception:
        return None


def build_jobs(home, a):
    from PIL import Image
    V, cases = pick_cases(home, a.chars)
    allcases = json.loads((V / "manifest.json").read_text())["cases"]
    tmp = Path(a.out).with_suffix(".jpg_dir"); tmp.mkdir(exist_ok=True)
    jobs = []
    for c in cases:
        for b in c["known_bad"]:
            if b.get("applicable", True):
                jobs.append({"id": f"{c['id']}:{b['id']}", "style": c["style"], "orig": V / c["clean_image"], "cand": V / b["image"], "label": "bad", "gate": b["gate"], "severity": b["severity"]})
    pool = allcases if a.mode == "single" else (cases * 3)
    for k, c in enumerate(pool[: a.clean]):
        cand = V / c["clean_image"]
        if a.mode == "pair":   # the original re-saved as JPEG q90
            cand = tmp / f"clean{k}.jpg"
            with Image.open(V / c["clean_image"]) as im:
                im.convert("RGB").save(cand, quality=90)
        jobs.append({"id": f"{c['id']}:clean{k}", "style": c["style"], "orig": V / c["clean_image"], "cand": cand, "label": "clean", "gate": "clean", "severity": ""})
    return jobs


def run(a):
    home = Path(a.home); out = Path(a.out)
    url = a.url or os.environ["ARTPIPE_VLM_URL"]; model = a.model or os.environ["ARTPIPE_VLM_MODEL"]
    key = key_from_env(a.key_env) if (not a.url or a.key_env) else ""
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if '"error": null' in l} if out.is_file() else set()
    if a.jobs:   # explicit job list: [{id, label, gate, severity, style, ref, cand}]
        jobs = [{**j, "orig": j.get("ref", j["cand"])} for j in json.loads(Path(a.jobs).read_text())]
        jobs = [j for j in jobs if j["id"] not in done]
    else:
        jobs = [j for j in build_jobs(home, a) if j["id"] not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    prompt = UNALIGNED if a.mode == "unaligned" else PROMPT if a.mode == "pair" else SINGLE
    brief_t = ("The brief for this image was: \"{brief}\". Deliberate stylisation, distortion or surreal choices asked for by the brief are not defects. "
               "Look at the image: does it show a technical defect that the brief did not ask for (malformed or missing hands, extra or missing limbs, broken anatomy, "
               "smeared or garbled areas, visible artefacts)? Reply with JSON only: {{\"defect\": true or false, \"kind\": \"short text\"}}")
    def one(j):
        t0 = time.time(); err = flag = kind = None; use = {}
        try:
            imgs = [thumb_url(p, a.side) for p in ((j["orig"], j["cand"]) if a.mode in ("pair", "unaligned") else (j["cand"],))]
            text, use = request(url, model, key, (brief_t.format(brief=j["brief"].replace('"', "'")) if a.mode == "brief" else prompt), imgs, a.max_tokens, a.timeout, a.nothink)
            r = parse(text)
            if isinstance(r, dict) and "defect" in r:
                flag = bool(r["defect"]) if not isinstance(r["defect"], str) else r["defect"].strip().lower() == "true"
                kind = str(r.get("kind", ""))[:120]
            else:
                err = "unparsed: " + text.strip()[:60].replace("\n", " ")
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:80]}"
        return {**{k: v for k, v in j.items() if k not in ("orig", "cand")}, "flag": flag, "kind": kind, "secs": round(time.time() - t0, 1),
                "tokens": use.get("completion_tokens"), "error": err}
    with out.open("a") as fh, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(one, jobs):
            fh.write(json.dumps(rec) + "\n"); fh.flush()


def summary(files):
    for f in files:
        rows = [json.loads(l) for l in Path(f).read_text().splitlines() if l.strip()]
        last = {}
        for r in rows:
            last[r["id"]] = r
        rows = list(last.values()); ok = [r for r in rows if r["flag"] is not None]
        bad = [r for r in ok if r["label"] == "bad"]; cl = [r for r in ok if r["label"] == "clean"]
        errs = len(rows) - len(ok)
        catch = sum(r["flag"] for r in bad) / max(1, len(bad)); ff = sum(r["flag"] for r in cl) / max(1, len(cl))
        secs = [r["secs"] for r in ok]
        print(f"{Path(f).name}: plants {len(bad)} caught {catch:.3f} | clean {len(cl)} false-fail {ff:.3f} | errors {errs} | median s {statistics.median(secs) if secs else 0:.1f}")
        qs = sorted({q for r in ok for q in (r.get('answers') or {})})
        for q in qs:
            print(f"   question {q:8s} plants flagged {sum(bool((r['answers'] or {}).get(q)) for r in bad)}/{len(bad)}  clean flagged {sum(bool((r['answers'] or {}).get(q)) for r in cl)}/{len(cl)}")
        for g in sorted({r["gate"] for r in bad}):
            s = [r for r in bad if r["gate"] == g]
            print(f"   {g:12s} {sum(r['flag'] for r in s)}/{len(s)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--home", required=True); r.add_argument("--out", required=True); r.add_argument("--url"); r.add_argument("--model"); r.add_argument("--key-env")
    r.add_argument("--mode", choices=["pair", "single", "unaligned", "brief"], default="pair"); r.add_argument("--jobs"); r.add_argument("--chars", type=int, default=10); r.add_argument("--clean", type=int, default=30)
    r.add_argument("--workers", type=int, default=3); r.add_argument("--side", type=int, default=640); r.add_argument("--max-tokens", type=int, default=4000)
    r.add_argument("--timeout", type=int, default=900); r.add_argument("--nothink", action="store_true"); r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("summary"); s.add_argument("files", nargs="+")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else summary(a.files)
