"""Round 12 OCR specialist: the text read from the reference is the text the render must carry (CPU, Florence-2-large <OCR>, MIT).

An item applies when the reference reads at least 3 letters or digits. Fact: similarity = 1 - normalised Levenshtein between the two readings (upper-cased,
non-alphanumerics dropped); flag = similarity < threshold. Also reported: whether the render read nothing.
Usage (comfyui venv python, transformers 5):
  python -I reviewer_ocr_r12.py read --home HOME --items ITEMS.json --out OCR.json [--threads 8]
  python -I reviewer_ocr_r12.py score --ocr OCR.json --truth TRUTH.json [--thresholds 0.6,0.7,0.8,0.9]
TRUTH.json rows carry "id", "defect" and "kinds" (a "text" kind marks a lettering defect).
"""
import argparse, json, re, sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def lev(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def sim(a, b):
    a, b = norm(a), norm(b)
    return 1.0 - lev(a, b) / max(len(a), len(b), 1)


def read(a):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    torch.set_num_threads(a.threads)
    home = Path(a.home); fd = home / "models/florence-2-large-r8"
    fm = Florence2ForConditionalGeneration.from_pretrained(str(fd), dtype=torch.float32).eval(); fp = AutoProcessor.from_pretrained(str(fd))
    cache = {}
    def ocr(path):
        if path not in cache:
            im = Image.open(path).convert("RGB"); inp = fp(text="<OCR>", images=im, return_tensors="pt")
            with torch.no_grad():
                g = fm.generate(**inp, max_new_tokens=96, num_beams=3, do_sample=False)
            cache[path] = fp.post_process_generation(fp.batch_decode(g, skip_special_tokens=False)[0], task="<OCR>", image_size=im.size)["<OCR>"]
        return cache[path]
    out = {}
    for it in json.loads(Path(a.items).read_text()):
        out[it["id"]] = {"ref_text": ocr(str(home / it["ref"])), "cand_text": ocr(str(home / it["cand"]))}
    Path(a.out).write_text(json.dumps(out, indent=1)); print(len(out), "items read")


def score(a):
    o = json.loads(Path(a.ocr).read_text()); truth = {r["id"]: r for r in json.loads(Path(a.truth).read_text())}
    rows = [(i, v, truth[i]) for i, v in o.items() if i in truth and len(norm(v["ref_text"])) >= 3]
    print(f"items {len(o)}, with reference text {len(rows)}, defect among them {sum(t['defect'] for _, _, t in rows)}, lettering defects {sum('text' in t.get('kinds', []) for _, _, t in rows)}")
    for th in [float(x) for x in a.thresholds.split(",")]:
        pos = [(i, v) for i, v, t in rows if t["defect"]]; neg = [(i, v) for i, v, t in rows if not t["defect"]]
        txt = [(i, v) for i, v, t in rows if "text" in t.get("kinds", [])]
        f = lambda v: sim(v["ref_text"], v["cand_text"]) < th
        print(f"  threshold {th}: any defect caught {sum(f(v) for _, v in pos)}/{len(pos)}  lettering defects caught {sum(f(v) for _, v in txt)}/{len(txt)}  clean flagged {sum(f(v) for _, v in neg)}/{len(neg)}")
    for i, v, t in rows:
        print(f"   {i:40s} defect {int(t['defect'])} kinds {t.get('kinds')}  sim {sim(v['ref_text'], v['cand_text']):.2f}  ref {norm(v['ref_text'])!r} render {norm(v['cand_text'])!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read"); r.add_argument("--home", required=True); r.add_argument("--items", required=True); r.add_argument("--out", required=True); r.add_argument("--threads", type=int, default=8)
    s = sub.add_parser("score"); s.add_argument("--ocr", required=True); s.add_argument("--truth", required=True); s.add_argument("--thresholds", default="0.6,0.7,0.8,0.9")
    a = ap.parse_args(); {"read": read, "score": score}[a.cmd](a)
