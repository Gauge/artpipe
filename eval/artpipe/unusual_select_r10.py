"""Round 10: the unusual-art set. Highly upvoted Civitai images (local survey, SFW rating verified on the raw API record) whose prompts ask for
abstract, surreal, distorted or stylised looks, plus an ordinary-prompt control of the same reaction range. Prompts are kept as briefs.
Images go to HOME/data/artpipe/civitai/unusual/ (local only, never committed); provenance (id, user, url, reactions) is recorded per image.
Usage: python -I unusual_select_r10.py --home HOME [--n 160] [--control 60]
"""
import argparse, glob, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
UNUSUAL = re.compile(r"surreal|abstract|distort|dreamlike|dream-like|melting|impossible|fractal|kaleidosc|psychedel|glitch|cubis|expressionis|vaporwave|double exposure|fisheye|bizarre|dissolv|fever dream|non-euclidean|optical illusion|escher|dali\b|picasso|deconstruct|warped|uncanny|ethereal|cosmic|liquid|fluid art|minimalis|weird|otherworldly|dimension", re.I)
EXPLICIT = re.compile(r"nsfw|nude|naked|nipple|breast|boob|cleavage|lingerie|underwear|bikini|topless|sex|erotic|pussy|panties|thong|cum\b|porn|fetish|bdsm|gore|blood|corpse|child|loli|shota|\bkid\b", re.I)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--n", type=int, default=160); ap.add_argument("--control", type=int, default=60); a = ap.parse_args()
    import civitai_cache, civitai_corpus
    home = Path(a.home); raw = {}
    for f in glob.glob(str(home / "data/artpipe/civitai/responses/images/*/*.json")):
        r = json.load(open(f)).get("response")
        for it in (r or {}).get("items", []) if isinstance(r, dict) else []:
            raw[str(it["id"])] = it
    rows = [json.loads(l) for l in open(home / "data/artpipe/civitai/survey_images.jsonl")]
    import civitai_survey   # owner weights: like + heart + 0.5 laugh + 0.5 cry; the API's Most Reactions order only fetches candidates
    for r in rows:
        it0 = raw.get(str(r["id"]))
        if it0: r["reactions"] = civitai_survey.reaction_total(it0.get("stats"))
    ok = []
    for r in rows:
        p = (r.get("prompt") or "").strip(); it = raw.get(str(r["id"]))
        if not p or not it or it.get("type") == "video" or not civitai_cache.is_sfw_image(it) or EXPLICIT.search(p) or EXPLICIT.search(r.get("negative") or "") is None and False:
            continue
        if (r.get("img_width") or 0) < 384 or r["reactions"] < 300:
            continue
        ok.append((r, it))
    ok.sort(key=lambda t: -t[0]["reactions"]); seen = set(); un, ctl = [], []
    for r, it in ok:
        if r["id"] in seen:
            continue
        seen.add(r["id"]); (un if UNUSUAL.search(r["prompt"]) else ctl).append((r, it))
    per = {}
    sel = []
    for r, it in un:   # at most 20 per model family so one family does not dominate
        if per.get(r["family"], 0) < 20 and len(sel) < a.n:
            per[r["family"]] = per.get(r["family"], 0) + 1; sel.append(("unusual", r, it))
    rc = {}
    csel = []
    for r, it in ctl:
        if rc.get(r["family"], 0) < 6 and len(csel) < a.control:
            rc[r["family"]] = rc.get(r["family"], 0) + 1; csel.append(("control", r, it))
    out = home / "data/artpipe/civitai/unusual"; out.mkdir(parents=True, exist_ok=True); man = []
    for grp, r, it in sel + csel:
        dest = out / f"{grp}_{r['id']}.png"
        try:
            if not dest.is_file():
                info = civitai_corpus._download_verified_png(r["url"], dest); time.sleep(0.3)
            else:
                info = {}
        except Exception as e:
            print("skip", r["id"], type(e).__name__, str(e)[:60]); continue
        man.append({"id": f"{grp}_{r['id']}", "group": grp, "file": dest.name, "family": r["family"], "reactions": r["reactions"], "prompt": r["prompt"], "image_id": r["id"], "username": it.get("username"), "page_url": f"https://civitai.com/images/{r['id']}", "licence": "uploader copyright retained; local evaluation only, not redistributed", "nsfwLevel": it.get("nsfwLevel"), **info})
    (out / "manifest.json").write_text(json.dumps(man)); print(len(man), "images", sum(m["group"] == "unusual" for m in man), "unusual")


if __name__ == "__main__":
    main()
