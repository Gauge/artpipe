"""Round 13: Civitai images whose comments point out a flaw (real-flaw set source).

Reads the rated-safe gap corpus (data/artpipe/civitai/gap_corpus/corpus.jsonl), fetches the comment section of each
image that has comments (tRPC `commentv3.getSection`, authenticated), keeps comment text only, and flags comments
that mention a flaw by a small lexicon. The API key is read by path from ARTPIPE_CIVITAI_KEY_FILE and is never
printed, logged or written. Responses are cached per image under OUT/comments/ID.json (text, author id, reactions).

Usage:
  python -I vision_r13_civ.py fetch --corpus DIR --out DIR [--limit N]
  python -I vision_r13_civ.py flag  --corpus DIR --out DIR          # writes OUT/flagged.jsonl
  python -I vision_r13_civ.py pool  --out DIR --pages N             # most-commented rated-safe images (public API) -> OUT/pool/corpus.jsonl
Use --corpus OUT/pool with fetch and flag to scan the pool instead of the liked corpus.
"""
from __future__ import annotations

import argparse
import ast
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = "https://civitai.com/api/trpc/commentv3.getSection"
UA = "artpipe-research/1.0"
MIN_INTERVAL = 1.2

# flaw kind -> word patterns (matched on lower-cased comment text)
LEX = {
    "hands": [r"\bhands?\b", r"\bfingers?\b", r"\bthumbs?\b", r"\bsix fingers\b", r"\bclaws?\b"],
    "limbs": [r"\blegs?\b", r"\barms?\b", r"\bfeet\b", r"\bfoot\b", r"\bknees?\b", r"\belbows?\b", r"\btoes?\b"],
    "face": [r"\beyes?\b", r"\bteeth\b", r"\bpupils?\b", r"\bears?\b", r"\bmouth\b", r"\bface\b"],
    "anatomy": [r"\banatomy\b", r"\bextra\b", r"\bmissing\b", r"\bmutant\b", r"\bthree\b", r"\btwo heads?\b", r"\bneck\b"],
    "text": [r"\btext\b", r"\bletters?\b", r"\bspell", r"\btypo\b", r"\bwords?\b", r"\bgibberish\b", r"\bwritten\b"],
    "physics": [r"\bfloating\b", r"\bperspective\b", r"\bshadow\b", r"\breflection\b", r"\bgravity\b", r"\bscale\b"],
    "merge": [r"\bmerged?\b", r"\bfused?\b", r"\bblend(s|ed)? into\b", r"\bgrows? out\b"],
}
CUE = [r"\bwrong\b", r"\bweird\b", r"\bnoticed?\b", r"\bfix\b", r"\bmistakes?\b", r"\berror\b", r"\bflaws?\b", r"\bglitch",
       r"\bextra\b", r"\bmissing\b", r"\bbut\b", r"\bthough\b", r"\bhow many\b", r"\bcount\b", r"\bsix\b", r"\bthree\b",
       r"\bfour\b", r"\bstrange\b", r"\bodd\b", r"\boff\b", r"\bmessed\b", r"\bbroken\b", r"\bugly\b", r"\bmelt", r"\bdeformed\b"]


def read_key() -> str:
    """API key by path only (ARTPIPE_CIVITAI_KEY_FILE); never echoed."""
    p = os.environ.get("ARTPIPE_CIVITAI_KEY_FILE")
    if not p:
        raise SystemExit("ARTPIPE_CIVITAI_KEY_FILE is not set")
    return Path(os.path.expanduser(p)).read_text().strip()


def text_of(content: str | None) -> str:
    """comment HTML to plain text (mentions keep their label)."""
    t = re.sub(r"<[^>]+>", " ", content or "")
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def slim(doc: dict) -> list[dict]:
    """keep only what the study needs from a getSection response."""
    data = (((doc or {}).get("result") or {}).get("data") or {}).get("json") or {}
    out = []
    for c in data.get("comments") or []:
        if c.get("deleted") or c.get("hidden") or c.get("tosViolation"):
            continue
        out.append({"id": c.get("id"), "parent": c.get("parentId"), "text": text_of(c.get("content")), "reactions": c.get("reactionCount", 0),
                    "user": (c.get("user") or {}).get("id")})
    return out


def flag_comment(text: str) -> list[str]:
    """flaw kinds a comment mentions, only when it also carries a critique cue."""
    t = text.lower()
    if not any(re.search(p, t) for p in CUE):
        return []
    return sorted(k for k, pats in LEX.items() if any(re.search(p, t) for p in pats))


def corpus_rows(corpus: Path) -> list[dict]:
    rows = []
    for line in (corpus / "corpus.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        s = r.get("stats")
        s = ast.literal_eval(s) if isinstance(s, str) else (s or {})
        r["comment_count"] = int(s.get("commentCount") or 0)
        if r.get("nsfw_level") not in (None, "None", "", "1", 1):
            continue                                        # safe items only
        rows.append(r)
    return rows


def fetch(a) -> None:
    key = read_key()
    out = Path(a.out) / "comments"
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in corpus_rows(Path(a.corpus)) if r["comment_count"] > 0]
    todo.sort(key=lambda r: -r["comment_count"])
    if a.limit:
        todo = todo[: a.limit]
    last = 0.0; n_new = 0
    for r in todo:
        dst = out / f"{r['id']}.json"
        if dst.is_file():
            continue
        q = urllib.parse.quote(json.dumps({"json": {"entityType": "image", "entityId": int(r["id"])}}))
        for attempt in range(5):
            wait = last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last = time.monotonic()
            try:
                req = urllib.request.Request(f"{BASE}?input={q}", headers={"User-Agent": UA, "Authorization": "Bearer " + key})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    doc = json.load(resp)
                dst.write_text(json.dumps({"id": r["id"], "comments": slim(doc)}))
                n_new += 1
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504):
                    time.sleep(min(10 * 2 ** attempt, 120)); continue
                print(f"HTTP {exc.code} image {r['id']}", file=sys.stderr)
                break
            except (urllib.error.URLError, TimeoutError, ValueError):
                time.sleep(min(5 * 2 ** attempt, 60))
    print(json.dumps({"candidates": len(todo), "fetched": n_new}))


def flag(a) -> None:
    out = Path(a.out)
    rows = {r["id"]: r for r in corpus_rows(Path(a.corpus))}
    res = []
    for p in sorted((out / "comments").glob("*.json")):
        d = json.loads(p.read_text())
        hits = []
        for c in d["comments"]:
            k = flag_comment(c["text"])
            if k:
                hits.append({"kinds": k, "text": c["text"][:400], "reactions": c["reactions"]})
        if hits and d["id"] in rows:
            r = rows[d["id"]]
            res.append({"id": d["id"], "file": r.get("file"), "style": r.get("style"), "subject": r.get("subject"), "family": r.get("family"),
                        "n_comments": len(d["comments"]), "hits": hits})
    (out / "flagged.jsonl").write_text("".join(json.dumps(x) + "\n" for x in res))
    print(json.dumps({"images_with_comments": len(list((out / 'comments').glob('*.json'))), "flagged": len(res)}))


def pool(a) -> None:
    """most-commented rated-safe images of the last year from the public images API (no key needed)."""
    d = Path(a.out) / "pool"; d.mkdir(parents=True, exist_ok=True)
    seen = {}
    url = "https://civitai.com/api/v1/images?" + urllib.parse.urlencode({"limit": 200, "sort": "Most Comments", "period": "Year", "nsfw": "None"})
    for _ in range(a.pages):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as resp:
            doc = json.load(resp)
        for it in doc.get("items", []):
            if it.get("nsfwLevel") not in ("None", None) or it.get("nsfw"):
                continue
            meta = it.get("meta") or {}
            seen[str(it["id"])] = {"id": str(it["id"]), "url": it.get("url"), "width": it.get("width"), "height": it.get("height"),
                                   "base_model": it.get("baseModel"), "stats": it.get("stats"), "nsfw_level": "None",
                                   "prompt": (meta.get("prompt") or "")[:2000], "meta": {k: meta.get(k) for k in ("seed", "steps", "sampler", "cfgScale", "Size", "Model")},
                                   "style": "", "subject": "", "family": it.get("baseModel")}
        url = (doc.get("metadata") or {}).get("nextPage")
        if not url:
            break
        time.sleep(MIN_INTERVAL)
    (d / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in seen.values()))
    print(json.dumps({"pool": len(seen)}))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "flag", "pool"):
        p = sp.add_parser(name)
        p.add_argument("--corpus", required=name != "pool"); p.add_argument("--out", required=True)
        p.add_argument("--limit", type=int, default=0); p.add_argument("--pages", type=int, default=10)
    a = ap.parse_args(argv)
    {"fetch": fetch, "flag": flag, "pool": pool}[a.cmd](a)


if __name__ == "__main__":
    main()
