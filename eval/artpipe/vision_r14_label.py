"""Round 14 labelled set: labelling kit, comparison of two independent label passes, adjudication input, final set and split.

  prep   --pool POOL --dir LABEL [--batch 20]   view copies (long side 1600), grid overlays, batch files
  zoom   --dir LABEL ID x0 y0 x1 y1 [--out F]    a zoomed crop with a grid in whole-image 0-1 coordinates (for labellers)
  diff   --dir LABEL                              compare passes A and B per image -> LABEL/diff.json (agreements, disagreements)
  adjprep --dir LABEL --pool POOL [--batch 12]    adjudication batches for new disputed and agreed-flawed images (LABEL/adj/cNN.json)
  final  --dir LABEL --pool POOL --out SET       merge agreed labels and adjudications into the labelled set; stratified dev/test split

Label file (one per batch and labeller): {"labeller": "...", "items": [{"id", "verdict": "flawed"|"clean", "flaws": [{"box": [x0,y0,x1,y1] 0-1,
  "type", "severity": "major"|"minor", "note"}], "uncertain": [...same shape...]}]}
Types: hands, limbs, face, anatomy, parts, text, geometry, physics, artifact, request.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))
from vision_findings import iou  # noqa: E402

TYPES = ("hands", "limbs", "face", "anatomy", "parts", "text", "geometry", "physics", "artifact", "request")
STRUCTURAL = {"hands", "limbs", "face", "anatomy", "parts", "geometry", "physics"}
VIEW_SIDE = 1600


def grid(img, region=(0.0, 0.0, 1.0, 1.0), steps: int = 10):
    """draw a labelled grid in whole-image 0-1 coordinates over an image showing `region` of the whole"""
    from PIL import ImageDraw
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    w, h = im.size
    x0, y0, x1, y1 = region
    span = max(x1 - x0, y1 - y0)
    step = 0.1 if span > 0.45 else 0.05 if span > 0.2 else 0.02
    v = round((x0 // step) * step, 4)
    while v <= x1 + 1e-9:
        if v >= x0:
            px = int((v - x0) / (x1 - x0) * w)
            d.line([(px, 0), (px, h)], fill=(255, 0, 255), width=1)
            d.text((px + 2, 2), f"{v:.2f}", fill=(255, 0, 255))
        v = round(v + step, 4)
    v = round((y0 // step) * step, 4)
    while v <= y1 + 1e-9:
        if v >= y0:
            py = int((v - y0) / (y1 - y0) * h)
            d.line([(0, py), (w, py)], fill=(0, 200, 255), width=1)
            d.text((2, py + 2), f"{v:.2f}", fill=(0, 200, 255))
        v = round(v + step, 4)
    return im


def prep(pool: list[dict], ldir: Path, batch: int, seed: int = 14) -> None:
    from PIL import Image
    (ldir / "view").mkdir(parents=True, exist_ok=True)
    (ldir / "grid").mkdir(parents=True, exist_ok=True)
    (ldir / "batches").mkdir(parents=True, exist_ok=True)
    for r in pool:
        v = ldir / "view" / f"{r['id']}.jpg"
        g = ldir / "grid" / f"{r['id']}.jpg"
        if v.is_file() and g.is_file():
            continue
        with Image.open(r["path"]) as im:
            im = im.convert("RGB")
            src = im.size
            im.thumbnail((VIEW_SIDE, VIEW_SIDE))
            im.save(v, quality=93)
            grid(im).save(g, quality=90)
        r["size"] = list(src)
    # append-only: images already in a batch keep it; new images get new batches numbered after the last one
    old = sorted((ldir / "batches").glob("b*.json"))
    placed = {x["id"] for f in old for x in json.loads(f.read_text())}
    first = 1 + max((int(f.stem[1:]) for f in old), default=-1)
    order = [r for r in pool if r["id"] not in placed]
    random.Random(seed + first).shuffle(order)   # batches mix sources, so no batch is all one kind
    for k in range(0, len(order), batch):
        rows = [{"id": r["id"], "view": str(ldir / "view" / f"{r['id']}.jpg"), "grid": str(ldir / "grid" / f"{r['id']}.jpg"),
                 "request": r.get("request", ""), "generation_prompt": r.get("gen_prompt", ""), "source_kind": "our render" if r.get("ours") else "published image"}
                for r in order[k:k + batch]]
        (ldir / "batches" / f"b{first + k // batch:02d}.json").write_text(json.dumps(rows, indent=1))


def zoom(ldir: Path, iid: str, box, out: str | None) -> str:
    from PIL import Image
    x0, y0, x1, y1 = [min(1.0, max(0.0, float(v))) for v in box]
    with Image.open(ldir / "view" / f"{iid}.jpg") as im:
        w, h = im.size
        c = im.crop((int(x0 * w), int(y0 * h), max(int(x0 * w) + 1, int(x1 * w)), max(int(y0 * h) + 1, int(y1 * h))))
        scale = max(1.0, 900 / max(c.size))
        c = c.resize((int(c.size[0] * scale), int(c.size[1] * scale)), Image.LANCZOS)
        p = Path(out or ldir / "zoom" / f"{iid}_{x0:.2f}_{y0:.2f}_{x1:.2f}_{y1:.2f}.jpg")
        p.parent.mkdir(parents=True, exist_ok=True)
        grid(c, (x0, y0, x1, y1)).save(p, quality=92)
    return str(p)


# ---------------------------------------------------------------- comparing two passes
def load_pass(ldir: Path, who: str) -> dict:
    out = {}
    for f in sorted((ldir / who).glob("b*.json")):
        doc = json.loads(f.read_text())
        for it in doc.get("items", []):
            out[it["id"]] = it
    return out


def same_flaw(a: dict, b: dict) -> bool:
    ba, bb = a.get("box"), b.get("box")
    if not ba or not bb:
        return False
    cx = lambda x: ((x[0] + x[2]) / 2, (x[1] + x[3]) / 2)  # noqa: E731
    inside = lambda p, x: x[0] <= p[0] <= x[2] and x[1] <= p[1] <= x[3]  # noqa: E731
    return iou(ba, bb) >= 0.1 or inside(cx(ba), bb) or inside(cx(bb), ba)


def match_flaws(fa: list[dict], fb: list[dict]) -> tuple[list[tuple], list[dict], list[dict]]:
    pairs, used = [], set()
    for a in fa:
        best = None
        for j, b in enumerate(fb):
            if j in used or not same_flaw(a, b):
                continue
            score = iou(a["box"], b["box"]) + (0.5 if a.get("type") == b.get("type") else 0)
            if best is None or score > best[0]:
                best = (score, j)
        if best:
            used.add(best[1]); pairs.append((a, fb[best[1]]))
    only_a = [a for a in fa if not any(a is p[0] for p in pairs)]
    only_b = [b for j, b in enumerate(fb) if j not in used]
    return pairs, only_a, only_b


def diff(ldir: Path) -> dict:
    A, B = load_pass(ldir, "A"), load_pass(ldir, "B")
    out = {"agreed": {}, "disputed": {}, "missing": sorted(set(A) ^ set(B))}
    for iid in sorted(set(A) & set(B)):
        a, b = A[iid], B[iid]
        pairs, oa, ob = match_flaws(a.get("flaws", []), b.get("flaws", []))
        sev_diff = [p for p in pairs if p[0].get("severity") != p[1].get("severity")]
        if not oa and not ob and not sev_diff and a.get("verdict") == b.get("verdict"):
            flaws = []
            for x, y in pairs:
                bx = [round((x["box"][k] + y["box"][k]) / 2, 4) for k in range(4)]
                flaws.append({"box": bx, "type": x.get("type") if x.get("type") == y.get("type") else f"{x.get('type')}|{y.get('type')}",
                              "severity": x.get("severity"), "note_a": x.get("note"), "note_b": y.get("note")})
            out["agreed"][iid] = {"verdict": a.get("verdict"), "flaws": flaws}
        else:
            out["disputed"][iid] = {"A": a, "B": b, "matched": len(pairs), "only_a": len(oa), "only_b": len(ob), "severity_differs": len(sev_diff)}
    (ldir / "diff.json").write_text(json.dumps(out, indent=1))
    return {"agreed": len(out["agreed"]), "disputed": len(out["disputed"]), "missing": len(out["missing"])}


def adjprep(ldir: Path, pool: list[dict], batch: int = 12, agreed: bool = False) -> list[str]:
    """adjudication batches (LABEL/adj/cNN.json) for disputed images not yet queued (and, with agreed=True, agreed flawed images
    for cues; this scheme adjudicates only disagreements, and agreed flaws get cues from their notes,
    see auto_cues). Agreed clean images need no adjudication."""
    d = json.loads((ldir / "diff.json").read_text())
    by = {r["id"]: r for r in pool}
    (ldir / "adj").mkdir(exist_ok=True)
    queued = set()
    for f in (ldir / "adj").glob("c*.json"):
        queued |= {x["id"] for x in json.loads(f.read_text())}
    todo = []
    for iid, v in d["disputed"].items():
        if iid not in queued:
            todo.append({"id": iid, "mode": "disputed", "A": {k: v["A"].get(k) for k in ("verdict", "flaws", "uncertain")},
                         "B": {k: v["B"].get(k) for k in ("verdict", "flaws", "uncertain")}})
    for iid, v in d["agreed"].items():
        if agreed and iid not in queued and v["flaws"]:
            todo.append({"id": iid, "mode": "agreed", "flaws": v["flaws"]})
    for t in todo:
        r = by[t["id"]]
        t.update(grid=str(ldir / "grid" / f"{t['id']}.jpg"), view=str(ldir / "view" / f"{t['id']}.jpg"), request=r.get("request", ""),
                 generation_prompt=r.get("gen_prompt", ""))
    start = len(list((ldir / "adj").glob("c*.json")))
    made = []
    for k in range(0, len(todo), batch):
        f = ldir / "adj" / f"c{start + k // batch:02d}.json"
        f.write_text(json.dumps(todo[k:k + batch], indent=1))
        made.append(f.name)
    return made


# ---------------------------------------------------------------- final set
def flaw_class(t: str) -> str:
    t = t.split("|")[0]
    return "text" if t == "text" else "structural" if t in STRUCTURAL else "other"


def split_ids(rows: list[dict], seed: int = 14, test_share: float = 0.5) -> dict:
    """stratified by source and by major-flawed/minor-only/clean"""
    rnd = random.Random(seed)
    groups: dict[tuple, list[str]] = {}
    for r in rows:
        st = "major" if any(f["severity"] == "major" for f in r["flaws"]) else "minor" if r["flaws"] else "clean"
        groups.setdefault((r["source"], st), []).append(r["id"])
    dev, test = [], []
    for k in sorted(groups):
        ids = sorted(groups[k]); rnd.shuffle(ids)
        n = int(round(len(ids) * test_share))
        test += ids[:n]; dev += ids[n:]
    return {"dev": sorted(dev), "test": sorted(test)}


def freeze_split(rows: list[dict], path: Path) -> dict:
    """keep every id already in split.json where it is; split only new ids (stratified among themselves),
    so screening can start on the first adjudicated tranche and later tranches never move an image"""
    old = json.loads(path.read_text()) if path.exists() else {"dev": [], "test": []}
    placed = set(old["dev"]) | set(old["test"])
    sp = split_ids([r for r in rows if r["id"] not in placed])
    return {"dev": sorted(set(old["dev"]) | set(sp["dev"])), "test": sorted(set(old["test"]) | set(sp["test"]))}


STOP = set("this that with from into than then they them there their have been were what which while where when also only just more most some very over under onto upon its it's the and are has not but one two".split())


def auto_cues(f: dict) -> list | None:
    """cue groups for an agreed flaw without adjudicator cues: the word stems (first 5 letters, 4+ letter words) both labellers'
    notes share, as one group; text flaws keep None (the matcher's lettering cues apply)"""
    if str(f.get("type", "")).split("|")[0] == "text":
        return None
    stems = lambda t: {w[:5] for w in re.findall(r"[a-z]{4,}", str(t or "").lower()) if w not in STOP}  # noqa: E731
    shared = sorted(stems(f.get("note_a")) & stems(f.get("note_b")))
    return [shared] if shared else None


def batch_ids(ldir: Path, upto: str | None) -> set | None:
    """ids in batches b00..upto (None: no limit)"""
    if not upto:
        return None
    return {x["id"] for f in sorted((ldir / "batches").glob("b*.json")) if f.stem <= upto for x in json.loads(f.read_text())}


def final(ldir: Path, pool: list[dict], out: Path, upto: str | None = None) -> dict:
    d = json.loads((ldir / "diff.json").read_text())
    adj = {}
    for f in sorted((ldir / "C").glob("*.json")):
        for it in json.loads(f.read_text()).get("items", []):
            adj[it["id"]] = it
    # Project rule: Civitai's rating decides safety for the rated-safe sets; a labeller's "unsafe" mark is kept as a
    # note on the row and no longer drops the image (the minor exclusion stays at pool selection, vision_r14_set.MINOR)
    unsafe = {i for who in ("A", "B") for i, it in load_pass(ldir, who).items() if it.get("unsafe")} | {i for i, it in adj.items() if it.get("unsafe")}
    keep = batch_ids(ldir, upto)
    rows, missing = [], []
    for r in pool:
        iid = r["id"]
        if keep is not None and iid not in keep:
            continue
        if iid in adj:
            lab, by = adj[iid], "adjudicated"
        elif iid in d["agreed"]:
            lab, by = d["agreed"][iid], "agreed"
        else:
            missing.append(iid); continue
        flaws = []
        for f in lab.get("flaws", []):
            t = str(f.get("type", "")).split("|")[0]
            fl = {"type": t, "severity": f.get("severity", "major"), "region": f["box"], "note": f.get("note") or f.get("note_a") or "", "class": flaw_class(t)}
            cues = f.get("cues") if "cues" in f else (auto_cues(f) if by == "agreed" else None)
            if cues:
                fl["cues"] = cues
            flaws.append(fl)
        rows.append({**{k: v for k, v in r.items() if k != "prior"}, "prior": r.get("prior"), "role": "flawed" if flaws else "clean", "flaws": flaws,
                     "label_by": by, "verified": "two independent labellers (A, B) and an adjudicator for disagreements",
                     **({"labeller_marked_unsafe": True} if iid in unsafe else {})})
    sp = freeze_split(rows, out.parent / "split.json")
    test = set(sp["test"])
    for r in rows:
        r["split"] = "test" if r["id"] in test else "dev"
    out.write_text(json.dumps(rows, indent=1))
    (out.parent / "split.json").write_text(json.dumps(sp, indent=1))
    return {"images": len(rows), "missing": len(missing), "labeller_marked_unsafe": len(unsafe & {r["id"] for r in rows}), "flawed": sum(r["role"] == "flawed" for r in rows),
            "major": sum(any(f["severity"] == "major" for f in r["flaws"]) for r in rows), "dev": len(sp["dev"]), "test": len(sp["test"])}


def parse_lean(text: str) -> dict | None:
    """the JSON object in a lean per-image labeller reply (fences and chatter tolerated)"""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def lean_batch(ldir: Path, name: str, src: str = "B_lean", who: str = "B") -> dict:
    """assemble per-image lean replies (LABEL/B_lean/ID.json) into a labeller file LABEL/B/bNN.json once every image of the
    batch has a parsable reply; severity 2-3 is major, 1 minor"""
    items = json.loads((ldir / "batches" / f"{name}.json").read_text())
    out = []
    for it in items:
        f = ldir / src / f"{it['id']}.json"
        d = parse_lean(f.read_text()) if f.is_file() else None
        if d is None:
            return {"batch": name, "ready": False, "missing": it["id"]}
        flaws = [{"box": x.get("box"), "type": x.get("type"), "severity": "major" if (x.get("severity") or 0) >= 2 else "minor",
                  "note": x.get("evidence", "")} for x in d.get("flaws", []) if isinstance(x.get("box"), list) and len(x["box"]) == 4]
        row = {"id": it["id"], "verdict": "flawed" if flaws else "clean", "flaws": flaws, "uncertain": []}
        if d.get("unsafe"):
            row["unsafe"] = True
        out.append(row)
    (ldir / who / f"{name}.json").write_text(json.dumps({"labeller": f"{who}-lean-haiku", "items": out}, indent=1))
    return {"batch": name, "ready": True, "flawed": sum(r["verdict"] == "flawed" for r in out)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "zoom", "diff", "adjprep", "final", "lean"])
    ap.add_argument("--dir", required=True); ap.add_argument("--pool"); ap.add_argument("--out"); ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--agreed", action="store_true", help="adjprep: also queue agreed flawed images for cues")
    ap.add_argument("--upto", help="final: only batches b00..UPTO (a tranche whose adjudication is complete)")
    ap.add_argument("rest", nargs="*")
    a = ap.parse_intermixed_args(argv)
    ldir = Path(a.dir)
    if a.mode == "prep":
        pool = json.loads(Path(a.pool).read_text())
        prep(pool, ldir, a.batch)
        Path(a.pool).write_text(json.dumps(pool, indent=1))
        print(json.dumps({"images": len(pool), "batches": len(list((ldir / "batches").glob("b*.json")))}))
    elif a.mode == "zoom":
        print(zoom(ldir, a.rest[0], a.rest[1:5], a.out))
    elif a.mode == "diff":
        print(json.dumps(diff(ldir)))
    elif a.mode == "adjprep":
        print(json.dumps(adjprep(ldir, json.loads(Path(a.pool).read_text()), a.batch, a.agreed)))
    elif a.mode == "lean":
        print(json.dumps([lean_batch(ldir, b) for b in a.rest]))
    else:
        print(json.dumps(final(ldir, json.loads(Path(a.pool).read_text()), Path(a.out), a.upto)))


if __name__ == "__main__":
    main()
