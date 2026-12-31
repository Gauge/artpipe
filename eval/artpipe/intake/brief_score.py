"""Score a character brief against a hand-made reference brief of the same images.

    python eval/artpipe/intake/brief_score.py CANDIDATE_DIR REFERENCE_DIR

References are matched by file SHA-256 and views by their measured label (front, back, side), so IDs and
names may differ. One point each for: every reference role found with the same source image and view;
the same answer keys; every reference outfit or accessory item matched by a candidate item box on the
same view (box IoU >= 0.3, names ignored; names are listed); approval with no open conflict.
Roles taken from a different source than the reference's are errors; roles the reference lacks are listed.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def _load(d):
    p = Path(d)
    return json.loads((p if p.suffix == ".json" else p / "brief.json").read_text())


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def _roles(doc):
    out = {}
    for r in doc["roles"]:
        if r.get("status") == "rejected":
            continue
        ref = doc["references"][r["ref"]]
        views = ref.get("views") or {}
        v = r.get("view") or (next(iter(views)) if len(views) == 1 else None)
        label = (views.get(v) or {}).get("label") if len(views) > 1 else "single"
        out.setdefault(r["role"], set()).add((ref["sha256"], label))
    return out


def _keys(doc):
    out = set()
    for a in doc.get("answer_keys", []):
        ref = doc["references"][a["ref"]]
        out.add((ref["sha256"], (ref.get("views", {}).get(a.get("view")) or {}).get("label") if a.get("view") else "all"))
    return out


def _items(doc):
    """{(sha, label): [(name, box, base)]} from outfit and accessories targets, boxes in source-image pixels
    (views of one image may be cropped differently by two runs; a single view is labelled "single")."""
    out = {}
    for rid, t in (doc.get("targets") or {}).items():
        if t["role"] not in ("outfit", "accessories"):
            continue
        ref = doc["references"][t["ref"]]
        views = ref.get("views") or {}
        view = views.get(t["view"]) or (next(iter(views.values())) if len(views) == 1 else {})
        label = view.get("label") if len(views) > 1 else "single"
        ox, oy = view.get("offset") or (0, 0)
        for n, rec in (t["values"].get("items") or {}).items():
            if rec.get("found"):
                b = rec["box"]
                out.setdefault((ref["sha256"], label), []).append((n, [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy],
                                                                   rec.get("base")))
    return out


def score(cand_dir, ref_dir) -> dict:
    c, r = _load(cand_dir), _load(ref_dir)
    names = {v["sha256"]: k for k, v in r["references"].items()}
    cr, rr = _roles(c), _roles(r)
    pts, total, detail = 0, 0, {"roles": {}, "wrong_source": [], "extra": [], "items": {}}
    for role, srcs in rr.items():
        for s in srcs:
            total += 1
            ok = s in cr.get(role, set())
            pts += ok
            detail["roles"][f"{role}@{names.get(s[0], '?')}/{s[1]}"] = ok
    for role, srcs in cr.items():
        for s in srcs - rr.get(role, set()):
            (detail["wrong_source"] if role in rr else detail["extra"]).append(f"{role}@{names.get(s[0], 'other')}/{s[1]}")
    total += 1
    keys_ok = _keys(c) == _keys(r)
    pts += keys_ok
    detail["answer_keys"] = keys_ok
    ci, ri_ = _items(c), _items(r)
    for key, items in ri_.items():
        for n, box, base in items:
            total += 1
            m = max(((_iou(box, b2), n2) for n2, b2, _ in ci.get(key, [])), default=(0, None))
            ok = m[0] >= 0.3
            pts += ok
            detail["items"][f"{names.get(key[0], '?')}/{key[1]}:{n}"] = m[1] if ok else None
    total += 1
    appr = c["approval"].get("status") == "approved" and not [x for x in c["conflicts"] if x.get("status") == "open"]
    pts += appr
    detail["approved"] = appr
    detail["names"] = sorted({n for items in ci.values() for n, _, _ in items})
    return {"score": round(pts / total, 3), "points": pts, "of": total, "errors": len(detail["wrong_source"]),
            "detail": detail}


if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=1))
