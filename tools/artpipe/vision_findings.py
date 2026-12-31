"""Typed checklist, reply parser and spatial agreement from the round 13 vision study."""
import json
import re


SCHEMA = ("For each irregularity give: kind (a name from the list), image (the number of the image where you see it), box [x0,y0,x1,y1] in that image "
          "on a 0-1000 scale, severity (1 minor, 2 clear, 3 severe), confidence (0 to 1), evidence (one short sentence saying what you see).\n")
JSON_TAIL = ("If you find nothing, return an empty list. Reply with JSON only: {\"findings\": [{\"kind\": \"...\", \"image\": 1, \"box\": [0,0,0,0], "
             "\"severity\": 1, \"confidence\": 0.5, \"evidence\": \"...\"}]}")
CHECKS = {
    "hands_fingers": "count the fingers on every visible hand; check each finger joins the palm and hands do not melt into what they hold",
    "limbs_body": "count arms, legs, tails, wings; follow each from body to tip; look for a third arm, a missing foot or a limb that bends where there is no joint",
    "face": "check eyes, nose, mouth and ears are present once, placed and sized consistently",
    "artifact": "look for smears, blotches, broken edges and stray marks",
    "geometry_perspective": "follow every straight edge, wheel, frame, railing and roofline; they should connect and share one perspective",
    "texture_pattern": "look for patterns that break, melt or change abruptly",
    "merged_or_duplicated_parts": "look for an object or part that appears twice (two hoods, two sterns, extra wheels), objects fused together, or parts floating with no support",
    "lettering": "read every word letter by letter, including small signs, labels and badges; report garbled, misspelled, mirrored or nonsense letters",
}
STYLE_RULE = ("Not irregularities: colour shifts that follow from the scene lighting; the chosen style, pose, angle, framing, background or level of detail; "
              "stylisation that is consistent across the picture.")


def typed() -> str:
    items = "\n".join(f"- {k}: {CHECKS[k]}" for k in CHECKS)
    return (f"Inspect the picture closely. Image 1 shows the whole picture.\nList every irregularity you can find. Work through each check in turn:\n{items}\n"
            f"{SCHEMA}{STYLE_RULE}\n{JSON_TAIL}")


def iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def centre_in(a, b) -> bool:
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return b[0] <= cx <= b[2] and b[1] <= cy <= b[3]


def same_place(a, b) -> bool:
    return iou(a, b) >= 0.1 or centre_in(a, b) or centre_in(b, a)


def cluster(looks: list[dict], unit_of) -> list[dict]:
    """greedy clustering of all findings on one image by place; clusters carry members and distinct units"""
    fs = []
    for lk in looks:
        u = unit_of(lk)
        for f in lk["findings"]:
            fs.append((float(f.get("confidence") or 0.5), u, f))
    fs.sort(key=lambda x: -x[0])
    cl = []
    for conf, u, f in fs:
        for c in cl:
            if same_place(c["box"], f["box"]):
                c["members"].append((u, f))
                c["units"].add(u)
                break
        else:
            cl.append({"box": f["box"], "members": [(u, f)], "units": {u}})
    for c in cl:
        c["support"] = len(c["units"])
        c["severity"] = max(int(f.get("severity") or 1) for _, f in c["members"])
    return cl


def to_whole(f: dict, regions: list, mirrors: list):
    """box of a finding (0-1000 in its own image) -> [x0,y0,x1,y1] in 0-1 of the original, or None."""
    try:
        k = int(f.get("image", 1) or 1) - 1
        b = [float(x) for x in f["box"]]
        if not 0 <= k < len(regions) or len(b) != 4:
            return None
        b = [min(1000.0, max(0.0, v)) / 1000 for v in b]
        if mirrors[k]:
            b = [1 - b[2], b[1], 1 - b[0], b[3]]
        rx0, ry0, rx1, ry1 = regions[k]
        w = [rx0 + b[0] * (rx1 - rx0), ry0 + b[1] * (ry1 - ry0), rx0 + b[2] * (rx1 - rx0), ry0 + b[3] * (ry1 - ry0)]
        return [round(min(w[0], w[2]), 4), round(min(w[1], w[3]), 4), round(max(w[0], w[2]), 4), round(max(w[1], w[3]), 4)]
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def parse_any(txt: str):
    """a JSON object or a bare list of findings, with or without a code fence (thinking blocks dropped)."""
    t = re.sub(r"<think>.*?</think>", "", txt or "", flags=re.S).strip()
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    for cand in (t, t[t.find("["): t.rfind("]") + 1] if "[" in t else "", t[t.find("{"): t.rfind("}") + 1] if "{" in t else ""):
        try:
            v = json.loads(cand)
        except ValueError:
            continue
        if isinstance(v, list):
            return {"findings": v}
        if isinstance(v, dict):
            return v
    return None
