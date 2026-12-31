"""Round 12 labelling tools for the broad set (36 references x 6 renders).

  sheets   --manifest M --home HOME --out DIR   writes one side-by-side sheet per render (reference left, render right, id under it) and items.json
  blind    --items DIR/items.json --home HOME --out DIR --n 24   a stratified blind sample for the gallery Label page (label_sample.json + private key)
  merge    --items ... --labels labels_claude_r12.json           truth rows for the bench: {"id","subject","style","group","cand","ref","defect","kinds","note"}
Rubric (as in round 8): fail on extra, missing or fused fingers and broken hands; missing, extra or wrong accessories, parts or text; wrong hair, outfit,
material or colour that reads as a different colour (not lighting); broken anatomy, geometry or proportions; wrong or garbled lettering; visible artefacts.
Not defects: pose, angle, framing, lighting, background and rendering-style choices; details the reference does not determine; defects the reference itself shows.
"""
import argparse, json, random
from pathlib import Path

from PIL import Image, ImageDraw


def items_from(manifest, home):
    m = json.loads((Path(home) / manifest).read_text())
    out = []
    for s in m["job"]["steps"]:
        sid = s["id"]; ref = s["references"][0]
        cand = Path(manifest).parent / sid / "pass-01.png"
        if (Path(home) / cand).is_file():
            base = Path(ref).stem
            out.append({"id": sid, "ref": ref, "cand": str(cand), "subject": base, "style": base.rsplit("_", 0)[0], "prompt": s["prompt"]})
    return out


def sheets(a):
    home = Path(a.home); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = items_from(a.manifest, home)
    for it in items:
        r = Image.open(home / it["ref"]).convert("RGB"); c = Image.open(home / it["cand"]).convert("RGB")
        H = a.height; r = r.resize((int(r.width * H / r.height), H), Image.LANCZOS); c = c.resize((int(c.width * H / c.height), H), Image.LANCZOS)
        sh = Image.new("RGB", (r.width + c.width + 30, H + 24), "white"); sh.paste(r, (0, 24)); sh.paste(c, (r.width + 30, 24))
        d = ImageDraw.Draw(sh); d.text((4, 4), f"REFERENCE {it['subject']}", fill="black"); d.text((r.width + 34, 4), f"RENDER {it['id']}: {it['prompt'][:90]}", fill="black")
        sh.save(out / f"{it['id']}.jpg", quality=90)
    (out / "items.json").write_text(json.dumps(items, indent=1)); print(len(items), "sheets ->", out)


def group_of(subject, table):
    return table.get(subject, "?")


def blind(a):
    home = Path(a.home); items = json.loads(Path(a.items).read_text()); rng = random.Random(a.seed)
    by = {}
    for it in items:
        by.setdefault(it["subject"], []).append(it)
    pick = []
    if a.labels and a.defects:   # a fixed number of renders my labels call defective, so a blind 24 holds enough of them; the key stays private
        bad = {json.loads(l)["id"] for l in Path(a.labels).read_text().splitlines() if l.strip() and json.loads(l)["verdict"] == "fail"}
        pool = [it for it in items if it["id"] in bad]; rng.shuffle(pool)
        seen = set()
        for it in pool:
            if it["subject"] not in seen and len(pick) < a.defects:
                pick.append(it); seen.add(it["subject"])
        items = [it for it in items if it not in pick and it["id"] not in bad]; by = {}
        for it in items:
            by.setdefault(it["subject"], []).append(it)
    subjects = sorted(by); rng.shuffle(subjects)
    for s in subjects:   # one render per subject first, then more until n
        pick.append(rng.choice(by[s]))
        if len(pick) == a.n:
            break
    while len(pick) < a.n:
        c = rng.choice(items)
        if c not in pick:
            pick.append(c)
    rng.shuffle(pick)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sample = {"title": "r12 broad set: blind sample of 24 (characters, creatures, objects, vehicles, buildings, rooms, scenery, food, signs)", "kinds": ["hands", "hair", "accents", "proportions", "anatomy", "outfit", "artefact", "text", "other"],
              "answers": "labels_owner.json", "items": [{"id": f"b{i + 1:02d}", "ref": p["ref"], "cand": p["cand"], "caption": f"{p['subject'].replace('_', ' ')}"} for i, p in enumerate(pick)]}
    (out / "label_sample.json").write_text(json.dumps(sample, indent=1))
    (out / "label_sample_key.json").write_text(json.dumps({"note": "Private map from blind ids to r12 item ids; not served to the label page.", "ids": {f"b{i + 1:02d}": p["id"] for i, p in enumerate(pick)}}, indent=1))
    print(len(pick), "blind items,", len({p["subject"] for p in pick}), "subjects")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheets"); s.add_argument("--manifest", required=True); s.add_argument("--home", required=True); s.add_argument("--out", required=True); s.add_argument("--height", type=int, default=760)
    b = sub.add_parser("blind"); b.add_argument("--items", required=True); b.add_argument("--home", required=True); b.add_argument("--out", required=True); b.add_argument("--n", type=int, default=24); b.add_argument("--labels"); b.add_argument("--defects", type=int, default=0); b.add_argument("--seed", type=int, default=1219)
    a = ap.parse_args(); {"sheets": sheets, "blind": blind}[a.cmd](a)
