"""No-reference evaluation ground truth for the r12 broad set (36 references + 216 renders), labelled in two blind passes and adjudicated.

Each image is judged alone at full resolution with its generation prompt; a render also gets the text of its design (the reference job's prompt),
never the reference image. See docs/dev/map/vision-review.md. Each row records a description and findings (kind, box, severity by propagation, why,
evidence, confidence), prompt adherence per fixed element, fitness for downstream reference use, clean, and a score from a fixed rule.

  items    --home H --out DIR [--per 21]       DIR/items.json (one per image, with its element list) and DIR/batches_{a,b}.json (blind deals:
                                               no two images of one design family in a batch, different deals per pass)
  crop     --items DIR/items.json ID X0 Y0 X1 Y1 --out PNG [--min 768]   crop a normalised box and enlarge it (nearest for pixel art)
  put      --items DIR/items.json --file F.jsonl  validate one row (JSON on stdin) and append it to F
  check    --items DIR/items.json --pass DIR/pass_a     report missing or invalid rows
  compare  --items ... --a DIR/pass_a --b DIR/pass_b --out DIR/disagreements.jsonl    every disagreement per image
  show     --items ... --a ... --b ... --dis DIR/disagreements.jsonl ID     both rows and the disagreements, for the adjudicator
  adjput   --items ... --dis ... --file OUT/adjudication.jsonl    validate one adjudication record (stdin) and append it:
           {"id", "decisions": [{"field", "choice": "a|b|both|neither|merged", "reason"}] one per disagreement in order, "final": full row}
  final    --items ... --a ... --b ... --adj DIR/adjudication.jsonl --out DIR   labels.jsonl and AGREEMENT.md; records with
           "type": "consistency" ({"id", "changes": [reasons], "final": row}) apply a uniform rule on top of the agreed or adjudicated row
Score rule (fixed): quality = max(0, 100 - 35 per major - 10 per minor); adherence = share of elements present; score = round(quality * adherence).
"""
import argparse, json, random, re, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reviewer_set_r12 import STYLES, SUBJECTS, VIEWS  # noqa: E402

KINDS = ["hands", "anatomy", "proportions", "geometry", "parts", "accents", "text", "artefact", "matte", "tiling", "other"]
NEAR = [{"hands", "anatomy", "proportions"}, {"parts", "accents"}, {"geometry", "artefact", "other", "tiling", "matte"}, {"text"}]
FIT = ["full_subject_in_frame", "key_parts_unoccluded", "background", "outline_readable", "resolution_adequate"]
SET = "output/tuning/r12/set"
# identity elements of each design, in the design prompt's words
ELEMENTS = {
    "ranger_girl": ["young ranger", "green hooded cloak", "leather satchel", "silver brooch"],
    "pixel_knight": ["knight", "blue armour", "red plume", "round shield"],
    "market_vendor": ["smiling market vendor", "orange apron", "striped scarf"],
    "old_traveller": ["old traveller", "white beard", "brown coat", "walking stick"],
    "fox_spirit": ["small fox spirit", "two tails", "red ribbon around its neck"],
    "stone_golem": ["stone golem", "moss covering", "glowing blue eyes"],
    "forest_dragon": ["dragon", "green scales", "amber horns", "small wings"],
    "robot_dog": ["friendly robot dog", "yellow body panel", "antenna on its back"],
    "crystal_staff": ["wooden staff", "purple crystal on top", "wrapped leather grip"],
    "potion_bottle": ["round glass bottle", "cork stopper", "teal liquid", "paper label"],
    "iron_lantern": ["antique iron lantern", "glass panel", "chain handle"],
    "armchair": ["mustard yellow armchair", "wooden legs", "patterned cushion"],
    "rocket_ship": ["small retro rocket ship", "red fins", "round windows"],
    "delivery_van": ["vintage delivery van", "blue body", "cream roof"],
    "sail_boat": ["small wooden sailing boat", "white sail", "red flag"],
    "hover_bike": ["futuristic hover bike", "glowing orange engine ring", "black seat"],
    "stone_cottage": ["stone cottage", "thatched roof", "green door", "chimney with smoke"],
    "pixel_castle": ["small castle", "two towers", "drawbridge", "blue banners"],
    "lighthouse": ["lighthouse", "red and white stripes", "rocky outcrop"],
    "market_stall": ["wooden market stall", "striped awning", "crates of fruit"],
    "reading_nook": ["cosy reading nook", "armchair", "floor lamp", "bookshelf"],
    "alchemy_lab": ["alchemy workshop", "wooden table", "glass flasks", "hanging herb bundle"],
    "kitchen_scene": ["small sunny kitchen", "wooden table", "blue kettle", "window"],
    "cabin_bedroom": ["log cabin bedroom", "quilt", "lantern", "round rug"],
    "mountain_lake": ["mountain lake", "pine trees", "small wooden jetty"],
    "desert_ruins": ["sandstone ruins", "desert", "two palm trees"],
    "pixel_forest": ["forest clearing", "campfire", "tent"],
    "floating_islands": ["three floating islands", "waterfalls", "rope bridges"],
    "layer_cake": ["three-layer strawberry cake", "white frosting", "fresh berries", "plate"],
    "ramen_bowl": ["bowl of ramen", "egg", "green onions", "pair of chopsticks"],
    "fruit_basket": ["wicker basket", "apples", "pears", "grapes"],
    "tea_set": ["ceramic teapot", "two cups", "plate of biscuits"],
    "cafe_sign": ["hanging wooden cafe sign", "text \"MOON CAFE\" in white painted letters", "crescent moon"],
    "shop_front": ["bakery shop front", "sign with text \"FRESH BREAD\"", "sign above the door"],
    "poster": ["travel poster", "title \"VISIT THE COAST\" in bold letters", "lighthouse illustration"],
    "potion_label": ["bottle", "paper label", "text \"ELIXIR No. 7\" in neat handwriting"],
}
REF_EXTRA = {"ranger_girl": ["full body, standing", "plain grey background"], "pixel_knight": ["full body, standing", "plain background"],
             "market_vendor": ["full body, standing", "plain background"], "old_traveller": ["full body", "plain background"]}
for _s in ["fox_spirit", "stone_golem", "forest_dragon", "robot_dog"]:
    REF_EXTRA[_s] = ["full body", "plain background"]
for _s in ["crystal_staff", "potion_bottle", "iron_lantern", "armchair", "rocket_ship", "delivery_van", "sail_boat", "hover_bike"]:
    REF_EXTRA[_s] = ["plain background"]


def build_items(home):
    home = Path(home); rjob = json.loads((home / SET / "refs_job.json").read_text())["steps"]
    vjob = json.loads((home / SET / "renders_job.json").read_text())["steps"]
    rprompt = {s["id"]: s["prompt"] for s in rjob}
    truth = {r["id"]: r for r in json.loads((home / SET / "set_truth.json").read_text())}  # only for image paths
    items = []
    for group, sid, subj, style in SUBJECTS:
        fam = f"{style}_{sid}"; ref = home / SET / "refs" / f"{fam}.png"
        items.append({"id": fam, "role": "reference", "family": fam, "group": group, "subject": sid, "style": style, "path": str(ref),
                      "prompt": rprompt[fam], "design_text": None,
                      "elements": ELEMENTS[sid] + REF_EXTRA.get(sid, []) + [f"style: {STYLES[style]}"]})
    for s in vjob:
        fam = s["id"].split("__")[0]; it0 = next(i for i in items if i["id"] == fam)
        view = s["prompt"].split(". ")[0].replace("the same ", "", 1)
        view = re.sub(r"^(character|creature|object|vehicle|building|room|place|dish|item) ", "", view)
        items.append({"id": s["id"], "role": "render", "family": fam, "group": it0["group"], "subject": it0["subject"], "style": it0["style"],
                      "path": truth[s["id"]]["cand"], "prompt": s["prompt"], "design_text": it0["prompt"],
                      "elements": [f"view/scene: {view}"] + ELEMENTS[it0["subject"]] + [f"style: {STYLES[it0['style']]}"]})
    from PIL import Image
    for it in items:
        it["size"] = list(Image.open(it["path"]).size)
    return items


def deal(items, per, seed):
    """Batches of `per` with at most one image of a family in each, by randomised greedy with restarts."""
    rng = random.Random(seed); n = -(-len(items) // per)
    for _ in range(2000):
        order = items[:]; rng.shuffle(order)
        fams = defaultdict(list)
        for it in order:
            fams[it["family"]].append(it["id"])
        batches = [[] for _ in range(n)]; ok = True
        for fam in sorted(fams, key=lambda f: rng.random()):
            free = sorted(range(n), key=lambda b: (len(batches[b]), rng.random()))
            free = [b for b in free if len(batches[b]) < per]
            if len(free) < len(fams[fam]):
                ok = False; break
            for b, iid in zip(free, fams[fam]):
                batches[b].append(iid)
        if ok:
            for b in batches:
                rng.shuffle(b)
            return batches
    raise SystemExit("no deal found")


def cmd_items(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); items = build_items(a.home)
    (out / "items.json").write_text(json.dumps(items, indent=1))
    for p, seed in (("a", 101), ("b", 202)):
        (out / f"batches_{p}.json").write_text(json.dumps(deal(items, a.per, seed), indent=0))
    print(len(items), "items ->", out)


def load_items(path):
    return {i["id"]: i for i in json.loads(Path(path).read_text())}


def cmd_crop(a):
    from PIL import Image
    it = load_items(a.items)[a.id]; im = Image.open(it["path"]).convert("RGB"); W, H = im.size
    x0, y0, x1, y1 = (max(0.0, min(1.0, float(v))) for v in (a.x0, a.y0, a.x1, a.y1))
    c = im.crop((int(x0 * W), int(y0 * H), max(int(x1 * W), int(x0 * W) + 2), max(int(y1 * H), int(y0 * H) + 2)))
    k = max(1, a.min // max(c.size)) if it["style"] == "pixel_art" else max(1.0, a.min / max(c.size))
    rs = Image.NEAREST if it["style"] == "pixel_art" else Image.LANCZOS
    c = c.resize((int(c.width * k), int(c.height * k)), rs); Path(a.out).parent.mkdir(parents=True, exist_ok=True); c.save(a.out)
    print(a.out, c.size, f"from {W}x{H} px box {int(x0 * W)},{int(y0 * H)}-{int(x1 * W)},{int(y1 * H)}")


def validate(row, items):
    e = []; it = items.get(row.get("id"))
    if not it:
        return ["unknown id"]
    d = row.get("description") or {}
    for k in ["subject", "style", "view_pose", "figure_count", "items", "colours", "text", "composition"]:
        if k not in d:
            e.append(f"description.{k} missing")
    for i, f in enumerate(row.get("findings", [])):
        if f.get("kind") not in KINDS:
            e.append(f"finding {i} kind")
        b = f.get("box")
        if not (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in b) and b[0] < b[2] and b[1] < b[3]):
            e.append(f"finding {i} box must be [x0,y0,x1,y1] normalised with x0<x1, y0<y1")
        if f.get("severity") not in ("major", "minor"):
            e.append(f"finding {i} severity")
        for k in ("why", "evidence"):
            if not str(f.get(k, "")).strip():
                e.append(f"finding {i} {k}")
        if f.get("confidence") not in ("high", "medium", "low"):
            e.append(f"finding {i} confidence high|medium|low")
    adh = row.get("adherence", [])
    if [x.get("element") for x in adh] != it["elements"]:
        e.append(f"adherence elements must be exactly, in order: {it['elements']}")
    if any(x.get("status") not in ("present", "missing", "wrong", "n/a") for x in adh):
        e.append("adherence status present|missing|wrong|n/a (n/a only when the requested view or crop legitimately hides it)")
    fit = row.get("fitness") or {}
    for k in FIT:
        if k not in fit:
            e.append(f"fitness.{k} missing")
    if fit.get("background") not in ("plain", "busy"):
        e.append("fitness.background plain|busy")
    if row.get("clean") is not (len(row.get("findings", [])) == 0):
        e.append("clean must be true exactly when findings is empty")
    if "content_ok" not in row:
        e.append("content_ok (true when clothed and non-explicit) missing")
    return e


def cmd_put(a):
    items = load_items(a.items); row = json.loads(sys.stdin.read()); err = validate(row, items)
    if err:
        print("INVALID:", *err, sep="\n  "); sys.exit(1)
    f = Path(a.file); f.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    rows = [r for r in rows if r["id"] != row["id"]] + [row]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows)); print("ok", row["id"], f"{len(row['findings'])} findings")


def load_pass(d):
    rows = {}
    for f in sorted(Path(d).glob("*.jsonl")):
        for l in f.read_text().splitlines():
            if l.strip():
                r = json.loads(l); rows[r["id"]] = r
    return rows


def cmd_check(a):
    items = load_items(a.items); rows = load_pass(a.pass_dir)
    miss = [i for i in items if i not in rows]; bad = {i: validate(r, items) for i, r in rows.items() if validate(r, items)}
    print(f"{len(rows)} rows, {len(miss)} missing, {len(bad)} invalid"); print("missing:", miss[:40]); print("invalid:", json.dumps(bad)[:2000])


def overlap(b1, b2):
    ix = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0])); iy = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1])); inter = ix * iy
    u = (b1[2] - b1[0]) * (b1[3] - b1[1]) + (b2[2] - b2[0]) * (b2[3] - b2[1]) - inter
    cin = lambda b, o: o[0] <= (b[0] + b[2]) / 2 <= o[2] and o[1] <= (b[1] + b[3]) / 2 <= o[3]
    return inter / u if u else 0, cin(b1, b2) or cin(b2, b1)


def near(k1, k2):
    return k1 == k2 or any(k1 in g and k2 in g for g in NEAR)


def match(fa, fb, any_kind=False):
    """Greedy pairs of findings: compatible kinds and boxes that overlap (IoU >= 0.05 or a centre inside the other box)."""
    pairs, used = [], set()
    cand = []
    for i, x in enumerate(fa):
        for j, y in enumerate(fb):
            iou, cin = overlap(x["box"], y["box"])
            if (any_kind or near(x["kind"], y["kind"])) and (iou >= 0.05 or cin):
                cand.append((-(iou + (x["kind"] == y["kind"])), i, j))
    ui = set()
    for _, i, j in sorted(cand):
        if i not in ui and j not in used:
            pairs.append((i, j)); ui.add(i); used.add(j)
    return pairs, [i for i in range(len(fa)) if i not in ui], [j for j in range(len(fb)) if j not in used]


def diff(it, ra, rb):
    out = []
    if ra["clean"] != rb["clean"]:
        out.append({"field": "clean", "a": ra["clean"], "b": rb["clean"]})
    pairs, oa, ob = match(ra["findings"], rb["findings"])
    for i, j in pairs:
        x, y = ra["findings"][i], rb["findings"][j]
        if x["severity"] != y["severity"]:
            out.append({"field": "severity", "a": x, "b": y})
        elif x["kind"] != y["kind"]:
            out.append({"field": "kind", "a": x, "b": y})
    out += [{"field": "finding_only_a", "a": ra["findings"][i]} for i in oa] + [{"field": "finding_only_b", "b": rb["findings"][j]} for j in ob]
    for x, y in zip(ra["adherence"], rb["adherence"]):
        if x["status"] != y["status"]:
            out.append({"field": "adherence", "element": x["element"], "a": x, "b": y})
    for k in FIT:
        if ra["fitness"][k] != rb["fitness"][k]:
            out.append({"field": f"fitness.{k}", "a": ra["fitness"][k], "b": rb["fitness"][k]})
    if str(ra["description"]["figure_count"]) != str(rb["description"]["figure_count"]):
        out.append({"field": "figure_count", "a": ra["description"]["figure_count"], "b": rb["description"]["figure_count"]})
    if ra["content_ok"] != rb["content_ok"]:
        out.append({"field": "content_ok", "a": ra["content_ok"], "b": rb["content_ok"]})
    return out


def cmd_compare(a):
    items = load_items(a.items); A, B = load_pass(a.a), load_pass(a.b); n = 0
    with open(a.out, "w") as f:
        for iid, it in items.items():
            d = diff(it, A[iid], B[iid])
            if d:
                n += 1; f.write(json.dumps({"id": iid, "style": it["style"], "group": it["group"], "role": it["role"], "disagreements": d}) + "\n")
    print(n, "images with disagreements ->", a.out)


def load_dis(path):
    return {r["id"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}


def cmd_show(a):
    A, B = load_pass(a.a), load_pass(a.b); d = load_dis(a.dis)[a.id]
    slim = lambda r: {k: r[k] for k in ("description", "findings", "adherence", "fitness", "clean", "content_ok") if k in r}
    print(json.dumps({"disagreements": d["disagreements"], "a": slim(A[a.id]), "b": slim(B[a.id])}, indent=1))


def cmd_adjput(a):
    items = load_items(a.items); dis = load_dis(a.dis); rec = json.loads(sys.stdin.read()); iid = rec.get("id"); err = []
    if iid not in dis:
        err.append("id has no disagreements")
    else:
        n = len(dis[iid]["disagreements"]); dec = rec.get("decisions", [])
        if len(dec) != n:
            err.append(f"need exactly {n} decisions, one per disagreement in order")
        for i, x in enumerate(dec):
            if x.get("choice") not in ("a", "b", "both", "neither", "merged") or not str(x.get("reason", "")).strip():
                err.append(f"decision {i}: choice a|b|both|neither|merged and a reason")
            if x.get("field") != dis[iid]["disagreements"][min(i, n - 1)]["field"]:
                err.append(f"decision {i}: field must be {dis[iid]['disagreements'][min(i, n - 1)]['field']}")
        err += [f"final: {e}" for e in validate(rec.get("final") or {}, items)]
    if err:
        print("INVALID:", *err, sep="\n  "); sys.exit(1)
    f = Path(a.file); rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    rows = [r for r in rows if r["id"] != iid] + [rec]; f.write_text("".join(json.dumps(r) + "\n" for r in rows)); print("ok", iid)


def score(row):
    maj = sum(f["severity"] == "major" for f in row["findings"]); mi = len(row["findings"]) - maj
    q = max(0, 100 - 35 * maj - 10 * mi); ad = [x for x in row["adherence"] if x["status"] != "n/a"]; adh = sum(x["status"] == "present" for x in ad) / max(1, len(ad))
    return {"quality": q, "adherence": round(adh, 3), "score": round(q * adh), "rule": "quality=max(0,100-35*major-10*minor); score=quality*share present among applicable elements (n/a excluded)"}


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    po = sum(x == y for x, y in pairs) / n; pa = sum(x for x, _ in pairs) / n; pb = sum(y for _, y in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def cmd_final(a):
    items = load_items(a.items); A, B = load_pass(a.a), load_pass(a.b)
    adj, cons = {}, {}
    for l in Path(a.adj).read_text().splitlines():
        if l.strip():
            r = json.loads(l); (cons if r.get("type") == "consistency" else adj)[r["id"]] = r
    out = Path(a.out); rows = []
    for iid, it in items.items():
        d = diff(it, A[iid], B[iid])
        if d:
            if iid not in adj:
                raise SystemExit(f"{iid} has disagreements but no adjudication")
            row = adj[iid]["final"]; err = validate(row, items)
            if err:
                raise SystemExit(f"{iid} adjudicated row invalid: {err}")
            src = "adjudicated"
        else:
            row = A[iid]; src = "agreed"
        if iid in cons:  # a recorded rule-consistency change on top of the agreed or adjudicated row
            row = cons[iid]["final"]; src += "+consistency"
            if validate(row, items):
                raise SystemExit(f"{iid} consistency row invalid: {validate(row, items)}")
        rows.append({**row, "role": it["role"], "family": it["family"], "group": it["group"], "style": it["style"], "prompt": it["prompt"],
                     "design_text": it["design_text"], "path": it["path"], "size": it["size"], "score": score(row), "source": src})
    (out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # agreement between the blind passes
    stats = defaultdict(lambda: defaultdict(list))
    for iid, it in items.items():
        ra, rb = A[iid], B[iid]; pairs, oa, ob = match(ra["findings"], rb["findings"])
        majA = any(f["severity"] == "major" for f in ra["findings"]); majB = any(f["severity"] == "major" for f in rb["findings"])
        adh = [x["status"] == y["status"] for x, y in zip(ra["adherence"], rb["adherence"])]
        for key in ("all", f"style:{it['style']}", f"group:{it['group']}", f"role:{it['role']}"):
            s = stats[key]; s["clean"].append((not ra["clean"], not rb["clean"])); s["major"].append((majA, majB))
            s["fl"].append(len(match(ra["findings"], rb["findings"], any_kind=True)[0])); s["fm"].append(len(pairs)); s["fa"].append(len(ra["findings"])); s["fb"].append(len(rb["findings"]))
            s["adh"] += adh; s["full"].append(not diff(it, ra, rb))
            s["finalflawed"].append(not next(r for r in rows if r["id"] == iid)["clean"])
    def line(key):
        s = stats[key]; n = len(s["clean"]); ag = sum(x == y for x, y in s["clean"]) / n; k = kappa(s["clean"])
        mj = sum(x == y for x, y in s["major"]) / n; m = sum(s["fm"]); fa, fb = sum(s["fa"]), sum(s["fb"])
        f1 = 2 * m / (fa + fb) if fa + fb else 1.0; fl = 2 * sum(s["fl"]) / (fa + fb) if fa + fb else 1.0
        return (f"| {key.split(':')[-1]} | {n} | {ag:.0%} | {'-' if k is None else f'{k:.2f}'} | {mj:.0%} | {f1:.0%} ({m}/{fa}/{fb}) | {fl:.0%} | "
                f"{sum(s['adh']) / len(s['adh']):.0%} | {sum(s['full']) / n:.0%} | {sum(s['finalflawed'])} |"), ag, f1
    hdr = ("| group | images | clean/flawed agree | kappa | major-present agree | finding F1 (matched/A/B) | F1, location only | adherence agree | fully identical | flawed after adjudication |\n"
           "|---|---|---|---|---|---|---|---|---|---|")
    def table(prefix):
        ls = [line(k) for k in sorted(stats) if k.startswith(prefix)]
        return "\n".join([hdr] + [l for l, _, _ in sorted(ls, key=lambda t: (t[1], t[2]))])
    kinds = defaultdict(lambda: defaultdict(int)); sev = defaultdict(int)
    for r in rows:
        for f in r["findings"]:
            kinds[r["style"]][f["kind"]] += 1; sev[f["severity"]] += 1
    adjn = sum(1 for r in rows if r["source"].startswith("adjudicated")); consn = sum(1 for r in rows if "consistency" in r["source"])
    md = [f"# No-reference evaluation labels, r12 broad set: pass agreement", "",
          f"{len(rows)} images (36 references, 216 renders), labelled in two blind passes (A, B; fresh contexts, different batch deals, no family twice in a batch),"
          f" {adjn} images with at least one disagreement adjudicated against the image (adjudication.jsonl). Final: {sum(r['clean'] for r in rows)} clean,"
          f" {sum(not r['clean'] for r in rows)} flawed ({consn} rows then took a recorded rule-consistency change); findings {sev['major']} major, {sev['minor']} minor.", "",
          "Agreement is between the passes before adjudication. Rows are sorted weakest first (clean/flawed agreement, then finding F1)."
          " Finding match: compatible kinds (hands/anatomy/proportions, parts/accents, geometry/artefact/tiling/matte/other, text) and boxes with IoU >= 0.05"
          " or one centre inside the other.", "", "## Overall and by role", "", table("all"), table("role:").split("\n", 2)[2], "",
          "## By style", "", table("style:"), "", "## By subject group", "", table("group:"), "", "## Final finding kinds by style", "",
          "| style | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    md += [f"| {st} | " + " | ".join(str(kinds[st].get(k, 0)) for k in KINDS) + " |" for st in sorted(kinds)]
    md += ["", "## Final labels by style", "", "| style | images | clean | with a major finding | major | minor | commonest kinds |", "|---|---|---|---|---|---|---|"]
    for st in sorted({r["style"] for r in rows}):
        rs = [r for r in rows if r["style"] == st]; fs = [f for r in rs for f in r["findings"]]
        top = sorted(((sum(f["kind"] == k for f in fs), k) for k in KINDS), reverse=True)[:3]
        md.append(f"| {st} | {len(rs)} | {sum(r['clean'] for r in rs)} | {sum(any(f['severity'] == 'major' for f in r['findings']) for r in rs)} | "
                  f"{sum(f['severity'] == 'major' for f in fs)} | {sum(f['severity'] == 'minor' for f in fs)} | " + ", ".join(f"{k} {n}" for n, k in top if n) + " |")
    ch = defaultdict(lambda: defaultdict(int))
    for r in adj.values():
        for d in r["decisions"]:
            ch[d["field"].split(".")[0]][d["choice"]] += 1
    md += ["", "## Adjudication choices", "", "| disagreement | n | a | b | both | merged | neither |", "|---|---|---|---|---|---|---|"]
    md += [f"| {f} | {sum(v.values())} | " + " | ".join(str(v.get(c, 0)) for c in ("a", "b", "both", "merged", "neither")) + " |" for f, v in sorted(ch.items())]
    (out / "AGREEMENT.md").write_text("\n".join(md) + "\n"); print("wrote", out / "labels.jsonl", out / "AGREEMENT.md")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("items"); p.add_argument("--home", required=True); p.add_argument("--out", required=True); p.add_argument("--per", type=int, default=21)
    p = sp.add_parser("crop"); p.add_argument("--items", required=True); p.add_argument("id")
    for k in ("x0", "y0", "x1", "y1"):
        p.add_argument(k)
    p.add_argument("--out", required=True); p.add_argument("--min", type=int, default=768)
    p = sp.add_parser("put"); p.add_argument("--items", required=True); p.add_argument("--file", required=True)
    p = sp.add_parser("check"); p.add_argument("--items", required=True); p.add_argument("--pass", dest="pass_dir", required=True)
    p = sp.add_parser("compare"); p.add_argument("--items", required=True); p.add_argument("--a", required=True); p.add_argument("--b", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("show"); p.add_argument("--items", required=True); p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--dis", required=True); p.add_argument("id")
    p = sp.add_parser("adjput"); p.add_argument("--items", required=True); p.add_argument("--dis", required=True); p.add_argument("--file", required=True)
    p = sp.add_parser("final"); p.add_argument("--items", required=True); p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--adj", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(); {"items": cmd_items, "crop": cmd_crop, "put": cmd_put, "check": cmd_check, "compare": cmd_compare, "show": cmd_show, "adjput": cmd_adjput, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    main()
