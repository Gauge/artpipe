"""Round 8: independent reviewer checks, each declaring where it applies, over aligned and unaligned (reference, candidate) pairs.

A check never uses pixel alignment unless it says `needs_aligned`. Each image is described once (descriptor); a check compares the
reference descriptor with the candidate descriptor and returns a dict of facts, or None when it does not apply to this pair (and says why).
Checks: palette (any), body_ratios / hair_surface / hand_state (figures, DWPose), region_embedding (any; boxes from DWPose or an
open-vocabulary detector), tag_shift (anime / illustration, WD tagger), quality (any, no reference; SigLIP prompt pairs),
silhouette_shape and keypoint_shift (figures, needs_aligned).
Usage: python -I reviewer_checks_r8.py aligned-jobs --home HOME --out aligned_jobs.json
       python -I reviewer_checks_r8.py describe --home HOME --jobs JOBS.json --out DESC.npz   (GPU: SigLIP; CPU: DWPose, tagger)
       python -I reviewer_checks_r8.py pairs --jobs JOBS.json --desc DESC.npz --out ROWS.json
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
import reviewer_tools_r7 as T  # noqa: E402

COLOURS = {"red", "blue", "green", "black", "white", "yellow", "pink", "purple", "orange", "brown", "grey", "gray", "blonde", "silver", "aqua", "teal"}
IQA = [("sharp", "a sharp, detailed, high quality image", "a blurry, low quality image"),
       ("clean", "a clean image", "an image with noise and compression artifacts"),
       ("anatomy", "a character with correct anatomy and well-formed hands", "a character with distorted anatomy and malformed hands")]

def enc(o):
    if isinstance(o, np.ndarray):
        return {"__nd__": o.tolist(), "dt": str(o.dtype)}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def dec(d):
    return np.array(d["__nd__"], dtype=d["dt"]) if "__nd__" in d else d


def aligned_jobs(home, out):
    """The 30 validation characters: every applicable known-bad plant, and 12 harmless variants of the original as clean candidates."""
    V = Path(home) / "data/artpipe/validation/chars"; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((V / "manifest.json").read_text())["cases"]; seen, order = set(), []
    for c in cases:
        if c["style"] not in seen:
            seen.add(c["style"]); order.append(c)
    order += [c for c in cases if c not in order]; jobs = []
    for ci, c in enumerate(order):
        base = {"set": "aligned", "case_idx": ci, "style": c["style"], "ref": str(V / c["clean_image"])}
        for b in c["known_bad"]:
            if b.get("applicable", True):
                jobs.append({**base, "id": f"{c['id']}:{b['id']}", "label": "bad", "gate": b["gate"], "severity": b["severity"], "cand": str(V / b["image"])})
        for k, im in T.variants(V / c["clean_image"], None).items():
            f = out / f"{c['id']}__{k}.png"; im.save(f)
            jobs.append({**base, "id": f"{c['id']}:{k}", "label": "clean", "gate": "clean", "severity": "", "cand": str(f)})
    return jobs


# ---------------------------------------------------------------- descriptors

def hist_pal(lab, m, bins=6):
    v = lab[m]
    if len(v) < 50:
        return np.ones(bins ** 3, np.float32) / bins ** 3
    q = np.clip(((v - np.array([0, -0.3, -0.3])) / np.array([1.0, 0.6, 0.6]) * bins).astype(int), 0, bins - 1)
    h = np.bincount(q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2], minlength=bins ** 3).astype(np.float32)
    return h / h.sum()


def seglen(b, p, q):
    return math.hypot(b[p][0] - b[q][0], b[p][1] - b[q][1]) if p in b and q in b else None


def describe_geometry(det, rgb):
    """DWPose-based facts for one image (no GPU). Boxes are (x0, y0, x1, y1) or None."""
    lab = T.oklab(rgb); mask = T.figure_mask(rgb); h, w = mask.shape
    d = {"pal": hist_pal(lab, mask), "fg_share": float(mask.mean())}
    ys = np.nonzero(mask.any(1))[0]; H = float(ys.max() - ys.min() + 1) if len(ys) else 1.0; d["H"] = H
    p = det(rgb, fallback_box=None); b = p["body"] if p["people"] else {}
    d["people"] = int(p["people"]); d["n_body_kp"] = len(b)
    R = {}
    leg = [seglen(b, f"{s}_hip", f"{s}_ankle") for s in "lr"]; tor = [seglen(b, f"{s}_shoulder", f"{s}_hip") for s in "lr"]
    ua = [seglen(b, f"{s}_shoulder", f"{s}_elbow") for s in "lr"]; fa = [seglen(b, f"{s}_elbow", f"{s}_wrist") for s in "lr"]
    th = [seglen(b, f"{s}_hip", f"{s}_knee") for s in "lr"]; sn = [seglen(b, f"{s}_knee", f"{s}_ankle") for s in "lr"]
    mx = lambda xs: max([x for x in xs if x], default=None)
    L, Tt, U, F, Th, Sn = mx(leg), mx(tor), mx(ua), mx(fa), mx(th), mx(sn)
    if L and Tt and Tt > 0.08 * H: R["leg_torso"] = L / Tt
    if U and F: R["upper_fore"] = U / F
    if U and Tt and Tt > 0.08 * H: R["arm_torso"] = (U + (F or 0)) / Tt
    if Th and Sn: R["thigh_shin"] = Th / Sn
    if "l_shoulder" in b and "r_shoulder" in b and Tt and Tt > 0.08 * H: R["shoulder_torso"] = seglen(b, "l_shoulder", "r_shoulder") / Tt
    d["ratios"] = R
    # head / hair
    hair = None
    if "nose" in b:
        r = 0.09 * H; cx, cy = b["nose"]
        box = (int(max(0, cx - 1.2 * r)), int(max(0, cy - 2.0 * r)), int(min(w, cx + 1.2 * r)), int(max(1, cy - 0.2 * r)))
        head = (int(max(0, cx - r)), int(max(0, cy - 1.6 * r)), int(min(w, cx + r)), int(min(h, cy + r)))
        d["head_box"] = head
        x0, y0, x1, y1 = box; m = np.zeros(mask.shape, bool); m[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        if m.sum() > 200:
            ref = np.median(lab[m], 0); mm = m & (np.sqrt(((lab - ref) ** 2).sum(-1)) < 0.18)
            if mm.sum() > 100:
                d["hair_lab"] = np.median(lab[mm], 0).astype(np.float32)
                c = lab[y0:y1, x0:x1]; hh, ww = c.shape[0] // 6 * 6, c.shape[1] // 6 * 6
                if hh >= 6 and ww >= 6:
                    cc = c[:hh, :ww].reshape(hh // 6, 6, ww // 6, 6, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 36, 3)
                    mk = mm[y0:y1, x0:x1][:hh, :ww].reshape(hh // 6, 6, ww // 6, 6).transpose(0, 2, 1, 3).reshape(-1, 36).mean(1) > 0.9
                    if mk.sum() >= 4:
                        d["hair_cellvar"] = float(np.sqrt(cc[mk].var(1).sum(-1)).mean())
    # hands
    hands = []
    for key, wr in (("l_hand", "l_wrist"), ("r_hand", "r_wrist")):
        bx = T.box_around(p[key], 18, rgb.shape) if p.get(key) else (T.box_around([b[wr]], 0.06 * H, rgb.shape) if wr in b else None)
        if bx:
            x0, y0, x1, y1 = bx; m = mask[y0:y1, x0:x1]
            if m.sum() > 100:
                g = lab[y0:y1, x0:x1][..., 0]
                hands.append({"box": bx, "lab": np.median(lab[y0:y1, x0:x1][m], 0).astype(np.float32), "tex": float(np.var(g[1:, 1:] - g[:-1, :-1]))})
    d["hands"] = hands; d["hand_kp"] = int(bool(p.get("l_hand") or p.get("r_hand")))
    return d


def tagger_session(home):
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    f = Path(home) / "models/wd-swinv2-tagger-v3-r8"
    sess = ort.InferenceSession(str(f / "model.onnx"), providers=["CPUExecutionProvider"])
    import csv
    rows = list(csv.DictReader(open(f / "selected_tags.csv")))
    return sess, [r["name"] for r in rows], np.array([int(r["category"]) for r in rows])


def tag_probs(sess, rgb):
    im = Image.fromarray(rgb); s = max(im.size); sq = Image.new("RGB", (s, s), (255, 255, 255)); sq.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    a = np.asarray(sq.resize((448, 448), Image.BICUBIC), np.float32)[..., ::-1][None].copy()
    return sess.run(None, {sess.get_inputs()[0].name: a})[0][0].astype(np.float32)


def cmd_describe(a):
    import torch, refpose
    from transformers import AutoProcessor, SiglipModel
    home = Path(a.home); jobs = json.loads(Path(a.jobs).read_text())
    paths = sorted({j[k] for j in jobs for k in ("ref", "cand")})
    det = refpose.DWPose(threads=8); sess, names, cats = tagger_session(home)
    sig_dir = home / "models/siglip-so400m-patch14-384-9fdffc5"
    dev = "cuda"; sm = SiglipModel.from_pretrained(str(sig_dir), use_safetensors=True, local_files_only=True, dtype=torch.float16).eval().to(dev)
    proc = AutoProcessor.from_pretrained(str(sig_dir), local_files_only=True)
    centre = np.array(json.loads((ROOT / "workflows/artpipe/tuning/siglip_match.json").read_text())["centre"], np.float32)
    texts = [t for _, g, b in IQA for t in (g, b)]
    with torch.no_grad():
        ti = proc(text=texts, padding="max_length", return_tensors="pt").to(dev); tf = sm.get_text_features(input_ids=ti["input_ids"]); tf = getattr(tf, "pooler_output", tf).float()
        tf = torch.nn.functional.normalize(tf, dim=-1).cpu().numpy()
    def emb(ims):
        with torch.no_grad():
            px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev).half(); f = sm.get_image_features(pixel_values=px); f = getattr(f, "pooler_output", f).float().cpu().numpy()
        return f
    def unit(x, c=True):
        x = x - centre if c else x; return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
    out = {}
    for i, pth in enumerate(paths):
        rgb = np.asarray(Image.open(pth).convert("RGB")); d = describe_geometry(det, rgb)
        crops = [Image.fromarray(rgb)]; keys = ["whole"]
        if "head_box" in d:
            x0, y0, x1, y1 = d["head_box"]; crops.append(Image.fromarray(rgb[y0:y1, x0:x1])); keys.append("head")
        for k, hd in enumerate(d["hands"][:1]):
            x0, y0, x1, y1 = hd["box"]; crops.append(Image.fromarray(rgb[y0:y1, x0:x1])); keys.append("hand")
        E = emb(crops); d["emb"] = {k: unit(E[j]) for j, k in enumerate(keys)}
        raw = E[0] / (np.linalg.norm(E[0]) + 1e-9); d["iqa"] = {n: float(raw @ tf[2 * j] - raw @ tf[2 * j + 1]) for j, (n, _, _) in enumerate(IQA)}
        pr = tag_probs(sess, rgb); d["tags"] = pr
        out[pth] = d
        if i % 25 == 0:
            print(i, len(paths), flush=True)
    Path(a.out).write_text(json.dumps({"desc": out, "names": names, "cats": cats}, default=enc))


# ---------------------------------------------------------------- checks

def pal_check(r, c, ctx):
    return {"pal_l1": float(np.abs(r["pal"] - c["pal"]).sum()), "pal_max": float(np.abs(r["pal"] - c["pal"]).max())}

def ratios_check(r, c, ctx):
    ks = [k for k in r["ratios"] if k in c["ratios"]]
    if not ks:
        return None
    dv = [abs(math.log(c["ratios"][k] / r["ratios"][k])) for k in ks]
    out = {"ratio_max": max(dv), "ratio_mean": float(np.mean(dv)), "ratio_n": len(ks)}
    for k in ("leg_torso", "upper_fore", "arm_torso", "thigh_shin", "shoulder_torso"):
        out["r_" + k] = abs(math.log(c["ratios"][k] / r["ratios"][k])) if k in ks else math.nan
    return out

def hair_check(r, c, ctx):
    if "hair_lab" not in c:
        return None
    out = {"hair_cellvar_c": c.get("hair_cellvar", math.nan)}
    if "hair_lab" in r:
        out["hair_de"] = float(np.linalg.norm(r["hair_lab"] - c["hair_lab"])); out["hair_dab"] = float(np.linalg.norm(r["hair_lab"][1:] - c["hair_lab"][1:]))
        out["hair_cellvar_d"] = abs(c.get("hair_cellvar", math.nan) - r.get("hair_cellvar", math.nan))
    return out

def hand_check(r, c, ctx):
    if not c["hands"] and not r["hands"]:
        return None
    out = {"hand_n_c": len(c["hands"]), "hand_n_r": len(r["hands"]), "hand_lost": int(len(c["hands"]) < len(r["hands"])), "hand_kp_c": c["hand_kp"]}
    if c["hands"] and r["hands"]:
        out["hand_de"] = min(float(np.linalg.norm(x["lab"] - y["lab"])) for x in c["hands"] for y in r["hands"])
        out["hand_tex"] = float(np.mean([abs(math.log((x["tex"] + 1e-6) / (np.mean([y["tex"] for y in r["hands"]]) + 1e-6))) for x in c["hands"]]))
    return out

def emb_check(r, c, ctx):
    out = {"emb_whole": float(r["emb"]["whole"] @ c["emb"]["whole"])}
    for k in ("head", "hand"):
        out["emb_" + k] = float(r["emb"][k] @ c["emb"][k]) if k in r["emb"] and k in c["emb"] else math.nan
    return out

def tag_check(r, c, ctx):
    names, cats = ctx["names"], ctx["cats"]; gen = cats == 0
    pr, pc = r["tags"], c["tags"]
    conf = gen & (pr > 0.6)
    col = np.array([any(w in n.split("_") for w in COLOURS) for n in names]) & gen
    miss = np.maximum(0, pr - pc)
    out = {"tag_miss": float(miss[conf].sum()), "tag_miss_col": float(miss[col & (pr > 0.5)].sum()), "tag_new_col": float(np.maximum(0, pc - pr)[col & (pc > 0.5)].sum()),
           "tag_cos": float(pr[gen] @ pc[gen] / (np.linalg.norm(pr[gen]) * np.linalg.norm(pc[gen]) + 1e-9))}
    return out

def quality_check(r, c, ctx):
    return {**{"q_" + k: v for k, v in c["iqa"].items()}, **{"qd_" + k: c["iqa"][k] - r["iqa"][k] for k in c["iqa"]}}

def silhouette_check(r, c, ctx):   # needs_aligned: compares silhouette extents of two images in the same frame
    return {"sil_h": abs(math.log(c["H"] / r["H"])), "sil_area": abs(math.log((c["fg_share"] + 1e-6) / (r["fg_share"] + 1e-6)))}

CHECKS = [  # (name, fn, generic, kinds, styles, needs_aligned, needs)
    ("palette", pal_check, True, "any", "any", False, "figure-ground mask"),
    ("region_embedding", emb_check, True, "any", "any", False, "SigLIP; region boxes from DWPose or a detector"),
    ("quality", quality_check, True, "any", "any", False, "SigLIP text prompts (no reference needed)"),
    ("body_ratios", ratios_check, False, "figure", "any", False, "DWPose body keypoints (full body visible)"),
    ("hair_surface", hair_check, False, "figure", "any", False, "DWPose head box"),
    ("hand_state", hand_check, False, "figure", "any", False, "DWPose hand/wrist points"),
    ("tag_shift", tag_check, False, "figure", "anime,illustration,cel,flat,chibi,line_art", False, "WD tagger"),
    ("silhouette_shape", silhouette_check, False, "figure", "any", True, "same pose and framing"),
]


# Check classes: universal (technical: reference-free sharpness/cleanliness, aligned edit checks), reference (compare with the design image),
# norm (what a body or a real photo should look like: anatomy, proportion, hands), taste (not measured by any check here).
CHECK_CLASS = {"palette": "reference", "region_embedding": "reference", "quality": "universal", "body_ratios": "norm", "hair_surface": "reference",
               "hand_state": "norm", "tag_shift": "norm", "silhouette_shape": "reference"}
# Declared intent in a brief (a flag or words in its notes) that makes the norm of a body, face or scene not the goal.
INTENT_WORDS = ("deliberate distortion", "distorted", "stylised proportions", "stylized proportions", "exaggerated", "abstract", "surreal", "non-anatomical", "melting", "glitch")


def declared_intent(brief_text="", flags=()):
    """The intents a brief declares: explicit `flags` (e.g. "deliberate_distortion") plus INTENT_WORDS found in its notes."""
    t = (brief_text or "").lower()
    return sorted({f for f in flags} | {w.replace(" ", "_") for w in INTENT_WORDS if w in t})


def applies(check, brief):
    name, _, generic, kinds, styles, aligned, _ = check
    if brief.get("intent") and CHECK_CLASS.get(name) == "norm":
        return False, f"declared intent ({', '.join(brief['intent'])}): the {name} norm is not the goal, does not apply"
    if kinds != "any" and brief["subject_kind"] != kinds:
        return False, f"subject kind {brief['subject_kind']} is not {kinds}"
    if styles != "any" and not any(s in brief["style"] for s in styles.split(",")):
        return False, f"style {brief['style']} not in {styles}"
    if aligned and not brief.get("aligned"):
        return False, "needs a pixel-aligned reference"
    return True, ""


def cmd_pairs(a):
    blob = json.loads(Path(a.desc).read_text(), object_hook=dec); D = blob["desc"]; ctx = {"names": blob["names"], "cats": np.array(blob["cats"])}
    jobs = json.loads(Path(a.jobs).read_text()); rows = []; skipped = {}
    for j in jobs:
        r, c = D[j["ref"]], D[j["cand"]]; row = {k: j[k] for k in ("id", "set", "label", "gate", "severity", "case_idx", "style") if k in j}
        brief = {"subject_kind": "figure", "style": j.get("style", ""), "aligned": j["set"] == "aligned"}
        row["people_c"] = c["people"]; row["people_r"] = r["people"]
        for ch in CHECKS:
            ok, why = applies(ch, brief)
            if not ok:
                skipped[ch[0]] = why; continue
            f = ch[1](r, c, ctx)
            if f is None:
                row.setdefault("_na", []).append(ch[0]); continue
            row.update(f)
        rows.append(row)
    Path(a.out).write_text(json.dumps({"rows": rows, "skipped": skipped, "checks": [{"name": c[0], "generic": c[2], "kinds": c[3], "styles": c[4], "needs_aligned": c[5], "needs": c[6]} for c in CHECKS]}))
    print(len(rows), "rows; skipped:", skipped)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe"); d.add_argument("--home", required=True); d.add_argument("--jobs", required=True); d.add_argument("--out", required=True)
    m = sub.add_parser("aligned-jobs"); m.add_argument("--home", required=True); m.add_argument("--out", required=True)
    p = sub.add_parser("pairs"); p.add_argument("--jobs", required=True); p.add_argument("--desc", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "aligned-jobs":
        j = aligned_jobs(a.home, Path(a.out).parent / "aligned_imgs"); Path(a.out).write_text(json.dumps(j)); print(len(j), "jobs")
    else:
        cmd_describe(a) if a.cmd == "describe" else cmd_pairs(a)
