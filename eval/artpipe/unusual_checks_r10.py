"""Round 10: reference-free checks on the unusual-art set (no source image exists, so only checks that need none can run; aligned review is
run on harmless variants of each image to show it does not fire on unusual art).
Stage `measure` (GPU lease): DWPose ratios/hands/head, SigLIP quality, WD tagger error-ish tags, Florence-2 hair/hand counts, aligned-review margins,
                             and writes head/hand/whole crops for the VLM stage.
Stage `vlm`: Qwen3-VL (4B fp16 or 8B FP8) single-image flaw questions, with and without the image's own prompt as the brief.
Usage: python -I unusual_checks_r10.py measure --home HOME --out DIR ; python -I unusual_checks_r10.py vlm --home HOME --dir DIR --hf MODELDIR --out FILE.jsonl
"""
from __future__ import annotations
import argparse, json, math, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
ERR_TAG = re.compile(r"extra_|missing_|fewer_|bad_|deform|mutat|multiple_(arms|legs|heads|views)|error|distort|anatomical|conjoined|fused", re.I)
QUESTIONS = {
    "hands": 'Is the hand in this crop technically malformed (wrong number of fingers, fused or missing fingers, impossible joints)? Reply with JSON only: {"flaw": true or false}',
    "head": 'Does the face or head in this crop have a technical flaw (smeared features, mismatched eyes, broken geometry)? Deliberate stylisation is not a flaw. Reply with JSON only: {"flaw": true or false}',
    "body": 'Does the figure show a technical anatomy flaw (extra or missing limbs, broken joints, merged bodies)? Deliberate stylisation is not a flaw. Reply with JSON only: {"flaw": true or false}',
}


def load(path, cap=1024):
    im = Image.open(path).convert("RGB")
    if max(im.size) > cap:
        s = cap / max(im.size); im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    return np.asarray(im)


def measure(a):
    import os, torch, refpose
    DEV = os.environ.get("R10_DEVICE", "cuda"); DT = torch.float16 if DEV == "cuda" else torch.float32
    torch.set_num_threads(int(os.environ.get("R10_THREADS", "4")))
    import reviewer_checks_r8 as C
    from transformers import AutoProcessor, Florence2ForConditionalGeneration, SiglipModel
    import aligned_review as AR, reviewer_aligned_r9 as R9
    home = Path(a.home); man = json.loads((home / "data/artpipe/civitai/unusual/manifest.json").read_text()); out = Path(a.out); (out / "crops").mkdir(parents=True, exist_ok=True)
    det = refpose.DWPose(threads=int(os.environ.get("R10_THREADS", "4"))); sess, names, cats = C.tagger_session(home); model = AR.load_model()
    sd = home / "models/siglip-so400m-patch14-384-9fdffc5"; sm = SiglipModel.from_pretrained(str(sd), use_safetensors=True, local_files_only=True, dtype=DT).eval().to(DEV); sp = AutoProcessor.from_pretrained(str(sd), local_files_only=True)
    texts = [t for _, g, b in C.IQA for t in (g, b)]
    with torch.no_grad():
        ti = sp(text=texts, padding="max_length", return_tensors="pt").to(DEV); tf = sm.get_text_features(input_ids=ti["input_ids"]); tf = torch.nn.functional.normalize(getattr(tf, "pooler_output", tf).float(), dim=-1).cpu().numpy()
    fd = home / "models/florence-2-large-r8"; fm = Florence2ForConditionalGeneration.from_pretrained(str(fd), dtype=DT).to(DEV).eval(); fp = AutoProcessor.from_pretrained(str(fd))
    err_idx = np.array([bool(ERR_TAG.search(n)) and c == 0 for n, c in zip(names, cats)])
    jl = out / f"measure_{a.shard}.jsonl"; rows = [json.loads(l) for l in jl.read_text().splitlines()] if jl.is_file() else []; seen = {r["id"] for r in rows}
    for i, m in enumerate(man):
        if i % a.shards != a.shard:
            continue
        if m["id"] in seen:
            continue
        rgb = load(home / "data/artpipe/civitai/unusual" / m["file"]); row = {"id": m["id"], "group": m["group"], "family": m["family"]}
        try:
            g = C.describe_geometry(det, rgb)
            row.update({"people": g["people"], "n_body_kp": g["n_body_kp"], **{"r_" + k: v for k, v in g["ratios"].items()}, "n_hands_kp": len(g["hands"]), "hair_cellvar": g.get("hair_cellvar")})
            im = Image.fromarray(rgb); crops = {"body": im}
            if "head_box" in g: crops["head"] = im.crop(g["head_box"])
            for k, hd in enumerate(g["hands"][:1]): crops["hands"] = im.crop(hd["box"])
            for k, c in crops.items():
                c.save(out / "crops" / f"{m['id']}_{k}.png")
            row["crops"] = sorted(crops)
            with torch.no_grad():
                px = sp(images=[im], return_tensors="pt")["pixel_values"].to(DEV, DT); f = sm.get_image_features(pixel_values=px); f = getattr(f, "pooler_output", f).float().cpu().numpy()[0]
            raw = f / np.linalg.norm(f); row.update({"q_" + n: float(raw @ tf[2 * j] - raw @ tf[2 * j + 1]) for j, (n, _, _) in enumerate(C.IQA)})
            pr = C.tag_probs(sess, rgb); row["tag_err_max"] = float(pr[err_idx].max()); row["tag_err_top"] = names[int(np.where(err_idx)[0][np.argmax(pr[err_idx])])]
            for ph in ("hair", "hand"):
                task = "<CAPTION_TO_PHRASE_GROUNDING>"; inp = fp(text=task + ph, images=im, return_tensors="pt").to(DEV, DT)
                with torch.no_grad():
                    gen = fm.generate(**inp, max_new_tokens=64, num_beams=2, do_sample=False)
                res = fp.post_process_generation(fp.batch_decode(gen, skip_special_tokens=False)[0], task=task, image_size=im.size)[task]
                row[f"flo_{ph}_n"] = len([b for b in res.get("bboxes", []) if (b[2] - b[0]) > 12 and (b[3] - b[1]) > 12])
            # aligned review on harmless variants of this image: does it fire on unusual art?
            vs = R9.clean_variants(rgb); sel = {k: vs[k] for k in ("jpeg90", "rescale97", "shift2", "noise4", "sharpen", "blur0.5")}
            row["aligned_margin"] = {k: AR.review(rgb, v, model)["margin"] for k, v in sel.items()}
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:80]}"
        rows.append(row)
        with jl.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if i % 20 == 0:
            print(i, len(man), flush=True)
    (out / f"measure_{a.shard}.json").write_text(json.dumps(rows))


def ask_factory(a):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.hf); model = AutoModelForImageTextToText.from_pretrained(a.hf, dtype=torch.float16).to("cuda").eval()
    def ask(prompt, im):
        msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": prompt}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = model.generate(**inp, max_new_tokens=40, do_sample=False)
        return proc.batch_decode(g[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return ask


def parse(t):
    a, b = t.find("{"), t.rfind("}")
    try:
        v = json.loads(t[a:b + 1])["flaw"]; return v if isinstance(v, bool) else str(v).lower() == "true"
    except Exception:
        return None


def vlm(a):
    home = Path(a.home); d = Path(a.dir); man = {m["id"]: m for m in json.loads((home / "data/artpipe/civitai/unusual/manifest.json").read_text())}
    meas = [json.loads(l) for f in sorted(d.glob("measure_*.jsonl")) for l in f.read_text().splitlines()]; ask = ask_factory(a); out = Path(a.out); done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.is_file() else set()
    with out.open("a") as fh:
        for r in meas:
            if r["id"] in done or "crops" not in r:
                continue
            brief = man[r["id"]]["prompt"][:400]; ans = {}
            for q in r["crops"]:
                im = Image.open(d / "crops" / f"{r['id']}_{q}.png").convert("RGB")
                ans[q] = parse(ask(QUESTIONS[q], im))
                ans[q + "_brief"] = parse(ask(f"The brief for this image was: \"{brief}\". Deliberate stylisation, distortion or surreal choices asked for by the brief are not flaws. " + QUESTIONS[q], im))
            fh.write(json.dumps({"id": r["id"], "group": r["group"], "answers": ans}) + "\n"); fh.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure"); m.add_argument("--home", required=True); m.add_argument("--out", required=True); m.add_argument("--shard", type=int, default=0); m.add_argument("--shards", type=int, default=1)
    v = sub.add_parser("vlm"); v.add_argument("--home", required=True); v.add_argument("--dir", required=True); v.add_argument("--hf", required=True); v.add_argument("--out", required=True)
    a = ap.parse_args(); {"measure": measure, "vlm": vlm}[a.cmd](a)
