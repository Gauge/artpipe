#!/usr/bin/env python3
"""2D image quality benchmark: generate, score, scorecard, blinded review and agreement.

    python eval/artpipe/quality2d/bench.py ab --label NAME --subject apose --seeds 2 \
        --override '{"steps":8}'

See eval/artpipe/quality2d/README.md. This is eval tooling, not an asset kind.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    from startup_env import disable_reporting
    disable_reporting()

sys.path.insert(0, str(HERE))
import metrics  # noqa: E402

BRIEFS = HERE / "briefs.json"
REVIEW_QUESTIONS = [
    {"key": "hands_ok", "q": "If hands are visible, does every visible hand look anatomically correct (five fingers, no merged or extra fingers)? Answer yes if no hands are visible."},
    {"key": "face_ok", "q": "If faces are visible, are they well formed (eyes, nose and mouth placed correctly, no distortion)? Answer yes if no faces are visible."},
    {"key": "body_ok", "q": "If people or creatures are visible, are their bodies anatomically plausible (no extra, missing or merged limbs)? Answer yes if none are visible."},
    {"key": "artefact_free", "q": "Is the image free of obvious generation artefacts (smears, garbled text, broken objects, noise, visible seams)?"},
    {"key": "sharp", "q": "Is the image sharp and in focus where it should be?"},
    {"key": "cropped", "q": "Is the main subject cut off by the image edge when the brief asks for it to be fully visible? Answer no if nothing required is cut off."},
]


def load_briefs(path=BRIEFS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def select(doc, briefs=(), styles=(), subjects=(), seeds=None):
    rows = [b for b in doc["briefs"]
            if (not briefs or b["id"] in briefs) and (not styles or b["style"] in styles)
            and (not subjects or b["subject"] in subjects)]
    if briefs and (missing := set(briefs) - {b["id"] for b in rows}):
        raise SystemExit(f"unknown or filtered briefs: {sorted(missing)}")
    pinned = doc["seeds"]
    if seeds is None:
        chosen = pinned
    elif len(seeds) == 1 and seeds[0] <= len(pinned):
        chosen = pinned[:seeds[0]]
    else:
        chosen = seeds
    return rows, chosen


def substitute(value, brief, seed, prev):
    if isinstance(value, str):
        if value == "$prev":
            return f"@{prev}"
        if value == "$seed":
            return seed
        return value.replace("$prompt", brief["prompt"])
    if isinstance(value, list):
        return [substitute(v, brief, seed, prev) for v in value]
    if isinstance(value, dict):
        return {k: substitute(v, brief, seed, prev) for k, v in value.items()}
    return value


def build_job(brief, seeds, override=None, post=None):
    """One Artpipe job per brief: a generation step per seed, plus optional chained post steps.

    `override` merges into each generation step (a null value removes a field). `post` is a
    list of step templates appended after each generation step; "$prev" becomes the previous
    step's @reference, "$prompt" the brief prompt and "$seed" the seed. The last step of each
    chain is the scored image.
    """
    steps, finals = [], {}
    base = {k: v for k, v in brief.items() if k in ("kind", "prompt", "size", "tileable", "regions")}
    for seed in seeds:
        step = dict(base, id=f"s{seed}", seed=seed)
        for k, v in (override or {}).items():
            if v is None:
                step.pop(k, None)
            else:
                step[k] = substitute(v, brief, seed, None)
        steps.append(step)
        prev = step["id"]
        for i, template in enumerate(post or [], 1):
            extra = substitute(dict(template), brief, seed, prev)
            extra.setdefault("seed", seed)
            extra["id"] = f"s{seed}p{i}"
            steps.append(extra)
            prev = extra["id"]
        finals[seed] = prev
    return {"steps": steps}, finals


class Art:
    """Thin wrapper around ./art (or $ARTPIPE_ART, e.g. a staged launcher)."""

    def __init__(self, executable=None):
        self.exe = executable or os.environ.get("ARTPIPE_ART") or str(ROOT / "art")

    def __call__(self, *args, check=True):
        proc = subprocess.run([self.exe, *args], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        lines = [l for l in proc.stdout.splitlines() if l.startswith("{")]
        result = json.loads(lines[-1]) if lines else {"ok": False, "error": proc.stdout[-2000:]}
        if check and (proc.returncode or not result.get("ok")):
            raise RuntimeError(json.dumps(result)[:4000])
        return result


def home_dir(arg=None):
    for value in (arg, os.environ.get("ARTPIPE_HOME"), os.environ.get("ARTPIPE_CANONICAL")):
        if value:
            return Path(value)
    return ROOT


def out_dir(home, label):
    return home / "output/validation/quality2d" / label


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def graph_settings(path):
    """Scalar sampler, guider and latent inputs from a saved ComfyUI API graph."""
    try:
        graph = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    keep = ("Sampler", "Scheduler", "Guider", "Latent", "Noise", "Lora", "CFG")
    out = {}
    for node in graph.values():
        cls = node.get("class_type", "")
        if any(k in cls for k in keep):
            scalars = {k: v for k, v in node.get("inputs", {}).items() if isinstance(v, (int, float, str))}
            if scalars:
                out.setdefault(cls, scalars)
    return out


def image_record(home, manifest_rel, step_id):
    manifest = json.loads((home / manifest_rel).read_text(encoding="utf-8"))
    step = next(s for s in manifest["steps"] if s["id"] == step_id)
    job_step = next(s for s in manifest["job"]["steps"] if s["id"] == step_id)
    graphs = step.get("graphs", [])
    run_dir = (home / manifest_rel).parent / step_id
    settings = {}
    for g in graphs:
        settings.update(graph_settings(run_dir / g["graph"]))
    peaks = [g.get("peak_vram_mib") for g in graphs if g.get("peak_vram_mib")]
    return {
        "engine": job_step.get("engine"), "models": sorted(manifest.get("models", {})),
        "selections": step.get("selections"), "step": job_step, "graph_settings": settings,
        "seconds": round(sum(g.get("seconds") or 0 for g in graphs), 2) if graphs else None,
        "peak_vram_mib": max(peaks) if peaks else None,
        "initial_vram_mib": max([g.get("initial_vram_mib") or 0 for g in graphs], default=None),
        "peak_torch_vram_mib": max([g.get("peak_torch_vram_mib") or 0 for g in graphs], default=None),
        "device": next((g.get("device") for g in graphs if g.get("device")), None),
    }


def generate(args, doc):
    home, art = home_dir(args.home), Art(args.art)
    out = out_dir(home, args.label)
    runs_path = out / "runs.jsonl"
    rows, seeds = select(doc, args.brief, args.style, args.subject, args.seeds)
    rows.sort(key=lambda b: "regions" in b)  # group the SDXL briefs after the Klein ones
    override = json.loads(args.override) if args.override else None
    post = json.loads(args.post) if args.post else None
    done = {(r["brief"], r["seed"]) for r in read_jsonl(runs_path) if r.get("image")}
    (out / "plans").mkdir(parents=True, exist_ok=True)
    meta = {"label": args.label, "override": override, "post": post, "seeds": seeds,
            "briefs": [b["id"] for b in rows], "briefs_sha256": hashlib.sha256(BRIEFS.read_bytes()).hexdigest()}
    (out / "config.json").write_text(json.dumps(meta, indent=1) + "\n")
    failed = 0
    for brief in rows:
        todo = [s for s in seeds if (brief["id"], s) not in done]
        if not todo:
            continue
        job, finals = build_job(brief, todo, override, post)
        name = f"qb-{args.label}-{brief['id']}-{int(time.time())}"
        try:
            plan = art("plan", json.dumps(job), "--save", name, "--brief")
            saved = next((d / plan["job"] for d in (ROOT, home) if (d / plan["job"]).exists()), None)
            if saved:
                shutil.copyfile(saved, out / "plans" / f"{brief['id']}-{todo[0]}.json")
            if args.dry_run:
                print(json.dumps({"brief": brief["id"], "plan": plan["job"], "costs": plan.get("costs")}))
                continue
            take = art("run", plan["job"], *(["--priority", str(args.priority)] if args.priority else []), check=False)
        except (RuntimeError, OSError) as exc:
            failed += 1
            for seed in todo:
                append_jsonl(runs_path, {"brief": brief["id"], "seed": seed, "error": str(exc)[:2000]})
            print(f"{brief['id']} failed: {str(exc)[:300]}", file=sys.stderr)
            continue
        results = take.get("results", {})
        for seed in todo:
            row = {"brief": brief["id"], "style": brief["style"], "subject": brief["subject"], "seed": seed,
                   "label": args.label, "job": plan["job"], "manifest": take.get("manifest"), "step": finals[seed]}
            if results.get(finals[seed]):
                row["image"] = str(home / results[finals[seed]])
                gen = image_record(home, take["manifest"], f"s{seed}")
                row.update(gen)
                if finals[seed] != f"s{seed}":
                    final = image_record(home, take["manifest"], finals[seed])
                    row["post"] = final
                    row["seconds"] = round((gen["seconds"] or 0) + sum(
                        image_record(home, take["manifest"], f"s{seed}p{i}")["seconds"] or 0
                        for i in range(1, len(post) + 1)), 2)
                    row["peak_vram_mib"] = max(filter(None, [gen["peak_vram_mib"], final["peak_vram_mib"]]), default=None)
            else:
                failed += 1
                row["error"] = json.dumps(take)[:2000]
            append_jsonl(runs_path, row)
        print(json.dumps({"brief": brief["id"], "manifest": take.get("manifest"), "ok": take.get("ok")}), flush=True)
    return failed


def gpu_lease(home, vram_mib):
    """Hold the shared Artpipe GPU lease through the broker, or nothing on the CPU."""
    os.environ.setdefault("ARTPIPE_HOME", str(home))
    sys.path.insert(0, str(ROOT / "tools/artpipe"))
    from broker_runner import gpu
    return gpu({"model": "quality2d-scorers", "transient": True,
                "resources": {"vram_mib": vram_mib, "estimated": True}}, 0, None)


def score(args, doc):
    """Score every generated image of a label. Resumable; GPU work holds the lease per chunk."""
    from contextlib import nullcontext
    from PIL import Image
    home = home_dir(args.home)
    out = out_dir(home, args.label)
    briefs = {b["id"]: b for b in doc["briefs"]}
    scores_path = out / "scores.jsonl"
    done = {r["image"] for r in read_jsonl(scores_path)}
    runs = [r for r in read_jsonl(out / "runs.jsonl") if r.get("image") and r["image"] not in done]
    if args.brief:
        runs = [r for r in runs if r["brief"] in args.brief]
    print(json.dumps({"to_score": len(runs)}), flush=True)
    landmarks = None
    if not args.no_landmarks:
        import models
        landmarks = models.Landmarks()
    for start in range(0, len(runs), args.chunk):
        chunk = runs[start:start + args.chunk]
        rows = []
        for run in chunk:
            brief = briefs[run["brief"]]
            image = Image.open(run["image"])
            rgb = metrics.resize_long(image, 1024)
            row = {k: run.get(k) for k in ("brief", "style", "subject", "seed", "label", "image", "engine",
                                            "seconds", "peak_vram_mib", "manifest")}
            row["size"] = list(image.size)
            row["technical"] = metrics.technical(rgb)
            if brief.get("tileable"):
                row["seam"] = metrics.seam(rgb)
            heads = ()
            if brief.get("plain"):
                mask, spread = metrics.foreground(rgb)
                if brief.get("figure"):
                    heads = metrics.head_boxes(mask)
                row["silhouette"] = metrics.silhouette(mask)
                row["background_spread"] = round(spread, 2)
                if brief["subject"] == "turnaround":
                    row["figure_count"] = metrics.figures(mask)
            if landmarks:
                row["detect"], row["pose"] = landmarks.detect(image, want_pose=bool(brief.get("three_d")), heads=heads)
            rows.append(row)
        gpu_needed = not (args.no_vlm and args.no_hps)
        lease = gpu_lease(home, 12000) if gpu_needed and args.device == "cuda" else nullcontext()
        with lease:
            if not args.no_vlm:
                import models
                judge = models.Judge(args.device)
                for row in rows:
                    brief = briefs[row["brief"]]
                    answers = judge.ask(Image.open(row["image"]), [c["q"] for c in brief["checks"]])
                    row["checks"] = [dict(c, p_yes=p) for c, p in zip(brief["checks"], answers)]
                judge.close()
            if not args.no_hps:
                import models
                pref = models.Preference(args.device)
                for row in rows:
                    row["hps"] = pref.score(Image.open(row["image"]), briefs[row["brief"]]["prompt"])
                pref.close()
        for row in rows:
            append_jsonl(scores_path, row)
        print(json.dumps({"scored": start + len(chunk), "of": len(runs)}), flush=True)
    return 0


def latest(rows):
    """Keep the last score per image so rescoring replaces earlier rows."""
    return list({r["image"]: r for r in rows}.values())


def contact_sheets(rows, briefs, dest, thumb=200):
    from PIL import Image, ImageDraw
    dest.mkdir(parents=True, exist_ok=True)
    order = {b["id"]: i for i, b in enumerate(briefs)}
    paths = {}
    for style in sorted({r["style"] for r in rows}):
        group = sorted([r for r in rows if r["style"] == style], key=lambda r: (order[r["brief"]], r["seed"]))
        ids = sorted({r["brief"] for r in group}, key=order.get)
        seeds = sorted({r["seed"] for r in group})
        label_w, cap = 150, 34
        sheet = Image.new("RGB", (label_w + thumb * len(seeds), (thumb + cap) * len(ids)), "white")
        draw = ImageDraw.Draw(sheet)
        for y, bid in enumerate(ids):
            draw.text((6, y * (thumb + cap) + thumb // 2), bid, fill="black")
            for x, seed in enumerate(seeds):
                row = next((r for r in group if r["brief"] == bid and r["seed"] == seed), None)
                if not row:
                    continue
                with Image.open(row["image"]) as im:
                    im = im.convert("RGB")
                    im.thumbnail((thumb, thumb))
                ox, oy = label_w + x * thumb, y * (thumb + cap)
                sheet.paste(im, (ox + (thumb - im.width) // 2, oy + (thumb - im.height) // 2))
                rate = metrics.summarise([row])["check_pass_rate"]
                text = f"s{seed} chk {rate if rate is None else round(rate, 2)} hps {row.get('hps')}"
                draw.text((ox + 3, oy + thumb + 2), text, fill="black")
                draw.text((ox + 3, oy + thumb + 16), ",".join(row.get("failures", []))[:34], fill="firebrick")
        path = dest / f"{style}.png"
        sheet.save(path)
        paths[style] = str(path)
    return paths


def fmt(v):
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def markdown(card, title):
    cols = ["images", "check_pass_rate", "all_checks_pass", "hps", "defect_free", "seconds", "peak_vram_mib"]
    lines = [f"# {title}", "", "| group | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    lines.append("| overall | " + " | ".join(fmt(card["overall"].get(c)) for c in cols) + " |")
    for key in ("by_style", "by_subject"):
        for name, s in card[key].items():
            lines.append(f"| {key[3:]}:{name} | " + " | ".join(fmt(s.get(c)) for c in cols) + " |")
    lines += ["", "## Worst failure types", "", "| failure | images | share | examples |", "|---|---|---|---|"]
    for w in card["worst_failures"][:10]:
        lines.append(f"| {w['failure']} | {w['images']} | {w['share']:.2f} | " + "<br>".join(w["examples"][:2]) + " |")
    if "compare" in card:
        lines += ["", f"## Paired against {card['compare']['baseline']} ({card['compare']['pairs']} pairs)", "",
                  "| measure | baseline | test | delta | wins | ties | losses | sign test p |", "|---|---|---|---|---|---|---|---|"]
        for name, c in card["compare"].items():
            if isinstance(c, dict):
                lines.append(f"| {name} | {fmt(c['baseline'])} | {fmt(c['test'])} | {fmt(c['delta'])} | {c['wins']} | "
                             f"{c['ties']} | {c['losses']} | {fmt(c['sign_test_p'])} |")
    return "\n".join(lines) + "\n"


def card(args, doc):
    home = home_dir(args.home)
    out = out_dir(home, args.label)
    rows = latest(read_jsonl(out / "scores.jsonl"))
    if not rows:
        raise SystemExit(f"no scores under {out}")
    result = metrics.scorecard(rows, doc["briefs"])
    runs = read_jsonl(out / "runs.jsonl")
    result["errors"] = [r for r in runs if r.get("error")]
    if args.baseline and args.baseline != args.label:
        base = latest(read_jsonl(out_dir(home, args.baseline) / "scores.jsonl"))
        metrics.scorecard(base, doc["briefs"])
        result["compare"] = dict(metrics.compare(base, rows), baseline=args.baseline)
    result["sheets"] = contact_sheets(rows, doc["briefs"], out / "sheets")
    (out / "scorecard.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    (out / "scored.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "SCORECARD.md").write_text(markdown(result, f"quality2d scorecard: {args.label}"))
    print(json.dumps({"ok": True, "scorecard": str(out / "scorecard.json"), "markdown": str(out / "SCORECARD.md"),
                      "overall": result["overall"], "compare": result.get("compare")}, indent=1))
    return 0


def blind(args, doc):
    """Blinded review set: images under random IDs with brief and checks, no scores or labels."""
    home = home_dir(args.home)
    rows = []
    for label in args.label_list:
        rows += [dict(r, label=label) for r in read_jsonl(out_dir(home, label) / "runs.jsonl") if r.get("image")]
    dest = Path(args.out) if args.out else out_dir(home, args.label_list[0]) / "blind"
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty")
    (dest / "images").mkdir(parents=True)
    briefs = {b["id"]: b for b in doc["briefs"]}
    rng = random.Random(args.shuffle_seed)
    rng.shuffle(rows)
    items, key = [], {}
    for i, row in enumerate(rows, 1):
        item_id = f"img{i:03d}"
        name = f"{item_id}.png"
        shutil.copyfile(row["image"], dest / "images" / name)
        brief = briefs[row["brief"]]
        items.append({"id": item_id, "image": f"images/{name}", "brief": brief["prompt"],
                      "checks": [{"n": n, "q": c["q"]} for n, c in enumerate(brief["checks"], 1)],
                      "review": [{"key": q["key"], "q": q["q"]} for q in REVIEW_QUESTIONS]})
        key[item_id] = {"label": row["label"], "brief": row["brief"], "seed": row["seed"], "image": row["image"]}
    (dest / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    key_path = Path(args.key) if args.key else dest.parent / f"{dest.name}-key.json"
    key_path.write_text(json.dumps(key, indent=1) + "\n")
    (dest / "INSTRUCTIONS.md").write_text(REVIEW_README.format(count=len(items)))
    print(json.dumps({"ok": True, "items": len(items), "dir": str(dest), "key": str(key_path)}))
    return 0


REVIEW_README = """# Blinded image review

There are {count} images in `images/`. `items.jsonl` gives each image's brief, its numbered yes/no
checks and six general review questions. Nothing here says which method made an image.

For every item, open the image at full size and write one line to `answers.jsonl`:

```json
{{"id": "img001", "checks": {{"1": "yes", "2": "no"}}, "hands_ok": "yes", "face_ok": "yes", "body_ok": "yes",
  "artefact_free": "no", "sharp": "yes", "cropped": "no", "overall": 3, "defects": "short free text"}}
```

- Answer every check with "yes" or "no" from what is visible. Do not guess the intent.
- `overall` is 1 to 5 for how usable the image is for the brief (5 ready to use, 1 unusable).
- `defects` names the most serious problems in a few words, or is empty.
- Review each image on its own. Do not compare images or try to identify the generator.
"""


def agree(args, doc):
    """How well each automated measure agrees with the blinded reviewer's answers."""
    home = home_dir(args.home)
    key = json.loads(Path(args.key).read_text())
    answers = {a["id"]: a for a in read_jsonl(Path(args.answers))}
    scored = {}
    for label in {k["label"] for k in key.values()}:
        rows = latest(read_jsonl(out_dir(home, label) / "scores.jsonl"))
        metrics.scorecard(rows, doc["briefs"])
        scored.update({r["image"]: r for r in rows})
    briefs = {b["id"]: b for b in doc["briefs"]}
    yes = lambda v: None if v is None else str(v).strip().lower() in ("yes", "y", "true", "1")
    check_pairs, by_tag = [], {}
    overall, hps, check_rates, defect_free = [], [], [], []
    measures = {name: [] for name in ("hands_detector", "faces_detector", "sharpness", "border_touch", "apose_pose",
                                      "seam", "defect_free_vs_overall4")}
    for item_id, answer in answers.items():
        info = key.get(item_id)
        row = scored.get(info["image"]) if info else None
        if not row:
            continue
        brief = briefs[info["brief"]]
        for n, check in enumerate(row.get("checks", []), 1):
            human = yes(answer.get("checks", {}).get(str(n)))
            auto = None if check.get("p_yes") is None else check["p_yes"] >= metrics.LIMITS["check_pass"]
            check_pairs.append((auto, human))
            by_tag.setdefault(check["tag"], []).append((auto, human))
        if isinstance(answer.get("overall"), (int, float)):
            overall.append(answer["overall"])
            hps.append(row.get("hps"))
            check_rates.append(metrics.summarise([row])["check_pass_rate"])
            defect_free.append(float(not row["failures"]))
            measures["defect_free_vs_overall4"].append((not row["failures"], answer["overall"] >= 4))
        det = row.get("detect") or {}
        if brief.get("hands") and det.get("hands") is not None:
            measures["hands_detector"].append((det["hands"] >= min(brief["hands"], 2), yes(answer.get("hands_ok"))))
        if brief.get("faces") and det.get("faces") is not None:
            measures["faces_detector"].append((det["faces"] >= brief["faces"], yes(answer.get("face_ok"))))
        tech = row.get("technical") or {}
        if tech.get("sharpness") is not None:
            measures["sharpness"].append((tech["sharpness"] >= metrics.LIMITS["sharpness_min"], yes(answer.get("sharp"))))
        sil = row.get("silhouette")
        if sil and brief.get("plain"):
            human = yes(answer.get("cropped"))
            measures["border_touch"].append((sil["border_touch"] <= metrics.LIMITS["border_touch_max"],
                                             None if human is None else not human))
        if brief.get("three_d") and row.get("pose") is not None:
            human = next((yes(answer.get("checks", {}).get(str(n))) for n, c in enumerate(brief["checks"], 1)
                          if c["tag"] == "pose"), None)
            measures["apose_pose"].append((bool(row["pose"].get("apose_ok")), human))
        if brief.get("tileable") and row.get("seam"):
            measures["seam"].append((row["seam"]["seam"] <= metrics.LIMITS["seam_ratio_max"], yes(answer.get("artefact_free"))))
    result = {
        "items": len(answers),
        "vlm_checks": metrics.agreement(check_pairs),
        "vlm_checks_by_tag": {t: metrics.agreement(p) for t, p in sorted(by_tag.items())},
        "spearman_vs_overall": {"hps": metrics.spearman(hps, overall),
                                "check_pass_rate": metrics.spearman(check_rates, overall),
                                "defect_free": metrics.spearman(defect_free, overall)},
        "binary_measures": {k: metrics.agreement(v) for k, v in measures.items()},
    }
    dest = Path(args.out) if args.out else Path(args.answers).with_name("agreement.json")
    dest.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", help="runtime home holding output/ (default $ARTPIPE_HOME, $ARTPIPE_CANONICAL or the checkout)")
    parser.add_argument("--briefs", default=str(BRIEFS))
    sub = parser.add_subparsers(dest="command", required=True)

    def selection(p):
        p.add_argument("--label", required=True, help="output folder name, e.g. baseline or ab-sampler")
        p.add_argument("--brief", nargs="*", default=[], help="brief IDs")
        p.add_argument("--style", nargs="*", default=[])
        p.add_argument("--subject", nargs="*", default=[])
        p.add_argument("--seeds", nargs="*", type=int, help="N for the first N pinned seeds, or explicit seeds")
        p.add_argument("--override", help="JSON merged into every generation step; null removes a field")
        p.add_argument("--post", help="JSON list of chained step templates ($prev, $prompt, $seed)")
        p.add_argument("--art", help="art executable (default $ARTPIPE_ART or ./art)")
        p.add_argument("--priority", type=int, default=0)
        p.add_argument("--dry-run", action="store_true", help="plan and save jobs only")

    def scoring(p):
        p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
        p.add_argument("--chunk", type=int, default=60, help="images per GPU lease")
        p.add_argument("--no-vlm", action="store_true")
        p.add_argument("--no-hps", action="store_true")
        p.add_argument("--no-landmarks", action="store_true")

    selection(sub.add_parser("generate", help="plan and run briefs"))
    p = sub.add_parser("score", help="score generated images")
    p.add_argument("--label", required=True)
    p.add_argument("--brief", nargs="*", default=[])
    scoring(p)
    p = sub.add_parser("card", help="write scorecard JSON, Markdown and contact sheets")
    p.add_argument("--label", required=True)
    p.add_argument("--baseline", default="baseline")
    p = sub.add_parser("ab", help="generate, score and compare against the baseline")
    selection(p)
    scoring(p)
    p.add_argument("--baseline", default="baseline")
    p = sub.add_parser("blind", help="build a blinded review set")
    p.add_argument("--label", dest="label_list", nargs="+", required=True)
    p.add_argument("--out")
    p.add_argument("--key", help="where to write the unblinding key (default beside the set)")
    p.add_argument("--shuffle-seed", type=int, default=2026)
    p = sub.add_parser("agree", help="agreement of automated measures with reviewer answers")
    p.add_argument("--key", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out")
    args = parser.parse_args(argv)
    doc = load_briefs(args.briefs)
    if args.command == "generate":
        return int(bool(generate(args, doc)))
    if args.command == "score":
        return score(args, doc)
    if args.command == "card":
        return card(args, doc)
    if args.command == "ab":
        failed = generate(args, doc)
        if args.dry_run:
            return int(bool(failed))
        score(args, doc)
        card(args, doc)
        return int(bool(failed))
    if args.command == "blind":
        return blind(args, doc)
    return agree(args, doc)


if __name__ == "__main__":
    sys.exit(main())
