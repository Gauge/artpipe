"""Gated refset build: canonical front, then head, then the rest; best of N, retries, unresolved list.

Each stage plans and runs a `refset` step through the Artpipe launcher, gates every candidate with
gate.py and feeds accepted canonical images forward (canon_body, canon_head). Failed images are
regenerated with shifted seeds up to --retries times, then reported unresolved with their failing
checks. The final folder holds only accepted images; `set.json` says whether the set is complete.

  $PY eval/artpipe/refset/build.py --label NAME --input REF.png --style anime_realistic \
      --description "..." [--images ...] [--candidates 3] [--retries 2] [--views side=..,back=..]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

ART = os.environ.get("ARTPIPE_ART") or str(
    Path(os.environ["ARTPIPE_DEV_ROOT"]) / "nvme-art" if os.environ.get("ARTPIPE_DEV_ROOT") else ROOT / "art")
HOME = Path(os.environ.get("ARTPIPE_HOME") or os.environ.get("ARTPIPE_CANONICAL") or ROOT)


def art_run(step: dict, name: str) -> Path:
    """Plan and run one step through the launcher; return its refset.json path."""
    name = f"{name}-{time.strftime('%H%M%S')}"
    plan = subprocess.run([ART, "plan", json.dumps({"steps": [step]}), "--save", name],
                          cwd=ROOT, capture_output=True, text=True)
    doc = json.loads(plan.stdout.strip().splitlines()[-1])
    if not doc.get("ok", True) or "job" not in doc:
        raise RuntimeError(f"plan failed: {plan.stdout[-500:]} {plan.stderr[-500:]}")
    job = doc["job"]
    job_path = job if Path(job).is_absolute() else (ROOT / job if (ROOT / job).exists() else HOME / job)
    for tries in range(4):
        run = subprocess.run([ART, "run", str(job_path), *PRIORITY], cwd=ROOT, capture_output=True, text=True)
        last = json.loads(run.stdout.strip().splitlines()[-1])
        # A shared ComfyUI restarted by another job refuses connections for a while: wait, run again.
        if last.get("ok") or "Connection refused" not in str(last.get("error")) or tries == 3:
            break
        print(f"[build] ComfyUI unreachable, retrying {name} in 90 s", file=sys.stderr, flush=True)
        time.sleep(90)
    if not last.get("ok"):
        raise RuntimeError(f"run failed: {run.stdout[-800:]}")
    rel = last["results"][step["id"]]
    return HOME / rel


def free_comfy(need_mib=10000, timeout=60):
    """While holding the GPU lease, ask the shared ComfyUI to unload its models, then wait for VRAM."""
    import urllib.request
    req = urllib.request.Request("http://127.0.0.1:8188/free", method="POST",
                                 data=json.dumps({"unload_models": True, "free_memory": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=15).read()
    except OSError:
        return
    import torch
    end = time.time() + timeout
    while time.time() < end and torch.cuda.mem_get_info()[0] < need_mib * 2**20:
        time.sleep(1)


@contextmanager
def gpu_lease():
    """The shared Artpipe GPU lease, with the shared ComfyUI's models unloaded inside it."""
    from broker_runner import gpu
    with gpu({"model": "refset-gate", "transient": True,
              "resources": {"vram_mib": 12000, "estimated": True}}, int(PRIORITY[1]) if PRIORITY else 0, None):
        free_comfy()
        yield


CORPUS = {"path": None, "outfit": "default"}
BACK_FACING = set()   # names of the spec's back-facing views (yaw strictly between 90 and 270)
PRIORITY: list = []   # extra `art run` arguments, e.g. ["--priority", "2"]
ANCHORS: dict = {}    # yaw -> accepted full-body view of this build; later views are placed between them


def note_anchor(rec: dict, path: Path):
    cam = rec.get("camera") or {}
    if cam.get("framing") == "full_body" and rec.get("group", "body") == "body":
        ANCHORS[int(cam.get("yaw", 0)) % 360] = str(path)


def gate_run(doc: Path, input_path: Path, inventory, device: str) -> dict:
    """Gate one refset: CPU measures, then the VLM pass inside the shared GPU lease."""
    import gate as gatemod

    g = gatemod.Gate(device=device, vlm_context=gpu_lease if device == "cuda" else None,
                     corpus=CORPUS["path"], corpus_outfit=CORPUS["outfit"], anchors=ANCHORS)
    try:
        res = g.evaluate(doc, input_path, inventory)
    finally:
        g.close()
    out = doc.parent / "gate.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def build(a) -> dict:
    out = Path(a.out or HOME / "output/validation/refset" / a.label)
    out.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(Path(a.inventory).read_text()) if a.inventory else None
    base = {"kind": "refset", "seed": a.seed, "input": a.input, "candidates": a.candidates, "sheet": False}
    if a.style_file:
        base["style_file"] = a.style_file
    else:
        base["style"] = a.style
    for key in ("description",):
        if getattr(a, key):
            base[key] = getattr(a, key)
    for pair in a.views or []:
        k, v = pair.split("=", 1)
        base[{"three_quarter": "input_three_quarter", "side": "input_side", "back": "input_back"}[k]] = v
    for key in ("view_lora", "turnaround_sheet"):
        if getattr(a, key):
            base[key] = True
    for pair in a.option or []:   # any other refset option, KEY=JSON
        k, v = pair.split("=", 1)
        try:
            base[k] = json.loads(v)
        except ValueError:
            base[k] = v
    import refset
    spec = refset.load_spec()
    images = [i["name"] for i in refset.select(refset.expand(spec), a.images)]
    BACK_FACING.update(i["name"] for i in refset.expand(spec) if 90 < int(i["camera"]["yaw"]) % 360 < 270)
    a.direct_back = base.get("turn_method") == "direct_edit" and "body_side" in images
    log = {"label": a.label, "stages": [], "accepted": {}, "unresolved": {}, "started": time.time()}
    input_abs = Path(a.input) if Path(a.input).is_absolute() else (
        ROOT / a.input if (ROOT / a.input).exists() else HOME / a.input)
    if a.resume and (out / "build.json").exists():
        log = json.loads((out / "build.json").read_text())
        for rec in log["accepted"].values():
            note_anchor(rec, out / rec["file"])
        log.setdefault("resumed", []).append(time.time())
        log["unresolved"] = {}
        if a.regate and log["accepted"]:
            # Re-check the accepted images with the current checks; failures are generated again.
            _write_accepted(out, log)
            res = gate_run(out / "refset.json", input_abs, inventory, a.device)
            log.setdefault("regates", []).append({k: v["reasons"] for k, v in res["summary"].items()})
            for name, s in res["summary"].items():
                if s["accepted"]:
                    log["accepted"][name]["gate"] = res["results"][name][0]["checks"]
                else:
                    archive = out / "passes" / "regate"
                    archive.mkdir(parents=True, exist_ok=True)
                    shutil.move(out / f"{name}.png", archive / f"{name}.png")
                    log["accepted"].pop(name)
                    log["unresolved"][name] = {"reasons": s["reasons"], "attempts": 0, "group": s["group"]}
    log["input_abs"] = str(input_abs)

    def stage(names, extra, tag, offset=0, archive=None):
        pending, attempt = [n for n in names if archive is not None or n not in log["accepted"]], 0
        if not pending:
            return True
        while pending and attempt <= a.retries:
            step = {**base, **extra, "id": "set", "images": pending, "seed_offset": offset + attempt * 1000}
            doc = art_run(step, f"refset-{a.label}-{tag}-{attempt}")
            res = gate_run(doc, input_abs, inventory, a.device)
            log["stages"].append({"stage": tag, "attempt": attempt, "refset": str(doc),
                                  "accepted": res["accepted"], "images": res["images"]})
            records = {e["name"]: e for e in json.loads(doc.read_text())["images"]}
            for name in list(pending):
                s = res["summary"].get(name)
                if s and s["accepted"]:
                    dst = out / f"{name}.png"
                    if archive is not None and dst.exists():   # keep every pass
                        archive.mkdir(parents=True, exist_ok=True)
                        shutil.move(dst, archive / dst.name)
                        if (out / "masks" / dst.name).exists():
                            shutil.move(out / "masks" / dst.name, archive / f"{name}.mask.png")
                    shutil.copyfile(s["file"], dst)
                    rec = dict(records[name])
                    cand = (rec.get("candidates") or [{}])[s["candidate"]] if rec.get("candidates") else {}
                    rec.update({k: v for k, v in cand.items() if k != "file"})
                    if rec.get("mask") and (doc.parent / rec["mask"]).exists():
                        (out / "masks").mkdir(exist_ok=True)
                        shutil.copyfile(doc.parent / rec["mask"], out / "masks" / f"{name}.png")
                        rec["mask"] = f"masks/{name}.png"
                    rec.pop("candidates", None)
                    rec.update(file=dst.name, attempt=attempt, candidate=s["candidate"],
                               gate=res["results"][name][s["candidate"]]["checks"])
                    log["accepted"][name] = rec
                    note_anchor(rec, dst)
                    log["unresolved"].pop(name, None)
                    pending.remove(name)
                elif s:
                    log["unresolved"][name] = {"reasons": s["reasons"], "attempts": attempt + 1,
                                               "group": s["group"]}
            attempt += 1
            (out / "build.json").write_text(json.dumps(log, indent=1) + "\n")
        return not pending

    if not stage(["body_front"], {}, "front"):
        log["complete"] = False
        log["blocked"] = "body_front was not accepted, so nothing derived from it was generated"
    else:
        front = log["accepted"]["body_front"]
        canon = {"canon_body": str(out / "body_front.png"),
                 "canon_scale": (front.get("placement") or {}).get("scale")}
        need_head = any(n != "body_front" and (n.startswith(("head_", "expr_"))) for n in images)
        ok_head = True
        if need_head:
            ok_head = stage(["head_front"], canon, "head")
            if ok_head:
                canon["canon_head"] = str(out / "head_front.png")
        rest = [n for n in images if n not in ("body_front", "head_front")]
        if not ok_head:
            for n in rest:
                if n.startswith(("head_", "expr_")):
                    log["unresolved"][n] = {"reasons": ["blocked: head_front not accepted"], "attempts": 0}
            rest = [n for n in rest if not n.startswith(("head_", "expr_"))]
        if rest:
            groups = {i["name"]: i["group"] for i in refset.expand(spec)}
            many = [n for n in rest if groups.get(n) in a.best_of_groups]
            few = [n for n in rest if n not in many]
            extra = {k: v for k, v in canon.items() if v is not None}
            if many:
                # direct_edit: the back-facing turns come after the side view and take it as a second
                # image (canon_side), so hanging hair keeps the length the side shows.
                later = [n for n in many if n in BACK_FACING] if a.direct_back else []
                stage([n for n in many if n not in later], extra, "rest")
                if later:
                    side = {"canon_side": str(out / "body_side.png")} if "body_side" in log["accepted"] else {}
                    stage(later, {**extra, **side}, "back")
            if few:
                stage(few, {**extra, "candidates": a.other_candidates}, "more")
        log["complete"] = not log["unresolved"] and set(log["accepted"]) >= set(images)
        if a.element_gate:
            ok_el = element_stage(a, out, log, stage, canon)
            log["complete"] = log["complete"] and ok_el
    if log["accepted"]:
        _write_accepted(out, log)
        if a.element_gate:
            # Fixes changed pixels after the per-image gate: what is delivered must pass it as it is now.
            res = gate_run(out / "refset.json", input_abs, inventory, a.device)
            if revert_refcheck(out, log, res):
                _write_accepted(out, log)
                res = gate_run(out / "refset.json", input_abs, inventory, a.device)
                if log.get("inventory") and a.refcheck:   # measure the delivered views, no fixes
                    import elements
                    tool = Path(a.inventory_tool) if a.inventory_tool else ROOT / "eval/artpipe/char3d/inventory.py"
                    elements.write_inventory(out, log["element_gate"][-1], tool, log["accepted"])
                    rc = refcheck_run(out / log["inventory"], 0)
                    log["refcheck"] = rc
                    log["refcheck_rounds"].append({k: rc.get(k) for k in ("ok", "report", "why")}
                                                  | {"failures": len(rc.get("hard_failures", [])), "after_revert": True})
                    record_refcheck(log, rc)
            log["final_gate"] = {k: v["reasons"] for k, v in res["summary"].items()}
            for name, s in res["summary"].items():
                if not s["accepted"]:
                    log["unresolved"][name] = {"reasons": ["final gate: " + r for r in s["reasons"]],
                                               "attempts": 0, "group": s["group"]}
            log["complete"] = bool(log.get("complete")) and all(s["accepted"] for s in res["summary"].values())
    if a.refine and log["accepted"]:
        refine_stage(a, out, log, input_abs, inventory)
    log["finished"] = time.time()
    (out / "build.json").write_text(json.dumps(log, indent=1) + "\n")
    return log


REFINE_PROMPT = ("Redraw this exact image at a higher resolution with crisp, clean fine detail. Keep the "
                 "character, pose, framing, proportions, colours, lighting and background identical. "
                 "Do not add, remove or move anything.")


FIX_PROMPT = ("Change only the masked area of image 1 and keep everything else exactly as it is. In that area, "
              "{what}. {ref} the same character, so copy the design, colour and count of that element "
              "from it. Keep the art style, lighting, pose and proportions of image 1.")


def local_fix_stage(a, out: Path, log: dict, plan: dict, n: int) -> dict:
    """One masked Klein edit per view covering its conflicting elements, composited inside the mask
    only, gated like any other image, and kept only when it passes. Every pass is kept on disk."""
    from PIL import Image, ImageFilter
    import numpy as np
    import refset
    spec = refset.load_spec()
    bg = tuple(spec["defaults"]["background_rgb"])
    folder = out / "passes" / f"pass-{n}" / "local"
    folder.mkdir(parents=True, exist_ok=True)
    steps, meta = [], []
    # A back-facing view must never be asked for an item the inventory marks front_only (naming the
    # item is enough to make the model draw it): drop those fixes and scrub their names from notes.
    inventory = json.loads(Path(a.inventory).read_text()) if a.inventory else []
    front_only = sorted((i["name"] for i in inventory if i.get("front_only")), key=len, reverse=True)
    slugs = [n.lower().replace(" ", "-") for n in front_only] + [n.lower() for n in front_only]
    for name, item in list(plan.items()):
        if name in BACK_FACING:
            item["fixes"] = [f for f in item["fixes"]
                             if f["element"].lower() not in slugs and f["element"].lower().replace("_", " ") not in slugs]
            for f in item["fixes"]:
                for sl in slugs:
                    f["note"] = re.sub(re.escape(sl), "another element", f["note"], flags=re.I)
                    f["element"] = re.sub(re.escape(sl), "another element", f["element"], flags=re.I)
            if not item["fixes"]:
                plan.pop(name)
    if not plan:
        return {}
    for i, (name, item) in enumerate(plan.items()):
        masks = []
        for f in item["fixes"]:
            with Image.open(f["mask"]) as m:
                masks.append(np.asarray(m.convert("L")) > 127)
        union = np.any(masks, axis=0)
        mpath = folder / f"{name}.mask.png"
        Image.fromarray((union * 255).astype(np.uint8)).save(mpath)
        refs = list(dict.fromkeys(f["reference"] for f in item["fixes"]))[:2]
        what = "; ".join(f"fix the {f['element'].replace('_', ' ')} ({f['note']})" for f in item["fixes"])
        ref_imgs = [str(out / log["accepted"][r]["file"]) for r in refs]
        prompt = FIX_PROMPT.format(what=what, ref="Image 2 shows" if len(refs) == 1 else "Images 2 and 3 show")
        steps.append({"id": f"f{i}", "kind": "edit", "engine": "klein", "seed": a.seed + 7919 * (n + 1) + i,
                      "input": str(out / log["accepted"][name]["file"]), "references": ref_imgs,
                      "mask": str(mpath), "prompt": prompt})   # composited onto the flat view below
        meta.append((name, mpath, union, prompt, refs))
    plan_run = subprocess.run([ART, "plan", json.dumps({"steps": steps}), "--save",
                               f"refset-{a.label}-fix{n}-{time.strftime('%H%M%S')}"], cwd=ROOT, capture_output=True, text=True)
    doc = json.loads(plan_run.stdout.strip().splitlines()[-1])
    if "job" not in doc:
        print(f"[build] local fixes pass {n}: plan failed: {plan_run.stdout[-400:]}", file=sys.stderr, flush=True)
        return {"error": f"plan failed: {plan_run.stdout[-400:]} {plan_run.stderr[-400:]}"}
    job_path = ROOT / doc["job"] if (ROOT / doc["job"]).exists() else HOME / doc["job"]
    run = subprocess.run([ART, "run", str(job_path), *PRIORITY], cwd=ROOT, capture_output=True, text=True)
    last = json.loads(run.stdout.strip().splitlines()[-1])
    report = {}
    entries = [dict(log["accepted"]["body_front"], file="body_front.png")]
    shutil.copyfile(out / "body_front.png", folder / "body_front.png")
    for i, (name, mpath, union, prompt, refs) in enumerate(meta):
        rel = last.get("results", {}).get(f"f{i}")
        if not rel:
            report[name] = {"kept": False, "why": "edit produced no image"}
            continue
        with Image.open(out / log["accepted"][name]["file"]) as im:
            orig = im.convert("RGBA")
        with Image.open(HOME / rel) as im:
            edit = im.convert("RGBA").resize(orig.size, Image.Resampling.LANCZOS)
        flat = Image.new("RGBA", orig.size, (*bg, 255))
        flat.alpha_composite(edit)
        soft = Image.open(mpath).convert("L").filter(ImageFilter.GaussianBlur(3))
        fixed = Image.composite(flat, orig, soft)
        fixed.save(folder / f"{name}.png")
        rec = {k: v for k, v in log["accepted"][name].items() if k not in ("gate", "mask")}
        rec.update(file=f"{name}.png", local_fix={"pass": n, "mask": str(mpath), "prompt": prompt, "references": refs})
        entries.append(rec)
        report[name] = {"kept": False, "fixed": str(folder / f"{name}.png")}
    docf = {k: v for k, v in json.loads(Path(log["stages"][-1]["refset"]).read_text()).items() if k != "images"}
    docf["images"] = entries
    (folder / "refset.json").write_text(json.dumps(docf, indent=1))
    inventory = json.loads(Path(a.inventory).read_text()) if a.inventory else None
    res = gate_run(folder / "refset.json", Path(log["input_abs"]), inventory, a.device)
    for name in list(report):
        s = res["summary"].get(name)
        if not s or not report[name].get("fixed"):
            continue
        if s["accepted"]:
            archive = out / "passes" / f"pass-{n}"
            shutil.copyfile(out / f"{name}.png", archive / f"{name}.before.png")
            shutil.copyfile(folder / f"{name}.png", out / f"{name}.png")
            rec = log["accepted"][name]
            rec.update(local_fix=entries[[e["name"] for e in entries].index(name)]["local_fix"],
                       gate=res["results"][name][0]["checks"])
            if rec.get("mask") and (out / rec["mask"]).exists():   # the figure outline may have changed
                import design_views
                with Image.open(out / f"{name}.png") as im:
                    _, fg, _ = design_views.extract_foreground(np.asarray(im.convert("RGBA")))
                Image.fromarray((fg * 255).astype(np.uint8)).save(out / rec["mask"])
            report[name]["kept"] = True
        else:
            report[name]["why"] = s["reasons"]
    print(f"[build] local fixes pass {n}: {report}", file=sys.stderr, flush=True)
    return report


def element_stage(a, out: Path, log: dict, stage, canon: dict) -> bool:
    """Inventory gate on the accepted body views; regenerate views with unexplained conflicts (new
    seeds, never dropping an element) up to --element-retries, then write OUT/inventory.json."""
    import elements
    tool = Path(a.inventory_tool) if a.inventory_tool else ROOT / "eval/artpipe/char3d/inventory.py"
    extra = {k: v for k, v in canon.items() if v is not None}
    log.setdefault("element_gate", [])
    start = len(list((out / "inventory").glob("pass-*")))   # a resumed build keeps earlier passes
    for i in range(a.element_retries + 1):
        n = start + i
        res = elements.run(out, log["accepted"], tool, n, audit=a.element_audit, explain=a.element_explain,
                           elements=a.element_list or a.inventory, masks=a.masks,
                           mask_threshold=a.mask_threshold, mask_min_threshold=a.mask_min_threshold,
                           priority=a.priority)
        bad = elements.offending_views(res)
        res["offending"] = bad
        log["element_gate"].append(res)
        (out / "build.json").write_text(json.dumps(log, indent=1) + "\n")
        print(f"[build] element gate pass {n}: ok={res['ok']} unexplained={len(res.get('unexplained', []))} "
              f"views to redo={sorted(bad)}", file=sys.stderr, flush=True)
        if res["ok"] or i == a.element_retries:
            break
        plan = elements.fix_plan(res, out, log["accepted"]) if res.get("views") else {}
        res["fix_plan"] = plan
        # The caller's kept front is the anchor: it is never edited or regenerated here.
        fixed = {k for k, r in log["accepted"].items() if r.get("method") == "keep"} | {"body_front"}
        local = {k: v for k, v in plan.items() if v["mode"] == "local"
                 and not (k in fixed and log["accepted"][k].get("method") == "keep")}
        redo = [k for k, v in plan.items() if v["mode"] == "regenerate" and k not in fixed]
        if not local and not redo:
            break
        if local:
            res["local_fixes"] = local_fix_stage(a, out, log, local, n)
        if redo:
            # as in the first build: back-facing turns after the side, with it as their second image
            later = [k for k in redo if a.direct_back and k in BACK_FACING]
            arch = out / "passes" / f"pass-{n}"
            if len(later) < len(redo):
                stage([k for k in redo if k not in later], extra, f"elements{n + 1}", offset=10000 * (n + 1),
                      archive=arch)
            if later:
                side = {"canon_side": str(out / "body_side.png")} if "body_side" in log["accepted"] else {}
                stage(later, {**extra, **side}, f"elements{n + 1}b", offset=10000 * (n + 1), archive=arch)
    last = log["element_gate"][-1]
    if last.get("folder") and (Path(last["folder"]) / "gate.json").exists():
        log["inventory"] = str(elements.write_inventory(out, last, tool, log["accepted"]).name)
    if log.get("inventory") and a.refcheck:
        record_refcheck(log, refcheck_stage(a, out, log, tool))
    if not last["ok"]:
        log["unresolved"]["element_inventory"] = {
            "reasons": last.get("unexplained") or [last.get("why", "inventory gate failed")],
            "attempts": len(log["element_gate"]), "group": "inventory"}
    return bool(last["ok"])


def record_refcheck(log: dict, rc: dict) -> dict:
    """Keep refcheck's verdict as advisory in the build record; it never makes the set unresolved.
    Calibrated against blind review (2026-12-17) it failed every view of a set, the accepted anchor
    front included, mostly on segmentation, and missed a wrong back three-quarter, so it stays a
    repair tool and reviewers read its failures."""
    log["unresolved"].pop("element_refcheck", None)   # builds resumed from before the change
    failures = [f"{f.get('element') or 'figure'}:{f.get('check')}:{f.get('view')} {f.get('value')} > {f.get('limit')}"
                for f in rc.get("hard_failures", [])][:60]
    log["refcheck_advisory"] = {"ok": bool(rc.get("ok")), "advisory": True, "report": rc.get("report"),
                                "failures": failures or ([] if rc.get("ok") else [rc.get("why", "refcheck failed")])}
    return log["refcheck_advisory"]


def refcheck_stage(a, out: Path, log: dict, tool: Path) -> dict:
    """refcheck rounds: adopt its guarded deterministic fixes, send each remaining repair (mask and
    prompt) through the masked local fix, rebuild the inventory views and measure again."""
    import elements
    log.setdefault("refcheck_rounds", [])
    for r in range(a.element_retries + 1):
        rc = refcheck_run(out / log["inventory"], a.refcheck_fixes)
        log["refcheck"] = rc
        log["refcheck_rounds"].append({k: rc.get(k) for k in ("ok", "report", "why")}
                                      | {"failures": len(rc.get("hard_failures", []))})
        print(f"[build] refcheck round {r}: ok={rc.get('ok')} failures={len(rc.get('hard_failures', []))}",
              file=sys.stderr, flush=True)
        if not rc.get("report"):
            return rc
        adopted = adopt_refcheck_views(out, log, Path(rc["report"]), r)
        if rc.get("ok") or r == a.element_retries:
            if adopted:   # measured on the adopted views
                elements.write_inventory(out, log["element_gate"][-1], tool, log["accepted"])
            return rc
        plan = {}
        for rep in json.loads(Path(rc["report"]).read_text()).get("repairs", []):
            name = elements.VIEW_NAME.get(rep["view"])
            if name and name != "body_front" and rep.get("mask"):
                ref = "body_back" if name == "body_front" else "body_front"
                plan.setdefault(name, {"mode": "local", "fixes": []})["fixes"].append(
                    {"element": ",".join(rep.get("elements") or []) or "figure", "kind": "refcheck",
                     "note": f"{', '.join(rep.get('metrics', []))}; {rep.get('prompt', '')}", "mask": rep["mask"],
                     "reference": ref if ref in log["accepted"] else "body_front"})
        if not plan:
            if adopted:
                elements.write_inventory(out, log["element_gate"][-1], tool, log["accepted"])
            return rc
        local_fix_stage(a, out, log, plan, 100 + r)
        elements.write_inventory(out, log["element_gate"][-1], tool, log["accepted"])
    return rc


def adopt_refcheck_views(out: Path, log: dict, report: Path, round_no: int) -> list:
    """Copy the views of refcheck's final fix pass over the accepted images (originals archived)."""
    import elements
    from PIL import Image
    import refset
    doc = json.loads(report.read_text())
    final = doc.get("final")
    if not final or str(final).endswith("pass-0"):
        return []
    bg = tuple(refset.load_spec()["defaults"]["background_rgb"])
    archive = out / "passes" / f"refcheck-{round_no}"
    archive.mkdir(parents=True, exist_ok=True)
    adopted = []
    for view in (report.parent / final / "views").glob("*.png"):
        name = elements.VIEW_NAME.get(view.stem)
        if not name or name not in log["accepted"]:
            continue
        rec = log["accepted"][name]
        if rec.get("method") == "keep":   # the caller's front is the anchor every turn was made from
            continue
        with Image.open(view) as im:
            rgba = im.convert("RGBA")
        if rec.get("mask") and (out / rec["mask"]).exists():
            # Take refcheck's colour changes only where it kept the figure: its own foreground can
            # drop pale parts near the ground (a white underskirt was erased this way), so the
            # figure keeps its matte and, where refcheck dropped it, its own pixels.
            import numpy as np
            with Image.open(out / rec["mask"]) as m, Image.open(out / rec["file"]) as cur:
                own = np.asarray(cur.convert("RGB"))
                ours = m.convert("L")
            arr = np.asarray(rgba).copy()
            dropped = arr[..., 3] < 128
            arr[dropped, :3] = own[dropped]
            arr[..., 3] = np.asarray(ours)
            rgba = Image.fromarray(arr, "RGBA")
        flat, alpha = refset.on_background(rgba, bg)
        shutil.copyfile(out / rec["file"], archive / rec["file"])
        if rec.get("mask") and (out / rec["mask"]).exists():
            shutil.copyfile(out / rec["mask"], archive / f"{name}.mask.png")
        flat.save(out / rec["file"])
        if alpha is not None and rec.get("mask"):
            alpha.save(out / rec["mask"])
        rec.setdefault("refcheck_fixes", []).append({"round": round_no, "pass": final, "report": str(report)})
        adopted.append(name)
    print(f"[build] adopted refcheck fixes for {adopted}", file=sys.stderr, flush=True)
    return adopted


def revert_refcheck(out: Path, log: dict, res: dict) -> list:
    """Put back the pre-refcheck pixels and matte of every view that refcheck's fixes made fail the
    per-image gate (a recolour through a wrong element mask can repaint skin). Returns the names."""
    reverted = []
    for name, s in res["summary"].items():
        rec = log["accepted"].get(name)
        if s["accepted"] or not rec or not rec.get("refcheck_fixes"):
            continue
        first = min(f["round"] for f in rec["refcheck_fixes"])
        archive = out / "passes" / f"refcheck-{first}"
        if not (archive / rec["file"]).exists():
            continue
        shutil.copyfile(out / rec["file"], archive / f"{name}.rejected.png")
        shutil.copyfile(archive / rec["file"], out / rec["file"])
        if rec.get("mask") and (archive / f"{name}.mask.png").exists():
            shutil.copyfile(archive / f"{name}.mask.png", out / rec["mask"])
        rec["refcheck_reverted"] = {"why": s["reasons"], "fixes": rec.pop("refcheck_fixes")}
        reverted.append(name)
    if reverted:
        print(f"[build] reverted refcheck fixes that failed the gate: {reverted}", file=sys.stderr, flush=True)
    return reverted


def refcheck_run(inventory: Path, fix_passes: int) -> dict:
    """Measured cross-view checks (dircheck with an element inventory): framing, rows, mirror, hull,
    pairs, palette, counts and faults. Every pass is written under the inventory's refcheck/ folder."""
    proc = subprocess.run([ART, "make", "dircheck", json.dumps({"input": str(inventory), "fix_passes": fix_passes,
                                                                "strict": True})],
                          cwd=ROOT, capture_output=True, text=True)
    (inventory.parent / "refcheck.log").write_text(proc.stdout[-20000:] + "\n--- stderr ---\n" + proc.stderr[-20000:])
    try:
        last = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        last = {}
    report = None
    for leaf in (last.get("results") or {}).values():
        if str(leaf).endswith("dircheck.json"):
            report = HOME / leaf
    if report is None and last.get("manifest"):   # a failing check exits nonzero but still writes its report
        found = sorted((HOME / last["manifest"]).parent.glob("*/dircheck.json"))
        report = found[0] if found else None
    if report is None or not Path(report).exists():
        return {"ok": False, "why": f"dircheck produced no report (exit {proc.returncode})"}
    doc = json.loads(Path(report).read_text())
    return {"ok": bool(doc.get("ok")) and proc.returncode == 0, "report": str(report),
            "hard_failures": doc.get("hard_failures", [])}


def _write_accepted(out: Path, log: dict):
    """refset.json for the accepted images in OUT, taking style and guides from the last run."""
    last = json.loads(Path(log["stages"][-1]["refset"]).read_text())
    entries = [{k: v for k, v in rec.items() if k != "gate"} for rec in log["accepted"].values()]
    doc = {k: v for k, v in last.items() if k != "images"}
    doc["images"] = entries
    (out / "refset.json").write_text(json.dumps(doc, indent=1) + "\n")


def _scaled(rec: dict, f: float) -> dict:
    rec = json.loads(json.dumps(rec))
    w, h = rec["camera"]["size"]
    rec["camera"]["size"] = [int(round(w * f / 16) * 16), int(round(h * f / 16) * 16)]
    fx, fy = rec["camera"]["size"][0] / w, rec["camera"]["size"][1] / h
    kp = rec.get("keypoints") or {}
    for key, pts in kp.items():
        if key == "guides":
            kp[key] = {k: v * fy for k, v in pts.items()}
        elif pts:
            kp[key] = [[x * fx, y * fy] for x, y in pts]
    pl = rec.get("placement")
    if pl:
        pl.update(raw_height_px=pl["raw_height_px"] * fy if pl.get("raw_height_px") else None,
                  ground_y=pl["ground_y"] * fy, axis_x=pl["axis_x"] * fx,
                  bbox=[pl["bbox"][0] * fx, pl["bbox"][1] * fy, pl["bbox"][2] * fx, pl["bbox"][3] * fy])
    return rec


def refine_stage(a, out: Path, log: dict, input_abs: Path, inventory):
    """Second pass: a Klein edit at refine x size per accepted image, kept only if it passes the gate."""
    import refset
    style = refset.load_style(a.style_file or a.style)
    names = list(log["accepted"])
    steps = []
    for i, name in enumerate(names):
        rec = _scaled(log["accepted"][name], a.refine)
        steps.append({"id": f"r{i}", "kind": "edit", "engine": "klein", "seed": a.seed,
                      "input": str(out / f"{name}.png"), "size": rec["camera"]["size"],
                      "prompt": REFINE_PROMPT + " Art style: " + style["facts"]})
    plan = subprocess.run([ART, "plan", json.dumps({"steps": steps}), "--save", f"refset-{a.label}-refine-{time.strftime('%H%M%S')}"],
                          cwd=ROOT, capture_output=True, text=True)
    job = json.loads(plan.stdout.strip().splitlines()[-1])["job"]
    job_path = ROOT / job if (ROOT / job).exists() else HOME / job
    run = subprocess.run([ART, "run", str(job_path)], cwd=ROOT, capture_output=True, text=True)
    last = json.loads(run.stdout.strip().splitlines()[-1])
    folder = out / "refined"
    folder.mkdir(exist_ok=True)
    entries = []
    for i, name in enumerate(names):
        rel = last.get("results", {}).get(f"r{i}")
        if not rel:
            continue
        src = HOME / rel
        if src.suffix == ".json":
            continue
        rec = _scaled(log["accepted"][name], a.refine)
        rec.pop("gate", None)
        dst = folder / f"{name}.png"
        from PIL import Image
        with Image.open(src) as im:
            im.convert("RGBA").resize(tuple(rec["camera"]["size"]), Image.Resampling.LANCZOS).save(dst)
        rec["file"] = dst.name
        entries.append(rec)
    doc = json.loads(json.dumps({"style": style, "consistency": refset.load_spec()["consistency"], "images": entries}))
    (folder / "refset.json").write_text(json.dumps(doc, indent=1))
    res = gate_run(folder / "refset.json", input_abs, inventory, a.device)
    log["refine"] = {"scale": a.refine, "run": last.get("manifest"), "kept": [], "rejected": {}}
    for name, s in res["summary"].items():
        if s["accepted"]:
            log["refine"]["kept"].append(name)
        else:
            log["refine"]["rejected"][name] = s["reasons"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--style", default="anime_realistic")
    ap.add_argument("--style-file")
    ap.add_argument("--description")
    ap.add_argument("--images", nargs="*")
    ap.add_argument("--views", nargs="*", help="three_quarter=PATH side=PATH back=PATH")
    ap.add_argument("--inventory")
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--best-of-groups", nargs="*", default=["body", "base", "head"],
                    help="groups that get --candidates; the rest get --other-candidates")
    ap.add_argument("--other-candidates", type=int, default=1)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--view-lora", action="store_true")
    ap.add_argument("--turnaround-sheet", action="store_true", help="add turnaround-sheet candidates for side and back")
    ap.add_argument("--refine", type=float, default=0.0, help="second-pass scale, e.g. 1.5 (0 = off)")
    ap.add_argument("--element-gate", action="store_true",
                    help="run the char3d inventory gate on the accepted body views (masks per element, no unexplained conflicts)")
    ap.add_argument("--inventory-tool", help="path to the char3d inventory.py (default eval/artpipe/char3d/inventory.py)")
    ap.add_argument("--element-list", help="elements to locate in every view (default: --inventory)")
    ap.add_argument("--element-audit", help="cross-view audit JSON that seeds the element list")
    ap.add_argument("--element-explain", help="JSON of accepted conflicts ELEMENT:KIND:VIEW -> reason")
    ap.add_argument("--element-retries", type=int, default=2)
    ap.add_argument("--masks", choices=("sam3", "vlmsam"), default="sam3",
                    help="element mask backend for the inventory gate and refcheck (default: sam3)")
    ap.add_argument("--mask-threshold", type=float, help="SAM 3 confidence threshold (default 0.5)")
    ap.add_argument("--mask-min-threshold", type=float, help="SAM 3 fallback confidence threshold (default 0.15)")
    ap.add_argument("--refcheck", action="store_true",
                    help="after the element gate, run the measured refcheck (dircheck) as a repair tool; "
                         "its failures are recorded as advisory (refcheck_advisory), not unresolved")
    ap.add_argument("--refcheck-fixes", type=int, default=0, help="refcheck's guarded deterministic fix passes (0-3)")
    ap.add_argument("--corpus", help="identity references JSON (approved images of this design tagged with view and "
                                     "outfit); adds identity_corpus to every full-body view")
    ap.add_argument("--corpus-outfit", default="default", help="outfit tag prefix of the references to compare against")
    ap.add_argument("--option", action="append", help="extra refset option KEY=JSON, e.g. control=false")
    ap.add_argument("--priority", type=int, help="GPU queue priority passed to art run")
    ap.add_argument("--resume", action="store_true", help="continue the build in --out, keeping accepted images")
    ap.add_argument("--regate", action="store_true", help="with --resume, re-gate accepted images and redo failures")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if not (os.environ.get("ARTPIPE_HOME") or os.environ.get("ARTPIPE_CANONICAL")):
        ap.error("Set ARTPIPE_HOME or ARTPIPE_CANONICAL to the runtime checkout")
    CORPUS.update(path=args.corpus, outfit=args.corpus_outfit)
    if args.priority is not None:
        PRIORITY[:] = ["--priority", str(args.priority)]
    log = build(args)
    print(json.dumps({"complete": log.get("complete"), "accepted": len(log["accepted"]),
                      "unresolved": {k: v["reasons"] for k, v in log["unresolved"].items()},
                      **({"refcheck_advisory": log["refcheck_advisory"]["failures"]} if "refcheck_advisory" in log else {})}))


if __name__ == "__main__":
    main()
