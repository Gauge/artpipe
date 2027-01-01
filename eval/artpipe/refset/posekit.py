"""Pose-library chains from one approved front: skeletons, Artpipe jobs, and the acceptance gate.

  python eval/artpipe/refset/posekit.py skeleton FRONT.png --pose apose|tpose [--angle 45] --out POSE.json
  python eval/artpipe/refset/posekit.py chain apose|tpose --front FRONT.png --pose POSE.json --seeds 21 22 23 \
      [--detail TEXT] --out JOB.json
  python eval/artpipe/refset/posekit.py chain hands --image APOSE.png --pose POSE.json --seeds 21 22 23 --out JOB.json
  python eval/artpipe/refset/posekit.py chain expressions --front FRONT.png --seeds 21 22 23 --out JOB.json
  python eval/artpipe/refset/posekit.py gate --refset REFSET.json --pose POSE.json --source SOURCE.png \
      --out DIR CAND.png [CAND.png ...] [--no-vlm]

`skeleton` needs the DWPose models (the ComfyUI venv has onnxruntime). Then `./art plan JOB.json --save NAME`
and `./art run JOB` run the chain; each seed's final step is listed under `final` in
JOB.posekit.json. `gate` runs the refset gate on each candidate with the requested skeleton,
then the pose-agreement check (and the hand outline score) against the source the chain started from.
Prompts live in workflows/artpipe/refset/posechains.json; character facts go in --detail only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import pose_edits  # noqa: E402

TEMPLATES = ROOT / "workflows/artpipe/refset/posechains.json"
DET = {"nose": "nose", "r_sho": "r_shoulder", "r_elb": "r_elbow", "r_wri": "r_wrist", "l_sho": "l_shoulder",
       "l_elb": "l_elbow", "l_wri": "l_wrist", "r_hip": "r_hip", "r_knee": "r_knee", "r_ank": "r_ankle",
       "l_hip": "l_hip", "l_knee": "l_knee", "l_ank": "l_ankle", "r_eye": "r_eye", "l_eye": "l_eye",
       "r_ear": "r_ear", "l_ear": "l_ear"}
HAND = 0.108          # wrist to fingertip, fraction of the figure height (refrig default)


def _rgb(path):
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"))


def target_joints(det_px: dict, upper: float, fore: float, angle: float) -> dict:
    """Straight arms from the detected shoulders, `angle` degrees below horizontal; everything else as found."""
    j = {k: det_px.get(v) for k, v in DET.items()}
    rs, ls = det_px["r_shoulder"], det_px["l_shoulder"]
    j["neck"] = ((rs[0] + ls[0]) / 2, (rs[1] + ls[1]) / 2)
    a = math.radians(angle)
    for s, sign, sh in (("r", -1, rs), ("l", 1, ls)):   # anatomical right is the viewer's left
        el = (sh[0] + sign * upper * math.cos(a), sh[1] + upper * math.sin(a))
        wr = (el[0] + sign * fore * math.cos(a), el[1] + fore * math.sin(a))
        j[f"{s}_sho"], j[f"{s}_elb"], j[f"{s}_wri"] = tuple(sh), el, wr
    return j


def normalised(j: dict, w: int, h: int) -> list:
    return [[round(j[n][0] / w, 5), round(j[n][1] / h, 5), 1.0] if j.get(n) else [0.0, 0.0, 0.0]
            for n in pose_edits.NAMES]


def skeleton(front, pose="apose", angle=None, det=None, forearm=None) -> dict:
    """Target and source COCO-18 keypoints on the front's canvas (widened for level arms)."""
    import numpy as np
    rgb = _rgb(front)
    h, w = rgb.shape[:2]
    fig = pose_edits.figure_height(rgb)
    if det is None:
        import refpose
        props, found = refpose.fit_image(front)
        det = {k: tuple(map(float, v[:2])) for k, v in found["body"].items()}
        if found.get("chin"):
            det["chin"] = tuple(map(float, found["chin"]))
    else:
        props = {}
    if not {"r_shoulder", "l_shoulder"} <= det.keys():
        raise SystemExit("the detector found no shoulders on the front")
    import refrig
    upper = props.get("upper_arm", refrig.DEFAULT_PROPORTIONS["upper_arm"]) * fig
    fore = (forearm or props.get("forearm", refrig.DEFAULT_PROPORTIONS["forearm"])) * fig
    angle = {"apose": 45.0, "tpose": 0.0}[pose] if angle is None else angle
    a = math.radians(angle)
    centre = (det["r_shoulder"][0] + det["l_shoulder"][0]) / 2
    half = abs(det["l_shoulder"][0] - det["r_shoulder"][0]) / 2
    reach = half + (upper + fore + HAND * fig) * math.cos(a) + 0.03 * fig
    grow_l, grow_r = max(0.0, reach - centre), max(0.0, reach - (w - centre))
    width = int(math.ceil((w + grow_l + grow_r) / 16) * 16) if grow_l + grow_r > 0 else w
    left = int(round(grow_l + (width - w - grow_l - grow_r) / 2)) if width > w else 0
    shifted = {k: (v[0] + left, v[1]) for k, v in det.items()}
    tj = target_joints(shifted, upper, fore, angle)
    sj = {k: shifted.get(v) for k, v in DET.items()}
    sj["neck"] = tj["neck"]
    return {"pose": pose, "angle": angle, "width": width, "height": h, "source_size": [w, h],
            "box": [-left, 0, width - left, h], "figure_height": fig,
            "lengths_px": {"upper_arm": round(upper, 1), "forearm": round(fore, 1)},
            "keypoints": normalised(tj, width, h), "source_keypoints": normalised(sj, width, h),
            "pixels": {k: [round(v[0], 1), round(v[1], 1)] for k, v in tj.items() if v},
            "detected": {k: [round(v[0], 1), round(v[1], 1)] for k, v in shifted.items()},
            "chin_y": round(det["chin"][1], 1) if "chin" in det else None}


def hand_centres(pose: dict) -> dict:
    """Hand centre and forearm direction per side (l, r) in canvas pixels."""
    import numpy as np
    px = pose["pixels"]
    out = {}
    for s in "lr":
        el, wr = np.array(px[f"{s}_elb"], float), np.array(px[f"{s}_wri"], float)
        d = (wr - el) / max(1e-6, float(np.linalg.norm(wr - el)))
        out[s] = (wr + d * 0.045 * pose["figure_height"], d)
    return out


def _abs(p):
    return str(Path(p).resolve())


def chain(kind, seeds, *, front=None, pose=None, image=None, detail="", closeup=1024) -> dict:
    t = json.loads(TEMPLATES.read_text())
    detail = (detail.strip() + " ") if detail and detail.strip() else ""
    steps, final = [], {}
    if kind in ("apose", "tpose"):
        base = _abs(front)
        if pose["width"] != pose["source_size"][0]:
            steps.append({"id": "wide", "kind": "edit", "input": base, "canvas": {"box": pose["box"]}})
            base = "@wide"
        for s in seeds:
            n = f"s{s}"
            steps += [
                {"id": f"pose-{n}", "kind": "edit", "engine": "qwenedit", "input": base, "keypoints": pose["keypoints"],
                 "figure_scale": 1.0, "width": pose["width"], "height": pose["height"], "seed": s,
                 "prompt": t["pose"].format(words=t["words"][kind], detail=detail)},
                {"id": f"paste-{n}", "kind": "edit", "input": base, "seed": s,
                 "repose": {"from": f"@pose-{n}", "keypoints": pose["keypoints"],
                            "source_keypoints": pose["source_keypoints"]}},
                {"id": f"fill-{n}", "kind": "edit", "engine": "qwenedit", "input": f"@paste-{n}",
                 "mask": f"@paste-{n}/hole", "crop_context": 0.5, "feather": 2, "keep_backdrop": 10, "seed": s,
                 "prompt": t["fill"]},
                {"id": f"junc-{n}", "kind": "edit", "engine": "qwenedit", "input": f"@fill-{n}",
                 "mask": f"@paste-{n}/junction", "crop_context": 0.4, "ramp": 16, "keep_backdrop": 10, "seed": s,
                 "prompt": t["junction"]},
                {"id": f"handl-{n}", "kind": "edit", "engine": "klein", "input": f"@junc-{n}",
                 "mask": f"@paste-{n}/hand_l", "crop_context": 0.3, "feather": 3, "keep_backdrop": 14, "match_edge": 12, "seed": s,
                 "prompt": t["hand"][kind]},
                {"id": f"handr-{n}", "kind": "edit", "engine": "klein", "input": f"@handl-{n}",
                 "mask": f"@paste-{n}/hand_r", "crop_context": 0.3, "feather": 3, "keep_backdrop": 14, "match_edge": 12, "seed": s,
                 "prompt": t["hand"][kind]},
                {"id": f"clean-{n}", "kind": "edit", "input": f"@handr-{n}", "seed": s,
                 "cleanup": {"flatten": 4, "islands": 40, "halo": 2, "mask": f"@paste-{n}/zone"}},
            ]
            final[n] = f"clean-{n}"
        source = base
    elif kind == "hands":
        src = _abs(image)
        side = 0.153 * pose["figure_height"]
        # Flatten to the source's backdrop, not to whatever the redraw left at its border.
        backdrop = "#%02x%02x%02x" % tuple(int(v) for v in pose_edits.border_colour(_rgb(src)))
        for s_, (c, _) in hand_centres(pose).items():
            box = [int(round(c[0] - side / 2)), int(round(c[1] - side / 2))]
            box += [box[0] + int(round(side)), box[1] + int(round(side))]
            steps.append({"id": f"crop{s_}", "kind": "edit", "input": src,
                          "canvas": {"box": box, "size": [closeup, closeup]}})
            for s in seeds:
                n = f"{s_}-s{s}"
                steps += [
                    {"id": f"restore{n}", "kind": "edit", "engine": "qwenedit", "input": f"@crop{s_}",
                     "width": closeup, "height": closeup, "seed": s, "prompt": t["closeup_hand"]},
                    {"id": f"clean{n}", "kind": "edit", "input": f"@restore{n}", "seed": s,
                     "cleanup": {"flatten": 6, "islands": 60, "backdrop": backdrop}},
                ]
                final[n] = f"clean{n}"
        source = src
    elif kind == "expressions":
        rgb = _rgb(front)
        import numpy as np
        dev = np.abs(rgb.astype(int) - pose_edits.border_colour(rgb)).max(2) > 12
        rows = np.flatnonzero(dev.sum(1) > 2)
        top = int(rows[0])
        cx = float(pose["detected"]["nose"][0] + pose["box"][0]) if pose else rgb.shape[1] / 2
        chin = pose.get("chin_y") if pose else None
        head = (chin - top) if chin else 0.16 * pose_edits.figure_height(rgb)
        side = int(round(1.6 * head))
        # Head and shoulders only: the frame ends just below the shoulder line (no chest) and pads above.
        neck = (pose["detected"]["r_shoulder"][1] + pose["detected"]["l_shoulder"][1]) / 2 if pose else top + 1.9 * head
        bottom = min(top + 1.04 * side, neck + 0.1 * head)
        box = [int(round(cx - side / 2)), int(round(bottom - side))]
        box += [box[0] + side, box[1] + side]
        steps.append({"id": "head", "kind": "edit", "input": _abs(front),
                      "canvas": {"box": box, "size": [closeup, closeup]}})
        for s in seeds:
            n = f"s{s}"
            steps.append({"id": f"neutral-{n}", "kind": "edit", "engine": "qwenedit", "input": "@head",
                          "width": closeup, "height": closeup, "seed": s, "prompt": t["head_restore"]})
            final[f"neutral-{n}"] = f"neutral-{n}"
            for name, words in t["expressions"].items():
                steps.append({"id": f"{name}-{n}", "kind": "edit", "engine": "qwenedit", "input": f"@neutral-{n}",
                              "width": closeup, "height": closeup, "seed": s,
                              "prompt": t["expression"].format(words=words)})
                final[f"{name}-{n}"] = f"{name}-{n}"
        source = "@head"
    else:
        raise SystemExit(f"unknown chain {kind}")
    return {"seed": seeds[0], "steps": steps}, {"chain": kind, "final": final, "source": source}


def gate(refset, pose, source, cands, out, vlm=True, device="cuda", hair_hue=None, blocking=()):
    """Refset gate with the requested skeleton, then pose agreement and the hand outline score."""
    import shutil

    import numpy as np
    from PIL import Image

    import poseagree as PA

    out = Path(out)
    (out / "cands").mkdir(parents=True, exist_ok=True)
    doc = json.loads(Path(refset).read_text())
    e = dict(next(x for x in doc["images"] if x["name"] == "body_front"))
    base = Path(refset).resolve().parent
    for ref in e.get("references", []):
        p = Path(ref.get("path", ""))
        if p.is_absolute() or not p.parts:
            continue
        for up in [base, *base.parents]:
            if (up / p).exists():
                ref["path"] = str(up / p)
                break
    w, h = pose["width"], pose["height"]
    e.update(keypoints={**e.get("keypoints", {}), "body": [[x * w, y * h] for x, y, _ in pose["keypoints"]]},
             pose={"skeleton": pose["pose"]}, method="pose_front", camera={**e["camera"], "size": [w, h]})
    for k in ("arms_leftover", "local_fix", "sha256", "placement", "mask", "control", "arms_at_sides"):
        e.pop(k, None)
    rows = []
    for i, c in enumerate(cands):
        dst = out / "cands" / f"c{i:02d}.png"
        shutil.copyfile(c, dst)
        rows.append({"file": f"cands/c{i:02d}.png", "source_file": _abs(c), "candidate": i})
    e["candidates"] = rows
    e["file"] = rows[0]["file"]
    doc["images"] = [e]
    (out / "refset.json").write_text(json.dumps(doc, indent=1))
    import gate as gatemod
    if vlm:
        import build
        build.PRIORITY[:] = ["--priority", "1"]
        res = build.gate_run(out / "refset.json", Path(source), None, device)
    else:
        g = gatemod.Gate(device="cpu", vlm=False)
        try:
            res = g.evaluate(out / "refset.json", Path(source), None)
        finally:
            g.close()
        (out / "gate.json").write_text(json.dumps(res, indent=1))
    acc_doc = json.loads((ROOT / "workflows/artpipe/refset/acceptance.json").read_text())
    acc = acc_doc.get("pose_agreement", {})
    limits = acc.get("max", {})
    hand_limits = acc_doc.get("checks", {}).get("hand_anatomy")
    import hand_check
    src = PA._rgb(source)
    hands = hand_masks(pose)
    summary = []
    for row, c in zip(res["results"]["body_front"], rows):
        cand = PA._rgb(out / c["file"])
        m = PA.measure(src, cand, {"hair_hue": hair_hue}, debug=out / "cands" / f"dbg{row['candidate']:02d}.png")
        outline = {s: PA.hand_outline(cand, hm, ignore_hue=hair_hue) for s, hm in hands.items()}
        m["hand_outline"] = max([v for v in outline.values() if v is not None], default=None)
        v = PA.verdict(m, limits, blocking)
        hc = hand_check.measure_pose_hands(cand, pose, limits=hand_limits)
        summary.append({"candidate": row["candidate"], "source_file": c["source_file"], "gate_failed": row["failed"],
                        "agree": {k: m[k] for k in ("outside_change", "behind_change", "islands")},
                        "hand_outline": outline, "agree_failed": v["failed"],
                        "agree_advisory": v["advisory_fails"],
                        "hands": {s: {"ok": h["ok"], "rank_score": h["rank_score"], "failed": h["failed"]}
                                  for s, h in hc["hands"].items()},
                        "hands_failed": hc["failed"],
                        "pass": not row["failed"] and v["ok"] and hc["ok"]})
    (out / "gate_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def hand_masks(pose: dict) -> dict:
    import numpy as np
    from PIL import Image, ImageDraw
    out = {}
    r = 0.075 * pose["figure_height"]
    for s, (c, _) in hand_centres(pose).items():
        m = Image.new("L", (pose["width"], pose["height"]), 0)
        ImageDraw.Draw(m).ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=255)
        out[s] = np.asarray(m) > 0
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("skeleton")
    a.add_argument("front")
    a.add_argument("--pose", choices=("apose", "tpose"), default="apose")
    a.add_argument("--angle", type=float)
    a.add_argument("--forearm", type=float, help="forearm length as a fraction of the figure height")
    a.add_argument("--out", required=True)
    c = sub.add_parser("chain")
    c.add_argument("kind", choices=("apose", "tpose", "hands", "expressions"))
    c.add_argument("--front")
    c.add_argument("--image")
    c.add_argument("--pose")
    c.add_argument("--seeds", type=int, nargs="+", required=True)
    c.add_argument("--detail", default="")
    c.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--refset", required=True)
    g.add_argument("--pose", required=True)
    g.add_argument("--source", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--no-vlm", action="store_true")
    g.add_argument("--blocking", action="append", default=[], metavar="MEASURE,...|all",
                   help="advisory pose-agreement measures that also fail a candidate (hand_outline, or all)")
    g.add_argument("--hair-hue", nargs=2, type=float, metavar=("LO", "HI"),
                   help="the character's hair hue band in degrees (islands and outline need it)")
    g.add_argument("cands", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "skeleton":
        doc = skeleton(a.front, a.pose, a.angle, forearm=a.forearm)
        doc["front"] = _abs(a.front)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        print(json.dumps({k: doc[k] for k in ("pose", "width", "height", "box", "lengths_px")}))
    elif a.cmd == "chain":
        pose = json.loads(Path(a.pose).read_text()) if a.pose else None
        job, info = chain(a.kind, a.seeds, front=a.front, pose=pose, image=a.image, detail=a.detail)
        Path(a.out).write_text(json.dumps(job, indent=1) + "\n")
        Path(a.out).with_suffix(".posekit.json").write_text(json.dumps(info, indent=1) + "\n")
        print(json.dumps({"steps": len(job["steps"]), **info}))
    else:
        rows = gate(a.refset, json.loads(Path(a.pose).read_text()), a.source, a.cands, a.out, vlm=not a.no_vlm,
                    hair_hue=tuple(a.hair_hue) if a.hair_hue else None, blocking=a.blocking)
        for r in rows:
            print(json.dumps(r))


if __name__ == "__main__":
    main()
