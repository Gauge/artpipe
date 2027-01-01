"""Extra finders for body parts, behind the same row form as `part_split`: a second opinion on what SAM 3 found.

- `split_many` takes the same jobs as `part_split.split_many`. For jobs with `body: "person"` it also runs two people
  models: the See-through body parser (whole arms, whole legs, shoes, hair, neck, headwear; drawn and real people) and
  Sapiens2 (hands and shoes with their own left and right; people of real proportions). Every row then carries
  `signs`: the finders that saw the same part there. A part only a people model saw is added when the pose agrees.
- `hand_points` finds finger joints with a second hand model and says whether both hand models agree.

The extra models are optional. Without one, the rest still runs, and `report["finders"]` names what is missing.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ENGINES = ("body_parser", "sapiens")
WEIGHTS = {"body_parser": "see-through/bodyparser-19-fp16.safetensors", "sapiens": "sapiens2/seg-0.4b/model.safetensors"}
HAND_MODEL = ("rtmpose-m_hand5.onnx", "keypoints-hand5")
HELPERS = {"body_parser": "the body parser", "sapiens": "Sapiens2", "pose": "the pose model"}
VRAM_MIB = {"body_parser": 3000, "sapiens": 1800}       # measured peaks 2369 and 1174 MiB
PARSER = ("hair", "headwear", "face", "eyes", "eyewear", "ears", "earwear", "nose", "mouth", "neck", "neckwear", "topwear",
          "handwear", "bottomwear", "legwear", "footwear", "tail", "wings", "objects")
SAPIENS = ("background apparel eyeglass face_neck hair foot_l hand_l forearm_l lower_leg_l shoe_l sock_l upper_arm_l upper_leg_l "
           "lower_clothing foot_r hand_r forearm_r lower_leg_r shoe_r sock_r upper_arm_r upper_leg_r torso upper_clothing "
           "lower_lip upper_lip lower_teeth upper_teeth tongue").split()
# Part name -> classes that make it up. The parser calls a whole arm with its sleeve and hand "handwear".
READS = {"body_parser": {"arm": ("handwear",), "leg": ("legwear", "footwear"), "foot": ("footwear",), "hair": ("hair",),
                         "neck": ("neck",), "hat": ("headwear",)},
         "sapiens": {"hand": ("hand",), "foot": ("foot", "shoe", "sock"), "hair": ("hair",)}}
# Joints from the body outwards. An added part must hold a sure one of its own side.
BONES = {"arm": ("shoulder", "elbow", "wrist"), "leg": ("hip", "knee", "ankle"), "hand": ("wrist", "hand_wrist"), "foot": ("ankle", "big_toe", "heel")}
HOLDS = {"arm": ("elbow", "wrist"), "leg": ("knee", "ankle"), "hand": ("wrist", "hand_wrist"), "foot": ("ankle", "big_toe", "heel")}
MARGIN = 0.05        # crop around the figure, share of its longer side
PAIR = 2             # arms, legs, hands or feet of one person; no third one is added
SAME = 0.5           # overlap (intersection over union) at which two finders mean the same part
COVERED = 0.5        # a find with this share under rows of its name is no new part
POINT = 0.4          # pose confidence that supports an added part
HAND_AGREE = 0.12    # median distance between the two hand models, share of the hand's size: 107 of 108 fingers right
HAND_SURE = 0.4      # mean score at which the second hand model is right alone (107 of 109 fingers, box from the hand's mask)


def find_weights(engine):
    """Weight file of an extra finder."""
    import refpose
    folder, _, name = WEIGHTS[engine].rpartition("/")
    return refpose.find(name, folder)


def find_code():
    """The See-through package's `common` folder (network code of the body parser)."""
    import segment
    for root in segment._package_roots():
        if (root / "see-through/common/modules/semanticsam.py").is_file():
            return root / "see-through/common"
    raise FileNotFoundError("packages/see-through not found; docs/artpipe/LICENSES.md names its source")


LEFT = "SAM 3 answers alone there, and an arm, leg, hand or foot it misses stays in the body"
MANUAL_INSTALL = {
    "body_parser": ("body parser: copy common/modules, common/utils and LICENSE from "
                    "https://github.com/shitagaki-lab/see-through into packages/see-through and place converted "
                    "weights at models/see-through/bodyparser-19-fp16.safetensors (from "
                    "https://huggingface.co/icefog72/l2d_sam_iter2_gguf)"),
    "sapiens": ("Sapiens2: download https://huggingface.co/facebook/sapiens2-seg-0.4b into "
                "models/sapiens2/seg-0.4b"),
}
SOURCE = ("these optional helpers are installed by hand (not by ./art install); "
          "see docs/artpipe/LICENSES.md (Part finders) for exact hashes and folders")


def _install_help(names):
    parts = [MANUAL_INSTALL[n] for n in names if n in MANUAL_INSTALL]
    if parts:
        return ("installed by hand (not by ./art install) — " + "; ".join(parts)
                + "; see docs/artpipe/LICENSES.md (Part finders) for exact hashes and folders")
    return SOURCE


def plan_note(step):
    """The warning for the plan when a second opinion on people is not installed, or None. It only adds parts and certainty."""
    import ways

    _, missing = available()
    return ways.left_out({"kind": "partsplit", **step}, " and ".join(HELPERS[n] for n in missing), LEFT, _install_help(missing)) if missing else None


def note(missing):
    """The warning for the result, from {helper: why it did not run}; one that failed is among them."""
    if not missing:
        return None
    return ("People are split without " + " and without ".join(f"{HELPERS[n]} ({why})" for n, why in missing.items())
            + f". {LEFT}. {_install_help(missing)}.")


def available(engines=ENGINES):
    """({engine: weight file}, {engine: what is missing})."""
    have, missing = {}, {}
    for engine in engines:
        if engine not in ENGINES:
            raise ValueError(f"part finders are {ENGINES}, not {engine!r}")
        try:
            have[engine] = str(find_weights(engine))
            if engine == "body_parser":
                find_code()
        except FileNotFoundError as exc:
            have.pop(engine, None)
            missing[engine] = str(exc)
    return have, missing


# -- people models --------------------------------------------------------------------------------------------------------

def people(pictures, engines=ENGINES, *, priority=1, worker=None):
    """What the people models see, before any judging: ([{engine: {part: {side: bool mask}}}], {engine: why it did not run}).

    pictures: [(rgb, figure mask)]. side is "l", "r" (the subject's own) or "" where the model does not tell sides.
    worker: stand-in for `_worker` (tests)."""
    import numpy as np
    have, missing = available(engines) if worker is None else ({e: "" for e in engines}, {})
    seen = [{} for _ in pictures]
    if not have or not pictures:
        return seen, missing
    boxes = [_figure_box(mask) for _, mask in pictures]
    crops = [rgb[y0:y1, x0:x1] for (rgb, _), (x0, y0, x1, y1) in zip(pictures, boxes)]
    for engine, weights in have.items():
        try:
            answers = (worker or _worker)(engine, crops, weights, priority)
        except (RuntimeError, TimeoutError, OSError) as exc:       # an extra opinion never stops the split
            missing[engine] = str(exc)[:300]
            continue
        for one, (x0, y0, x1, y1), (rgb, mask), classes in zip(seen, boxes, pictures, answers):
            one[engine] = {}
            for part, words in READS[engine].items():
                for side in ("l", "r", ""):
                    got = [classes[n] for n in (f"{w}_{side}" if side else w for w in words) if n in classes]
                    if got:
                        full = np.zeros(mask.shape, bool)
                        full[y0:y1, x0:x1] = np.any(got, axis=0)
                        one[engine].setdefault(part, {})[side] = full & (mask > 0.5)
    return seen, missing


def _figure_box(mask):
    import numpy as np
    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        raise ValueError("the figure's mask is empty")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    g = int(MARGIN * max(x1 - x0, y1 - y0))
    return max(0, x0 - g), max(0, y0 - g), min(mask.shape[1], x1 + g), min(mask.shape[0], y1 + g)


def _worker(engine, crops, weights, priority):
    """Run one model in an isolated process: [{class: bool mask}] per crop."""
    import gpu_cards
    import numpy as np
    import segment
    import worker_run

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savez(tmp / "in.npz", **{str(i): c for i, c in enumerate(crops)})
        spec = {"engine": engine, "weights": weights, "priority": priority, "code": str(find_code()) if engine == "body_parser" else None}
        (tmp / "job.json").write_text(json.dumps(spec))
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).resolve()), "--worker", str(tmp)],
                       gpu_cards.small_card_env(segment._worker_env()), f"part_find {engine}", quiet_errors=True)
        out = [{} for _ in crops]
        with np.load(tmp / "out.npz") as z:
            for key in z.files:
                i, name = key.split(":", 1)
                out[int(i)][name] = z[key]
    return out


def _work(folder):
    """Worker side: one engine over all crops, under one GPU lease; on the CPU where there is no GPU."""
    from contextlib import nullcontext
    import numpy as np
    import torch
    import segment
    from broker_runner import gpu
    from host_info import worker_card

    spec = json.loads((folder / "job.json").read_text())
    engine, need = spec["engine"], VRAM_MIB[spec["engine"]]
    with np.load(folder / "in.npz") as z:
        crops = [z[str(i)] for i in range(len(z.files))]
    cuda = worker_card(torch) == "cuda"
    lease = gpu({"model": engine, "transient": True, "any_server": True, "task": f"part_find:{engine}",
                 "resources": {"vram_mib": need, "source": "measured", "hard_limit": True}},
                spec["priority"], None, warm_weights=(spec["weights"],)) if cuda else nullcontext()
    out = {}
    with lease, torch.inference_mode():
        if cuda:
            segment.make_gpu_room(need)
        run = {"body_parser": _load_parser, "sapiens": _load_sapiens}[engine](spec, "cuda" if cuda else "cpu", torch)
        for i, crop in enumerate(crops):
            out.update({f"{i}:{name}": mask for name, mask in run(crop).items() if mask.any()})
        if cuda:
            from step_measure import peak, process_peak
            peak(process_peak(torch))
            run = None
            segment.close_card()            # before the lease ends; the masks are in main memory
    np.savez_compressed(folder / "out.npz", **out)


def _load_parser(spec, device, torch):
    import types
    from safetensors.torch import load_file
    sys.modules.setdefault("accelerate", types.ModuleType("accelerate"))      # imported by a training helper only
    sys.path.insert(0, spec["code"])
    from modules.semanticsam import SemanticSam
    with torch.device("meta"):
        model = SemanticSam(class_num=len(PARSER))
    model.load_state_dict(load_file(spec["weights"]), strict=True, assign=True)
    model = model.to(device, torch.float16 if device == "cuda" else torch.float32).eval()

    def run(crop):
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            maps = model.inference(crop)[0]
        return dict(zip(PARSER, (maps > 0).cpu().numpy()))
    return run


def _load_sapiens(spec, device, torch):
    from PIL import Image
    from transformers import AutoImageProcessor, Sapiens2ForSemanticSegmentation
    folder, dtype = str(Path(spec["weights"]).parent), torch.bfloat16 if device == "cuda" else torch.float32
    prepare = AutoImageProcessor.from_pretrained(folder, local_files_only=True)
    model = Sapiens2ForSemanticSegmentation.from_pretrained(folder, local_files_only=True, use_safetensors=True, dtype=dtype).to(device).eval()

    def run(crop):
        x = prepare(images=Image.fromarray(crop), return_tensors="pt")["pixel_values"].to(device, dtype)
        out = model(pixel_values=x)
        out.logits = out.logits.float()
        label = prepare.post_process_semantic_segmentation(out, target_sizes=[crop.shape[:2]])[0]
        label = (label["segmentation"] if isinstance(label, dict) else label).cpu().numpy()
        return {name: label == i for i, name in enumerate(SAPIENS) if i}
    return run


# -- judging --------------------------------------------------------------------------------------------------------------

def by_side(mask, part, points):
    """Split a mask that holds both arms or both legs: each pixel goes to the nearer limb of the pose. {side: mask}"""
    import numpy as np
    from scipy import ndimage

    lines = {}
    for s in "lr":
        line = [points[f"{s}_{j}"][:2] for j in BONES[part] if f"{s}_{j}" in points and points[f"{s}_{j}"][2] >= POINT]
        if len(line) >= 2 or (line and part in ("hand", "foot")):
            lines[s] = line
    if len(lines) < 2:
        return {}
    ys, xs = np.nonzero(mask)
    at = np.stack([xs, ys], 1).astype(np.float32)
    label, n = ndimage.label(mask, np.ones((3, 3)))
    near = np.stack([_to_line(at, lines[s]) for s in "lr"])
    side = near[1] < near[0]
    own = label[ys, xs]
    for k in range(1, n + 1):                 # a piece goes whole unless both limbs run through it
        here = own == k
        share = side[here].mean()
        if min(share, 1 - share) < 0.2:
            side[here] = share > 0.5
    out = {}
    for s, pick in (("l", ~side), ("r", side)):
        m = np.zeros(mask.shape, bool)
        m[ys[pick], xs[pick]] = True
        if m.any():
            out[s] = m
    return out


def _to_line(at, line):
    import numpy as np
    line = np.asarray(line, np.float32)
    best = np.linalg.norm(at - line[0], axis=1)
    for a, b in zip(line, line[1:]):
        t = np.clip(((at - a) @ (b - a)) / max(1e-6, float((b - a) @ (b - a))), 0, 1)
        best = np.minimum(best, np.linalg.norm(at - (a + t[:, None] * (b - a)), axis=1))
    return best


def _posed(mask, part, side, points):
    """True when a sure joint of this part and side lies on the mask."""
    from scipy import ndimage
    h, w = mask.shape
    near = ndimage.binary_dilation(mask, iterations=max(2, round(0.01 * max(h, w))))
    spots = [points[k] for k in (f"{side}_{j}" for j in HOLDS.get(part, ())) if k in points and points[k][2] >= POINT]
    return any(0 <= x < w and 0 <= y < h and near[int(y), int(x)] for x, y, _ in spots)


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def second_signs(rows, parent, asked, seen, points):
    """Compare one element's rows with what the people models saw. Returns the rows to add.

    Each row gets `signs` (finders that agree) and `side` where a finder that tells sides, or the pose, gives it."""
    import part_split

    for r in rows:
        r.setdefault("signs", ["sam3"])
    added = []
    for engine, parts in seen.items():
        for part, sides in parts.items():
            if part not in asked:
                continue
            finds = {s: m for s, m in sides.items() if s}
            if "" in sides:
                finds = by_side(sides[""], part, points) if part in BONES else {"": sides[""]}
                finds = finds or {"": sides[""]}
            for side, mask in finds.items():
                same = [r for r in rows + added if r["key"] == f"p.{part}"]
                hit = [r for r in same if _iou(r["mask"] > 0.5, mask) >= SAME]
                if not side and not hit and len(same) > 1 and _iou(_union(same), mask) >= SAME:
                    hit = same                                          # one mask for both arms, a row for each
                for r in hit:
                    if engine not in r["signs"]:
                        r["signs"].append(engine)
                    if side and not r["side"]:
                        r["side"] = side
                if hit or not side or len(same) >= PAIR or not _posed(mask, part, side, points):
                    continue
                if same and (mask & _union(same)).sum() > COVERED * mask.sum():
                    continue
                new, _ = part_split.rows_from_mask(mask.astype("float32"), parent, part, score=POINT)
                if new:
                    best = max(new, key=lambda r: r["area"])
                    best.update(name=f"{parent['name']}_{part}_{side}", side=side, instance=None, source=engine, signs=[engine, "pose"])
                    added.append(best)
    return added


def _union(rows):
    import numpy as np
    return np.any([r["mask"] > 0.5 for r in rows], axis=0)


def split_many(jobs, *, out_root, engines=ENGINES, engine="sam3", priority=1, predictor=None, pose=None, worker=None, **options):
    """`part_split.split_many` with a second opinion on people. Same jobs and answers, and:

    - a job may carry `body`; the people models run on elements of `body: "person"` jobs only. `engines=()` turns them off;
    - rows carry `signs`, for example ["sam3", "body_parser"], and `side` ("l", "r") where it is known;
    - rows only a people model found have it as `source`, and "pose" as their second sign;
    - `report["finders"]`: {"used": [...], "missing": {engine or "pose": why}, "added": [row names]}."""
    import numpy as np
    from PIL import Image
    import part_split

    results = part_split.split_many(jobs, out_root=out_root, engine=engine, priority=priority, predictor=predictor, **options)
    work = []
    for job, (rows, report) in zip(jobs, results):
        report["finders"] = {"used": [engine], "missing": {}, "added": []}
        for r in rows:
            r["signs"] = [engine]
        asked = set(part_split.part_specs(job["parts"]))
        if engines and job.get("body") == "person" and asked & {p for e in engines for p in READS[e]}:
            with Image.open(job["image"]) as im:
                rgba = np.asarray(im.convert("RGBA"))
            work += [(rgba, parent, asked, rows, report) for parent in part_split._chosen(job["elements"], job.get("element"))]
    if not work:
        return results
    flat = [_flat(w[0]) for w in work]
    seen, missing = people([(rgb, w[1]["mask"]) for rgb, w in zip(flat, work)], engines, priority=priority, worker=worker)
    for (rgba, parent, asked, rows, report), found in zip(work, seen):
        report["finders"]["missing"] = {**missing, **report["finders"]["missing"]}
        report["finders"]["used"] = [engine, *found]
        if not found:
            continue
        points = {}
        try:
            points = (pose or poses)(rgba, parent["mask"] > 0.5)
        except (ImportError, OSError, RuntimeError) as exc:         # no pose: nothing is added and no side comes from it
            report["finders"]["missing"] = {**report["finders"]["missing"], "pose": str(exc)[:300]}
        own = [r for r in rows if r["parent"] == parent["name"]]
        new = second_signs(own, parent, asked, found, points)
        rows += new
        report["finders"]["added"] += [r["name"] for r in new]
        got = {r["key"][2:] for r in new}
        report["missing"] = [m for m in report["missing"] if m["parent"] != parent["name"] or m["part"] not in got]
    return results


def _flat(rgba):
    import numpy as np
    a = rgba[..., 3:].astype(np.float32) / 255
    return np.ascontiguousarray(np.rint(rgba[..., :3] * a + 230 * (1 - a)).astype(np.uint8))


def poses(rgba, mask):
    """{point: (x, y, confidence)} of a person from the keypoints block (CPU)."""
    import keypoints
    doc = keypoints.detect(rgba, subject="person", box=keypoints._box_of(mask), min_confidence=0.05)
    return {k: (v["x"], v["y"], v["confidence"]) for s in doc["subjects"][:1] for k, v in s["points"].items()}


# -- fingers --------------------------------------------------------------------------------------------------------------

def hand_points(rgb, hand, side, points=None, *, session=None):
    """Finger joints of one hand from the second hand model (CPU). Returns ({point: (x, y, confidence)}, facts).

    hand: the hand's mask, or a box. side: "l" or "r", for the names (`l_index_3`; joint 4 is the tip). points: what
    `keypoints` gave; they are the other sign. facts: {"sure", "why", "score", "apart"?}: `sure` when both hand models put
    the joints in the same place, or the second one is certain by itself. Joints that are not sure should cut nothing."""
    import numpy as np
    import keypoints
    import refpose

    names = [f"{side}_hand_wrist"] + [f"{side}_{f}_{j}" for f in keypoints.FINGERS for j in (1, 2, 3, 4)]
    if session is None:
        try:
            session = hand_model()
        except FileNotFoundError as exc:
            return {}, {"sure": False, "why": f"no second hand model: {exc}", "score": 0.0}
    hand = np.asarray(hand)
    box = np.asarray(hand if hand.ndim == 1 else keypoints._box_of(hand > 0.5), np.float32)
    w, size = rgb.shape[1], float(max(box[2] - box[0], box[3] - box[1]))
    at, score = refpose.decode_points(session, rgb, box, (256, 256))
    back, again = refpose.decode_points(session, np.ascontiguousarray(rgb[:, ::-1]), np.array([w - box[2], box[1], w - box[0], box[3]], np.float32), (256, 256))
    back[:, 0] = w - back[:, 0]
    at, score = (at + back) / 2, np.clip((score + again) / 2, 0, 1)
    facts = {"sure": False, "why": "the second hand model is unsure and nothing confirms it", "score": round(float(score.mean()), 2)}
    if points and all(n in points for n in names):
        other = np.array([points[n][:2] for n in names])
        apart = float(np.median(np.linalg.norm(at - other, axis=1))) / size
        facts.update(apart=round(apart, 3))
        if apart <= HAND_AGREE:
            facts.update(sure=True, why="both hand models agree")
        else:
            facts.update(why="the two hand models disagree")
    if not facts["sure"] and facts["score"] >= HAND_SURE:
        facts.update(sure=True, why="the second hand model is certain")
    return {n: (float(p[0]), float(p[1]), float(s)) for n, p, s in zip(names, at, score)}, facts


def hand_model(threads=4):
    from startup_env import load_onnxruntime
    ort = load_onnxruntime()
    import refpose
    path = refpose.find(*HAND_MODEL)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from startup_env import disable_reporting
    disable_reporting()

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, type=Path)
    _work(ap.parse_args().worker)
