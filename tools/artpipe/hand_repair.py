"""Generic masked hand repair loop across seeds with target hand pose control.

Crops around the hand mask, renders an OpenPose-format target 21-point hand pose guide
for Klein (`edit` reference latent), SDXL (`repair` ControlNet Union pose), or Z-Image
(`repair` Fun ControlNet Union), pastes each candidate back through `element_crop`
(`keep_backdrop`, `match_edge`, `ramp`/`feather`, zero pixels changed outside the mask),
scores the final pixels with `hand_check.measure`, and stops at the first passing seed.

Top-level imports stay strictly within the Python standard library.
"""

import json
import math
import shutil
from pathlib import Path

HAND_SHAPES = ("open", "relaxed", "fist", "spread")
PALM_MODES = ("down", "forward", "back")
ALLOWED_KEYS = frozenset({
    "tries",
    "seeds",
    "keypoints",
    "side",
    "shape",
    "palms",
    "control_strength",
    "skip_if_ok",
    "cleanup",
    "limits",
})

DEFAULTS = {
    "tries": 4,
    "side": "l",
    "shape": "open",
    "palms": "back",
    "control_strength": 1.0,
    "skip_if_ok": False,
    "crop_context": 0.35,
    "keep_backdrop": 16,
    "match_edge": 12,
    "ramp": 10,
}

DEFAULT_CLEANUP = {"flatten": 6, "islands": 80}


def wanted(job):
    return "hand_repair" in job and job["hand_repair"] is not False


def options(job):
    raw = job.get("hand_repair")
    if raw is True or raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("hand_repair must be a boolean or an options object")
    out = dict(DEFAULTS)
    out.update(raw)
    return out


def _is_num(x):
    return type(x) in (int, float) and not isinstance(x, bool) and math.isfinite(x)


def _validate_keypoints(kp):
    if isinstance(kp, dict):
        if "pixels" in kp and isinstance(kp["pixels"], dict):
            px = kp["pixels"]
            if not any(f"{s}_wri" in px or f"{s}_wrist" in px for s in ("l", "r")):
                raise ValueError("hand_repair keypoints.pixels needs wrist and elbow coordinates")
            return
        if "wrist" in kp and "elbow" in kp:
            for key in ("wrist", "elbow"):
                pt = kp[key]
                if not isinstance(pt, list) or len(pt) < 2 or not all(_is_num(v) for v in pt[:2]):
                    raise ValueError(f"hand_repair keypoints.{key} needs [x, y]")
            if "hand_length" in kp and (not _is_num(kp["hand_length"]) or kp["hand_length"] <= 0):
                raise ValueError("hand_repair keypoints.hand_length must be positive")
            return
        raise ValueError("hand_repair keypoints object needs {elbow, wrist} or posekit {pixels}")
    if isinstance(kp, list) and len(kp) == 21:
        if any(not isinstance(p, list) or len(p) < 2 or not all(_is_num(v) for v in p[:2]) for p in kp):
            raise ValueError("21-point hand keypoints need [x, y] pairs")
        return
    if isinstance(kp, list) and len(kp) == 18:
        if any(not isinstance(p, list) or len(p) < 2 or not all(_is_num(v) for v in p[:2]) for p in kp):
            raise ValueError("18-point body keypoints need [x, y, confidence] entries")
        return
    raise ValueError("hand_repair keypoints must be 21 hand [x,y] points, 18 body points, or {elbow, wrist}")


def validate(job):
    import model_profiles as profiles
    import pose_edits

    raw = job["hand_repair"]
    if isinstance(raw, bool):
        if not raw:
            return
        raw = {}
    elif not isinstance(raw, dict):
        raise ValueError("hand_repair must be a boolean or an options object")

    unknown = set(raw) - ALLOWED_KEYS
    if unknown:
        raise ValueError(f"unknown hand_repair options {sorted(unknown)}")
    has_sel = bool(job.get("mask")) or (job.get("kind") == "repaint" and bool(job.get("box") or job.get("element")))
    if not has_sel:
        raise ValueError("hand_repair needs a mask")
    if job.get("batch_size", 1) != 1 or "tile_size" in job:
        raise ValueError("hand_repair takes batch_size 1 and no tile_size")
    if job.get("regions") or job.get("pose") or job.get("keypoints") or "size" in job:
        raise ValueError("hand_repair crops around mask and takes no top-level size, regions, pose or keypoints")
    if job["kind"] == "edit" and pose_edits.which(job):
        raise ValueError("hand_repair cannot combine with CPU pose_edits on the same step")
    if (job["kind"] in profiles.REPAIR and profiles.repair_mode(job) == "outpaint") or (job["kind"] == "repaint" and job.get("pad")):
        raise ValueError("hand_repair supports edit, inpaint, img2img or masked repaint, not outpaint")

    opts = options(job)
    tries = opts["tries"]
    if type(tries) is not int or isinstance(tries, bool) or not 1 <= tries <= 16:
        raise ValueError("hand_repair tries must be an integer from 1 to 16")
    if "seeds" in raw:
        seeds = raw["seeds"]
        if (not isinstance(seeds, list) or not seeds or len(seeds) > 16
                or any(type(s) is not int or isinstance(s, bool) or not 0 <= s < 2**63 for s in seeds)):
            raise ValueError("hand_repair seeds must be 1 to 16 nonnegative integers")
    if opts["side"] not in ("l", "r"):
        raise ValueError("hand_repair side must be 'l' or 'r'")
    if opts["shape"] not in HAND_SHAPES:
        raise ValueError(f"hand_repair shape must be one of {HAND_SHAPES}")
    if opts["palms"] not in PALM_MODES:
        raise ValueError(f"hand_repair palms must be one of {PALM_MODES}")
    cs = opts["control_strength"]
    if not _is_num(cs) or not 0.0 <= float(cs) <= 2.0:
        raise ValueError("hand_repair control_strength must be in 0..2")
    if type(opts["skip_if_ok"]) is not bool:
        raise ValueError("hand_repair skip_if_ok must be boolean")
    if "keypoints" in raw and raw["keypoints"] is not None:
        _validate_keypoints(raw["keypoints"])
    if "cleanup" in raw and raw["cleanup"] is not False:
        if raw["cleanup"] is not True:
            if not isinstance(raw["cleanup"], dict) or "mask" in raw["cleanup"]:
                raise ValueError("hand_repair cleanup takes flatten, islands, halo or backdrop")
            pose_edits.validate({"kind": "edit", "id": "cleanup", "seed": 1, "input": "x.png", "cleanup": raw["cleanup"]})
    if "limits" in raw and not isinstance(raw["limits"], dict):
        raise ValueError("hand_repair limits must be an object")

    engine = job.get("engine", profiles.default_engine(job))
    if float(cs) > 0 and engine == "anime":
        raise ValueError("anime has no pose control; use klein, sdxl or zimage, or set control_strength to 0")


def has_guide(job) -> bool:
    """True when `job` feeds a 21-point hand pose guide to the model."""
    import model_profiles as profiles

    opts = options(job)
    if float(opts["control_strength"]) <= 0:
        return False
    engine = job.get("engine") or profiles.default_engine(job)
    kind = job.get("kind")
    if kind == "repaint":
        return engine in ("sdxl", "zimage", "klein", "qwenedit")
    if kind == "edit":
        return engine in ("klein", "qwenedit")
    if kind in profiles.REPAIR:
        return engine in ("sdxl", "zimage")
    return False


def plan_note(job) -> str | None:
    """Warn when hand_repair will run without a hand pose guide on this engine."""
    if not wanted(job) or has_guide(job):
        return None
    import model_profiles as profiles

    eng = job.get("engine") or profiles.default_engine(job)
    return (f"hand_repair on {eng} runs without a hand pose guide (only seed retries and hand_check); "
            "use sdxl, zimage, klein or qwenedit for pose-guided hand repair.")


def warnings(dest: Path) -> list[str]:
    """Return hand_repair notes recorded in `dest/hand_repair.json`."""
    path = dest / "hand_repair.json"
    if not path.is_file():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    return [note for note in (doc.get("guide_note"), doc.get("note")) if note]


def preview_step(job):
    """Build a single-pass inner step for dest=None preflight and inventory checks."""
    import model_profiles as profiles
    import repaint

    opts = options(job)
    sub = {k: v for k, v in job.items() if k not in repaint.KEYS + ("hand_repair", "protect")}
    engine = sub.get("engine", profiles.default_engine(sub))
    if float(opts["control_strength"]) > 0 and "control" not in sub:
        if job["kind"] == "edit" and engine in ("klein", "qwenedit"):
            sub["references"] = [*sub.get("references", []), "hand_guide.png"]
        elif job["kind"] in profiles.REPAIR and engine in ("sdxl", "zimage"):
            sub["control"] = "control.png"
            sub.setdefault("control_type", "pose")
            sub.setdefault("control_strength", float(opts["control_strength"]))
    return sub


def _aligned_refrig_hand(side, wrist_xy, elbow_xy, hand_len_px, shape, palms):
    """Project a 21-point 3D hand from refrig and similarity-align it to (elbow_xy -> wrist_xy)."""
    import numpy as np
    import refrig

    world = refrig.solve({"arm_angle": 45, "palms": palms, "hands": shape})
    proj = refrig.project(world, yaw=0.0, size=(1000, 1000), figure_scale=0.86)
    pts = np.asarray(proj[f"{side}_hand"], dtype=float)
    w0 = pts[0]
    v_src = pts[9] - w0
    v_tip = pts[12] - w0
    src_len = max(1e-6, float(np.linalg.norm(v_tip)))
    d_arm = np.asarray(wrist_xy, dtype=float) - np.asarray(elbow_xy, dtype=float)
    dn = float(np.linalg.norm(d_arm))
    d_arm = d_arm / dn if dn > 1e-6 else np.array([0.0, 1.0], dtype=float)
    ang_src = math.atan2(float(v_src[1]), float(v_src[0]))
    ang_dst = math.atan2(float(d_arm[1]), float(d_arm[0]))
    da = ang_dst - ang_src
    ca, sa = math.cos(da), math.sin(da)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=float)
    scale = float(hand_len_px) / src_len
    aligned = (pts - w0) @ rot.T * scale + np.asarray(wrist_xy, dtype=float)
    return aligned.tolist()


def _infer_arm_from_mask(source_rgb, mask_l):
    """Estimate (elbow_xy, wrist_xy, hand_len_px) where the unmasked forearm crosses into mask_l."""
    import numpy as np
    from scipy import ndimage as ndi
    from checks import scale

    import hand_check

    m = np.asarray(mask_l) > 127
    ys_m, xs_m = np.nonzero(m)
    mask_c = np.array([float(xs_m.mean()), float(ys_m.mean())], dtype=float)
    x0, y0, x1, y1 = mask_l.getbbox()
    span = float(max(x1 - x0, y1 - y0))

    bg = hand_check.border_bg(source_rgb)
    dev = np.abs(source_rgb.astype(float) - bg).max(axis=2)
    fg = (hand_check.skin_mask(source_rgb) & (dev > 10))
    if int(fg.sum()) < scale.area(40, source_rgb.shape, floor=6):
        fg = dev > 14

    ring_r = scale.px(14, source_rgb.shape, floor=3)
    ring_out = (ndi.distance_transform_edt(~m) <= ring_r) & ~m & fg
    min_hand = float(scale.px(24, source_rgb.shape, floor=6))
    if int(ring_out.sum()) >= scale.area(12, source_rgb.shape, floor=3):
        yr, xr = np.nonzero(ring_out)
        wrist_xy = np.array([float(xr.mean()), float(yr.mean())], dtype=float)
        d = mask_c - wrist_xy
        dn = float(np.linalg.norm(d))
        d = d / dn if dn > 1e-6 else np.array([0.0, 1.0], dtype=float)
        # Measure forward reach of the mask from wrist_xy along d
        pts_m = np.column_stack([xs_m.astype(float), ys_m.astype(float)])
        proj = (pts_m - wrist_xy) @ d
        reach = float(np.percentile(proj, 97)) if len(proj) else span * 0.7
        hand_len = max(min_hand, min(span * 0.85, reach * 0.82))
    else:
        wrist_xy = np.array([mask_c[0], float(y0) + 0.15 * (y1 - y0)], dtype=float)
        d = np.array([0.0, 1.0], dtype=float)
        hand_len = max(min_hand, span * 0.68)

    elbow_xy = wrist_xy - d * (hand_len / 0.74)
    return elbow_xy.tolist(), wrist_xy.tolist(), hand_len


def target_hand_points(opts, source_rgb, mask_l):
    """Resolve target 21 hand points + (elbow_xy, wrist_xy) in full source canvas coordinates."""
    import numpy as np

    h, w = source_rgb.shape[:2]
    kp = opts.get("keypoints")
    side = opts["side"]
    shape = opts["shape"]
    palms = opts["palms"]

    if isinstance(kp, list) and len(kp) == 21:
        norm = all(0.0 <= float(v) <= 1.5 for p in kp for v in p[:2])
        pts = [[float(p[0]) * w, float(p[1]) * h] if norm else [float(p[0]), float(p[1])] for p in kp]
        w_xy = np.asarray(pts[0], dtype=float)
        v = np.asarray(pts[9], dtype=float) - w_xy
        e_xy = w_xy - (v * 2.2 if float(np.linalg.norm(v)) > 1e-6 else np.array([0.0, -40.0]))
        return pts, e_xy.tolist(), w_xy.tolist()

    elbow_xy = wrist_xy = hand_len = None
    if isinstance(kp, dict):
        if "pixels" in kp:
            px = kp["pixels"]
            ek = f"{side}_elb" if f"{side}_elb" in px else f"{side}_elbow"
            wk = f"{side}_wri" if f"{side}_wri" in px else f"{side}_wrist"
            elbow_xy = [float(px[ek][0]), float(px[ek][1])]
            wrist_xy = [float(px[wk][0]), float(px[wk][1])]
            fig_h = float(kp.get("figure_height") or 0.0)
            if fig_h > 0:
                hand_len = 0.105 * fig_h
        elif "wrist" in kp and "elbow" in kp:
            elbow_xy = [float(kp["elbow"][0]), float(kp["elbow"][1])]
            wrist_xy = [float(kp["wrist"][0]), float(kp["wrist"][1])]
            if kp.get("hand_length"):
                hand_len = float(kp["hand_length"])
    elif isinstance(kp, list) and len(kp) == 18:
        ei, wi = (6, 7) if side == "l" else (3, 4)
        e, wr = kp[ei], kp[wi]
        norm = all(0.0 <= float(v) <= 1.5 for p in (e, wr) for v in p[:2])
        elbow_xy = [float(e[0]) * w, float(e[1]) * h] if norm else [float(e[0]), float(e[1])]
        wrist_xy = [float(wr[0]) * w, float(wr[1]) * h] if norm else [float(wr[0]), float(wr[1])]
        valid_ys = [
            (float(p[1]) * h if norm else float(p[1]))
            for p in kp
            if len(p) < 3 or float(p[2]) > 0.1
        ]
        if len(valid_ys) >= 6 and (max(valid_ys) - min(valid_ys)) > 0.4 * h:
            fig_h = (max(valid_ys) - min(valid_ys)) / 0.88
            hand_len = 0.105 * fig_h

    if elbow_xy is None or wrist_xy is None:
        elbow_xy, wrist_xy, hand_len = _infer_arm_from_mask(source_rgb, mask_l)
    elif hand_len is None:
        forearm = math.hypot(wrist_xy[0] - elbow_xy[0], wrist_xy[1] - elbow_xy[1])
        x0, y0, x1, y1 = mask_l.getbbox()
        span = float(max(x1 - x0, y1 - y0))
        hand_len = forearm * 0.74 if forearm > 8.0 else max(24.0, span * 0.68)

    pts = _aligned_refrig_hand(side, wrist_xy, elbow_xy, hand_len, shape, palms)
    return pts, elbow_xy, wrist_xy


def render_guide(hand_pts, elbow_xy, wrist_xy, crop_box, side, out_size):
    """Render an OpenPose forearm + 21-point hand skeleton for `crop_box` at `out_size`."""
    import cv2
    from PIL import Image

    import refrig

    x0, y0, x1, y1 = crop_box
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    ow, oh = int(out_size[0]), int(out_size[1])
    sx, sy = ow / cw, oh / ch

    def to_out(pt):
        return [float((pt[0] - x0) * sx), float((pt[1] - y0) * sy)]

    h_pts = [to_out(p) for p in hand_pts]
    stroke = max(4, min(10, round(min(ow, oh) / 128)))
    canvas = refrig.draw({f"{side}_hand": h_pts, "size": [ow, oh]}, size=[ow, oh], hands=True, feet=False, width=stroke)
    ew, ww = to_out(elbow_xy), to_out(wrist_xy)
    cv2.line(canvas, (round(ew[0]), round(ew[1])), (round(ww[0]), round(ww[1])), (180, 180, 60), stroke + 2, cv2.LINE_AA)
    cv2.circle(canvas, (round(ww[0]), round(ww[1])), stroke + 2, (255, 255, 0), -1, cv2.LINE_AA)
    return Image.fromarray(canvas)


def _evaluation_crop(rgb, mask_l, opts, elbow_xy, wrist_xy):
    """Extract the hand square (or full close-up canvas) and forearm direction for hand_check."""
    import numpy as np
    from PIL import Image

    import hand_check

    h, w = rgb.shape[:2]
    d = np.asarray(wrist_xy, dtype=float) - np.asarray(elbow_xy, dtype=float)
    dn = float(np.linalg.norm(d))
    wrist_dir = (d / dn).tolist() if dn > 1e-6 else [0.0, 1.0]

    x0, y0, x1, y1 = mask_l.getbbox()
    mw, mh = x1 - x0, y1 - y0
    if (mw * mh) >= 0.35 * (w * h):
        # Dedicated hand close-up: score the entire close-up canvas so peripheral ghost slivers fail.
        return rgb, wrist_dir, [0, 0, w, h]

    kp = opts.get("keypoints")
    if (isinstance(kp, dict) and "pixels" in kp) or (isinstance(kp, list) and len(kp) == 18):
        return hand_check.crop_from_pose(rgb, kp, opts["side"])

    side_px = max(64, int(round(max(mw, mh) * 1.04)))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    bx0 = int(round(cx - side_px / 2.0))
    by0 = int(round(cy - side_px / 2.0))
    bg = tuple(int(round(v)) for v in hand_check.border_bg(rgb))
    out = Image.new("RGB", (side_px, side_px), bg)
    pil = Image.fromarray(rgb)
    sx0, sy0 = max(0, bx0), max(0, by0)
    sx1, sy1 = min(w, bx0 + side_px), min(h, by0 + side_px)
    if sx1 > sx0 and sy1 > sy0:
        out.paste(pil.crop((sx0, sy0, sx1, sy1)), (sx0 - bx0, sy0 - by0))
    return np.asarray(out), wrist_dir, [bx0, by0, bx0 + side_px, by0 + side_px]


def _klein_guided_prompt(prompt, guide_index):
    low = prompt.lower()
    if f"image {guide_index}" in low or "skeleton" in low:
        return prompt
    return (
        f"{prompt.rstrip()} Match the five-finger hand pose and finger spacing shown in image {guide_index}, "
        "with one distinct thumb and four separate fingers, smooth shading matching the wrist, no dark outline "
        "and a clean flat background."
    )


def _apply_masked_cleanup(rgba_image, selection_mask, cleanup_opt):
    import numpy as np
    from PIL import Image

    import pose_edits

    spec = DEFAULT_CLEANUP if cleanup_opt is True else dict(cleanup_opt)
    rgb = np.asarray(rgba_image.convert("RGB"))
    sel = np.asarray(selection_mask) > 0
    back = spec.get("backdrop", "border")
    back = None if back == "border" else [int(back[i:i + 2], 16) for i in (1, 3, 5)]
    cleaned, _, report = pose_edits.cleanup_pixels(
        rgb,
        flatten=spec.get("flatten", 0),
        islands=spec.get("islands", 0),
        backdrop=back,
        region=sel,
        halo=spec.get("halo", 0),
    )
    out = Image.fromarray(cleaned.astype(np.uint8)).convert("RGBA")
    out.putalpha(rgba_image.getchannel("A"))
    return out, report


def run(job, dest, resolve, render, inner, leaf, *, detector=None, second_detector=None):
    """Execute the seed-search hand repair loop, stopping at the first hand_check pass."""
    import numpy as np
    from PIL import Image

    import hand_check
    import model_profiles as profiles
    import pixel_edits
    import repaint

    opts = options(job)
    raw_opts = job["hand_repair"] if isinstance(job["hand_repair"], dict) else {}
    seed_list = list(raw_opts["seeds"]) if "seeds" in raw_opts else [int(job["seed"]) + i for i in range(opts["tries"])]

    with Image.open(resolve(job["input"])) as im:
        source = im.convert("RGBA")
    source_rgb = np.asarray(source.convert("RGB"))
    hard_mask = pixel_edits.selection(job, resolve, source.size)
    if hard_mask.getbbox() is None:
        raise ValueError("mask is empty")

    crop_context = float(job.get("crop_context", opts["crop_context"]))
    use_feather = int(job.get("feather", 0))
    use_ramp = int(job["ramp"]) if "ramp" in job else (0 if use_feather else int(opts["ramp"]))
    use_backdrop = int(job.get("keep_backdrop", opts["keep_backdrop"]))
    use_edge = int(job.get("match_edge", opts["match_edge"]))

    paste_mask = repaint.ramp(hard_mask, use_ramp) if use_ramp else repaint.soften(hard_mask, use_feather)
    soft_mask = repaint.soften(hard_mask, use_feather)
    crop_box = repaint.box(soft_mask, crop_context)
    work_area = repaint.area_of(job)
    wsize = repaint.work_size(crop_box[2] - crop_box[0], crop_box[3] - crop_box[1], work_area)

    hand_pts, elbow_xy, wrist_xy = target_hand_points(opts, source_rgb, hard_mask)
    limits = raw_opts.get("limits")

    if opts["skip_if_ok"]:
        eval_rgb0, wrist_dir0, eval_box0 = _evaluation_crop(source_rgb, hard_mask, opts, elbow_xy, wrist_xy)
        initial = hand_check.measure(
            eval_rgb0, wrist_dir=wrist_dir0, limits=limits, detector=detector, second_detector=second_detector
        )
        if initial["ok"]:
            (dest / "crop.json").write_text(
                json.dumps(
                    {
                        "box": list(crop_box),
                        "context": crop_context,
                        "model_size": list(wsize),
                        "feather": use_feather,
                        "ramp": use_ramp,
                        "backdrop_shift": None,
                        "edge_offset_lab": None,
                        "skipped": True,
                    },
                    indent=2,
                )
                + "\n"
            )
            (dest / "hand_repair.json").write_text(
                json.dumps(
                    {
                        "ok": True,
                        "skipped": True,
                        "stopped_early": True,
                        "candidates_run": 0,
                        "seeds_planned": seed_list,
                        "selected_seed": None,
                        "selected_index": None,
                        "eval_box": eval_box0,
                        "initial_check": initial,
                        "candidates": [],
                    },
                    indent=2,
                )
                + "\n"
            )
            return repaint.paste_masked(dest, source, source.copy(), paste_mask, leaf)
    else:
        initial = None

    engine = job.get("engine", profiles.default_engine(job))
    control_strength = float(opts["control_strength"])
    guide_used = has_guide(job)
    guide_note = None if guide_used else plan_note(job)
    guide_path = None
    if guide_used:
        guide_im = render_guide(hand_pts, elbow_xy, wrist_xy, crop_box, opts["side"], wsize)
        guide_path = dest / "hand_guide.png"
        guide_im.save(guide_path)

    base_sub = {k: v for k, v in job.items() if k != "hand_repair"}
    base_sub["crop_context"] = crop_context
    if use_ramp and not use_feather:
        base_sub["ramp"] = use_ramp
    if use_backdrop > 0:
        base_sub["keep_backdrop"] = use_backdrop
    if use_edge >= 2:
        base_sub["match_edge"] = use_edge

    local_map = {}
    if guide_path is not None and "control" not in base_sub:
        local_map[str(guide_path)] = guide_path
        if job["kind"] == "edit" and engine in ("klein", "qwenedit"):
            refs = list(base_sub.get("references", []))
            refs.append(str(guide_path))
            base_sub["references"] = refs
            if engine == "klein":
                base_sub["prompt"] = _klein_guided_prompt(base_sub["prompt"], 1 + len(refs))
        elif job["kind"] in profiles.REPAIR and engine in ("sdxl", "zimage"):
            base_sub["control"] = str(guide_path)
            base_sub.setdefault("control_type", "pose")
            base_sub["control_strength"] = control_strength

    def sub_resolve(p):
        return local_map.get(str(p)) or resolve(p)

    candidates = []
    best_entry = None
    best_rgba = None
    best_crop_doc = None
    stopped_early = False

    cands_root = dest / "candidates"
    cands_root.mkdir(parents=True, exist_ok=True)

    for idx, cand_seed in enumerate(seed_list):
        cdir = cands_root / f"try-{idx + 1:02d}-s{cand_seed}"
        cdir.mkdir(parents=True, exist_ok=True)
        cjob = dict(base_sub, seed=int(cand_seed))
        if (recipe := repaint.repair_recipe(cjob)) is not None:
            out_path = repaint.run_repair_recipe(recipe, cdir, sub_resolve, render)
        else:
            out_path = Path(repaint.run_cropped(cjob, cdir, sub_resolve, render, inner, leaf))
        with Image.open(out_path) as cim:
            cand_rgba = cim.convert("RGBA")

        cleanup_report = None
        if opts.get("cleanup"):
            cand_rgba, cleanup_report = _apply_masked_cleanup(cand_rgba, hard_mask, opts["cleanup"])
            cand_rgba.save(out_path)

        cand_rgb = np.asarray(cand_rgba.convert("RGB"))
        eval_rgb, wrist_dir, eval_box = _evaluation_crop(cand_rgb, hard_mask, opts, elbow_xy, wrist_xy)
        chk = hand_check.measure(
            eval_rgb, wrist_dir=wrist_dir, limits=limits, detector=detector, second_detector=second_detector
        )
        crop_doc = json.loads((cdir / "crop.json").read_text())
        entry = {
            "index": idx,
            "seed": int(cand_seed),
            "folder": f"candidates/{cdir.name}",
            "ok": bool(chk["ok"]),
            "rank_score": float(chk["rank_score"]),
            "failed": chk["failed"],
            "finger_count": chk["finger_count"],
            "second_finger_count": chk["second_finger_count"],
            "confidence": chk["confidence"],
            "flip_error": chk["flip_error"],
            "finger_ratios": chk["finger_ratios"],
            "ghost_sliver_px": chk["ghost_sliver_px"],
            "hand_outline": chk["hand_outline"],
            "eval_box": eval_box,
        }
        if cleanup_report is not None:
            entry["cleanup"] = cleanup_report
        candidates.append(entry)

        if best_entry is None or (entry["ok"], entry["rank_score"]) > (best_entry["ok"], best_entry["rank_score"]):
            best_entry = entry
            best_rgba = cand_rgba
            best_crop_doc = crop_doc

        if entry["ok"]:
            stopped_early = idx < len(seed_list) - 1
            break

    ranking = sorted(candidates, key=lambda r: (r["ok"], r["rank_score"]), reverse=True)
    if best_crop_doc is not None:
        (dest / "crop.json").write_text(json.dumps(best_crop_doc, indent=2) + "\n")
        winner_crop_dir = dest / best_entry["folder"] / "crop"
        if winner_crop_dir.is_dir():
            if (dest / "crop").exists():
                shutil.rmtree(dest / "crop")
            shutil.copytree(winner_crop_dir, dest / "crop")

    passed = bool(best_entry and best_entry["ok"])
    fail_note = None
    best_failed_name = None
    if not passed:
        if best_rgba is not None:
            best_failed_name = "best_failed.png"
            best_rgba.save(dest / best_failed_name)
        fail_note = (f"None of the {len(candidates)} hand_repair tries passed hand_check; "
                     "kept the original picture (best failed attempt in best_failed.png).")

    report_doc = {
        "ok": passed,
        "skipped": False,
        "stopped_early": stopped_early,
        "kept_source": not passed,
        "candidates_run": len(candidates),
        "seeds_planned": seed_list,
        "selected_seed": best_entry["seed"] if best_entry else None,
        "selected_index": best_entry["index"] if best_entry else None,
        "selected_rank_score": best_entry["rank_score"] if best_entry else 0.0,
        "guide": "hand_guide.png" if guide_path is not None else None,
        "guide_used": guide_used,
        **({"guide_note": guide_note} if guide_note else {}),
        **({"best_failed": best_failed_name, "note": fail_note} if fail_note else {}),
        "initial_check": initial,
        "candidates": candidates,
        "ranking": [{"index": r["index"], "seed": r["seed"], "ok": r["ok"], "rank_score": r["rank_score"]} for r in ranking],
    }
    (dest / "hand_repair.json").write_text(json.dumps(report_doc, indent=2) + "\n")
    # If no try passed, the original picture stays the first choice; otherwise paste best_rgba inside binary_mask.
    chosen = best_rgba if passed else source.copy()
    binary_mask = hard_mask.point(lambda v: 255 if v > 0 else 0)
    return repaint.paste_masked(dest, source, chosen, binary_mask, leaf)
