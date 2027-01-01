"""Strict acceptance gate for refset candidates (criteria: workflows/artpipe/refset/acceptance.json).

Every applicable check must pass; a check that cannot be measured fails with its reason. For each
image the gate keeps the best passing candidate or reports the image as failed with every failing
check, so a build can regenerate it or mark it unresolved.

  $PY eval/artpipe/refset/gate.py RUN/STEP/refset.json --input REF.png --out gate.json
      [--front ACCEPTED_BODY_FRONT.png] [--inventory inv.json] [--device cuda] [--anchor 180=BACK.png ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "eval/artpipe/quality2d"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

import measure  # noqa: E402
import time  # noqa: E402


def log(msg):
    print(f"[gate] {msg}", file=sys.stderr, flush=True)

ACCEPTANCE = ROOT / "workflows/artpipe/refset/acceptance.json"
CORPUS_VIEWS = {0: ("front",), 45: ("three-quarter",), 315: ("three-quarter",), 90: ("side",), 270: ("side",),
                135: ("back", "three-quarter"), 225: ("back", "three-quarter"), 180: ("back",)}
BACK_YAWS = {135, 180, 225}


def check(ok, value=None, limit=None, why=None):
    out = {"ok": bool(ok)}
    if value is not None:
        out["value"] = value
    if limit is not None:
        out["limit"] = limit
    if why:
        out["why"] = why
    return out


ARM_SEGMENTS = {"upper": ("shoulder", "elbow"), "fore": ("elbow", "wrist")}


def segment_chroma(rgb, a, b, lo, hi, width, backdrop):
    """Oklab a,b ×100 of the figure pixels in a corridor from a+lo·(b−a) to a+hi·(b−a), or None.
    Chroma only: a shaded arm and a lit arm are the same colour."""
    import design_views
    from PIL import Image, ImageDraw
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    m = Image.new("L", (rgb.shape[1], rgb.shape[0]), 0)
    ImageDraw.Draw(m).line([tuple(a + lo * (b - a)), tuple(a + hi * (b - a))], fill=255, width=max(2, int(width)))
    px = rgb[np.asarray(m) > 0].astype(np.int16)
    px = px[np.abs(px - np.asarray(backdrop, np.int16)).max(-1) > 6]   # drop backdrop showing through
    if len(px) < 20:
        return None
    from checks import colour

    return colour.srgb_to_oklab(px.astype(np.uint8), scale="byte", dtype=np.float32)[:, 1:] * 100


def arm_colour_match(ref_rgb, ref_body, ref_height, cand_rgb, cand_body, height, tolerance, width_frac=0.012):
    """Share of each candidate arm segment whose colour matches the reference's arms.

    The reference's upper arms set the colour (their forearms are often hidden or foreshortened).
    Each candidate segment (upper arm, forearm; the wrist end left out so cuffs and bracelets count
    less) scores the share of its pixels within `tolerance` (Oklab a,b ×100) of that colour: hair
    crossing an arm costs a part of it, a sleeve the reference lacks costs nearly all of it.
    Returns (lowest share, {segment: share}) or None."""
    back_r, back_c = ref_rgb[2, 2], cand_rgb[2, 2]
    ref = [segment_chroma(ref_rgb, ref_body[f"{s}_shoulder"], ref_body[f"{s}_elbow"], 0.25, 0.85,
                          width_frac * ref_height, back_r)
           for s in "lr" if ref_body.get(f"{s}_shoulder") and ref_body.get(f"{s}_elbow")]
    ref = [np.median(r, 0) for r in ref if r is not None]
    if not ref:
        return None
    ref = np.median(np.asarray(ref), 0)
    per = {}
    for s in "lr":
        for seg, (j0, j1) in ARM_SEGMENTS.items():
            a, b = cand_body.get(f"{s}_{j0}"), cand_body.get(f"{s}_{j1}")
            if a is None or b is None:
                continue
            c = segment_chroma(cand_rgb, a, b, 0.2, 0.75, width_frac * height, back_c)
            if c is not None:
                per[f"{s}_{seg}"] = round(float((np.linalg.norm(c - ref, axis=1) <= tolerance).mean()), 3)
    return (min(per.values()), per) if per else None


def hand_crops(img, body, height, side=0.16, reach=0.03, size=448):
    """Square crops around each requested hand: the wrist pushed along the forearm toward the fingers."""
    from PIL import Image
    out = {}
    for s in "lr":
        el, wr = body.get(f"{s}_elbow"), body.get(f"{s}_wrist")
        if el is None or wr is None:
            continue
        el, wr = np.asarray(el[:2], float), np.asarray(wr[:2], float)
        d = wr - el
        c = wr + reach * height * d / max(1e-6, np.linalg.norm(d))
        half = side * height / 2
        box = tuple(int(round(v)) for v in (c[0] - half, c[1] - half, c[0] + half, c[1] + half))
        out[s] = img.crop(box).resize((size, size), Image.Resampling.LANCZOS)
    return out


def palette_drift(ref: list, cand: list) -> float:
    """Share-weighted mean Oklab distance (x100) from each reference palette colour to the nearest
    candidate colour: how far the figure's colours moved from the canonical front."""
    from checks import colour

    def lab(h):
        return colour.srgb_to_oklab(colour.hex_to_rgb(h), scale="byte", dtype=np.float32)
    cl = [lab(c["hex"]) for c in cand]
    total = sum(r["share"] for r in ref) or 1.0
    return 100 * sum(r["share"] * min(float(np.linalg.norm(lab(r["hex"]) - c)) for c in cl) for r in ref) / total


def palette_check(front_path: Path, path: Path, limit: float, cache: dict) -> dict:
    from PIL import Image
    import refset

    def pal(p):
        key = str(p)
        if key not in cache:
            with Image.open(p) as im:
                cache[key] = refset.palette(np.asarray(im.convert("RGBA"), dtype=np.uint8), k=6)
        return cache[key]
    d = palette_drift(pal(front_path), pal(path))
    return check(d <= limit, round(d, 2), limit, None if d <= limit else f"palette drift {d:.2f}")


def image_basics(path: Path, entry: dict, crit: dict, matte: Path | None = None) -> dict:
    """Resolution, sharpness, background and cropping on the written pixels. With the figure's
    matte, the foreground is the colour-based one joined with it: a light skirt can split the
    colour-based figure in two, while anything pasted outside the matte still counts."""
    from PIL import Image
    import design_views
    import metrics

    framing = entry["camera"]["framing"]
    out = {}
    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        size = im.size
    want = tuple(entry["camera"]["size"])
    out["resolution"] = check(size == want, list(size), list(want))
    rgb = rgba[..., :3]
    cleaned, mask, bg = design_views.extract_foreground(rgba)
    if matte is not None and Path(matte).exists():
        from scipy import ndimage as _ndm
        with Image.open(matte) as m:
            alpha = np.asarray(m.convert("L").resize(size)) > 127
        mask = np.asarray(mask, bool) | _ndm.binary_dilation(alpha, iterations=2)
    from PIL import Image as _I
    small = metrics.resize_long(_I.fromarray(rgb), 1024)
    if framing != "swatch":
        # Sharpness of the subject only: the plain background would dilute the variance.
        m_small = np.asarray(_I.fromarray(mask.astype(np.uint8) * 255).resize(
            (small.shape[1], small.shape[0]), _I.Resampling.NEAREST)) > 0
        from scipy import ndimage
        lap = ndimage.laplace(metrics.grey(small))
        inner = ndimage.binary_erosion(m_small, iterations=3)
        sharp = float(lap[inner].var()) if inner.sum() > 500 else 0.0
    else:
        sharp = metrics.technical(small)["sharpness"]
    lim = crit["sharpness"]["min"][framing]
    out["sharpness"] = check(sharp >= lim, round(sharp, 1), lim)
    if framing != "swatch":
        _, spread = metrics.border_colour(rgb)
        lab_border = design_views.srgb_to_oklab(np.concatenate(
            [rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3),
             rgb[:, -4:].reshape(-1, 3)]).reshape(-1, 1, 3)).reshape(-1, 3)
        spread_lab = float(np.percentile(np.linalg.norm(lab_border - np.median(lab_border, 0), axis=1), 95))
        figs = metrics.figures(mask, min_share=0.01)
        crit_bg = crit["background"]
        lim_s = crit_bg["max_border_spread"]
        from scipy import ndimage as _nd
        # Skip a thin band at the figure's edge: anti-aliased edge pixels are neither figure nor backdrop.
        backdrop = rgb[_nd.binary_erosion(~mask, iterations=3)].astype(np.int16)
        flat = float((np.abs(backdrop - np.median(backdrop, 0)).max(-1) <= crit_bg["flat_tolerance"]).mean()) \
            if len(backdrop) else 0.0
        reasons = []
        if spread_lab > lim_s:
            reasons.append(f"border spread {spread_lab:.3f}")
        if not 1 <= figs <= crit_bg["max_figures"]:
            reasons.append(f"{figs} subjects")
        if flat < crit_bg["min_flat_share"]:
            reasons.append(f"backdrop not flat ({flat:.3f})")
        want = entry.get("background_rgb")
        off = float(np.abs(np.median(backdrop, 0) - np.asarray(want)).max()) if want is not None and len(backdrop) else 0.0
        if off > crit_bg["colour_tolerance"]:
            reasons.append(f"backdrop is not the set's colour {tuple(want)} (off by {off:.0f})")
        out["background"] = check(not reasons, {"border_spread": round(spread_lab, 4), "subjects": figs,
                                                "flat_share": round(flat, 4)},
                                  {"border_spread": lim_s, "subjects": 1, "flat_share": crit_bg["min_flat_share"]},
                                  "; ".join(reasons) or None)
        info = design_views.silhouette_info(mask)
        out["cropping"] = check(not info["touches_edge"] and not info["empty"],
                                info["bbox"], why="subject touches the image edge" if info["touches_edge"] else
                                ("empty image" if info["empty"] else None))
    return out


def pose_checks(entry, det, crit, front_lines=None, front_raw=None, cons=None):
    out = {}
    cam = entry["camera"]
    framing = cam["framing"]
    yaw = int(cam["yaw"]) % 360
    req = measure.requested_points(entry)
    w, h = cam["size"]
    if framing == "full_body":
        fig_h = h * 0.86
        joints = measure.visible_joints(entry) & set(req)
        if entry.get("arms_at_sides"):   # arms as the kept front has them, not as the rig
            joints -= {"l_elbow", "r_elbow", "l_wrist", "r_wrist"}
        res = measure.body_error(det["body"], req, joints, fig_h, allow_swap=yaw in BACK_YAWS)
        c = crit["pose_body"]
        if res is None or res["joints"] < c["min_joints"]:
            out["pose_body"] = check(False, res, why=f"pose not detected ({0 if res is None else res['joints']} joints)")
        else:
            ok = res["error"] <= c["max_error"] and res["pck"] >= c["min_pck"]
            out["pose_body"] = check(ok, res, {"error": c["max_error"], "pck": c["min_pck"]})
    if framing == "hand":
        key = "l_hand" if entry["keypoints"].get("l_hand") else "r_hand"
        c = crit["pose_hand"]
        if not det["hands"]:
            out["pose_hand"] = check(False, why="no hand detected")
        else:
            res = min((measure.procrustes_error(hd["points"], entry["keypoints"][key]) for hd in det["hands"]),
                      key=lambda r: r["error"])
            ok = res["error"] <= c["max_error"] and res["pck"] >= c["min_pck"]
            out["pose_hand"] = check(ok, res, {"error": c["max_error"], "pck": c["min_pck"]})
    f = measure.facing(entry, det)
    if f is not None:
        out["facing"] = check(f["ok"], f, why=None if f["ok"] else f"faces {f['found']}, expected {f['expected']}")
    if framing in ("full_body", "head") and yaw in BACK_YAWS:
        out["back_view"] = check(det["faces"] == 0, det["faces"], 0,
                                 None if det["faces"] == 0 else "a face is visible in a back view")
    if cons and entry.get("consistency") == "body" and front_lines is not None:
        fig_h = h * 0.86
        tol = cons["body"]["tolerance"]
        lines = measure.lines_of(det["body"])
        # Knees or hips hidden under clothing (here or in the front) give guessed lines: skip them.
        skipped = ([] if not (det.get("knees_hidden") or {}).get("hidden") else ["knee"]) + \
            ([] if not (det.get("hips_hidden") or {}).get("hidden") else ["hip"])
        diffs = {k: round(abs(v - front_lines[k]) / fig_h, 4) for k, v in lines.items()
                 if k in front_lines and k not in skipped}
        pl = entry.get("placement") or {}
        problems = []
        if "eye" in front_lines and yaw not in BACK_YAWS:
            if "eye" not in diffs:
                problems.append("eye line not measurable")
            elif diffs["eye"] > tol["eye_line"]:
                problems.append(f"eye line off by {diffs['eye']:.3f}")
        rest = {k: v for k, v in diffs.items() if k != "eye"}
        if len(rest) < 2:
            problems.append("guide lines not measurable")
        elif max(rest.values()) > tol["guide_lines"]:
            k = max(rest, key=rest.get)
            problems.append(f"{k} line off by {rest[k]:.3f}")
        if front_raw and pl.get("raw_height_px"):
            drift = abs(pl["raw_height_px"] - front_raw) / front_raw
            if drift > tol["raw_height"]:
                problems.append(f"raw height differs by {drift:.3f}")
        ground = h * 0.95
        if abs(pl.get("ground_y", ground) - ground) / fig_h > tol["ground_line"]:
            problems.append("ground line moved")
        if abs(pl.get("axis_x", w / 2) - w / 2) / fig_h > tol["center_axis"]:
            problems.append("centre axis moved")
        val = {"lines": diffs}
        if skipped or "knee" not in front_lines:
            val["knee_skipped"] = det.get("knees_hidden")
        if "hip" in skipped or "hip" not in front_lines:
            val["hip_skipped"] = det.get("hips_hidden")
        out["cross_view"] = check(not problems, val, tol, "; ".join(problems) or None)
    return out


class EndpointJudge:
    """Yes/no answers from the configured vision endpoint (tools/artpipe/vlm_client.py).

    One request per call answers every question about one image; requests are logged in the review
    log and an identical request is answered from it. Answers are 1.0 (yes) or 0.0 (no), so the
    acceptance limits on yes-probabilities keep their meaning at 0.5."""

    PROMPT = ("Answer each numbered yes/no question about the image. Judge only what is visible.\n"
              "Reply with ONLY a JSON object {\"answers\": [true, false, ...]}: one boolean per question, in order.\n\n")

    def __init__(self, ask_fn=None, max_tokens=None):
        if ask_fn is None:
            import vlm_client
            if not vlm_client.configured():
                raise RuntimeError("no vision endpoint configured (ARTPIPE_VLM_URL, ARTPIPE_VLM_MODEL)")
            ask_fn = lambda prompt, images: vlm_client.ask_json(prompt, images, max_tokens=max_tokens)  # noqa: E731
        self.ask_fn = ask_fn

    def ask(self, image, questions):
        if not questions:
            return []
        prompt = self.PROMPT + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
        ans = self.ask_fn(prompt, [image])
        vals = ans.get("answers") if isinstance(ans, dict) else ans
        if not isinstance(vals, list) or len(vals) != len(questions):
            raise ValueError(f"the endpoint did not answer the {len(questions)} questions")
        return [1.0 if v is True or str(v).strip().lower() in ("yes", "true", "1") else 0.0 for v in vals]

    def close(self):
        pass


class Gate:
    """CPU measures first, then SAM 3 item presence (its own GPU lease) and the vision endpoint's
    yes/no questions. `vlm_context` is accepted for older callers and no longer used."""

    def __init__(self, device="cpu", vlm=True, criteria=ACCEPTANCE, vlm_context=None, corpus=None,
                 corpus_outfit="default", anchors=None):
        self.crit = json.loads(Path(criteria).read_text())["checks"]
        self.det = measure.Detector()
        self.device = device
        self.vlm = vlm
        self.vlm_context = vlm_context
        self.judge = None
        self.corpus = None
        self._palettes = {}
        self._legs, self._dw = {}, None
        # accepted views of the same set by yaw ({yaw: path}): back three-quarters are placed
        # between their accepted neighbours (turnangle.neighbour_lean)
        self.anchors = {int(y) % 360: Path(p) for y, p in (anchors or {}).items()}
        if corpus:
            # Identity corpus: many illustrations of the same character, tagged with view and outfit.
            doc = json.loads(Path(corpus).read_text())
            items = [i for i in doc["images"] if str(i.get("outfit", "")).startswith(corpus_outfit)]
            self.corpus = {"items": items, "root": Path(corpus).parent, "emb": None}

    def _corpus_emb(self):
        if self.corpus["emb"] is None:
            import views as qviews
            crops = [measure.crops(self.corpus["root"] / i["file"])[0] for i in self.corpus["items"]]
            self.corpus["emb"] = qviews.embed(crops, "cpu")
        return self.corpus["emb"]

    def corpus_check(self, fig_e, yaw):
        """Best DINOv3 figure match against corpus images of the same view class."""
        want = CORPUS_VIEWS.get(yaw % 360, ("front",))
        emb = self._corpus_emb()
        idx = [k for k, i in enumerate(self.corpus["items"]) if i.get("view") in want] or \
            list(range(len(self.corpus["items"])))
        sims = [float(fig_e @ emb[k]) for k in idx]
        best = int(np.argmax(sims))
        lim = self.crit["identity_corpus"]["min"]
        return check(sims[best] >= lim, {"best": round(sims[best], 4), "match": self.corpus["items"][idx[best]]["id"],
                                          "compared": len(idx)}, lim,
                     None if sims[best] >= lim else f"best corpus match {sims[best]:.3f}")

    def ask(self, path, questions):
        from PIL import Image
        with Image.open(path) as im:
            return self.judge.ask(measure.flatten(im), questions)

    def vlm_checks(self, path, entry, style, inventory=None):
        """The vision endpoint's questions: artifacts, style, extras and front parts on a back view in one
        request per image; hand crops and the reference pair in their own requests."""
        out = {}
        framing = entry["camera"]["framing"]
        arts = [q for q in self.crit["artifacts"]["questions"] if framing not in q.get("skip", [])]
        qs = [q["q"] for q in arts]
        style_qs = style.get("checks", [])
        extra = []
        if framing == "hand":
            extra.append(("hand_fingers", self.crit["hand_fingers"]["questions"][entry["pose"]["hand"]], True))
            extra.append(("hand_fingers_count", "Does the hand have exactly five fingers, including the thumb?", True))
        if entry.get("vrm_preset"):
            extra.append(("expression", self.crit["expression"]["questions"][entry["vrm_preset"]], True))
        if entry.get("outfit") == "bodysuit":
            extra.append(("bodysuit", self.crit["bodysuit"]["question"], True))
        yaw = int(entry["camera"]["yaw"]) % 360
        fob = self.back_questions(inventory) if framing == "full_body" and 90 < yaw < 270 and inventory else []
        try:
            answers = self.ask(path, qs + style_qs + [q for _, q, _ in extra] + [q["q"] for q in fob])
        except (ValueError, RuntimeError, OSError) as exc:
            return {"vlm": check(False, why=f"vision endpoint answer unusable: {exc}")}
        n1, n2, n3 = len(qs), len(qs) + len(style_qs), len(qs) + len(style_qs) + len(extra)
        a_art, a_style, a_extra, a_fob = answers[:n1], answers[n1:n2], answers[n2:n3], answers[n3:]
        bad = [q["q"] for q, p in zip(arts, a_art) if (p >= 0.5) != q["want"]]
        out["artifacts"] = check(not bad, dict(zip(qs, a_art)), why="; ".join(bad) or None)
        lim = self.crit["style"]["min"]
        out["style"] = check(all(p >= lim for p in a_style) and a_style, dict(zip(style_qs, a_style)), lim,
                             None if a_style and all(p >= lim for p in a_style) else "style check below limit")
        for (key, q, want), p in zip(extra, a_extra):
            prev = out.get(key)
            ok = (p >= 0.5) == want
            if prev is not None:
                ok = ok and prev["ok"]
            out[key.split(":")[0] if key.startswith("hand_fingers") else key] = check(
                ok, round(p, 4), why=None if ok else f"'{q}' answered {p:.2f}")
        if fob:
            out["front_on_back"] = self.front_on_back(path, inventory, a_fob)
        if framing == "full_body" and any("hand" in v for v in entry.get("visible", [])):
            out["hands"] = self.hand_checks(path, entry)
        ref = self.reference_for(yaw) if framing == "full_body" else None
        if ref is not None and inventory:
            out.update(self.match_checks(path, ref, yaw, inventory))
        return out

    @staticmethod
    def visible_items(entry, inventory):
        framing = entry["camera"]["framing"]
        yaw = int(entry["camera"]["yaw"]) % 360
        return [i for i in (inventory or []) if framing in ("full_body", "head")
                and yaw in i.get("visible_yaws", [0, 45, 90, 135, 180, 225, 270, 315])
                and framing in i.get("framings", ["full_body"])]

    def inventory_checks(self, pending, inventory, segment=None):
        """Each inventory item visible in a view must be found by SAM 3 (text prompt = the item name)
        covering at least `min_share` of the figure. One SAM 3 batch for every pending image."""
        jobs = [(row, path, items) for row, path, e in pending if (items := self.visible_items(e, inventory))]
        if not jobs:
            return
        lim = self.crit["inventory"]["min_share"]
        try:
            shares = (segment or self.item_shares)([(path, [i["name"] for i in items]) for _, path, items in jobs])
        except (RuntimeError, OSError, ValueError, FileNotFoundError) as exc:
            for row, _, items in jobs:
                for item in items:
                    row["checks"][f"inventory:{item['name']}"] = check(False, why=f"SAM 3 not run: {exc}")
            return
        for (row, _, items), found in zip(jobs, shares):
            for item in items:
                share = round(float(found.get(item["name"], 0.0)), 5)
                row["checks"][f"inventory:{item['name']}"] = check(
                    share >= lim, share, lim, None if share >= lim else f"SAM 3 does not find {item['name']}")

    def item_shares(self, jobs, out_dir=None):
        """[(image, [item names])] -> [{name: mask share of the figure}] from one SAM 3 batch."""
        import tempfile
        import segment
        from PIL import Image
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            batch = [{"image": str(path), "view": "v", "yaw": 0, "out": str(Path(tmp) / str(k)), "stem": "el",
                      "elements": [{"id": f"i{j}", "desc": name, "side": "center"} for j, name in enumerate(names)]}
                     for k, (path, names) in enumerate(jobs)]
            docs = segment.segment_batch(
                batch, engine="sam3", threshold=0.5, device="cuda" if self.device != "cpu" else "cpu",
                priority=1, legacy_format=True,
            )
            out = []
            for (path, names), entry, doc in zip(jobs, batch, docs):
                with Image.open(path) as im:
                    fig = max(1, int(segment.figure_mask(np.asarray(im.convert("RGBA"))).sum()))
                found = {}
                for el in doc.get("elements", []):
                    name = str(el.get("name") or "")
                    j = int(name[1:]) if name[:1] == "i" and name[1:].isdigit() else -1
                    if 0 <= j < len(names) and el.get("mask"):
                        m = np.asarray(Image.open(Path(entry["out"]) / el["mask"])) > 0
                        found[names[j]] = found.get(names[j], 0.0) + m.sum() / fig
                out.append(found)
            return out

    def view_angle_check(self, path, entry):
        """Turn angle measured on the pixels (turnangle: torso symmetry and DWPose face landmarks)."""
        import turnangle
        from PIL import Image
        if self._dw is None:
            import refpose
            self._dw = refpose.DWPose()
        yaw = int(entry["camera"]["yaw"]) % 360
        with Image.open(path) as im:
            rgb = np.ascontiguousarray(np.asarray(measure.flatten(im).convert("RGB")))
        ta = turnangle.measure(rgb, yaw, None, self._dw, face=True)
        verdicts = [v for v in (ta.get("ok"), ta.get("face_ok")) if v is not None]
        value = {k: ta.get(k) for k in ("torso_sym", "class", "face") if ta.get(k) is not None}
        if not verdicts:
            return check(False, value, why="turn angle not measurable (no skin band, no face reading)")
        return check(all(verdicts), value, why=ta.get("why"))

    def leg_confidence(self, path):
        """Mean DWPose confidence of knees and ankles: low where clothing hides the legs."""
        key = str(path)
        if key not in self._legs:
            import refpose
            from PIL import Image
            if self._dw is None:
                self._dw = refpose.DWPose()
            with Image.open(path) as im:
                rgb = np.ascontiguousarray(np.asarray(measure.flatten(im).convert("RGB")))
            found = self._dw.people(rgb)
            box = max(found, key=lambda f: float(np.prod(f[0][2:] - f[0][:2])))[0] if found else \
                np.array([0, 0, rgb.shape[1], rgb.shape[0]], np.float32)
            _, conf = self._dw.keypoints(rgb, box)
            self._legs[key] = float(np.mean([conf[refpose.BODY[n]] for n in ("l_knee", "r_knee", "l_ankle", "r_ankle")]))
        return self._legs[key]

    def occlusion_check(self, path, ref, exposure_only=False):
        """Leg confidence against the reference. Back-facing views compared with a front reference
        check exposure only: DWPose rated pixel-identical pasted feet 0.48 on an outline-matched back
        against 0.74 on another back, so a drop there measures the detection box, not the legs."""
        lim = self.crit["occlusion"]["max_change"]
        a, b = self.leg_confidence(ref), self.leg_confidence(path)
        d = b - a
        return check(d <= lim if exposure_only else abs(d) <= lim, {"legs": round(b, 3), "reference": round(a, 3), "change": round(d, 3)}, lim,
                     None if abs(d) <= lim else ("legs exposed that the reference's clothing hides" if d > 0
                                                 else "legs hidden that the reference shows"))

    def _arm_ref(self, ref):
        """An image's flattened RGB, detected body joints and figure height (cached)."""
        key = ("arms", str(ref))
        if key not in self._legs:
            import refpose
            from PIL import Image
            if self._dw is None:
                self._dw = refpose.DWPose()
            with Image.open(ref) as im:
                rgb = np.ascontiguousarray(np.asarray(measure.flatten(im).convert("RGB")))
            ys, xs = np.nonzero(np.abs(rgb.astype(np.int16) - rgb[2, 2].astype(np.int16)).max(-1) > 8)
            box = [xs.min(), ys.min(), xs.max(), ys.max()] if len(xs) else [0, 0, rgb.shape[1], rgb.shape[0]]
            body = self._dw(rgb, fallback_box=box)["body"]
            self._legs[key] = (rgb, body, float(box[3] - box[1]))
        return self._legs[key]

    def arm_colour_check(self, path, ref, entry):
        """Arms keep the reference's colour: a sleeve or glove the reference lacks (or the reverse) fails."""
        c = self.crit["arm_colour"]
        ref_rgb, ref_body, ref_h = self._arm_ref(ref)
        rgb, req, _ = self._arm_ref(path)   # only segments whose joints are found on the drawn arms:
        # a requested joint stands in for a hidden one and would measure the clothing over it
        res = arm_colour_match(ref_rgb, ref_body, ref_h, rgb, req, entry["camera"]["size"][1] * 0.86, c["tolerance"])
        if res is None:
            return check(False, why="arms not measurable in the reference or the candidate")
        low, per = res
        return check(low >= c["min_share"], {"min": low, "segments": per}, c["min_share"],
                     None if low >= c["min_share"] else f"arm colour differs from the reference ({low:.2f} match)")

    def hand_checks(self, path, entry):
        """Each requested hand cropped and asked whether it is an open hand with separate fingers."""
        from PIL import Image
        c = self.crit["hand_open"]
        yaw = int(entry["camera"]["yaw"]) % 360
        with Image.open(path) as im:
            img = measure.flatten(im)
        crops = hand_crops(img, measure.requested_points(entry), entry["camera"]["size"][1] * 0.86)
        if not crops:
            return check(False, why="no requested hands")
        vals = {s: [round(p, 3) for p in self.judge.ask(crop, c["questions"])] for s, crop in crops.items()}
        good = {s: all(p >= 0.5 for p in v) for s, v in vals.items()}
        need = len(crops) if yaw in c["both_yaws"] else 1
        ok = sum(good.values()) >= need
        return check(ok, vals, {"hands": need},
                     None if ok else f"{need - sum(good.values())} hand(s) without separate fingers")

    @staticmethod
    def back_questions(inventory):
        """Every `front_only` inventory item's `back_questions` ({q, max}) for back-facing views."""
        qs = []
        for item in inventory or []:
            if item.get("front_only"):
                qs += item.get("back_questions") or [{"q": f"Is there {item['name']} visible on the character?",
                                                      "max": 0.5}]
        return qs

    def front_on_back(self, path, inventory, vals=None):
        """Back-facing views must not show front-only items (a front opening, a front bow): each answer
        to `back_questions` at or below its limit. `vals` are answers already asked with other questions."""
        qs = self.back_questions(inventory)
        if not qs:
            return None
        if vals is None:
            vals = self.ask(path, [q["q"] for q in qs])
        bad = [f"'{q['q']}' {p:.2f} > {q['max']}" for q, p in zip(qs, vals) if p > q["max"]]
        out = check(not bad, {q["q"]: round(p, 3) for q, p in zip(qs, vals)}, why="; ".join(bad) or None)
        if not self.crit["front_on_back"].get("gating", True):   # recorded for review, never fails
            out = dict(out, ok=True, advisory=True, would_fail=bool(bad))
        return out

    def reference_for(self, yaw):
        """The approved reference image of the same view, if the identity references have one."""
        if not self.corpus:
            return None
        want = CORPUS_VIEWS.get(yaw % 360, ())
        exact = [i for i in self.corpus["items"] if i.get("view") == (want[0] if want else None)]
        return self.corpus["root"] / exact[0]["file"] if exact else None

    def match_checks(self, path, ref, yaw, inventory):
        """Each visible inventory item judged on the approved reference and the candidate side by side."""
        from PIL import Image
        with Image.open(ref) as a, Image.open(path) as b:
            left, right = measure.flatten(a), measure.flatten(b)
        h = 896
        left = left.resize((round(left.width * h / left.height), h), Image.Resampling.LANCZOS)
        right = right.resize((round(right.width * h / right.height), h), Image.Resampling.LANCZOS)
        pair = Image.new("RGB", (left.width + right.width + 16, h), (255, 255, 255))
        pair.paste(left, (0, 0))
        pair.paste(right, (left.width + 16, 0))
        items = [i for i in inventory if yaw in i.get("visible_yaws", [yaw]) and "full_body" in i.get("framings", ["full_body"])]
        tmpl = self.crit["reference_match"]["question"]
        qs = [tmpl.format(item=i["name"]) for i in items]
        lim = self.crit["reference_match"]["min"]
        out = {}
        for item, p in zip(items, self.judge.ask(pair, qs) if qs else []):
            out[f"match:{item['name']}"] = check(p >= lim, round(p, 4), lim,
                                                  None if p >= lim else f"{item['name']} differs from the reference ({p:.2f})")
        return out

    def evaluate(self, doc_path: Path, input_path: Path | None, inventory=None) -> dict:
        import views as qviews

        doc = json.loads(doc_path.read_text())
        base = doc_path.parent
        style = doc["style"]
        entries = doc["images"]
        by_name = {e["name"]: e for e in entries}
        front = by_name.get("body_front")
        front_det = self.det.detect(base / front["file"]) if front else None
        front_lines = measure.lines_of(front_det["body"]) if front_det else None
        if front_lines and (front_det.get("knees_hidden") or {}).get("hidden"):
            front_lines.pop("knee", None)   # a guessed knee line on the anchor is no reference
        if front_lines and (front_det.get("hips_hidden") or {}).get("hidden"):
            front_lines.pop("hip", None)
        front_raw = (front.get("placement") or {}).get("raw_height_px") if front else None
        # A direct edit starts from the placed front, so its raw figure is compared with the placed
        # height, not with whatever size the front had before placement.
        fbox = (front.get("placement") or {}).get("bbox") if front else None
        front_placed = fbox[3] - fbox[1] + 1 if fbox else front_raw
        cands = []
        for e in entries:
            files = [c["file"] for c in e.get("candidates", [])] or [e["file"]]
            for k, f in enumerate(files):
                cand = dict(e)
                if e.get("candidates"):
                    cand.update({kk: vv for kk, vv in e["candidates"][k].items() if kk != "file"})
                cands.append((e["name"], k, base / f, cand))
        # Identity embeddings in one batch: candidates' figure and head crops plus references.
        refs = {}
        figs, heads = [], []
        for _, _, path, _ in cands:
            fig, head, _ = measure.crops(path)
            figs.append(fig)
            heads.append(head)
        ref_paths = {"front": base / front["file"]} if front else {}
        if "head_front" in by_name:
            ref_paths["head_front"] = base / by_name["head_front"]["file"]
        if input_path is not None:
            ref_paths["input"] = input_path
        ref_crops = []
        for key, p in ref_paths.items():
            fig, head, _ = measure.crops(p)
            ref_crops += [fig, head]
        anchor_crops = []
        for y, p in self.anchors.items():
            fig, head, _ = measure.crops(p)
            anchor_crops += [fig, head]
        t0 = time.time()
        emb = qviews.embed(figs + heads + ref_crops + anchor_crops, "cpu")
        log(f"identity embeddings for {len(figs) * 2 + len(ref_crops) + len(anchor_crops)} crops: {time.time() - t0:.1f}s")
        n = len(cands)
        for i, key in enumerate(ref_paths):
            refs[key] = (emb[2 * n + 2 * i], emb[2 * n + 2 * i + 1])
        a0 = 2 * n + len(ref_crops)
        anchor_emb = {y: (emb[a0 + 2 * k], emb[a0 + 2 * k + 1]) for k, y in enumerate(self.anchors)}
        results = {}
        pending = []
        for i, (name, k, path, e) in enumerate(cands):
            crit = self.crit
            framing = e["camera"]["framing"]
            yaw = int(e["camera"]["yaw"]) % 360
            checks = image_basics(path, e, crit, base / e["mask"] if e.get("mask") else None)
            det = self.det.detect(path)
            checks.update(pose_checks(e, det, crit, front_lines if name != "body_front" else None,
                                      front_placed if e.get("method") == "direct_edit" else front_raw,
                                      doc.get("consistency")))
            if e.get("method") == "direct_edit":   # no skeleton went in; view_angle checks the turn
                checks.pop("pose_body", None)
            fig_e, head_e = emb[i], emb[n + i]
            if name == "body_front" and "input" in refs:
                sim = float(fig_e @ refs["input"][0])
                lim = crit["identity_input"]["min"]
                checks["identity_input"] = check(sim >= lim, round(sim, 4), lim)
            elif framing == "full_body" and "front" in refs:
                sim = float(fig_e @ refs["front"][0])
                lim = crit["identity_body"]["min_back" if yaw in BACK_YAWS else "min"]
                checks["identity_body"] = check(sim >= lim, round(sim, 4), lim)
            if framing == "full_body" and anchor_emb:
                import turnangle
                lim = {k: self.crit["turn_lean"][k] for k in ("toward_back_max", "toward_side_min")}
                lean = turnangle.neighbour_lean((fig_e, head_e), anchor_emb, yaw, lim)
                if lean is not None:
                    checks["turn_lean"] = check(lean["ok"], {k: lean[k] for k in ("lean", "figure", "head", "neighbours")},
                                                lean["limit"], lean["why"])
            if framing == "full_body" and name != "body_front" and front is not None:
                checks["palette"] = palette_check(base / front["file"], path, crit["palette"]["max_drift"],
                                                  self._palettes)
            if framing == "full_body" and self.corpus:
                checks["identity_corpus"] = self.corpus_check(fig_e, yaw)
            if framing == "full_body" and e.get("group") in ("body", None):
                occ_ref = self.reference_for(yaw) or (input_path if name == "body_front" else
                                                      (base / front["file"] if front else None))
                if occ_ref is not None and Path(occ_ref) != Path(path):
                    back_vs_front = 90 < yaw < 270 and not self.reference_for(yaw)
                    checks["occlusion"] = self.occlusion_check(path, occ_ref, exposure_only=back_vs_front)
                    if e.get("method") != "keep" and not e.get("arms_at_sides"):
                        # a kept front is the reference itself; arms against the body sit behind
                        # hair and clothing, where the corridor measures those instead
                        checks["arm_colour"] = self.arm_colour_check(path, occ_ref, e)
            if e.get("arms_leftover") is not None:   # arms_edit: skin left where the old arms were
                lim = crit["old_arms"]["max_share"]
                checks["old_arms"] = check(e["arms_leftover"] <= lim, e["arms_leftover"], lim,
                                           None if e["arms_leftover"] <= lim else "the old arms still show")
            if (framing == "head" or e.get("vrm_preset")) and name != "head_front" and "head_front" in refs:
                sim = float(head_e @ refs["head_front"][1])
                lim = crit["identity_head"]["min_back" if yaw in BACK_YAWS else "min"]
                checks["identity_head"] = check(sim >= lim, round(sim, 4), lim)
            if (framing == "full_body" and e.get("group") in ("body", None) and self.vlm
                    and yaw in self.crit.get("view_angle", {}).get("yaws", [])):
                checks["view_angle"] = self.view_angle_check(path, e)
            row = {"candidate": k, "file": str(path), "seed": e.get("seed"), "checks": checks}
            results.setdefault(name, []).append(row)
            pending.append((row, path, e))
        if self.vlm:
            t0 = time.time()
            if inventory:
                self.inventory_checks(pending, inventory)
            try:
                self.judge = self.judge or EndpointJudge()
            except RuntimeError as exc:
                for row, _, _ in pending:
                    row["checks"]["vlm"] = check(False, why=str(exc))
            else:
                for row, path, e in pending:
                    row["checks"].update(self.vlm_checks(path, e, style, inventory))
            log(f"item and endpoint checks for {len(pending)} images: {time.time() - t0:.1f}s")
        else:
            for row, _, _ in pending:
                row["checks"]["vlm"] = check(False, why="VLM checks not run")
        crit = self.crit
        for rows in results.values():
            for row in rows:
                checks = row["checks"]
                row["failed"] = {key: c.get("why") or "below limit" for key, c in checks.items() if not c["ok"]}
                row["score"] = None
                if not row["failed"]:
                    ident = next((checks[k]["value"] for k in ("identity_body", "identity_head", "identity_input")
                                  if k in checks), 1.0)
                    pose = 0.0
                    if "pose_body" in checks:
                        pose = checks["pose_body"]["value"]["error"] / crit["pose_body"]["max_error"]
                    if "pose_hand" in checks:
                        pose = checks["pose_hand"]["value"]["error"] / crit["pose_hand"]["max_error"]
                    row["score"] = round((ident + (1 - pose)) / 2, 4)
        summary = {}
        for name, rows in results.items():
            passing = [r for r in rows if not r["failed"]]
            best = max(passing, key=lambda r: r["score"]) if passing else None
            summary[name] = {"accepted": best is not None, "candidate": best["candidate"] if best else None,
                             "file": best["file"] if best else None,
                             "reasons": None if best else sorted({k for r in rows for k in r["failed"]}),
                             "group": by_name[name]["group"]}
        return {"refset": str(doc_path), "summary": summary, "results": results,
                "accepted": sum(s["accepted"] for s in summary.values()), "images": len(summary)}

    def close(self):
        self.judge = None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("refset", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--inventory", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--corpus", type=Path, help="identity corpus JSON (images with view and outfit tags)")
    ap.add_argument("--corpus-outfit", default="default")
    ap.add_argument("--anchor", action="append", default=[],
                    help="YAW=PATH of an accepted view of the same set (back three-quarters need 180 and 90/270)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    gate = Gate(device=a.device, vlm=not a.no_vlm, corpus=a.corpus, corpus_outfit=a.corpus_outfit,
                anchors=dict(x.split("=", 1) for x in a.anchor))
    inv = json.loads(a.inventory.read_text()) if a.inventory else None
    res = gate.evaluate(a.refset, a.input, inv)
    gate.close()
    text = json.dumps(res, indent=1)
    (a.out.write_text(text + "\n") if a.out else print(text))
    print(f"accepted {res['accepted']}/{res['images']}", file=sys.stderr)


if __name__ == "__main__":
    main()
