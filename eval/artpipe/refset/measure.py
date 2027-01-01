"""Measure a finished refset (refset.json) image by image, on the written pixels.

Per image:
- identity: DINOv3 ViT-L CLS cosine of the figure crop and the head crop against the canonical
  front (`body_front` / `head_front`) and against the original input reference.
- pose: MediaPipe pose (body, feet) and hand landmarks against the requested keypoints in
  refset.json. Body error is the mean joint distance over the shared figure height in pixels
  (no alignment: placement on the shared scale is part of the job). Hands are compared after a
  similarity alignment, over hand length. Back views take the better of the labelled and the
  side-swapped match, because MediaPipe assumes a subject facing the camera. `pck` is the share of
  joints within 5% of figure height (hands: 15% of hand length).
- facing: on side and three-quarter views the nose must sit on the side the camera convention
  says (yaw 45 and 90 face image-left, 270 and 315 image-right).
- cross-view (body group): eye, shoulder, hip, knee and ankle heights against body_front, the
  ground line and centre axis against the shared canvas, and the raw (pre-placement) figure
  height against body_front's. Fractions of the shared figure height.
- style: Qwen3-VL-4B yes/no probabilities for the style file's `checks`.

Run (optional staged dev setup):
  PY="env PYTHONPATH=$D/runtime/packages/quality2d $D/runtime/cli/bin/python"
  $PY eval/artpipe/refset/measure.py RUN/STEP/refset.json --input REF.png [--no-vlm] [--out OUT.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "eval/artpipe/quality2d"))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np

# MediaPipe pose landmark indices for the refrig keypoints we compare.
MP_BODY = {"nose": 0, "l_eye": 2, "r_eye": 5, "l_ear": 7, "r_ear": 8, "l_shoulder": 11, "r_shoulder": 12,
           "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16, "l_hip": 23, "r_hip": 24,
           "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28, "l_heel": 29, "r_heel": 30,
           "l_big_toe": 31, "r_big_toe": 32}
BODY18 = ("nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist",
          "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear")
FOOT6 = ("l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel")
# Joints whose image height is a guide line (the hips stand in for the crotch line).
LINES = {"eye": ("l_eye", "r_eye"), "shoulder": ("l_shoulder", "r_shoulder"), "hip": ("l_hip", "r_hip"),
         "knee": ("l_knee", "r_knee"), "ankle": ("l_ankle", "r_ankle")}
PCK_BODY, PCK_HAND = 0.05, 0.15
FACE_JOINTS = {"nose", "l_eye", "r_eye", "l_ear", "r_ear"}


def swap(name):
    return ("r_" + name[2:]) if name.startswith("l_") else ("l_" + name[2:]) if name.startswith("r_") else name


def requested_points(entry) -> dict:
    kp = entry.get("keypoints") or {}
    out = {}
    for n, p in zip(BODY18, kp.get("body", [])):
        out[n] = p
    for n, p in zip(FOOT6, kp.get("foot", [])):
        out[n] = p
    return out


def visible_joints(entry) -> set:
    """Joints a camera at this yaw can see: the far-side face points of a profile are hidden."""
    yaw = int(entry["camera"]["yaw"]) % 360
    names = set(MP_BODY)
    if yaw in (90, 45):        # left side toward the camera
        names -= {"r_eye", "r_ear"} if yaw == 90 else {"r_ear"}
    if yaw in (270, 315):
        names -= {"l_eye", "l_ear"} if yaw == 270 else {"l_ear"}
    if yaw in (135, 180, 225):
        names -= FACE_JOINTS
    return names


def body_error(detected: dict, requested: dict, joints: set, height_px: float, allow_swap: bool):
    def score(mapping):
        dists = []
        for n in joints:
            d, r = detected.get(mapping(n)), requested.get(n)
            if d is None or r is None:
                continue
            dists.append(math.hypot(d[0] - r[0], d[1] - r[1]) / height_px)
        return dists
    plain = score(lambda n: n)
    if not plain:
        return None
    best, swapped = plain, False
    if allow_swap:
        other = score(swap)
        if other and np.mean(other) < np.mean(plain):
            best, swapped = other, True
    return {"error": round(float(np.mean(best)), 4), "pck": round(float(np.mean([d <= PCK_BODY for d in best])), 3),
            "joints": len(best), "swapped": swapped}


def procrustes_error(detected, requested):
    """Similarity-aligned mean distance over the requested hand length (wrist to middle tip)."""
    a = np.asarray(detected, float)
    b = np.asarray(requested, float)
    ma, mb = a.mean(0), b.mean(0)
    a0, b0 = a - ma, b - mb
    u, s, vt = np.linalg.svd(a0.T @ b0)
    r = u @ vt
    if np.linalg.det(r) < 0:   # no reflection: a mirrored hand is a wrong hand
        u[:, -1] *= -1
        r = u @ vt
        s[-1] *= -1
    scale = s.sum() / max((a0 ** 2).sum(), 1e-9)
    aligned = a0 @ r * scale
    length = max(np.linalg.norm(b[12] - b[0]), 1e-6)
    d = np.linalg.norm(aligned - b0, axis=1) / length
    return {"error": round(float(d.mean()), 4), "pck": round(float((d <= PCK_HAND).mean()), 3)}


def flatten(img, colour=(230, 230, 230)):
    """RGB on a plain light grey backdrop: transparent pixels must not turn black for detectors."""
    from PIL import Image
    rgba = img.convert("RGBA")
    back = Image.new("RGBA", rgba.size, colour + (255,))
    back.alpha_composite(rgba)
    return back.convert("RGB")


class Detector:
    """DWPose whole-body joints for figures; MediaPipe hands for close-ups and faces for back views."""

    def __init__(self):
        import models
        import refpose
        self.lm = models.Landmarks()
        self.dw = refpose.DWPose()

    def detect(self, path):
        import mediapipe as mp
        from PIL import Image
        img = flatten(Image.open(path))
        rgb = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        import design_views
        _, mask, _ = design_views.extract_foreground(np.asarray(Image.open(path).convert("RGBA")))
        info = design_views.silhouette_info(mask)
        dw = self.dw(rgb, fallback_box=None if info["empty"] else info["bbox"])
        out = {"body": dw["body"], "dw_hands": {"l_hand": dw["l_hand"], "r_hand": dw["r_hand"]},
               "people": dw["people"], "hands": [], "faces": 0,
               "knees_hidden": knees_hidden(dw["body"], dw.get("conf", {}), mask),
               "hips_hidden": hips_hidden(dw.get("conf", {}))}
        hands = self.lm.hands.detect(frame)
        for marks, side in zip(hands.hand_landmarks, hands.handedness):
            h, w = rgb.shape[:2]
            out["hands"].append({"points": [(m.x * w, m.y * h) for m in marks], "score": side[0].score})
        out["faces"] = len(self.lm.faces.detect(frame).face_landmarks)
        return out


def facing(entry, det) -> dict | None:
    yaw = int(entry["camera"]["yaw"]) % 360
    want = {45: "left", 90: "left", 270: "right", 315: "right"}.get(yaw)
    if want is None or entry["camera"]["framing"] not in ("full_body", "head"):
        return None
    body = det["body"]
    nose = body.get("nose")
    ears = [body[n] for n in ("l_ear", "r_ear") if n in body]
    shoulders = [body[n] for n in ("l_shoulder", "r_shoulder") if n in body]
    ref = ears or shoulders
    if nose is None or not ref:
        return {"expected": want, "found": None, "ok": False}
    centre = float(np.mean([p[0] for p in ref]))
    found = "left" if nose[0] < centre else "right"
    return {"expected": want, "found": found, "ok": found == want}


def crops(path):
    from PIL import Image
    import design_views
    rgba = np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)
    cleaned, mask, _ = design_views.extract_foreground(rgba)
    figure = design_views._subject_crop_rgba(cleaned, mask)
    head = design_views._head_crop_rgba(cleaned, mask)
    return figure, head, mask


KNEE_MIN_CONF = 0.6     # DWPose knees under a floor-length gown: 0.46-0.59; visible knees score higher
KNEE_SKIRT_WIDTH = 0.3  # silhouette width at the knee row over figure height: gown 0.40-0.53, bare legs far less


def knees_hidden(body, conf, mask) -> dict | None:
    """Whether clothing hides the knees, so the knee guide line is a detector guess: low DWPose knee
    confidence, or the knee row lies inside a garment much wider than a pair of legs (a long skirt)."""
    knees = [n for n in ("l_knee", "r_knee") if n in body]
    c = [conf[n] for n in ("l_knee", "r_knee") if n in conf]
    ys, _ = np.nonzero(mask) if mask is not None else ((), ())
    if not len(ys):
        return None
    height = float(ys.max() - ys.min() + 1)
    width = None
    if knees:
        row = int(round(np.mean([body[n][1] for n in knees])))
        xs = np.nonzero(mask[min(max(row, 0), mask.shape[0] - 1)])[0]
        width = float(xs.max() - xs.min() + 1) / height if len(xs) else 0.0
    low = bool(c) and float(np.mean(c)) < KNEE_MIN_CONF
    wide = width is not None and width > KNEE_SKIRT_WIDTH
    return {"hidden": bool(not knees or low or wide), "conf": round(float(np.mean(c)), 3) if c else None,
            "width": None if width is None else round(width, 3)}


HIP_MIN_CONF = 0.6      # DWPose hips under a bodice and full skirt: 0.21-0.60 on 92 gown views, 0.45 on the front


def hips_hidden(conf) -> dict | None:
    """Whether clothing hides the hips, so the hip guide line is a detector guess. On a ball gown the
    hip line moved 0.025-0.037 of the figure height with tail length alone (same body, same skirt)."""
    c = [conf[n] for n in ("l_hip", "r_hip") if n in (conf or {})]
    if not c:
        return None
    return {"hidden": float(np.mean(c)) < HIP_MIN_CONF, "conf": round(float(np.mean(c)), 3)}


def lines_of(det_body) -> dict:
    out = {}
    for line, (a, b) in LINES.items():
        ys = [det_body[n][1] for n in (a, b) if n in det_body]
        if ys:
            out[line] = float(np.mean(ys))
    return out


def measure(doc_path: Path, input_path: Path | None, *, vlm=True, device="cpu", dino=True) -> dict:
    from PIL import Image
    import views as qviews

    doc = json.loads(doc_path.read_text())
    base = doc_path.parent
    entries = doc["images"]
    by_name = {e["name"]: e for e in entries}
    det = Detector()
    rows = {}
    for e in entries:
        path = base / e["file"]
        d = det.detect(path)
        row = {"name": e["name"], "group": e["group"], "file": str(path), "detections": {
            "body_joints": len(d["body"]), "hands": len(d["hands"]), "faces": d["faces"]}}
        cam = e["camera"]
        w, h = cam["size"]
        req = requested_points(e)
        framing = cam["framing"]
        if framing == "full_body" and req:
            height_px = h * 0.86
            joints = visible_joints(e) & set(req)
            yaw = int(cam["yaw"]) % 360
            row["pose"] = body_error(d["body"], req, joints, height_px, allow_swap=yaw in (135, 180, 225))
        if framing == "hand" and e.get("keypoints"):
            key = "l_hand" if e["keypoints"].get("l_hand") else "r_hand"
            if d["hands"]:
                best = min((procrustes_error(hd["points"], e["keypoints"][key]) for hd in d["hands"]),
                           key=lambda r: r["error"])
                row["pose"] = best
            else:
                row["pose"] = None
        row["facing"] = facing(e, d)
        row["_lines"] = lines_of(d["body"]) if framing == "full_body" else {}
        rows[e["name"]] = row
    # Cross-view consistency for the body group.
    front = by_name.get("body_front")
    if front:
        h = front["camera"]["size"][1]
        fig_h = h * 0.86
        ground = h * 0.95
        f_lines = rows["body_front"]["_lines"]
        f_raw = (front.get("placement") or {}).get("raw_height_px")
        for e in entries:
            if e.get("consistency") not in ("body", "rom") or e["camera"]["framing"] != "full_body":
                continue
            r = rows[e["name"]]
            pl = e.get("placement") or {}
            cv = {"ground_line": round(abs(pl.get("ground_y", ground) - ground) / fig_h, 4),
                  "center_axis": round(abs(pl.get("axis_x", e["camera"]["size"][0] / 2) - e["camera"]["size"][0] / 2) / fig_h, 4)}
            if e.get("consistency") == "body":
                if f_raw and pl.get("raw_height_px"):
                    cv["raw_height"] = round(abs(pl["raw_height_px"] - f_raw) / f_raw, 4)
                diffs = {k: round(abs(v - f_lines[k]) / fig_h, 4) for k, v in r["_lines"].items() if k in f_lines}
                cv["lines"] = diffs
                tol = doc["consistency"]["body"]["tolerance"]
                cv["eye_line_ok"] = diffs.get("eye", 0.0) <= tol["eye_line"] if "eye" in diffs else None
                rest = [v for k, v in diffs.items() if k != "eye"]
                cv["guide_lines_max"] = round(max(rest), 4) if rest else None
                cv["guide_lines_ok"] = (max(rest) <= tol["guide_lines"]) if rest else None
                cv["raw_height_ok"] = cv.get("raw_height", 0.0) <= tol["raw_height"]
            r["cross_view"] = cv
    for r in rows.values():
        r.pop("_lines", None)
    # Identity.
    if dino:
        names = list(by_name)
        figure_crops, head_crops = [], []
        for n in names:
            fig, head, _ = crops(base / by_name[n]["file"])
            figure_crops.append(fig)
            head_crops.append(head)
        extra = []
        if input_path is not None:
            fig, head, _ = crops(input_path)
            extra = [fig, head]
        emb = qviews.embed(figure_crops + head_crops + extra, device)
        n = len(names)
        fig_e, head_e = emb[:n], emb[n:2 * n]
        inp_fig, inp_head = (emb[2 * n], emb[2 * n + 1]) if extra else (None, None)
        idx = {nm: i for i, nm in enumerate(names)}
        for nm in names:
            i = idx[nm]
            ident = {}
            if "body_front" in idx:
                ident["body_vs_front"] = round(float(fig_e[i] @ fig_e[idx["body_front"]]), 4)
            if "head_front" in idx:
                ident["head_vs_head_front"] = round(float(head_e[i] @ head_e[idx["head_front"]]), 4)
            if inp_fig is not None:
                ident["body_vs_input"] = round(float(fig_e[i] @ inp_fig), 4)
                ident["head_vs_input"] = round(float(head_e[i] @ inp_head), 4)
            rows[nm]["identity"] = ident
    if vlm:
        import models
        judge = models.Judge(device="cuda" if device != "cpu" else "cpu")
        checks = doc["style"].get("checks", [])
        for e in entries:
            with Image.open(base / e["file"]) as im:
                ps = judge.ask(im, checks)
            rows[e["name"]]["style"] = {"p_yes": ps, "mean": round(float(np.mean(ps)), 4) if ps else None}
        if input_path is not None:
            with Image.open(input_path) as im:
                ps = judge.ask(im, checks)
            rows["_input"] = {"style": {"p_yes": ps, "mean": round(float(np.mean(ps)), 4)}}
        judge.close()
    return {"refset": str(doc_path), "input": str(input_path) if input_path else None, "images": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("refset", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    res = measure(a.refset, a.input, vlm=not a.no_vlm, device=a.device, dino=not a.no_dino)
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
