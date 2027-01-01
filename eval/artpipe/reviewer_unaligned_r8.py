"""Round 8: the unaligned reviewer set. The reference is a character's design image; the candidate is a separate render of the same
character in another pose, angle or crop (the Klein renders of round 6: 16 characters x 8 prompts), either left as it came out (clean)
or with one planted defect applied to the render itself. No pixel alignment with the reference exists, so a check cannot use it.

Plants (same kinds as the aligned set): proportions (legs +5/10/15% below the hips, torso +10/15%), pose (one arm rotated 34 deg about the
shoulder), hands (recoloured; removed), hair (hue or tone mottling), accents (the smallest distinct colour region hue-rotated).
A plant whose body part is not visible (no keypoints) is skipped: it is not applicable to that render.
Usage: python -I reviewer_unaligned_r8.py --home HOME --out DIR      (ARTPIPE_EXTRA_MODELS=parent of models/detail)
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image
import reviewer_tools_r7 as T  # noqa: E402


def rot_ab(lab, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    out = lab.copy(); out[..., 1] = lab[..., 1] * c - lab[..., 2] * s; out[..., 2] = lab[..., 1] * s + lab[..., 2] * c
    return out


def from_oklab(lab):
    M2i = np.linalg.inv(np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], np.float32))
    M1i = np.linalg.inv(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], np.float32))
    c = ((lab @ M2i.T) ** 3) @ M1i.T
    c = np.clip(c, 0, 1); c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)


def inpaint(rgb, mask):
    import cv2
    return cv2.inpaint(rgb, (mask * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)


def stretch_rows(rgb, a, b, f):
    """Rows [a, b) resized vertically by f; rows below shift; the canvas grows or shrinks with them (background colour pads)."""
    import cv2
    h, w = rgb.shape[:2]; mid = cv2.resize(rgb[a:b], (w, max(2, int(round((b - a) * f)))), interpolation=cv2.INTER_LANCZOS4)
    return np.concatenate([rgb[:a], mid, rgb[b:]], 0)


def keypoints(det, rgb):
    r = det(rgb, fallback_box=None)
    return r if r["people"] else None


def figure_height(mask):
    ys = np.nonzero(mask.any(1))[0]; return float(ys.max() - ys.min() + 1) if len(ys) else 1.0


def plants(det, rgb):
    """[(gate, id, severity, image)] for the plants applicable to this render."""
    p = keypoints(det, rgb)
    if p is None:
        return [], None
    b = p["body"]; mask = T.figure_mask(rgb); H = figure_height(mask); out = []
    hips = [b[n][1] for n in ("l_hip", "r_hip") if n in b]; sh = [b[n][1] for n in ("l_shoulder", "r_shoulder") if n in b]; an = [b[n][1] for n in ("l_ankle", "r_ankle") if n in b]
    if hips and an and (sum(an) / len(an) - sum(hips) / len(hips)) > 0.2 * H:
        a = int(sum(hips) / len(hips))
        for pct in (5, 10, 15):
            out.append(("proportions", f"legs_{pct:02d}", f"{pct}pct", stretch_rows(rgb, a, rgb.shape[0], 1 + pct / 100)))
    if hips and sh and (sum(hips) / len(hips) - sum(sh) / len(sh)) > 0.12 * H:
        a, c = int(sum(sh) / len(sh)), int(sum(hips) / len(hips))
        for pct in (10, 15):
            out.append(("proportions", f"torso_{pct:02d}", f"{pct}pct", stretch_rows(rgb, a, c, 1 + pct / 100)))
    import cv2
    for side in ("l", "r"):
        if all(n in b for n in (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")):
            s, e, w = (np.array(b[f"{side}_{n}"]) for n in ("shoulder", "elbow", "wrist"))
            if np.linalg.norm(w - s) > 0.15 * H:
                cap = np.zeros(mask.shape, np.uint8)
                cv2.line(cap, tuple(int(v) for v in s), tuple(int(v) for v in e), 255, int(0.07 * H)); cv2.line(cap, tuple(int(v) for v in e), tuple(int(v) for v in w), 255, int(0.06 * H))
                arm = (cap > 0) & mask
                if arm.sum() > 200:
                    M = cv2.getRotationMatrix2D((float(s[0]), float(s[1])), 34, 1.0)
                    rot_px = cv2.warpAffine(rgb, M, rgb.shape[1::-1], flags=cv2.INTER_LINEAR); rot_m = cv2.warpAffine(arm.astype(np.uint8), M, rgb.shape[1::-1]) > 0
                    base = inpaint(rgb, arm | cv2.dilate(arm.astype(np.uint8), np.ones((5, 5)), iterations=1).astype(bool)); base[rot_m] = rot_px[rot_m]
                    out.append(("pose", "arm_moved", "34deg", base)); break
    lab = T.oklab(rgb)
    for key, wr in (("l_hand", "l_wrist"), ("r_hand", "r_wrist")):
        bx = T.box_around(p[key], 18, rgb.shape) if p.get(key) else (T.box_around([b[wr]], 0.06 * H, rgb.shape) if wr in b else None)
        if bx:
            x0, y0, x1, y1 = bx; m = np.zeros(mask.shape, bool); m[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
            if m.sum() > 150:
                rc = lab.copy(); rc[m] = rot_ab(lab[m], 100); out.append(("hands", "hands_recoloured", "100deg", from_oklab(rc)))
                out.append(("hands", "hands_removed", "inpaint", inpaint(rgb, m))); break
    if "nose" in b:
        r = 0.09 * H; cx, cy = b["nose"]; x0, x1 = int(cx - 1.2 * r), int(cx + 1.2 * r); y0, y1 = int(max(0, cy - 2.0 * r)), int(cy - 0.2 * r)
        m = np.zeros(mask.shape, bool); m[max(0, y0):y1, max(0, x0):x1] = mask[max(0, y0):y1, max(0, x0):x1]
        if m.sum() > 200:
            ref = np.median(lab[m], 0); m &= (np.sqrt(((lab - ref) ** 2).sum(-1)) < 0.18)
            if m.sum() > 150:
                rng = np.random.default_rng(3)
                for name, ch, amp in (("hair_mottled_hue", (1, 2), 0.09), ("hair_mottled_tone", (0,), 0.14)):
                    noise = cv2.GaussianBlur(rng.normal(0, 1, rgb.shape[:2]).astype(np.float32), (0, 0), 0.012 * H); noise = noise / (noise.std() + 1e-6) * amp
                    lab2 = lab.copy()
                    for c in ch:
                        lab2[..., c] = lab[..., c] + np.where(m, noise, 0)
                    out.append(("hair", name, name.split("_")[-1], from_oklab(lab2)))
    fg = lab[mask]
    if len(fg) > 5000:
        km = cv2.kmeans(fg[::7].astype(np.float32), 6, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 2, cv2.KMEANS_PP_CENTERS)
        cent = km[2]; d = ((lab[..., None, :] - cent) ** 2).sum(-1); lbl = d.argmin(-1); share = [(lbl[mask] == k).mean() for k in range(6)]
        cand = [k for k in range(6) if 0.004 <= share[k] <= 0.08]
        if cand:
            k = min(cand, key=lambda k: share[k]); m = mask & (lbl == k); lab2 = lab.copy(); lab2[m] = rot_ab(lab[m], 140)
            out.append(("accents", "accents_changed", "140deg", from_oklab(lab2)))
    return out, p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--home", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    import refpose
    det = refpose.DWPose(threads=8); home = Path(a.home); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    V = home / "data/artpipe/validation/chars"; cases = {c["id"]: c for c in json.loads((V / "manifest.json").read_text())["cases"]}
    subjects = sorted({l.strip().split("/")[-2].rsplit("__", 1)[0] for f in ("confirm_list.txt", "ident_list.txt") for l in (home / "output/tuning/r6" / f).read_text().splitlines()})
    jobs = []
    for f in ("ident_list.txt", "confirm_list.txt"):
        for l in (home / "output/tuning/r6" / f).read_text().splitlines():
            path = Path(l.strip()); subj, cond = path.parent.name.rsplit("__", 1)
            ref = home / "output/tuning/r5/consistency/inputs" / f"{subj}.png"
            if not ref.is_file():
                print("no ref", subj); continue
            ci = subjects.index(subj); style = cases[subj]["style"] if subj in cases else ""
            rgb = np.asarray(Image.open(path).convert("RGB"))
            base = {"set": "unaligned", "subject": subj, "cond": cond, "case_idx": ci, "style": style, "ref": str(ref)}
            jobs.append({**base, "id": f"{subj}:{cond}:clean", "label": "clean", "gate": "clean", "severity": "", "cand": str(path)})
            try:
                ps, _ = plants(det, rgb)
            except Exception as e:
                print("plant fail", subj, cond, type(e).__name__, str(e)[:80]); ps = []
            for gate, pid, sev, img in ps:
                q = out / f"{subj}__{cond}__{pid}.png"; Image.fromarray(img).save(q)
                jobs.append({**base, "id": f"{subj}:{cond}:{pid}", "label": "bad", "gate": gate, "severity": sev, "cand": str(q)})
            print(subj, cond, len(ps), flush=True)
    (out / "jobs.json").write_text(json.dumps(jobs))
    import collections; print(collections.Counter((j["label"], j["gate"]) for j in jobs))


if __name__ == "__main__":
    main()
