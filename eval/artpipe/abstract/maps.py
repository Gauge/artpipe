"""Priority maps for "evaluate less": per image, where a reviewer should look first.

Each map is a float32 array at a fixed working size (long side WORK px), higher = look earlier. Maps:
  depth      Depth Anything V2 Small relative inverse depth (near = high), front to back
  subject    BiRefNet-lite salient-object alpha (the pipeline's cutout engine)
  sal_sr     spectral-residual saliency (Hou and Zhang 2007, numpy, no model)
  sal_fg     frequency-tuned saliency (Achanta 2009: Lab distance of a blurred pixel from the image mean)
  edges      Sobel gradient magnitude, box-blurred (detail density, tier 0)
  lap        absolute Laplacian of the grey image, blurred (fine detail)
  parts      small-part prior: flat-colour parts (16-colour Lab palette, connected components) scored by 1/sqrt(area)
  pose       DWPose hand, face and foot keypoint heat (zero when no figure is found)
  centre     Gaussian centre prior (baseline)

Usage: python -I maps.py --index INDEX.json --out MAPS_DIR --depth DIR --birefnet FILE [--dwpose-dir DIR] [--device cuda|cpu] [--threads 8]
INDEX.json is a list of {"id", "path"}; one npz per id is written (existing files are kept).
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[2] / "tools/artpipe"
if __name__ == "__main__":
    sys.path.insert(0, str(TOOLS))
    from startup_env import disable_reporting
    disable_reporting()

import numpy as np
from PIL import Image

WORK = 384


def work_size(w, h):
    s = WORK / max(w, h)
    return max(1, round(w * s)), max(1, round(h * s))


def norm01(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, 1), np.percentile(a, 99)
    return np.clip((a - lo) / (hi - lo + 1e-8), 0, 1)


def spectral_residual(grey):
    """Hou and Zhang (2007) spectral-residual saliency on a 64 px copy."""
    import cv2
    h, w = grey.shape
    g = cv2.resize(grey, (64, max(1, round(64 * h / w))) if w >= h else (max(1, round(64 * w / h)), 64), interpolation=cv2.INTER_AREA)
    f = np.fft.fft2(g)
    logamp, phase = np.log(np.abs(f) + 1e-8), np.angle(f)
    resid = logamp - cv2.blur(logamp, (3, 3))
    sal = np.abs(np.fft.ifft2(np.exp(resid + 1j * phase))) ** 2
    return cv2.resize(cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)


def palette_parts(lab, k=16):
    """Flat-colour parts: k-means palette in Lab, then connected components per palette colour. Returns labels and areas."""
    import cv2
    h, w = lab.shape[:2]
    data = cv2.GaussianBlur(lab, (3, 3), 0).reshape(-1, 3)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(17)
    _, lbl, _ = cv2.kmeans(data, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(h, w)
    seg = np.zeros((h, w), np.int32); nxt = 0
    for c in range(k):
        n, cc = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=4)
        m = cc > 0
        seg[m] = cc[m] - 1 + nxt; nxt += n - 1
    return seg, np.bincount(seg.ravel(), minlength=nxt)


def classic_maps(rgb, size):
    import cv2
    small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    out = {}
    out["sal_sr"] = norm01(cv2.GaussianBlur(spectral_residual(grey), (0, 0), 3))
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    out["sal_fg"] = norm01(np.linalg.norm(cv2.GaussianBlur(lab, (5, 5), 0) - lab.reshape(-1, 3).mean(0), axis=2))
    gx, gy = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    out["edges"] = norm01(cv2.blur(np.hypot(gx, gy), (9, 9)))
    out["lap"] = norm01(cv2.blur(np.abs(cv2.Laplacian(grey, cv2.CV_32F)), (9, 9)))
    seglab, area = palette_parts(lab)
    out["parts"] = norm01(cv2.blur((1.0 / np.sqrt(area[seglab])).astype(np.float32), (5, 5)))
    out["n_parts"] = np.int32(area.size)
    h, w = grey.shape
    yy, xx = np.mgrid[0:h, 0:w]
    out["centre"] = np.exp(-(((xx - w / 2) / (0.35 * w)) ** 2 + ((yy - h / 2) / (0.35 * h)) ** 2) / 2).astype(np.float32)
    return out


def subject_box(alpha, w0, h0):
    """Pixel box of the subject mask (original coordinates), or None when the mask is tiny or the whole frame."""
    m = alpha > 0.5
    if m.mean() < 0.02 or m.mean() > 0.9:
        return None
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return np.array([xs.min() * w0 / w, ys.min() * h0 / h, (xs.max() + 1) * w0 / w, (ys.max() + 1) * h0 / h], np.float32)


def pose_heat(dw, rgb, size, alpha=None):
    """Hands (91-132), face (23-90) and feet (17-22) of COCO-WholeBody keypoints, as Gaussian blobs.

    Stylised figures can escape the person detector; then the subject-mask box is tried and kept only when the body keypoints are
    confident (at least 8 of 17 above 0.4), so a non-figure subject yields no keypoints."""
    h0, w0 = rgb.shape[:2]
    w, h = size
    heat = np.zeros((h, w), np.float32)
    try:
        boxes = dw.people(rgb)
    except Exception:
        boxes = []
    fallback = False
    if not len(boxes) and alpha is not None:
        sb = subject_box(alpha, w0, h0)
        if sb is not None:
            boxes, fallback = [(sb, 0.0)], True
    kps = []
    for box, _score in list(boxes)[:4]:
        kp, cf = dw.keypoints(rgb, np.asarray(box, np.float32))
        if fallback and (cf[:17] > 0.4).sum() < 8:
            continue
        if True:
            kps.append(np.concatenate([kp, cf[:, None]], 1).tolist())
            for i in list(range(17, 133)):
                if cf[i] < 0.3:
                    continue
                x, y = kp[i][0] * w / w0, kp[i][1] * h / h0
                sig = 0.03 * max(w, h) if i >= 91 else 0.025 * max(w, h)
                y0, y1, x0, x1 = int(max(0, y - 3 * sig)), int(min(h, y + 3 * sig + 1)), int(max(0, x - 3 * sig)), int(min(w, x + 3 * sig + 1))
                if y1 <= y0 or x1 <= x0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig)))
    return heat, kps


def redo_pose(a):
    sys.path.insert(0, str(TOOLS))
    os.environ["ARTPIPE_EXTRA_MODELS"] = a.dwpose_dir
    import refpose
    dw = refpose.DWPose(threads=a.threads)
    n_kp = 0
    for it in json.loads(Path(a.index).read_text()):
        f = Path(a.out) / f"{it['id']}.npz"
        z = dict(np.load(f))
        rgb = np.asarray(Image.open(it["path"]).convert("RGB"))
        h, w = z["subject"].shape
        z["pose"], kps = pose_heat(dw, rgb, (w, h), z["subject"])
        z["keypoints"] = np.array(json.dumps(kps)); n_kp += bool(kps)
        np.savez_compressed(f, **z)
    print("redo-pose done; with keypoints:", n_kp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", required=True, help="Depth Anything V2 Small (transformers, safetensors) folder")
    ap.add_argument("--birefnet", required=True, help="birefnet.safetensors")
    ap.add_argument("--dwpose-dir", default=None, help="parent of models/detail with yolox_l.onnx and dw-ll_ucoco_384.onnx")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--redo-pose", action="store_true", help="recompute only pose and keypoints in existing files (CPU)")
    a = ap.parse_args()
    if a.redo_pose:
        return redo_pose(a)
    import torch, cv2
    torch.set_num_threads(a.threads); cv2.setNumThreads(a.threads)
    sys.path.insert(0, str(TOOLS))
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(a.depth, local_files_only=True)
    dmodel = AutoModelForDepthEstimation.from_pretrained(a.depth, local_files_only=True, use_safetensors=True).to(a.device).eval()
    from cutout_models import load_predictor
    biref, _ = load_predictor("birefnet", Path(a.birefnet), device=a.device)
    dw = None
    if a.dwpose_dir:
        os.environ["ARTPIPE_EXTRA_MODELS"] = a.dwpose_dir
        import refpose
        dw = refpose.DWPose(threads=a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(a.index).read_text())
    t0 = time.time(); timing = {"depth": 0.0, "subject": 0.0, "classic": 0.0, "pose": 0.0}
    for n, it in enumerate(items):
        dst = out / f"{it['id']}.npz"
        if dst.exists():
            continue
        rgb = np.asarray(Image.open(it["path"]).convert("RGB"))
        h0, w0 = rgb.shape[:2]
        size = work_size(w0, h0)
        res = {}
        t = time.time()
        with torch.inference_mode():
            inp = proc(images=Image.fromarray(rgb), return_tensors="pt").to(a.device)
            pd = dmodel(**inp).predicted_depth[0].float().cpu().numpy()
        res["depth"] = norm01(cv2.resize(pd, size, interpolation=cv2.INTER_LINEAR)); timing["depth"] += time.time() - t
        t = time.time()
        alpha = biref(rgb)
        res["subject"] = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA).astype(np.float32); timing["subject"] += time.time() - t
        t = time.time(); res.update(classic_maps(rgb, size)); timing["classic"] += time.time() - t
        kps = []
        if dw is not None:
            t = time.time(); res["pose"], kps = pose_heat(dw, rgb, size, res["subject"]); timing["pose"] += time.time() - t
        np.savez_compressed(dst, **res, keypoints=np.array(json.dumps(kps)), orig=np.array([w0, h0]))
        if n % 20 == 0:
            print(f"{n}/{len(items)} {time.time() - t0:.0f}s", {k: round(v, 1) for k, v in timing.items()}, flush=True)
    print("done", len(items), f"{time.time() - t0:.0f}s", {k: round(v, 1) for k, v in timing.items()})


if __name__ == "__main__":
    main()
