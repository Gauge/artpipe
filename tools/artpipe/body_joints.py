"""SAM 3D Body joint estimation engine for `keypoints.py` (one pass per SAM 3 person mask).

Runs ComfyUI's native `SAM3DBody` model (`sam_3d_body_dinov3_int8_convrot.safetensors`, zero pickles) in an
isolated `ml_python -I` subprocess under the shared GPU broker (`free=None`, `<4 GB` host RAM). For every
detected person, computes:
- 2D joint coordinates (`x`, `y`) — NEVER moved even when outside the figure's mask;
- 3D camera-space depth (`z`, meters) and `depth_order` (0 = nearest joint to camera);
- `seen` / `visibility` ("seen" | "covered") and `covered_reason` ("outside_mask" | "self_occluded" | "out_of_frame");
- `certainty` / `confidence` from a mirrored consistency pass, `guessed` flag, and `guessed_limbs`;
- `facing` ("front" | "back" | "side") and orientation-invariant 3D/2D `side_check` (works upright and lying);
- `outside_mask_joints` listing every body joint outside the person's own SAM 3 mask.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

SAM3D_BODY_REL = Path("detection/sam-3d-body-dinov3/sam_3d_body_dinov3_int8_convrot.safetensors")
LOCK = "tools/artpipe/capabilities/keypoints/body.lock.json"
SAM3D_VRAM_MIB = 4096
SAM3D_RAM_MIB = 3840
FORBIDDEN_SUFFIXES = frozenset({".pt", ".pth", ".bin", ".ckpt", ".pkl", ".pickle"})

# Exact MHR70 keypoint indices -> Artpipe COCO-WholeBody joint names.
MHR70_BODY: dict[str, int] = {
    "nose": 0,
    "l_eye": 1,
    "r_eye": 2,
    "l_ear": 3,
    "r_ear": 4,
    "l_shoulder": 5,
    "r_shoulder": 6,
    "l_elbow": 7,
    "r_elbow": 8,
    "l_wrist": 62,
    "r_wrist": 41,
    "l_hip": 9,
    "r_hip": 10,
    "l_knee": 11,
    "r_knee": 12,
    "l_ankle": 13,
    "r_ankle": 14,
    "l_big_toe": 15,
    "l_small_toe": 16,
    "l_heel": 17,
    "r_big_toe": 18,
    "r_small_toe": 19,
    "r_heel": 20,
    "neck": 69,
}

_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_HAND_R_IDX = (41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37)
_HAND_L_IDX = (62, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58)


def _hand_map(side: str, indices: tuple[int, ...]) -> dict[str, int]:
    out = {f"{side}_hand_wrist": indices[0]}
    for fi, finger in enumerate(_FINGERS):
        for j in range(4):
            out[f"{side}_{finger}_{j + 1}"] = indices[1 + 4 * fi + j]
    return out


MHR70_HAND_L = _hand_map("l", _HAND_L_IDX)
MHR70_HAND_R = _hand_map("r", _HAND_R_IDX)

CORE_BODY_NAMES = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
)

LIMB_CHAINS: dict[str, tuple[str, ...]] = {
    "l_arm": ("l_shoulder", "l_elbow", "l_wrist"),
    "r_arm": ("r_shoulder", "r_elbow", "r_wrist"),
    "l_leg": ("l_hip", "l_knee", "l_ankle"),
    "r_leg": ("r_hip", "r_knee", "r_ankle"),
}

MIRROR_SCALE = 0.045
SELF_OCCLUDE_MARGIN_M = 0.12
MIN_PERSON_SHARE = 0.002


def _comfy_roots() -> list[Path]:
    roots: list[Path] = []
    if env_home := os.environ.get("ARTPIPE_HOME"):
        roots.append(Path(env_home) / "comfyui")
    try:
        from paths import runtime_home
        rh = Path(runtime_home) / "comfyui"
        if rh not in roots:
            roots.append(rh)
    except Exception:
        pass
    local = Path(__file__).resolve().parents[2] / "comfyui"
    if local not in roots:
        roots.append(local)
    return roots


def find_comfy_root() -> Path | None:
    for r in _comfy_roots():
        if all((r / leaf).is_file() for leaf in ("comfy/ldm/sam3d_body/model/model.py", "comfy_extras/sam3d_body/utils.py")):
            return r
    return None


def find_sam3d_body_weights(explicit: str | Path | None = None) -> Path | None:
    """Locate `sam_3d_body_dinov3_int8_convrot.safetensors`; rejects pickle checkpoints."""
    cands: list[Path] = []
    if explicit is not None:
        cands.append(Path(explicit))
    else:
        for r in _comfy_roots():
            cands.append(r / "models" / SAM3D_BODY_REL)
            cands.append(r.parent / "models" / SAM3D_BODY_REL)
    for cand in cands:
        if cand.suffix.lower() in FORBIDDEN_SUFFIXES:
            raise ValueError(f"Refusing pickle checkpoint {cand.name}; body_joints loads .safetensors only")
        if cand.is_file() and cand.suffix.lower() == ".safetensors":
            return cand
    return None


def verify_weights(path):
    from model_records import lock_rows
    from step_cache import sha

    pin, = lock_rows(LOCK)
    if path.suffix.lower() != ".safetensors" or path.stat().st_size != pin["bytes"] or sha(path) != pin["sha256"]:
        raise ValueError(f"SAM 3D Body weights do not match the safetensors pin: {path}")


def _swap_lr_name(name: str) -> str:
    if name.startswith("l_"):
        return "r_" + name[2:]
    if name.startswith("r_"):
        return "l_" + name[2:]
    return name


def _mesh_zbuffer(vertices, cam_t, focal: float, h: int, w: int, stride: int = 4):
    """Project 3D MHR mesh vertices into a coarse `(h//stride, w//stride)` minimum-Z buffer."""
    import numpy as np
    from scipy import ndimage

    if vertices is None or cam_t is None or not focal:
        return None
    verts = np.asarray(vertices, dtype=np.float32).reshape(-1, 3)
    ct = np.asarray(cam_t, dtype=np.float32).reshape(3)
    pts = verts + ct[None, :]
    z = pts[:, 2]
    valid = np.isfinite(pts).all(axis=1) & (z > 1e-4)
    if not np.any(valid):
        return None
    pts, z = pts[valid], z[valid]
    u = (pts[:, 0] * focal / z) + w * 0.5
    v = (pts[:, 1] * focal / z) + h * 0.5
    gh, gw = max(1, (h + stride - 1) // stride), max(1, (w + stride - 1) // stride)
    inside = (0 <= u) & (u < w) & (0 <= v) & (v < h)
    ui = (u[inside] / stride).astype(np.int32)
    vi = (v[inside] / stride).astype(np.int32)
    zbuf = np.full((gh, gw), np.inf, dtype=np.float32)
    np.minimum.at(zbuf, (vi, ui), z[inside])
    # 3x3 minimum filter bridges tiny gaps between sparse projected vertices.
    filled = ndimage.minimum_filter(zbuf, size=3, mode="nearest")
    return filled, stride


def analyze_person_pose(
    kp2d,
    kp3d,
    cam_t,
    focal: float,
    box: list[float],
    image_size: tuple[int, int],
    *,
    kp2d_mirror=None,
    vertices=None,
    person_mask=None,
    parts: tuple[str, ...] = ("body", "hands", "face"),
    found_by: str = "sam3",
    det_score: float = 1.0,
) -> dict:
    """Turn one person's MHR70 2D/3D predictions into a rich `artpipe.keypoints/1` subject dict.

    Pure NumPy/SciPy (CPU-testable without weights). Never moves joints outside `person_mask`; reports them.
    """
    import numpy as np

    w, h = int(image_size[0]), int(image_size[1])
    kp2 = np.asarray(kp2d, dtype=np.float32)
    kp3 = np.asarray(kp3d, dtype=np.float32)
    ct = np.asarray(cam_t, dtype=np.float32).reshape(3)
    kp2_m = np.asarray(kp2d_mirror, dtype=np.float32) if kp2d_mirror is not None else None
    mask_b = np.asarray(person_mask, dtype=bool) if person_mask is not None else None
    if mask_b is not None and mask_b.shape != (h, w):
        mask_b = None

    zbuf_info = _mesh_zbuffer(vertices, ct, float(focal), h, w) if vertices is not None else None
    box_size = max(1.0, float(max(box[2] - box[0], box[3] - box[1])))

    index_map = dict(MHR70_BODY)
    if "hands" in parts:
        index_map.update(MHR70_HAND_L)
        index_map.update(MHR70_HAND_R)

    raw_entries: dict[str, dict] = {}
    for name, idx in index_map.items():
        if idx >= len(kp2) or not np.isfinite(kp2[idx]).all() or not np.isfinite(kp3[idx]).all():
            continue
        x, y = float(kp2[idx, 0]), float(kp2[idx, 1])
        z_cam = float(kp3[idx, 2] + ct[2])
        in_frame = (0.0 <= x < w) and (0.0 <= y < h)
        ix, iy = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
        in_mask = bool(mask_b[iy, ix]) if (mask_b is not None and in_frame) else (False if not in_frame else None)

        self_occ = False
        if zbuf_info is not None and in_frame:
            zbuf, stride = zbuf_info
            gz = float(zbuf[min(zbuf.shape[0] - 1, iy // stride), min(zbuf.shape[1] - 1, ix // stride)])
            if np.isfinite(gz) and (z_cam - gz) > SELF_OCCLUDE_MARGIN_M:
                self_occ = True

        if not in_frame:
            seen, cov_reason = False, "out_of_frame"
        elif in_mask is False:
            seen, cov_reason = False, "outside_mask"
        elif self_occ:
            seen, cov_reason = False, "self_occluded"
        else:
            seen, cov_reason = True, None

        moved_norm = 0.0
        if kp2_m is not None:
            swap_name = _swap_lr_name(name)
            m_idx = index_map.get(swap_name, idx)
            if m_idx < len(kp2_m) and np.isfinite(kp2_m[m_idx]).all():
                # kp2_m is on the horizontally flipped image; mirror x back to original coordinates.
                mx, my = float(w - kp2_m[m_idx, 0]), float(kp2_m[m_idx, 1])
                moved_norm = float(np.hypot(x - mx, y - my)) / box_size

        base_cert = 1.0 / (1.0 + (moved_norm / MIRROR_SCALE) ** 2) if kp2_m is not None else 0.85
        certainty = round(float(np.clip(base_cert * (1.0 if seen else 0.82), 0.05, 0.99)), 3)
        guessed = (not seen) or (kp2_m is not None and moved_norm > 0.05)

        raw_entries[name] = {
            "x": round(x, 1),
            "y": round(y, 1),
            "z": round(z_cam, 4),
            "seen": seen,
            "visibility": "seen" if seen else "covered",
            "covered_reason": cov_reason,
            "in_mask": in_mask,
            "confidence": certainty,
            "certainty": certainty,
            "guessed": guessed,
            "source": "sam3d_body",
        }

    # Add pelvis midpoint if both hips exist and body was requested.
    if "body" in parts and "l_hip" in raw_entries and "r_hip" in raw_entries:
        lh, rh = raw_entries["l_hip"], raw_entries["r_hip"]
        px, py = (lh["x"] + rh["x"]) / 2.0, (lh["y"] + rh["y"]) / 2.0
        pz = (lh["z"] + rh["z"]) / 2.0
        in_f = (0.0 <= px < w) and (0.0 <= py < h)
        in_m = bool(mask_b[min(h - 1, round(py)), min(w - 1, round(px))]) if (mask_b is not None and in_f) else (False if not in_f else None)
        p_seen = in_f and (in_m is not False) and (lh["seen"] or rh["seen"])
        p_cert = round(min(lh["certainty"], rh["certainty"]), 3)
        raw_entries["pelvis"] = {
            "x": round(px, 1),
            "y": round(py, 1),
            "z": round(pz, 4),
            "seen": p_seen,
            "visibility": "seen" if p_seen else "covered",
            "covered_reason": None if p_seen else ("out_of_frame" if not in_f else ("outside_mask" if in_m is False else "self_occluded")),
            "in_mask": in_m,
            "confidence": p_cert,
            "certainty": p_cert,
            "guessed": not p_seen,
            "source": "between",
        }

    # Assign depth_order across all joints of this person (0 = nearest to camera).
    ordered_by_z = sorted(raw_entries.keys(), key=lambda n: (raw_entries[n]["z"], n))
    for rank, n in enumerate(ordered_by_z):
        raw_entries[n]["depth_order"] = rank

    # Orientation-invariant 3D facing & left/right consistency check (handles upright, tilted, and lying!).
    facing = "unknown"
    left_right_ok = None
    torso_nz = 0.0
    if all(i < len(kp3) for i in (5, 6, 9, 10, 69)):
        ls3, rs3 = kp3[5], kp3[6]
        lh3, rh3 = kp3[9], kp3[10]
        neck3 = kp3[69]
        pelvis3 = 0.5 * (lh3 + rh3)
        s_vec = ls3 - rs3      # subject right -> subject left
        d_vec = pelvis3 - neck3
        normal = np.cross(d_vec, s_vec)
        n_norm = float(np.linalg.norm(normal))
        if n_norm > 1e-5:
            torso_nz = float(normal[2] / n_norm)
        nose_dz = float(kp3[0, 2] - 0.5 * (ls3[2] + rs3[2]))
        if torso_nz >= 0.25 or (abs(torso_nz) < 0.25 and nose_dz > 0.04):
            facing = "back"
        elif torso_nz <= -0.25 or (abs(torso_nz) < 0.25 and nose_dz < -0.04):
            facing = "front"
        else:
            facing = "side"
        # Orientation-invariant 2D cross product check: sign(d2 x s2) must match sign(torso_nz) on front/back views.
        if facing in ("front", "back") and all(k in raw_entries for k in ("l_shoulder", "r_shoulder", "neck", "pelvis")):
            ls2 = np.array([raw_entries["l_shoulder"]["x"], raw_entries["l_shoulder"]["y"]])
            rs2 = np.array([raw_entries["r_shoulder"]["x"], raw_entries["r_shoulder"]["y"]])
            n2 = np.array([raw_entries["neck"]["x"], raw_entries["neck"]["y"]])
            p2 = np.array([raw_entries["pelvis"]["x"], raw_entries["pelvis"]["y"]])
            d2 = p2 - n2
            s2 = ls2 - rs2
            cross2d = float(d2[0] * s2[1] - d2[1] * s2[0])
            left_right_ok = (cross2d > 0.0) if facing == "back" else (cross2d < 0.0)

    # Mirror-pass L/R side agreement across body pairs.
    votes: list[bool] = []
    if kp2_m is not None:
        for stem in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            li, ri = MHR70_BODY[f"l_{stem}"], MHR70_BODY[f"r_{stem}"]
            if li < len(kp2) and ri < len(kp2) and li < len(kp2_m) and ri < len(kp2_m):
                l_orig, r_orig = kp2[li], kp2[ri]
                l_from_m = np.array([w - kp2_m[ri, 0], kp2_m[ri, 1]])
                r_from_m = np.array([w - kp2_m[li, 0], kp2_m[li, 1]])
                same = float(np.linalg.norm(l_orig - l_from_m) + np.linalg.norm(r_orig - r_from_m))
                cross = float(np.linalg.norm(l_orig - r_from_m) + np.linalg.norm(r_orig - l_from_m))
                votes.append(same <= cross)
    mirror_side_ag = float(np.mean(votes)) if votes else 1.0

    # Guessed limbs & outside-mask report (joints are NEVER moved).
    guessed_limbs: list[dict] = []
    for limb_name, chain in LIMB_CHAINS.items():
        distal = [j for j in chain[1:] if j in raw_entries]
        bad = [j for j in distal if raw_entries[j]["guessed"] or not raw_entries[j]["seen"]]
        if bad:
            reasons = sorted({raw_entries[j]["covered_reason"] or "low_mirror_agreement" for j in bad})
            guessed_limbs.append({"limb": limb_name, "joints": bad, "reasons": reasons})

    outside_mask_joints = sorted(
        n for n, p in raw_entries.items() if p.get("covered_reason") == "outside_mask"
    )
    covered_joints = sorted(
        n for n, p in raw_entries.items() if not p["seen"]
    )
    core_confs = [raw_entries[n]["certainty"] for n in CORE_BODY_NAMES if n in raw_entries]
    body_conf = round(float(sum(core_confs) / max(1, len(core_confs))), 3)
    if "body" not in parts:
        raw_entries = {n: p for n, p in raw_entries.items() if n not in MHR70_BODY}
        outside_mask_joints = [n for n in outside_mask_joints if n in raw_entries]
        covered_joints = [n for n in covered_joints if n in raw_entries]

    return {
        "kind": "person",
        "engine": "sam3d_body",
        "box": [round(float(v), 1) for v in box],
        "score": round(float(det_score), 3),
        "found_by": found_by,
        "facing": facing,
        "side_check": {
            "facing": facing,
            "left_right_ok": left_right_ok,
            "torso_normal_z": round(torso_nz, 3),
            "mirror_side_agreement": round(mirror_side_ag, 3),
        },
        "body_confidence": body_conf,
        "side_agreement": round(mirror_side_ag, 3),
        "guessed_limbs": guessed_limbs,
        "covered_joints": covered_joints,
        "outside_mask_joints": outside_mask_joints,
        "points": raw_entries,
    }


def _find_people_sam3(image_path: Path, *, priority: int = 1, threshold: float = 0.30) -> list[dict]:
    """Use SAM 3 (`phrases=['person']`, `instances=True`) to get every person's mask and box."""
    import numpy as np
    from PIL import Image
    import segment

    with Image.open(image_path) as im:
        w, h = im.size
    total_px = w * h
    with tempfile.TemporaryDirectory(prefix="bodyjoints-sam3-") as tmp:
        tmp_dir = Path(tmp)
        docs = segment.segment_batch(
            [{"image": str(image_path), "out": str(tmp_dir), "parts": {"person": {"phrases": ["person", "human figure"]}}}],
            engine="sam3", threshold=threshold, mask_mode="soft", overlap="allow",
            clip_foreground="none", instances=True, priority=priority,
        )
        cands: list[dict] = []
        for part in docs[0].get("parts", []):
            if not part.get("found"):
                continue
            insts = part.get("instances") or [{"mask": part["mask"], "score": part.get("confidence")}]
            for inst in insts:
                mrel = inst["mask"] if isinstance(inst, dict) else inst
                sc = float(inst.get("score") or part.get("confidence") or 0.5) if isinstance(inst, dict) else float(part.get("confidence") or 0.5)
                with Image.open(tmp_dir / mrel) as mim:
                    mb = np.asarray(mim.convert("L")) > 127
                area = int(np.count_nonzero(mb))
                if area < MIN_PERSON_SHARE * total_px:
                    continue
                ys, xs = np.nonzero(mb)
                box = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
                cands.append({"box": box, "mask": mb, "score": sc, "area": area})
        # Deduplicate overlapping person instances (IoU >= 0.70), keeping higher score.
        kept: list[dict] = []
        for c in sorted(cands, key=lambda x: -x["score"]):
            dup = False
            for k in kept:
                inter = int(np.count_nonzero(c["mask"] & k["mask"]))
                union = int(np.count_nonzero(c["mask"] | k["mask"]))
                if union > 0 and (inter / union) >= 0.70:
                    dup = True
                    break
            if not dup:
                kept.append(c)
        kept.sort(key=lambda x: x["box"][0])
        return kept


def _run_sam3d_subprocess(
    image_path: Path,
    people: list[dict],
    weights_path: Path,
    comfy_root: Path,
    *,
    parts: tuple[str, ...],
    priority: int = 1,
    device: str = "auto",
) -> list[dict]:
    """Run SAM 3D Body in an isolated `ml_python -I` subprocess, ONE PASS PER PERSON (plus mirror pass)."""
    import numpy as np
    import segment
    import worker_run

    with tempfile.TemporaryDirectory(prefix="bodyjoints-sam3d-") as tmp:
        out_dir = Path(tmp)
        mask_files: list[str | None] = []
        for idx, p in enumerate(people):
            if p.get("mask") is not None:
                mp = out_dir / f"mask_{idx:02d}.npy"
                np.save(mp, np.asarray(p["mask"], dtype=np.uint8))
                mask_files.append(str(mp))
            else:
                mask_files.append(None)
        job_path = out_dir / "job.json"
        job_path.write_text(json.dumps({
            "image": str(image_path),
            "weights": str(weights_path),
            "comfy_root": str(comfy_root),
            "boxes": [p["box"] for p in people],
            "masks": mask_files,
            "run_hands": "hands" in parts,
            "out": str(out_dir),
            "priority": int(priority),
            "device": str(device),
        }), encoding="utf-8")
        env = segment._worker_env()
        worker_run.run([str(segment.ml_python()), "-I", str(Path(__file__).resolve()), str(job_path)], env, "sam3d_body")
        meta = json.loads((out_dir / "sam3d.json").read_text(encoding="utf-8"))
        out_people = []
        for idx in range(len(people)):
            raw = np.load(out_dir / f"person_{idx:02d}.npz", allow_pickle=False)
            out_people.append({
                "kp2d": raw["kp2d"],
                "kp3d": raw["kp3d"],
                "cam_t": raw["cam_t"],
                "focal": float(raw["focal"]),
                "kp2d_mirror": raw["kp2d_mirror"] if "kp2d_mirror" in raw else None,
                "vertices": raw["vertices"] if "vertices" in raw else None,
                "meta": meta,
            })
        return out_people


def detect_people(
    rgb,
    *,
    box=None,
    mask=None,
    parts: tuple[str, ...] = ("body", "hands", "face"),
    priority: int = 1,
    person_finder=None,
    pose_runner=None,
    weights_path: str | Path | None = None,
    min_confidence: float = 0.3,
) -> list[dict]:
    """Detect all people via SAM 3 masks and estimate 3D/2D joints with SAM 3D Body (one pass per person)."""
    import numpy as np
    from PIL import Image

    rgb_arr = np.asarray(rgb, dtype=np.uint8)
    h, w = rgb_arr.shape[:2]
    wpath, croot = None, None
    if pose_runner is None:
        from keypoints import _has_gpu_card

        wpath, croot = find_sam3d_body_weights(weights_path), find_comfy_root()
        if wpath is None or croot is None:
            raise FileNotFoundError("SAM 3D Body needs the pinned weights (./art install keypoints with engine=sam3d_body) and a ComfyUI checkout with sam3d_body support.")
        if not _has_gpu_card():
            raise RuntimeError("SAM 3D Body needs a CUDA card; use engine=dwpose on CPU.")
    with tempfile.TemporaryDirectory(prefix="bodyjoints-src-") as tmp:
        img_path = Path(tmp) / "source.png"
        Image.fromarray(rgb_arr).save(img_path)

        if box is not None or mask is not None:
            mb = np.asarray(mask, dtype=bool) if mask is not None else None
            if box is None and mb is not None and not mb.any():
                return []
            if box is None and mb is not None and mb.any():
                ys, xs = np.nonzero(mb)
                b = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
            else:
                b = [float(v) for v in box]
            people = [{"box": b, "mask": mb, "score": 1.0, "found_by": "caller"}]
        else:
            finder = person_finder or (lambda p: _find_people_sam3(p, priority=priority))
            people = [{**row, "found_by": row.get("found_by") or "sam3"} for row in finder(img_path)]
            if not people:
                return []

        if pose_runner is not None:
            raw_poses = pose_runner(img_path, people)
        else:
            raw_poses = _run_sam3d_subprocess(img_path, people, wpath, croot, parts=parts, priority=priority)

        if len(raw_poses) != len(people):
            raise RuntimeError("SAM 3D Body returned the wrong number of poses")
        subjects: list[dict] = []
        for person, pose in zip(people, raw_poses):
            subject = analyze_person_pose(
                pose["kp2d"],
                pose["kp3d"],
                pose["cam_t"],
                pose["focal"],
                person["box"],
                (w, h),
                kp2d_mirror=pose.get("kp2d_mirror"),
                vertices=pose.get("vertices"),
                person_mask=person.get("mask"),
                parts=parts,
                found_by=person.get("found_by", "sam3"),
                det_score=float(person.get("score", 1.0)),
            )
            points = subject["points"]
            subject["points"] = {name: p for name, p in points.items() if p["confidence"] >= min_confidence}
            if person.get("name"):
                subject["figure"] = str(person["name"])
            if person.get("id"):
                subject["figure_id"] = str(person["id"])
            subjects.append(subject)
        return subjects


# -- isolated GPU worker (`python -I tools/artpipe/body_joints.py job.json`) ----------------------

def _comfy_last(comfy_root) -> None:
    """ComfyUI has a `main.py` and an `execution.py` too. The lease imports ours by those names, and ComfyUI's own would read this worker's arguments."""
    root = str(comfy_root)
    sys.path[:] = [p for p in sys.path if p != root] + [root]


def _worker_main(job_file: str) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    _comfy_last(job["comfy_root"])

    import resource
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from broker_runner import Cancelled, gpu
    from host_info import worker_card
    from worker_run import deadline, progress

    verify_weights(Path(job["weights"]))
    device = worker_card(torch, job.get("device", "auto"))
    if not str(device).startswith("cuda"):
        raise RuntimeError("SAM 3D Body needs a CUDA card; use engine=dwpose on CPU.")

    lease_job = {
        "model": "sam3d_body",
        "transient": True,
        "any_server": True,
        "task": "body_joints:sam3d:" + hashlib.sha256(job["image"].encode()).hexdigest()[:12],
        "resources": {"vram_mib": SAM3D_VRAM_MIB, "ram_mib": SAM3D_RAM_MIB, "source": "measured_body_joints", "hard_limit": True},
    }
    with gpu(lease_job, int(job.get("priority", 1)), None) as (_, heartbeat, cancelled, _), deadline(120, "SAM 3D Body"):
        import comfy.model_management
        import comfy.model_patcher
        import comfy.ops
        import comfy.storage
        import comfy.utils
        from comfy.ldm.sam3d_body.model.model import SAM3DBody
        from comfy_extras.sam3d_body.utils import run_batched_single_chunk

        with Image.open(job["image"]) as im:
            rgb_np = np.array(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8, copy=True)
        h, w = rgb_np.shape[:2]
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb_np))
        rgb_flip_t = torch.from_numpy(np.ascontiguousarray(rgb_np[:, ::-1]).copy())

        sd = comfy.utils.load_torch_file(job["weights"], safe_load=True)
        sd = {k.replace(".layers.0.0.", ".layers.0."): v for k, v in sd.items()}
        load_device = comfy.model_management.get_torch_device()
        weight_dtype = comfy.utils.weight_dtype(sd)
        torch_dtype = comfy.model_management.unet_dtype(device=load_device, model_params=-1, weight_dtype=weight_dtype)
        if torch_dtype == torch.float16 and any(v.dtype == torch.bfloat16 for v in sd.values()):
            # Quantized INT8+BF16 checkpoints store backbone weights in bf16; setting
            # backbone_dtype=bfloat16 lets SAM3DBody promote embeddings back to fp32
            # for decoder/MHR (addmm_sparse_cuda requires fp32, not bf16).
            torch_dtype = torch.bfloat16
        manual_cast_dtype = comfy.model_management.unet_manual_cast(torch_dtype, load_device)
        quant_config = comfy.utils.detect_layer_quantization(sd, "")
        if quant_config is not None:
            operations = comfy.ops.mixed_precision_ops(quant_config, torch_dtype)
        else:
            operations = comfy.ops.pick_operations(torch_dtype, manual_cast_dtype, load_device=load_device, disable_fast_fp8=True)
        model = SAM3DBody(dtype=torch_dtype, operations=operations)
        sd.pop("hand_cls_embed.weight", None)
        sd.pop("hand_cls_embed.bias", None)
        model.load_state_dict(sd, strict=False)
        model.backbone_dtype = torch_dtype
        patcher = comfy.model_patcher.CoreModelPatcher(
            model,
            load_device=load_device,
            offload_device=comfy.model_management.unet_offload_device(),
            size=comfy.model_management.module_size(model),
            fast_disk=comfy.storage.state_dict_fast_disk(sd),
        )
        del sd
        inf_type = "full" if job.get("run_hands", True) else "body"
        comfy.model_management.load_models_gpu([patcher], memory_required=model.memory_used_forward(1, inf_type == "full"))
        model.eval()
        out_dir = Path(job["out"])
        boxes = job["boxes"]
        mask_files = job["masks"]

        # ONE PASS PER PERSON (K=1) so crowded/occluded people are never dropped or conflated.
        for idx, (box, mfile) in enumerate(zip(boxes, mask_files)):
            heartbeat({})
            if cancelled.is_set():
                raise Cancelled("SAM 3D Body job cancelled")
            b_t = torch.tensor([[float(v) for v in box]], dtype=torch.float32)
            bf_t = torch.tensor([[float(w - box[2]), float(box[1]), float(w - box[0]), float(box[3])]], dtype=torch.float32)
            m_list = None
            mf_list = None
            if mfile:
                m_np = np.load(mfile).astype(np.uint8)
                m_list = [torch.from_numpy(m_np[None, :, :, None].copy())]
                mf_list = [torch.from_numpy(np.ascontiguousarray(m_np[:, ::-1])[None, :, :, None].copy())]

            with torch.no_grad():
                res_orig = run_batched_single_chunk(
                    model, [rgb_t], [b_t], m_list, model.image_size, inf_type, 1, cam_int=None,
                )[0][0]
                res_flip = run_batched_single_chunk(
                    model, [rgb_flip_t], [bf_t], mf_list, model.image_size, inf_type, 1, cam_int=None,
                )[0][0]

            np.savez_compressed(
                out_dir / f"person_{idx:02d}.npz",
                kp2d=np.asarray(res_orig["pred_keypoints_2d"], dtype=np.float32),
                kp3d=np.asarray(res_orig["pred_keypoints_3d"], dtype=np.float32),
                cam_t=np.asarray(res_orig["pred_cam_t"], dtype=np.float32),
                focal=np.asarray(res_orig["focal_length"], dtype=np.float32).reshape(-1)[0],
                kp2d_mirror=np.asarray(res_flip["pred_keypoints_2d"], dtype=np.float32),
                vertices=np.asarray(res_orig["pred_vertices"], dtype=np.float32),
            )
            del res_orig, res_flip
            gc.collect()
            progress.get()()
        heartbeat({})
        if cancelled.is_set():
            raise Cancelled("SAM 3D Body job cancelled")

        peak_ram_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
        peak_vram_mib = round(torch.cuda.max_memory_reserved(load_device) / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        (out_dir / "sam3d.json").write_text(json.dumps({
            "n_people": len(boxes),
            "peak_ram_mib": peak_ram_mib,
            "peak_vram_mib": peak_vram_mib,
        }, indent=1), encoding="utf-8")
        comfy.model_management.unload_all_models()
        del patcher, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.exit(_worker_main(sys.argv[1]))
