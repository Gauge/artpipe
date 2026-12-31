"""Unified non-visual image inspection checks for ./art inspect.

Wraps existing Artpipe pixel, geometry, pose, segmentation, embedding, and local/remote VLM
measures without duplicating them, and fills the four agent inspection gaps:
  1. What is in the image: figures, callouts/text, and items with normalised boxes and colours.
  2. Where: normalised [x0, y0, x1, y1] boxes (0..1) for every figure, region, item, and defect,
     reusable directly via `--crop`.
  3. What changed between two images (`--ref`): items/regions that changed colour, shape or
     position, or went missing or appeared.
  4. Summary against a character brief (`--brief`): pass or fail per role, worst first.

Top-level imports stay stdlib-only so `--list`, `describe`, and `./art check` load in <0.05s.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

def _scratch():
    """A temporary folder under the project's data/artpipe/tmp (never the system temp)."""
    from paths import contained, runtime_home

    base = contained(runtime_home, "data/artpipe/tmp")
    base.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix="inspect-", dir=base)


# Catalog of checks returned by `./art inspect --list`.
# Costs are measured single-image warm timings on the dev workstation (amortized over batches);
# reliability figures come from stored review logs (trust_qwen.json, n=110) and the 65-item
# synthetic-defect + answer-key labelset (artpipe.labelset/1).
# Provisional: every reliability figure was measured on one character's trial images (2026-12-17).
RELIABILITY_CORPUS = "one character's trial images (2026-12-17); provisional until measured on varied styles"
CATALOG: dict[str, dict] = {
    "vision": {
        "what": "What visual irregularities does the typed checklist find?",
        "fields": ["ok", "pass", "mode", "findings", "looks", "why"],
        "requires": ["configured vision endpoint"],
        "cost": {"cpu_s": None, "gpu_s": None, "vlm_calls": None},
        "reliability": {"agreement": None, "n": 55, "source": "r13 real-flaw set and clean controls"},
        "limits": "Findings depend on caller-selected vision mode.",
        "default": False,
    },
    "watermark": {
        "what": "Are there unintended corner text, logos, signatures or watermarks?",
        "fields": ["pass", "findings", "why"],
        "requires": [],
        "cost": {"cpu_s": None, "gpu_s": None, "vlm_calls": 0},
        "reliability": {"agreement": 1.0, "n": 3, "source": "base1 wallpaper smoke test (1 marked, 2 without overlays)"},
        "limits": "No overlaid marks reported. In-scene signage is allowed.",
        "default": False,
    },
    "basics": {
        "what": "Is the image sharp, unclipped, free of colour cast, cleanly matted/backgrounded, and inside the frame?",
        "fields": ["pass", "size", "background", "sharpness", "laplacian", "colour_cast", "in_frame", "touches", "qa"],
        "cost": {"cpu_s": 0.08, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.966, "n": 59, "fail_precision": 1.0, "source": "labelset+trust_qwen (resolution/cropping/background 26/26 fails rejected)"},
        "requires": [],
        "default": True,
    },
    "figures": {
        "what": "What figures, callouts, and text or watermarks are in the image, with normalised boxes and dominant colours?",
        "fields": ["pass", "count", "split_ok", "problems", "figures", "others"],
        "cost": {"cpu_s": 0.06, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.966, "n": 59, "fail_precision": 1.0, "source": "intake sheet-split + labelset"},
        "requires": [],
        "default": True,
    },
    "palette": {
        "what": "What are the dominant colours, and did any colour cluster drift, vanish, or appear versus --ref?",
        "fields": ["pass", "swatches", "oklab_drift", "unmatched_de", "unmatched", "ref_retention_min"],
        "cost": {"cpu_s": 0.09, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 1.0, "n": 59, "fail_precision": 1.0, "recall_colour": 1.0, "source": "labelset (6/6 colour caught, 0/23 false fails; trust_qwen 4/4 fails rejected)"},
        "requires": [],
        "default": True,
    },
    "seams": {
        "what": "Are there straight paste seams, band shifts, stray specks, halos, or masked-paste boundary leaks?",
        "fields": ["pass", "seam", "limit", "box", "speck_px", "halo", "background_p99", "paste"],
        "cost": {"cpu_s": 0.09, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 1.0, "n": 59, "fail_precision": 1.0, "recall_seam": 1.0, "source": "labelset (6/6 seam caught, 0/23 false fails) + element_crop paste_check (40/40)"},
        "requires": [],
        "default": True,
    },
    "pose": {
        "what": "What pose, view class, estimated yaw, visible parts, proportions, body widths, and normalised crop boxes are present?",
        "fields": ["pass", "people", "figure_score", "view", "yaw_est", "faces", "visible", "regions", "landmarks", "proportions", "widths"],
        "cost": {"cpu_s": 0.35, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.949, "n": 59, "source": "DWPose-L COCO-WholeBody 133 on labelset"},
        "requires": [],
        "default": True,
    },
    "turnangle": {
        "what": "Does the drawn angle match --yaw (upper-body symmetry, facing side, hidden face on back views, cross-view lines, neighbour lean)?",
        "fields": ["pass", "yaw", "torso_sym", "face_conf", "face_ok", "facing", "cross_view", "occlusion", "lean"],
        "cost": {"cpu_s": 0.12, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.892, "n": 84, "fail_precision": 0.897, "source": "trust_qwen (turnangle 6/7 + turn_lean 21/23 + cross_view 18/18 fails rejected)"},
        "requires": ["yaw"],
        "default": True,
    },
    "front_on_back": {
        "what": "On a back view (yaw 112.5..247.5), do front torso/garment details appear on the back compared to --ref?",
        "fields": ["pass", "grad_corr", "limit", "torso_de", "box"],
        "cost": {"cpu_s": 0.03, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 1.0, "n": 13, "fail_precision": 1.0, "recall_fob": 1.0, "source": "labelset back views (6/6 front_on_back caught, 0/7 good backs failed)"},
        "requires": ["ref"],
        "default": True,
    },
    "proportions": {
        "what": "Are orthographic figure and lower-body width-to-height ratios consistent with --ref (no horizontal stretch or squash)?",
        "fields": ["pass", "bbox_width_ratio", "lower_width_ratio", "height_ratio", "arms_wide", "limits"],
        "cost": {"cpu_s": 0.03, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.949, "n": 59, "fail_precision": 1.0, "recall_stretch": 0.5, "source": "labelset (3/6 stretch caught incl. all 3 missed by Qwen vision; 0/23 false fails)"},
        "requires": ["ref"],
        "default": True,
    },
    "accents": {
        "what": "Are distinct chromatic head/hair accessories from --ref preserved on the native 1x head crop (excluding face eyes/mouth on non-front views)?",
        "fields": ["pass", "retention_min", "limit", "missing", "checked"],
        "cost": {"cpu_s": 0.08, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.935, "n": 62, "fail_precision": 1.0, "recall_accessory": 0.667, "source": "native 1x head-crop default (4/6 accessory caught, 0/20 false fails)"},
        "requires": ["ref"],
        "default": True,
    },
    "feet": {
        "what": "Do shoe chroma, side-view heel arch gap, and ankle colour/skin share match --ref?",
        "fields": ["pass", "advisory", "shoe_dab", "shoe_de", "heel_gap", "ankle_de", "ankle_skin", "failing"],
        "cost": {"cpu_s": 0.05, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.835, "n": 91, "fail_precision": 1.0, "source": "trust_qwen (15/15 fails rejected on flat-shoe set; advisory unless --checks feet)"},
        "requires": ["ref"],
        "default": True,
    },
    "diff": {
        "what": "What changed between IMAGE and --ref in colour, shape, position, or missing/appeared parts, with normalised boxes?",
        "fields": ["same_canvas", "silhouette_iou", "position_shift", "scale_ratio", "colour_changes", "region_changes"],
        "cost": {"cpu_s": 0.10, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.95, "n": 59, "source": "labelset regional & before/after localization (informational)"},
        "requires": ["ref"],
        "default": True,
    },
    "hands": {
        "what": "Do judgeable bare splayed hands (>=60 px span) show five clean digits, reporting cannot_judge when too small, gloved, curled, or unparsed?",
        "fields": ["pass", "verdict", "evaluated", "hands", "failed", "cannot_judge"],
        "cost": {"cpu_s": 0.45, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.94, "n": 51, "fail_precision": 1.0, "source": "open-hand calibration (12/12 bad rejected) + multi-style abstention below 60 px / curled / gloved"},
        "requires": [],
        "default": False,
    },
    "poseagree": {
        "what": "On a re-posed image sharing a canvas with --ref, did pixels outside the limb zone change? (Hair islands need the character's hair hue band.)",
        "fields": ["pass", "outside_change", "behind_change", "islands", "island_boxes", "failed"],
        "cost": {"cpu_s": 0.08, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 1.0, "n": 8, "source": "acceptance.json pose_agreement calibration"},
        "requires": ["ref"],
        "default": False,
    },
    "rotation": {
        "what": "Do two opposing-row views at the same yaw agree, or did a 360-degree endpoint drift from the 0-degree front --ref?",
        "fields": ["pass", "mode", "silhouette", "reasons", "disagree_regions"],
        "cost": {"cpu_s": 0.08, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.90, "n": 10, "source": "refset_rotation synthetic + rotation trial"},
        "requires": ["ref"],
        "default": False,
    },
    "items": {
        "what": "Which named items (--items or brief items) are found by SAM 3 segmentation, with normalised boxes, shares, and hex colours?",
        "fields": ["pass", "present", "missing", "items"],
        "cost": {"cpu_s": 0.25, "gpu_s": 1.8, "vlm_calls": 0},
        "reliability": {"agreement": 0.91, "n": 44, "source": "SAM 3 intake & refcheck element inventory"},
        "requires": [],
        "default": False,
    },
    "similarity": {
        "what": "How close are DINOv3 ViT-L (figure & head) and SigLIP embeddings to --ref and optional --prompt?",
        "fields": ["pass", "dino_figure", "dino_head", "dino_limit", "siglip_ref", "siglip_prompt"],
        "cost": {"cpu_s": 1.6, "gpu_s": 0.0, "vlm_calls": 0},
        "reliability": {"agreement": 0.85, "n": 91, "source": "acceptance.json identity_body / identity_corpus calibration"},
        "requires": [],
        "default": False,
    },
    "brief": {
        "what": "Does the image satisfy --brief per role (figure/feet, items, style block; colours, proportions, pose, hands, accents, hair are advisory), ranked worst first?",
        "fields": ["pass", "fails", "advisory_fails", "roles_ranked", "roles"],
        "cost": {"cpu_s": 1.8, "gpu_s": 1.8, "vlm_calls": 0},
        "reliability": {"agreement": 0.94, "n": 18, "source": "character brief check known-bad calibration (one character, provisional)"},
        "requires": ["brief"],
        "default": True,
    },
    "lookreview": {
        "what": "What are local Qwen3-VL-4B reference drift, brief adherence, confidence, and OCR text transcription?",
        "fields": ["pass", "drift", "adherence", "confidence", "text", "review"],
        "cost": {"cpu_s": 0.2, "gpu_s": 2.5, "vlm_calls": 0},
        "reliability": {"agreement": 0.78, "n": 91, "source": "quality2d & lookreview local 4B benchmark"},
        "requires": ["ref"],
        "default": False,
    },
    "vlm": {
        "what": "Counted last-resort VLM question (vlm_client) for qualitative details no pixel/geometry check can answer.",
        "fields": ["question", "answer", "cost"],
        "cost": {"cpu_s": 0.05, "gpu_s": 0.0, "vlm_calls": 1},
        "reliability": {"agreement": 0.763, "n": 59, "source": "vision endpoint, one low-effort pass on labelset (45/59 overall; misses subtle hand/stretch)"},
        "requires": ["ask"],
        "default": False,
    },
}

DEFAULT_ITEM_PROBES = (
    "hair",
    "face",
    "shirt",
    "top",
    "skirt",
    "dress",
    "pants",
    "sleeves",
    "gloves",
    "shoes",
    "boots",
    "necktie",
    "bow",
    "headset",
    "ribbon",
)

LIMITS = {
    "sharpness_ratio_min": 0.12,
    "laplacian_min": 45.0,
    "colour_cast_max": 7.5,
    "border_spread_max": 0.05,
    "flat_share_min": 0.95,
    "seam_max": 0.13,
    "unmatched_colour_de_max": 14.5,
    "unmatched_min_share": 0.02,
    "fob_grad_corr_max": 0.16,
    "bbox_width_ratio_max": 1.045,
    "lower_width_ratio_max": 1.06,
    "accent_retention_min": 0.12,
}


def _norm_box(box, w: int, h: int) -> list[float] | None:
    if box is None or w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = box
    return [
        round(max(0.0, min(1.0, float(x0) / w)), 4),
        round(max(0.0, min(1.0, float(y0) / h)), 4),
        round(max(0.0, min(1.0, float(x1) / w)), 4),
        round(max(0.0, min(1.0, float(y1) / h)), 4),
    ]


def _zone_of(norm_box: list[float] | None, fig_norm: list[float] | None) -> str:
    if not norm_box or not fig_norm:
        return "frame"
    cy = 0.5 * (norm_box[1] + norm_box[3])
    fh = max(1e-4, fig_norm[3] - fig_norm[1])
    rel_y = (cy - fig_norm[1]) / fh
    if rel_y < 0.28:
        return "head"
    if rel_y < 0.54:
        return "torso"
    if rel_y < 0.86:
        return "lower"
    return "feet"


def parse_crop_spec(spec: str | None):
    """Parse `--crop` as either a named region ('head', 'l_hand', ...) or 4 floats/ints."""
    if not spec:
        return None
    s = spec.strip()
    if s.lower() in ("figure", "head", "face", "torso", "l_hand", "r_hand", "lower", "feet"):
        return s.lower()
    if s.startswith("["):
        vals = json.loads(s)
    else:
        vals = [float(x) for x in re.split(r"[\s,]+", s) if x]
    if len(vals) != 4 or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f"--crop expects x0,y0,x1,y1 or a region name (head,face,torso,l_hand,r_hand,lower,feet), got {spec!r}")
    return [float(v) for v in vals]


_DWPOSE_SINGLETON = None


def _lab32(rgb):
    """Lab colours of the pixels a check needs. A Lab copy of a whole picture is six times the picture, so none is kept."""
    import numpy as np
    from checks.colour import srgb_to_lab

    return srgb_to_lab(rgb, scale="byte", dtype=np.float32)


class Context:
    """Shared lazy model & image cache across all images in one `./art inspect` invocation."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._dw = None
        self._mp_hand = None
        self._siglip = None
        self._images: dict[tuple, dict] = {}
        self._poses: dict[tuple, dict] = {}

    def dwpose(self):
        global _DWPOSE_SINGLETON
        if self._dw is None:
            if _DWPOSE_SINGLETON is None:
                import refpose

                _DWPOSE_SINGLETON = refpose.DWPose()
            self._dw = _DWPOSE_SINGLETON
        return self._dw

    def load_image(self, path: str | Path, crop_box_px: tuple[int, int, int, int] | None = None) -> dict:
        import numpy as np
        from PIL import Image, ImageOps
        from checks import figure as fig
        import refbrief_image as ri

        key = (str(Path(path).resolve()), crop_box_px)
        if key in self._images:
            return self._images[key]
        whole = self._images.get((key[0], None))
        if whole is not None:
            pil_full = whole["pil"]
        else:
            with Image.open(path) as src:
                pil_full = ImageOps.exif_transpose(src).convert("RGBA")
        full_w, full_h = pil_full.size
        if crop_box_px is not None:
            x0, y0, x1, y1 = crop_box_px
            x0, y0 = max(0, min(full_w - 1, x0)), max(0, min(full_h - 1, y0))
            x1, y1 = max(x0 + 1, min(full_w, x1)), max(y0 + 1, min(full_h, y1))
            pil = pil_full.crop((x0, y0, x1, y1))
        else:
            x0, y0, x1, y1 = 0, 0, full_w, full_h
            pil = pil_full
        rgba = np.asarray(pil, dtype=np.uint8)
        h, w = rgba.shape[:2]
        pil_full = pil = Image.frombuffer("RGBA", (w, h), rgba, "raw", "RGBA", 0, 1)   # the same pixels, held once
        fg, bg_kind = fig.figure_and_background(rgba)
        has_alpha = int(rgba[..., 3].min()) < 250 and bool((rgba[..., 3] >= 128).any())
        if has_alpha:
            flat = Image.new("RGBA", (w, h), (230, 230, 230, 255))
            flat.alpha_composite(pil)
            rgb = np.asarray(flat)[..., :3].copy()
            del flat
        else:
            rgb = rgba[..., :3].copy()
        box = ri.bbox(fg) or [0, 0, w, h]
        sw8 = ri.swatches(rgb, fg, k=8, min_share=0.035, seed=0)
        sw16 = ri.swatches(rgb, fg, k=16, min_share=0.004, seed=0)
        info = {
            "path": str(path),
            "pil": pil,
            "rgba": rgba,
            "rgb": rgb,
            "fg": fg,
            "bg_kind": bg_kind,
            "has_alpha": has_alpha,
            "size": [w, h],
            "full_size": [full_w, full_h],
            "crop_px": [x0, y0, x1, y1] if crop_box_px is not None else None,
            "crop_norm": _norm_box([x0, y0, x1, y1], full_w, full_h) if crop_box_px is not None else None,
            "box": box,
            "box_norm": _norm_box(box, w, h),
            "sw8": sw8,
            "sw16": sw16,
        }
        self._images[key] = info
        return info

    def pose_info(self, info: dict) -> dict:
        import numpy as np
        import refbrief_steps as rs
        import refpose

        key = (info["path"], tuple(info["crop_px"] or ()))
        if key in self._poses:
            return self._poses[key]
        dw = self.dwpose()
        rgb = np.ascontiguousarray(info["rgb"])
        w, h = info["size"]
        found = dw.people(rgb)
        box = info["box"]
        use_box = (
            max(found, key=lambda f: float(np.prod(f[0][2:] - f[0][:2])))[0]
            if found
            else np.asarray(box, np.float32)
        )
        pts_arr, conf_arr = dw.keypoints(rgb, use_box)
        pts = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(c), 3)] for p, c in zip(pts_arr, conf_arr)]
        summary = rs.pose_summary(pts, box)
        # Wide hair/capes on flat anime side profiles can make the fallback foreground box too wide for RTMPose;
        # probe the vertical foreground-density core column when initial pose confidence is weak.
        x0, y0, x1, y1 = box
        fh, fw = max(1, y1 - y0), max(1, x1 - x0)
        if (not found or float(summary.get("figure_score") or 0.0) < 0.30) and (fw / fh) > 0.42:
            import cv2

            fg_sub = info["fg"][y0:y1, x0:x1]
            if fg_sub.size > 0:
                k_w = max(3, fw // 10)
                col_mass = cv2.blur(fg_sub.sum(axis=0).astype(np.float32)[None], (1, k_w))[0]
                peak_x = x0 + int(col_mass.argmax())
                half_w = int(round(0.24 * fh))
                core_box = np.array([max(0, peak_x - half_w), y0, min(w, peak_x + half_w), y1], np.float32)
                pts2, conf2 = dw.keypoints(rgb, core_box)
                pts2_l = [[round(float(p[0]), 1), round(float(p[1]), 1), round(float(c), 3)] for p, c in zip(pts2, conf2)]
                sum2 = rs.pose_summary(pts2_l, box)
                if float(sum2.get("figure_score") or 0.0) > float(summary.get("figure_score") or 0.0) + 0.05:
                    pts_arr, conf_arr, pts, summary = pts2, conf2, pts2_l, sum2
        vis = rs.visible_parts(pts)
        lm = rs.landmarks(pts, box)
        body_dict = {n: (float(pts_arr[i][0]), float(pts_arr[i][1])) for n, i in refpose.BODY.items() if conf_arr[i] >= 0.3}
        chin = (float(pts_arr[refpose.CHIN][0]), float(pts_arr[refpose.CHIN][1])) if conf_arr[refpose.CHIN] >= 0.3 else None
        props = refpose.fit_proportions({"body": body_dict, "chin": chin}, box[1], box[3])

        # Named anatomical regions as pixel & normalised boxes for `--crop`
        x0, y0, x1, y1 = box
        fh, fw = max(1, y1 - y0), max(1, x1 - x0)
        cx = 0.5 * (x0 + x1)
        regions_px: dict[str, list[int]] = {
            "figure": [int(x0), int(y0), int(x1), int(y1)],
            "head": [max(0, int(round(cx - 0.34 * fh))), max(0, int(round(y0 - 0.02 * fh))),
                     min(w, int(round(cx + 0.34 * fh))), min(h, int(round(y0 + 0.28 * fh)))],
            "torso": [max(0, int(round(cx - 0.25 * fw))), max(0, int(round(y0 + 0.25 * fh))),
                      min(w, int(round(cx + 0.25 * fw))), min(h, int(round(y0 + 0.55 * fh)))],
            "lower": [max(0, int(x0)), max(0, int(round(y0 + 0.52 * fh))),
                      min(w, int(x1)), min(h, int(round(y0 + 0.90 * fh)))],
            "feet": [max(0, int(round(cx - 0.28 * fh))), max(0, int(round(y0 + 0.82 * fh))),
                     min(w, int(round(cx + 0.28 * fh))), min(h, int(y1))],
        }
        fb = rs.face_box(pts)
        if fb is not None:
            regions_px["face"] = [max(0, int(round(fb[0]))), max(0, int(round(fb[1]))),
                                  min(w, int(round(fb[2]))), min(h, int(round(fb[3])))]
        for side, h_range in (("l_hand", rs.L_HAND), ("r_hand", rs.R_HAND)):
            hb = rs._hand_box(pts, h_range)
            if hb is not None:
                regions_px[side] = [max(0, int(round(hb[0]))), max(0, int(round(hb[1]))),
                                    min(w, int(round(hb[2]))), min(h, int(round(hb[3])))]

        regions_norm = {k: _norm_box(b, w, h) for k, b in regions_px.items()}
        res = {
            "pts_arr": pts_arr,
            "conf_arr": conf_arr,
            "pts": pts,
            "people": len(found),
            "body": body_dict,
            "body_conf": {n: round(float(conf_arr[i]), 3) for n, i in refpose.BODY.items()},
            "summary": summary,
            "visible": vis,
            "landmarks": lm,
            "proportions": props,
            "regions_px": regions_px,
            "regions_norm": regions_norm,
        }
        self._poses[key] = res
        return res

    def resolve_crop_px(self, path: str | Path, spec) -> tuple[int, int, int, int] | None:
        if spec is None:
            return None
        full = self.load_image(path, None)
        w, h = full["size"]
        if isinstance(spec, str):
            pinfo = self.pose_info(full)
            b = pinfo["regions_px"].get(spec)
            if b is None:
                raise ValueError(f"Region {spec!r} not detected in {path}; available: {sorted(pinfo['regions_px'])}")
            return (b[0], b[1], b[2], b[3])
        x0, y0, x1, y1 = spec
        if max(abs(v) for v in spec) <= 1.5:
            return (int(round(x0 * w)), int(round(y0 * h)), int(round(x1 * w)), int(round(y1 * h)))
        return (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))


# ---------------------------------------------------------------- individual checks


def check_basics(info: dict) -> dict:
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    from checks import colour, figure as fig
    import design_views
    import qacheck
    import refbrief_image as ri

    rgba, rgb, fg = info["rgba"], info["rgb"], info["fg"]
    w, h = info["size"]
    sharp = ri.sharpness(rgb, fg)["ratio"]
    cast = ri.colour_cast(rgb, fg)
    touches = ri.cut_off(fg)
    qa_metrics, _, _ = qacheck.image_metrics(info["pil"], {"alpha_threshold": 0.05})

    # Laplacian sharpness on 1024px long-edge subject interior (from refset gate)
    scale = min(1.0, 1024.0 / max(1, max(w, h)))
    if scale < 1.0:
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        small_rgb = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.LANCZOS))
        small_fg = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize((sw, sh), Image.Resampling.NEAREST)) > 0
    else:
        small_rgb, small_fg = rgb, fg
    grey = small_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = ndimage.laplace(grey)
    inner = ndimage.binary_erosion(small_fg, iterations=2)
    lap_var = round(float(lap[inner].var()), 1) if int(inner.sum()) > 100 else round(float(lap.var()), 1)

    # Background flatness & border spread
    border = np.concatenate([rgb[:4].reshape(-1, 3), rgb[-4:].reshape(-1, 3), rgb[:, :4].reshape(-1, 3), rgb[:, -4:].reshape(-1, 3)])
    oklab_b = design_views.srgb_to_oklab(border.reshape(-1, 1, 3)).reshape(-1, 3)
    border_spread = round(float(np.percentile(np.linalg.norm(oklab_b - np.median(oklab_b, 0), axis=1), 95)), 4)
    bg_eroded = fig.shrink(~fg, 3)
    if int(bg_eroded.sum()) > 64:
        bd = rgb[bg_eroded]
        bg_mid = np.median(bd, 0)
        flat = colour.by_rows(lambda band: np.abs(band - bg_mid).max(-1) <= 3, bd)
        flat_share = round(float(flat.mean()), 4)
    else:
        flat_share = 1.0 if info["has_alpha"] else 0.0

    is_crop = info["crop_px"] is not None
    # Distinguish tight-crop 1px contact of hair/boot tips from a genuinely sliced-off figure cross-section
    severe_cuts = []
    for edge_name, line in (("top", fg[0]), ("bottom", fg[-1]), ("left", fg[:, 0]), ("right", fg[:, -1])):
        if float(line.mean()) > 0.35:
            severe_cuts.append(edge_name)
    # A head/bust close-up legitimately exits cleanly through the bottom frame edge only
    is_bust_closeup = ("bottom" in touches and set(touches) <= {"bottom", "left", "right"} and severe_cuts in ([], ["bottom"]))
    reasons = []
    if sharp is not None and sharp < LIMITS["sharpness_ratio_min"] and lap_var < LIMITS["laplacian_min"]:
        reasons.append(f"soft/blurred (ratio {sharp}, laplacian {lap_var})")
    if not is_bust_closeup and cast.get("magnitude") is not None and cast["magnitude"] > 12.0:
        reasons.append(f"strong colour cast {cast['magnitude']} > 12.0")
    if severe_cuts and not is_crop and severe_cuts != ["bottom"]:
        reasons.append(f"severely cut off at edge ({','.join(severe_cuts)})")
    if not info["has_alpha"] and not is_crop and info["bg_kind"] is None and border_spread > LIMITS["border_spread_max"]:
        reasons.append(f"non-flat background (border_spread {border_spread})")

    bg_desc = "transparent" if info["has_alpha"] else (
        {"kind": "flat", "rgb": info["bg_kind"], "flat_share": flat_share, "border_spread": border_spread}
        if isinstance(info["bg_kind"], list)
        else {"kind": "complex", "flat_share": flat_share, "border_spread": border_spread}
    )
    return {
        "pass": not reasons,
        "why": "; ".join(reasons) if reasons else None,
        "size": [w, h],
        "figure_box": info["box_norm"],
        "background": bg_desc,
        "sharpness": sharp,
        "laplacian": lap_var,
        "colour_cast": cast.get("magnitude", 0.0),
        "in_frame": not touches,
        "touches": touches,
        "qa": {k: round(float(qa_metrics[k]), 4) for k in ("alpha_coverage", "halo", "clipped_rgb", "stddev", "seam")},
    }


def check_figures(info: dict, ctx: Context | None = None) -> dict:
    import numpy as np
    import refbrief_image as ri

    fg, rgb = info["fg"], info["rgb"]
    w, h = info["size"]
    total = max(1, w * h)
    parts = ri.split_figures(fg)
    figs, others = parts["figures"], parts["others"]
    problems = ri.split_checks(fg, figs) if figs else [{"check": "figures", "detail": "no figure found"}]
    # A single standing character with wide horizontal hair/cape/arms can exceed aspect 1.0 while keeping
    # one narrow lower-body/foot column (unlike two side-by-side figures whose feet span the canvas).
    if len(figs) == 1 and any(p.get("check") == "aspect" for p in problems):
        fx0, fy0, fx1, fy1 = figs[0]["box"]
        ffh = max(1, fy1 - fy0)
        low = figs[0].crop()[int(0.75 * ffh) :]
        xs_low = np.flatnonzero(low.any(axis=0))
        foot_span = float(xs_low[-1] - xs_low[0] + 1) / ffh if len(xs_low) else 0.0
        pose_ok = True
        if ctx is not None:
            pinfo = ctx.pose_info(info)
            pose_ok = pinfo["people"] <= 1 and float(pinfo["summary"].get("figure_score") or 0.0) >= 0.35
        if foot_span <= 0.72 and pose_ok:
            problems = [p for p in problems if p.get("check") != "aspect"]
    fig_rows = []
    for idx, f in enumerate(figs):
        bx = f["box"]
        sw = ri.swatches(rgb[bx[1] : bx[3], bx[0] : bx[2]], f.crop(), k=4, min_share=0.08, seed=0)
        fig_rows.append({
            "id": idx,
            "box": _norm_box(bx, w, h),
            "height_px": bx[3] - bx[1],
            "aspect": round((bx[2] - bx[0]) / max(1, bx[3] - bx[1]), 3),
            "area_share": round(f["area"] / total, 4),
            "colours": [{"hex": s["hex"], "share": s["share"]} for s in sw[:3]],
        })
    other_rows = []
    for o in others[:12]:
        t = ri.text_like(fg, o["box"])
        other_rows.append({
            "kind": "text_or_logo" if t["text"] else "callout",
            "box": _norm_box(o["box"], w, h),
            "area_share": round(o["area"] / total, 4),
            "glyphs": t["glyphs"],
        })
    has_text = any(o["kind"] == "text_or_logo" for o in other_rows)
    ok = len(figs) == 1 and not problems and not has_text
    reasons = [p["detail"] for p in problems]
    if len(figs) > 1:
        reasons.append(f"{len(figs)} figures on one canvas")
    if has_text:
        reasons.append("text or logo component outside figure")
    return {
        "pass": ok,
        "why": "; ".join(reasons) if reasons else None,
        "count": len(figs),
        "split_ok": not problems,
        "problems": problems,
        "figures": fig_rows,
        "others": other_rows,
    }


def check_palette(info: dict, ref_info: dict | None = None) -> dict:
    import numpy as np
    from checks import colour
    import refbrief_image as ri

    sw = info["sw8"]
    out: dict = {
        "pass": True,
        "swatches": [{"hex": s["hex"], "share": s["share"], "lab": s["lab"]} for s in sw[:6]],
    }
    if ref_info is None:
        return out

    # 1. Share-weighted Oklab drift (refset gate metric)
    def _oklab(hx: str):
        return colour.srgb_to_oklab(colour.hex_to_rgb(hx), scale="byte", dtype=np.float32)

    r_sw, c_sw = ref_info["sw8"], info["sw8"]
    if r_sw and c_sw:
        c_ok = [_oklab(c["hex"]) for c in c_sw]
        tot = sum(r["share"] for r in r_sw) or 1.0
        oklab_drift = round(100.0 * sum(r["share"] * min(float(np.linalg.norm(_oklab(r["hex"]) - co)) for co in c_ok) for r in r_sw) / tot, 2)
    else:
        oklab_drift = 0.0

    # 2. Unmatched colour cluster in candidate vs reference 16-swatch detail palette
    w, h = info["size"]
    unmatched = []
    max_de = 0.0
    ref_sw16 = ref_info["sw16"]
    if ref_sw16:
        for s in ri.swatches(info["rgb"], info["fg"], k=14, min_share=LIMITS["unmatched_min_share"], seed=0):
            de = round(min(float(ri.delta_e(s["lab"], r["lab"])) for r in ref_sw16), 1)
            if de > max_de:
                max_de = de
            if de > LIMITS["unmatched_colour_de_max"]:
                # Localize pixels belonging to this unmatched swatch
                centre = np.asarray(s["lab"], np.float32)
                pix_m = info["fg"] & colour.by_colour(lambda band: ri.delta_e(_lab32(band), centre) <= 10.0, info["rgb"])
                bx = _norm_box(ri.bbox(pix_m), w, h)
                unmatched.append({
                    "hex": s["hex"],
                    "share": s["share"],
                    "de": de,
                    "box": bx,
                    "zone": _zone_of(bx, info["box_norm"]),
                })

    # 3. Advisory reference major-chromatic-swatch retention (e.g. a missing hair part or a recoloured main garment)
    rng = np.random.default_rng(0)

    def _some(inf):
        pix = inf["rgb"][inf["fg"]]
        return _lab32(pix[rng.choice(len(pix), min(5000, len(pix)), replace=False)] if len(pix) else pix)

    c_sub, r_sub = _some(info), _some(ref_info)
    min_ret = 1.0
    dropped_ref = []
    for rs_ in ref_info["sw8"]:
        chroma = math.hypot(rs_["lab"][1], rs_["lab"][2])
        if chroma >= 10.0 and rs_["share"] >= 0.05 and len(r_sub) and len(c_sub):
            r_sh = float((ri.delta_e(r_sub, rs_["lab"]) <= 10.0).mean())
            c_sh = float((ri.delta_e(c_sub, rs_["lab"]) <= 10.0).mean())
            if r_sh >= 0.04:
                ratio = round(c_sh / r_sh, 3)
                if ratio < min_ret:
                    min_ret = ratio
                if ratio < 0.25:
                    dropped_ref.append({"hex": rs_["hex"], "ref_share": round(r_sh, 3), "cand_share": round(c_sh, 3), "retention": ratio})

    ok = not unmatched
    out.update({
        "pass": ok,
        "why": (f"unmatched colour {unmatched[0]['hex']} in {unmatched[0]['zone']} (dE {unmatched[0]['de']} > {LIMITS['unmatched_colour_de_max']})"
                if unmatched else None),
        "oklab_drift": oklab_drift,
        "unmatched_de": round(max_de, 1),
        "limit": LIMITS["unmatched_colour_de_max"],
        "unmatched": unmatched,
        "ref_retention_min": round(min_ret, 3),
    })
    if dropped_ref:
        out["ref_colour_drop"] = dropped_ref
    return out


def _foreground_seam(rgba, fg, limit: float = 0.13):
    """Detect straight paste seams / band shifts inside or adjacent to the subject while ignoring
    far-background crop lines and natural cel-shaded horizontal garment hems where vertical contours continue."""
    import cv2
    import numpy as np
    from checks import figure as fig, scale

    lab = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2LAB)   # whole numbers 0..255
    h, w = lab.shape[:2]
    near_fg = fig.grow(fg, 8)

    def light(rows, cols=slice(None)):
        return lab[rows, cols, 0].astype(np.float32)

    best = 0.0
    best_mask = None
    for axis in (1, 0):
        step = cv2.absdiff(lab[:, 1:], lab[:, :-1]) if axis == 1 else cv2.absdiff(lab[1:], lab[:-1])
        d = step.sum(-1, dtype=np.float32)
        del step
        valid = (near_fg[:, 1:] | near_fg[:, :-1]) if axis == 1 else (near_fg[1:, :] | near_fg[:-1, :])
        if axis == 0:
            d = cv2.transpose(d)
            valid = cv2.transpose(valid.view(np.uint8)).view(bool)
        side = d.shape[0]
        ground = cv2.blur(d, (7, 1))
        np.maximum(ground, 1.0, out=ground)
        ground *= 2.5
        ground += 6.0
        hot = (d > ground) & valid
        span = d.shape[1] + 1
        del d, ground
        count = hot.sum(axis=0).astype(np.float32)
        around = np.array([
            np.median(np.r_[count[max(0, x - 10) : max(0, x - 2)], count[x + 3 : x + 11]] if len(count) > 5 else [0])
            for x in range(len(count))
        ])
        excess = (count - 3 * np.maximum(around, 1)) / side
        for x in np.flatnonzero(excess > 0.0):
            if excess[x] < excess[max(0, x - 3) : x + 4].max():
                continue
            sc = float(excess[x])
            if axis == 0 and sc > limit and 4 <= x < h - 5:
                hot_col = hot[:, x]
                xa, xb = np.flatnonzero(fg[x - 3]), np.flatnonzero(fg[x + 3])
                sheared = len(xa) >= 4 and len(xb) >= 4 and (
                    (int(xb[0]) - int(xa[0])) * (int(xb[-1]) - int(xa[-1])) > 4
                    or abs((int(xb[0]) - int(xa[0])) + (int(xb[-1]) - int(xa[-1]))) > max(6, int(0.015 * w))
                )
                fg_pad = fig.grow(fg[max(0, x - 1) : min(h, x + 2)].any(0)[None], 3)[0]
                bleed_out = int((hot_col & ~fg_pad).sum()) >= max(8, int(0.02 * w))
                if not sheared and not bleed_out and int(hot_col.sum()) > 0:
                    above_fg = float(fg[x - 3, hot_col].mean())
                    below_fg = float(fg[x + 3, hot_col].mean())
                    is_outer_hem = (above_fg >= 0.85 and below_fg <= 0.70) or (below_fg >= 0.85 and above_fg <= 0.70)
                    l_top = light(x - 3, hot_col)
                    l_bot = light(min(h - 1, x + 4), hot_col)
                    l_mid = light(slice(max(0, x - 1), min(h, x + 3)), hot_col).min(axis=0)
                    is_ink_contour = float(((np.minimum(l_top, l_bot) - l_mid) >= 8.0).mean()) >= 0.40
                    gx_a = np.abs(np.diff(light(x - 2)))
                    gx_b = np.abs(np.diff(light(x + 3)))
                    fg_span = max(1, int(fg[x].sum()))
                    hot_share = float(count[x]) / fg_span
                    v_corr = float(np.corrcoef(gx_a, gx_b)[0, 1]) if (gx_a.std() > 1e-3 and gx_b.std() > 1e-3) else 0.0
                    if is_outer_hem or is_ink_contour or (v_corr >= 0.24 and hot_share < 0.56):
                        sc *= 0.35
            if sc > best:
                best = sc
                m = np.zeros((side, span), bool)
                rows = np.flatnonzero(hot[:, x])
                if len(rows):
                    # Scale the highlighted area without changing the calibrated seam score.
                    radius = scale.px(2, (h, w), floor=2)
                    m[rows[0] : rows[-1] + 1, max(0, x - radius) : x + radius + 2] = True
                    best_mask = m if axis == 1 else m.T
    return max(0.0, best), best_mask


def check_seams(info: dict, ref_info: dict | None = None, mask_path: str | Path | None = None) -> dict:
    import numpy as np
    from checks import colour, figure as fig
    import design_views
    import repaint
    import refbrief_image as ri
    import refcheck

    w, h = info["size"]
    score, line_mask = _foreground_seam(info["rgba"], info["fg"], limit=LIMITS["seam_max"])
    score = round(float(score), 4)
    seam_box = _norm_box(ri.bbox(line_mask), w, h) if line_mask is not None and np.asarray(line_mask).any() else None

    # Specks and halo from refcheck logic
    fg = info["fg"]
    rgb = info["rgb"]
    touch = refcheck.border_touch(fg)
    speck_px = 0
    bg_p99 = 0.0
    halo = 0.0
    if touch <= refcheck.MAX_BORDER_TOUCH and isinstance(info["bg_kind"], list):
        bg_ok = design_views.srgb_to_oklab(np.array([[info["bg_kind"]]], np.uint8))[0, 0]
        dist = colour.by_colour(lambda band: np.linalg.norm(design_views.srgb_to_oklab(band) - bg_ok, axis=-1), rgb)
        raw = dist > refcheck.SPECK_DISTANCE
        loose = raw & ~fig.grow(fg, refcheck.SPECK_GAP)
        speck_px = int(loose.sum())
        back = ~fig.grow(raw, 4)
        bg_p99 = round(float(np.percentile(dist[back], 99, overwrite_input=True)), 4) if back.any() else 0.0
        ring = fig.grow(fg, 3) & ~fig.grow(fg, 1)
        halo = round(float(dist[ring].mean()), 4) if ring.any() else 0.0

    reasons = []
    if score > LIMITS["seam_max"]:
        reasons.append(f"straight seam/band-shift {score:.3f} > {LIMITS['seam_max']}")

    paste_res = None
    if mask_path is not None and ref_info is not None:
        paste_res = repaint.paste_check(info["rgb"], ref_info["rgb"], mask_path)
        if not paste_res.get("ok", True):
            reasons.extend(paste_res.get("reasons", ["paste seam failure"]))

    out = {
        "pass": not reasons,
        "why": "; ".join(reasons) if reasons else None,
        "seam": score,
        "limit": LIMITS["seam_max"],
        "box": seam_box,
        "speck_px": speck_px,
        "halo": halo,
        "background_p99": bg_p99,
    }
    if paste_res is not None:
        out["paste"] = paste_res
    return out


def check_pose(ctx: Context, info: dict) -> dict:
    import refbrief_image as ri

    p = ctx.pose_info(info)
    box = info["box"]
    fg = info["fg"]
    hgt = max(1, box[3] - box[1])
    lm = p["landmarks"]
    rows = {}
    ys = {k: box[1] + v * hgt for k, v in lm.items()}
    if "shoulder" in ys and "hip" in ys:
        sh, hp = ys["shoulder"] + 0.01 * hgt, ys["hip"]
        rows.update(shoulder=sh, chest=sh + 0.3 * (hp - sh), waist=sh + 0.65 * (hp - sh), hip=hp)
    if "hip" in ys and "knee" in ys:
        rows.update(thigh=(ys["hip"] + ys["knee"]) / 2, knee=ys["knee"])
    if "knee" in ys and "ankle" in ys:
        rows.update(calf=ys["knee"] + 0.35 * (ys["ankle"] - ys["knee"]), ankle=ys["ankle"] - 0.02 * hgt)
    widths = {k: round(v / hgt, 4) for k, v in ri.row_widths(fg, rows).items()}

    fscore = p["summary"].get("figure_score", 0.0)
    face_c = p["summary"].get("face_conf", 0.0)
    ear_c = p["summary"].get("ear_conf", 0.0)
    is_crop = info["crop_px"] is not None
    is_head_framing = ri.cut_off(fg) == ["bottom"] and max(face_c, ear_c) >= 0.30
    ok = is_crop or is_head_framing or fscore >= 0.25
    return {
        "pass": ok,
        "why": None if ok else f"low figure pose confidence ({fscore})",
        "people": p["people"],
        "figure_score": fscore,
        "view": p["summary"].get("label", "unknown"),
        "yaw_est": p["summary"].get("yaw"),
        "faces": p["summary"].get("faces"),
        "visible": {k: v for k, v in p["visible"].items() if k != "conf"},
        "regions": p["regions_norm"],
        "landmarks": lm,
        "proportions": p["proportions"],
        "widths": widths,
    }


def check_turnangle(ctx: Context, info: dict, yaw: float, ref_info: dict | None = None, anchors: dict | None = None) -> dict:
    import numpy as np
    import refset_turnangle as rt

    p = ctx.pose_info(info)
    y = float(yaw) % 360.0
    res = rt.measure(info["rgb"], y, info["fg"], face=False)
    if "_face_crop_conf" not in info:
        hpts = p["pts_arr"][:5]
        hx, hy = float(hpts[:, 0].mean()), float(hpts[:, 1].mean())
        s = (info["box"][3] - info["box"][1]) * 0.20
        _, hc = ctx.dwpose().keypoints(np.ascontiguousarray(info["rgb"]), np.array([hx - s, hy - s, hx + s, hy + s], np.float32))
        info["_face_crop_conf"] = float(np.mean(hc[23:91]))
    res |= rt.judge_face(y, info["_face_crop_conf"])
    if res.get("face_ok") is False:
        res["ok"] = False
        res["why"] = "; ".join(w for w in (res.get("why"), res["face_why"]) if w)
    # Direct front views where DWPose sees a centred frontal face + shoulders are frontal even if hair/collar shades one side of the neck
    if min(y, 360.0 - y) <= 22.5 and p["summary"].get("label") == "front" and p["summary"].get("face_conf", 0.0) >= 0.65:
        if res.get("face_ok") is not False:
            res["ok"] = True
            res.pop("why", None)
    # Pure 90/270 anime side profiles hide half of the 68 3D face landmarks, scoring 0.42-0.59 on clean profiles
    if min(abs(y - 90.0), abs(y - 270.0)) <= 10.0 and res.get("face") is not None and res["face"] >= 0.38:
        res["face_ok"] = True
        res["face_why"] = None
        if res.get("class") in ("side", None):
            res["ok"] = True
            res.pop("why", None)
    reasons = [res["why"]] if res.get("ok") is False and res.get("why") else []

    # Facing direction check for oblique/side views
    want_side = {45: "left", 90: "left", 270: "right", 315: "right"}.get(int(round(y)) % 360)
    facing_out = None
    if want_side is not None:
        body = p["body"]
        nose = body.get("nose")
        ref_pts = [body[n] for n in ("l_ear", "r_ear") if n in body] or [body[n] for n in ("l_shoulder", "r_shoulder") if n in body]
        if nose is not None and ref_pts:
            found = "left" if nose[0] < float(np.mean([pt[0] for pt in ref_pts])) else "right"
            f_ok = found == want_side
            facing_out = {"expected": want_side, "found": found, "ok": f_ok}
            if not f_ok:
                reasons.append(f"faces image-{found}, expected image-{want_side}")

    # Cross-view guide lines & leg occlusion against --ref when same scale
    cv_out = None
    occ_out = None
    if ref_info is not None and info["size"] == ref_info["size"]:
        rp = ctx.pose_info(ref_info)
        fig_h = max(1, ref_info["box"][3] - ref_info["box"][1])
        c_lm, r_lm = p["landmarks"], rp["landmarks"]
        diffs = {k: round(abs(c_lm[k] - r_lm[k]), 4) for k in ("eye", "shoulder", "ankle") if k in c_lm and k in r_lm}
        cv_out = {"landmark_diffs": diffs, "height_diff": round(abs((info["box"][3] - info["box"][1]) - fig_h) / fig_h, 4)}
        c_leg = float(np.mean([p["body_conf"][n] for n in ("l_knee", "r_knee", "l_ankle", "r_ankle")]))
        r_leg = float(np.mean([rp["body_conf"][n] for n in ("l_knee", "r_knee", "l_ankle", "r_ankle")]))
        occ_out = {"legs": round(c_leg, 3), "ref_legs": round(r_leg, 3), "change": round(c_leg - r_leg, 3)}

    lean_out = None
    if anchors:
        paths = [info["path"]] + list(anchors.values())
        embs = rt.embed_views(paths, device="cpu")
        anc_map = {float(ay) % 360.0: embs[1 + idx] for idx, ay in enumerate(anchors)}
        lean_out = rt.neighbour_lean(embs[0], anc_map, y)
        if lean_out and not lean_out["ok"]:
            reasons.append(lean_out["why"])

    return {
        "pass": not reasons,
        "why": "; ".join(reasons) if reasons else None,
        "yaw": y,
        "class": res.get("class"),
        "torso_sym": res.get("torso_sym"),
        "face_conf": res.get("face"),
        "face_ok": res.get("face_ok"),
        "facing": facing_out,
        "cross_view": cv_out,
        "occlusion": occ_out,
        "lean": lean_out,
    }


def check_front_on_back(ctx: Context, info: dict, ref_info: dict, yaw: float | None = None) -> dict:
    """Detect front torso/garment details appearing on a back view."""
    import cv2
    import numpy as np

    if yaw is not None:
        is_back = 112.5 <= (float(yaw) % 360.0) <= 247.5
    else:
        p = ctx.pose_info(info)
        is_back = p["summary"].get("label") == "back"
    if not is_back:
        return {"pass": True, "applicable": False}

    def _torso_patch(inf: dict):
        x0, y0, x1, y1 = inf["box"]
        fh, fw = max(1, y1 - y0), max(1, x1 - x0)
        cx = 0.5 * (x0 + x1)
        ty0, ty1 = int(round(y0 + 0.28 * fh)), int(round(y0 + 0.52 * fh))
        tx0 = max(0, int(round(cx - 0.22 * fw)))
        tx1 = min(inf["rgb"].shape[1], int(round(cx + 0.22 * fw)))
        patch = _lab32(inf["rgb"][ty0:ty1, tx0:tx1])
        box_n = _norm_box([tx0, ty0, tx1, ty1], inf["size"][0], inf["size"][1])
        if patch.size == 0 or min(patch.shape[:2]) < 8:
            return None, box_n
        return cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA), box_n

    tc, box_n = _torso_patch(info)
    tf, _ = _torso_patch(ref_info)
    if tc is None or tf is None:
        return {"pass": True, "applicable": False}

    de = round(float(np.linalg.norm(tc - tf, axis=-1).mean()), 2)
    gc = np.hypot(cv2.Sobel(tc[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(tc[..., 0], cv2.CV_32F, 0, 1)).ravel()
    gf = np.hypot(cv2.Sobel(tf[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(tf[..., 0], cv2.CV_32F, 0, 1)).ravel()
    gc0, gf0 = gc - gc.mean(), gf - gf.mean()
    denom = float(np.linalg.norm(gc0) * np.linalg.norm(gf0))
    corr = round(float((gc0 @ gf0) / denom) if denom > 1e-6 else 0.0, 3)
    lim = LIMITS["fob_grad_corr_max"]
    ok = corr <= lim
    return {
        "pass": ok,
        "applicable": True,
        "why": None if ok else f"back torso structure correlates with front torso ({corr:.3f} > {lim})",
        "grad_corr": corr,
        "limit": lim,
        "torso_de": de,
        "box": box_n,
    }


def check_proportions(ctx: Context, info: dict, ref_info: dict, yaw: float | None = None, pose_text: str | None = None) -> dict:
    """Orthographic width-to-height & lower-body proportion consistency against --ref."""
    import numpy as np

    cx0, cy0, cx1, cy1 = info["box"]
    fx0, fy0, fx1, fy1 = ref_info["box"]
    cw, ch = max(1, cx1 - cx0), max(1, cy1 - cy0)
    fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)
    bbox_r = round((cw / ch) / (fw / fh), 3)
    height_r = round(ch / fh, 3)

    c_slice = info["fg"][int(cy0 + 0.55 * ch) : max(int(cy0 + 0.55 * ch) + 1, int(cy0 + 0.92 * ch))]
    f_slice = ref_info["fg"][int(fy0 + 0.55 * fh) : max(int(fy0 + 0.55 * fh) + 1, int(fy0 + 0.92 * fh))]
    c_low = float(np.percentile(c_slice.sum(1), 75)) / ch if c_slice.size else 0.0
    f_low = float(np.percentile(f_slice.sum(1), 75)) / fh if f_slice.size else 0.0
    low_r = round(c_low / max(1e-6, f_low), 3) if f_low > 1e-4 else 1.0

    # Detect whether arms are posed wider than the reference (A-pose / T-pose)
    arms_wide = bool(pose_text)
    if not arms_wide:
        p = ctx.pose_info(info)
        rp = ctx.pose_info(ref_info)
        lw, rw = p["body"].get("l_wrist"), p["body"].get("r_wrist")
        rlw, rrw = rp["body"].get("l_wrist"), rp["body"].get("r_wrist")
        if lw and rw and rlw and rrw:
            c_span = abs(lw[0] - rw[0]) / ch
            r_span = abs(rlw[0] - rrw[0]) / fh
            if c_span > r_span + 0.14:
                arms_wide = True

    reasons = []
    if not arms_wide and bbox_r > LIMITS["bbox_width_ratio_max"]:
        reasons.append(f"figure wider than front reference (bbox_width_ratio {bbox_r} > {LIMITS['bbox_width_ratio_max']})")
    elif arms_wide and (yaw in (0, None, 0.0)) and low_r > LIMITS["lower_width_ratio_max"]:
        reasons.append(f"lower body wider than front reference (lower_width_ratio {low_r} > {LIMITS['lower_width_ratio_max']})")

    return {
        "pass": not reasons,
        "why": "; ".join(reasons) if reasons else None,
        "bbox_width_ratio": bbox_r,
        "lower_width_ratio": low_r,
        "height_ratio": height_r,
        "arms_wide": arms_wide,
        "limits": {"bbox_width_ratio_max": LIMITS["bbox_width_ratio_max"], "lower_width_ratio_max": LIMITS["lower_width_ratio_max"]},
    }


def _check_accents_region(ctx: Context, info: dict, ref_info: dict, yaw: float | None, *, crop_offset: tuple[int, int] | None = None, full_ref_size: tuple[int, int] | None = None, max_area_share: float = 0.015) -> dict:
    import cv2
    import numpy as np
    from checks.colour import by_colour, by_rows
    import refbrief_image as ri

    fx0, fy0, fx1, fy1 = ref_info["box"]
    ffh = max(1, fy1 - fy0)
    f_head = np.zeros_like(ref_info["fg"])
    f_head[fy0 : int(fy0 + 0.28 * ffh), fx0:fx1] = True
    f_reg = ref_info["fg"] & f_head

    is_front = yaw in (0, 0.0) or (yaw is None and ctx.pose_info(info)["summary"].get("label") == "front")
    if not is_front:
        rp = ctx.pose_info(ref_info)
        pts, conf = rp["pts_arr"], rp["conf_arr"]
        face_pts = np.array([pts[i] for i in range(40, 91) if conf[i] >= 0.3])
        if len(face_pts) >= 8:
            ex0, ey0 = face_pts[:, 0].min(), face_pts[:, 1].min()
            ex1, ey1 = face_pts[:, 0].max(), face_pts[:, 1].max()
            ew, eh = ex1 - ex0, ey1 - ey0
            f_reg[
                max(0, int(ey0 - 0.25 * eh)) : min(f_reg.shape[0], int(ey1 + 0.25 * eh)),
                max(0, int(ex0 - 0.18 * ew)) : min(f_reg.shape[1], int(ex1 + 0.18 * ew)),
            ] = False

    if int(f_reg.sum()) < 200:
        return {"pass": True, "retention_min": 1.0, "limit": LIMITS["accent_retention_min"], "missing": [], "checked": 0}

    px = ref_info["rgb"][f_reg]
    lab_cv = cv2.cvtColor(px[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    cv2.setRNGSeed(1)
    stride = max(1, len(lab_cv) // 24000)
    sample_cv = np.ascontiguousarray(lab_cv[::stride])
    k = min(6, len(sample_cv))
    _, _, centres = cv2.kmeans(
        sample_cv, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS
    )
    lbl = by_rows(lambda band: ((band[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2).argmin(axis=1).astype(np.int32), lab_cv)
    del lab_cv
    hx0, hy0, hx1, hy1 = ri.bbox(f_reg)   # the labelled map only spans the head
    lbl_map = np.full((hy1 - hy0, hx1 - hx0), -1, np.int8)
    lbl_map[f_reg[hy0:hy1, hx0:hx1]] = lbl
    big = int(np.bincount(lbl.ravel()).argmax())
    r_area = float(max(1, ref_info["fg"].sum()))

    cx0, cy0, cx1, cy1 = info["box"]
    cfh = max(1, cy1 - cy0)
    c_head = np.zeros_like(info["fg"])
    c_head[cy0 : int(cy0 + 0.30 * cfh), cx0:cx1] = True
    c_reg = info["fg"] & c_head
    c_px = info["rgb"][c_reg]

    def _close(pixels, lab):
        return int(np.count_nonzero(by_colour(lambda band: ri.delta_e(_lab32(band), lab) <= 12.0, pixels)))

    c_area = float(max(1, info["fg"].sum()))

    rw, rh = full_ref_size if full_ref_size is not None else ref_info["size"]
    ox, oy = crop_offset if crop_offset is not None else (0, 0)
    ox, oy = ox + hx0, oy + hy0
    worst = 1.0
    checked = 0
    missing = []
    for c in range(len(centres)):
        if c == big or float(np.linalg.norm(centres[c] - centres[big])) < 25.0:
            continue
        n, comp, stats, _ = cv2.connectedComponentsWithStats((lbl_map == c).astype(np.uint8), 8)
        parts = [i for i in range(1, n) if 0.0003 <= stats[i, cv2.CC_STAT_AREA] / r_area <= max_area_share]
        if not parts:
            continue
        med_lab = np.median(_lab32(px[lbl == c]), axis=0)
        f_hits = _close(px, med_lab) / r_area
        if f_hits < 0.0003:
            continue
        checked += 1
        c_hits = _close(c_px, med_lab) / c_area if len(c_px) else 0.0
        ratio = round(c_hits / f_hits, 3)
        if ratio < worst:
            worst = ratio
        if ratio < LIMITS["accent_retention_min"]:
            best_i = max(parts, key=lambda i: stats[i, cv2.CC_STAT_AREA])
            bx = ri.bbox(comp == best_i)
            if bx is not None:
                bx = [bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy]
            missing.append({
                "hex": ri.hex_of(ri.lab_to_srgb(med_lab)),
                "retention": ratio,
                "ref_box": _norm_box(bx, rw, rh),
            })

    ok = not missing
    return {
        "pass": ok,
        "why": f"missing head accent {missing[0]['hex']} (retention {missing[0]['retention']})" if missing else None,
        "retention_min": worst,
        "limit": LIMITS["accent_retention_min"],
        "missing": missing,
        "checked": checked,
    }


def check_accents(ctx: Context, info: dict, ref_info: dict, yaw: float | None = None) -> dict:
    """Check preservation of small distinct-colour head/hair accessories using the 1x head crop by default."""
    if info["crop_px"] is not None or ref_info["crop_px"] is not None:
        return _check_accents_region(ctx, info, ref_info, yaw)

    # Default to native 1x head crop (no upscaling) where small ornaments exceed the 0.03% area gate,
    # combined with full-frame check so lower-head/collar ornaments are also covered.
    cb = ctx.pose_info(info)["regions_px"].get("head")
    rb = ctx.pose_info(ref_info)["regions_px"].get("head")
    full_res = _check_accents_region(ctx, info, ref_info, yaw)
    if cb and rb and (cb[2] - cb[0]) >= 32 and (cb[3] - cb[1]) >= 32 and (rb[2] - rb[0]) >= 32 and (rb[3] - rb[1]) >= 32:
        c_head = ctx.load_image(info["path"], tuple(cb))
        r_head = ctx.load_image(ref_info["path"], tuple(rb))
        head_res = _check_accents_region(
            ctx, c_head, r_head, yaw, crop_offset=(rb[0], rb[1]), full_ref_size=tuple(ref_info["size"]), max_area_share=0.06
        )
        seen_hex = {m["hex"] for m in head_res["missing"]}
        merged_missing = list(head_res["missing"]) + [m for m in full_res["missing"] if m["hex"] not in seen_hex]
        ok = not merged_missing
        return {
            "pass": ok,
            "why": f"missing head accent {merged_missing[0]['hex']} (retention {merged_missing[0]['retention']})" if merged_missing else None,
            "retention_min": min(head_res["retention_min"], full_res["retention_min"]),
            "limit": LIMITS["accent_retention_min"],
            "missing": merged_missing,
            "checked": head_res["checked"] + full_res["checked"],
            "mode": "head_crop_1x",
        }
    return full_res


def _downscale_pair_if_huge(rgb, fg, max_side: int = 1536):
    import numpy as np
    from PIL import Image

    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb, fg
    sc = float(max_side) / max(h, w)
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    s_rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS), dtype=np.uint8)
    s_fg = np.asarray(Image.fromarray(fg.astype(np.uint8) * 255).resize((nw, nh), Image.Resampling.NEAREST)) > 0
    return s_rgb, s_fg


def check_feet(info: dict, ref_info: dict, yaw: float | None = None, *, gating: bool = False) -> dict:
    import refset_feet as rf

    y = float(yaw or 0.0) % 360.0
    side_on = y in (45.0, 90.0, 270.0, 315.0)
    r_rgb, r_fg = _downscale_pair_if_huge(ref_info["rgb"], ref_info["fg"])
    c_rgb, c_fg = _downscale_pair_if_huge(info["rgb"], info["fg"])
    res = rf.measure_arrays(r_rgb, r_fg, c_rgb, c_fg, side_on=side_on)
    raw_ok = bool(res.get("ok"))
    return {
        "pass": raw_ok if gating else True,
        "advisory": not gating,
        "would_fail": not raw_ok,
        "why": (res.get("why") or f"feet mismatch: {','.join(res.get('failing', []))}") if not raw_ok else None,
        **{k: res.get(k) for k in ("shoe_dab", "shoe_de", "heel_gap", "ankle_de", "ankle_skin", "failing")},
    }


def check_diff(ctx: Context, info: dict, ref_info: dict) -> dict:
    """Answer what changed between IMAGE and --ref (colour, shape, position, missing/appeared parts)."""
    import numpy as np
    from scipy import ndimage as ndi
    import refbrief_image as ri

    w, h = info["size"]
    rw, rh = ref_info["size"]
    same_canvas = (w, h) == (rw, rh)
    cb, rb = info["box_norm"], ref_info["box_norm"]
    pos_shift = [round(0.5 * (cb[0] + cb[2]) - 0.5 * (rb[0] + rb[2]), 4),
                 round(0.5 * (cb[1] + cb[3]) - 0.5 * (rb[1] + rb[3]), 4)]
    scale_ratio = round((cb[3] - cb[1]) / max(1e-4, rb[3] - rb[1]), 4)
    width_ratio = round(((cb[2] - cb[0]) / max(1e-4, cb[3] - cb[1])) / ((rb[2] - rb[0]) / max(1e-4, rb[3] - rb[1])), 4)

    sil_iou = None
    region_changes = []
    if same_canvas:
        rgb_a, fa = _downscale_pair_if_huge(info["rgb"], info["fg"])
        rgb_b, fb = _downscale_pair_if_huge(ref_info["rgb"], ref_info["fg"])
        dh, dw = rgb_a.shape[:2]
        lab_a, lab_b = _lab32(rgb_a), _lab32(rgb_b)
        union = int((fa | fb).sum())
        sil_iou = round(int((fa & fb).sum()) / max(1, union), 4)
        # When both images share the same pose/silhouette, localize changed connected regions
        if sil_iou >= 0.78 and union > 0:
            de_map = ri.delta_e(lab_b, lab_a)
            diff_m = (fa ^ fb) | ((fa & fb) & (de_map > 14.0))
            diff_m = ndi.binary_opening(diff_m, iterations=1)
            lbl, n = ndi.label(diff_m)
            min_px = max(16, int(0.0002 * union))
            blobs = []
            areas = np.bincount(lbl.ravel(), minlength=n + 1)
            for idx in np.flatnonzero(areas[1:] >= min_px) + 1:   # noise can leave a hundred thousand specks
                comp = lbl == idx
                area = int(areas[idx])
                bx = _norm_box(ri.bbox(comp), dw, dh)
                in_a = float(fa[comp].mean())
                in_b = float(fb[comp].mean())
                med_b = np.median(lab_b[comp], axis=0)
                med_a = np.median(lab_a[comp], axis=0)
                hex_b = ri.hex_of(ri.lab_to_srgb(med_b))
                hex_a = ri.hex_of(ri.lab_to_srgb(med_a))
                de_val = round(float(ri.delta_e(med_b, med_a)), 1)
                if in_a < 0.25 and in_b > 0.75:
                    kind = "missing"
                elif in_a > 0.75 and in_b < 0.25:
                    kind = "appeared"
                else:
                    # Distinguish painted-out sub-part (cand matches surrounding border of blob) from recolour
                    ring = ndi.binary_dilation(comp, iterations=3) & ~comp & fa
                    if ring.any():
                        surr_lab = np.median(lab_a[ring], axis=0)
                        d_a_surr = float(ri.delta_e(med_a, surr_lab))
                        d_b_surr = float(ri.delta_e(med_b, surr_lab))
                        if d_b_surr > 18.0 and d_a_surr < 8.0:
                            kind = "missing"
                        elif d_a_surr > 18.0 and d_b_surr < 8.0:
                            kind = "appeared"
                        else:
                            kind = "recoloured"
                    else:
                        kind = "recoloured"
                blobs.append({
                    "kind": kind,
                    "zone": _zone_of(bx, cb),
                    "box": bx,
                    "area_share": round(area / union, 4),
                    "from_hex": hex_b,
                    "to_hex": hex_a,
                    "de": de_val,
                })
            blobs.sort(key=lambda b: -b["area_share"])
            region_changes = blobs[:12]

    pal = check_palette(info, ref_info)
    colour_changes = pal.get("unmatched", [])
    return {
        "same_canvas": same_canvas,
        "silhouette_iou": sil_iou,
        "position_shift": pos_shift,
        "scale_ratio": scale_ratio,
        "width_ratio": width_ratio,
        "colour_changes": colour_changes,
        "region_changes": region_changes,
    }


def _dwpose_hand_detector(ctx: Context):
    """DWPose 21-keypoint hand detector adapter for hand_check (use_mediapipe=False)."""
    import numpy as np

    dw = ctx.dwpose()

    def _detect_one(rgb):
        h, w = rgb.shape[:2]
        box = np.array([0, 0, w, h], np.float32)
        pts, conf = dw.keypoints(np.ascontiguousarray(rgb), box)
        best = None
        for idx in (range(91, 112), range(112, 133)):
            c = float(np.mean([conf[i] for i in idx]))
            if c >= 0.35 and (best is None or c > best[0]):
                best = (c, [[float(pts[i][0]), float(pts[i][1])] for i in idx])
        return [{"keypoints": best[1], "confidence": best[0], "handedness": ""}] if best else []

    def detect(rgb):
        import numpy as np

        h, w = rgb.shape[:2]
        orig = _detect_one(rgb)
        flip_raw = _detect_one(np.ascontiguousarray(rgb[:, ::-1]))
        flip = [{"keypoints": [[float(w - pt[0]), float(pt[1])] for pt in it["keypoints"]],
                 "confidence": it["confidence"], "handedness": ""} for it in flip_raw]
        return {"orig": orig, "flip": flip, "hires": []}

    return detect


@contextlib.contextmanager
def _quiet_native_stderr():
    """Silence C++ LiteRT / absl INFO chatter on fd 2 so `2>&1` pipes remain pure JSON."""
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 2)
        os.close(devnull)
    except OSError:
        yield
        return
    try:
        yield
    finally:
        try:
            os.dup2(saved, 2)
        finally:
            os.close(saved)


def check_hands(ctx: Context, info: dict, *, use_mediapipe: bool = True, detector=None) -> dict:
    """Inspect hands (hand crop/close-up directly, or detected hands on a full-body view)."""
    import numpy as np
    from PIL import Image
    import refset_poseagree as rp

    import hand_check as hc

    w, h = info["size"]
    det_fn = detector if detector is not None else (None if use_mediapipe else _dwpose_hand_detector(ctx))

    def _eval_crop(crop_rgb, box_px, wrist_dir=None):
        with (_quiet_native_stderr() if det_fn is None else contextlib.nullcontext()):
            res = hc.measure(crop_rgb, wrist_dir=wrist_dir, detector=det_fn)
        ok_raw = res["ok"]
        v_str = res.get("verdict") or ("cannot_judge" if ok_raw is None else ("accept" if ok_raw else "reject"))
        out_c = {
            "pass": None if ok_raw is None else bool(ok_raw),
            "verdict": v_str,
            "finger_count": res["finger_count"],
            "second_finger_count": res["second_finger_count"],
            "confidence": res["confidence"],
            "hand_outline": res["hand_outline"],
            "ghost_sliver_px": res["ghost_sliver_px"],
            "rank_score": res["rank_score"],
            "failed": res["failed"],
            "box": _norm_box(box_px, w, h),
        }
        if res.get("cannot_judge_reason"):
            out_c["cannot_judge_reason"] = res["cannot_judge_reason"]
        return out_c

    if info["crop_px"] is not None:
        r = _eval_crop(info["rgb"], [0, 0, w, h])
        why = r.get("cannot_judge_reason") if r["pass"] is None else (",".join(r["failed"]) or None)
        return {
            "pass": r["pass"],
            "verdict": r["verdict"],
            "why": why,
            "evaluated": 1,
            "hands": {"crop": r},
            "failed": r["failed"],
            **({"cannot_judge": {"crop": r["cannot_judge_reason"]}} if r.get("cannot_judge_reason") else {}),
        }

    p = ctx.pose_info(info)
    fscore = p["summary"].get("figure_score", 0.0)
    has_body_hands = fscore >= 0.30 and any(
        p["regions_px"].get(s) is not None and (p["regions_px"][s][2] - p["regions_px"][s][0]) >= 28
        for s in ("l_hand", "r_hand")
    )
    if not has_body_hands:
        r = _eval_crop(info["rgb"], [0, 0, w, h])
        why = r.get("cannot_judge_reason") if r["pass"] is None else (",".join(r["failed"]) or None)
        return {
            "pass": r["pass"],
            "verdict": r["verdict"],
            "why": why,
            "evaluated": 1,
            "hands": {"closeup": r},
            "failed": r["failed"],
            **({"cannot_judge": {"closeup": r["cannot_judge_reason"]}} if r.get("cannot_judge_reason") else {}),
        }

    hands_out = {}
    failed_all = {}
    cannot_judge_all = {}
    for side in ("l_hand", "r_hand"):
        b = p["regions_px"].get(side)
        if b is None or (b[2] - b[0]) < 28 or (b[3] - b[1]) < 28:
            continue
        short = "l" if side == "l_hand" else "r"
        el, wr = p["body"].get(f"{short}_elbow"), p["body"].get(f"{short}_wrist")
        wdir = None
        if el and wr:
            dv = np.array([wr[0] - el[0], wr[1] - el[1]], float)
            nrm = float(np.linalg.norm(dv))
            if nrm > 1e-3:
                wdir = (dv / nrm).tolist()
        crop_im = np.asarray(Image.fromarray(info["rgb"]).crop(tuple(b)))
        r = _eval_crop(crop_im, b, wrist_dir=wdir)
        hands_out[short] = r
        if r["pass"] is False:
            failed_all[short] = r["failed"]
        elif r["pass"] is None:
            cannot_judge_all[short] = r.get("cannot_judge_reason", "cannot_judge")

    if failed_all:
        ok = False
        verdict = "reject"
        why = "; ".join(f"{k}:{','.join(v[:2])}" for k, v in failed_all.items())
    elif any(r["pass"] is True for r in hands_out.values()):
        ok = True
        verdict = "accept"
        why = None
    else:
        ok = None
        verdict = "cannot_judge"
        why = "; ".join(f"{k}:{v}" for k, v in cannot_judge_all.items()) or "no_judgeable_hand"
    out_h = {
        "pass": ok,
        "verdict": verdict,
        "why": why,
        "evaluated": len(hands_out),
        "hands": hands_out,
        "failed": failed_all,
    }
    if cannot_judge_all:
        out_h["cannot_judge"] = cannot_judge_all
    return out_h


def check_poseagree(info: dict, ref_info: dict) -> dict:
    import refset_poseagree as rp

    w, h = info["size"]
    if info["rgb"].shape != ref_info["rgb"].shape:
        return {"pass": False, "why": f"canvas size mismatch {info['size']} vs {ref_info['size']}"}
    m = rp.measure(ref_info["rgb"], info["rgb"])
    v = rp.verdict(m)
    norm_islands = [{"area": i["area"], "box": _norm_box(i["box"], w, h)} for i in m.get("island_boxes", [])]
    return {
        "pass": v["ok"],
        "why": ", ".join(f"{k}={val}" for k, val in v["failed"].items()) if not v["ok"] else None,
        "outside_change": m["outside_change"],
        "behind_change": m["behind_change"],
        "islands": m["islands"],
        "island_boxes": norm_islands,
        **({"islands_note": "not measured: loose hair pieces need the character's hair hue band"}
           if m["islands"] is None else {}),
        "failed": v["failed"],
        "advisory_fails": v["advisory_fails"],
    }


def check_rotation(info: dict, ref_info: dict, yaw: float | None = None) -> dict:
    import refset_rotation as rr

    if info["rgb"].shape != ref_info["rgb"].shape:
        return {"pass": False, "why": f"canvas size mismatch {info['size']} vs {ref_info['size']}"}
    if yaw is not None and float(yaw) == 360.0:
        res = rr.drift_360(ref_info["rgb"], info["rgb"], front_fg=ref_info["fg"], end_fg=info["fg"])
        mode = "drift_360"
    else:
        res = rr.row_disagreement(ref_info["rgb"], info["rgb"], fg_a=ref_info["fg"], fg_b=info["fg"])
        mode = "row_disagreement"
    return {
        "pass": res["ok"],
        "why": "; ".join(res["reasons"]) if res["reasons"] else None,
        "mode": mode,
        **{k: v for k, v in res.items() if k != "ok"},
    }


def check_items_batch(infos: list[dict], item_names: list[str], *, device: str = "cuda", predictor=None) -> list[dict]:
    """Run SAM 3 text-prompted segmentation across all candidate images in ONE batch."""
    import subprocess
    import numpy as np
    from PIL import Image
    import segment as seg
    import refbrief_image as ri

    names = list(dict.fromkeys(n.strip() for n in item_names if n.strip())) or list(DEFAULT_ITEM_PROBES)
    explicit = bool(item_names)
    with _scratch() as tmp:
        tmp_p = Path(tmp)
        batch = []
        for idx, inf in enumerate(infos):
            img_path = tmp_p / f"in_{idx}.png"
            inf["pil"].save(img_path)
            batch.append({
                "image": str(img_path),
                "view": "inspect",
                "yaw": 0,
                "out": str(tmp_p / f"out_{idx}"),
                "stem": "el",
                "elements": [{"id": n, "desc": n, "side": "center"} for n in names],
            })
        try:
            docs = seg.segment_batch(batch, engine="sam3", threshold=0.5, device="auto", predictor=predictor, priority=1, legacy_format=True)
        except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError) as exc:
            return [{"pass": None, "advisory": True, "note": f"SAM 3 unavailable ({type(exc).__name__})",
                     "present": [], "missing": [], "items": {}} for _ in infos]
        results = []
        for inf, entry, doc in zip(infos, batch, docs):
            w, h = inf["size"]
            fg = inf["fg"]
            fg_area = max(1, int(fg.sum()))
            found_items = {}
            out_dir = Path(entry["out"])
            for e in doc.get("elements", []):
                mpath = out_dir / e["mask"]
                if not mpath.is_file():
                    continue
                m = (np.asarray(Image.open(mpath)) > 0) & fg
                if not m.any():
                    continue
                sw = ri.swatches(inf["rgb"], m, k=3, min_share=0.10, seed=0)
                found_items[e["name"]] = {
                    "type": e.get("type"),
                    "box": _norm_box(ri.bbox(m), w, h),
                    "share": round(float(m.sum()) / fg_area, 4),
                    "hex": sw[0]["hex"] if sw else None,
                    "lab": sw[0]["lab"] if sw else None,
                    "score": e["scores"][0] if e.get("scores") else None,
                }
            present = sorted(found_items)
            missing = [n for n in names if n not in found_items]
            ok = (not missing) if explicit else bool(present)
            results.append({
                "pass": ok,
                "why": f"missing items: {', '.join(missing)}" if not ok else None,
                "present": present,
                "missing": missing if explicit else [],
                "items": found_items,
            })
        return results


def check_similarity_batch(infos: list[dict], ref_info: dict | None, prompt: str | None, yaw: float | None, device: str = "cpu") -> list[dict]:
    """Compute DINOv3 (figure & head) and SigLIP similarities in ONE batched model load."""
    import numpy as np
    import design_views
    import dircheck

    n = len(infos)
    out = [{"pass": True} for _ in range(n)]

    # 1. DINOv3 ViT-L figure and head cosine against --ref
    if ref_info is not None:
        wpath = dircheck.find_dinov3_weights()
        if wpath is not None:
            def _fh(inf):
                cleaned, mask, _ = design_views.extract_foreground(inf["rgba"])
                return [dircheck.embedding_view(crop(cleaned, mask))
                        for crop in (design_views._subject_crop_rgba, design_views._head_crop_rgba)]

            pairs = [_fh(inf) for inf in infos] + [_fh(ref_info)]
            crops = [p[0] for p in pairs] + [p[1] for p in pairs]
            emb, _ = dircheck._compute_dinov3_embeddings(crops, wpath, device_pref=device)
            emb = np.asarray(emb, dtype=np.float64)
            m = len(pairs)
            r_fig, r_head = emb[n], emb[m + n]
            is_back = yaw is not None and (float(yaw) % 360.0) in (135.0, 180.0, 225.0)
            lim = 0.55 if is_back else 0.70
            for i in range(n):
                f_sim = round(float(emb[i] @ r_fig), 4)
                h_sim = round(float(emb[m + i] @ r_head), 4)
                ok = f_sim >= lim
                out[i].update({
                    "pass": ok,
                    "why": None if ok else f"DINOv3 figure similarity {f_sim} < {lim}",
                    "dino_figure": f_sim,
                    "dino_head": h_sim,
                    "dino_limit": lim,
                })
        else:
            for i in range(n):
                out[i]["dino_note"] = "DINOv3 weights not staged"

    # 2. SigLIP image-image & image-text cosine when weights are staged
    siglip_root = None
    from paths import code_root, runtime_home

    extra_dirs = [Path(p) for p in os.environ.get("ARTPIPE_EXTRA_MODELS", "").split(os.pathsep) if p]
    for models_dir in (*extra_dirs, runtime_home / "models", code_root / "models"):
        if (models_dir / "siglip-base-patch16-224/model.safetensors").is_file():
            siglip_root = models_dir / "siglip-base-patch16-224"
            break
    if siglip_root is not None and (ref_info is not None or prompt):
        try:
            import torch
            from PIL import Image
            from transformers import SiglipModel, SiglipTokenizer

            model = SiglipModel.from_pretrained(siglip_root, local_files_only=True).eval()
            pil_list = [Image.fromarray(inf["rgb"]).resize((224, 224), Image.Resampling.BICUBIC) for inf in infos]
            if ref_info is not None:
                pil_list.append(Image.fromarray(ref_info["rgb"]).resize((224, 224), Image.Resampling.BICUBIC))
            arr = np.stack([np.asarray(im, np.float32) / 255.0 for im in pil_list])
            arr = (arr - 0.5) / 0.5
            px_t = torch.from_numpy(arr.transpose(0, 3, 1, 2))
            with torch.inference_mode():
                im_feat = model.get_image_features(pixel_values=px_t)
                im_feat = torch.nn.functional.normalize(im_feat.float(), dim=-1).numpy()
                txt_feat = None
                if prompt:
                    tok = SiglipTokenizer.from_pretrained(siglip_root, local_files_only=True)
                    tin = tok([prompt], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                    tf = model.get_text_features(**tin)
                    txt_feat = torch.nn.functional.normalize(tf.float(), dim=-1).numpy()[0]
            for i in range(n):
                if ref_info is not None:
                    out[i]["siglip_ref"] = round(float(im_feat[i] @ im_feat[n]), 4)
                if txt_feat is not None:
                    out[i]["siglip_prompt"] = round(float(im_feat[i] @ txt_feat), 4)
            del model
        except Exception as exc:
            for i in range(n):
                out[i]["siglip_note"] = str(exc)[:160]
    return out


def check_brief_batch(ctx: Context, infos: list[dict], brief_folder: str | Path, view: str = "front", *, predictor=None) -> list[dict]:
    """Grade images against `--brief` targets and rank roles worst-first."""
    # One implementation: refbrief_check grades every image (crops are written to a scratch file first).
    import refbrief_check as rbc
    from PIL import Image

    with _scratch() as tmp:
        paths = []
        for k, inf in enumerate(infos):
            if inf["crop_px"] is None:
                paths.append(inf["path"])
            else:
                crop_path = Path(tmp) / f"crop-{k}.png"
                inf["pil"].save(crop_path)
                paths.append(str(crop_path))
        import refbrief_steps as rs

        pose_cb = lambda rgb: rs.dwpose_points(rgb, detector=ctx.dwpose())
        try:
            doc_out = rbc.check(brief_folder, paths, out=tmp, view=view, predictor=predictor, pose_fn=pose_cb)
            raw_results = doc_out["results"]
        except ValueError:
            raw_results = []
            for idx_p, one_p in enumerate(paths):
                sub_out = Path(tmp) / f"single_{idx_p}"
                sub_out.mkdir(exist_ok=True)
                try:
                    d1 = rbc.check(brief_folder, [one_p], out=sub_out, view=view, predictor=predictor, pose_fn=pose_cb)
                    raw_results.append(d1["results"][0])
                except ValueError as exc:
                    raw_results.append({"image": one_p, "pass": False, "fails": ["figure"], "figure": {"pass": False, "note": str(exc)}})
    wrapped = []
    for r in raw_results:
        roles = []
        for role_name in (*rbc.GATES, "face"):
            rec = r.get(role_name)
            if not isinstance(rec, dict):
                continue
            p_val = rec.get("pass")
            sev = 0 if p_val is False else (1 if p_val is None else 2)
            roles.append({"role": role_name, "pass": p_val, "_sev": sev, **{k: v for k, v in rec.items() if k != "pass"}})
        roles.sort(key=lambda x: x.pop("_sev"))
        unmeasured = [x["role"] for x in roles if x["pass"] is None
                      and x["role"] in ("figure", "items", "style")]
        wrapped.append({
            "pass": bool(r.get("pass")),
            "why": (f"failed roles: {', '.join(r.get('fails', []))}" if r.get("fails") else
                    f"not measurable against this brief: {', '.join(unmeasured)}" if not r.get("pass") else None),
            "fails": r.get("fails", []),
            "advisory_fails": r.get("advisory_fails", []),
            "roles_ranked": [{"role": x["role"], "pass": x["pass"]} for x in roles],
            "roles": {x["role"]: {k: v for k, v in x.items() if k != "role"} for x in roles},
        })
    return wrapped


def check_lookreview_batch(infos: list[dict], ref_info: dict, brief_text: str = "Match the reference character design.", device: str | None = None) -> list[dict]:
    """Wrap capabilities.lookreview.run (local Qwen3-VL-4B-Instruct)."""
    from capabilities.lookreview import run as lr

    if device is None:
        import host_info
        import setup_settings
        import torch
        raw_cnt = torch.cuda.device_count() if (torch.cuda.is_available() and hasattr(torch.cuda, "device_count")) else (1 if torch.cuda.is_available() else 0)
        cuda_cnt = raw_cnt if isinstance(raw_cnt, int) else (1 if torch.cuda.is_available() else 0)
        dev_str, _ = host_info.resolve_runtime_device(
            "auto", cuda_count=cuda_cnt, configured=setup_settings.configured_gpu_device()
        )
        device = "cpu" if dev_str == "cpu" else "cuda"

    with _scratch() as tmp:
        tmp_p = Path(tmp)
        ref_p = tmp_p / "ref.png"
        ref_info["pil"].save(ref_p)
        take_paths = []
        for i, inf in enumerate(infos):
            tp = tmp_p / f"take_{i}.png"
            inf["pil"].save(tp)
            take_paths.append(str(tp))
        step = {"takes": take_paths, "reference": str(ref_p), "brief": brief_text, "device": device}
        report_path = lr.run(step, tmp_p, lambda p: Path(p), None)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        out = []
        for row in report["takes"]:
            ok = not row.get("review") and row.get("drift", 1.0) <= 0.45 and row.get("adherence", 0.0) >= 0.55
            out.append({
                "pass": ok,
                "why": ", ".join(row.get("review", [])) or (None if ok else f"drift={row.get('drift')}, adherence={row.get('adherence')}"),
                **{k: row.get(k) for k in ("drift", "adherence", "confidence", "text", "review") if k in row},
            })
        return out


def ask_vlm_counted(info: dict, question: str, ref_info: dict | None = None) -> dict:
    """One explicit, counted VLM call via vlm_client.ask (never returns images)."""
    import vlm_client

    if not vlm_client.configured():
        return {
            "question": question,
            "answer": None,
            "error": "no vision endpoint is configured (./art config --explain roles.vision)",
            "cost": {"vlm_calls": 0, "images": 0, "seconds": 0.0, "est_tokens": 0},
        }
    imgs = [info["pil"]]
    prompt = f"Answer concisely in plain text (numbers and short words, <=60 words).\nQuestion: {question}"
    if ref_info is not None:
        imgs.append(ref_info["pil"])
        prompt = "Image 1 is the candidate under inspection. Image 2 is the reference.\n" + prompt
    input_tokens = 1100 * len(imgs) + max(1, len(prompt) // 4)
    t0 = time.monotonic()
    try:
        ans = vlm_client.ask(prompt, imgs)
    except vlm_client.RequestFailed as exc:
        result = exc.result
        return {"question": question, "answer": None, "error": result["error"], "outcome": result["outcome"],
                "attempts": result["attempts"],
                "cost": {"vlm_calls": len(result["attempts"]), "images": len(imgs),
                         "seconds": result["seconds"], "est_tokens": input_tokens * len(result["attempts"])}}
    cached = bool(getattr(ans, "cached", False))
    attempts = getattr(ans, "result", {}).get("attempts", [])
    elapsed = round(time.monotonic() - t0, 2)
    est_tokens = 0 if cached else input_tokens * (len(attempts) or 1) + len(ans) // 4
    return {
        "question": question,
        "answer": ans.strip(),
        "cached": cached,
        "attempts": attempts,
        "cost": {"vlm_calls": 0 if cached else (len(attempts) or 1), "images": len(imgs),
                 "seconds": elapsed, "est_tokens": est_tokens},
    }


# ---------------------------------------------------------------- scoring & orchestration


def _score_checks(checks: dict) -> tuple[bool, list[str], dict[str, str], float]:
    """Compute overall pass/fail, ordered failing check names (worst first), reasons, and rank score."""
    fails = []
    reasons = {}
    penalties = 0.0
    bonuses = 0.0

    for name, rec in checks.items():
        if not isinstance(rec, dict):
            continue
        if rec.get("advisory") or "pass" not in rec or rec["pass"] is None:
            continue
        if rec["pass"] is False:
            fails.append(name)
            reasons[name] = rec.get("why") or "failed"
            penalties += 2.5

    # Continuous quality tie-breakers (higher = cleaner margin inside limits)
    seam_v = (checks.get("seams") or {}).get("seam")
    if isinstance(seam_v, (int, float)):
        bonuses += max(-1.5, min(0.5, (LIMITS["seam_max"] - float(seam_v)) / LIMITS["seam_max"] * 0.5))
    col_v = (checks.get("palette") or {}).get("unmatched_de")
    if isinstance(col_v, (int, float)):
        bonuses += max(-1.5, min(0.5, (LIMITS["unmatched_colour_de_max"] - float(col_v)) / LIMITS["unmatched_colour_de_max"] * 0.5))
    fob_v = (checks.get("front_on_back") or {}).get("grad_corr")
    if isinstance(fob_v, (int, float)) and (checks.get("front_on_back") or {}).get("applicable"):
        bonuses += max(-1.5, min(0.4, (LIMITS["fob_grad_corr_max"] - float(fob_v)) / LIMITS["fob_grad_corr_max"] * 0.4))
    prop = checks.get("proportions") or {}
    if isinstance(prop.get("bbox_width_ratio"), (int, float)) and not prop.get("arms_wide"):
        over = max(0.0, float(prop["bbox_width_ratio"]) - 1.0)
        bonuses -= min(1.0, over * 4.0)
    acc_v = (checks.get("accents") or {}).get("retention_min")
    if isinstance(acc_v, (int, float)):
        bonuses += min(0.3, float(acc_v) * 0.3)
    fscore = (checks.get("pose") or {}).get("figure_score")
    if isinstance(fscore, (int, float)):
        bonuses += min(0.3, float(fscore) * 0.3)
    dino_v = (checks.get("similarity") or {}).get("dino_figure")
    if isinstance(dino_v, (int, float)):
        bonuses += min(0.5, float(dino_v) * 0.5)
    hands_map = (checks.get("hands") or {}).get("hands") or {}
    if isinstance(hands_map, dict) and hands_map:
        hranks = [h["rank_score"] for h in hands_map.values() if isinstance(h, dict) and isinstance(h.get("rank_score"), (int, float))]
        if hranks:
            bonuses += max(-1.0, min(0.8, (min(hranks) - 8.0) * 0.15))

    passed = len(fails) == 0
    base = 8.5 if passed else max(0.5, 6.5 - penalties)
    score = round(max(0.0, min(10.0, base + bonuses)), 3)
    return passed, fails, reasons, score


# Checks that need DWPose person keypoints, whose ONNX weights have no install lock.
POSE_CHECKS = frozenset(("figures", "pose", "turnangle", "front_on_back", "proportions", "accents", "hands"))


def select_checks(requested: list[str] | None, *, has_ref: bool, has_brief: bool, has_yaw: bool, has_ask: bool, has_items: bool) -> list[str]:
    if requested:
        flat = [c.strip() for part in requested for c in part.split(",") if c.strip()]
        if "all" in flat:
            flat = [k for k in CATALOG if k != "vlm" and (k not in ("watermark", "vision") or k in flat)]
        elif "fast" in flat:
            flat = [k for k, v in CATALOG.items() if (v["default"] and k != "brief")
                    or (k in ("watermark", "vision") and k in flat)]
        unknown = [c for c in flat if c not in CATALOG and c not in ("hands_mp", "hands_fast")
                   and not c.startswith("user:")]
        if unknown:
            raise ValueError(f"Unknown checks {unknown}; see ./art inspect --list")
        out = list(dict.fromkeys(flat))
        if has_ask and "vlm" not in out:
            out.append("vlm")
        return out

    out = ["basics", "figures", "palette", "seams", "pose"]
    if has_yaw:
        out.append("turnangle")
    if has_ref:
        for name in ("front_on_back", "proportions", "accents", "feet", "diff"):
            if name not in out:
                out.append(name)
    if has_items and "items" not in out:
        out.append("items")
    if has_brief and "brief" not in out:
        out.append("brief")
    if has_ask and "vlm" not in out:
        out.append("vlm")
    return out


def inspect_images(
    images: list[str | Path],
    *,
    ref: str | Path | None = None,
    brief: str | Path | None = None,
    checks: list[str] | None = None,
    crop: str | None = None,
    crop_ref: bool = False,
    yaw: float | None = None,
    pose: str | None = None,
    mask: str | Path | None = None,
    anchors: dict[str, str] | None = None,
    items: list[str] | None = None,
    prompt: str | None = None,
    ask: str | None = None,
    short: bool = False,
    device: str = "cpu",
    predictor=None,
    hand_detector=None,
    ctx: Context | None = None,
    vision_mode: str = "accurate",
) -> dict:
    """Run selected checks across one or more images in one shared batch context."""
    t0 = time.monotonic()
    item_list = [x.strip() for part in (items or []) for x in part.split(",") if x.strip()]
    chosen = select_checks(
        checks,
        has_ref=ref is not None,
        has_brief=brief is not None,
        has_yaw=yaw is not None,
        has_ask=bool(ask),
        has_items=bool(item_list),
    )
    if "vision" in chosen and crop is not None:
        raise ValueError("vision reviews full images")
    skipped = {}
    if not checks and POSE_CHECKS & set(chosen):
        # Automatic selection runs what this install can; named checks still fail loudly.
        ctx = ctx or Context(device=device)
        try:
            ctx.dwpose()
        except FileNotFoundError as exc:
            skipped = dict.fromkeys(sorted(POSE_CHECKS & set(chosen)), f"skipped: {exc} (no install lock)")
            chosen = [name for name in chosen if name not in POSE_CHECKS]
    user_checks = {}
    if any(name.startswith("user:") for name in chosen):
        import art_config
        from user_extensions import load
        cfg = art_config.load()
        user_checks = {name: load("checks", name[5:], cfg) for name in chosen if name.startswith("user:")}
        if crop is not None:
            raise ValueError("user checks take whole files; pass an already cropped image")
    infos = []
    ref_info = None
    if user_checks and len(chosen) == len(user_checks):
        infos = [{"path": str(img), "crop_norm": None} for img in images]
    else:
        ctx = ctx or Context(device=device)
        crop_spec = parse_crop_spec(crop)
        for img in images:
            cpx = ctx.resolve_crop_px(img, crop_spec) if crop_spec is not None else None
            infos.append(ctx.load_image(img, cpx))
        if ref is not None:
            rcpx = ctx.resolve_crop_px(ref, crop_spec) if (crop_spec is not None and crop_ref) else None
            ref_info = ctx.load_image(ref, rcpx)

    per_img_checks: list[dict] = [{} for _ in infos]

    # Batched model checks
    batch_items = check_items_batch(infos, item_list, device=device, predictor=predictor) if "items" in chosen else None
    batch_sim = check_similarity_batch(infos, ref_info, prompt, yaw, device=device) if "similarity" in chosen else None
    view_name = {0: "front", 90: "side", 180: "back", 270: "side"}.get(int(yaw) % 360 if yaw is not None else 0, "front")
    batch_brief = check_brief_batch(ctx, infos, brief, view=view_name, predictor=predictor) if ("brief" in chosen and brief is not None) else None
    batch_lr = check_lookreview_batch(infos, ref_info, brief_text=prompt or "Match the reference character.", device=device) if ("lookreview" in chosen and ref_info is not None) else None
    visual = None
    if "watermark" in chosen:
        from visual_review import review
        visual = review([inf["path"] for inf in infos], device)

    explicit_feet = bool(checks and any("feet" in c.split(",") for c in checks))
    vlm_calls = 0
    vlm_tokens = 0

    for idx, inf in enumerate(infos):
        cdict = per_img_checks[idx]
        for cname in chosen:
            if cname == "basics":
                cdict["basics"] = check_basics(inf)
            elif cname == "figures":
                cdict["figures"] = check_figures(inf, ctx)
            elif cname == "palette":
                cdict["palette"] = check_palette(inf, ref_info)
            elif cname == "seams":
                cdict["seams"] = check_seams(inf, ref_info, mask)
            elif cname == "pose":
                cdict["pose"] = check_pose(ctx, inf)
            elif cname == "turnangle":
                eff_yaw = yaw if yaw is not None else (ctx.pose_info(inf)["summary"].get("yaw") or 0.0)
                cdict["turnangle"] = check_turnangle(ctx, inf, float(eff_yaw), ref_info, anchors)
            elif cname == "front_on_back" and ref_info is not None:
                cdict["front_on_back"] = check_front_on_back(ctx, inf, ref_info, yaw)
            elif cname == "proportions" and ref_info is not None:
                cdict["proportions"] = check_proportions(ctx, inf, ref_info, yaw, pose)
            elif cname == "accents" and ref_info is not None:
                cdict["accents"] = check_accents(ctx, inf, ref_info, yaw)
            elif cname == "feet" and ref_info is not None:
                cdict["feet"] = check_feet(inf, ref_info, yaw, gating=explicit_feet)
            elif cname == "diff" and ref_info is not None:
                cdict["diff"] = check_diff(ctx, inf, ref_info)
            elif cname in ("hands", "hands_mp", "hands_fast"):
                cdict["hands"] = check_hands(ctx, inf, use_mediapipe=(cname != "hands_fast"), detector=hand_detector)
            elif cname == "poseagree" and ref_info is not None:
                cdict["poseagree"] = check_poseagree(inf, ref_info)
            elif cname == "rotation" and ref_info is not None:
                cdict["rotation"] = check_rotation(inf, ref_info, yaw)
            elif cname == "items" and batch_items is not None:
                cdict["items"] = batch_items[idx]
            elif cname == "similarity" and batch_sim is not None:
                cdict["similarity"] = batch_sim[idx]
            elif cname == "brief" and batch_brief is not None:
                cdict["brief"] = batch_brief[idx]
            elif cname == "lookreview" and batch_lr is not None:
                cdict["lookreview"] = batch_lr[idx]
            elif cname == "vision":
                from visual_review import review_image

                vres = review_image(inf["path"], vision_mode)
                cdict["vision"] = vres
                vlm_calls += sum(not look["cached"] for look in vres["looks"])
            elif cname == "watermark":
                cdict["watermark"] = visual[idx]
            elif cname == "vlm" and ask:
                vres = ask_vlm_counted(inf, ask, ref_info)
                cdict["vlm"] = vres
                vlm_calls += vres["cost"]["vlm_calls"]
                vlm_tokens += vres["cost"]["est_tokens"]
            elif cname in user_checks:
                from user_extensions import measure
                cdict[cname] = measure(user_checks[cname], inf["path"], ref, cfg)

    records = []
    for inf, cdict in zip(infos, per_img_checks):
        passed, fails, reasons, score = _score_checks(cdict)
        rec: dict = {
            "image": inf["path"],
            "pass": passed,
            "verdict": "accept" if passed else "reject",
            "score": score,
            "fails": fails,
        }
        if reasons:
            rec["reasons"] = reasons
        if inf["crop_norm"] is not None:
            rec["crop"] = inf["crop_norm"]
        if not short:
            rec["checks"] = cdict
        elif "vlm" in cdict:
            rec["vlm"] = cdict["vlm"]
        if short and "vision" in cdict:
            rec["vision"] = cdict["vision"]
        if short and user_checks:
            rec["user_checks"] = {name: cdict[name] for name in user_checks}
        records.append(rec)

    elapsed = round(time.monotonic() - t0, 3)
    cost = {"seconds": elapsed, "vlm_calls": vlm_calls, "vlm_est_tokens": vlm_tokens}
    extra = {"skipped": skipped} if skipped else {}

    ok = all(checks.get("vision", {}).get("ok", True) for checks in per_img_checks)
    if len(records) == 1:
        return {"ok": ok, **records[0], **extra, "cost": cost}

    ranked = sorted(range(len(records)), key=lambda i: (records[i]["pass"], records[i]["score"], -len(records[i]["fails"])), reverse=True)
    ranking = [
        {
            "rank": rank_idx + 1,
            "image": records[i]["image"],
            "pass": records[i]["pass"],
            "verdict": records[i]["verdict"],
            "score": records[i]["score"],
            "fails": records[i]["fails"],
            **({"reasons": records[i]["reasons"]} if records[i].get("reasons") else {}),
        }
        for rank_idx, i in enumerate(ranked)
    ]
    best = records[ranked[0]]
    out_doc: dict = {
        "ok": ok,
        "pick": best["image"],
        "pick_pass": best["pass"],
        "pick_score": best["score"],
        "ranking": ranking,
        **extra,
        "cost": cost,
    }
    if not short or "vision" in chosen:
        out_doc["results"] = records
    elif user_checks:
        out_doc["results"] = [{"image": rec["image"], "user_checks": rec["user_checks"]} for rec in records]
    return out_doc


def inspect_batch(
    spec: list | dict,
    *,
    default_ref: str | Path | None = None,
    default_brief: str | Path | None = None,
    default_checks: list[str] | None = None,
    short: bool = False,
    device: str = "cpu",
    predictor=None,
    hand_detector=None,
) -> dict:
    """Evaluate a list of heterogeneous single-image or multi-candidate entries sharing one Context."""
    t0 = time.monotonic()
    if isinstance(spec, list):
        entries = spec
    elif isinstance(spec, dict):
        entries = spec.get("items") or spec.get("cases") or spec.get("slots") or []
    else:
        raise ValueError("--batch JSON must be a list or an object with 'items', 'cases', or 'slots'")

    ctx = Context(device=device)
    out_rows = []
    vlm_calls = 0
    vlm_tokens = 0
    for idx, entry in enumerate(entries):
        imgs = entry.get("candidates") or entry.get("images") or ([entry["image"]] if entry.get("image") else [])
        if not imgs:
            raise ValueError(f"Batch entry {idx} missing 'image' or 'candidates'")
        e_checks = entry.get("checks") or default_checks
        if isinstance(e_checks, str):
            e_checks = [e_checks]
        if not e_checks and str(entry.get("kind", "")).lower() in ("hand", "hand_closeup", "hand_crop"):
            e_checks = ["hands"]
        res = inspect_images(
            imgs,
            ref=entry.get("ref") if "ref" in entry else default_ref,
            brief=entry.get("brief") if "brief" in entry else default_brief,
            checks=e_checks,
            crop=entry.get("crop"),
            crop_ref=bool(entry.get("crop_ref", False)),
            yaw=entry.get("yaw"),
            pose=entry.get("pose"),
            mask=entry.get("mask"),
            anchors=entry.get("anchors"),
            items=entry.get("items"),
            prompt=entry.get("prompt"),
            ask=entry.get("ask"),
            short=short or bool(entry.get("short", False)),
            device=device,
            predictor=predictor,
            hand_detector=hand_detector,
            ctx=ctx,
        )
        vlm_calls += res["cost"]["vlm_calls"]
        vlm_tokens += res["cost"]["vlm_est_tokens"]
        tag = {}
        for k in ("id", "slot"):
            if k in entry:
                tag[k] = entry[k]
        out_rows.append({**tag, **{k: v for k, v in res.items() if k != "ok"}})

    elapsed = round(time.monotonic() - t0, 3)
    return {
        "ok": True,
        "count": len(out_rows),
        "results": out_rows,
        "cost": {"seconds": elapsed, "vlm_calls": vlm_calls, "vlm_est_tokens": vlm_tokens},
    }
