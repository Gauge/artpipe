"""Fast offline tests for character turnarounds, callouts, 3D yaw rigs, consistency reports and byte-exact part edits."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import comfy_graphs
import contract
import design_views
from picture_choice import KLEIN  # noqa: E402
import main
import multiview
import mvadapter_worker
import pose_lib
import registry
import runs
import steer
import visual
from capabilities.portraitset import run as portraitset_run


def _draw_synthetic_character(
    size=(128, 192),
    *,
    top_y=20,
    bottom_y=176,
    center_x=64,
    outfit_rgb=(46, 120, 82),
    outfit_shadow_rgb=(28, 76, 52),
    skin_rgb=(232, 190, 162),
    hair_rgb=(150, 72, 44),
    boot_rgb=(54, 44, 40),
    bg_rgba=(0, 0, 0, 0),
    dust_speck=False,
) -> Image.Image:
    w, h = size
    im = Image.new("RGBA", (w, h), bg_rgba)
    draw = ImageDraw.Draw(im)
    fig_h = bottom_y - top_y
    head_y1 = top_y + round(fig_h * 0.18)
    torso_y1 = top_y + round(fig_h * 0.58)
    leg_y1 = top_y + round(fig_h * 0.88)
    hw = max(8, round(fig_h * 0.11))
    # Hair & face
    draw.rectangle([center_x - hw, top_y, center_x + hw, top_y + round(fig_h * 0.07)], fill=(*hair_rgb, 255))
    draw.rectangle([center_x - hw + 2, top_y + round(fig_h * 0.07), center_x + hw - 2, head_y1], fill=(*skin_rgb, 255))
    # Outfit torso (lit left + shaded right to verify luminance preservation)
    tw = max(10, round(fig_h * 0.15))
    draw.rectangle([center_x - tw, head_y1 + 1, center_x, torso_y1], fill=(*outfit_rgb, 255))
    draw.rectangle([center_x + 1, head_y1 + 1, center_x + tw, torso_y1], fill=(*outfit_shadow_rgb, 255))
    # Legs & boots
    lw = max(6, round(fig_h * 0.09))
    draw.rectangle([center_x - lw, torso_y1 + 1, center_x + lw, leg_y1], fill=(42, 52, 74, 255))
    draw.rectangle([center_x - lw - 1, leg_y1 + 1, center_x + lw + 1, bottom_y - 1], fill=(*boot_rgb, 255))
    if dust_speck:
        im.putpixel((2, 2), (255, 255, 255, 255))
    return im


def _synthetic_dino_embed(crops):
    """Deterministic unit-vector embedding from mean RGB + vertical gradient for offline drift tests."""
    vecs = []
    for rgba in crops:
        rgb = rgba[:, :, :3].astype(np.float32) / 255.0
        top = rgb[: max(1, rgb.shape[0] // 2)].mean(axis=(0, 1))
        bot = rgb[max(0, rgb.shape[0] // 2) :].mean(axis=(0, 1))
        std = rgb.std(axis=(0, 1))
        v = np.concatenate([top - 0.3, bot - 0.3, std, [0.25]]).astype(np.float32)
        v /= max(1e-6, float(np.linalg.norm(v)))
        vecs.append(v)
    return np.stack(vecs, axis=0), "cpu"


class CharsheetTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(exist_ok=True, parents=True)
        td = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)

    def test_pose_3d_yaw_projection_and_occlusion(self):
        front = pose_lib.project("stand_apy", 0)
        three_q = pose_lib.project("stand_apy", 45)
        side = pose_lib.project("stand_apy", 90)
        back = pose_lib.project("stand_apy", 180)

        # Constant vertical joint heights across all 4 turnaround angles
        for idx in (1, 2, 5, 8, 10, 13):
            ys = {p[idx][1] for p in (front, three_q, side, back)}
            self.assertEqual(len(ys), 1, f"joint {idx} height drifted across yaw")

        # Anatomical left/right swaps between front (0) and back (180)
        self.assertLess(front[2][0], 0.5)   # r_sho viewer-left at front
        self.assertGreater(front[5][0], 0.5)
        self.assertGreater(back[2][0], 0.5) # r_sho viewer-right at back
        self.assertLess(back[5][0], 0.5)

        # Every 2D named pose faces forward (r_sho < l_sho, r_eye < l_eye), and kneel lowers hips with one knee grounded
        for pname, pts in pose_lib.POSES.items():
            self.assertLess(pts[2][0], pts[5][0], f"{pname} r_sho/l_sho reversed")
            self.assertLess(pts[14][0], pts[15][0], f"{pname} r_eye/l_eye reversed")
        kneel = pose_lib.POSES["kneel"]
        stand = pose_lib.POSES["stand_apy"]
        self.assertGreaterEqual(kneel[8][1], stand[8][1] + 0.075)  # kneeling hips lowered below standing
        self.assertGreaterEqual(max(kneel[9][1], kneel[12][1]), 0.88)  # one knee rests on the ground

        # Yaw 45/90 handedness matches multiview (MV-Adapter CCW orbit around vertical axis):
        # camera sits on +X (subject's anatomical left side), projecting +Z nose viewer-left (< 0.5).
        mv_ch_0, mv_ch_90 = mvadapter_worker.camera_channels([0, 90], 0)
        mv_pos_0 = [round(2.0 * c - 1.0, 4) for c in mv_ch_0[3:6]]
        mv_pos_90 = [round(2.0 * c - 1.0, 4) for c in mv_ch_90[3:6]]
        self.assertEqual(mv_pos_0, [0.0, -1.0, 0.0])   # front camera on -Y looking along +Y
        self.assertEqual(mv_pos_90, [1.0, 0.0, 0.0])   # yaw-90 camera on +X (subject's anatomical left)
        self.assertLess(three_q[0][0], 0.5)            # nose projects viewer-left at 45 deg
        self.assertLess(side[0][0], 0.5)               # nose projects viewer-left at 90 deg

        # Facial joint occlusion on side (90) and back (180)
        self.assertGreater(front[0][2], 0)  # nose visible at front
        self.assertEqual(back[0][2], 0.0)   # nose occluded at back
        self.assertEqual(back[14][2], 0.0)  # r_eye occluded at back
        self.assertEqual(back[15][2], 0.0)  # l_eye occluded at back
        self.assertGreater(back[16][2], 0)  # ears remain visible at back
        self.assertGreater(back[17][2], 0)
        self.assertEqual(side[14][2], 0.0)  # far (right) eye occluded in 90-deg left-side profile
        self.assertGreater(side[15][2], 0)  # near (left) eye visible in 90-deg left-side profile
        self.assertEqual(side[16][2], 0.0)  # far (right) ear occluded in 90-deg left-side profile
        self.assertGreater(side[17][2], 0)  # near (left) ear visible in 90-deg left-side profile
        self.assertEqual(three_q[16][2], 0.0)  # far (right) ear occluded at 45-deg three-quarter

        # Works on image (character alias) with Klein, pose, and edit
        char_step = main.plan({
            "goal": "character",
            "prompt": "Original hiker in neutral A-pose",
            "pose": "stand_apy",
            "yaw": 45,
            "seed": 11,
            **KLEIN,
        })["steps"][0]
        self.assertIn("control.png", contract.outputs(char_step, {}))
        graph = comfy_graphs.build(char_step)
        self.assertIn("ReferenceLatent", {n["class_type"] for n in graph.values()})

        for bad in (
            {"kind": "pose", "prompt": "x", "yaw": 500},
            {"kind": "character", "prompt": "x", "yaw": 45},
            {"kind": "character", "engine": "sdxl", "prompt": "x", "pose": "stand_apy"},
        ):
            with self.assertRaises(ValueError):
                contract.settings(bad)

    def test_turnaround_callout_part_regen_and_outfit_recolor_on_image(self):
        # 1. Plan a 4-step pipeline: turnaround -> callouts -> regenerate 1 view -> recolor outfit
        turn_views = [
            {"name": "front", "yaw": 0, "pose": "stand_apy", "prompt": "Front A-pose."},
            {"name": "three_quarter", "yaw": 45, "pose": "stand_apy", "prompt": "Three-quarter A-pose."},
            {"name": "side", "yaw": 90, "pose": "stand_apy", "prompt": "Side profile A-pose."},
            {"name": "back", "yaw": 180, "pose": "stand_apy", "prompt": "Back A-pose."},
        ]
        callouts = [
            {"name": "hands", "normalize": False, "size": [128, 128], "prompt": "Gloved hands detail."},
            {"name": "shoes", "normalize": False, "size": [128, 128], "prompt": "Trail boots detail."},
            {"name": "accessories", "normalize": False, "size": [128, 128], "prompt": "Compass clasp detail."},
            {"name": "hair_back", "yaw": 180, "normalize": False, "size": [128, 128], "prompt": "Braided hair from behind."},
        ]
        job = {
            "steps": [
                {
                    "id": "turn",
                    "kind": "character",
                    "size": [128, 192],
                    "cutout": True,
                    "prompt": "Original botanist character.",
                    "views": turn_views,
                    "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "simple",
                    "seed": 21,
                },
                {
                    "id": "details",
                    "kind": "image",
                    "size": [128, 128],
                    "input": "@turn/front.png",
                    "prompt": "Original botanist character callout.",
                    "views": callouts,
                    "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "simple",
                    "seed": 31,
                },
                {
                    "id": "fix_side",
                    "kind": "character",
                    "size": [128, 192],
                    "cutout": True,
                    "base": "@turn",
                    "prompt": "Original botanist character.",
                    "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "simple",
                    "views": [{"name": "side", "yaw": 90, "pose": "stand_apy", "seed": 99, "prompt": "Corrected side profile A-pose."}],
                    "seed": 99,
                },
                {
                    "id": "recolor_outfit",
                    "kind": "character",
                    "base": "@fix_side",
                    "recolor": [{
                        "name": "jacket",
                        "source_color": ["#2e7852", "#1c4c34"],
                        "tolerance": 0.16,
                        "bounds": [0.0, 0.20, 1.0, 0.70],
                        "color": "#8b3a62",
                        "preserve_luminance": True,
                    }],
                    "seed": 100,
                },
            ]
        }
        planned = main.plan(job)
        self.assertEqual(planned["needs"], ["comfy/klein", "comfy/cutout", "cpu"])
        self.assertIsNone(comfy_graphs.build(planned["steps"][3]))
        self.assertIn("three_quarter.png", planned["bundle"]["turn"])
        self.assertIn("hair_back.png", planned["bundle"]["details"])
        self.assertIn("front.png", planned["bundle"]["fix_side"])
        self.assertIn("front.png", planned["bundle"]["recolor_outfit"])

        # Verify single-reference Klein conditioning and varied raw silhouette normalization
        rendered_graphs = []
        raw_spans = [(26, 170), (14, 180), (34, 166), (20, 174)]
        call_idx = [0]

        def fake_render(graph):
            rendered_graphs.append(graph)
            idx = call_idx[0]
            call_idx[0] += 1
            out = self.tmp / f"render_{idx:02d}.png"
            if idx < 4:
                y0, y1 = raw_spans[idx]
                im = _draw_synthetic_character((128, 192), top_y=y0, bottom_y=y1, center_x=56 + idx * 4, dust_speck=(idx == 1))
            elif idx < 8:
                im = _draw_synthetic_character((128, 128), top_y=16, bottom_y=112, center_x=64)
            else:
                # Regenerated side view
                im = _draw_synthetic_character((128, 192), top_y=22, bottom_y=172, center_x=66)
            im.save(out)
            return out

        turn_dir = self.tmp / "turn"
        turn_dir.mkdir()
        turn_json = visual.visual(planned["steps"][0], turn_dir, Path, fake_render)
        turn_doc = json.loads(turn_json.read_text(encoding="utf-8"))
        self.assertEqual(turn_doc["schema"], "artpipe.views.v1")
        self.assertEqual(turn_doc["camera"]["orbit"], "ccw")
        self.assertEqual(turn_doc["camera"]["yaw_90_side"], "left")
        self.assertEqual([v["name"] for v in turn_doc["views"]], ["front", "three_quarter", "side", "back"])
        heights = [v["silhouette_height_px"] for v in turn_doc["views"]]
        self.assertLessEqual(max(heights) - min(heights), 2)
        self.assertTrue((turn_dir / "sheet.png").is_file())

        # Views 1..3 each load at most 2 images (1 character reference + 1 pose skeleton), never accumulating prior views
        for g in rendered_graphs[1:4]:
            loads = [n["inputs"]["image"] for n in g.values() if n["class_type"] == "LoadImage"]
            self.assertEqual(len(loads), 2)
            self.assertTrue(loads[0].endswith("front.png"))
            self.assertTrue(loads[1].endswith("control.png"))

        # Run detail callouts
        det_dir = self.tmp / "details"
        det_dir.mkdir()
        det_step = dict(planned["steps"][1], input=str(turn_dir / "front.png"))
        det_json = visual.visual(det_step, det_dir, Path, fake_render)
        det_doc = json.loads(det_json.read_text(encoding="utf-8"))
        self.assertEqual([v["name"] for v in det_doc["views"]], ["hands", "shoes", "accessories", "hair_back"])
        self.assertTrue(all(not v["normalized"] for v in det_doc["views"]))
        self.assertTrue(all((det_dir / f"{v['name']}.png").is_file() for v in det_doc["views"]))

        # Part edit 1: regenerate ONLY 'side', leaving front, three_quarter, back byte-identical!
        fix_dir = self.tmp / "fix_side"
        fix_dir.mkdir()
        before_graphs = len(rendered_graphs)
        fix_step = dict(planned["steps"][2], base=str(turn_json))
        fix_json = visual.visual(fix_step, fix_dir, Path, fake_render)
        self.assertEqual(len(rendered_graphs) - before_graphs, 1)
        for unchanged in ("front.png", "three_quarter.png", "back.png"):
            self.assertEqual((turn_dir / unchanged).read_bytes(), (fix_dir / unchanged).read_bytes(), unchanged)
        self.assertNotEqual((turn_dir / "side.png").read_bytes(), (fix_dir / "side.png").read_bytes())

        # Part edit 2: recolor outfit across all 4 views on CPU without changing face/identity or alpha!
        rec_dir = self.tmp / "recolor_outfit"
        rec_dir.mkdir()
        rec_step = dict(planned["steps"][3], base=str(fix_json))
        rec_json = visual.visual(rec_step, rec_dir, Path, lambda _: (_ for _ in ()).throw(AssertionError("GPU called")))
        rec_doc = json.loads(rec_json.read_text(encoding="utf-8"))
        for vname in ("front", "three_quarter", "side", "back"):
            with Image.open(fix_dir / f"{vname}.png") as orig_im, Image.open(rec_dir / f"{vname}.png") as new_im:
                orig_arr = np.asarray(orig_im.convert("RGBA"))
                new_arr = np.asarray(new_im.convert("RGBA"))
            # Exact alpha channel and exact head/face top 20% pixels preserved
            head_limit = int(192 * 0.20)
            np.testing.assert_array_equal(orig_arr[:, :, 3], new_arr[:, :, 3])
            np.testing.assert_array_equal(orig_arr[:head_limit], new_arr[:head_limit])
            # Outfit pixels changed color while preserving light-vs-shadow luminance contrast
            self.assertGreater(int((orig_arr != new_arr).any(axis=-1).sum()), 100)
        self.assertTrue(all(not v["inherited"] for v in rec_doc["views"]))

    def test_consistency_report_flags_identity_palette_and_height_drift(self):
        good_front = np.asarray(_draw_synthetic_character((128, 192)), dtype=np.uint8)
        good_3q = np.asarray(_draw_synthetic_character((128, 192), center_x=63), dtype=np.uint8)
        bad_side = np.asarray(
            _draw_synthetic_character(
                (128, 192),
                top_y=0,  # touches top edge -> clipped_silhouette
                bottom_y=140,
                outfit_rgb=(20, 40, 220),
                outfit_shadow_rgb=(10, 20, 180),
                skin_rgb=(40, 200, 240),
                hair_rgb=(240, 240, 20),
            ),
            dtype=np.uint8,
        )
        good_back = np.asarray(_draw_synthetic_character((128, 192)), dtype=np.uint8)

        entries = []
        for name, yaw, arr in (
            ("front", 0.0, good_front),
            ("three_quarter", 45.0, good_3q),
            ("side", 90.0, bad_side),
            ("back", 180.0, good_back),
        ):
            _, m, _ = design_views.extract_foreground(arr)
            info = design_views.silhouette_info(m)
            entries.append({
                "name": name, "rgba": arr, "normalized": True,
                "yaw": yaw, "raw_info": info, "final_info": info,
            })

        report = design_views.evaluate_consistency(
            entries,
            enable_embeddings=True,
            thresholds={"min_similarity": 0.90, "min_face_similarity": 0.90, "max_height_drift": 0.05, "max_palette_drift": 0.08},
            embed_fn=_synthetic_dino_embed,
        )
        self.assertFalse(report["ok"])
        self.assertEqual(report["drifted_views"], ["side"])
        side_flags = set(report["views"]["side"]["flags"])
        self.assertTrue({"clipped_silhouette", "height_drift", "palette_drift"} <= side_flags)
        self.assertFalse(report["views"]["front"]["drifted"])
        self.assertFalse(report["views"]["back"]["drifted"])
        self.assertFalse(report["views"]["back"]["face_visible"])

        # Pre-normalization height_drift catches a 27% shorter raw silhouette even after normalize_figure
        # scales both outer boxes to the same target height, plus baked backdrop panels and appendage/band drift.
        norm_front, raw_front, fin_front = design_views.normalize_figure(
            good_front, (128, 192), figure_height_px=165, ground_y_px=182, center_x_px=64
        )
        # Baked white panel around a 27% shorter character inside a grey frame (like mv_sora/back)
        baked_raw = np.full((192, 128, 4), (127, 127, 127, 255), dtype=np.uint8)
        baked_raw[14:182, 12:116] = (248, 248, 248, 255)
        baked_raw[13:183, 11:117, :3] = np.where(
            (baked_raw[13:183, 11:117, 0:1] == 127), (70, 70, 75), baked_raw[13:183, 11:117, :3]
        )
        short_char = np.asarray(
            _draw_synthetic_character((128, 192), top_y=52, bottom_y=166, bg_rgba=(0, 0, 0, 0)),
            dtype=np.uint8,
        )
        fg_c = short_char[:, :, 3] > 0
        baked_raw[fg_c] = short_char[fg_c]
        norm_baked, raw_baked, fin_baked = design_views.normalize_figure(
            baked_raw, (128, 192), figure_height_px=165, ground_y_px=182, center_x_px=64, cutout_opaque=True
        )
        # Stray hanging braid lobe separated from the neck at yaw=90
        braid_side_im = _draw_synthetic_character((128, 192))
        ImageDraw.Draw(braid_side_im).rectangle([32, 36, 40, 62], fill=(150, 72, 44, 255))
        braid_side = np.asarray(braid_side_im, dtype=np.uint8)
        _, m_braid, _ = design_views.extract_foreground(braid_side)
        info_braid = design_views.silhouette_info(m_braid)
        # Outfit swap (torso/trousers colors swapped while overall image size matches)
        swapped_3q = np.asarray(
            _draw_synthetic_character(
                (128, 192),
                outfit_rgb=(235, 230, 220),
                outfit_shadow_rgb=(205, 198, 188),
                boot_rgb=(210, 80, 40),
            ),
            dtype=np.uint8,
        )
        _, m_swap, _ = design_views.extract_foreground(swapped_3q)
        info_swap = design_views.silhouette_info(m_swap)

        drift_rep = design_views.evaluate_consistency(
            [
                {"name": "front", "rgba": norm_front, "normalized": True, "yaw": 0.0, "raw_info": raw_front, "final_info": fin_front},
                {"name": "three_quarter", "rgba": swapped_3q, "normalized": True, "yaw": 45.0, "raw_info": info_swap, "final_info": info_swap},
                {"name": "side", "rgba": braid_side, "normalized": True, "yaw": 90.0, "raw_info": info_braid, "final_info": info_braid},
                {"name": "back", "rgba": norm_baked, "normalized": True, "yaw": 180.0, "raw_info": raw_baked, "final_info": fin_baked},
            ],
            enable_embeddings=False,
        )
        self.assertIn("palette_drift", drift_rep["views"]["three_quarter"]["flags"])
        self.assertIn("silhouette_appendage_drift", drift_rep["views"]["side"]["flags"])
        self.assertIn("baked_backdrop", drift_rep["views"]["back"]["flags"])
        self.assertIn("height_drift", drift_rep["views"]["back"]["flags"])
        self.assertGreater(drift_rep["views"]["back"]["height_drift"], 0.20)

        # Callout close-ups (normalize=False) match anatomical reference zones without false similarity_drift
        torso_crop = good_front[50:115, 36:92].copy()
        boot_crop = good_front[148:180, 40:88].copy()
        _, m_tc, _ = design_views.extract_foreground(torso_crop)
        _, m_bc, _ = design_views.extract_foreground(boot_crop)
        callout_rep = design_views.evaluate_consistency(
            [
                {"name": "accessories", "rgba": torso_crop, "normalized": False, "is_callout": True, "yaw": 0.0,
                 "raw_info": design_views.silhouette_info(m_tc), "final_info": design_views.silhouette_info(m_tc)},
                {"name": "shoes", "rgba": boot_crop, "normalized": False, "is_callout": True, "yaw": 0.0,
                 "raw_info": design_views.silhouette_info(m_bc), "final_info": design_views.silhouette_info(m_bc)},
            ],
            reference_rgba=good_front,
            reference_name="front.png",
            enable_embeddings=True,
            embed_fn=_synthetic_dino_embed,
        )
        self.assertTrue(callout_rep["ok"], callout_rep)

    def test_multiview_normalize_and_part_edits(self):
        ref_path = self.tmp / "ref.png"
        # Tall 128x192 reference vs square 256x256 multiview frames must not trigger false raw_scale_drift
        _draw_synthetic_character((128, 192), top_y=12, bottom_y=180, center_x=64).save(ref_path)

        def fake_mv(options, source, dest):
            (dest / "frames").mkdir()
            spans = [(16, 114), (19, 113), (14, 116), (18, 112)]
            for i, (y0, y1) in enumerate(spans):
                im = _draw_synthetic_character((256, 256), top_y=y0 * 2, bottom_y=y1 * 2,
                                               center_x=128, bg_rgba=(127, 127, 127, 255))
                im.save(dest / "frames" / f"{i:04d}.png")
            return {"peak_allocated_mib": 256}

        mv_dir = self.tmp / "mv1"
        mv_dir.mkdir()
        job1 = {
            "kind": "multiview",
            "input": str(ref_path),
            "angles": [0, 45, 90, 180],
            "resolution": 256,
            "normalize": True,
            "seed": 17,
        }
        with mock.patch.object(multiview, "_generate", side_effect=fake_mv):
            multiview.multiview(job1, mv_dir, Path, None)

        views_doc = json.loads((mv_dir / "views.json").read_text(encoding="utf-8"))
        self.assertEqual(views_doc["camera"]["orbit"], "ccw")
        self.assertEqual(views_doc["camera"]["yaw_90_side"], "left")
        self.assertEqual([v["name"] for v in views_doc["views"]], ["front", "three_quarter", "side", "back"])
        self.assertTrue(views_doc["consistency"]["ok"], views_doc["consistency"])
        self.assertTrue((mv_dir / "sheet.png").is_file())
        # Opaque gray background converted to transparent alpha because reference had alpha
        with Image.open(mv_dir / "front.png") as fim:
            self.assertEqual(fim.getpixel((0, 0))[3], 0)

        # Regenerate ONLY 'back' on multiview, keeping front, three_quarter, side byte-identical
        mv2_dir = self.tmp / "mv2"
        mv2_dir.mkdir()
        job2 = {**job1, "base": str(mv_dir / "views.json"), "only": ["back"], "seed": 55}

        def fake_mv2(options, source, dest):
            (dest / "frames").mkdir()
            for i in range(4):
                im = _draw_synthetic_character((256, 256), top_y=30, bottom_y=220,
                                               center_x=124 + i, bg_rgba=(127, 127, 127, 255))
                im.save(dest / "frames" / f"{i:04d}.png")
            return {"peak_allocated_mib": 256}

        with mock.patch.object(multiview, "_generate", side_effect=fake_mv2):
            multiview.multiview(job2, mv2_dir, Path, None)
        for unchanged in ("front.png", "three_quarter.png", "side.png"):
            self.assertEqual((mv_dir / unchanged).read_bytes(), (mv2_dir / unchanged).read_bytes(), unchanged)

    def test_portraitset_eight_expressions_sheet_consistency_and_add_one_part_edit(self):
        portrait = self.tmp / "portrait.png"
        png_meta = PngImagePlugin.PngInfo()
        png_meta.add_text("prompt", '{"test":"comfy-metadata"}')
        _draw_synthetic_character((96, 96), top_y=8, bottom_y=96, center_x=48, bg_rgba=(240, 240, 245, 255)).save(
            portrait, pnginfo=png_meta
        )

        prompts8 = [
            "Gentle smile.",
            "Broad laugh.",
            "Surprised wide eyes.",
            "Focused frown.",
            "Skeptical raised eyebrow.",
            "Sad downturned mouth.",
            "Angry scowl.",
            "Relieved sigh.",
        ]
        renders = []

        def fake_edit_render(graph):
            idx = len(renders)
            out = self.tmp / f"exp_raw_{idx:02d}.png"
            im = Image.new("RGB", (96, 96), (200 - idx * 5, 150 + idx * 4, 140))
            im.save(out)
            renders.append(out)
            return out

        dir8 = self.tmp / "set8"
        dir8.mkdir()
        step8 = registry.normalize({
            "kind": "portraitset",
            "input": str(portrait),
            "face_box": [24, 8, 48, 42],
            "eyes_box": [28, 16, 40, 14],
            "expressions": prompts8,
            "blink": "Close both eyes.",
            "sheet": True,
            "consistency": True,
            "seed": 41,
        })
        registry.validate(step8)
        res8 = portraitset_run.run(step8, dir8, Path, fake_edit_render, embed_fn=_synthetic_dino_embed)
        doc8 = json.loads(res8.read_text(encoding="utf-8"))
        self.assertEqual(len(doc8["edits"]), 9)  # 8 expressions + 1 blink
        self.assertEqual(len(renders), 9)
        self.assertTrue((dir8 / "sheet.png").is_file())
        self.assertIn("consistency", doc8)
        for vstat in doc8["consistency"]["views"].values():
            self.assertNotIn("clipped_silhouette", vstat["flags"])
        self.assertIsNotNone(portraitset_run.measure(step8, res8)["similarity"])

        # Part edit 3: Add 1 expression (9th expression), leaving base.png, expression-00..07.png, blink.png, closed.png byte-identical!
        dir9 = self.tmp / "set9"
        dir9.mkdir()
        prompts9 = [*prompts8, "Playful wink."]
        step9 = registry.normalize({
            **step8,
            "base": str(res8),
            "expressions": prompts9,
        })
        registry.validate(step9)
        before_count = len(renders)
        res9 = portraitset_run.run(step9, dir9, Path, fake_edit_render, embed_fn=_synthetic_dino_embed)
        self.assertEqual(len(renders) - before_count, 1)  # Only the 1 new expression was rendered!
        doc9 = json.loads(res9.read_text(encoding="utf-8"))
        self.assertEqual(len(doc9["edits"]), 10)  # 9 expressions + 1 blink
        self.assertTrue(portraitset_run.measure(step9, res9)["protected"])

        for unchanged in ("base.png", "blink.png", "closed.png", *(f"expression-{i:02d}.png" for i in range(8))):
            self.assertEqual((dir8 / unchanged).read_bytes(), (dir9 / unchanged).read_bytes(), unchanged)
        self.assertTrue((dir9 / "expression-08.png").is_file())


class DesignViewsValidationTests(unittest.TestCase):
    def test_parse_consistency_none_disables_report(self):
        self.assertEqual(design_views.parse_consistency(None), (False, design_views.DEFAULT_THRESHOLDS))

    def test_parse_consistency_applies_threshold_overrides(self):
        ok, cfg = design_views.parse_consistency({"min_similarity": 0.5, "min_face_similarity": 0.4})
        self.assertTrue(ok)
        self.assertEqual(cfg["min_similarity"], 0.5)
        self.assertEqual(cfg["min_face_similarity"], 0.4)
        self.assertEqual(cfg["min_back_similarity"], design_views.DEFAULT_THRESHOLDS["min_back_similarity"])

    def test_parse_consistency_rejects_out_of_range_similarity(self):
        with self.assertRaises(ValueError):
            design_views.parse_consistency({"min_similarity": 1.5})

    def test_parse_consistency_partial_object_keeps_defaults(self):
        ok, cfg = design_views.parse_consistency({"max_height_drift": 0.1})
        self.assertTrue(ok)
        self.assertEqual(cfg["max_height_drift"], 0.1)
        self.assertEqual(cfg["min_similarity"], design_views.DEFAULT_THRESHOLDS["min_similarity"])
        self.assertEqual(cfg["device"], "auto")

    def test_parse_consistency_allows_null_only_for_raw_height_drift(self):
        for key in ("max_height_drift", "max_palette_drift", "max_appendage_drift"):
            with self.assertRaises(ValueError):
                design_views.parse_consistency({key: None})
        ok, cfg = design_views.parse_consistency({"max_raw_height_drift": None})
        self.assertTrue(ok)
        self.assertIsNone(cfg["max_raw_height_drift"])

    def test_parse_consistency_accepts_threshold_upper_bound(self):
        ok, cfg = design_views.parse_consistency({"max_height_drift": 1.0, "max_palette_drift": 2.0})
        self.assertTrue(ok)
        self.assertEqual(cfg["max_height_drift"], 1.0)
        self.assertEqual(cfg["max_palette_drift"], 2.0)

    def test_parse_consistency_device_override(self):
        ok, cfg = design_views.parse_consistency({"device": "cpu"})
        self.assertTrue(ok)
        self.assertEqual(cfg["device"], "cpu")

    def test_validate_views_rejects_invalid_or_reserved_names(self):
        self.assertEqual(design_views.validate_views_list([{"name": "front", "prompt": "x"}]), ["front"])
        for bad_item in (
            {"name": "sheet", "prompt": "x"},
            {"name": "Front", "prompt": "x"},
            {"name": "front view", "prompt": "x"},
            {"prompt": "x"},
        ):
            with self.assertRaises(ValueError):
                design_views.validate_views_list([bad_item])

    def test_validate_views_rejects_pitch_out_of_range(self):
        self.assertEqual(
            design_views.validate_views_list([{"name": "up", "prompt": "x", "pitch": 89.0}]), ["up"])
        for bad_pitch in (90.0, 89.5):
            with self.assertRaises(ValueError):
                design_views.validate_views_list([{"name": "up", "prompt": "x", "pitch": bad_pitch}])

    def test_validate_views_accepts_keypoints_at_zero_and_one_bounds(self):
        pts = [[0.0, 0.5, 1.0] for _ in range(18)]
        self.assertEqual(
            design_views.validate_views_list([{"name": "front", "prompt": "x", "keypoints": pts}]),
            ["front"])

    def test_validate_views_rejects_invalid_size(self):
        for size in ([128, 192], "128x192"):
            design_views.validate_views_list([{"name": "front", "prompt": "x", "size": size}])
        for bad_size in ([100, 100], [0, 0], "100x100", "large"):
            with self.assertRaises(ValueError):
                design_views.validate_views_list([{"name": "front", "prompt": "x", "size": bad_size}])

    def test_validate_views_rejects_invalid_seed(self):
        design_views.validate_views_list([{"name": "front", "prompt": "x", "seed": 99}])
        for bad_seed in (-1, 2**63, 1.5):
            with self.assertRaises(ValueError):
                design_views.validate_views_list([{"name": "front", "prompt": "x", "seed": bad_seed}])

    def test_validate_views_rejects_invalid_feather(self):
        design_views.validate_views_list([{"name": "front", "prompt": "x", "feather": 64}])
        for bad_feather in (257, -1, 12.5, "16"):
            with self.assertRaises(ValueError):
                design_views.validate_views_list([{"name": "front", "prompt": "x", "feather": bad_feather}])


class SilhouetteInfoTests(unittest.TestCase):
    def test_silhouette_info_empty_mask_falls_back_to_canvas_center(self):
        info = design_views.silhouette_info(np.zeros((24, 32), dtype=bool))
        self.assertTrue(info["empty"])
        self.assertEqual(info["bbox"], [0, 0, 32, 24])
        self.assertEqual(info["width_px"], 0)
        self.assertEqual(info["height_px"], 0)
        self.assertEqual(info["axis_x"], 16.0)
        self.assertEqual(info["ground_y"], 24.0)
        self.assertFalse(info["touches_edge"])

    def test_silhouette_info_measures_exact_bbox_and_ground_line(self):
        mask = np.zeros((20, 30), dtype=bool)
        mask[4:10, 5:15] = True
        info = design_views.silhouette_info(mask)
        self.assertFalse(info["empty"])
        self.assertEqual(info["bbox"], [5, 4, 15, 10])
        self.assertEqual(info["width_px"], 10)
        self.assertEqual(info["height_px"], 6)
        self.assertEqual(info["ground_y"], 10.0)
        self.assertFalse(info["touches_edge"])

    def test_silhouette_info_axis_uses_torso_band_not_the_feet(self):
        # Torso column centred at x=30; the foot slab sits in the bottom 10% of the
        # figure, outside the 25%..90% band the axis is estimated from.
        mask = np.zeros((40, 40), dtype=bool)
        mask[0:36, 28:33] = True
        mask[36:40, 0:10] = True
        info = design_views.silhouette_info(mask)
        self.assertEqual(info["axis_x"], 30.5)

    def test_silhouette_info_axis_falls_back_to_bbox_center_when_band_is_empty(self):
        mask = np.zeros((40, 40), dtype=bool)
        mask[0:10, 16:24] = True
        mask[36:40, 16:24] = True  # the vertical gap leaves the 25%..90% band empty
        info = design_views.silhouette_info(mask)
        self.assertEqual(info["axis_x"], 20.0)


if __name__ == "__main__":
    unittest.main()
