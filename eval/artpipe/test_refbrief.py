"""Reference intake (`./art brief`): pixel checks, brief rules, prepare/extract/merge/board without weights."""

from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import numpy as np
from PIL import Image, ImageDraw

import refbrief
import refbrief_image as ri
import refbrief_steps as rs

SKIN, SHIRT, SKIRT, HAIR = (250, 225, 210), (235, 235, 235), (40, 40, 48), (40, 180, 190)


def figure(draw, cx, top, h, *, shirt=SHIRT, hair=HAIR):
    """A plain standing figure: head, hair, torso, skirt, arms and legs."""
    u = h / 8
    draw.ellipse([cx - u * 0.6, top, cx + u * 0.6, top + u * 1.2], fill=SKIN)
    draw.rectangle([cx - u * 0.7, top - u * 0.1, cx + u * 0.7, top + u * 0.35], fill=hair)
    draw.rectangle([cx - u * 0.8, top + u * 1.2, cx + u * 0.8, top + u * 3.4], fill=shirt)
    draw.rectangle([cx - u * 1.0, top + u * 3.4, cx + u * 1.0, top + u * 4.2], fill=SKIRT)
    draw.rectangle([cx - u * 1.3, top + u * 1.3, cx - u * 0.85, top + u * 3.6], fill=SKIN)
    draw.rectangle([cx + u * 0.85, top + u * 1.3, cx + u * 1.3, top + u * 3.6], fill=SKIN)
    draw.rectangle([cx - u * 0.6, top + u * 4.2, cx - u * 0.15, top + u * 7.9], fill=SKIN)
    draw.rectangle([cx + u * 0.15, top + u * 4.2, cx + u * 0.6, top + u * 7.9], fill=SKIN)


def sheet_image(n=3, w=600, h=320, text=True, bridge=False):
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i in range(n):
        figure(d, (i + 0.5) * w / n, 20, 240)
    if bridge:  # a thin hand-to-hand bridge joining figures 0 and 1
        d.rectangle([w / n * 0.5 + 30, 120, w / n * 1.5 - 30, 122], fill=SKIN)
    if text:
        for k in range(8):
            d.rectangle([200 + k * 14, 290, 209 + k * 14, 302], fill=(220, 30, 120))
    return np.asarray(im.convert("RGBA"))


def fake_pose(score=0.8):
    """A pose_fn: front-facing points on the canvas's figure, with the given body confidence."""
    def fn(rgb):
        h, w = rgb.shape[:2]
        pts = [[w / 2, h / 2, 0.0] for _ in range(133)]
        B = {"nose": (0.5, 0.15), "l_eye": (0.53, 0.13), "r_eye": (0.47, 0.13), "l_ear": (0.56, 0.14),
             "r_ear": (0.44, 0.14), "l_shoulder": (0.62, 0.25), "r_shoulder": (0.38, 0.25), "l_elbow": (0.66, 0.35),
             "r_elbow": (0.34, 0.35), "l_wrist": (0.67, 0.45), "r_wrist": (0.33, 0.45), "l_hip": (0.56, 0.5),
             "r_hip": (0.44, 0.5), "l_knee": (0.56, 0.7), "r_knee": (0.44, 0.7), "l_ankle": (0.56, 0.9),
             "r_ankle": (0.44, 0.9)}
        import refpose
        for name, (x, y) in B.items():
            pts[refpose.BODY[name]] = [x * w, y * h, score if "eye" not in name and name != "nose" else 0.9]
        for i in range(23, 91):   # face landmarks around the head
            a = (i - 23) / 68 * 2 * np.pi
            pts[i] = [w / 2 + 0.05 * w * np.cos(a), 0.15 * h + 0.05 * h * np.sin(a), 0.9]
        for i in list(range(91, 133)):
            pts[i] = [0.67 * w + (i % 5), 0.46 * h + (i % 7), 0.8]
        pts[refpose.CHIN] = [w / 2, 0.2 * h, 0.9]
        return {"points": pts, "people": 1}
    return fn


class ColourTests(unittest.TestCase):
    def test_lab_round_trip_and_ciede2000_reference_pair(self):
        rgb = np.array([[12, 200, 180], [255, 255, 255], [0, 0, 0], [128, 64, 32]], np.uint8)
        self.assertLessEqual(int(np.abs(ri.lab_to_srgb(ri.srgb_to_lab(rgb)).astype(int) - rgb).max()), 1)
        # Sharma et al. (2005) test pair 1.
        self.assertAlmostEqual(float(ri.delta_e([50, 2.6772, -79.7751], [50, 0, -82.7485])), 2.0425, places=3)

    def test_swatches_find_both_colours_with_their_shares(self):
        im = np.zeros((40, 40, 3), np.uint8)
        im[:, :30] = (200, 40, 40)
        im[:, 30:] = (40, 40, 200)
        sw = ri.swatches(im, np.ones((40, 40), bool), k=3)
        self.assertEqual(sw[0]["hex"], "#C82828")
        self.assertAlmostEqual(sw[0]["share"], 0.75, places=2)
        self.assertEqual(len(sw), 2)

    def test_cast_is_measured_on_neutral_pixels_and_corrected(self):
        im = sheet_image(n=1, text=False)
        mask, _ = ri.foreground(im)
        clean = ri.colour_cast(im, mask)
        warm = im.astype(float)
        warm[..., 0] *= 1.06
        warm[..., 2] *= 0.88
        warm = np.clip(warm, 0, 255).astype(np.uint8)
        cast = ri.colour_cast(warm, mask)
        self.assertLess(clean["magnitude"], 1.0)
        self.assertGreater(cast["magnitude"], 6.0)
        fixed = ri.colour_cast(ri.correct_cast(warm, mask, cast["cast"]), mask)
        self.assertLess(fixed["magnitude"], 1.5)


class SplitTests(unittest.TestCase):
    def test_sheet_splits_into_figures_and_a_text_row(self):
        im = sheet_image()
        mask, bg = ri.foreground(im)
        self.assertEqual(bg, [255, 255, 255])
        parts = ri.split_figures(mask)
        self.assertEqual(len(parts["figures"]), 3)
        self.assertEqual([ri.text_like(mask, o["box"])["text"] for o in parts["others"]], [True])
        self.assertEqual(ri.split_checks(mask, [f["mask"] for f in parts["figures"]]), [])

    def test_wrong_splits_are_caught(self):
        im = sheet_image(text=False)
        mask, _ = ri.foreground(im)
        h, w = mask.shape
        off_centre = [[0, 0, w // 3 + 80, h], [w // 3 + 80, 0, 2 * w // 3 + 80, h], [2 * w // 3 + 80, 0, w, h]]
        self.assertIn("cut", [p["check"] for p in ri.split_checks(mask, ri.box_masks(mask, off_centre))])
        merged = ri.split_figures(mask, join=0.2, repair=False)
        self.assertEqual(len(merged["figures"]), 1)
        self.assertIn("aspect", [p["check"] for p in ri.split_checks(mask, [f["mask"] for f in merged["figures"]])])
        self.assertIn("people", [p["check"] for p in ri.split_checks(mask, [mask], people=[2])])

    def test_a_thin_bridge_between_two_figures_is_cut(self):
        im = sheet_image(n=2, w=420, text=False, bridge=True)
        mask, _ = ri.foreground(im)
        self.assertEqual(len(ri.split_figures(mask, repair=False)["figures"]), 1)
        parts = ri.split_figures(mask)
        self.assertEqual(len(parts["figures"]), 2)

    def test_paper_inside_a_white_margin_is_background(self):
        rng = np.random.default_rng(1)
        im = np.full((400, 300, 4), 255, np.uint8)
        im[20:380, 20:280, :3] = (242, 222, 190) + rng.integers(-3, 4, (360, 260, 3))   # textured cream paper
        im[100:330, 110:190, :3] = (170, 40, 40)                                          # the figure
        mask, bg = ri.foreground(im)
        self.assertAlmostEqual(float(mask.mean()), 230 * 80 / (400 * 300), places=2)
        self.assertTrue(mask[200, 150] and not mask[50, 50])
        self.assertNotEqual(bg, [255, 255, 255])

    def test_non_flat_background_is_reported(self):
        rng = np.random.default_rng(0)
        noisy = rng.integers(0, 255, (60, 60, 4), dtype=np.uint8)
        noisy[..., 3] = 255
        self.assertEqual(ri.foreground(noisy), (None, None))


class EdgeRatioTests(unittest.TestCase):
    def test_longer_legs_change_edge_ratios_and_a_slanted_hem_barely_does(self):
        key = {"skirt": [0.40, 0.50], "boots": [0.55, 0.99]}
        slanted = {"skirt": [0.405, 0.51], "boots": [0.56, 0.99]}
        # Legs 15% longer: everything above the hip keeps its height, the canvas grows.
        grow = lambda e: e / 1.075 if e <= 0.5 else (0.5 + (e - 0.5) * 1.15) / 1.075
        stretched = {k: [grow(a), grow(b)] for k, (a, b) in key.items()}
        self.assertLess(rs.edge_ratio_difference(slanted, key)["median"], 0.10)
        self.assertGreater(rs.edge_ratio_difference(stretched, key)["median"], 0.10)


class FlagTests(unittest.TestCase):
    def test_cut_off_edges_and_sharpness(self):
        im = sheet_image(n=1, text=False)
        mask, _ = ri.foreground(im)
        self.assertEqual(ri.cut_off(mask), [])
        self.assertEqual(ri.cut_off(mask[:200]), ["bottom"])
        import cv2
        sharp = ri.sharpness(im, mask)["ratio"]
        soft = ri.sharpness(cv2.GaussianBlur(im, (0, 0), 1.5), mask)["ratio"]
        self.assertGreater(sharp, 0.14)
        self.assertLess(soft, 0.14)


def new_brief(tmp, n=3):
    folder = Path(tmp) / "brief"
    img = Path(tmp) / "sheet.png"
    Image.fromarray(sheet_image(n=n)).save(img)
    refbrief.init(folder, name="test")
    return folder, img


class BriefRuleTests(unittest.TestCase):
    def test_brief_json_round_trips_accents_with_a_non_utf8_default(self):
        from unittest.mock import patch

        write_text = Path.write_text

        def non_utf8_default(path, content, encoding=None, **kwargs):
            return write_text(path, content, encoding=encoding or "cp1252", **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Path, "write_text", non_utf8_default):
            root = Path(tmp)
            source = root / "robot café.png"
            Image.new("RGB", (8, 10), "blue").save(source)
            refbrief.init(root, name="robot café")
            self.assertEqual(refbrief.load(root)["name"], "robot café")
            refbrief.add(root, source, note="Palette café")
            reference = next(iter(refbrief.load(root)["references"].values()))
            self.assertEqual(Path(reference["source"]).name, "robot café.png")
            self.assertEqual(reference["note"], "Palette café")

    def test_add_preserves_an_existing_unregistered_reference_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "robot.png"
            Image.new("RGB", (8, 10), "blue").save(source)
            brief = root / "brief"
            refbrief.init(brief)
            target = brief / "references" / "robot.png"
            target.parent.mkdir()
            Image.new("RGB", (8, 10), "red").save(target)
            original = target.read_bytes()
            with self.assertRaisesRegex(ValueError, "robot.png.*already exists"):
                refbrief.add(brief, source, note="Use the colors")
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(refbrief.load(brief)["references"], {})
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_style_comes_from_one_image_and_answer_keys_stay_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp)
            refbrief.add(folder, img, ref_id="a", note="style", roles=["art_style"])
            with self.assertRaisesRegex(ValueError, "one reference image only"):
                refbrief.add(folder, img, ref_id="b", note="more style", roles=["render_look", "art_style"])
            refbrief.add(folder, img, ref_id="c", note="held out", answer_key="all")
            with self.assertRaisesRegex(ValueError, "answer key"):
                refbrief.add_role(folder, {"ref": "c", "role": "outfit"})
            with self.assertRaisesRegex(ValueError, "Unknown role"):
                refbrief.add_role(folder, {"ref": "a", "role": "vibe"})
            with self.assertRaisesRegex(ValueError, "note"):
                refbrief.add(folder, img, ref_id="d")
            self.assertEqual(refbrief.validate(refbrief.load(folder)), [])

    def test_edit_marks_corrections_and_approve_records_the_reviewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp)
            refbrief.add(folder, img, ref_id="a", note="n", roles=["outfit"])
            refbrief.edit(folder, "a-outfit", {"region": [0, 0, 100, 200]})
            role = refbrief.load(folder)["roles"][0]
            self.assertEqual((role["status"], role["region"]), ("corrected", [0, 0, 100, 200]))
            out = refbrief.approve(folder, "owner")
            self.assertEqual(out["approval"]["status"], "approved")


def fake_predictor(pil, phrases):
    """SAM 3 stand-in: hair is the top band of the head, shirt the light torso, skirt the dark band."""
    a = np.asarray(pil.convert("RGB")).astype(int)
    out = []
    for p in phrases:
        if "hair" in p:
            m = np.all(np.abs(a - HAIR) < 20, -1) | np.all(np.abs(a - (200, 60, 60)) < 20, -1)
        elif "skin" in p or p == "face":
            m = np.all(np.abs(a - SKIN) < 12, -1)
        elif "shirt" in p:
            m = np.all(np.abs(a - SHIRT) < 12, -1) & (a.sum(-1) < 740)
        elif "skirt" in p:
            m = np.all(np.abs(a - SKIRT) < 20, -1)
        else:
            m = np.zeros(a.shape[:2], bool)
        out.append(([0.9] if m.any() else [], [m.astype(np.float32)] if m.any() else []))
    return out


class IntakeBoardTests(unittest.TestCase):
    def setUp(self):
        import refbrief_board
        self.board = refbrief_board
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)

    def test_reference_marks_held_and_excluded_regions_and_labels_roles(self):
        src = self.home / "source.png"
        Image.new("RGBA", (400, 260), (32, 96, 128, 128)).save(src)
        ref = {"file": src.name, "views": {
            "front": {"box": [10, 20, 190, 190], "label": "front", "status": "proposed"},
            "back": {"box": [210, 20, 380, 190], "label": "back", "status": "proposed"},
        }, "flags": [{"box": [10, 220, 165, 250], "kind": "logo"}]}
        doc = {"answer_keys": [{"ref": "r", "view": "back"}], "roles": [
            {"ref": "r", "view": "back", "role": "pose", "status": "approved"},
            {"ref": "r", "view": "front", "role": "hair", "status": "rejected"},
        ]}
        out = self.home / "ref.png"
        with patch.object(self.board, "_label", wraps=self.board._label) as labels:
            self.assertEqual(self.board._reference_panel(doc, self.home, "r", ref, out), out)
        self.assertEqual([call.args[1:] for call in labels.call_args_list], [
            ((13, 23), "front (front, proposed)", (20, 110, 220), 22),
            ((13, 58), "no role", (20, 110, 220), 17),
            ((213, 23), "back (back, proposed)", (200, 120, 0), 22),
            ((213, 58), "ANSWER KEY: held out", (200, 120, 0), 17),
            ((10, 187), "logo: excluded", (220, 50, 40), 17),
        ])
        with Image.open(out) as image:
            self.assertEqual(image.getpixel((0, 0)), (143, 175, 191))
            self.assertEqual(image.getpixel((20, 150)), (143, 175, 191))
            self.assertEqual(image.getpixel((190, 150)), (20, 110, 220))
            self.assertEqual(image.getpixel((210, 150)), (200, 120, 0))
            self.assertEqual(image.getpixel((10, 220)), (220, 50, 40))
            pixels = np.asarray(image)
            self.assertTrue(np.any(np.all(pixels[33:50, 20:170] == [20, 110, 220], axis=-1)))
        Image.new("RGB", (400, 1000), "white").save(src)
        self.board._reference_panel(doc, self.home, "r", ref, out)
        with Image.open(out) as image:
            self.assertEqual(image.getpixel((187, 150)), (20, 110, 220))

    def test_view_draws_mask_outline_marker_key_and_face_box(self):
        Image.new("RGB", (128, 128), "white").save(self.home / "view.png")
        mask = Image.new("L", (128, 128), 127)
        ImageDraw.Draw(mask).rectangle([40, 40, 80, 70], fill=255)
        mask.save(self.home / "mask.png")
        doc = {"answer_keys": [{"ref": "r", "view": "front"}], "targets": {
            "r-outfit": {"ref": "r", "view": "front", "role": "outfit", "files": {"mask:coat": "mask.png"}, "values": {}},
            "r-face": {"ref": "r", "view": "front", "role": "face", "files": {}, "values": {"face_box": [11, 7, 26, 27]}},
        }}
        out = self.home / "panel.png"
        real_resize = Image.Image.resize
        real_text = ImageDraw.ImageDraw.text
        text_positions = []

        def resize(image, size, *args, **kwargs):
            self.assertEqual(size, (1280, 1280))
            return real_resize(image, size, *args, **kwargs)

        def record_text(draw, xy, text, *args, **kwargs):
            text_positions.append((xy, text))
            return real_text(draw, xy, text, *args, **kwargs)

        with (patch.object(self.board, "_label", wraps=self.board._label) as label,
              patch.object(Image.Image, "resize", resize), patch.object(ImageDraw.ImageDraw, "text", record_text)):
            self.board._view_panel(doc, self.home, "r", "front", {"file": "view.png"}, out)
        self.assertEqual(label.call_args.args[1:], ((6, 6), "ANSWER KEY (held out, grading only)", (200, 120, 0), 34))
        self.assertIn(((1354, 20), "coat"), text_positions)
        self.assertIn(((1354, 74), "face crop"), text_positions)
        with Image.open(out) as image:
            self.assertEqual(image.size, (1840, 1280))
            self.assertEqual(image.getpixel((500, 400)), (230, 60, 50))
            self.assertEqual(image.getpixel((560, 549)), (230, 60, 50))
            self.assertEqual(image.getpixel((110, 215)), (20, 20, 20))
            self.assertEqual(image.getpixel((1320, 31)), (230, 60, 50))
            self.assertEqual(image.getpixel((1320, 85)), (20, 20, 20))
            self.assertEqual(image.getpixel((1299, 44)), (255, 255, 255))
            self.assertEqual(image.getpixel((1341, 44)), (255, 255, 255))
            self.assertEqual(image.getpixel((1320, 65)), (255, 255, 255))

    def test_view_mask_key_uses_distinct_colours_for_many_items(self):
        Image.new("RGB", (8, 128), "white").save(self.home / "view.png")
        mask = Image.new("L", (8, 128), 0)
        ImageDraw.Draw(mask).rectangle([2, 10, 5, 100], fill=255)
        mask.save(self.home / "mask.png")
        doc = {"answer_keys": [{"ref": "r", "view": "back"}], "targets": {
            "many": {"ref": "r", "view": "front", "role": "outfit", "values": {},
                     "files": {f"mask:item {i}": "mask.png" for i in range(10)}},
        }}
        out = self.home / "key.png"
        real_resize = Image.Image.resize

        def resize(image, size, *args, **kwargs):
            self.assertEqual(size, (80, 1280))
            return real_resize(image, size, *args, **kwargs)

        with (patch.object(self.board, "_label", wraps=self.board._label) as label,
              patch.object(Image.Image, "resize", resize)):
            self.board._view_panel(doc, self.home, "r", "front", {"file": "view.png"}, out)
        label.assert_not_called()
        with Image.open(out) as image:
            self.assertEqual([image.getpixel((120, 30 + 54*i)) for i in range(10)], [
                (230, 60, 50), (40, 120, 230), (30, 160, 80), (200, 130, 20), (150, 60, 200),
                (20, 170, 180), (220, 60, 160), (110, 110, 20), (90, 90, 90), (240, 110, 30),
            ])

    def test_colour_and_shape_panels_show_measured_rows_and_pixel_widths(self):
        swatches = [{"share": .25, "hex": "#2288EE", "lab": [52, 7, -11]},
                    {"share": .75, "hex": "#DDAA77", "lab": [71, 5, 12]}]
        doc = {"targets": {
            "colour": {"role": "colours", "values": {"items": {"coat": {"found": False, "swatches": swatches}}}},
            "skin": {"role": "skin_tone", "values": {"swatches": swatches}},
            "shape": {"role": "body_shape", "values": {"rows": {"hips": .75}, "widths": {"hips": .4}}},
            "props": {"role": "proportions", "ref": "r", "view": "front", "values": {"landmarks": {"shoulder": .25}}},
        }, "references": {"r": {"views": {"front": {"file": "view.png", "offset": [10, 20], "box": [30, 40, 170, 240]}}}},
            "merged": {"palette": {"coat": {"from": "colour"}}}, "conflicts": [{"topic": "colour:coat"}]}
        Image.new("RGB", (200, 240), "white").save(self.home / "view.png")
        colour = self.home / "colour.png"
        shape = self.home / "shape.png"
        text_calls = []
        real_text = ImageDraw.ImageDraw.text

        def record(draw, xy, text, *args, **kwargs):
            text_calls.append((xy, text, kwargs.get("fill")))
            return real_text(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", record):
            self.board._colour_panel(doc, self.home, colour)
            self.board._shape_panel(doc, self.home, shape)
        self.assertIn(((20, 14), "Colours, CIE Lab (D65), proposed. Chips: Lab clusters by share; * = merged choice; ! = conflict",
                       (20, 20, 20)), text_calls)
        self.assertIn(((20, 90), "* ! coat", (200, 40, 30)), text_calls)
        self.assertIn(((20, 200), "  skin", (20, 20, 20)), text_calls)
        self.assertIn(((380, 90), "colour", (80, 80, 80)), text_calls)
        self.assertIn(((820, 90), "not found by SAM 3", (200, 40, 30)), text_calls)
        self.assertIn(((824, 150), "#2288EE L52 a7 b-11 25%", (255, 255, 255)), text_calls)
        self.assertIn(((2, 50), "shoulder 0.250", (230, 60, 50)), text_calls)
        self.assertIn(((134., 161.), "hips 0.400", (40, 120, 230)), text_calls)
        with Image.open(colour) as image:
            self.assertEqual(image.size, (2300, 350))
            self.assertEqual(image.getpixel((0, 0)), (250, 250, 248))
            self.assertEqual(image.getpixel((950, 110)), (34, 136, 238))
            self.assertEqual(image.getpixel((1053, 110)), (60, 60, 60))
            self.assertEqual(image.getpixel((1054, 110)), (221, 170, 119))
        with Image.open(shape) as image:
            self.assertEqual(image.getpixel((185, 70)), (230, 60, 50))
            self.assertEqual(image.getpixel((50, 170)), (40, 120, 230))
            self.assertEqual(image.getpixel((130, 170)), (40, 120, 230))
            self.assertEqual(image.getpixel((49, 170)), (255, 255, 255))

    def test_board_text_summarizes_conflicts_flags_and_proportions(self):
        doc = {
            "references": {"r": {"flags": [{"view": "front", "kind": "blur", "severity": "warn", "detail": "soft"}]}},
            "conflicts": [{"topic": "coat", "values": {"a": 1, "b": 2}, "difference": 1, "limit": .5,
                           "decision": "use a", "status": "open", "reason": "stronger view"}],
            "gaps": [{"what": "back", "why": "occluded"}], "gap_plan": "ask",
            "facts": [{"text": "red coat", "source": "reviewer"}],
            "targets": {"hair": {"ref": "r", "view": "front", "role": "hair", "values": {
                "length": .235, "items": {"pin": {"found": True}, "bow": {"found": False}},
            }}},
            "merged": {"proportions": {"proportions": {"from": "front", "values": {"heads": 6}}}},
        }
        conflicts, gaps, flags, facts = self.board._lines(doc)
        self.assertEqual(conflicts, ["Conflicts (references that disagree):", (
            "- coat: a 1, b 2; difference 1 (limit 0.5). Decision: use a [open]. stronger view", (180, 40, 30),
        )])
        self.assertEqual(gaps, ["Gaps (no reference shows it). Plan for each: ask. Nothing is generated now.", "- back: occluded"])
        self.assertEqual(flags, ["Flags from prepare and extract:", ("- r/front blur [warn]: soft", (180, 90, 0)), (
            "- r/front bow [warn]: not found by SAM 3; rename the item (./art brief edit) or drop it", (180, 90, 0),
        )])
        self.assertEqual(facts, ["Facts:", "- red coat (source: reviewer)", "- proportions (from front): heads 6",
                                 "- hair reaches 0.23 of the figure height (hair)"])

    def test_board_packs_references_and_shows_each_held_out_view_once(self):
        views = {name: {"file": f"{name}.png"} for name in ("front", "side", "back", "left", "tilt")}
        note = "Licensed sample " + "q" * 90
        references = {
            "r": {"note": "turnaround", "licence": note, "views": views},
            "s": {"note": "guide", "licence": "CC0", "views": {"only": {"file": "only.png"}}},
            "t": {"note": "sample", "licence": "CC0"},
        }
        targets = {
            "lighting": {"ref": "r", "view": "side", "role": "lighting", "files": {"style:light": "light.png"}, "values": {}},
            "look": {"ref": "r", "view": "side", "role": "render_look", "files": {"style:hatch": "hatch.png"},
                     "values": {"description": {"by": "reviewer", "text": "ink lines"}}},
            "face": {"ref": "r", "view": "front", "role": "face", "files": {"face": "face.png"}, "values": {}},
            "style": {"ref": "r", "view": "side", "role": "art_style", "files": {"style:ink": "ink.png"}, "values": {}},
            "expression": {"ref": "r", "view": "front", "role": "expression",
                           "files": {"style:face": "duplicate.png", "style:smile": "smile.png"},
                           "values": {"description": {"error": "no front crop"}}},
            "pose": {"ref": "r", "view": "front", "role": "pose", "files": {"skeleton": "pose.png"},
                     "values": {"hand_crop": "fingers visible"}},
            "outfit": {"ref": "r", "view": "front", "role": "outfit", "files": {"item:coat": "coat.png"},
                       "values": {"items": {"coat": {"found": False}, "belt": {"found": False}}}},
        }
        doc = {"title": "Field study", "name": "study", "references": references, "targets": targets,
               "answer_keys": [{"ref": "r", "view": "back"}], "approval": {"status": "approved"}}
        path = self.home / "review.png"
        with (patch.object(refbrief, "load", return_value=doc),
              patch.object(refbrief, "brief_path", return_value=self.home / "brief.json"),
              patch.object(self.board, "_reference_panel", side_effect=lambda *args: args[-1]),
              patch.object(self.board, "_view_panel", side_effect=lambda *args: args[-1]),
              patch.object(self.board, "_colour_panel", side_effect=lambda *args: args[-1]),
              patch.object(self.board, "_shape_panel", side_effect=lambda *args: args[-1]),
              patch.object(self.board, "text_panel", side_effect=lambda lines, path, **_: path) as text,
              patch.object(self.board.sheet, "build", return_value={"file": str(path), "warnings": []}) as build):
            result = self.board.board(self.home, path)
            self.assertEqual(text.call_args.args[0][-1], "Approval: approved")
            self.assertEqual(text.call_args.args[0][2][1], (220, 50, 40))
            build.reset_mock()
            del doc["approval"]
            self.board.board(self.home, path)
        layout_path = self.home / "board/layout.json"
        self.assertEqual(result, {"ok": True, "board": {"file": str(path), "warnings": []}, "layout": str(layout_path)})
        layout = json.loads(layout_path.read_text())
        self.assertEqual(layout["title"], "C0 intake board: Field study")
        self.assertEqual(layout["subtitle"], "Every region and value is PROPOSED by an agent. The user approves or corrects it here "
                          "before any generation. Approval: pending")
        rows = layout["rows"]
        self.assertEqual([row["label"] for row in rows], [
            "Legend, conflicts,\ngaps, flags", "Reference r", "References s, t", "Face, expression,\nstyle crops, pose",
            "", "Outfit and accessory\nitems (SAM 3)", "Measured targets",
        ])
        self.assertEqual([[cell.get("image") for cell in row["cells"]] for row in rows], [
            ["board/legend.png", "board/conflicts.png", "board/gaps.png", "board/flags.png"],
            ["board/ref_r.png", "board/view_r_front.png", "board/view_r_side.png", "board/view_r_left.png"],
            ["board/view_r_tilt.png", "board/ref_s.png", "board/ref_t.png"],
            ["face.png", "smile.png", "ink.png", "hatch.png"],
            ["light.png", "pose.png", "board/descriptions.png"], ["coat.png", None],
            ["board/colours.png", "board/shape.png", "back.png", "board/facts.png"],
        ])
        self.assertEqual(rows[1]["cells"][0]["caption"], f"r: turnaround | licence: {note[:90]}")
        self.assertEqual(rows[3]["cells"][0]["caption"], "r/front face crop (face)")
        self.assertEqual(rows[5]["cells"], [{"image": "coat.png", "caption": "r/front coat: NOT FOUND"},
                                             {"empty": "r/front belt: not found by SAM 3"}])
        self.assertEqual(rows[6]["cells"][2]["caption"], "answer key r/back: held out, never an input")
        self.assertEqual(text.call_args_list[0].args[0], [
            "render look (r, by reviewer, proposed): ink lines", "expression: no description (no front crop)",
            "pose: fingers visible",
        ])
        self.assertEqual(text.call_args.args[0][-1], "Approval: pending")
        build.assert_called_once_with(layout, path, self.home, roots=[self.home, self.home, path])

    def test_text_panel_wraps_ascii_punctuation_and_respects_requested_size(self):
        original_text = ImageDraw.ImageDraw.text
        positions = []

        def record(draw, xy, text, *args, **kwargs):
            positions.append((xy, text, kwargs.get("fill")))
            return original_text(draw, xy, text, *args, **kwargs)

        out = self.home / "text.png"
        with patch.object(ImageDraw.ImageDraw, "text", record):
            self.board.text_panel(["Blue–green…", ("Single line", (200, 80, 40))], out, width=400, title="Palette")
        self.assertEqual(positions, [((20, 18), "Palette", (20, 20, 20)), ((20, 69), "Blue-green...", (30, 30, 30)),
                                     ((20, 109), "Single line", (200, 80, 40))])
        with Image.open(out) as image:
            self.assertEqual((image.size, image.getpixel((0, 0))), ((400, 640), (250, 250, 248)))
        self.board.text_panel(["line"] * 18, out, width=400)
        with Image.open(out) as image:
            self.assertEqual(image.size, (400, 750))


class StepTests(unittest.TestCase):
    def test_prepare_extract_merge_board_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp)
            refbrief.add(folder, img, ref_id="sheet", note="outfit and colours")
            single = Path(tmp) / "single.png"
            im = Image.new("RGB", (200, 300), (255, 255, 255))
            figure(ImageDraw.Draw(im), 100, 20, 260, hair=(200, 60, 60))
            im.save(single)
            refbrief.add(folder, single, ref_id="style", note="style and hair only",
                         roles=["art_style", {"role": "hair", "priority": 2}])
            out = rs.prepare(folder, pose_fn=fake_pose(), upscalers=[])
            self.assertTrue(out["ok"], out)
            doc = refbrief.load(folder)
            self.assertEqual(len(doc["references"]["sheet"]["views"]), 3)
            self.assertIn("text_or_logo", [f["kind"] for f in doc["references"]["sheet"]["flags"]])
            view = next(iter(doc["references"]["sheet"]["views"]))
            refbrief.add_role(folder, {"ref": "sheet", "view": view, "role": "colours", "items": ["shirt", "skirt"]})
            refbrief.add_role(folder, {"ref": "sheet", "view": view, "role": "proportions"})
            refbrief.edit(folder, "sheet", {"answer_key": [v for v in doc["references"]["sheet"]["views"] if v != view][0]})
            refbrief.add_fact(folder, "the skirt is white", item="skirt", colour="#FFFFFF")
            rs.prepare(folder, pose_fn=fake_pose(), upscalers=[])
            rs.extract(folder, predictor=fake_predictor)
            doc = refbrief.load(folder)
            cols = doc["targets"]["sheet-colours-" + view]["values"]["items"]
            self.assertTrue(cols["shirt"]["found"] and cols["skirt"]["found"])
            self.assertLess(float(ri.delta_e(cols["skirt"]["swatches"][0]["lab"], ri.srgb_to_lab(np.array(SKIRT, np.uint8)))), 2)
            self.assertIn("heads", doc["targets"]["sheet-proportions-" + view]["values"]["proportions"])
            res = rs.merge(folder)
            topics = {c["topic"]: c for c in refbrief.load(folder)["conflicts"]}
            # Hair: red (style, priority 2) against teal (sheet colours, priority 1): the sheet wins.
            self.assertEqual(topics["colour:hair"]["decision"], "use sheet-colours-" + view)
            self.assertEqual(topics["fact:skirt"]["status"], "open")
            gaps = [g["what"] for g in refbrief.load(folder)["gaps"]]
            self.assertIn("back view", gaps)
            self.assertIn("expression", gaps)
            self.assertEqual(res["palette"]["hair"], cols["hair"]["base"])
            # The style-only reference contributes no outfit colours.
            self.assertNotIn("shirt", [i for t in doc["targets"].values() if t["ref"] == "style"
                                       for i in (t["values"].get("items") or {})])
            import refbrief_board
            out = refbrief_board.board(folder, Path(tmp) / "board.png")
            self.assertTrue((Path(tmp) / "board.png").is_file(), out)

    def test_decisions_item_help_and_corrected_text_survive_a_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp)
            refbrief.add(folder, img, ref_id="sheet", note="outfit")
            refbrief.add(folder, img, ref_id="art", note="style", roles=[{"role": "art_style", "view": "front"}])
            rs.prepare(folder, pose_fn=fake_pose(), upscalers=[])
            doc = refbrief.load(folder)
            view, v = next(iter(doc["references"]["sheet"]["views"].items()))
            x0, y0, x1, y1 = v["box"]
            with self.assertRaises(ValueError):   # a box for an item the role does not list
                refbrief.add_role(folder, {"ref": "sheet", "view": view, "role": "colours", "items": ["skirt"],
                                           "item_regions": {"shirt": [x0, y0, x1, y1]}})
            refbrief.add_role(folder, {"ref": "sheet", "view": view, "role": "colours", "items": ["shirt", "skirt", "cape"],
                                       "item_phrases": {"cape": ["shirt"]},
                                       "item_regions": {"shirt": [x0, y0, x1, y0 + (y1 - y0) * 0.3]}})
            role_id = refbrief.load(folder)["roles"][-1]["id"]
            with self.assertRaises(ValueError):   # dropping an item that still has a box
                refbrief.edit(folder, role_id, {"items": ["skirt", "cape"]})
            refbrief.edit(folder, role_id, {"items": ["shirt", "skirt", "cape"], "item_phrases": {}})
            self.assertNotIn("item_phrases", refbrief.load(folder)["roles"][-1])
            refbrief.edit(folder, role_id, {"item_phrases": {"cape": ["shirt"]}})
            refbrief.add_fact(folder, "the skirt is white", item="skirt", colour="#FFFFFF")
            seen = []
            rs.extract(folder, predictor=lambda pil, ph: seen.extend(ph) or fake_predictor(pil, ph), describe=True,
                       describe_fn=lambda p, ims: "proposed text")
            items = refbrief.load(folder)["targets"]["sheet-colours-" + view]["values"]["items"]
            self.assertTrue(items["cape"]["found"])            # found under its other phrase
            self.assertEqual(items["shirt"]["region"], "marked box")
            self.assertLess(items["shirt"]["box"][3] - items["shirt"]["box"][1], 0.15 * (y1 - y0))
            refbrief.edit(folder, "art-art_style-front", {"description": "corrected text", "by": "owner"})
            rs.extract(folder, predictor=fake_predictor, describe=True, describe_fn=lambda p, ims: "new text")
            desc = refbrief.load(folder)["targets"]["art-art_style-front"]["values"]["description"]
            self.assertEqual((desc["text"], desc["status"]), ("corrected text", "corrected"))
            rs.merge(folder)
            with self.assertRaises(ValueError):   # the white-skirt note is still open
                refbrief.approve(folder, "owner")
            with self.assertRaises(ValueError):
                refbrief.decide(folder, "fact:skirt", "nobody", "why")
            refbrief.decide(folder, "fact:skirt", "note", "the owner's note wins")
            res = rs.merge(folder)
            self.assertEqual(res["palette"]["skirt"], "#FFFFFF")
            self.assertEqual(refbrief.approve(folder, "owner")["approval"]["status"], "approved")

    def test_a_callout_without_a_body_is_not_a_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp, n=2)
            refbrief.add(folder, img, ref_id="sheet", note="n")
            calls = iter([fake_pose(0.8), fake_pose(0.05)])
            rs.prepare(folder, pose_fn=lambda rgb: next(calls)(rgb), upscalers=[])
            ref = refbrief.load(folder)["references"]["sheet"]
            self.assertEqual(len(ref["views"]), 1)
            self.assertIn("no body found", " ".join(f["detail"] for f in ref["flags"]))

    def test_reviewer_answers_become_text_and_hidden_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp, n=1)
            refbrief.add(folder, img, ref_id="a", note="n", roles=["outfit"])
            answer = {"text": True, "text_what": "SAMPLE", "feet_visible": False, "hands_visible": True}
            rs.prepare(folder, pose_fn=fake_pose(), upscalers=[], ask=True, ask_fn=lambda p, ims: answer)
            kinds = {(f["kind"], f.get("part")) for f in refbrief.load(folder)["references"]["a"]["flags"]}
            self.assertIn(("text", None), kinds)
            self.assertIn(("hidden", "feet"), kinds)
            self.assertNotIn(("hidden", "hands"), kinds)

    def test_feet_hidden_by_pose_and_reviewer_make_one_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp, n=1)
            refbrief.add(folder, img, ref_id="a", note="n", roles=["outfit"])

            def no_feet(rgb):
                out = fake_pose()(rgb)
                import refpose
                for name in ("l_ankle", "r_ankle"):
                    out["points"][refpose.BODY[name]][2] = 0.1
                return out
            answer = {"text": False, "text_what": "", "feet_visible": False, "hands_visible": True}
            rs.prepare(folder, pose_fn=no_feet, upscalers=[], ask=True, ask_fn=lambda p, ims: answer)
            doc = refbrief.load(folder)
            hidden = [f for f in doc["references"]["a"]["flags"] if f["kind"] == "hidden"]
            self.assertGreaterEqual(len(hidden), 2, hidden)
            feet = [g for g in rs.gaps(doc) if g["what"] == "a/main: feet"]
            self.assertEqual(len(feet), 1, feet)
            self.assertIn("vision reviewer", feet[0]["why"])

    def test_small_regions_are_flagged_with_the_upscaler_situation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder, img = new_brief(tmp, n=1)
            refbrief.add(folder, img, ref_id="a", note="n", roles=["outfit"])
            rs.prepare(folder, pose_fn=fake_pose(), upscalers=[])
            small = [f for f in refbrief.load(folder)["references"]["a"]["flags"] if f["kind"] == "small"]
            self.assertTrue(small and "no upscaler staged" in small[0]["detail"])
            rs.prepare(folder, pose_fn=fake_pose(), upscalers=["general_x4.safetensors"])
            small = [f for f in refbrief.load(folder)["references"]["a"]["flags"] if f["kind"] == "small"]
            self.assertIn("no upscaler measured as suitable", small[0]["detail"])



class VisionClientTests(unittest.TestCase):
    def test_key_comes_only_from_the_settings_file(self):
        import os
        from unittest import mock
        import vlm_client
        with tempfile.TemporaryDirectory() as tmp:
            settings = Path(tmp) / "settings.json"
            settings.write_text(json.dumps({"providers": {"vision": {"apiKey": "from-file"}}}))
            with mock.patch.dict(os.environ, {"ARTPIPE_VLM_KEY": "from-env"}, clear=False):
                os.environ.pop("ARTPIPE_VLM_KEY_FILE", None)
                self.assertEqual(vlm_client._key(), "")          # a raw key in the environment is ignored
            with mock.patch.dict(os.environ, {"ARTPIPE_VLM_KEY_FILE": str(settings),
                                              "ARTPIPE_VLM_KEY_PATH": "providers.vision.apiKey"}):
                self.assertEqual(vlm_client._key(), "from-file")

class ReferenceStepContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.rgba = np.full((96, 80, 4), [200, 190, 180, 220], dtype=np.uint8)
        self.mask = np.zeros(self.rgba.shape[:2], dtype=bool)
        self.mask[10:85, 12:66] = True
        self.hair = np.zeros_like(self.mask)
        self.hair[10:30, 40:65] = True
        self.rgba[self.hair] = [40, 60, 90, 255]
        self.pts = fake_pose()(self.rgba)["points"]

    def test_reference_pose_routes_largest_person_and_maps_canvas_points(self):
        from unittest.mock import Mock
        import refpose

        detector = Mock()
        detector.people.return_value = [(np.array([2, 3, 5, 7]), .9), (np.array([12, 10, 66, 85]), .5)]
        detector.keypoints.return_value = ([(1.24, 8.09)], [.9136])
        self.assertEqual(rs.dwpose_points(self.rgba[..., :3], detector),
                         {"points": [[1.2, 8.1, .914]], "people": 2})
        np.testing.assert_array_equal(detector.keypoints.call_args.args[1], [12, 10, 66, 85])
        detector.people.return_value = []
        self.assertEqual(rs.dwpose_points(self.rgba[..., :3], detector)["people"], 0)
        np.testing.assert_array_equal(detector.keypoints.call_args.args[1], [0, 0, 80, 96])
        with patch.object(rs, "_DETECTOR", None), patch.object(refpose, "DWPose", return_value=detector) as load:
            rs.dwpose_points(self.rgba[..., :3])
            rs.dwpose_points(self.rgba[..., :3])
            load.assert_called_once()
        self.mask[11, 13] = False

        def padded(image):
            self.assertEqual(image.shape, (95, 74, 3))
            np.testing.assert_array_equal(image[11, 11], [128, 128, 128])
            return {"points": [[10., 10., .93], [64., 85., .8]], "people": 1}

        self.assertEqual(rs.pose_on_view(self.rgba, self.mask, padded),
                         {"points": [[12., 10., .93], [66., 85., .8]], "people": 1})
        self.assertEqual(rs.pose_on_view(self.rgba, np.zeros_like(self.mask)), {"points": [], "people": 0})

    def test_reference_facing_and_visible_parts_use_exact_confidence(self):
        import refpose

        body = refpose.BODY
        for shoulders, nose, expected in (
            ((50, 30), 40, ("front", 0, None)), ((50, 30), 32, ("three-quarter", 45, "image-left")),
            ((50, 30), 48, ("three-quarter", 315, "image-right")), ((42, 39), 32, ("side", 90, "image-left")),
        ):
            points = [p[:] for p in self.pts]
            points[body["l_shoulder"]][0], points[body["r_shoulder"]][0] = shoulders
            points[body["nose"]][0] = nose
            result = rs.pose_summary(points, [12, 10, 66, 85])
            with self.subTest(shoulders=shoulders, nose=nose):
                self.assertEqual((result["label"], result["yaw"], result.get("faces")), expected)
                self.assertEqual(result["figure_score"], .8)
        points[body["l_eye"]][2] = .2
        points[body["r_eye"]][2] = .9
        points[body["l_knee"]][2] = .37864
        for index in rs.R_HAND:
            points[index][2] = .904
        points[112][2] = 0.
        vis = rs.visible_parts(points)
        self.assertTrue(vis["face"])
        self.assertTrue(vis["hands"])
        self.assertFalse(vis["knees"])
        self.assertEqual(vis["conf"], {"ankles": .8, "knees": .379, "hands": .861})
        self.assertEqual(rs.pose_summary([], [0, 0, 0, 0]), {"figure_score": 0., "label": "unknown"})

    def test_reference_upscalers_vision_configuration_and_role_filters_stay_local(self):
        from contextlib import nullcontext
        import os
        import vlm_client

        roots = (self.home / "comfyui/models", self.home / "models", self.home / "extra")
        for folder, names in zip(roots, (("x2.safetensors", "copy.txt"), ("x4.pth",), ("fixture.pt", "x2.safetensors"))):
            (folder / "upscale_models").mkdir(parents=True)
            for name in names:
                (folder / "upscale_models" / name).touch()
        with patch.dict(os.environ, {"ARTPIPE_EXTRA_MODELS": str(roots[-1])}):
            self.assertEqual(rs.staged_upscalers(self.home), ["fixture.pt", "x2.safetensors", "x4.pth"])
        path = self.home / "subject.png"
        with (patch.object(vlm_client, "configured", return_value=False) as cfg,
              patch.object(vlm_client, "ask_json") as ask):
            self.assertEqual(rs.ask_view(path), {})
            cfg.assert_called_once_with("describe")
            ask.assert_not_called()
        with (patch.object(vlm_client, "configured", return_value=True),
              patch.object(vlm_client, "use_role", return_value=nullcontext()) as role,
              patch.object(vlm_client, "ask_json", return_value={"text": True}) as ask):
            self.assertEqual(rs.ask_view(path), {"text": True})
            role.assert_called_once_with("describe")
            self.assertEqual(ask.call_args.args[1], [path])
        with patch.object(vlm_client, "ask_json", side_effect=AssertionError("injected reviewer should be used")):
            def broken(*args):
                raise RuntimeError("x" * 210)
            self.assertEqual(rs.ask_view(path, broken), {"error": "x" * 200})
        a = {"ref": "source", "view": "main", "role": "colours", "status": "approved"}
        b = dict(a, view="side", role="hair")
        c = dict(a, view=None, role="outfit")
        self.assertEqual(rs._roles_of({"roles": [a, b, c, dict(a, status="rejected")]}, "source", "main"), [a, c])

    def test_reference_kept_view_and_diagnostic_reasons_follow_roles(self):
        path = self.home / "sample.png"
        Image.fromarray(self.rgba).save(path)
        role = lambda ident, kind: {"id": ident, "ref": "sample", "role": kind, "status": "approved"}
        ref = {"file": path.name, "style": "ink", "views": {
            "marked": {"status": "corrected", "box": [12, 10, 65, 84]},
            "proposed": {"status": "proposed", "box": [1, 2, 3, 4]},
        }}
        doc = {"roles": [role("shape", "body_shape"), role("extras", "accessories"), role("palette", "colours"),
                         role("skin", "skin_tone")], "references": {"sample": ref}}
        with (patch.object(ri, "foreground", return_value=(self.mask, [1, 2, 3])),
              patch.object(ri, "colour_cast", return_value={"cast": [2.0, 5.2], "magnitude": 5.4}),
              patch.object(ri, "sharpness", return_value={"ratio": .12}),
              patch.object(ri, "cut_off", return_value=["top", "bottom"])):
            result = rs._prepare_ref(doc, self.home, "sample", ref, pose=True, pose_fn=fake_pose(),
                                     min_figure_px=630, max_cast=5., min_sharpness=.14, upscalers=["x2", "x4"],
                                     ask=True, ask_fn=lambda *a: {"text": True, "text_what": "Card number"})
        self.assertEqual(set(ref["views"]), {"marked"})
        kept = ref["views"]["marked"]
        self.assertEqual((kept["status"], kept["offset"], kept["height_px"], kept["figure_score"]),
                         ("corrected", [10, 8], 74, .8))
        self.assertEqual(result["views"]["marked"]["figure_score"], .8)
        flags = {f["kind"]: f for f in ref["flags"] if f["kind"] != "small"}
        self.assertEqual(flags["colour_cast"]["cast"], [2.0, 5.2])
        self.assertFalse(flags["colour_cast"]["corrected"])
        self.assertIn("colours, skin_tone", flags["colour_cast"]["detail"])
        self.assertIn("top of the head, feet and lower legs", flags["cut_off"]["detail"])
        self.assertEqual(flags["soft"]["value"], .12)
        self.assertIn("Card number", flags["text"]["detail"])
        small = {f["role"]: f for f in ref["flags"] if f["kind"] == "small"}
        self.assertEqual((small["extras"]["have_px"], small["extras"]["need_px"], small["extras"]["scale"]),
                         (74, 630, 8.51))
        self.assertIn("x2, x4", small["shape"]["detail"])
        kept["status"] = "approved"
        ans = {"feet_visible": False, "hands_visible": True}
        flags = rs._ask_flags("marked", path, kept, [], lambda *a: ans, ("body_shape", "pose"))
        self.assertIn("needed by body_shape, pose", flags[0]["detail"])

    def test_reference_exact_crops_boxes_and_normalized_landmarks(self):
        empty = np.zeros_like(self.mask)
        self.assertIsNone(rs._crop(self.rgba, empty, self.home / "absent.png"))
        self.assertEqual(rs._crop(self.rgba, self.hair, self.home / "hair.png", pad=.1, home=self.home), "hair.png")
        with Image.open(self.home / "hair.png") as im:
            self.assertEqual(im.size, (33, 28))
            self.assertEqual(im.getpixel((0, 0)), (200, 190, 180, 55))
            self.assertEqual(im.getpixel((4, 4)), (40, 60, 90, 255))
        np.testing.assert_allclose(rs.face_box(self.pts), [34., 4.3205, 46., 20.3517], atol=.001)
        self.assertEqual(rs.landmarks(self.pts, [12, 10, 66, 85]), {
            "eye": .0331, "shoulder": .1867, "hip": .5067, "knee": .7627, "ankle": 1.0187, "chin": .1227,
        })
        self.assertEqual(rs.item_rows({"trim": self.hair, "skin": self.mask}, [12, 10, 66, 85]),
                         {"trim": [0., .2667]})
        import refpose

        points = [p[:] for p in self.pts]
        shoulder = points[refpose.BODY["l_shoulder"]]
        for i in rs.L_HAND:
            points[i] = shoulder[:]
        self.assertIsNone(rs._hand_box(points, rs.L_HAND))
        points[refpose.BODY["l_elbow"]][2] = .1
        np.testing.assert_allclose(rs._hand_box(points, rs.L_HAND), [45.6, 20., 53.6, 28.])
        for j, i in enumerate(rs.R_HAND):
            points[i] = [12. + j % 4, 60. + j % 7, .91]
        np.testing.assert_allclose(rs._hand_box(points, rs.R_HAND), [5.3, 54.8, 21.7, 71.2])

    def test_reference_role_artifacts_preserve_palette_geometry_and_pose_overlay(self):
        patch_mask = np.zeros_like(self.mask)
        patch_mask[35:41, 15:20] = True
        els = {"hair": self.hair, "skin": self.mask, "jacket": patch_mask, "face": self.hair}
        def target(kind, options=None, *, points=None, masks=None):
            folder = self.home / kind
            result = {"values": {}, "files": {}}
            rs._extract_role({"role": kind, **(options or {})}, self.rgba, self.mask,
                             els if masks is None else masks, self.pts if points is None else points,
                             folder, result, self.home)
            return result

        colour = target("colours", {"items": ["jacket", "absent"], "ignore": ["skin"]}, masks=dict(els, absent=np.zeros_like(self.mask)))
        self.assertEqual(set(colour["values"]["items"]), {"hair", "jacket", "absent"})
        self.assertEqual(colour["values"]["items"]["jacket"]["box"], [15, 35, 20, 41])
        self.assertEqual(colour["values"]["items"]["absent"], {"found": False})
        with Image.open(self.home / colour["files"]["mask:jacket"]) as m:
            self.assertEqual((m.getpixel((15, 35)), m.getpixel((14, 35))), (255, 0))
        self.assertIn("figure_swatches", target("colours", masks={})["values"])
        hair = target("hair")
        self.assertEqual((hair["values"]["length"], hair["values"]["share"]), (.267, .1235))
        with Image.open(self.home / hair["files"]["mask"]) as im:
            self.assertEqual(im.getpixel((42, 12)), 255)
        with patch.object(ri, "swatches", wraps=ri.swatches) as swatches:
            self.assertEqual(target("skin_tone")["values"]["pixels"], 3550)
            self.assertEqual(swatches.call_args.kwargs["k"], 3)
        tiny = np.zeros_like(self.mask)
        tiny[30, 20] = True
        doc = {"values": {}, "files": {}}
        rs._extract_role({"role": "hair"}, self.rgba, tiny, {"hair": tiny}, [], self.home / "tiny", doc, self.home)
        self.assertEqual(doc["values"]["length"], 1.)
        shape = target("body_shape")["values"]
        self.assertEqual((shape["rows"]["chest"], shape["rows"]["thigh"], shape["rows"]["calf"]),
                         (.2897, .6347, .8523))
        self.assertTrue(shape["hair_excluded"])
        self.assertIn("waist", shape["widths"])
        self.assertEqual(target("expression", points=[])["values"]["face_from"], "sam3")
        self.assertEqual(target("notes", {"note": "Warm cloth"})["values"], {"note": "Warm cloth"})
        with patch.object(ri, "swatches", wraps=ri.swatches) as swatches:
            self.assertGreater(target("lighting")["values"]["skin_l_range"], 1)
            self.assertEqual(swatches.call_args.kwargs["k"], 3)
        style = target("art_style", masks={**els, "skin": patch_mask})
        self.assertIn("style:cloth", style["files"])
        self.assertEqual(style["values"]["line"], {"dark_share": 0.0, "median_l": 77.5})
        self.assertEqual(rs._line_stats(self.rgba, self.hair), {"dark_share": 0.0, "median_l": 25.0})
        pose = target("pose")
        with Image.open(self.home / pose["files"]["skeleton"]) as im:
            self.assertEqual(im.getpixel((0, 0)), (233, 229, 225))
            self.assertEqual(im.getpixel((30, 27)), (230, 90, 40))
            self.assertEqual(im.getpixel((54, 47)), (30, 160, 80))
            self.assertEqual(im.getpixel((59, 49)), (30, 160, 80))

    def test_reference_metadata_phrases_merge_priorities_and_held_out_views(self):
        self.assertEqual(rs._phrases({"role": "colours", "items": ["hair", "skin", "hat"],
                                     "item_phrases": {"hat": ["hat", "cap"]}}),
                         {"hair": ["hair", "long hair"], "skin": ["skin"], "hat": ["hat", "cap"]})
        self.assertEqual(rs._phrases({"role": "hair", "items": ["braid"]}),
                         {"hair": ["hair", "long hair", "braid"]})
        self.assertEqual(rs._phrases({"role": "expression"}), {"face": ["face"]})
        with self.assertRaisesRegex(ValueError, "not prepared"):
            rs._view_of({"references": {"empty": {}}}, {"ref": "empty"})

        roles = [
            {"ref": "fig", "view": "front", "role": "proportions", "status": "approved", "id": "shape-a", "priority": 1},
            {"ref": "fig", "view": "rear", "role": "proportions", "status": "proposed", "id": "shape-b", "priority": 1},
            {"ref": "fig", "view": "rear", "role": "body_shape", "status": "approved", "id": "width", "priority": 3},
            {"ref": "fig", "view": "side", "role": "pose", "status": "proposed", "id": "pose", "priority": 2},
            {"ref": "fig", "view": "hidden", "role": "skin_tone", "status": "proposed", "id": "skin", "priority": 3},
        ]
        references = {"fig": {"views": {"front": {"yaw": 0, "parts": {"feet": True}},
                                       "rear": {"yaw": 135, "parts": {"hands": True}},
                                       "side": {"yaw": 90, "parts": {"face": True}}, "hidden": {"yaw": 270}},
                             "flags": [{"kind": "cut_off", "severity": "warn", "view": "front",
                                        "edges": ["bottom"], "detail": "foot off edge"}]}}
        targets = {
            "shape-a": {"role": "proportions", "priority": 1, "values": {"landmarks": {"hip": .5}}},
            "shape-b": {"role": "proportions", "priority": 1, "values": {"landmarks": {"hip": .8}}},
            "width": {"role": "body_shape", "priority": 3, "values": {"widths": {"chest": .28}}},
            "skin": {"role": "skin_tone", "priority": 3, "values": {"swatches": [{"hex": "#aabbcc", "lab": [70, 1, 2]}]}},
        }
        doc = {"roles": roles, "references": references, "targets": targets, "answer_keys": [{"ref": "fig", "view": "front"}]}
        with patch.object(refbrief, "load", return_value=doc), patch.object(refbrief, "save"):
            report = rs.merge(self.home)
        self.assertEqual(report["palette"], {"skin": "#aabbcc"})
        self.assertEqual(report["conflicts"], [
            {"topic": "proportions:hip", "decision": "reviewer decides (equal priority)", "status": "open"},
        ])
        self.assertEqual(doc["conflicts"][0]["unit"], "relative difference")
        self.assertEqual(doc["merged"]["body_shape"]["widths"], {"from": "width", "values": {"chest": .28}})
        self.assertEqual(doc["merged"]["proportions"]["landmarks"]["from"], "shape-a")
        self.assertIn("front view", report["gaps"])
        self.assertIn("feet", report["gaps"])
        self.assertIn("fig/front: bottom", report["gaps"])
        self.assertNotIn("left side view", report["gaps"])
        self.assertNotIn("back three-quarter view", report["gaps"])
        roles[1]["status"] = roles[2]["status"] = "rejected"
        self.assertIn("back three-quarter view", [gap["what"] for gap in rs.gaps(doc)])
        self.assertNotIn("hands", report["gaps"])
        self.assertEqual(next(g for g in doc["gaps"] if g["what"] == "hair")["why"], "no reference has this role")

    def test_reference_prepare_distinguishes_repeat_labels_and_low_body_callouts(self):
        sheet = sheet_image(n=3, text=False)
        path = self.home / "nested" / "input" / "sheet.png"
        self.assertEqual(rs._save(sheet, path), str(path))
        ref = {"file": path.relative_to(self.home).as_posix()}
        shape = {"id": "shape", "ref": "sheet", "role": "colours", "status": "approved", "region": [0, 0, 48, 48]}
        doc = {"references": {"sheet": ref}, "roles": [shape]}
        poses = iter([fake_pose(.56), fake_pose(.31), fake_pose(.09)])
        with (patch.object(refbrief, "load", return_value=doc), patch.object(refbrief, "save"),
              patch.object(rs, "_home", return_value=self.home),
              patch.object(ri, "colour_cast", return_value={"cast": [2., 5.2], "magnitude": 5.4}),
              patch.object(ri, "sharpness", return_value={"ratio": .01}),
              patch.object(ri, "correct_cast", side_effect=lambda crop, *_: crop)):
            result = rs.prepare(self.home, pose_fn=lambda rgb: next(poses)(rgb))
        self.assertEqual(list(result["references"]["sheet"]["views"]), ["front", "front2"])
        self.assertEqual(ref["views"]["front2"]["figure_score"], .31)
        front_points = json.loads((self.home / "prepared/sheet/front.pose.json").read_text())["points"]
        face_rows = [p[1] for p in front_points[23:91] if p[2] >= .3]
        self.assertEqual(ref["views"]["front"]["face_px"], round(1.67 * (max(face_rows) - min(face_rows))))
        callout, = [f for f in ref["flags"] if f["kind"] == "callout"]
        self.assertGreater(callout["box"][0], 400)
        self.assertIn("no body found (pose 0.09)", callout["detail"])
        for view in ref["views"]:
            flags = {f["kind"]: f for f in ref["flags"] if f.get("view") == view}
            self.assertEqual(flags["small"]["need_px"], 64)
            self.assertEqual(flags["soft"]["detail"],
                             "little detail at pixel scale: blurred or enlarged from a smaller image")
            self.assertFalse(flags["colour_cast"]["corrected"])

    def test_reference_pose_reports_left_hand_in_coco_range_and_rounded_confidence(self):
        import refpose

        p = [point[:] for point in self.pts]
        for index in range(91, 112):
            p[index][2] = .41327
        for index in range(112, 133):
            p[index][2] = 0.
        p[refpose.BODY["l_ankle"]][2] = .4191
        self.assertEqual(rs.visible_parts(p)["conf"], {"ankles": .419, "hands": .413, "knees": .8})

    def test_reference_extract_keeps_mask_files_and_only_describes_eligible_roles(self):
        path = self.home / "input.png"
        Image.fromarray(self.rgba).save(path)
        roles = [{"id": name, "role": name, "ref": "ref", "priority": i, "status": "proposed"}
                 for i, name in enumerate(("notes", "skin_tone", "expression"), 1)]
        doc = {"roles": roles, "references": {"ref": {"views": {"main": {"file": path.name, "offset": [0, 0]}}}}}
        masks = {("ref", "main"): {"skin": self.mask, "face": self.hair}}
        with (patch.object(refbrief, "load", return_value=doc), patch.object(refbrief, "save"),
              patch.object(rs, "_home", return_value=self.home), patch.object(rs, "_describe") as describe):
            first = rs.extract(self.home, pose=False, describe=False, element_masks=masks)
            describe.assert_not_called()
            second = rs.extract(self.home, pose=False, describe=True, element_masks=masks)
            describe.assert_called_once()
            self.assertEqual(describe.call_args.args[0], "expression")
        self.assertEqual(first["targets"]["notes"], {"role": "notes", "values": ["note"], "files": 0})
        self.assertEqual(first["targets"]["skin_tone"]["files"], 1)
        self.assertEqual(second["targets"]["expression"]["values"], ["description", "face_box", "face_from", "face_px"])

    def test_reference_details_and_description_choose_relevant_crops(self):
        from contextlib import nullcontext
        import vlm_client

        files = {"plot": "primary.png", "style:hair": "hair.png", "face": "face.png",
                 "style:cloth": "cloth.png", "style:hand": "hand.png", "style:extra": "extra.png"}
        for kind, leaves, fragment in (("lighting", ["primary.png"], "lighting in this image"),
                                       ("expression", ["hair.png", "face.png", "cloth.png", "hand.png"], "facial expression")):
            with (self.subTest(kind=kind),
                  patch.object(vlm_client, "use_role", return_value=nullcontext()) as role,
                  patch.object(vlm_client, "ask", return_value=" Observed details. ") as ask,
                  patch.object(vlm_client, "endpoint", return_value=("fixture", "Named reviewer")) as endpoint):
                out = rs._describe(kind, {"files": files}, self.home)
                self.assertEqual(out, {"text": "Observed details.", "by": "Named reviewer", "status": "proposed"})
                self.assertIn(fragment, ask.call_args.args[0])
                self.assertEqual(ask.call_args.args[1], [self.home / leaf for leaf in leaves])
                role.assert_called_once_with("describe")
                endpoint.assert_called_once_with("describe")
        with patch.object(vlm_client, "endpoint", side_effect=RuntimeError):
            found = rs._describe("render_look", {"files": {"image": "picture.png"}}, self.home,
                                 lambda p, images: images[0].name)
        self.assertEqual(found["text"], "picture.png")

        # Alpha distinguishes equally textured patches without changing the edge scores.
        pixels = np.full((160, 170, 4), 180, dtype=np.uint8)
        pixels[..., 3] = np.arange(170, dtype=np.uint8)
        mask = np.zeros((160, 170), dtype=bool)
        mask[17:135, 18:150] = True
        out = rs._detail_crop(pixels, mask, self.home / "detail.png", self.home)
        with Image.open(self.home / out) as crop:
            self.assertEqual((crop.size, crop.getpixel((0, 0))), ((37, 37), (180, 180, 180, 18)))
        pixels[55:68, 60:82, :3] = 20
        out = rs._detail_crop(pixels, mask, self.home / "detail.png", self.home)
        with Image.open(self.home / out) as crop:
            self.assertEqual(crop.getpixel((0, 0)), (180, 180, 180, 48))
            self.assertTrue(np.any((np.asarray(crop) == [20, 20, 20, 72]).all(axis=2)))

    def test_reference_colour_conflict_approval_overrides_priority(self):
        roles = [{"id": rid, "priority": i, "status": "approved", "ref": "ref", "role": "outfit"}
                 for i, rid in enumerate(("a", "b"), 1)]
        chips = [{"hex": "#202020", "lab": [2, 0, 0]}, {"hex": "#eeeeee", "lab": [95, 0, 0]}]
        targets = {role["id"]: dict(role, values={"items": {"vest": {"found": True, "swatches": [chip]}}})
                   for role, chip in zip(roles, chips)}
        doc = {"targets": targets, "roles": roles, "references": {"ref": {"views": {}}}}
        with patch.object(refbrief, "load", return_value=doc), patch.object(refbrief, "save"):
            first = rs.merge(self.home)
            self.assertEqual(first["palette"], {"vest": "#202020"})
            self.assertEqual(doc["conflicts"][0]["unit"], "colour (CIEDE2000)")
            doc["conflicts"][0].update(status="approved", use="b")
            self.assertEqual(rs.merge(self.home)["palette"], {"vest": "#eeeeee"})
        self.assertEqual(doc["merged"]["palette"]["vest"]["from"], "b")
        self.assertEqual(next(g for g in doc["gaps"] if g["what"] == "feet")["status"], "open")


if __name__ == "__main__":
    unittest.main()
