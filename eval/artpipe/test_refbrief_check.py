"""`./art brief check`: each check passes a matching image and fails its known-bad copy (no weights)."""

from pathlib import Path
import json
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import numpy as np
from PIL import Image

import refbrief
import refbrief_check as rc
import refbrief_image as ri
import refbrief_job as rj

W, H, TOP, BOTTOM, X0, X1 = 240, 480, 30, 450, 80, 160
# Item rows as fractions of the figure height: hair, shirt, skirt, boots (to the soles).
ROWS = {"hair": (0.0, 0.2), "shirt": (0.2, 0.45), "skirt": (0.45, 0.55), "boots": (0.55, 1.0)}
COLOURS = {"hair": (120, 70, 190), "shirt": (176, 185, 192), "skirt": (50, 51, 53), "boots": (60, 60, 64)}
ITEMS = ("shirt", "skirt", "boots")


def lab(rgb):
    return [round(float(v), 1) for v in ri.srgb_to_lab(np.array([rgb], np.uint8))[0]]


def draw(rows=ROWS, colours=COLOURS, soft=True, flat_from=1.0, bottom=BOTTOM, size=(W, H), alpha=False):
    """A column figure. soft: smooth shading bands across each item (render look);
    flat_from: fraction of the height from which every fill is flat (a second style mixed in)."""
    a = np.zeros((size[1], size[0], 4), np.uint8)
    a[..., :3] = 200
    a[..., 3] = 0 if alpha else 255
    hgt = bottom - TOP
    for name, (t, b) in rows.items():
        y0, y1 = TOP + int(t * hgt), TOP + int(b * hgt)
        c = np.array(colours[name], np.float32)
        for y in range(y0, min(y1, size[1])):
            for x in range(X0, X1):
                k = (18 * np.sin(2 * np.pi * (x - X0) / 24)
                     if soft and (y - TOP) / hgt < flat_from else 0.0)
                a[y, x, :3] = np.clip(c + k, 0, 255)
                a[y, x, 3] = 255
    return a


def masks(rows=ROWS, bottom=BOTTOM, size=(W, H), drop=()):
    hgt = bottom - TOP
    out = {}
    for name, (t, b) in rows.items():
        if name in drop:
            continue
        m = np.zeros((size[1], size[0]), bool)
        m[TOP + int(t * hgt):min(size[1], TOP + int(b * hgt)), X0:X1] = True
        out[name] = m
    return out


def pose(ankle=0.92):
    """pose_fn: ankles at `ankle` of the figure inside the padded canvas pose_on_view builds."""
    def fn(rgb):
        h, w = rgb.shape[:2]
        fig = (h - 8) / 1.16          # canvas = figure height + 2 * (0.08 * height + 4)
        pad = (h - fig) / 2
        pts = [[w / 2, h / 2, 0.0] for _ in range(133)]
        for i in (15, 16):
            pts[i] = [w / 2 + (i - 15.5) * 10, pad + ankle * fig, 0.8]
        return {"points": pts, "people": 1}
    return fn


def make_brief(folder: Path):
    """A brief with a soft-shaded style source, a flat outfit view and measured targets."""
    (folder / "prepared/art").mkdir(parents=True)
    (folder / "prepared/sheet").mkdir(parents=True)
    Image.fromarray(draw(alpha=True)).save(folder / "prepared/art/main.png")
    Image.fromarray(draw(soft=False, alpha=True)).save(folder / "prepared/sheet/front.png")
    fg_share = {n: (b - t) for n, (t, b) in ROWS.items()}
    doc = {"schema": refbrief.SCHEMA, "name": "t", "title": "", "references": {
        "art": {"file": "references/art.png", "note": "style", "views": {
            "main": {"file": "prepared/art/main.png", "label": "front", "box": [0, 0, W, H], "offset": [0, 0]}}},
        "sheet": {"file": "references/sheet.png", "note": "outfit", "views": {
            "front": {"file": "prepared/sheet/front.png", "label": "front", "box": [0, 0, W, H], "offset": [0, 0]}}}},
        "roles": [
            {"id": "art-art_style", "role": "art_style", "ref": "art", "view": None, "items": [], "status": "approved"},
            {"id": "sheet-outfit-front", "role": "outfit", "ref": "sheet", "view": "front", "items": list(ITEMS),
             "status": "approved"},
            {"id": "sheet-proportions-front", "role": "proportions", "ref": "sheet", "view": "front", "items": [],
             "status": "approved"}],
        "answer_keys": [], "facts": [], "conflicts": [], "gaps": [], "approval": {"status": "approved"},
        "targets": {
            "art-art_style": {"role": "art_style", "values": {}, "files": {}},
            "sheet-outfit-front": {"role": "outfit", "values": {"items": {
                n: {"found": True, "share": fg_share[n]} for n in ITEMS}}, "files": {}},
            "sheet-proportions-front": {"role": "proportions", "values": {
                "item_rows": {n: list(v) for n, v in ROWS.items()}, "landmarks": {"ankle": 0.92}}, "files": {}}},
        "merged": {"palette": {n: {"hex": ri.hex_of(c), "lab": lab(c), "from": "sheet-colours"}
                               for n, c in COLOURS.items()}}}
    (folder / "brief.json").write_text(json.dumps(doc))
    return folder


class BriefCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = make_brief(Path(self.tmp.name) / "brief")

    def tearDown(self):
        self.tmp.cleanup()

    def run_case(self, image, m, ankle=0.92, blocking=()):
        path = self.home / "case.png"
        Image.fromarray(image).save(path)
        doc = rc.check(self.home, [path], out=self.home / "out", masks_from={"img0": m}, pose_fn=pose(ankle),
                       embed_fn=False, blocking=blocking)
        return doc["results"][0]

    def test_matching_image_passes_every_check(self):
        r = self.run_case(draw(), masks())
        self.assertTrue(r["pass"], r["fails"])
        self.assertEqual(r["proportions"]["median"], 0.0)
        self.assertLess(max(r["colours"]["de"].values()), 10)

    def test_wrong_hair_colour_fails_colours(self):
        r = self.run_case(draw(colours={**COLOURS, "hair": (220, 60, 160)}), masks())
        # Advisory by default (clean false fails across styles); blocking on request.
        self.assertEqual((r["fails"], r["advisory_fails"], r["pass"]), ([], ["colours"], True))
        self.assertEqual(r["colours"]["over"], ["hair"])
        r = self.run_case(draw(colours={**COLOURS, "hair": (220, 60, 160)}), masks(), blocking="colours")
        self.assertEqual((r["fails"], r["pass"]), (["colours"], False))

    def test_stretched_legs_fail_proportions(self):
        rows = {n: (t, b) for n, (t, b) in ROWS.items()}
        rows = {n: ((t if t < 0.45 else 0.45 + (t - 0.45) * 1.1) / 1.055,
                    (b if b < 0.45 else 0.45 + (b - 0.45) * 1.1) / 1.055) for n, (t, b) in rows.items()}
        r = self.run_case(draw(rows=rows), masks(rows=rows))
        # A one-character limit: reported, and blocking only on request.
        self.assertEqual((r["fails"], r["advisory_fails"], r["pass"]), ([], ["proportions"], True))
        self.assertGreater(r["proportions"]["median"], rc.LIMITS["proportion_ratio"])
        r = self.run_case(draw(rows=rows), masks(rows=rows), blocking=["pose,proportions"])
        self.assertEqual((r["fails"], r["pass"]), (["proportions"], False))
        self.assertEqual(rc.blocking_gates("all"), set(rc.GATES))
        with self.assertRaisesRegex(ValueError, "Unknown advisory gate"):
            rc.blocking_gates(["colour"])

    def test_missing_item_fails_items(self):
        r = self.run_case(draw(), masks(drop=("skirt",)))
        self.assertEqual(r["items"]["missing"], ["skirt"])
        self.assertIn("items", r["fails"])

    def test_cut_off_feet_fail_figure(self):
        cut = draw(bottom=H + 40)          # figure runs past the frame
        r = self.run_case(cut, masks(bottom=H + 40))
        self.assertFalse(r["figure"]["in_frame"])
        self.assertIn("figure", r["fails"])

    def test_feet_missing_below_ankles_fail_figure(self):
        r = self.run_case(draw(), masks(), ankle=0.99)
        self.assertFalse(r["figure"]["feet"]["pass"])
        self.assertIn("figure", r["fails"])

    def test_second_style_mixed_in_fails_style(self):
        r = self.run_case(draw(flat_from=0.5), masks())
        self.assertIn("style", r["fails"])
        self.assertEqual(r["style"]["nearer_source"][:2], [True, True])
        self.assertFalse(all(r["style"]["nearer_source"][2:]))

    def test_arms_down_fail_an_a_pose(self):
        import refpose

        def pts(wrist_dx, wrist_dy):
            out = [[0.0, 0.0, 0.0] for _ in range(133)]
            for n, (x, y) in {"l_hip": (110, 250), "r_hip": (130, 250), "l_elbow": (100 - wrist_dx / 2, 170),
                              "r_elbow": (140 + wrist_dx / 2, 170), "l_wrist": (100 - wrist_dx, 170 + wrist_dy),
                              "r_wrist": (140 + wrist_dx, 170 + wrist_dy)}.items():
                out[refpose.BODY[n]] = [x, y, 0.9]
            return out

        fg = np.zeros((400, 240), bool)
        fg[20:420 - 20, 60:180] = True
        box = ri.bbox(fg)
        p = {"pose": rc.arm_offsets(pts(60, 40), box)}
        self.assertTrue(rc.check_pose(fg, pts(60, 40), p, rc.LIMITS)["pass"])
        down = rc.check_pose(fg, pts(5, 90), p, rc.LIMITS)
        self.assertFalse(down["pass"])
        self.assertGreater(down["worst"], rc.LIMITS["pose_arm"])

    def test_dark_or_shrunken_hands_fail_hands(self):
        skin = (250, 240, 225)
        src = np.full((400, 240, 3), 200, np.uint8)
        fg = np.zeros((400, 240), bool)
        fg[20:380, 60:180] = True
        hand = np.zeros_like(fg)
        hand[200:230, 60:80] = hand[200:230, 160:180] = True
        src[fg] = (60, 60, 60)
        src[hand] = skin
        want = rc.hand_target(np.dstack([src, fg * 255]).astype(np.uint8), fg, hand)
        self.assertTrue(rc.check_hands(src, fg, hand, want, rc.LIMITS)["pass"])
        gloved = src.copy()
        gloved[hand] = (50, 52, 55)
        self.assertFalse(rc.check_hands(gloved, fg, hand, want, rc.LIMITS)["pass"])
        small = hand.copy()
        small[200:224] = False                      # fused into a fifth of the area
        self.assertFalse(rc.check_hands(src, fg, small, want, rc.LIMITS)["pass"])
        self.assertFalse(rc.check_hands(src, fg, None, want, rc.LIMITS)["pass"])

    def test_missing_print_fails_accents_and_palette_trims_are_left_to_colours(self):
        img = np.full((300, 200, 3), 200, np.uint8)
        fg = np.zeros((300, 200), bool)
        fg[20:280, 40:160] = True
        sleeve = np.zeros_like(fg)
        sleeve[100:200, 40:160] = True
        img[fg] = (51, 52, 54)
        img[110:130, 60:140] = (190, 160, 70)            # gold print
        img[190:200, 40:160] = (120, 70, 190)            # purple trim, a palette colour
        p = {"palette": {"hair": {"lab": lab((120, 70, 190))}},
             "accents": {"sleeve": rc.accent_bins(img, sleeve & fg)}}
        self.assertTrue(rc.check_accents(img, fg, {"sleeve": sleeve}, p, rc.LIMITS)["pass"])
        plain = img.copy()
        plain[110:130, 60:140] = (51, 52, 54)
        r = rc.check_accents(plain, fg, {"sleeve": sleeve}, p, rc.LIMITS)
        self.assertFalse(r["pass"])
        self.assertTrue(r["missing"]["sleeve"])
        no_trim = img.copy()
        no_trim[190:200, 40:160] = (51, 52, 54)
        self.assertTrue(rc.check_accents(no_trim, fg, {"sleeve": sleeve}, p, rc.LIMITS)["pass"])

    def test_mottled_hair_fails_hair_and_clean_strands_pass(self):
        from scipy import ndimage as ndi
        rng = np.random.default_rng(0)
        fg = np.zeros((600, 300), bool)
        fg[20:580, 60:240] = True
        hair = np.zeros_like(fg)
        hair[40:500, 80:220] = True
        img = np.full((600, 300, 3), 200, np.uint8)
        img[fg] = (60, 60, 60)
        tones = np.array([(60, 30, 95), (120, 70, 190), (200, 170, 235)], np.uint8)   # one hue, three tones
        stripes = np.array([1, 1, 1, 1, 1, 0, 0, 2])[(np.arange(300) // 6) % 8]   # mostly the mid tone
        img[hair] = tones[np.broadcast_to(stripes, hair.shape)[hair]]
        p = {"hair": rc.hair_stats(img, hair, fg)}
        self.assertTrue(rc.check_hair(img, fg, hair, p, rc.LIMITS)["pass"])
        # hue mottling: low-frequency grey and off-hue patches
        lab_img = ri.srgb_to_lab(img).astype(np.float64)
        turn = np.radians(25 * ndi.gaussian_filter(rng.standard_normal(fg.shape), 20) / 0.02)
        a, b = lab_img[..., 1], lab_img[..., 2]
        lab_img[..., 1] = np.where(hair, a * np.cos(turn) - b * np.sin(turn), a)
        lab_img[..., 2] = np.where(hair, a * np.sin(turn) + b * np.cos(turn), b)
        from skimage import color
        hue_bad = (color.lab2rgb(lab_img) * 255).clip(0, 255).astype(np.uint8)
        r = rc.check_hair(hue_bad, fg, hair, p, rc.LIMITS)
        self.assertEqual(r["fails"], ["hue"])
        # tone smearing: an airbrushed wash spreads the tones evenly
        wash = img.copy()
        ramp = np.linspace(0, 1, 460)[:, None, None]
        grad = (tones[0] * (1 - ramp) + tones[2] * ramp).astype(np.uint8)
        wash[40:500, 80:220] = np.broadcast_to(grad, (460, 140, 3))
        self.assertIn("tones", rc.check_hair(wash, fg, hair, p, rc.LIMITS)["fails"])

    def test_marked_items_are_reported_not_gated(self):
        doc = json.loads((self.home / "brief.json").read_text())
        doc["targets"]["sheet-outfit-front"]["values"]["items"]["skirt"]["region"] = "marked box"
        (self.home / "brief.json").write_text(json.dumps(doc))
        r = self.run_case(draw(), masks(drop=("skirt",)))
        self.assertNotIn("items", r["fails"])
        self.assertEqual(r["items"]["marked_in_brief"], {"skirt": False})

    def test_recolour_moves_a_failing_item_onto_the_palette_and_keeps_its_shading(self):
        bad = draw(colours={**COLOURS, "hair": (90, 120, 125)})
        path = self.home / "bad.png"
        Image.fromarray(bad).save(path)
        rec = rc.fix_colours(self.home, path, self.home / "fixed.png", masks_from={"img": masks()})
        self.assertEqual(list(rec["items"]), ["hair"])
        fixed = np.asarray(Image.open(self.home / "fixed.png").convert("RGBA"))
        r = self.run_case(fixed, masks())
        self.assertNotIn("colours", r["fails"])
        self.assertNotIn("style", r["fails"])          # shading kept
        self.assertTrue((fixed[300:, :, :3] == bad[300:, :, :3]).all())   # untouched items keep their pixels
        # The recorded edit step replays the fix pixel for pixel.
        import pixel_edits
        step = {**rec["step"], "id": "fix"}
        pixel_edits.validate(step)
        out = self.home / "replay"
        out.mkdir()
        replay = pixel_edits.recolor(step, out, Path)
        self.assertTrue((np.asarray(Image.open(replay).convert("RGBA")) == fixed).all())
        self.assertEqual(json.loads((out / "changes.json").read_text())["outside_changed"], 0)

    def test_recolor_shift_is_validated(self):
        import pixel_edits
        job = {"kind": "edit", "input": "a.png", "recolor": [{"name": "x", "mask": "m.png", "shift": [1, 2, 3]}]}
        pixel_edits.validate(job)
        for bad in ([1, 2], [1, 2, "3"], [0, 0, 500]):
            with self.assertRaises(ValueError):
                pixel_edits.validate({**job, "recolor": [{"name": "x", "mask": "m.png", "shift": bad}]})
        with self.assertRaises(ValueError):
            pixel_edits.validate({**job, "recolor": [{"name": "x", "mask": "m.png", "shift": [1, 2, 3],
                                                      "color": "#ffffff"}]})

    def test_extra_phrases_join_the_brief_phrases(self):
        p = rc.plan(refbrief.load(self.home), self.home)
        els = rc.phrases(p, {"skirt": ["pleats"]})
        self.assertEqual(els["skirt"], ["skirt", "pleats"])
        self.assertEqual(els["hair"], ["hair", "long hair"])

    def test_softness_separates_flat_and_soft_fills(self):
        soft = rc.softness(draw(), draw()[..., 0] != 200)
        flat = rc.softness(draw(soft=False), draw()[..., 0] != 200)
        self.assertTrue(all(s > 0.3 for s in soft), soft)
        self.assertTrue(all(f < 0.05 for f in flat), flat)


class BriefJob(unittest.TestCase):
    """The front step made from a brief: role-labelled images and targets in the prompt (no weights)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = make_brief(Path(self.tmp.name) / "brief")
        self.doc = refbrief.load(self.home)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sources_put_the_pose_and_outfit_source_first_and_name_roles(self):
        ims = rj.sources(self.doc, self.home)
        self.assertEqual([im["ref"] for im in ims], ["sheet", "art"])
        roles = rj.image_roles(ims)
        self.assertIn("outfit", roles[0])
        self.assertIn("do not copy its art style", roles[0])
        self.assertIn("do not copy its outfit", roles[1])

    def test_targets_name_items_colours_and_neutral_expression(self):
        text = rj.front_prompt(self.doc, ["a", "b"], view_words="front view", framing="one figure",
                               background="plain grey", expression="a calm neutral expression")
        for want in ("Image 1 is a.", "shirt, skirt, boots", "hair dark purple (#7846BE)",
                     "Expression: a calm neutral expression.", "Background: plain grey."):
            self.assertIn(want, text)

    def test_arm_facts_follow_the_pose_role(self):
        import math
        self.assertEqual(rj.arm_facts(self.doc), {})          # no pose role
        pts = [[0.0, 0.0, 0.0] for _ in range(133)]
        for s, sh, wr, deg in (("l", 5, 9, 60.0), ("r", 6, 10, 30.0)):
            sign = 1 if s == "l" else -1
            pts[sh] = [100.0, 100.0, 0.9]
            pts[wr] = [100 + sign * 50 * math.cos(math.radians(deg)), 100 + 50 * math.sin(math.radians(deg)), 0.9]
        doc = {**self.doc, "roles": self.doc["roles"] + [
            {"id": "sheet-pose-front", "role": "pose", "ref": "sheet", "view": "front", "status": "approved"}],
            "targets": {**self.doc["targets"], "sheet-pose-front": {"values": {"points": pts}}}}
        self.assertEqual(rj.arm_facts(doc), {"l_arm_angle": 60.0, "r_arm_angle": 30.0})
        pts[9][2] = 0.1                                       # an unsure wrist is left to the default
        self.assertEqual(rj.arm_facts(doc), {"r_arm_angle": 30.0})

    def test_colour_names(self):
        self.assertEqual(rj.colour_name(lab((120, 70, 190))), "dark purple")
        self.assertEqual(rj.colour_name(lab((254, 252, 235))), "warm off-white")
        self.assertEqual(rj.colour_name(lab((51, 52, 54))), "very dark grey")

    def test_brief_job_variants(self):
        from capabilities.refset import run as refset_run
        import refset

        spec = refset.load_spec()
        style = {"engine": "qwenedit"}
        image = {"name": "body_front", "camera": {"framing": "full_body", "yaw": 0}}
        refs = [("a.png", "x"), ("b.png", "y"), ("c.png", "z"), ("d.png", "w")]
        with self.assertRaises(ValueError):
            refset_run._brief_job({}, (self.doc, self.home), image, spec, style, refs, 1, (832, 1216), "")
        job = refset_run._brief_job({}, (self.doc, self.home), image, spec, {"engine": "klein"}, refs, 1, (832, 1216), "")
        self.assertEqual((job["kind"], job["input"], job["references"]), ("edit", "a.png", ["b.png", "c.png", "d.png"]))
        text = refset_run._brief_job({"brief_images": False}, (self.doc, self.home), image, spec, {"engine": "klein"},
                                     refs, 1, (832, 1216), "")
        self.assertEqual(text["kind"], "character")
        self.assertNotIn("input", text)
        self.assertNotIn("Image 1", text["prompt"])
        tuned = refset_run._brief_job({"front_settings": {"distill": False, "steps": 40}}, (self.doc, self.home),
                                      image, spec, style, refs[:3], 1, (832, 1216), "")
        self.assertEqual((tuned["distill"], tuned["steps"], tuned["engine"]), (False, 40, "qwenedit"))
        from capabilities.refset import plan as refset_plan
        with self.assertRaises(ValueError):
            refset_plan.validate({"brief": "b.json", "front_settings": {"sampler": "euler"}})


if __name__ == "__main__":
    unittest.main()
