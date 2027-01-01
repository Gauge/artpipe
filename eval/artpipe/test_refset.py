from pathlib import Path
import sys
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from urllib.parse import urlsplit
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))

import numpy as np

import refrig
import refset
from capabilities.refset import run as runtime


def px(record, name):
    return record["body"][refrig.BODY18.index(name)]


class RigTests(unittest.TestCase):
    def test_front_view_puts_the_left_side_on_image_right(self):
        rec = refrig.project(refrig.solve("apose"), 0)
        self.assertGreater(px(rec, "l_wrist")[0], px(rec, "r_wrist")[0])
        self.assertGreater(px(rec, "l_wrist")[1], px(rec, "l_shoulder")[1])  # A-pose: wrists below shoulders

    def test_yaw_90_shows_the_left_side_facing_image_left(self):
        rec = refrig.project(refrig.solve("apose"), 90)
        self.assertLess(px(rec, "nose")[0], px(rec, "neck")[0] - 5)
        left_foot_toe = rec["foot"][refrig.FOOT6.index("l_big_toe")]
        self.assertLess(left_foot_toe[0], px(rec, "l_ankle")[0])
        self.assertGreater(rec["depth"]["l_shoulder"], rec["depth"]["r_shoulder"])  # left side is nearer
        mirrored = refrig.project(refrig.solve("apose"), 270)
        self.assertGreater(px(mirrored, "nose")[0], px(mirrored, "neck")[0] + 5)

    def test_back_view_mirrors_the_front(self):
        rec = refrig.project(refrig.solve("apose"), 180)
        self.assertLess(px(rec, "l_wrist")[0], px(rec, "r_wrist")[0])

    def test_tpose_arms_are_horizontal_and_rom_keeps_the_standing_scale(self):
        t = refrig.project(refrig.solve("tpose"), 0)
        self.assertAlmostEqual(px(t, "l_wrist")[1], px(t, "l_shoulder")[1], delta=2)
        stand = refrig.project(refrig.solve("apose"), 0)
        crouch = refrig.project(refrig.solve("crouch"), 0)
        self.assertAlmostEqual(stand["scale_px"], crouch["scale_px"], places=6)
        self.assertGreater(px(crouch, "nose")[1], px(stand, "nose")[1] + 100)  # head drops in a crouch
        for pose in refrig.POSES:
            world = refrig.solve(pose)
            feet = [world[n][1] for n in ("l_heel", "r_heel", "l_big_toe", "r_big_toe")]
            self.assertAlmostEqual(min(feet), 0.0, places=6)

    def test_head_count_changes_head_size_not_height(self):
        a = refrig.guide_heights({"heads": 7.5})
        b = refrig.guide_heights({"heads": 5.5})
        self.assertLess(b["chin"], a["chin"])
        self.assertEqual(a["head_top"], 1.0)
        with self.assertRaises(ValueError):
            refrig.proportions({"heads": 1})

    def test_palm_view_thumb_side_and_fist_is_compact(self):
        open_l = refrig.project_hand(refrig.hand_world("open", "l"), "l", 0)["l_hand"]
        self.assertLess(open_l[4][0], open_l[20][0])  # left palm: thumb tip image-left of little tip
        open_r = refrig.project_hand(refrig.hand_world("open", "r"), "r", 0)["r_hand"]
        self.assertGreater(open_r[4][0], open_r[20][0])
        world_open, world_fist = refrig.hand_world("open", "l"), refrig.hand_world("fist", "l")
        tip = lambda w: np.linalg.norm(w["l_middle4"] - w["l_wrist"])
        self.assertLess(tip(world_fist), 0.6 * tip(world_open))

    def test_control_render_has_hands_and_feet(self):
        rec = refrig.project(refrig.solve("apose"), 0, size=(416, 608))
        img = refrig.draw(rec)
        self.assertEqual(img.shape, (608, 416, 3))
        no_hands = refrig.draw(rec, hands=False)
        self.assertGreater(int((img != no_hands).any(-1).sum()), 50)


class FitTests(unittest.TestCase):
    def test_fit_recovers_the_rig_proportions_from_its_own_projection(self):
        import refpose
        props = refrig.proportions({"heads": 6.0, "upper_arm": 0.16})
        rec = refrig.project(refrig.solve("tpose", props), 0)
        body = dict(zip(refrig.BODY18, rec["body"]))
        top, ground = rec["guides"]["head_top"], rec["guides"]["ground"]
        chin_y = ground - refrig.landmark_heights(props)["chin"] * (ground - top) / 0.998
        fit = refpose.fit_proportions({"body": body, "chin": (0, chin_y)}, top, ground)
        self.assertAlmostEqual(fit["heads"], 6.0, delta=0.15)
        self.assertAlmostEqual(fit["upper_arm"], 0.16, delta=0.01)
        refrig.proportions(fit)   # every fitted key is a valid proportion

    def test_implausible_fits_are_dropped(self):
        import refpose
        body = {"l_shoulder": (0, 100), "r_shoulder": (900, 100)}
        self.assertNotIn("shoulder_width", refpose.fit_proportions({"body": body}, 0, 1000))


class SpecTests(unittest.TestCase):
    def setUp(self):
        self.spec = refset.load_spec()

    def test_every_image_has_the_required_facts(self):
        vrm = set(self.spec["facts"]["expressions"])
        self.assertEqual(len(vrm), 18)
        for image in self.spec["images"]:
            for key in ("name", "group", "purpose", "camera", "visible", "tags"):
                self.assertIn(key, image, image["name"])
            self.assertIn(image["camera"]["framing"], refset.FRAMINGS)
            self.assertIn("yaw", image["camera"])
        names = {i["name"] for i in self.spec["images"]}
        self.assertTrue({f"expr_{p}" for p in vrm} <= names)
        self.assertTrue({"body_front", "body_side", "body_back", "body_three_quarter", "body_tpose_front",
                         "base_front", "head_front", "head_top", "rom_crouch_side", "foot_left_sole"} <= names)

    def test_selection_adds_the_canonical_sources(self):
        images = refset.expand(self.spec, items=["Red Scarf"], layers=["shirt", "jacket"])
        chosen = refset.select(images, ["expr_happy"])
        self.assertEqual([i["name"] for i in chosen], ["body_front", "head_front", "expr_happy"])
        names = [i["name"] for i in refset.select(images, ["group:items", "group:layers"])]
        self.assertIn("item_red_scarf", names)
        self.assertIn("layer_1_jacket", names)
        layer = next(i for i in images if i["name"] == "layer_1_jacket")
        self.assertEqual(layer["layers"], ["shirt", "jacket"])
        with self.assertRaises(ValueError):
            refset.select(images, ["nothing_here"])
        core = refset.select(images)
        self.assertTrue(all("core" in i["tags"] for i in core))

    def test_prompts_carry_view_pose_outfit_and_style_facts(self):
        style = refset.load_style("anime_realistic")
        by = {i["name"]: i for i in self.spec["images"]}
        roles = ["the character reference", "a pose skeleton"]
        side = refset.prompt(by["body_side"], self.spec, style, roles=roles)
        self.assertIn("faces image-left", side)
        self.assertIn("A-pose", side)
        self.assertIn(style["facts"][:20], side)
        self.assertIn("image 2", side)
        base = refset.prompt(by["base_front"], self.spec, style, roles=roles)
        self.assertIn("full-body suit", base)
        self.assertNotIn("nude", base.lower())
        blink = refset.prompt(by["expr_blinkLeft"], self.spec, style, roles=roles)
        self.assertIn("left eye closed", blink)

    def test_styles_are_data(self):
        for path in refset.STYLE_DIR.glob("*.json"):
            style = refset.load_style(path)
            self.assertIn(style["engine"], ("qwenedit", "klein"))
            self.assertTrue(style["checks"])
            if "convert" in style:
                self.assertIn("colours", style["convert"])
                self.assertNotIn("replace flat colours", style["convert"])
        with self.assertRaises(ValueError):
            refset.load_style({"schema": refset.STYLE_SCHEMA, "name": "x", "engine": "anime", "facts": "y"})
        with self.assertRaises(ValueError):
            refset.load_style({"schema": refset.STYLE_SCHEMA, "name": "x", "engine": "qwenedit", "facts": "y",
                               "code": "branch"})

    def test_view_lora_trigger_matches_the_handedness_note(self):
        style = refset.load_style("anime_realistic")
        by = {i["name"]: i for i in self.spec["images"]}
        self.assertEqual(refset.view_lora_prompt(style, by["body_side"]), "<sks> right side view eye-level shot wide shot")
        job = refset.job(by["body_side"], self.spec, style, refs=[("a.png", "the character reference")], seed=1,
                         use_view_lora=True)
        self.assertIs(job["_in_place"], False)
        sheet = refset.sheet_job(self.spec, style, ref="a.png", seed=1)
        self.assertIs(sheet["_in_place"], False)
        self.assertEqual(job["loras"][-1]["file"], style["view_lora"]["file"])
        self.assertTrue(job["prompt"].startswith("<sks>"))

    def test_full_body_placement_plants_ground_and_keeps_rom_scale(self):
        canvas = np.full((1216, 832, 4), 200, np.uint8)
        canvas[..., 3] = 255
        canvas[100:700, 300:500, :3] = 30   # a figure floating high and small
        out, raw, final, used = refset.place_full_body(canvas, (832, 1216), self.spec)
        self.assertAlmostEqual(final["ground_y"], round(1216 * 0.95), delta=2)
        self.assertAlmostEqual(final["height_px"], round(1216 * 0.86), delta=3)
        half = np.full((1216, 832, 4), 200, np.uint8)
        half[..., 3] = 255
        half[400:700, 300:500, :3] = 30
        out2, _, final2, _ = refset.place_full_body(half, (832, 1216), self.spec, scale=used)
        self.assertAlmostEqual(final2["height_px"], 300 * used, delta=4)

    def test_placement_leaves_no_backdrop_box_and_cutouts_land_on_the_flat_colour(self):
        img = np.full((1216, 832, 4), 200, np.uint8)
        img[..., 3] = 255
        img[80:1150, 100:730, :3] = 204   # the edit's own, slightly lighter backdrop
        img[300:900, 350:480, :3] = 30
        out, *_ = refset.place_full_body(img, (832, 1216), self.spec)
        fg = np.abs(out[..., :3].astype(int) - 30).max(-1) < 40
        self.assertEqual(set(map(tuple, out[~fg][:, :3].reshape(-1, 3).tolist())), {(200, 200, 200)})
        from PIL import Image
        cut = np.zeros((64, 64, 4), np.uint8)
        cut[16:48, 16:48] = (30, 30, 30, 255)
        flat, alpha = refset.on_background(Image.fromarray(cut, "RGBA"), (200, 200, 200))
        arr = np.asarray(flat)
        self.assertEqual(tuple(arr[2, 2]), (200, 200, 200, 255))
        self.assertEqual(tuple(arr[30, 30]), (30, 30, 30, 255))
        self.assertEqual(np.asarray(alpha)[30, 30], 255)
        self.assertIsNone(refset.on_background(Image.fromarray(arr, "RGBA"), (200, 200, 200))[1])

    def test_arms_edit_masks_both_arm_positions_and_keeps_the_input_legs(self):
        image = next(i for i in refset.expand(self.spec) if i["name"] == "body_front")
        _, rec = refset.control(image, self.spec, None)
        target = dict(zip(refset.BODY18, rec["body"]))
        det = {"body": {"l_shoulder": (470, 330), "l_elbow": (480, 470), "r_shoulder": (362, 330),
                        "r_elbow": (352, 470), "l_ankle": (430, 1130), "r_ankle": (402, 1130)}}
        mask, req, _ = refset.arms_edit_plan(det, rec, (832, 1216), 1046)
        x, y = map(int, target["l_wrist"][:2])
        self.assertTrue(mask[y, x])                       # target hand
        self.assertTrue(mask[470, 480] and mask[560, 487])   # current elbow and extended forearm
        self.assertFalse(mask[1000, 416])                 # the skirt and legs stay
        got = dict(zip(refset.BODY18, req["body"]))
        self.assertEqual(got["l_ankle"], [430.0, 1130.0])     # legs from the input
        self.assertEqual(got["l_wrist"], list(target["l_wrist"]))   # arms from the rig

    def test_sheet_split_needs_exactly_the_expected_figures(self):
        sheet = np.full((300, 600, 4), 220, np.uint8)
        sheet[..., 3] = 255
        for x in (50, 250, 450):
            sheet[40:280, x:x + 80, :3] = 40
        figs = refset.split_figures(sheet, expected=3)
        self.assertEqual(len(figs), 3)
        self.assertEqual(refset.split_figures(sheet, expected=4), [])
        sheet[40:280, 130:250, :3] = 40   # two figures merged into one blob
        self.assertEqual(refset.split_figures(sheet, expected=3), [])
        style = refset.load_style("anime_realistic")
        job = refset.sheet_job(self.spec, style, ref="front.png", seed=3)
        self.assertEqual(job["loras"][-1]["file"], style["sheet_lora"]["file"])
        self.assertEqual(job["size"], style["sheet_lora"]["size"])

    def test_palette_finds_the_dominant_colours(self):
        img = np.full((200, 200, 4), 230, np.uint8)
        img[..., 3] = 255
        img[20:180, 20:100, :3] = (200, 30, 30)
        img[20:180, 100:180, :3] = (30, 30, 200)
        rows = refset.palette(img, k=2)
        hexes = {r["hex"] for r in rows}
        self.assertEqual(hexes, {"#c81e1e", "#1e1ec8"})


class MeasureTests(unittest.TestCase):
    def setUp(self):
        import measure
        self.m = measure

    def test_body_error_is_zero_on_the_request_and_large_on_another_pose(self):
        rec = refrig.project(refrig.solve("apose"), 0)
        names = list(refrig.BODY18)
        req = dict(zip(names, rec["body"]))
        joints = {"l_wrist", "r_wrist", "l_knee", "r_knee", "l_shoulder", "r_shoulder"}
        good = self.m.body_error(req, req, joints, 1000, allow_swap=False)
        self.assertEqual(good["error"], 0.0)
        other = dict(zip(names, refrig.project(refrig.solve("arms_up"), 0)["body"]))
        bad = self.m.body_error(other, req, joints, 1000, allow_swap=False)
        self.assertGreater(bad["error"], 0.1)
        self.assertLess(bad["pck"], 1.0)

    def test_back_view_swap_is_reported(self):
        rec = refrig.project(refrig.solve("reach"), 180)
        req = dict(zip(refrig.BODY18, rec["body"]))
        swapped = {self.m.swap(k): v for k, v in req.items()}
        joints = {"l_wrist", "r_wrist", "l_elbow", "r_elbow"}
        res = self.m.body_error(swapped, req, joints, 1000, allow_swap=True)
        self.assertTrue(res["swapped"])
        self.assertEqual(res["error"], 0.0)

    def test_hand_error_rejects_a_mirrored_or_wrong_hand(self):
        open_l = refrig.project_hand(refrig.hand_world("open", "l"), "l", 0)["l_hand"]
        moved = [[x * 0.5 + 100, y * 0.5 + 40] for x, y in open_l]
        self.assertLess(self.m.procrustes_error(moved, open_l)["error"], 1e-6)
        mirrored = [[1024 - x, y] for x, y in open_l]
        self.assertGreater(self.m.procrustes_error(mirrored, open_l)["error"], 0.05)
        fist = refrig.project_hand(refrig.hand_world("fist", "l"), "l", 0)["l_hand"]
        self.assertGreater(self.m.procrustes_error(fist, open_l)["error"], 0.15)

    def test_background_check_fails_on_a_pasted_backdrop_box(self):
        import gate
        from PIL import Image
        img = np.full((1216, 832, 4), 200, np.uint8)
        img[..., 3] = 255
        img[200:1100, 330:500, :3] = 40
        entry = {"camera": {"framing": "full_body", "size": [832, 1216]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.png"
            Image.fromarray(img, "RGBA").save(path)
            self.assertTrue(gate.image_basics(path, entry, json.loads(gate.ACCEPTANCE.read_text())["checks"])["background"]["ok"])
            img[150:1150, 200:630, :3] += np.linspace(6, 3, 1000).astype(np.uint8)[:, None, None]
            img[200:1100, 330:500, :3] = 40
            Image.fromarray(img, "RGBA").save(path)
            bad = gate.image_basics(path, entry, json.loads(gate.ACCEPTANCE.read_text())["checks"])["background"]
            self.assertFalse(bad["ok"])
            self.assertIn("backdrop", bad["why"])

    def test_element_conflicts_get_local_masked_fixes_unless_most_of_a_view_fails(self):
        import elements
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            folder = out / "inventory" / "pass-0"
            folder.mkdir(parents=True)

            def mask(vid, eid, box):
                m = np.zeros((120, 80), np.uint8)
                m[box[1]:box[3], box[0]:box[2]] = 255
                p = folder / f"{vid}_{eid}.png"
                Image.fromarray(m).save(p)
                return str(p)
            for n in ("body_front", "body_side", "body_back"):
                Image.fromarray(np.full((120, 80, 3), 200, np.uint8)).save(out / f"{n}.png")
            accepted = {n: {"file": f"{n}.png"} for n in ("body_front", "body_side", "body_back")}
            inv = [{"id": "bow", "type": "accessory", "side": "center", "conflicts": [
                        {"kind": "missing_mask", "view": "side", "note": "visible but no mask"}],
                    "views": {"front": {"visible": True, "mask": mask("front", "bow", (30, 60, 50, 70))},
                              "side": {"visible": True, "mask": None},
                              "back": {"visible": True, "mask": mask("back", "bow", (30, 60, 50, 70))}}}]
            inv += [{"id": f"e{k}", "type": "garment", "side": "center", "conflicts": [],
                     "views": {v: {"visible": True, "mask": mask(v, f"e{k}", (10, 10, 70, 110))}
                               for v in ("front", "side", "back")}} for k in range(3)]
            (folder / "gate.json").write_text(json.dumps({"ok": False, "inventory": inv,
                                                          "unexplained": ["bow:missing_mask:side visible but no mask"]}))
            res = {"folder": str(folder), "unexplained": ["bow:missing_mask:side visible but no mask"]}
            self.assertEqual(list(elements.offending_views(res)), ["body_side"])
            plan = elements.fix_plan(res, out, accepted, grow=2)
            self.assertEqual(plan["body_side"]["mode"], "local")
            fix = plan["body_side"]["fixes"][0]
            self.assertEqual(fix["element"], "bow")
            self.assertIn(fix["reference"], ("body_front", "body_back"))
            rows = (np.asarray(Image.open(fix["mask"])) > 127).any(1)
            self.assertTrue(rows[65] and not rows[20])   # the bow's rows carried over from a sound view
            for e in inv[1:]:
                e["conflicts"] = [{"kind": "colour", "view": "side", "note": "off"}]
            bad = ["bow:missing_mask:side x"] + [f"{e['id']}:colour:side off" for e in inv[1:]]
            (folder / "gate.json").write_text(json.dumps({"ok": False, "inventory": inv, "unexplained": bad}))
            plan = elements.fix_plan({"folder": str(folder), "unexplained": bad}, out, accepted, grow=2)
            self.assertEqual(plan["body_side"]["mode"], "regenerate")

    def test_failed_refcheck_is_recorded_as_advisory_not_unresolved(self):
        import build
        log = {"unresolved": {"element_refcheck": {"reasons": ["old"]}}}
        rc = {"ok": False, "report": "r.json", "hard_failures": [
            {"element": "skirt", "check": "hull", "view": "back", "value": 0.4, "limit": 0.2}]}
        rec = build.record_refcheck(log, rc)
        self.assertEqual(log["unresolved"], {})
        self.assertEqual(rec, {"ok": False, "advisory": True, "report": "r.json",
                               "failures": ["skirt:hull:back 0.4 > 0.2"]})
        self.assertEqual(build.record_refcheck(log, {"ok": False, "why": "no report"})["failures"], ["no report"])
        self.assertEqual(build.record_refcheck(log, {"ok": True, "report": "r.json"})["failures"], [])
        self.assertEqual(log["unresolved"], {})

    def test_refcheck_fix_pass_views_are_adopted_with_originals_archived(self):
        import build
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "masks").mkdir()
            orig = np.full((40, 30, 4), 200, np.uint8)
            orig[10:30, 10:20, :3] = (240, 240, 240)   # a pale part, like a white underskirt
            Image.fromarray(orig, "RGBA").save(out / "body_side.png")
            mask = np.zeros((40, 30), np.uint8)
            mask[10:30, 10:20] = 255
            Image.fromarray(mask).save(out / "masks/body_side.png")
            run = out / "run"
            (run / "refcheck/pass-1/views").mkdir(parents=True)
            fixed = np.zeros((40, 30, 4), np.uint8)
            fixed[10:30, 10:20] = (30, 60, 90, 255)   # refcheck recoloured the figure...
            fixed[25:30, 10:20, 3] = 0                # ...and its own foreground dropped the pale bottom
            Image.fromarray(fixed, "RGBA").save(run / "refcheck/pass-1/views/side.png")
            (run / "dircheck.json").write_text(json.dumps({"final": "refcheck/pass-1"}))
            log = {"accepted": {"body_side": {"file": "body_side.png", "mask": "masks/body_side.png"}}}
            self.assertEqual(build.adopt_refcheck_views(out, log, run / "dircheck.json", 0), ["body_side"])
            now = np.asarray(Image.open(out / "body_side.png"))
            self.assertEqual(tuple(now[0, 0]), (200, 200, 200, 255))
            self.assertEqual(tuple(now[15, 15]), (30, 60, 90, 255))   # the colour change is taken
            self.assertEqual(tuple(now[27, 15])[:3], (240, 240, 240))  # dropped by refcheck: ours stays
            self.assertTrue((out / "passes/refcheck-0/body_side.png").exists())
            self.assertTrue((out / "passes/refcheck-0/body_side.mask.png").exists())
            self.assertEqual(np.asarray(Image.open(out / "masks/body_side.png"))[27, 15], 255)
            (run / "dircheck.json").write_text(json.dumps({"final": "refcheck/pass-0"}))
            self.assertEqual(build.adopt_refcheck_views(out, log, run / "dircheck.json", 1), [])

    def test_palette_drift_is_small_for_the_same_colours_and_large_for_others(self):
        import gate
        ref = [{"hex": "#c81e1e", "share": 0.6}, {"hex": "#1e1ec8", "share": 0.4}]
        self.assertLess(gate.palette_drift(ref, [{"hex": "#c41f1f", "share": 0.5}, {"hex": "#2020c4", "share": 0.5}]), 1.5)
        self.assertGreater(gate.palette_drift(ref, [{"hex": "#1ec81e", "share": 1.0}]), 10)

    def test_arm_colour_ignores_shading_and_catches_a_sleeve(self):
        import gate
        from PIL import Image, ImageDraw

        def figure(colour, shade=1.0):
            im = Image.new("RGB", (400, 600), (200, 200, 200))
            d = ImageDraw.Draw(im)
            c = tuple(int(v * shade) for v in colour)
            d.line([(150, 100), (100, 250), (60, 380)], fill=c, width=24)
            d.line([(250, 100), (300, 250), (340, 380)], fill=c, width=24)
            return np.asarray(im)
        body = {"l_shoulder": (250, 100), "l_elbow": (300, 250), "l_wrist": (340, 380),
                "r_shoulder": (150, 100), "r_elbow": (100, 250), "r_wrist": (60, 380)}
        skin = (240, 200, 180)
        ref = figure(skin, 0.8)   # shaded arms in the reference
        c = json.loads(gate.ACCEPTANCE.read_text())["checks"]["arm_colour"]
        same, _ = gate.arm_colour_match(ref, body, 500, figure(skin), body, 500, c["tolerance"])
        sleeve, _ = gate.arm_colour_match(ref, body, 500, figure((190, 215, 240)), body, 500, c["tolerance"])
        self.assertGreaterEqual(same, c["min_share"])
        self.assertLess(sleeve, c["min_share"])
        crops = gate.hand_crops(Image.fromarray(ref), body, 500, size=64)
        self.assertEqual(sorted(crops), ["l", "r"])

    def test_straight_alpha_takes_the_backdrop_out_of_soft_edges(self):
        import elements
        from PIL import Image
        a = np.zeros((20, 20), np.uint8)
        a[5:15, 5:15] = 255
        a[5:15, 4] = 128
        fg, bg = np.array([200, 40, 40]), np.array([200, 200, 200])
        al = a[..., None] / 255.0
        comp = (fg * al + bg * (1 - al)).round().astype(np.uint8)
        out = np.asarray(elements.straight_alpha(Image.fromarray(comp), Image.fromarray(a)))
        self.assertLessEqual(np.abs(out[8, 4, :3].astype(int) - fg).max(), 2)
        self.assertEqual(out[8, 4, 3], 128)

    def test_trim_alpha_keeps_a_one_pixel_edge_and_clears_the_matte_tail(self):
        from PIL import Image
        a = np.zeros((20, 20), np.uint8)
        a[5:15, 5:15] = 255
        a[5:15, 4] = 100    # anti-aliased edge, next to the solid figure
        a[5:15, 2:4] = 12   # faint tail 2-3 px out
        a[0, 0] = 40        # isolated speck
        out = np.asarray(refset.trim_alpha(Image.fromarray(a)))
        self.assertEqual(out[8, 4], 100)
        self.assertEqual(out[8, 3], 0)
        self.assertEqual(out[8, 2], 0)
        self.assertEqual(out[0, 0], 0)
        self.assertTrue((out[5:15, 5:15] == 255).all())

    def test_back_views_against_a_front_check_leg_exposure_only(self):
        import gate
        g = gate.Gate.__new__(gate.Gate)
        g.crit = json.loads(gate.ACCEPTANCE.read_text())["checks"]
        lim = g.crit["occlusion"]["max_change"]
        conf = {"ref": 0.74, "lower": 0.74 - 2 * lim, "higher": 0.74 + 2 * lim}
        g.leg_confidence = lambda p: conf[p]
        self.assertFalse(g.occlusion_check("lower", "ref")["ok"])
        self.assertTrue(g.occlusion_check("lower", "ref", exposure_only=True)["ok"])
        self.assertFalse(g.occlusion_check("higher", "ref", exposure_only=True)["ok"])

    def test_feet_catch_a_raised_heel_bare_ankles_and_a_shoe_colour_change(self):
        import feet
        from PIL import Image, ImageDraw

        def view(d, heel=False, ankle=(245, 245, 245), shoe=(40, 70, 200)):
            im = Image.new("RGB", (200, 400), (200, 200, 200))
            m = Image.new("L", (200, 400), 0)
            for draw, fill_leg, fill_shoe in ((ImageDraw.Draw(im), ankle, shoe), (ImageDraw.Draw(m), 255, 255)):
                draw.rectangle([90, 20, 110, 360], fill=fill_leg)
                if heel:   # heel block and toe touch the ground, the arch between them does not
                    draw.rectangle([80, 360, 125, 375], fill=fill_shoe)
                    draw.rectangle([80, 375, 90, 390], fill=fill_shoe)
                    draw.rectangle([112, 375, 125, 390], fill=fill_shoe)
                else:
                    draw.rectangle([80, 360, 125, 390], fill=fill_shoe)
            name = d / f"v{len(list(d.glob('*.mask.png')))}"
            im.save(f"{name}.png")
            m.save(f"{name}.mask.png")
            return f"{name}.png", f"{name}.mask.png"

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ref = view(d)
            self.assertTrue(feet.measure(ref, view(d), side_on=True)["ok"])
            self.assertIn("heel_gap", feet.measure(ref, view(d, heel=True), side_on=True)["failing"])
            bare = feet.measure(ref, view(d, ankle=(225, 170, 150)), side_on=False)["failing"]
            self.assertIn("ankle_de", bare)
            self.assertIn("ankle_skin", bare)
            self.assertIn("shoe_dab", feet.measure(ref, view(d, shoe=(30, 40, 130)), side_on=False)["failing"])

    def test_feet_measure_each_foot_and_shoe_chroma_not_its_shading(self):
        import feet
        from PIL import Image, ImageDraw

        def view(d, shoe=(40, 70, 200), apart=False):
            im = Image.new("RGB", (240, 400), (200, 200, 200))
            m = Image.new("L", (240, 400), 0)
            for draw, fill_leg, fill_shoe in ((ImageDraw.Draw(im), (245, 245, 245), shoe), (ImageDraw.Draw(m), 255, 255)):
                draw.rectangle([60, 20, 180, 340], fill=fill_leg)            # a long skirt
                for x0 in ((40, 150) if apart else (95,)):                     # flat shoes, flat on the ground
                    draw.rectangle([x0, 340, x0 + 45, 390], fill=fill_shoe)
            name = d / f"v{len(list(d.glob('*.mask.png')))}"
            im.save(f"{name}.png")
            m.save(f"{name}.mask.png")
            return f"{name}.png", f"{name}.mask.png"

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ref = view(d)
            two = view(d, apart=True)
            rgb, fg = feet.load(*two)
            shoe, ground = feet.shoe_mask(rgb, fg, feet.shoe_colour(*feet.load(*ref)))
            self.assertGreater(feet.heel_gap(fg, shoe, ground), feet.LIMITS["heel_gap"])   # the old reading
            res = feet.measure(ref, two, side_on=True)                                       # two flat feet
            self.assertEqual(res["heel_gap"], 0.0)
            self.assertTrue(res["ok"])
            shaded = feet.measure(ref, view(d, shoe=(0, 44, 166)), side_on=False)            # same shoe, darker
            self.assertGreater(shaded["shoe_de"], 10)
            self.assertTrue(shaded["ok"])

    def test_neighbour_lean_places_a_back_three_quarter_between_its_neighbours(self):
        import turnangle

        def unit(v):
            v = np.asarray(v, float)
            return v / np.linalg.norm(v)
        back, side = unit([1, 0, 0.3]), unit([0, 1, 0.3])
        anchors = {180: (back, back), 90: (side, side), 270: (side, side)}
        mid = unit(back + side)
        self.assertTrue(turnangle.neighbour_lean((mid, mid), anchors, 135)["ok"])
        near_back = unit(0.9 * back + 0.1 * side)                  # the known-bad: a straight back at 135
        bad = turnangle.neighbour_lean((near_back, near_back), anchors, 135)
        self.assertFalse(bad["ok"])
        self.assertIn("straight back", bad["why"])
        near_side = unit(0.1 * back + 0.9 * side)
        self.assertFalse(turnangle.neighbour_lean((near_side, near_side), anchors, 225)["ok"])
        self.assertIsNone(turnangle.neighbour_lean((mid, mid), anchors, 180))
        self.assertIsNone(turnangle.neighbour_lean((mid, mid), {180: (back, back)}, 135))
        self.assertTrue(turnangle.neighbour_lean((near_back, near_back), anchors, 135, {"toward_back_max": 1.0})["ok"])
        crit = json.loads((Path(turnangle.__file__).resolve().parents[3] / "workflows/artpipe/refset/acceptance.json").read_text())
        self.assertEqual({k: crit["checks"]["turn_lean"][k] for k in turnangle.LEAN}, turnangle.LEAN)

    def test_hip_line_is_skipped_only_when_clothing_hides_the_hips(self):
        import gate
        import measure
        self.assertTrue(measure.hips_hidden({"l_hip": 0.45, "r_hip": 0.5})["hidden"])
        self.assertFalse(measure.hips_hidden({"l_hip": 0.8, "r_hip": 0.85})["hidden"])
        self.assertIsNone(measure.hips_hidden({}))
        h, w = 1000, 600
        body = {"l_hip": (320, 480), "r_hip": (280, 480), "l_shoulder": (340, 200), "r_shoulder": (260, 200),
                "l_ankle": (320, 930), "r_ankle": (280, 930)}
        front = measure.lines_of(body)
        moved = dict(body, l_hip=(320, 540), r_hip=(280, 540))     # hips 0.07 of the figure lower
        entry = {"camera": {"yaw": 135, "framing": "head", "size": [w, h]}, "consistency": "body",
                 "placement": {"ground_y": h * 0.95, "axis_x": w / 2}}
        cons = {"body": {"tolerance": {"eye_line": 0.02, "guide_lines": 0.03, "raw_height": 0.03,
                                       "ground_line": 0.01, "center_axis": 0.01}}}
        crit = json.loads(gate.ACCEPTANCE.read_text())["checks"]

        def cross(conf):
            det = {"body": moved, "faces": 0, "hips_hidden": measure.hips_hidden(conf)}
            return gate.pose_checks(entry, det, crit, front, None, cons)["cross_view"]

        seen = cross({"l_hip": 0.9, "r_hip": 0.9})
        self.assertFalse(seen["ok"])                    # the known-bad hip error is still caught
        self.assertIn("hip", seen["why"])
        hidden = cross({"l_hip": 0.45, "r_hip": 0.5})
        self.assertTrue(hidden["ok"])
        self.assertNotIn("hip", hidden["value"]["lines"])

    def test_front_on_back_is_recorded_but_not_gating_when_the_criteria_say_so(self):
        import gate
        g = gate.Gate.__new__(gate.Gate)
        g.crit = json.loads(gate.ACCEPTANCE.read_text())["checks"]
        g.ask = lambda path, qs: [0.99 for _ in qs]
        inv = [{"name": "a bow", "front_only": True, "back_questions": [{"q": "Is there a bow?", "max": 0.5}]}]
        g.crit["front_on_back"]["gating"] = True
        self.assertFalse(g.front_on_back("x.png", inv)["ok"])
        g.crit["front_on_back"]["gating"] = False
        res = g.front_on_back("x.png", inv)
        self.assertTrue(res["ok"])
        self.assertTrue(res["advisory"] and res["would_fail"])

    def test_turn_angle_fails_a_back_view_drawn_inside_a_three_quarter_outline(self):
        import turnangle
        from PIL import Image, ImageDraw
        skin, dress, hair = (235, 195, 175), (240, 242, 248), (60, 180, 180)

        def figure(back_symmetric):
            im = Image.new("RGB", (400, 800), (200, 200, 200))
            d = ImageDraw.Draw(im)
            d.ellipse([160, 40, 240, 140], fill=hair)                  # head from behind
            d.polygon([(110, 760), (290, 760), (240, 330), (160, 330)], fill=dress)
            if back_symmetric:   # bare back and both arms beside the torso: a back view
                d.rectangle([150, 160, 250, 250], fill=skin)
                d.rectangle([125, 170, 148, 330], fill=skin)
                d.rectangle([252, 170, 275, 330], fill=skin)
            else:                # turned: the back foreshortened to a wedge, the near arm only
                d.polygon([(165, 250), (230, 160), (230, 250)], fill=skin)
                d.polygon([(232, 165), (250, 170), (275, 330), (255, 330)], fill=skin)
            return np.asarray(im)

        sym, turned = figure(True), figure(False)
        self.assertTrue(turnangle.measure(sym, 180)["ok"])
        self.assertFalse(turnangle.measure(sym, 135)["ok"])       # the known-bad case
        self.assertTrue(turnangle.measure(turned, 135)["ok"])
        self.assertFalse(turnangle.measure(turned, 180)["ok"])
        self.assertTrue(turnangle.judge_face(135, 0.2)["face_ok"])
        self.assertFalse(turnangle.judge_face(135, 0.9)["face_ok"])   # a side view passed off as 135
        self.assertFalse(turnangle.judge_face(45, 0.2)["face_ok"])
        self.assertIsNone(turnangle.judge_face(100, 0.9)["face_ok"])

    def test_knee_line_is_skipped_only_when_clothing_hides_the_knees(self):
        import gate
        import measure
        h, w = 1000, 600
        gown = np.zeros((h, w), bool)
        gown[100:950, 250:350] = True
        gown[450:950, 80:520] = True          # a floor-length skirt around the knee row
        legs = np.zeros((h, w), bool)
        legs[100:500, 230:370] = True
        legs[500:950, 255:345] = True         # bare legs below a short skirt
        body = {"l_hip": (320, 480), "r_hip": (280, 480), "l_knee": (320, 700), "r_knee": (280, 700),
                "l_ankle": (320, 930), "r_ankle": (280, 930), "l_shoulder": (340, 200), "r_shoulder": (260, 200)}
        seen = {"l_knee": 0.9, "r_knee": 0.88}
        guessed = {"l_knee": 0.5, "r_knee": 0.52}
        self.assertTrue(measure.knees_hidden(body, seen, gown)["hidden"])      # wide garment at the knees
        self.assertTrue(measure.knees_hidden(body, guessed, legs)["hidden"])   # low confidence
        self.assertFalse(measure.knees_hidden(body, seen, legs)["hidden"])
        front = measure.lines_of(body)
        moved = dict(body, l_knee=(320, 760), r_knee=(280, 760))   # knees 0.07 of the figure lower
        entry = {"camera": {"yaw": 45, "framing": "head", "size": [w, h]}, "consistency": "body",
                 "placement": {"ground_y": h * 0.95, "axis_x": w / 2}}
        cons = {"body": {"tolerance": {"eye_line": 0.02, "guide_lines": 0.03, "raw_height": 0.03,
                                       "ground_line": 0.01, "center_axis": 0.01}}}
        crit = json.loads(gate.ACCEPTANCE.read_text())["checks"]

        def cross(knees_hidden):
            det = {"body": moved, "faces": 1, "knees_hidden": knees_hidden}
            return gate.pose_checks(entry, det, crit, front, None, cons)["cross_view"]

        visible = cross(measure.knees_hidden(moved, seen, legs))
        self.assertFalse(visible["ok"])                    # the known-bad knee error is still caught
        self.assertIn("knee", visible["why"])
        hidden = cross(measure.knees_hidden(moved, seen, gown))
        self.assertTrue(hidden["ok"])
        self.assertNotIn("knee", hidden["value"]["lines"])

    def test_facing_fails_on_a_mirrored_side_view(self):
        entry = {"camera": {"yaw": 90, "framing": "full_body"}}
        left = {"body": {"nose": (300, 100), "l_ear": (360, 95)}}
        self.assertTrue(self.m.facing(entry, left)["ok"])
        right = {"body": {"nose": (420, 100), "l_ear": (360, 95)}}
        self.assertFalse(self.m.facing(entry, right)["ok"])
        self.assertFalse(self.m.facing(entry, {"body": {}})["ok"])


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.picture = self.root / "in.png"
        Image.new("RGB", (8, 8), "grey").save(self.picture)

    @contextmanager
    def reader(self, *, metered=False, terms=True, **change):
        """A describe endpoint with recorded facts; nothing is sent."""
        import art_config
        import paths
        import vlm_client

        host = urlsplit(change.get("url", "http://one.test/v1")).hostname
        facts = {"name": "sight", "type": "openai", "url": "http://one.test/v1", "model": "seer", **change}
        if metered != "unknown":
            facts.update(metered=metered, metered_by="user", metered_at="today", metered_host=host)
        if terms:
            facts["terms"] = {"accepted_by": "user", "host": host}
        with (patch.object(paths, "runtime_home", self.root), patch.object(art_config, "resolve", return_value=facts),
              patch.object(vlm_client, "ask", return_value=" an old\n robot ") as ask):
            yield ask

    def test_the_description_is_read_once_for_a_picture_and_endpoint(self):
        with self.reader() as ask:
            for _ in range(2):
                self.assertEqual(refset.read_description(self.picture), {"text": "an old robot", "by": "seer"})
            ask.assert_called_once_with(refset.DESCRIBE, [self.picture], timeout=refset.READ_SECONDS)
            Image.new("RGB", (8, 8), "red").save(self.picture)
            refset.read_description(self.picture)
            self.assertEqual(ask.call_count, 2)
            folder = self.root / "data/artpipe/cache/refset-description"
            for broken in ('{"text": "an o', "[]", "{}"):
                for kept in folder.iterdir():
                    kept.write_text(broken, encoding="utf-8")
                self.assertEqual(refset.read_description(self.picture)["text"], "an old robot")
            self.assertEqual(ask.call_count, 5)
            self.assertEqual(refset.read_description(self.picture)["by"], "seer")
            self.assertEqual(ask.call_count, 5)
            self.assertEqual({kept.suffix for kept in folder.iterdir()}, {".json"})
        for url, calls in (("http://two.test/v1", 1), ("http://user:secret@two.test/v1?key=secret", 0), ("http://two.test:81/v1", 1)):
            with self.reader(url=url) as ask:
                refset.read_description(self.picture)
                self.assertEqual(ask.call_count, calls, url)

    def test_a_reader_that_cannot_answer_does_not_stop_the_pictures(self):
        import art_config

        with patch.object(art_config, "resolve", side_effect=art_config.ConfigProblem("role_unset", "roles.describe", "none", "set it")):
            self.assertEqual(refset.read_description(self.picture), {})
        with self.reader(metered="unknown", terms=False) as ask:
            told = refset.read_description(self.picture)
            self.assertIn("terms_unrecorded", told["error"])
            self.assertIn("./art config --set endpoints.sight.", refset.unread_note(told))
            ask.assert_not_called()
        with self.reader() as ask:
            for failure in ({"side_effect": OSError("down")}, {"side_effect": None, "return_value": " "}):
                ask.configure_mock(**failure)
                self.assertIn("error", refset.read_description(self.picture))
            ask.return_value = "a fox"
            folder = self.root / "data/artpipe/cache/refset-description"
            shutil.rmtree(folder, ignore_errors=True)
            folder.parent.mkdir(parents=True, exist_ok=True)
            folder.write_text("in the way")
            self.assertEqual(refset.read_description(self.picture)["text"], "a fox")

    def test_plan_sends_the_picture_only_to_an_endpoint_recorded_as_free(self):
        for metered in (True, "unknown"):
            with self.reader(metered=metered) as ask:
                told = refset.read_description(self.picture, plan=True)
                self.assertEqual(told["later"], "sight (seer)")
                self.assertEqual("./art config --set endpoints.sight.metered=false" in told["why"], metered == "unknown")
                self.assertIsNone(refset.unread_note(told))
                ask.assert_not_called()
        with self.reader(metered=True) as ask:
            refset.read_description(self.picture)
            self.assertEqual(refset.read_description(self.picture, plan=True)["text"], "an old robot")   # nothing is sent for it
            ask.assert_called_once()

    def test_the_picture_goes_only_to_the_endpoint_that_was_checked(self):
        import art_config
        import vlm_client

        limits = {"max_tokens": 64, "temperature": 0, "timeout": 1, "retry_temperature": None, "thinking_control": "none"}
        reply = {"ok": True, "text": "a fox", "outcome": "answered"}
        with (self.reader(**limits) as ask, patch.object(vlm_client, "image_profile", return_value=(None, None)),
              patch.object(vlm_client, "complete", return_value=reply) as send):
            free = art_config.resolve("describe")
            paid = free | {"url": "http://paid.test/v1", "metered": True, "metered_host": "paid.test",
                           "terms": {"accepted_by": "user", "host": "paid.test"}}
            ask.side_effect = lambda *a, **k: self.asked(vlm_client, *a, **k)
            with patch.object(art_config, "resolve", side_effect=[free, paid]):      # the role changes after the check
                self.assertEqual(refset.read_description(self.picture, plan=True)["text"], "a fox")
            self.assertEqual(send.call_args.args[0], free["url"])
            with patch.object(art_config, "resolve", return_value=paid):      # the pin ends with the request
                self.assertEqual(vlm_client.endpoint("describe")[0], paid["url"])

    def test_a_slow_answer_costs_a_plan_few_seconds_and_the_run_reads_it(self):
        import time
        from capabilities.refset import plan
        import paths
        import vlm_client

        limits = {"max_tokens": 64, "temperature": 0, "timeout": 300, "retry_temperature": None, "thinking_control": "none"}
        for name, colour in (("a", "blue"), ("b", "red")):
            Image.new("RGB", (8, 8), colour).save(self.root / f"{name}.png")
        given = []

        def late(request, deadline):
            given.append(deadline - time.monotonic())
            # Leave plenty of plan time after a reported stall. The next image
            # should still not retry an endpoint that failed to reply.
            raise TimeoutError

        step = {"id": "hero", "kind": "refset"}
        with (patch.object(paths.Store, "local", side_effect=self.root.joinpath), patch.object(refset, "PLAN_SECONDS", 2),
              self.reader(**limits) as ask, patch.object(vlm_client, "image_profile", return_value=(None, None)),
              patch.object(vlm_client, "default_max_slots", return_value=1),
              patch.object(vlm_client, "lock_dir", return_value=self.root / "locks"),
              patch.object(vlm_client, "default_max_slots", return_value=1),
              patch.object(vlm_client, "_read_until", side_effect=late)):
            ask.side_effect = lambda *a, **k: self.asked(vlm_client, *a, **k)
            told, started = {}, time.monotonic()
            for name in ("a.png", "b.png"):
                notes, words = plan.plan_facts(step | {"input": name}, told)
                self.assertEqual(notes, [])
                self.assertIn("did not answer within", words["from"])
            self.assertLess(time.monotonic() - started, 1)
            self.assertEqual(len(given), 1)
            with vlm_client.slot(max_slots=1):      # another program holds the only slot
                started = time.monotonic()
                self.assertIn("later", refset.read_description(self.root / "a.png", plan=True, wait=.2))
                self.assertLess(time.monotonic() - started, 1)
            self.assertEqual(len(given), 1)
            self.assertIn("error", refset.read_description(self.root / "a.png"))      # the run waits longer and then says so
            self.assertGreater(given[-1], refset.READ_SECONDS - 5)

    @staticmethod
    def asked(client, *args, **options):
        result = client.ask_result(*args, cache=False, **options)
        if not result["ok"]:
            raise client.RequestFailed(result)
        return result["text"]

    def test_plan_shows_the_words_or_says_what_is_missing(self):
        from capabilities.refset import plan
        import paths
        import vlm_client

        step = {"id": "hero", "kind": "refset", "input": "in.png"}
        other = step | {"id": "other", "input": "other.png"}
        Image.new("RGB", (8, 8), "blue").save(self.root / "other.png")
        with patch.object(paths.Store, "local", side_effect=self.root.joinpath):
            with self.reader() as ask:
                ask.side_effect = [OSError("no reply"), "a fox"]
                told = {}
                for _ in range(2):      # one plan never shows words and a failed reading of the same picture
                    notes, words = plan.plan_facts(step, told)
                    self.assertIn("no reply", notes[0])
                    self.assertIsNone(words)
                ask.assert_called_once()
                self.assertEqual(plan.plan_facts(step, {})[1]["Character"], "a fox")
                ask.reset_mock(side_effect=True)
                ask.side_effect = vlm_client.RequestFailed({"error": "refused", "outcome": "request_failed"})
                Image.new("RGB", (8, 8), "green").save(self.picture)
                told = {}
                self.assertTrue(all("refused" in plan.plan_facts(row, told)[0][0] for row in (step, other)))
                ask.assert_called_once()
                ask.reset_mock()
                for change in ({"description": "a fox"}, {"brief": "b.json"}, {"input": "none.png"}):
                    self.assertEqual(plan.plan_facts(step | change, {}), ([], None))
                notes, words = plan.plan_facts(step | {"input": "@take"}, {})
                self.assertEqual(notes, [])
                self.assertIn("goes to sight (seer) during the run", words["from"])
                ask.assert_not_called()
            with self.reader(metered=True) as ask:
                notes, words = plan.plan_facts(other, {})
                self.assertEqual(notes, [])
                self.assertIn("goes to sight (seer) during the run", words["from"])
                ask.assert_not_called()
            with self.reader(metered="unknown", terms=False):
                for row in (step, step | {"input": "@take"}):
                    self.assertIn("terms_unrecorded", plan.plan_facts(row, {})[0][0])

    def test_cheek_colour_is_read_between_nose_and_ear(self):
        picture = Image.new("RGB", (200, 200), (90, 120, 200))
        picture.paste((92, 58, 44), (60, 60, 140, 140))
        front = {"body": {"nose": (100, 100), "l_eye": (112, 90), "r_eye": (88, 90), "l_ear": (136, 95), "r_ear": (64, 95)}}
        dark = refset.cheek_colour(picture, front)
        self.assertAlmostEqual(dark[0], 28, delta=2)
        profile = {"body": {"nose": (64, 100), "l_eye": (74, 90), "l_ear": (120, 95)}}
        self.assertEqual(refset.cheek_colour(picture, profile), dark)
        self.assertIsNone(refset.cheek_colour(picture, {"body": {"l_ear": (120, 95)}}))

    def test_a_face_that_changed_its_skin_is_named(self):
        from capabilities.refset import run

        (self.root / "refset.json").write_text(json.dumps({"cheek_colour": {
            "input": [33, 19, 17], "body_side": [83, 11, 15], "body_front": [38, 18, 16], "head_side": [20, 18, 16]},
            "description_from": {"text": "a pale woman", "by": "seer"}}))
        notes = run.warnings({}, self.root)
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], "^body_side: .*much lighter.*83 instead of 33.*seer had read \"a pale woman\"")
        for doc, words in (({"description_from": {}}, "no describe role"), ({"description_from": {"error": "down"}}, "down"),
                           ({"description_from": {"by": "caller"}}, None), ({}, None)):
            (self.root / "refset.json").write_text(json.dumps(doc))
            notes = run.warnings({}, self.root)
            self.assertEqual([words in note for note in notes], [True] if words else [])


class RefsetRuntimeTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "output"
        self.dest.mkdir()
        self.source = self.root / "reference.png"
        self.size = (32, 40)
        self.fig = Image.new("RGBA", self.size, (0, 0, 0, 0))
        self.fig.paste((173, 51, 214, 255), (8, 5, 24, 35))
        self.fig.save(self.source)
        self.guide = np.full((40, 32, 3), [122, 32, 24], dtype=np.uint8)
        self.keypoints = {"body": [[16, 5]], "l_hand": [[8, 21]], "r_hand": [[24, 21]], "discard": [0]}
        self.spec = refset.load_spec()
        self.spec["defaults"].update(background_rgb=[220, 230, 240], figure_scale=.78, ground_ratio=.9)
        self.style = {"engine": "klein", "proportions": {"heads": 6.6}, "sheet_lora": "fixture"}
        self.step = {"input": self.source.name, "seed": 19, "seed_offset": 4, "proportions_from": "style",
                     "description": "fixture description"}
        self.record = dict(bbox=[8, 5, 24, 35], height_px=30, axis_x=13.2578, ground_y=34, touches_edge=False)

    def image(self, name, yaw=0, framing="full_body", group="body", **options):
        return dict(name=name, purpose=f"purpose of {name}", group=group, camera=dict(yaw=yaw, framing=framing, size=self.size),
                    **options)

    def run_views(self, selected, *, stage=None, **options):
        import refbrief_job

        def placement(raw, size, spec, *, scale=None):
            return np.asarray(self.fig), self.record.copy(), self.record.copy(), 1.1255557 if scale is None else scale

        def create(image, spec, style, **options):
            return dict(prompt="graph for " + image["name"], loras=[dict(file="fixture.safetensors", weight=.4)])

        def draw(job, work, resolve, render):
            self.assertTrue(work.is_dir())
            path = work / "fake.png"
            self.fig.save(path)
            return path

        resolve = self.root.joinpath
        with ExitStack() as stack:
            stack.enter_context(patch.object(runtime, "_context", return_value=(self.spec, self.style, selected)))
            stack.enter_context(patch.object(refbrief_job, "load", return_value=({}, self.root)))
            self.calls = SimpleNamespace(
                place=stack.enter_context(patch.object(refset, "place_full_body", side_effect=placement)),
                control=stack.enter_context(patch.object(refset, "control", side_effect=lambda image, *args:
                                                        (None, None) if image["camera"]["framing"] == "swatch"
                                                        else (self.guide, self.keypoints))),
                job=stack.enter_context(patch.object(refset, "job", side_effect=create)),
                draw=stack.enter_context(patch.object(runtime.visual, "visual", side_effect=draw)),
            )
            if stage is not None:
                stage(stack)
            target = runtime.run(self.step | options, self.dest, resolve, None)
        self.assertEqual(target, self.dest / "refset.json")
        self.assertFalse((self.dest / "_raw").exists())
        self.assertTrue(target.read_bytes().endswith(b"\n"))
        return json.loads(target.read_text(encoding="utf-8"))

    def test_the_back_view_gets_the_front_mirrored(self):
        half = Image.new("RGBA", self.size, (0, 0, 255, 255))
        half.paste((255, 0, 0, 255), (0, 0, self.size[0] // 2, self.size[1]))
        self.fig = half
        for engine, mirrored in (("klein", True), ("qwenedit", False)):
            self.style["engine"] = engine
            shutil.rmtree(self.dest)
            self.dest.mkdir()
            doc = self.run_views([self.image("body_front"), self.image("body_side", 90), self.image("body_back", 180)],
                                 proportions_from="style", sheet=False)
            source = {row["name"]: row["references"][0] for row in doc["images"]}
            self.assertEqual(Path(source["body_side"]["path"]).name, "body_front.png")
            self.assertEqual("mirrored" in source["body_back"]["role"], mirrored)
            if mirrored:
                with Image.open(source["body_back"]["path"]) as turned, Image.open(self.dest / "body_front.png") as front:
                    np.testing.assert_array_equal(np.asarray(turned), np.asarray(front)[:, ::-1])
        self.style["engine"] = "klein"
        for side in (None, "reference.png"):      # a direct edit takes the front as it is, and the record says so
            shutil.rmtree(self.dest)
            self.dest.mkdir()
            doc = self.run_views([self.image("body_front"), self.image("body_back", 180)], canon_body="reference.png",
                                 turn_method="direct_edit", canon_side=side, matte=False, sheet=False)
            used = Path(self.calls.draw.call_args.args[0]["input"]).name
            self.assertEqual((used, Path(doc["images"][-1]["references"][0]["path"]).name), ("body_front.png",) * 2)
            self.assertFalse((self.dest / "control/body_front_mirrored.png").exists())
        self.assertIn("same side of the picture", refset.prompt(
            {"camera": {"yaw": 180, "framing": "full_body"}, "name": "body_back"}, refset.load_spec(),
            refset.load_style("anime_realistic"), roles=["the character reference, mirrored"]))

    def test_selected_turn_engine_and_sampling_reach_render_and_weights(self):
        options = dict(engine="qwenedit", canon_side="reference.png", turn_method="direct_edit",
                       matte=False, steps=12, sampler="euler", scheduler="simple", cfg=1.0, sheet=False)
        selected = [self.image("body_front"), self.image("body_back", 180)]
        self.run_views(selected, **options)
        job = self.calls.draw.call_args.args[0]
        for key in ("engine", "steps", "sampler", "scheduler", "cfg"):
            self.assertEqual(job[key], options[key])
        from capabilities.refset import plan
        with patch.object(plan, "_context", return_value=(self.spec, self.style, selected)):
            self.assertIn("qwenedit", plan.drawn_with(self.step | options)[0])

    def test_words_are_read_only_when_the_caller_gives_none(self):
        told = {"text": "an old robot", "by": "seer"}
        with patch.object(refset, "read_description", return_value=told) as read:
            doc = self.run_views([self.image("body_front")], proportions_from="style", sheet=False, description=None)
            self.assertEqual((doc["description"], doc["description_from"]), ("an old robot", told))
            self.assertEqual(self.calls.job.call_args.kwargs["description"], "an old robot")
            read.reset_mock()
            doc = self.run_views([self.image("body_front")], proportions_from="style", sheet=False, description="a fox")
            self.assertEqual((doc["description"], doc["description_from"]), ("a fox", {"by": "caller"}))
            read.assert_not_called()

    def test_canonical_inputs_remain_unchanged_and_direct_turns_use_the_correct_angle_sources(self):
        canonical = Image.new("RGBA", self.size, (255, 255, 255, 255))
        canonical.paste((8, 28, 48, 255), (8, 5, 24, 35))
        canonical.save(self.root / "canon.png")
        head = Image.new("RGBA", self.size, (108, 28, 48, 255))
        head.save(self.root / "head.png")
        side = self.image("body_side", 90, visible=["hand", "nose"], subject="side body", vrm_preset="profiles")
        front = self.image("body_front", outfit="casual", consistency="main")
        back = self.image("body_back", 180)
        rear = self.image("body_rear_angled", 225)
        rear_left = self.image("body_rear_left", 135)
        right = self.image("body_right", 270)
        rom = self.image("movement", 135, group="rom")
        head_front = self.image("head_front", framing="head", group="expression")
        swatch = self.image("swatch", framing="swatch", group="material")
        import refpose
        detector = Mock(return_value={"body": {}})
        for name in ["body_side-0", "body_side-0-cut"]:
            (self.dest / "_raw" / name).mkdir(parents=True)
        with (
            patch.object(refset, "head_box", return_value=[6, 3, 16, 12]) as head_box,
            patch.object(refpose, "DWPose", return_value=detector),
            patch.object(refpose, "fit_image", return_value=({"heads": 5.8}, True)) as fit,
        ):
            doc = self.run_views([front, head_front, side, back, rear_left, rear, right, rom, swatch], canon_body="canon.png",
                                 canon_head="head.png", canon_side="accepted-side.png", turn_method="direct_edit",
                                 canon_scale=.85, input_side="reference-side.png", view_lora=True,
                                 candidates=2, proportions_from="input", proportions={"heads": 6.1})
        fit.assert_called_once_with(self.root / "canon.png", detector)
        self.assertEqual(doc["fitted"], {"canon_body": {"heads": 5.8}})
        self.assertEqual(doc["proportions"]["heads"], 6.1)
        head_box.assert_called_once_with(self.keypoints, self.size)
        rows = {row["name"]: row for row in doc["images"]}
        self.assertEqual(runtime.measure({}, self.dest / "refset.json"), {"images": 9})
        self.assertEqual(rows["body_front"]["outfit"], "casual")
        self.assertEqual(rows["body_front"]["consistency"], "main")
        self.assertEqual(rows["body_front"]["canonical_input"], "canon.png")
        self.assertEqual(rows["body_front"]["purpose"], "purpose of body_front")
        self.assertEqual(rows["body_front"]["prompt"], "(accepted canonical image supplied as input)")
        self.assertEqual(rows["body_front"]["background_rgb"], [220, 230, 240])
        self.assertEqual(rows["body_front"]["keypoints"], {k: v for k, v in self.keypoints.items() if k != "discard"})
        self.assertEqual(rows["body_front"]["placement"], dict(raw_height_px=30, scale=1.12556,
                                                              bbox=[8, 5, 24, 35], axis_x=13.26, ground_y=34, touches_edge=False))
        self.assertEqual(rows["head_front"]["references"][0], {"path": str(self.dest / "control/head_source.png"),
                                                               "role": "a close-up of the character's head"})
        with Image.open(self.dest / "body_front.png") as reopened, Image.open(self.dest / "head_front.png") as reopened_head:
            self.assertEqual(reopened.tobytes(), canonical.tobytes())
            self.assertEqual(reopened_head.tobytes(), head.tobytes())
        self.assertTrue((self.dest / "control" / "body_side.png").is_file())
        self.assertEqual(rows["body_side"]["references"][1]["path"], "reference-side.png")
        self.assertEqual((rows["body_side"]["subject"], rows["body_side"]["vrm_preset"]), ("side body", "profiles"))
        self.assertEqual([r["file"] for r in rows["body_side"]["candidates"]],
                         ["candidates/body_side/0.png", "candidates/body_side/1.png"])
        self.assertEqual([r["mask"] for r in rows["body_side"]["candidates"]],
                         ["masks/body_side.png", "candidates/body_side/1.mask.png"])
        calls = self.calls.draw.call_args_list
        edits = [call.args[0] for call in calls if call.args[0].get("kind") == "edit"]
        self.assertEqual([r["engine"] for r in edits], ["klein"] * 10)
        self.assertEqual([r.get("references") for r in edits],
                         [None, None] + [[str(self.root / "accepted-side.png")]]*6 + [None, None])
        self.assertEqual([edit["seed"] for edit in edits[:2]], [runtime._seed(23, "body_side"), runtime._seed(24, "body_side")])
        self.assertIn("exactly 90 degrees", edits[0]["prompt"])
        self.assertIn("turned 135 degrees", edits[4]["prompt"])
        self.assertIn("turned 225 degrees", edits[6]["prompt"])
        self.assertIn("exactly 90 degrees", edits[-1]["prompt"])
        self.assertEqual(rows["swatch"]["loras"], [{"file": "fixture.safetensors", "weight": .4}])
        self.assertEqual([(c.args[0]["name"], c.kwargs["use_view_lora"]) for c in self.calls.job.call_args_list],
                         [("movement", True), ("movement", True), ("swatch", False), ("swatch", False)])
        self.assertEqual({call.kwargs["scale"] for call in self.calls.place.call_args_list}, {None, .85})
        self.assertEqual(rows["swatch"]["expression"], None)
        self.assertIsNone(rows["swatch"]["control"])
        self.assertTrue((self.dest / "sheet.png").is_file())
        self.assertTrue((self.dest / "palette.png").is_file())
        self.assertEqual(doc["sheet"], "sheet.png")
        self.assertTrue(any(row["hex"] == "#081c30" for row in doc["palette"]))

    def test_kept_input_matte_preserves_its_detected_joints_and_removes_arms_from_view_checks(self):
        import refpose

        detector = Mock(return_value={"body": {"pose": 17}})
        front = self.image("body_front", visible=["hair", "left hand", "right hand"])
        standout = dict(body=[[17, 9]], foot=[[14, 32]], l_hand=[[3, 29]], guides={"ground": 34})
        with (
            patch.object(refpose, "DWPose", return_value=detector),
            patch.object(refset, "input_record", return_value=standout) as record,
        ):
            doc = self.run_views([front], front_method="keep", candidates=2, matte=True, sheet=False)
        rgb = detector.call_args.args[0]
        self.assertEqual((rgb.shape, rgb.dtype), ((40, 32, 3), np.dtype("uint8")))
        self.assertEqual(detector.call_args.kwargs["fallback_box"], [8, 5, 24, 35])
        record.assert_called_once_with({"body": {"pose": 17}}, self.keypoints)
        row = doc["images"][0]
        self.assertEqual((row["method"], row["seed"], row["keypoints"]), ("keep", None, standout))
        self.assertEqual((row["visible"], row["arms_at_sides"], row["canonical_input"]), (["hair"], True, "reference.png"))
        self.assertEqual(self.calls.draw.call_args.args[0], {"kind": "cutout", "engine": "birefnet", "input": str(self.source)})
        self.assertNotIn("candidates", row)
        self.assertNotIn("palette", doc)

    def test_arms_edit_writes_control_masks_and_runs_optional_hand_refinement_before_matte(self):
        import refpose
        import repaint

        edited = self.root / "arm-edit.png"
        self.fig.save(edited)
        old_only = np.zeros((40, 32), dtype=bool)
        mask = old_only.copy()
        mask[9, 4] = True
        pose = dict(body=[[9, 4]], arm_colour=(173, 51, 214))
        detector = Mock(return_value={"body": {}})
        with (
            patch.object(refpose, "DWPose", return_value=detector),
            patch.object(refset, "arms_edit_plan", return_value=(mask, pose, old_only)) as plan,
            patch.object(refset, "leftover_arms", return_value=.2356),
            patch.object(repaint, "run_arms_repaint", return_value=edited) as repaint_arms,
            patch.object(runtime, "_hand_pass", return_value=edited) as hands,
        ):
            doc = self.run_views([self.image("body_front")], front_method="arms_edit", hand_engine="qwenedit", sheet=False, brief="brief.json")
        self.assertEqual(plan.call_args.args[1:4], (self.keypoints, self.size, 30))
        args = repaint_arms.call_args.args
        self.assertEqual(args[0]["skeleton"], str(self.dest / "control/body_front.png"))
        self.assertEqual(args[0]["input"], str(self.dest / "control/arms_input.png"))
        self.assertEqual(args[0]["height"], 30)
        self.assertEqual(args[3], runtime.ARMS_PROMPT + " The character: fixture description")
        self.assertEqual(hands.call_args.args[1:3], ({"body": [[9, 4]]}, 30))
        self.assertEqual(hands.call_args.args[-2:], ("qwenedit", None))
        self.assertEqual(doc["images"][0]["arms_leftover"], .236)
        self.assertEqual(doc["images"][0]["method"], "arms_edit")
        with Image.open(self.dest / "control" / "arms_mask.png") as opened:
            self.assertEqual((opened.mode, opened.getbbox(), opened.getpixel((4, 9))), ("L", (4, 9, 5, 10), 255))
        with Image.open(self.dest / "control" / "arms_input.png") as opened:
            self.assertEqual((opened.mode, opened.size, opened.getpixel((8, 7))), ("RGB", self.size, (173, 51, 214)))
        self.assertEqual(self.calls.draw.call_args.args[0], {"kind": "cutout", "engine": "birefnet", "input": str(edited)})

    def test_turnaround_slots_use_detected_side_and_fill_missing_candidates_normally(self):
        front, side, back = self.image("body_front"), self.image("body_side", 90), self.image("body_back", 180)
        rgba = np.asarray(self.fig)
        detector = Mock(side_effect=[{"body": {"nose": [4], "l_ear": [9], "r_ear": [11]}}, {"body": {"r_ear": [9]}}])
        import refpose
        def sheet_preview(stack):
            normal_draw = self.calls.draw.side_effect
            def draw(job, work, resolve, render):
                if "sheet fixture" in job["prompt"]:
                    path = work / "sheet.png"
                    self.fig.convert("RGB").save(path)
                    return path
                return normal_draw(job, work, resolve, render)
            self.calls.draw.side_effect = draw

        with (
            patch.object(refpose, "DWPose", return_value=detector),
            patch.object(refset, "split_figures", return_value=[rgba, rgba, rgba]) as split,
            patch.object(refset, "sheet_job", side_effect=lambda spec, style, **kw: {"prompt": "sheet fixture", **kw}) as make,
        ):
            doc = self.run_views([front, side, back], turnaround_sheet=True, candidates=2, sheet=False, stage=sheet_preview)
        self.assertEqual(split.call_count, 2)
        self.assertEqual(split.call_args.kwargs, {"expected": 3})
        self.assertEqual(detector.call_args.kwargs, {"fallback_box": [0, 0, 32, 40]})
        self.assertEqual([call.kwargs["ref"] for call in make.call_args_list], [str(self.dest / "body_front.png")]*2)
        self.assertEqual([call.kwargs["seed"] for call in make.call_args_list],
                         [runtime._seed(23, "turnaround_sheet"), runtime._seed(24, "turnaround_sheet")])
        rows = {row["name"]: row for row in doc["images"]}
        self.assertEqual([c.get("sheet") for c in rows["body_side"]["candidates"]], ["sheets/0.png", None])
        self.assertEqual([c.get("sheet") for c in rows["body_back"]["candidates"]], ["sheets/0.png", "sheets/1.png"])
        self.assertEqual(rows["body_back"]["method"], "turnaround_sheet")
        with Image.open(self.dest / "sheets/0.png") as image:
            self.assertEqual((image.mode, image.size), ("RGBA", self.size))

    def test_generated_head_uses_conversion_and_rom_reads_the_canonical_scale(self):
        self.step.pop("seed_offset")
        front = self.image("body_front")
        head = self.image("head_front", framing="head", group="expression")
        rom = self.image("rom_pose", framing="full_body", group="rom")
        with patch.object(refset, "head_box", return_value=[6, 3, 16, 12]):
            doc = self.run_views([front, head, rom], canon_body=self.source.name, canon_scale=.625, sheet=False)
        self.assertEqual([(call.args[0]["name"], call.kwargs["convert"]) for call in self.calls.job.call_args_list],
                         [("head_front", True), ("rom_pose", False)])
        self.assertEqual(self.calls.place.call_args.kwargs["scale"], .625)
        self.assertEqual(doc["images"][1]["seed"], runtime._seed(19, "head_front"))
        self.assertEqual(doc["images"][2]["placement"]["scale"], .625)

    def test_brief_sources_reorder_the_pose_input_and_keep_labelled_crops(self):
        import refbrief_job

        matched = {"path": str(self.source), "role": "pose"}
        secondary = {"path": str(self.root / "other.png"), "role": "art style"}
        brief = ({"roles": []}, self.root)
        with (
            patch.object(refbrief_job, "sources", return_value=[secondary, matched]),
            patch.object(refbrief_job, "image_roles", side_effect=lambda ims: [im["role"] for im in ims]) as roles,
            patch.object(refbrief_job, "crops", return_value={"face": "face.png", "expression": "expression.png"}),
        ):
            refs = runtime._brief_refs(self.step | {"brief_crops": ["face", "expression"]}, brief, self.root.joinpath)
            self.assertEqual(refs, [(matched["path"], "pose"), (secondary["path"], "art style"),
                                    ("face.png", "a close-up of the character's face, for the face only"),
                                    ("expression.png", "a close-up for the facial expression only; do not copy its drawing style, colours or hair")])
            roles.assert_called_once_with([matched, secondary])
            with self.assertRaisesRegex(ValueError, r"brief_crops: the brief has no missing crop \(has expression, face\)"):
                runtime._brief_refs(self.step | {"brief_crops": ["missing"]}, brief, self.root.joinpath)
        with patch.object(refbrief_job, "arm_facts", return_value={"arm_down": 22}):
            pose = runtime._brief_pose(self.image("body_front"), self.spec, brief)["pose"]
        self.assertEqual(pose["facts"]["arm_down"], 22)

    def test_brief_generation_and_text_only_use_exact_variants_and_source_lists(self):
        import refbrief_job
        front = self.image("body_front")
        for images, control in [(True, True), (False, True), (True, False)]:
            with (
                self.subTest(images=images, control=control),
                patch.object(refbrief_job, "front_prompt", return_value="fixture brief") as prompt,
                patch.object(runtime, "_brief_refs", return_value=[("a.png", "pose"), ("b.png", "art")]),
            ):
                doc = self.run_views([front], brief="brief.json", brief_images=images, control=control,
                                     front_settings={"steps": 6, "cfg": 1.75}, sheet=False)
            job = self.calls.draw.call_args.args[0]
            self.assertEqual((job["prompt"], job["engine"], job["seed"], job["size"]), ("fixture brief", "klein", runtime._seed(23, "body_front"), [32, 40]))
            self.assertEqual(doc["images"][0]["method"], "brief" if images else "brief_text")
            if images:
                self.assertEqual((job["kind"], job["input"], job["steps"], job["cfg"]), ("edit", "a.png", 6, 1.75))
                expected = ["b.png"] + ([str(self.dest / "control/body_front.png")] if control else [])
                self.assertEqual(job["references"], expected)
                self.assertEqual(doc["images"][0]["images"], ["a.png", *expected])
                self.assertEqual(prompt.call_args.kwargs["skeleton"], control)
            else:
                self.assertEqual(job["kind"], "character")
                self.assertNotIn("input", job)
                self.assertEqual(doc["images"][0]["images"], [])
                self.assertFalse(prompt.call_args.kwargs["skeleton"])
        with patch.object(refbrief_job, "front_prompt", return_value="brief"):
            with self.assertRaisesRegex(ValueError, "qwenedit takes at most three images"):
                runtime._brief_job(self.step, ({}, self.root), front, self.spec, {"engine": "qwenedit"},
                                   [("x", "pose")]*4, 10, self.size, "")
        self.assertEqual(runtime._seed(23, "body_front"), 19701)


class RigProjectionContractTests(unittest.TestCase):
    def setUp(self):
        self.props = {"heads": 6.25, "hip_height": .46, "knee_height": .24,
                      "shoulder_width": .25, "hip_width": .12, "foot": .14, "hand": .12}
        self.pose = {"arm_angle": 31, "l_arm_forward": 18, "r_arm_angle": 55,
                     "spine_forward": 10, "spine_twist": 17, "spine_side": -8,
                     "head_nod": 8, "head_turn": 24, "head_tilt": 13, "palms": "back",
                     "l_hand": "fist", "hands": "spread", "hip_forward": 12,
                     "r_hip_out": 7, "l_knee": 26}

    def test_unknown_pose_names_report_supported_examples(self):
        with self.assertRaisesRegex(ValueError, "unknown pose 'unknown'; use one of.*apose"):
            refrig.solve("unknown")

    def test_overrides_define_landmark_heights_and_reject_nonpositive_proportions(self):
        with self.assertRaisesRegex(ValueError, "proportion hand must be a positive number"):
            refrig.proportions({"hand": 0})
        props = refrig.proportions(self.props)
        landmarks = refrig.landmark_heights(props)
        expected = {
            "head_top": 1., "eye": .9196, "ear": .91, "nose": .886, "chin": .84004,
            "neck": .8044615385, "shoulder": .7899230769, "chest": .6978461538,
            "waist": .5692307692, "hip": .46, "crotch": .4212307692, "knee": .24, "ankle": .0387692308,
        }
        self.assertEqual(set(landmarks), set(expected))
        np.testing.assert_allclose([landmarks[k] for k in expected], list(expected.values()), atol=1e-9, rtol=0)
        guides = refrig.guide_heights(props, self.pose)
        np.testing.assert_allclose([guides[k] for k in ("eye", "shoulder", "knee", "ankle", "waist")],
                                   [.8894541731, .7757693229, .2331651252, .0380292533, .5696689761],
                                   atol=1e-9, rtol=0)

    def test_pose_rotations_keep_anatomical_signs_and_named_pose_actions(self):
        neutral = refrig.pose_rotations({})
        opened = refrig.pose_rotations({"hands": "open"})
        self.assertEqual(opened["l_index1"], (0., -5., 0.))
        for bone in ("l_index2", "l_index3", "l_thumb1", "l_thumb2", "l_thumb3"):
            self.assertEqual(opened[bone], (0., 0., 0.))
        self.assertEqual(refrig.POSES["reach"]["l_hand"], "relaxed")
        self.assertEqual(neutral["l_shoulder"], (0., 0., -45.))
        self.assertEqual(neutral["r_shoulder"], (0., 0., 45.))
        self.assertEqual(neutral["spine"], (0., 0., 0.))
        asymmetric = refrig.pose_rotations(self.pose)
        expected = {
            "spine": (5., 8.5, 4.), "chest": (5., 8.5, 4.), "head": (4., 12., -6.5),
            "l_shoulder": (90., -18., -31.), "r_shoulder": (90., 0., 55.),
            "l_hip": (-12., 0., 3.), "r_hip": (-12., 0., -7.), "l_knee": (26., 0., 0.),
            "l_thumb1": (0., 21., -35.), "l_thumb2": (0., 24., -40.), "l_index3": (0., 0., -70.),
            "r_thumb1": (0., 9., -15.), "r_index1": (0., 11., 0.),
        }
        self.assertEqual({key: asymmetric[key] for key in expected}, expected)
        for name, bone, expected_value in [
            ("relaxed", "l_elbow", (0., -8., 0.)), ("arms_up", "l_shoulder", (-90., 0., 80.)),
            ("arms_up", "l_hip", (0., 0., 4.)), ("crouch", "l_shoulder", (0., -35., -75.)),
            ("crouch", "l_hip", (-95., 0., 10.)), ("twist", "head", (0., 5., 0.)),
            ("reach", "l_index2", (0., 0., -35.)), ("fists", "l_shoulder", (0., 0., -45.)),
            ("fists", "l_index2", (0., 0., -100.)), ("sit", "l_shoulder", (0., -30., -75.)),
            ("sit", "l_knee", (90., 0., 0.)),
        ]:
            with self.subTest(name=name, bone=bone):
                self.assertEqual(refrig.pose_rotations(refrig.POSES[name])[bone], expected_value)

    def test_pose_world_supports_asymmetric_rotations_and_mirrored_flat_feet(self):
        world = refrig.solve(self.pose, self.props)
        joints = {
            "l_eye": [.0338469517, .8887699776, .0763835250],
            "r_eye": [.0135511166, .8888753289, .0950872138],
            "l_ear": [.0230873260, .8918451510, .0230774863],
            "l_big_toe": [.0894810749, 0., .1062584428],
            "l_small_toe": [.1164810749, 0., .0838584428],
            "r_heel": [-.1102133218, .0039286378, .0567788015],
            "l_thumb1": [.4139790959, .6433480108, -.0220155305],
            "l_thumb4": [.4199877793, .6381329273, -.0640858388],
            "head_top": [.0090572452, .9786022681, .0693415054],
            "_height": [0., .9992307692, 0.],
        }
        np.testing.assert_allclose([world[k] for k in joints], list(joints.values()), atol=1e-9, rtol=0)
        baseline = refrig.solve("tpose", self.props)
        for name in ("shoulder", "wrist", "ankle", "big_toe", "small_toe", "heel"):
            np.testing.assert_allclose(baseline[f"l_{name}"], baseline[f"r_{name}"] * [-1, 1, 1])
        np.testing.assert_array_equal(world["_height"], baseline["_height"])

    def test_projected_points_have_exact_full_body_and_focus_framing(self):
        world = refrig.solve(self.pose, self.props)
        expected = {
            None: (437.2163202463, [179.1125596613, 126.7332694975], [339.8835301205, 224.0140256580]),
            "head": (1872.0412336630, [201.6206827763, 327.1294068333], [889.9982019551, 743.6591161355]),
            "l_hand": (4317.9125208473, [-1518.1009187677, -778.5531113656], [69.66, 182.1836580812]),
            "r_hand": (3161.8109444055, [1004.7828015160, -964.0627345448], [2167.4279050982, -260.5588961360]),
            "l_foot": (3180.8892191777, [-58.9171143696, -2342.4879211668], [1110.7433557663, -1634.7391611708]),
            "upper_body": (560.6575778674, [172.4458905637, 181.1828091156], [378.6080549547, 305.9292803619]),
        }
        for focus, (scale, nose, wrist) in expected.items():
            with self.subTest(focus=focus):
                data = refrig.project(world, 37, 13, size=(387, 508), focus=focus, margin=.18)
                np.testing.assert_allclose(data["scale_px"], scale, atol=1e-7, rtol=0)
                np.testing.assert_allclose(data["body"][0], nose, atol=1e-7, rtol=0)
                np.testing.assert_allclose(data["l_hand"][0], wrist, atol=1e-7, rtol=0)
                self.assertAlmostEqual(data["depth"]["nose"], .271743782, places=8)
                self.assertEqual(data["size"], [387, 508])
                self.assertNotIn("guides", data)
        self.assertNotIn("guides", refrig.project(world, pitch=.5))

    def test_palm_projection_frames_left_and_right_separately(self):
        default_world = refrig.hand_world("open", "l")
        self.assertEqual(refrig.project_hand(default_world, "l"), refrig.project_hand(default_world, "l", yaw=0., pitch=0.))
        shifted = dict(default_world)
        for name, point in default_world.items():
            shifted[name] = point + [0., -.2, 0.]
        framed = refrig.project_hand(shifted, "l", size=(512, 256))
        ys = [point[1] for point in framed["l_hand"]]
        self.assertAlmostEqual((min(ys) + max(ys)) / 2, 128.)
        expected = {
            "l": (5420.2795659730, [266.3428742012, 394.0148474324], [71.63, 286.5348737839]),
            "r": (6168.9948759054, [220.8997136386, 412.29], [153.9383278890, 299.6765361107]),
        }
        for side, (scale, wrist, thumb) in expected.items():
            with self.subTest(side=side):
                world = refrig.hand_world("fist", side, {"hand": .12})
                np.testing.assert_array_equal(world[f"{side}_wrist"], [0., 0., 0.])
                np.testing.assert_array_equal(world["_height"], [0., .12, 0.])
                data = refrig.project_hand(world, side, 31, 6, size=(377, 509), margin=.19)
                self.assertEqual(data["size"], [377, 509])
                self.assertEqual(len(data[f"{side}_hand"]), 21)
                np.testing.assert_allclose(data["scale_px"], scale, atol=1e-7, rtol=0)
                np.testing.assert_allclose(data[f"{side}_hand"][0], wrist, atol=1e-7, rtol=0)
                np.testing.assert_allclose(data[f"{side}_hand"][4], thumb, atol=1e-7, rtol=0)

    def test_control_raster_connects_anatomical_limbs_with_exact_geometry_and_colors(self):
        import cv2

        body = [(10 * (i + 1), 20 * (i + 1)) for i in range(18)]
        body[2] = (body[1][0] + 1.2, body[1][1])
        toes = [(i * 12, i * 9) for i in range(6)]
        hand = [(i * 8, i * 7) for i in range(21)]
        data = {"body": body, "foot": toes, "l_hand": hand, "size": [256, 512]}
        with (patch.object(cv2, "ellipse") as ellipse, patch.object(cv2, "circle") as circle,
              patch.object(cv2, "line") as line):
            image = refrig.draw(data, width=5)
        self.assertEqual(image.shape, (512, 256, 3))
        self.assertEqual(ellipse.call_count, 17)
        self.assertEqual(ellipse.call_args_list[0].args[1:7], ((21, 40), (1, 5), 0., 0, 360, (153, 0, 0)))
        expected_limbs = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8),
                          (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0),
                          (0, 14), (14, 16), (0, 15), (15, 17)]
        for drawn, (a, b) in zip(ellipse.call_args_list, expected_limbs, strict=True):
            self.assertEqual(drawn.args[1], tuple(round((u + v) / 2) for u, v in zip(body[a], body[b])))
        self.assertEqual([call.args[3] for call in circle.call_args_list[:18]][6:12],
                         [(0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255)])
        self.assertEqual([call.args[3] for call in circle.call_args_list[:18]][0:6],
                         [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0)])
        self.assertEqual([call.args[3] for call in circle.call_args_list[:18]][12:],
                         [(0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)])
        self.assertTrue(all(call.args[4] == -1 for call in circle.call_args_list[:18]))
        self.assertEqual(circle.call_args_list[18].args[1:4], (toes[0], 4, (255, 255, 0)))
        self.assertEqual(circle.call_args_list[24].args[1:4], (hand[0], 2, (0, 0, 255)))
        self.assertEqual(line.call_args_list[6].args[1:5], (hand[0], hand[1], (255, 0, 0), 2))
        self.assertEqual(line.call_args_list[7].args[1:5], (hand[1], hand[2], (255, 77, 0), 2))


class ReportCliTests(unittest.TestCase):
    def test_report_help_exits_zero(self):
        import subprocess

        proc = subprocess.run(
            [sys.executable, str(ROOT / "eval/artpipe/refset/report.py"), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("BUILD_DIR", proc.stdout)


if __name__ == "__main__":
    unittest.main()
