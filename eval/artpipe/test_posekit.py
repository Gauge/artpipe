"""Re-pose and clean-up edits (tools/artpipe/pose_edits.py), the crop-edit backdrop and edge options,
the hand outline score and the posekit chains, on small synthetic figures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe/refset"))

import element_crop  # noqa: E402
import main  # noqa: E402
import pose_edits  # noqa: E402
import poseagree  # noqa: E402
import posekit  # noqa: E402
import steer  # noqa: E402
import visual  # noqa: E402

BG, SKIN, HAIR, BODY = (200, 200, 200), (236, 196, 176), (40, 170, 175), (245, 245, 250)
W, H = 208, 320


def kp(points):
    """COCO-18 triples from {name: (x, y)} in pixels; missing joints get confidence 0."""
    return [[points[n][0] / W, points[n][1] / H, 1.0] if n in points else [0.0, 0.0, 0.0] for n in pose_edits.NAMES]


BASE = {"nose": (100, 40), "neck": (100, 70), "r_sho": (80, 72), "l_sho": (120, 72), "r_hip": (90, 150),
        "l_hip": (110, 150), "r_knee": (90, 210), "l_knee": (110, 210), "r_ank": (90, 270), "l_ank": (110, 270)}
DOWN = {**BASE, "r_elb": (76, 120), "l_elb": (124, 120)}
OUT = {**BASE, "r_elb": (45, 105), "r_wri": (15, 135), "l_elb": (155, 105), "l_wri": (185, 135)}


def figure(arms):
    im = Image.new("RGB", (W, H), BG)
    a = np.asarray(im).copy()
    a[20:60, 85:115] = SKIN                 # head
    a[66:290, 85:115] = BODY                # dress
    a[60:280, 58:68] = HAIR                 # hair strips
    a[60:280, 132:142] = HAIR
    from PIL import ImageDraw
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    pts = DOWN if arms == "down" else OUT
    for s in "rl":
        chain = [pts[f"{s}_sho"], pts[f"{s}_elb"]]
        chain.append(pts.get(f"{s}_wri", (2 * pts[f"{s}_elb"][0] - pts[f"{s}_sho"][0],
                                           2 * pts[f"{s}_elb"][1] - pts[f"{s}_sho"][1])))
        d.line(chain, fill=SKIN, width=9)
    return im


class PoseEditTests(unittest.TestCase):
    def setUp(self):
        root = ROOT / "data/artpipe/tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=root)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "out"
        self.dest.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, name, im):
        path = self.root / name
        im.save(path)
        return str(path)

    def no_render(self, graph):
        raise AssertionError("CPU edits must not render")

    def run_step(self, job):
        step = main.validate(dict(job, goal="edit", seed=1))["steps"][0]
        self.assertEqual(steer.resources([step]), ["cpu"])
        return Path(visual.visual(step, self.dest, Path, self.no_render))

    def test_repose_pastes_only_the_new_limbs_and_returns_the_repair_masks(self):
        front, donor = figure("down"), figure("out")
        # The donor redrew the dress a little: none of that may reach the result.
        d = np.asarray(donor).copy()
        d[200:240, 90:110] = (10, 10, 10)
        job = {"input": self.save("front.png", front),
               "repose": {"from": self.save("donor.png", Image.fromarray(d)), "keypoints": kp(OUT),
                          "source_keypoints": kp(DOWN), "limb_width": 0.06}}
        out = np.asarray(Image.open(self.run_step(job)).convert("RGB")).astype(int)
        f = np.asarray(front).astype(int)
        self.assertTrue((out[200:240, 90:110] == f[200:240, 90:110]).all())
        self.assertLess(np.abs(out[134, 18] - SKIN).max(), 25)     # the new forearm is there
        masks = {m: np.asarray(Image.open(self.dest / f"{m}.png")) > 0 for m in pose_edits.REPOSE_MASKS}
        self.assertTrue(masks["hole"][110, 76])                    # the old upper arm is to be filled
        self.assertFalse((masks["hole"] & masks["arms"]).any())
        for m in ("junction", "hand_l", "hand_r", "zone"):
            self.assertTrue(masks[m].any(), m)
        self.assertTrue(masks["hand_r"][:, :100].any() and not masks["hand_r"][:, 100:].any())
        self.assertEqual(json.loads((self.dest / "changes.json").read_text())["outside_changed"], 0)
        # mirror: the image-right (anatomical left) arm becomes the reflected right arm.
        d2 = np.asarray(donor).copy()
        d2[:, 145:] = BG
        job["repose"].update({"from": self.save("donor2.png", Image.fromarray(d2)), "mirror": "l"})
        out = np.asarray(Image.open(self.run_step(job)).convert("RGB")).astype(int)
        self.assertLess(np.abs(out[134, 181] - SKIN).max(), 25)
        with self.assertRaises(ValueError):
            main.validate(dict(job, goal="edit", seed=1, prompt="no"))
        bad = dict(job, repose={k: v for k, v in job["repose"].items() if k != "source_keypoints"})
        with self.assertRaises(ValueError):
            main.validate(dict(bad, goal="edit", seed=1))

    def test_canvas_pads_crops_and_resizes(self):
        src = self.save("src.png", figure("down"))
        out = self.run_step({"input": src, "canvas": {"box": [-20, 0, 220, 300]}})   # pads 20 px each side
        with Image.open(out) as im:
            a = np.asarray(im.convert("RGB"))
        self.assertEqual(a.shape[:2], (300, 240))
        self.assertTrue((a[:, :20] == BG).all() and (a[:, 228:] == BG).all())
        self.assertTrue((a[:, 20:228] == np.asarray(figure("down"))[:300]).all())
        m = Image.new("L", (W, H))
        m.paste(255, (90, 20, 110, 60))
        out = self.run_step({"input": src, "canvas": {"mask": self.save("m.png", m), "context": 0.25,
                                                      "square": True, "size": [64, 64]}})
        self.assertEqual(Image.open(out).size, (64, 64))
        self.assertEqual(json.loads((self.dest / "canvas.json").read_text())["box"], [70, 10, 130, 70])
        with self.assertRaises(ValueError):
            main.validate({"goal": "edit", "input": src, "seed": 1, "canvas": {"box": [0, 0, 10, 10], "mask": "x"}})

    def test_cleanup_flattens_drops_specks_and_rims_but_keeps_edges_and_white_cloth(self):
        base = np.asarray(figure("down")).copy()
        bad = base.copy()
        bad[150:190, 5:45] = (197, 197, 197)        # a faint backdrop blotch (known-bad for flatness)
        bad[20:23, 170:173] = (90, 90, 90)         # a detached speck
        bad[200:260, 160:170] = SKIN                # an arm on the backdrop
        bad[200:260, 170] = (232, 232, 232)         # with a 1 px pale rim: removed
        bad[60:280, 142] = (226, 226, 226)          # grey anti-aliasing beside the hair strip: kept
        bad[100:140, 150:175] = (250, 250, 250)    # thick white cloth on the backdrop: kept
        bad[59, 58:68] = (196, 206, 206)            # anti-aliased fringe on the hair: kept
        flat = lambda a: int((np.abs(a.astype(int) - BG).max(2)[150:190, 5:45] > 0).sum())  # noqa: E731
        self.assertGreater(flat(bad), 0)
        out = self.run_step({"input": self.save("bad.png", Image.fromarray(bad)),
                             "cleanup": {"flatten": 4, "islands": 40, "halo": 2}})
        a = np.asarray(Image.open(out).convert("RGB")).astype(int)
        self.assertEqual(flat(a), 0)
        self.assertTrue((a[20:23, 170:173] == BG).all())
        self.assertGreater(np.abs(a[200:260, 170] - 232).max(), 10)
        self.assertTrue((a[60:280, 142] == 226).all())
        self.assertTrue((a[105:135, 155:170] == 250).all())
        self.assertTrue((a[59, 58:68] == (196, 206, 206)).all())
        report = json.loads((self.dest / "cleanup.json").read_text())
        self.assertGreaterEqual(report["islands"], 1)

    def test_skin_and_repose_work_on_dark_skin_and_non_warm_limbs(self):
        # Dark skin tones must be matched without any light-skin cutoff.
        for tone in ((90, 55, 38), (58, 36, 25), (140, 92, 66), (236, 196, 176)):
            patch = np.full((16, 16, 3), tone, np.uint8)
            self.assertTrue(pose_edits.skin(patch, ref_rgb=tone).all(), tone)
        # Cyan hair and white/grey cloth stay unmatched.
        for non_skin in ((40, 170, 175), (226, 226, 226), (250, 250, 250)):
            patch = np.full((16, 16, 3), non_skin, np.uint8)
            self.assertFalse(pose_edits.skin(patch, ref_rgb=(90, 55, 38)).any(), non_skin)
        # When ref_rgb is supplied from the figure itself, ONLY those sampled colours match
        # (light warm props elsewhere in the frame are not pulled in).
        canvas = np.full((32, 32, 3), BG, np.uint8)
        canvas[4:16, 4:16] = (90, 55, 38)     # figure's own dark skin
        canvas[4:16, 18:30] = (236, 196, 176)  # unrelated light warm prop
        m = pose_edits.skin(canvas, ref_rgb=(90, 55, 38), bg_rgb=BG)
        self.assertTrue(m[6:14, 6:14].all())
        self.assertFalse(m[6:14, 20:28].any())

    def test_crop_edit_keeps_the_backdrop_and_continues_the_element_colour(self):
        src = np.full((96, 128, 3), 200, np.uint8)
        src[40:56, 0:60] = SKIN                        # an arm entering the masked hand area
        mask = Image.new("L", (128, 96))
        mask.paste(255, (50, 30, 90, 66))
        job = dict(kind="edit", input=self.save("s.png", Image.fromarray(src)), mask=self.save("m.png", mask),
                   prompt="hand", seed=1, crop_context=0.5)

        def render(graph):
            size = next(n["inputs"] for n in graph.values() if n["class_type"] == "EmptyFlux2LatentImage")
            w, h = size["width"], size["height"]
            red = np.full((h, w, 3), 182, np.uint8)        # the redraw darkened the backdrop
            red[int(h * 0.40):int(h * 0.60), :int(w * 0.75)] = (226, 196, 186)   # and drew the skin paler
            Image.fromarray(red).save(self.dest / "pass-01.png")
            return self.dest / "pass-01.png"

        plain = np.asarray(Image.open(visual.visual(dict(job), self.dest, Path, render)).convert("RGB")).astype(int)
        self.assertGreater(np.abs(plain[35, 70] - 200).max(), 10)    # known-bad: a darker disc
        fixed = dict(job, keep_backdrop=24, match_edge=6)
        main.validate({k: v for k, v in fixed.items() if k != "kind"} | {"goal": "edit"})
        out = np.asarray(Image.open(visual.visual(fixed, self.dest, Path, render)).convert("RGB")).astype(int)
        self.assertLessEqual(np.abs(out[35, 70] - 200).max(), 1)
        self.assertLess(np.abs(out[48, 62] - SKIN).max(), np.abs(plain[48, 62] - SKIN).max())
        info = json.loads((self.dest / "crop.json").read_text())
        self.assertIsNotNone(info["backdrop_shift"])
        ramped = dict(job, ramp=6)
        out = np.asarray(Image.open(visual.visual(ramped, self.dest, Path, render)).convert("RGB")).astype(int)
        edge, deep = np.abs(out[30, 60:80] - 200).max(), np.abs(out[36, 60:80] - 200).max()
        self.assertLess(edge, 0.25 * deep)          # the redraw fades in from the mask edge
        with self.assertRaises(ValueError):
            main.validate({k: v for k, v in dict(job, ramp=6, feather=3).items() if k != "kind"} | {"goal": "edit"})

    def test_hand_outline_scores_a_drawn_outline(self):
        smooth = np.full((80, 80, 3), 200, np.uint8)
        smooth[25:55, 25:55] = SKIN
        lined = smooth.copy()
        lined[23:57, 23:25] = lined[23:57, 55:57] = lined[23:25, 23:57] = lined[55:57, 23:57] = (60, 40, 40)
        region = np.ones((80, 80), bool)
        self.assertLess(poseagree.hand_outline(smooth, region), 0.05)
        self.assertGreater(poseagree.hand_outline(lined, region), 0.5)
        hair = smooth.copy()
        hair[23:57, 23:25] = hair[23:57, 55:57] = hair[23:25, 23:57] = hair[55:57, 23:57] = (70, 30, 110)
        self.assertGreater(poseagree.hand_outline(hair, region), 0.5)   # no built-in hair colour
        self.assertFalse(poseagree.hand_outline(hair, region, ignore_hue=(255, 290)))
        advisory = poseagree.verdict({"hand_outline": 0.6}, {"hand_outline": 0.2})
        self.assertTrue(advisory["ok"])
        self.assertEqual(advisory["advisory_fails"], {"hand_outline": 0.6})
        self.assertTrue(poseagree.verdict({"hand_outline": 0.6}, {"hand_outline": 0.2}, ["hand_outline"])["failed"])
        self.assertTrue(poseagree.verdict({"hand_outline": 0.6}, {"hand_outline": 0.2}, "all")["failed"])
        with self.assertRaises(ValueError):
            poseagree.verdict({"islands": 2}, None, ["islands"])

    def test_skin_and_hand_outline_across_skin_tones(self):
        """Light, tan, deep brown and cool-lit skin: the arm is found from its own sampled tone, the outline
        and backdrop are excluded."""
        joints = {"l_sho": (40.0, 20.0), "l_elb": (40.0, 40.0), "l_wri": (40.0, 60.0)}
        tones = {"light": (236, 196, 176), "tan": (176, 120, 86), "deep": (88, 56, 40), "cool": (150, 146, 168)}
        line = (24, 16, 14)
        region = np.ones((80, 80), bool)
        for name, tone in tones.items():
            with self.subTest(tone=name):
                img = np.full((80, 80, 3), BG, np.uint8)
                img[14:70, 30:50] = line
                img[16:68, 32:48] = tone
                sampled = pose_edits._sample_limb_tone(img, joints, BG)
                self.assertIsNotNone(sampled)
                sk = pose_edits.skin(img, ref_rgb=sampled, bg_rgb=BG)
                self.assertGreater(sk[16:68, 32:48].mean(), 0.95)
                self.assertFalse(sk[14:16, 30:50].any() or sk[:, :28].any())
                plain = np.full((80, 80, 3), BG, np.uint8)
                plain[16:68, 32:48] = tone
                self.assertGreater(poseagree.hand_outline(img, region), 0.5)
                self.assertLess(poseagree.hand_outline(plain, region), 0.05)

    def test_alpha_speck_and_halo_scale_at_256_1024_and_4096(self):
        # A 2-px speck at 1,024 scales to 1 px at 256 and 32 px at 4,096; a 1-px halo at 1,024 scales to 4 px at 4,096.
        for side, speck_wh, halo_w in ((256, (1, 1), 1), (1024, (1, 2), 1), (4096, (4, 8), 4)):
            h = max(64, side // 16)
            alpha = np.zeros((h, side), dtype=np.uint8)
            alpha[10:h - 10, 10:side // 4] = 255
            sy, sx = speck_wh
            alpha[h // 2:h // 2 + sy, side // 2:side // 2 + sx] = 255
            got = pose_edits.alpha_speck_mask(alpha, 2)
            self.assertEqual(int(got.sum()), sy * sx, f"speck side={side}")
            # Halo of width `halo_w` between plain backdrop (180,180,180) and skin (220,175,145).
            rgb = np.full((h, side, 3), (180, 180, 180), dtype=np.uint8)
            rgb[10:h - 10, side // 2 + halo_w:side // 2 + halo_w + 40] = (220, 175, 145)
            rgb[10:h - 10, side // 2:side // 2 + halo_w] = (205, 205, 205)
            bg = np.array([180, 180, 180])
            dev = np.abs(rgb.astype(int) - bg).max(2)
            hm = pose_edits.halo_mask(rgb, bg, dev, 1)
            self.assertGreater(int(hm.sum()), 0, f"halo side={side}")

    def test_posekit_chains_plan_offline(self):
        pose = posekit.skeleton(self.save("front.png", figure("down")), "tpose",
                                det={"r_shoulder": (80, 72), "l_shoulder": (120, 72), "nose": (100, 40),
                                     "r_hip": (90, 150), "l_hip": (110, 150), "chin": (100, 60)})
        self.assertGreater(pose["width"], W)        # level arms need a wider canvas
        self.assertEqual(pose["width"] % 16, 0)
        px = pose["pixels"]
        self.assertAlmostEqual(px["r_elb"][1], px["r_sho"][1])
        front = self.root / "front.png"
        for kind in ("apose", "tpose", "hands", "expressions"):
            p = pose if kind != "apose" else posekit.skeleton(front, "apose", det={
                "r_shoulder": (80, 72), "l_shoulder": (120, 72), "nose": (100, 40)})
            job, info = posekit.chain(kind, [5, 6], front=front, pose=p, image=front, detail="Keep the bow.")
            for step in job["steps"]:
                self.assertNotIn("posekit", step)
            plan = main.validate(job)
            self.assertEqual(len(plan["steps"]), len(job["steps"]))
            self.assertTrue(all(v in {s["id"] for s in job["steps"]} for v in info["final"].values()))

    def test_pose_and_crop_edits_declare_their_runner_packages(self):
        need = lambda step: set(steer.runtime_packages([{"kind": "edit", "input": "a.png", **step}]))
        self.assertEqual(need({"canvas": {"box": [0, 0, 8, 8]}}), {"PIL", "numpy"})
        self.assertEqual(need({"cleanup": {"flatten": 4}}), {"PIL", "numpy", "scipy"})
        self.assertEqual(need({"cleanup": {"halo": 2}}), {"PIL", "numpy", "scipy", "cv2"})
        self.assertEqual(need({"repose": {"from": "b.png", "align": True}}), {"PIL", "numpy", "scipy", "cv2"})
        self.assertEqual(need({"prompt": "x", "mask": "m.png", "crop_context": 0.2, "ramp": 8}), {"PIL", "numpy", "scipy"})
        self.assertEqual(need({"prompt": "x", "mask": "m.png", "crop_context": 0.2, "match_edge": 6}),
                         {"PIL", "numpy", "scipy", "cv2"})


if __name__ == "__main__":
    unittest.main()
