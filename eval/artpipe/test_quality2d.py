"""2D quality benchmark: brief set, job building, CPU metrics, scorecard, blind set and agreement.

Offline and model-free: tiny synthetic images only.
"""

import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "quality2d"))
import bench  # noqa: E402
import metrics  # noqa: E402


class BriefSetTests(unittest.TestCase):
    def test_brief_set_spans_styles_and_subjects(self):
        doc = bench.load_briefs()
        briefs = doc["briefs"]
        self.assertTrue(30 <= len(briefs) <= 40)
        self.assertEqual(len({b["id"] for b in briefs}), len(briefs))
        self.assertEqual({b["style"] for b in briefs}, set(doc["styles"]))
        self.assertEqual({b["subject"] for b in briefs}, set(doc["subjects"]))
        self.assertEqual(len(doc["seeds"]), 4)
        for b in briefs:
            self.assertTrue(3 <= len(b["checks"]) <= 6, b["id"])
            for c in b["checks"]:
                self.assertTrue(c["q"].endswith("?") and c["tag"], (b["id"], c))
            self.assertTrue(all(v % 16 == 0 for v in b.get("size", [16])))
            self.assertIn(doc["style_text"][b["style"]], b["prompt"])
            self.assertFalse(re.search(r"\bin the style of\b", b["prompt"], re.I), b["id"])

    def test_select_and_build_job(self):
        doc = bench.load_briefs()
        rows, seeds = bench.select(doc, subjects=["texture"], seeds=[2])
        self.assertEqual(seeds, doc["seeds"][:2])
        self.assertTrue(rows and all(b["subject"] == "texture" for b in rows))
        _, explicit = bench.select(doc, briefs=["icon-flat"], seeds=[5, 9])
        self.assertEqual(explicit, [5, 9])
        with self.assertRaises(SystemExit):
            bench.select(doc, briefs=["nope"])
        brief = rows[0]
        job, finals = bench.build_job(brief, [17, 42], {"steps": 8, "tileable": None, "prompt": "$prompt, detailed"},
                                      [{"kind": "repair", "mode": "img2img", "input": "$prev", "prompt": "$prompt"}])
        ids = [s["id"] for s in job["steps"]]
        self.assertEqual(ids, ["s17", "s17p1", "s42", "s42p1"])
        self.assertEqual(finals, {17: "s17p1", 42: "s42p1"})
        gen, post = job["steps"][0], job["steps"][1]
        self.assertNotIn("tileable", gen)
        self.assertEqual((gen["steps"], gen["seed"], gen["kind"]), (8, 17, brief["kind"]))
        self.assertEqual(gen["prompt"], brief["prompt"] + ", detailed")
        self.assertEqual((post["input"], post["seed"], post["prompt"]), ("@s17", 17, brief["prompt"]))
        plain, finals = bench.build_job(brief, [17])
        self.assertEqual(finals, {17: "s17"})
        self.assertEqual(plain["steps"][0]["tileable"], True)


def figure(width=96, height=128, arms=True, shift=0):
    """Grey canvas with a dark symmetric stick figure."""
    a = np.full((height, width, 3), 200, np.uint8)
    cx = width // 2 + shift
    a[20:40, cx - 8:cx + 8] = 30          # head
    a[40:90, cx - 12:cx + 12] = 30        # body
    a[90:120, cx - 10:cx - 3] = 30        # legs
    a[90:120, cx + 3:cx + 10] = 30
    if arms:
        for i in range(30):
            a[42 + i, cx - 14 - i // 2:cx - 12 - i // 2] = 30
            a[42 + i, cx + 12 + i // 2:cx + 14 + i // 2] = 30
    return a


class MetricTests(unittest.TestCase):
    def test_technical_separates_sharp_from_flat(self):
        rng = np.random.default_rng(0)
        sharp = rng.integers(0, 255, (64, 64, 3)).astype(float)
        flat = np.full((64, 64, 3), 128.0)
        self.assertGreater(metrics.technical(sharp)["sharpness"], 1000)
        self.assertEqual(metrics.technical(flat)["sharpness"], 0)
        self.assertEqual(metrics.technical(np.full((8, 8, 3), 255.0))["highlight_clip"], 1.0)

    def test_seam_ratio(self):
        x = np.arange(64)
        periodic = np.repeat(np.repeat((128 + 60 * np.sin(2 * np.pi * x / 64))[None, :, None], 64, 0), 3, 2)
        ramp = np.repeat(np.repeat(np.linspace(0, 255, 64)[None, :, None], 64, 0), 3, 2)
        self.assertLess(metrics.seam(periodic)["seam_x"], 1.5)
        self.assertGreater(metrics.seam(ramp)["seam"], 10)

    def test_silhouette_symmetry_border_and_heads(self):
        mask, spread = metrics.foreground(figure())
        self.assertLess(spread, 1)
        sil = metrics.silhouette(mask)
        self.assertEqual((sil["components"], sil["border_touch"], sil["border_sides"]), (1, 0, []))
        self.assertGreater(sil["mirror_iou"], .95)
        lopsided = figure()
        lopsided[60:70, 10:40] = 30
        self.assertLess(metrics.silhouette(metrics.foreground(lopsided)[0])["mirror_iou"], sil["mirror_iou"])
        cropped = figure()
        cropped[100:, 40:56] = 30
        self.assertIn("bottom", metrics.silhouette(metrics.foreground(cropped)[0])["border_sides"])
        three = np.concatenate([figure(64), figure(64), figure(64)], axis=1)
        self.assertEqual(metrics.figures(metrics.foreground(three)[0]), 3)
        boxes = metrics.head_boxes(metrics.foreground(three)[0])
        self.assertEqual(len(boxes), 3)
        self.assertTrue(all(y0 == 20 and y1 < 45 for _, y0, _, y1 in boxes))
        self.assertEqual(metrics.silhouette(np.zeros((4, 4), bool))["components"], 0)

    def test_apose_angles(self):
        pts = {"left_shoulder": (60, 40), "right_shoulder": (40, 40), "left_wrist": (80, 75), "right_wrist": (20, 75),
               "left_elbow": (70, 57), "right_elbow": (30, 57), "left_hip": (55, 90), "right_hip": (45, 90),
               "left_ankle": (58, 130), "right_ankle": (42, 130)}
        out = metrics.apose(pts)
        self.assertTrue(out["apose_ok"])
        self.assertAlmostEqual(out["arm_left_deg"], 29.7, places=1)
        self.assertLess(out["elbow_bend_deg"], 5)
        down = dict(pts, left_wrist=(61, 80), right_wrist=(39, 80))
        self.assertFalse(metrics.apose(down)["apose_ok"])
        raised = dict(pts, left_wrist=(80, 5))
        self.assertGreater(metrics.apose(raised)["arm_left_deg"], 90)
        self.assertEqual(metrics.apose({"left_shoulder": (1, 1)}), {"pose_found": False})

    def test_probability_and_statistics(self):
        self.assertAlmostEqual(metrics.yes_probability(2.0, 2.0), .5)
        self.assertGreater(metrics.yes_probability(5.0, -5.0), .99)
        self.assertEqual(metrics.sign_test(0, 0), None)
        self.assertEqual(metrics.sign_test(5, 5), 1.0)
        self.assertLess(metrics.sign_test(12, 0), .001)
        agree = metrics.agreement([(True, True), (False, False), (True, False), (True, True), (None, True)])
        self.assertEqual((agree["n"], agree["tp"], agree["fp"], agree["accuracy"]), (4, 2, 1, .75))
        self.assertEqual(metrics.agreement([])["n"], 0)
        self.assertEqual(metrics.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(metrics.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(metrics.spearman([1, 2], [1, 2]))


def scored_row(brief, seed, image, p_yes, hps, label="baseline", **extra):
    checks = [dict(c, p_yes=p_yes) for c in brief["checks"]]
    return dict(brief=brief["id"], style=brief["style"], subject=brief["subject"], seed=seed, label=label,
                image=str(image), checks=checks, hps=hps, technical={"sharpness": 100.0}, seconds=6.5,
                peak_vram_mib=11000, **extra)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.doc = bench.load_briefs()
        self.briefs = {b["id"]: b for b in self.doc["briefs"]}
        self.images = self.home / "img"
        self.images.mkdir()

    def write(self, label, rows):
        out = bench.out_dir(self.home, label)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("runs.jsonl", "scores.jsonl"):
            (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return out

    def image(self, name, array=None):
        path = self.images / f"{name}.png"
        Image.fromarray(figure() if array is None else array).save(path)
        return path

    def main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = bench.main(["--home", str(self.home), *argv])
        return code, out.getvalue()

    def test_scorecard_failures_compare_and_sheets(self):
        apose, tex = self.briefs["apose-cel"], self.briefs["texture-flat"]
        base = [scored_row(apose, 17, self.image("a17"), .9, .25,
                           silhouette={"border_touch": .2, "components": 1}, pose={"pose_found": True, "apose_ok": False},
                           detect={"hands": 0, "faces": 1}),
                scored_row(tex, 17, self.image("t17"), .2, .2, seam={"seam": 4.0})]
        self.write("baseline", base)
        test = [scored_row(apose, 17, self.image("b17"), .9, .3, label="trial",
                           silhouette={"border_touch": 0, "components": 1}, pose={"pose_found": True, "apose_ok": True},
                           detect={"hands": 2, "faces": 1}),
                scored_row(tex, 17, self.image("u17"), .9, .1, label="trial", seam={"seam": 1.0})]
        out = self.write("trial", test)
        code, _ = self.main("card", "--label", "baseline")
        self.assertEqual(code, 0)
        card = json.loads((bench.out_dir(self.home, "baseline") / "scorecard.json").read_text())
        tags = {w["failure"] for w in card["worst_failures"]}
        self.assertTrue({"cropped_at_edge", "apose_off", "hands_not_detected", "visible_seam", "check:tiling"} <= tags)
        self.assertEqual(card["overall"]["check_pass_rate"], .5)
        self.assertNotIn("compare", card)
        code, _ = self.main("card", "--label", "trial")
        card = json.loads((out / "scorecard.json").read_text())
        self.assertEqual(card["compare"]["pairs"], 2)
        self.assertEqual(card["compare"]["defect_free"]["wins"], 2)
        self.assertEqual(card["compare"]["hps"]["losses"], 1)
        self.assertTrue((out / "sheets/cel.png").exists() and (out / "SCORECARD.md").exists())
        self.assertIn("Paired against baseline", (out / "SCORECARD.md").read_text())

    def test_blind_set_hides_labels_and_agreement_reads_answers(self):
        face = self.briefs["face-cel"]
        rows = [scored_row(face, s, self.image(f"f{s}"), p, h, detect={"hands": 0, "faces": 1})
                for s, p, h in ((17, .9, .3), (42, .1, .1), (101, .8, .2))]
        self.write("baseline", rows)
        dest = self.home / "blind"
        code, _ = self.main("blind", "--label", "baseline", "--out", str(dest))
        self.assertEqual(code, 0)
        items = [json.loads(l) for l in (dest / "items.jsonl").read_text().splitlines()]
        self.assertEqual(len(items), 3)
        text = (dest / "items.jsonl").read_text()
        for leak in ("baseline", "p_yes", "hps", "seed", "face-cel"):
            self.assertNotIn(leak, text)
        self.assertEqual(sorted(p.name for p in (dest / "images").iterdir()), ["img001.png", "img002.png", "img003.png"])
        key = json.loads((self.home / "blind-key.json").read_text())
        with self.assertRaises(SystemExit):
            self.main("blind", "--label", "baseline", "--out", str(dest))
        answers = []
        for item in items:
            row = next(r for r in rows if r["image"] == key[item["id"]]["image"])
            good = row["checks"][0]["p_yes"] > .5
            answers.append({"id": item["id"], "checks": {str(c["n"]): "yes" if good else "no" for c in item["checks"]},
                            "face_ok": "yes", "sharp": "yes", "overall": 4 if good else 2})
        path = self.home / "answers.jsonl"
        path.write_text("".join(json.dumps(a) + "\n" for a in answers))
        code, _ = self.main("agree", "--key", str(self.home / "blind-key.json"), "--answers", str(path))
        result = json.loads((self.home / "agreement.json").read_text())
        self.assertEqual(result["vlm_checks"]["accuracy"], 1.0)
        self.assertEqual(result["vlm_checks"]["n"], 15)
        self.assertEqual(result["spearman_vs_overall"], {"hps": .866, "check_pass_rate": 1.0, "defect_free": 1.0})
        self.assertEqual(result["binary_measures"]["faces_detector"]["n"], 3)

    def test_generate_records_plan_run_and_resumes(self):
        calls = []
        run_dir = self.home / "output/artpipe/R1"
        (run_dir / "s17").mkdir(parents=True)
        self.image("x")
        Image.open(self.images / "x.png").save(run_dir / "s17/pass-01.png")
        (run_dir / "s17/pass-01.api.json").write_text(json.dumps(
            {"3": {"class_type": "KSampler", "inputs": {"steps": 4, "cfg": 1.0, "model": ["1", 0]}}}))
        job = {"steps": [{"id": "s17", "kind": "icon", "seed": 17, "engine": "klein"}]}
        (run_dir / "manifest.json").write_text(json.dumps({"job": job, "models": {"klein": {}}, "steps": [
            {"id": "s17", "selections": ["flux.klein4b"], "graphs": [
                {"graph": "pass-01.api.json", "seconds": 6.25, "peak_vram_mib": 11800, "initial_vram_mib": 9000}]}]}))
        (self.home / "data/artpipe/jobs").mkdir(parents=True)
        (self.home / "data/artpipe/jobs/j.json").write_text("{}")

        def fake(self_, *args, check=True):
            calls.append(args[0])
            if args[0] == "plan":
                return {"ok": True, "job": "data/artpipe/jobs/j.json", "costs": []}
            return {"ok": True, "manifest": "output/artpipe/R1/manifest.json",
                    "results": {"s17": "output/artpipe/R1/s17/pass-01.png"}}

        original = bench.Art.__call__
        bench.Art.__call__ = fake
        self.addCleanup(setattr, bench.Art, "__call__", original)
        args = ["generate", "--label", "t", "--brief", "icon-flat", "--seeds", "17"]
        code, _ = self.main(*args)
        self.assertEqual((code, calls), (0, ["plan", "run"]))
        row = json.loads((bench.out_dir(self.home, "t") / "runs.jsonl").read_text())
        self.assertEqual((row["seconds"], row["peak_vram_mib"], row["engine"]), (6.25, 11800, "klein"))
        self.assertEqual(row["graph_settings"], {"KSampler": {"steps": 4, "cfg": 1.0}})
        self.assertTrue((bench.out_dir(self.home, "t") / "plans/icon-flat-17.json").exists())
        self.main(*args)
        self.assertEqual(calls, ["plan", "run"])  # resumed: nothing left to run


if __name__ == "__main__":
    unittest.main()
