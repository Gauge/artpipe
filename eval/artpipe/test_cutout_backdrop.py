import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "artpipe"))

import cutout_backdrop
from capabilities.cutout import plan, run


class BackdropCutoutTests(unittest.TestCase):
    def test_saved_drafts_publish_both_choices_with_original_paint(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            dest = root / "take"
            dest.mkdir()
            source = np.full((48, 64, 3), (34, 87, 112), np.uint8)
            source[8:40, 16:48] = (205, 153, 58)
            Image.fromarray(source).save(root / "source.png")
            for i in (1, 2):
                draft = np.full_like(source, (255, 0, 255))
                draft[8:40, 16:48] = (205, 153, 58)
                draft[20:28, 24 * i - 8:24 * i] = (255, 0, 255)
                Image.fromarray(draft).save(root / f"saved{i}.png")
            step = {"engine": "backdrop", "input": "source.png", "subject": "lamp",
                    "backdrop_drafts": ["saved1.png", "saved2.png"], "backdrop_colour": "magenta",
                    "backdrop_edge": "draft", "draft_pick": 2}
            plan.validate(step)
            self.assertEqual("cpu", plan.needs(step)["group"])
            with patch("layer_fill_shared._default_runner") as renderer:
                primary = run.run(step, dest, root.joinpath, None)
            renderer.assert_not_called()
            self.assertEqual(primary.read_bytes(), (dest / "cutout-2.png").read_bytes())
            rgba = np.asarray(Image.open(primary))
            self.assertEqual(0, rgba[24, 43, 3])
            np.testing.assert_array_equal(rgba[14, 30], [205, 153, 58, 255])
            self.assertEqual(set(plan.outputs(step)) & {"cutout-1.png", "cutout-2.png"},
                             {"cutout-1.png", "cutout-2.png"})
            self.assertTrue((dest / "backdrop-preview.png").is_file())
            self.assertEqual(json.loads((dest / "cutout.json").read_text())["draft_pick"], 2)

    def test_generated_pair_uses_one_runner_call_and_measured_colour(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = np.full((32, 32, 3), (255, 0, 255), np.uint8)
            reports = {f"draft-{i}": {"state": "ok"} for i in (1, 2)}
            Image.new("RGB", (64, 64), "green").save(root / "pass-01.png")
            with patch("layer_fill_shared._default_runner", return_value=(reports, dict.fromkeys(reports, root))) as runner:
                paths, colour, failures = cutout_backdrop.drafts(
                    {"subject": "tripod", "omit": "surveyor", "seed": 17}, source, None, root)
            self.assertFalse(failures)
            runner.assert_called_once()
            jobs, _ = runner.call_args.args
            self.assertEqual([17, 18], [seed for _, _, seed, _ in paths])
            self.assertNotEqual("magenta", colour)
            self.assertTrue(all("Remove surveyor." in job["prompt"] for job in jobs))

    def test_subject_required_and_one_saved_draft_cannot_pick_second(self):
        with self.assertRaisesRegex(ValueError, "requires subject"):
            plan.validate({"engine": "backdrop"})
        with self.assertRaisesRegex(ValueError, "available draft_pick"):
            plan.validate({"engine": "backdrop", "subject": "lamp", "backdrop_drafts": ["x"], "draft_pick": 2})
        # The step that drew the drafts named what to omit, and stays usable with them.
        plan.validate({"engine": "backdrop", "subject": "lamp", "omit": "shadow", "backdrop_drafts": ["x"]})

    def test_describe_and_invalid_colour_both_list_the_supported_names(self):
        import registry

        hint = registry.detail(registry.PLUGINS["cutout"])["field_hints"]["backdrop_colour"]
        with self.assertRaises(ValueError) as error:
            registry.validate({"kind": "cutout", "engine": "backdrop", "input": "chair.png",
                               "subject": "chair", "backdrop_colour": "#abc123"})
        for colour in cutout_backdrop.COLOURS:
            self.assertIn(colour, hint)
            self.assertIn(colour, str(error.exception))

    def test_comparison_offers_two_directions_without_rewriting_the_key(self):
        src = np.full((128, 128, 3), (114, 83, 66), np.uint8)
        src[40:88, 28:59] = (18, 84, 190)
        src[40:88, 59:80] = (218, 66, 44)
        draft = np.full_like(src, (0, 255, 0))
        draft[40:88, 59:80] = src[40:88, 59:80]
        draft[40:88, 80:106] = (218, 66, 44)
        first = np.zeros(src.shape[:2], np.uint8)
        first[40:88, 28:80] = 255
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            for file, pixels in (("source", src), ("draft", draft), ("first", np.dstack((src, first)))):
                Image.fromarray(pixels).save(root / f"{file}.png")
            step = {"engine": "backdrop", "input": "source.png", "backdrop_drafts": ["draft.png"],
                    "backdrop_colour": "lime green", "backdrop_edge": "draft", "hard_alpha": False,
                    "second_opinion": "first.png"}
            plan.validate(step)
            primary = run.run(step, out, root.joinpath, None)
            prior = cutout_backdrop.finish(src, cutout_backdrop.key(draft, "lime green"), False, {})
            np.testing.assert_array_equal(np.asarray(Image.open(primary)), prior)
            offers = json.loads((out / "cutout.json").read_text())["offers"]
            self.assertEqual({o["kind"] for o in offers}, {"covered or changed", "repainted subject"})
            from cutout import warnings
            self.assertTrue(any("2 open draft comparison" in row for row in warnings(out)))
            note = json.loads((out / "cutout.json").read_text())
            for alignment, told in (("unverified", True), ("measured", False)):
                note["backdrop"][0]["alignment"] = alignment
                (out / "cutout.json").write_text(json.dumps(note))
                self.assertEqual(told, any(row.startswith("Do not use cutout-1.png: ") for row in warnings(out)))

    def test_thin_disagreement_has_no_body(self):
        mask = np.zeros((96, 120), bool)
        mask[20:23, 5:110] = True
        mask[40:68, 28:59] = True
        offers = cutout_backdrop.coherent_places(mask, 3, "covered or changed", "changed")
        self.assertEqual(1, len(offers))
        self.assertFalse(offers[0]["mask"][20:23].any())

    def test_comparison_precedes_small_detached_pieces(self):
        alpha = np.zeros((96, 120), np.uint8)
        alpha[10:75, 10:110] = 255
        alpha[80, [15, 40, 65]] = 255
        mask = np.zeros_like(alpha, bool)
        for x in (15, 50, 85):
            mask[20:32, x:x+12] = True
        places = cutout_backdrop.coherent_places(mask, 2, "covered or changed", "changed")[:1]
        offers = cutout_backdrop.review_offers(alpha, places, hard=False)
        self.assertEqual([o["kind"] for o in offers], ["covered or changed", "detached piece"])
        self.assertEqual(offers[1]["pixels"], 3)

    def test_key_colour_inside_subject_only_adds_a_note(self):
        from cutout import warnings

        with TemporaryDirectory() as work:
            root = Path(work)
            dest = root / "take"
            dest.mkdir()
            source = np.full((128, 128, 3), (32, 47, 143), np.uint8)
            draft = np.full_like(source, (0, 255, 0))
            for pixels in (source, draft):
                pixels[30:98, 20:108] = (238, 94, 22)
                pixels[47:81, 45:82] = (0, 135, 0)
            Image.fromarray(source).save(root / "source.png")
            Image.fromarray(draft).save(root / "draft.png")
            primary = run.run({"engine": "backdrop", "input": "source.png", "backdrop_drafts": ["draft.png"],
                               "backdrop_colour": "lime green", "backdrop_edge": "draft"}, dest, root.joinpath, None)
            self.assertEqual(np.asarray(Image.open(primary))[64, 64, 3], 0)
            self.assertEqual(1, sum("second_opinion" in row for row in warnings(dest)))

    def test_source_alpha_padding_mismatch_and_partial_batch(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = np.zeros((24, 48, 4), np.uint8)
            source[4:20, 8:40] = [180, 0, 0, 255]
            Image.fromarray(source).save(root / "src.png")
            canvas, size = cutout_backdrop.klein_canvas(source, "lime green")
            self.assertEqual((64, 64), canvas.size)
            self.assertEqual((48, 24), size)
            self.assertEqual((180, 0, 0), canvas.getpixel((15, 10)))
            self.assertEqual((0, 255, 0), canvas.getpixel((50, 10)))
            path = root / "pass-01.png"
            canvas.save(path)
            reports = {"draft-1": {"state": "ok"}, "draft-2": {"state": "failed", "error": "CUDA OOM"}}
            with patch("layer_fill_shared._default_runner", return_value=(reports, {"draft-1": root})):
                dest = root / "take"
                dest.mkdir()
                primary = run.run({"engine": "backdrop", "input": "src.png", "subject": "mark",
                                   "backdrop_colour": "lime green", "backdrop_edge": "draft"},
                                  dest, root.joinpath, None)
            self.assertTrue(primary.is_file())
            result = np.asarray(Image.open(primary))
            self.assertFalse(result[source[..., 3] == 0].any())
            doc = json.loads((dest / "cutout.json").read_text())
            self.assertEqual("CUDA OOM", doc["draft_failures"][0]["reason"])
            Image.new("RGBA", (48, 24), "white").save(root / "wrong.png")
            with self.assertRaisesRegex(ValueError, "different source picture"):
                plan.plan_notes({"engine": "backdrop", "input": "wrong.png",
                                 "backdrop_drafts": ["take/draft-1.png"]}, root.joinpath)

    def test_draw_budget_stays_on_gpu_with_cpu_refit(self):
        from job_fit import declarations

        draw = {"kind": "cutout", "engine": "backdrop", "input": "picture.png", "subject": "frog", "device": "cpu"}
        engine, vram, ram = declarations(draw, "comfy/klein")
        self.assertEqual(engine, "backdrop")
        self.assertGreaterEqual(vram, 12500)
        self.assertGreaterEqual(ram, 12288)
        saved = {**draw, "backdrop_drafts": ["draft.png"], "backdrop_edge": "draft"}
        self.assertEqual(declarations(saved, "cpu")[1], 0)
