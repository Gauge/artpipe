"""A part made of several named things: each is found for itself, joined into one outline, and none goes missing unsaid."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.segment import plan as seg_plan
from capabilities.segment import run as seg_run
import layer_discover
import segment

H, W = 80, 120
WHERE = {"ship": (10, 10, 70, 50), "anchor": (80, 40, 95, 75), "deck gun": (20, 15, 30, 25), "sea": (0, 30, 120, 80), "rust": (12, 40, 22, 48),
         "crate": (70, 10, 78, 30), "hull": (10, 10, 67, 50), "all crates": (68, 8, 82, 34)}


def area(name):
    x0, y0, x1, y1 = WHERE[name]
    mask = np.zeros((H, W), bool)
    mask[y0:y1, x0:x1] = True
    return mask


def finder(image, phrases):
    return [([.9, .8], [area("anchor"), area("rust")]) if ph == "iron" else ([.9], [area(ph)]) if ph in WHERE else ([], []) for ph in phrases]


class Things(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        rng = np.random.default_rng(2)
        Image.fromarray(rng.integers(0, 255, (H, W, 3), np.uint8)).save(self.dir / "in.png")

    def find(self, parts, **options):
        out = self.dir / "out"
        report = segment.segment_batch([{"image": str(self.dir / "in.png"), "out": str(out), "parts": parts}],
                                       clip_foreground="none", predictor=finder, **options)[0]
        return report, out

    def mask(self, out, name="subject"):
        return np.asarray(Image.open(out / f"masks/{name}.png")) > 127

    def test_every_named_thing_is_in_one_outline_and_has_its_own_finding(self):
        for options in ({}, {"overlap": "allow"}, {"mask_mode": "soft"}):
            with self.subTest(options):
                report, out = self.find({"subject": {"things": ["ship", "anchor"]}}, **options)
                np.testing.assert_array_equal(self.mask(out), area("ship") | area("anchor"))
                self.assertEqual((report["parts_requested"], report["parts_found"]), (1, 1))
                rows = report["parts"][0]["things"]
                self.assertEqual([(r["thing"], r["found"], r["box"]) for r in rows],
                                 [("ship", True, [10, 10, 70, 50]), ("anchor", True, [80, 40, 95, 75])])
                self.assertIsNone(seg_run.not_found({"subject": {"things": ["ship", "anchor"]}}, report, "sam3"))
                elements, _ = layer_discover.load_elements(out / "parts.json")
                self.assertEqual([e["name"] for e in elements], ["subject"])

    def test_what_stays_out_is_taken_away_unless_the_thing_lies_on_it(self):
        report, out = self.find({"subject": {"things": ["ship", "anchor"], "without": ["deck gun", "sea"]}})
        np.testing.assert_array_equal(self.mask(out), (area("ship") & ~area("deck gun")) | area("anchor"))
        taken = {r["thing"]: r["taken_px"] for r in report["parts"][0]["things"] if not r["belongs"]}
        self.assertEqual(taken, {"deck gun": 100, "sea": 0})

    def test_a_crack_between_two_things_closes_but_not_over_what_stays_out(self):
        _, out = self.find({"subject": {"things": ["hull", "crate"]}})       # three pixels lie between them
        mask = self.mask(out)
        self.assertTrue(mask[12:28, 67:70].all())
        self.assertFalse(mask[34:, 67:].any())
        WHERE["string"] = (67, 0, 70, 80)
        self.addCleanup(WHERE.pop, "string")
        _, out = self.find({"subject": {"things": ["hull", "crate"], "without": ["string"]}})
        self.assertFalse(self.mask(out)[:, 67:70].any())

    def test_the_thin_rest_of_a_crack_goes_too_and_a_real_opening_stays(self):
        left, right = np.zeros((90, 140), bool), np.zeros((90, 140), bool)
        left[10:80, 10:60] = right[10:80, 63:130] = True
        left[30:40, 58:60] = right[30:40, 63:64] = False        # the crack is six pixels wide here
        left[55:70, 42:60] = False                              # an opening at the crack
        closed = segment.close_cracks(left | right, [left, right])
        whole = segment._without_slivers(closed, closed & ~(left | right))
        self.assertTrue(whole[12:50, 50:70].all())
        self.assertFalse(whole[58:67, 45:56].any())

    def test_only_what_lies_in_the_named_part_of_the_picture_counts(self):
        report, out = self.find({"subject": {"things": ["ship", "iron"], "within": [0, 0, 75, 55]}})
        np.testing.assert_array_equal(self.mask(out), area("ship") | area("rust"))
        report, _ = self.find({"subject": {"things": ["ship", {"prompt": "iron", "within": [76, 30, 120, 80]}]}})
        self.assertEqual(report["parts"][0]["things"][1]["box"], [80, 40, 95, 75])
        report, _ = self.find({"subject": {"things": ["ship", "anchor"], "within": [0, 0, 75, 55]}})
        self.assertFalse(report["parts"][0]["things"][1]["found"])

    def test_the_same_things_under_both_names_are_told(self):
        parts = {"subject": {"things": ["crate"], "without": ["all crates"]}}
        _, out = self.find(parts)
        np.testing.assert_array_equal(self.mask(out), area("crate"))
        self.assertIn("covers most of 'crate'", seg_run.warnings({"parts": parts}, out)[0])

    def test_a_missing_thing_stops_the_step_and_is_named(self):
        parts = {"subject": {"things": ["ship", "chain"]}, "sea": "sea"}
        report, _ = self.find(parts)
        said = seg_run.not_found(parts, report, "sam3")
        self.assertIn("'chain' of subject", said)
        self.assertIn("found 'ship'", said)
        self.assertEqual([r["found"] for r in report["parts"][0]["things"]], [True, False])
        report, _ = self.find({"subject": {"things": ["chain", "mast"]}})
        self.assertFalse(report["parts"][0]["found"])
        self.assertIn("'chain' of subject, 'mast' of subject", seg_run.not_found({"subject": {}}, report, "sam3"))

    def test_a_missing_thing_that_should_stay_out_is_told_and_stops_nothing(self):
        parts = {"subject": {"things": ["ship"], "without": ["gull"]}}
        report, out = self.find(parts)
        self.assertIsNone(seg_run.not_found(parts, report, "sam3"))
        self.assertIn("'gull' was to be left out and was not found", seg_run.warnings({"parts": parts}, out)[0])

    def test_a_thing_found_again_under_the_second_name_is_not_taken_away(self):
        for again in ("ship", "hull"):
            parts = {"subject": {"things": ["ship", "anchor"], "without": [{"prompt": "x", "phrases": [again]}]}}
            _, out = self.find(parts)
            np.testing.assert_array_equal(self.mask(out), area("ship") | area("anchor"))
            self.assertIn("covers most of 'ship'", seg_run.warnings({"parts": parts}, out)[0])

    def test_a_larger_thing_is_taken_out_when_the_caller_says_it_lies_in_front(self):
        report, out = self.find({"subject": {"things": ["ship"], "without": ["sea"]}})
        np.testing.assert_array_equal(self.mask(out), area("ship"))
        self.assertIn('"in_front": true', seg_run.warnings({}, out)[0] if (out / "parts.json").is_file() else "")
        report, out = self.find({"subject": {"things": ["ship"], "without": [{"prompt": "sea", "in_front": True}]}})
        np.testing.assert_array_equal(self.mask(out), area("ship") & ~area("sea"))
        self.assertEqual(report["parts"][0]["things"][1]["taken_px"], int((area("ship") & area("sea")).sum()))
        with self.assertRaisesRegex(ValueError, "in_front"):
            segment.normalize_parts({"subject": {"things": [{"prompt": "ship", "in_front": True}]}})

    def test_each_thing_keeps_its_own_outline_on_disk(self):
        report, out = self.find({"subject": {"things": ["ship", "anchor"], "without": ["deck gun"]}})
        for row, want in zip(report["parts"][0]["things"], (area("ship") & ~area("deck gun"), area("anchor"), area("deck gun"))):
            np.testing.assert_array_equal(np.asarray(Image.open(out / row["mask"])) > 127, want)

    def test_parts_beside_a_joined_one_stay_as_they_are(self):
        with_group, out = self.find({"sea": "sea", "subject": {"things": ["ship", "anchor"], "stratum": "front"}, "rust": "rust"}, overlap="allow")
        self.assertEqual([p["name"] for p in with_group["parts"]], ["sea", "subject", "rust"])
        self.assertEqual(with_group["parts"][1]["stratum"], "front")
        for name in ("sea", "rust"):
            np.testing.assert_array_equal(self.mask(out, name), area(name))
        report, out = self.find({"subject": {"things": ["ship", "anchor"]}}, instances=True)
        self.assertEqual(len(report["parts"][0]["instances"]), 1)          # what the caller joined is one thing

    def test_several_phrases_say_that_they_are_one_thing(self):
        for parts, told in (({"subject": {"phrases": ["ship", "anchor"]}}, "'anchor' counted as other words"),
                            ({"subject": ["ship", "anchor"]}, "'anchor' counted as other words"),
                            ({"subject": "ship with anchor"}, "found only as 'ship'"),
                            ({"subject": {"prompt": "ship"}}, None), ({"subject": {"things": ["ship", "anchor"]}}, None)):
            with self.subTest(parts):
                _, out = self.find(parts)
                said = seg_run.warnings({"parts": parts}, out)
                self.assertEqual(len(said), bool(told))
                if told:
                    self.assertIn(told, said[0])

    def test_wrong_requests_are_told_before_the_run(self):
        for spec, told in (({"things": ["ship"], "box": [0, 0, 5, 5]}, "on one of its things"), ({"without": ["sea"]}, "needs `things`"),
                           ({"things": "ship"}, "must be a list"), ({"things": ["ship", "Ship"]}, "twice"),
                           ({"things": ["ship"], "without": ["ship"]}, "twice"), ({"things": ["ship"], "layer": "top"}, "integer"),
                           ({"things": [{"things": ["a"]}]}, "words or an object")):
            with self.subTest(spec), self.assertRaisesRegex(ValueError, told):
                seg_plan.validate({"input": "a.png", "parts": {"subject": spec}})
        with self.assertRaisesRegex(ValueError, "part of the picture alone"):
            seg_plan.validate({"input": "a.png", "engine": "grounded_sam2", "parts": {"a": {"prompt": "ship", "within": [0, 0, 9, 9]}}})
        with self.assertRaisesRegex(ValueError, "still image"):
            seg_plan.validate({"input": "a.png", "track": True, "engine": "sam3", "parts": {"subject": {"things": ["ship", "sea"]}}})
        seg_plan.validate({"input": "a.png", "parts": {"subject": {"things": ["ship", {"prompt": "anchor", "box": [1, 2, 9, 9]}], "without": ["sea"]}}})

    def test_the_words_of_a_thing_are_only_its_own(self):
        rows = segment.normalize_parts({"subject": {"things": ["ship", {"prompt": "anchor"}]}})
        self.assertEqual([r["phrases"] for r in rows], [["ship"], ["anchor"]])

    def test_duplicate_or_nested_things_do_not_close_their_own_holes(self):
        ring = np.zeros((120, 120), bool)
        ring[30:90, 30:90] = True
        ring[56:64, 56:64] = False                              # 8x8 real hole inside the ring
        dup = ring.copy()
        dup[30:32, 30:90] = False                               # slightly different duplicate find of the same thing
        out = segment.close_cracks(ring | dup, [ring, dup])
        self.assertFalse(out[56:64, 56:64].any())
        brooch = np.zeros((120, 120), bool)
        brooch[48:72, 48:56] = True                             # nested inside ring, right beside the hole
        out_nested = segment.close_cracks(ring | brooch, [ring, brooch])
        self.assertFalse(out_nested[56:64, 56:64].any())

    def test_real_gap_wider_than_reach_between_two_things_stays_open(self):
        hull = np.zeros((120, 120), bool)
        chain = np.zeros((120, 120), bool)
        hull[20:100, 10:50] = True                              # reach = 3 at 120px
        chain[20:100, 55:75] = True                             # 5px real gap (> reach=3)
        out = segment.close_cracks(hull | chain, [hull, chain])
        self.assertFalse(out[20:100, 50:55].any())

    def test_larger_without_partial_overlap_warns_accurately(self):
        WHERE["cup"] = (40, 30, 55, 50)                         # 300 px
        WHERE["hand"] = (50, 20, 80, 60)                        # 1200 px, overlaps 5x20 = 100 px (33% of cup)
        self.addCleanup(WHERE.pop, "cup")
        self.addCleanup(WHERE.pop, "hand")
        parts = {"subject": {"things": ["cup"], "without": ["hand"]}}
        report, out = self.find(parts)
        np.testing.assert_array_equal(self.mask(out), area("cup"))
        row = report["parts"][0]["things"][1]
        self.assertEqual(row["taken_px"], 0)
        self.assertEqual(row.get("larger_than"), ["cup"])
        said = seg_run.warnings({"parts": parts}, out)
        self.assertEqual(len(said), 1)
        self.assertIn("overlaps 'cup' but is larger", said[0])
        self.assertNotIn("does not touch", said[0])

    def test_soft_mode_zeroes_soft_tails_inside_without(self):
        out_dir = self.dir / "soft_out"
        WHERE["fringe_cut"] = (15, 10, 22, 16)                  # smaller than ship; extends onto ship's soft halo
        self.addCleanup(WHERE.pop, "fringe_cut")
        def soft_finder(image, phrases):
            res = []
            for ph in phrases:
                if ph == "ship":
                    m = area("ship").copy()
                    m[10:15, 15:22] = False
                    s = m.astype(np.float32)
                    s[10:15, 15:22] = 0.4
                    res.append(([0.9], [m], [s]))
                else:
                    m = area(ph)
                    res.append(([0.9], [m], [m.astype(np.float32)]))
            return res

        segment.segment_batch(
            [{"image": str(self.dir / "in.png"), "out": str(out_dir), "parts": {"subject": {"things": ["ship"], "without": ["fringe_cut"]}}}],
            clip_foreground="none", mask_mode="soft", predictor=soft_finder,
        )
        u8 = np.asarray(Image.open(out_dir / "masks/subject.png"))
        self.assertEqual(int(u8[10:15, 15:22].max()), 0)

    def test_not_found_reports_both_regular_and_joined_failures(self):
        parts = {"sky": "sky", "subject": {"things": ["ship", "chain"]}}
        report, _ = self.find(parts)
        said = seg_run.not_found(parts, report, "sam3")
        self.assertIn("'chain' of subject", said)
        self.assertIn("sky", said)

    def test_directory_video_input_with_things_fails_at_plan_time(self):
        frames = self.dir / "frames"
        frames.mkdir()
        with self.assertRaisesRegex(ValueError, "still image"):
            seg_plan.validate({"input": str(frames), "engine": "sam3", "parts": {"subject": {"things": ["ship", "anchor"]}}})
        self.assertIn("tracks.json", seg_plan.outputs({"input": str(frames), "parts": {"subject": "ship"}}))

    def test_within_is_validated_even_for_box_only_things(self):
        with self.assertRaisesRegex(ValueError, "box must be"):
            seg_plan.validate({"input": "a.png", "parts": {"subject": {"things": [{"box": [1, 2, 9, 9]}], "within": "bad"}}})
        with self.assertRaisesRegex(ValueError, "looked up by words"):
            seg_plan.validate({"input": "a.png", "parts": {"subject": {"things": [{"box": [1, 2, 9, 9]}], "within": [0, 0, 50, 50]}}})

    def test_empty_kept_thing_is_omitted_from_instances(self):
        WHERE["spot"] = (12, 40, 22, 48)                        # same box as rust
        self.addCleanup(WHERE.pop, "spot")
        report, _ = self.find({"subject": {"things": ["ship", "rust"], "without": ["spot"]}}, instances=True)
        self.assertEqual(len(report["parts"][0]["instances"]), 1)


if __name__ == "__main__":
    unittest.main()
