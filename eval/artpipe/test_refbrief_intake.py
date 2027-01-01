"""One-call reference intake (`./art brief intake`): note parsing, item picking, the whole flow without weights."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))

import numpy as np
from PIL import Image, ImageDraw

import refbrief
import refbrief_intake as RI
import test_refbrief as T


class NoteTests(unittest.TestCase):
    def test_roles_negation_only_and_hold_out(self):
        n = RI.note_roles("Style and render look only, not its pose")
        self.assertEqual((n["roles"], n["ignore"], n["only"]), (["art_style", "render_look"], ["pose"], True))
        n = RI.note_roles("take the outfit from this sheet; hold the side view out")
        self.assertEqual(n["roles"], ["accessories", "colours", "outfit"])
        self.assertEqual(n["hold_out"], ["side"])
        # "art" alone is not a style claim; "skin" and "hair" are their own roles.
        self.assertEqual(RI.note_roles("the art has the right skin and hair")["roles"], ["hair", "skin_tone"])

    def test_one_note_for_all_splits_by_sheet_and_other(self):
        refs = {"a": {"views": {"main": {}}, "source": "/x/a.png"}, "s": {"views": {"f": {}, "b": {}}, "source": "/x/s.png"}}
        out = RI._split_global("take the outfit from the sheet and the style from the other image", refs)
        self.assertIn("outfit", out["s"])
        self.assertIn("style", out["a"])

    def test_shared_note_without_a_named_image_applies_to_every_image(self):
        note = "Keep the blue colors"
        refs = {"a": {"source": "café.png"}, "b": {}}
        self.assertEqual(RI._split_global(note, refs), {"a": note, "b": note})
        self.assertEqual(RI._split_global("Use café.png for colors", refs),
                         {"a": "Use café.png for colors", "b": ""})

    def test_pair_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.png", Path(tmp) / "b.webp"
            for p in (a, b):
                Image.new("RGB", (4, 4)).save(p)
            self.assertEqual(refbrief.pair_args([str(a), "style", str(b)]), [(str(a), "style"), (str(b), "")])
            with self.assertRaises(ValueError):
                refbrief.pair_args(["style first"])
            # A missing image is named as missing, never taken as the previous image's note.
            with self.assertRaisesRegex(ValueError, "image not found: missing.png"):
                refbrief.pair_args([str(a), "missing.png"])


class PickTests(unittest.TestCase):
    def test_threshold_share_duplicates_and_dress(self):
        h = w = 100
        fg = np.ones((h, w), bool)

        def box(x0, y0, x1, y1):
            m = np.zeros((h, w), bool)
            m[y0:y1, x0:x1] = True
            return m

        found = {"shirt": box(20, 10, 80, 40), "vest": box(21, 10, 80, 40), "skirt": box(20, 40, 80, 60),
                 "dress": box(20, 10, 80, 60), "pants": box(30, 60, 70, 95), "hat": box(0, 0, 1, 1),
                 "cape": box(0, 0, 100, 90)}
        scores = {"shirt": 0.9, "vest": 0.7, "skirt": 0.8, "dress": 0.85, "pants": 0.3, "hat": 0.9, "cape": 0.9}
        got = RI.pick_items(found, scores, int(fg.sum()))
        self.assertEqual(got["outfit"], ["shirt", "skirt"])
        self.assertEqual(got["dropped"]["vest"], "same as shirt")
        self.assertIn("score", got["dropped"]["pants"])
        self.assertIn("share", got["dropped"]["hat"])
        self.assertIn("covers", got["dropped"]["cape"])
        self.assertIn("dress", got["dropped"])   # the union of a found top and skirt

    def test_small_accessories_and_props_are_kept(self):
        h = w = 1000
        fg = np.ones((h, w), bool)

        def box(x0, y0, x1, y1):
            m = np.zeros((h, w), bool)
            m[y0:y1, x0:x1] = True
            return m

        found = {"shirt": box(300, 200, 700, 500), "choker": box(450, 150, 550, 170),   # 0.2% of the figure
                 "held object": box(720, 300, 800, 600), "headwear": box(400, 0, 600, 100)}
        scores = {"shirt": 0.9, "choker": 0.8, "held object": 0.7, "headwear": 0.9}
        # Known-bad first: with the garment floor for every item the choker is dropped as too small.
        old = RI.MIN_SHARE_ACCESSORY
        try:
            RI.MIN_SHARE_ACCESSORY = RI.MIN_SHARE
            self.assertIn("share", RI.pick_items(found, scores, int(fg.sum()))["dropped"]["choker"])
        finally:
            RI.MIN_SHARE_ACCESSORY = old
        got = RI.pick_items(found, scores, int(fg.sum()))
        self.assertEqual(got["outfit"], ["shirt"])
        self.assertEqual(got["accessories"], ["choker", "held object"])   # hints are never items


def sweep_predictor(pil, phrases):
    """The test_refbrief stand-in plus nothing for every other vocabulary phrase."""
    return T.fake_predictor(pil, phrases)


class FlowTests(unittest.TestCase):
    def test_intake_resumes_missing_prepare_from_the_saved_note_and_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheet = root / "sheet.png"
            Image.fromarray(T.sheet_image()).save(sheet)
            folder = root / "brief"

            def unavailable(_image):
                raise OSError("fixture pose files missing")

            with self.assertRaisesRegex(OSError, "fixture pose files missing"):
                RI.intake(folder, [(str(sheet), "proportions only")],
                          predictor=sweep_predictor, pose_fn=unavailable)
            saved = refbrief.load(folder)["references"]["sheet"]
            sheet.unlink()
            result = RI.intake(folder, predictor=sweep_predictor, pose_fn=T.fake_pose())
            doc = refbrief.load(folder)
            self.assertTrue(result["ok"])
            self.assertEqual(doc["references"]["sheet"]["sha256"], saved["sha256"])
            self.assertTrue(doc["references"]["sheet"]["views"])
            self.assertEqual(doc["intake"]["notes"], {"sheet": "proportions only"})
            self.assertEqual({row["role"] for row in doc["roles"]}, {"proportions"})

    def test_shared_note_fills_in_only_images_without_a_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.fromarray(T.sheet_image())
            sheet, alternate = root / "sheet.png", root / "alternate.png"
            image.save(sheet)
            image.save(alternate)
            folder = root / "brief"
            RI.intake(folder, [(str(sheet), "outfit"), (str(alternate), "")],
                      note_all="lighting", predictor=sweep_predictor, pose_fn=T.fake_pose())
            notes = refbrief.load(folder)["intake"]["notes"]
            self.assertEqual(notes, {"sheet": "outfit", "alternate": "lighting"})

    def test_one_call_brief_needs_no_image_view_and_approves(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "sheet.png"
            Image.fromarray(T.sheet_image()).save(sheet)
            art = Path(tmp) / "art.png"
            im = Image.new("RGB", (200, 300), (255, 255, 255))
            T.figure(ImageDraw.Draw(im), 100, 20, 260, hair=(200, 60, 60))
            im.save(art)
            folder = Path(tmp) / "brief"
            out = RI.intake(folder, [(str(sheet), ""), (str(art), "")],
                            note_all="take the outfit from the sheet and the style from the other image",
                            predictor=sweep_predictor, pose_fn=T.fake_pose())
            self.assertLess(len(json.dumps(out).replace(tmp, "/tmp/brief-test")), 3000)      # however long the path of the test folder is
            self.assertEqual(out["cost"]["vlm_calls"], 0)
            # Role-dependent checks ran after the roles were set: the small style image is flagged.
            self.assertTrue(any(f.startswith("small") for f in out["refs"]["art"].get("flags", [])), out["refs"])
            self.assertEqual(out["cost"]["image_views_needed"], 0)
            doc = refbrief.load(folder)
            by = {(r["ref"], r["role"]) for r in doc["roles"]}
            self.assertIn(("art", "art_style"), by)
            self.assertNotIn(("sheet", "art_style"), by)
            self.assertIn(("sheet", "outfit"), by)
            outfit = next(r for r in doc["roles"] if r["role"] == "outfit")
            self.assertEqual(outfit["items"], ["shirt", "skirt"])      # from the sweep, not a note
            self.assertEqual(len(doc["answer_keys"]), 2)               # the sheet's other views are held out
            self.assertFalse([c for c in doc["conflicts"] if c["status"] == "open"])
            self.assertTrue(out["next"].startswith("./art brief approve"))
            style_text = next(c for c in out["choices"] if c["choice"].startswith("style text"))
            self.assertIn("none needed", style_text["default"])   # no vision call is needed for style
            # Review notes ride along with an approval; only --changes withholds it.
            done = refbrief.approve(folder, "agent", notes="licence unknown on both references")
            self.assertEqual(done["approval"]["status"], "approved")
            self.assertEqual(done["approval"]["notes"], "licence unknown on both references")
            self.assertTrue(all(r["status"] == "approved" for r in refbrief.load(folder)["roles"]
                                if r["status"] != "rejected"))
            # A second intake call on the same folder with images is refused; without images it re-measures.
            with self.assertRaises(ValueError):
                RI.intake(folder, [(str(art), "")], predictor=sweep_predictor, pose_fn=T.fake_pose())
            again = RI.intake(folder, predictor=sweep_predictor, pose_fn=T.fake_pose())
            self.assertEqual(again["refs"], out["refs"])


class UnnamedTests(unittest.TestCase):
    def test_uncovered_part_is_reported_with_place_hand_and_hint(self):
        fg = np.zeros((400, 200), bool)
        fg[20:380, 60:140] = True                 # the figure
        fg[120:230, 140:170] = True               # something held beside it, outside every item
        top = np.zeros_like(fg); top[80:200, 60:140] = True
        legs = np.zeros_like(fg); legs[200:380, 60:140] = True
        head = np.zeros_like(fg); head[20:80, 60:140] = True
        rgb = np.full((400, 200, 3), 200, np.uint8); rgb[120:230, 140:170] = (150, 90, 30)
        hint = np.zeros_like(fg); hint[110:240, 135:175] = True
        # Known-bad first: with the held part claimed too, nothing is left to report.
        whole = fg.copy()
        self.assertEqual(RI.unnamed_regions(fg, [top, legs, head, whole], rgb), [])
        got = RI.unnamed_regions(fg, [top, legs, head], rgb, hand_points=[(150, 170)],
                                 candidates={"held object": hint, "skirt": legs})
        self.assertEqual(len(got), 1)
        r = got[0]
        self.assertEqual(r["box"], [140, 120, 170, 230])
        self.assertEqual((r["where"], r["at_hand"], r["maybe"]), ("upper body", True, ["held object"]))
        self.assertEqual(r["colour"].lower(), "#965a1e")
        # A hole of backdrop colour enclosed by the figure is named as such.
        hole = RI.unnamed_regions(fg, [top, legs, head], np.full((400, 200, 3), 255, np.uint8),
                                  background=[255, 255, 255])
        self.assertEqual(hole[0]["maybe"], ["enclosed background"])
        self.assertEqual(RI.unnamed_regions(fg, [top, legs, head], rgb, background=[255, 255, 255])[0]["maybe"], [])


class ReadinessTests(unittest.TestCase):
    def test_doctor_job_brief_reports_files_and_the_start_command(self):
        from unittest import mock
        import element_masks
        import refpose

        with mock.patch.object(element_masks, "find_sam3_weights", return_value=Path("/w/sam3.safetensors")), \
                mock.patch.object(element_masks, "find_sam3_code", return_value=Path("/c")), \
                mock.patch.object(refpose, "find", side_effect=lambda n: Path("/m") / n):
            ok = RI.readiness()
        self.assertTrue(ok["ready"])
        self.assertTrue(ok["start"].startswith("./art brief intake DIR"))
        with mock.patch.object(element_masks, "find_sam3_weights", side_effect=FileNotFoundError("no sam3")), \
                mock.patch.object(element_masks, "find_sam3_code", return_value=Path("/c")), \
                mock.patch.object(refpose, "find", side_effect=lambda n: Path("/m") / n):
            bad = RI.readiness()
        self.assertFalse(bad["ready"])
        self.assertEqual(bad["missing"], ["sam3_weights"])
        self.assertIn("no sam3", bad["checks"]["sam3_weights"])


class IntakeRoutingContractTests(unittest.TestCase):
    def test_only_keeps_the_requested_roles_on_the_single_reference(self):
        doc = {"references": {"sketch": {"views": {"front": {"label": "front"}, "back": {"label": "back"}}}}}
        plan = RI.plan_roles(doc, {"sketch": "proportions only"})
        self.assertEqual([(row["role"], row["view"]) for row in plan["roles"]], [("proportions", "front")])

    def test_named_style_roles_dont_require_an_outfit_or_copy_style_to_other_references(self):
        refs = {
            "frontset": {"views": {"best": {"label": "front", "figure_score": .7},
                                   "rear": {"label": "back", "figure_score": .9},
                                   "side": {"label": "side", "figure_score": .8}}},
            "another": {"views": {"primary": {}}},
            "paint": {"views": {"primary": {"label": "front"}}},
        }
        notes = {"frontset": "use the outfit; hold the side view for grading",
                 "paint": "only art style and shading",
                 "another": "use rendering and lighting"}
        got = RI.plan_roles({"references": refs}, notes)
        self.assertEqual((got["design"], got["style"]), ("frontset", "paint"))
        self.assertEqual(got["answer_keys"], [
            {"ref": "frontset", "view": "side", "use": "grade generated views; never a generation input"},
        ])
        self.assertEqual(got["why"]["frontset/side"], "note: held out")
        mapped = {(row["ref"], row["view"], row["role"]): row for row in got["roles"]}
        self.assertNotIn(("another", None, "render_look"), mapped)
        self.assertEqual(mapped["another", None, "lighting"]["priority"], 1)
        self.assertEqual(got["why"]["frontset-outfit-rear"], "default: back of the outfit")
        self.assertEqual(mapped["frontset", "best", "face"]["priority"], 1)
        self.assertEqual(mapped["frontset", "best", "outfit"]["priority"], 1)
        self.assertEqual(mapped["paint", None, "art_style"]["id"], "paint-art_style")
        self.assertNotIn(("paint", None, "lighting"), mapped)

        single = {"illustration": {"views": {"main": {}}}, "model": {"views": {"main": {}}}}
        plan = RI.plan_roles({"references": single}, {"illustration": "drawn style", "model": "face"})
        self.assertEqual((plan["design"], plan["style"]), ("model", "illustration"))
        plain = {"sketch": {"views": {"main": {}}}, "alternate": {"views": {"main": {}}}}
        plan = RI.plan_roles({"references": plain}, {"sketch": "no outfit; proportions only"})
        self.assertNotIn(("sketch", "outfit"), {(entry["ref"], entry["role"]) for entry in plan["roles"]})

    def test_default_sheet_side_is_held_out_and_back_keeps_outfit(self):
        doc = {"references": {"sheet": {"views": {"front": {"label": "front"}, "back": {"label": "back"},
                                                 "side": {"label": "side"}}}}}
        plan = RI.plan_roles(doc, {"sheet": ""})
        self.assertEqual(plan["answer_keys"], [
            {"ref": "sheet", "view": "side", "use": "grade generated views; never a generation input"},
        ])
        self.assertEqual(plan["why"]["sheet/side"], "default: answer key (a sheet's side or extra view)")
        self.assertIn("sheet-outfit-back", plan["why"])
        plan = RI.plan_roles(doc, {"sheet": "outfit; hold the back for grading"})
        self.assertEqual([row["view"] for row in plan["answer_keys"]], ["back"])
        self.assertNotIn("sheet-outfit-back", plan["why"])
        del doc["references"]["sheet"]["views"]["side"]
        planned = RI.plan_roles(doc, {"sheet": "outfit"})
        roles = {r["id"]: r for r in planned["roles"]}
        self.assertIn("sheet-outfit-front", roles)
        self.assertIn("sheet-outfit-back", roles)

    def test_global_note_matches_named_files_sheet_and_later_unclaimed_images(self):
        refs = {"costume": {"source": "turns.png", "views": {"a": {}, "b": {}}},
                "style": {"source": "painting.png", "views": {"main": {}}},
                "portrait": {"source": "profile.png", "views": {"main": {}}}}
        split = RI._split_global("Use the sheet for outfit; take lighting from painting; remaining image for hair", refs)
        self.assertEqual(split, {"costume": "Use the sheet for outfit", "style": "take lighting from painting",
                                 "portrait": "remaining image for hair"})
        self.assertEqual(RI._split_global("lighting from painting; remaining for hair", refs),
                         {"costume": "", "style": "lighting from painting", "portrait": "remaining for hair"})
        self.assertEqual(RI.note_roles("linework with lighting"), {
            "roles": ["art_style", "lighting", "render_look"], "ignore": [], "only": False, "hold_out": [],
        })

    def test_dress_sweep_uses_the_top_and_skirt_superset_rule(self):
        import segment

        fake_result = {"kept": [], "scores": {}, "merged": {}, "dropped": {}, "masks": {}}
        with patch.object(segment, "sweep_vocabulary", return_value=fake_result) as sweep:
            result = RI.pick_items({}, {}, 50)
        self.assertEqual(sweep.call_args.kwargs["superset_exclusions"], [
            ("dress", ("skirt",), ("shirt", "vest", "jacket", "coat"), "top and skirt found"),
        ])
        self.assertEqual(result["outfit"], [])

    def test_doctor_and_progress_use_the_brief_contract(self):
        import element_masks
        import refpose

        with (patch.object(element_masks, "find_sam3_weights", return_value=Path("fixture.safetensors")),
              patch.object(element_masks, "find_sam3_code", return_value=Path("fixture-code")),
              patch.object(refpose, "find", side_effect=ValueError("file absent"))):
            desc = RI.readiness()
        self.assertEqual((desc["ok"], desc["job"], desc["ready"]), (True, "brief", False))
        self.assertEqual(desc["missing"], ["pose_detector", "pose_keypoints"])
        with patch("builtins.print") as progress:
            RI._progress("prepare", images=2)
        progress.assert_called_once_with('{"progress":"prepare","images":2}', file=sys.stderr, flush=True)


class IntakeEvidenceContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.folder = self.home / "brief"
        self.costume = self.home / "costume.png"
        self.style = self.home / "finish.png"
        Image.new("RGBA", (5, 4), (20, 40, 60, 255)).save(self.costume)
        Image.new("RGBA", (5, 4), (75, 95, 115, 255)).save(self.style)

    def prepare(self, folder, **kwargs):
        doc = refbrief.load(folder)
        for rid, ref in doc["references"].items():
            if rid == "costume":
                ref["views"] = {
                    "a": {"label": "front", "file": ref["file"], "figure_score": .91},
                    "b": {"label": "back", "file": "back.png", "figure_score": .61},
                    "c": {"label": "side", "file": ref["file"], "figure_score": .71},
                }
                image = Image.new("RGBA", (5, 4), (30, 40, 50, 255))
                image.putpixel((0, 0), (30, 40, 50, 128))
                image.save(folder / "back.png")
                ref["prepare"] = {"background": [255, 255, 255]}
            else:
                ref["views"] = {"main": {"label": "front", "file": ref["file"], "figure_score": .82}}
                ref["flags"] = [{"kind": "tiny", "severity": "warn", "view": "main"},
                                {"kind": "audit", "severity": "note"}]
        refbrief.save(folder, doc)
        return {"references": doc["references"]}

    def merge(self, folder):
        doc = refbrief.load(folder)
        doc["targets"] = {
            "costume-outfit-a": {"role": "outfit", "ref": "costume", "view": "a",
                                 "values": {"items": {"shirt": {"found": True}, "coat": {"found": False}}}},
            "costume-accessories-a": {"role": "accessories", "ref": "costume", "view": "a",
                                      "values": {"items": {"bag": {"found": True}}}},
        }
        doc["merged"] = {"palette": {"shirt": {"hex": "#123456"}},
                         "proportions": {"proportions": {"values": {"heads": 7.25}}}}
        doc["gaps"] = [{"what": "backdrop"}, {"what": "eyes"}, {"what": "eyes"}]
        doc["conflicts"] = [
            {"topic": "panel", "status": "open", "values": {"note": "coat", "costume-outfit-a": "shirt"}},
            {"topic": "closed", "status": "approved", "decision": "already chosen", "values": {"note": "old"}},
        ]
        refbrief.save(folder, doc)

    def test_one_call_batches_selected_views_then_saves_conflicts_and_complete_summary(self):
        import refbrief_steps as rs
        import setup_settings

        mask = np.ones((4, 5), dtype=bool)
        points = [(0, 0, 0.)] * 92
        points[9], points[10], points[91] = (2, 2, .3), (4, 1, .29), (3, 1, .7)
        region = {"box": [1, 1, 3, 3], "where": "upper body", "share": .2, "at_hand": True}

        def find(jobs, home, predictor, *, scores):
            self.assertEqual(home, self.folder)
            self.assertEqual(set(jobs), {("costume", "a"), ("costume", "b"), ("finish", "main")})
            for key in (("costume", "a"), ("costume", "b")):
                self.assertEqual(jobs[key][1]["face"], ["face"])
                self.assertEqual(jobs[key][1]["shirt"], ["shirt"])
                self.assertIn("headwear", jobs[key][1])
                scores[key] = {"shirt": .95}
            return {key: {"shirt": mask, "face": mask, "bag": mask}
                    for key in (("costume", "a"), ("costume", "b"))}

        def pick(found, scores, size, rgb, height):
            self.assertEqual((scores, size, height), ({"shirt": .95}, 20, 4))
            self.assertTrue(found["shirt"][0, 0])
            return {"outfit": ["shirt"] if rgb[0, 0, 0] == 20 else ["jacket"], "accessories": ["bag"],
                    "scores": scores, "merged": {}, "dropped": {}, "masks": {}}

        def unnamed(fg, claimed, rgb, hands, others, background):
            self.assertEqual((hands, rgb.shape), ([(2, 2), (3, 1)], (4, 5, 3)))
            self.assertEqual(background, [255, 255, 255])
            self.assertEqual((int(fg.sum()), len(claimed)), (20, 3 if rgb[0, 0, 0] == 20 else 2))
            return [region]

        cursor = iter((100., 102.556, 102.763))
        stderr = StringIO()
        with (patch.object(rs, "prepare", side_effect=self.prepare) as prepare,
              patch.object(rs, "run_masks", side_effect=find) as batch,
              patch.object(rs, "_load_pose", return_value=points),
              patch.object(rs, "extract") as extract,
              patch.object(RI, "pick_items", side_effect=pick),
              patch.object(RI, "unnamed_regions", side_effect=unnamed),
              patch.object(rs, "merge", side_effect=self.merge),
              patch.object(setup_settings, "complete", return_value=False),
              patch.object(RI.time, "time", side_effect=lambda: next(cursor)), redirect_stderr(stderr)):
            summary = RI.intake(self.folder, [(str(self.costume), "outfit; face"), (str(self.style), "style")],
                                note_all="ignore hair", ask=True, describe=True, approve="tester")
        self.assertEqual(prepare.call_args_list[0].kwargs, {"pose_fn": None, "ask": True})
        self.assertEqual(prepare.call_count, 2)
        batch.assert_called_once()
        self.assertTrue(extract.call_args.kwargs["describe"])
        self.assertEqual([json.loads(line)["progress"] for line in stderr.getvalue().splitlines()],
                         ["prepare", "sam3", "extract"])
        doc = refbrief.load(self.folder)
        self.assertEqual(doc["intake"]["note_all"], "ignore hair")
        self.assertEqual(doc["intake"]["notes"], {"costume": "outfit; face", "finish": "style"})
        self.assertEqual((doc["intake"]["items_from"], doc["intake"]["runs"], doc["intake"]["seconds"]),
                         ("SAM 3 sweep", 1, 2.6))
        self.assertEqual(doc["intake"]["items"]["costume/b"], {
            "scores": {"shirt": .95}, "merged": {}, "dropped": {},
        })
        roles = {r["id"]: r["items"] for r in doc["roles"]}
        self.assertEqual(roles["costume-outfit-b"], ["shirt"])
        self.assertEqual(roles["costume-accessories-a"], ["bag"])
        self.assertEqual(doc["conflicts"][0]["use"], "costume-outfit-a")
        self.assertEqual(doc["conflicts"][0]["decision"], "use costume-outfit-a")
        self.assertEqual(doc["conflicts"][0]["status"], "approved")
        self.assertEqual(doc["conflicts"][1]["decision"], "already chosen")
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["approval"], "approved")
        self.assertIsNone(summary["next"])
        self.assertEqual(summary["cost"], {"seconds": 2.8, "sam3_batches": 1, "vlm_calls": 7, "image_views_needed": 0})
        self.assertEqual(summary["refs"]["costume"]["views"], {
            "a (front)": ["accessories", "colours", "face", "outfit", "hair*", "skin_tone*", "proportions*",
                          "body_shape*", "pose*"],
            "b (back)": ["outfit*"],
            "c (side)": "answer key",
        })
        self.assertIn("lighting*", summary["refs"]["finish"]["views"]["main"])
        self.assertEqual(summary["refs"]["finish"]["flags"], ["tiny:main"])
        self.assertEqual(summary["items"], {"costume/a": ["shirt", "coat (not found)", "bag"]})
        self.assertEqual(summary["palette"], {"shirt": "#123456"})
        self.assertEqual(summary["heads_tall"], 7.25)
        self.assertEqual(summary["gaps"], ["backdrop", "eyes"])
        self.assertEqual(summary["unnamed"], {"costume/a": [region], "costume/b": [region]})
        self.assertEqual(summary["conflicts"][0], {
            "topic": "panel", "values": {"note": "coat", "costume-outfit-a": "shirt"},
            "default": "use costume-outfit-a", "change": refbrief.command("decide", self.folder, "panel", "--use", "SOURCE", "--reason", "TEXT"),
        })
        self.assertEqual(summary["after_a_change"], refbrief.command("intake", self.folder))
        choices = {c["choice"]: c for c in summary["choices"]}
        self.assertEqual(choices["style source (one image only)"]["default"], "finish")
        self.assertEqual(choices["design source (outfit, colours, body)"]["default"], "costume")
        self.assertEqual(choices["board image (humans only)"]["change"], refbrief.command("board", self.folder, "--out", str(self.folder / "board")))
        self.assertEqual(choices["answer keys"]["default"], ["costume/c"])
        self.assertEqual(choices["style text (art style, rendering, lighting words)"]["change"],
                         refbrief.command("extract", self.folder, "--ref", "STYLE_REF", "--describe"))
        self.assertEqual(choices["unnamed regions (figure parts no item covers)"]["after_change"], refbrief.command("intake", self.folder))
        del doc["references"]["costume"]["views"]["c"]
        doc["answer_keys"] = []
        with patch.object(refbrief, "load", return_value=doc):
            two_view = RI.summary(self.folder)
        self.assertEqual(set(two_view["refs"]["costume"]["views"]), {"a (front)", "b (back)"})
        self.assertEqual(two_view["items"], {"costume/a": ["shirt", "coat (not found)", "bag"]})

    def test_explicit_items_reach_only_the_selected_design_roles(self):
        import refbrief_steps as rs

        with (patch.object(rs, "prepare", side_effect=self.prepare),
              patch.object(rs, "run_masks", return_value={}),
              patch.object(rs, "_load_pose", return_value=[]),
              patch.object(rs, "extract"), patch.object(rs, "merge"),
              patch.object(RI, "unnamed_regions", return_value=[]), redirect_stderr(StringIO())):
            summary = RI.intake(self.folder, [(str(self.style), "")],
                                items=["vest", "bag"], note_all="")
        doc = refbrief.load(self.folder)
        self.assertEqual(doc["references"]["finish"]["note"], "no note: roles by default")
        self.assertEqual(doc["intake"]["items_from"], "--items")
        items = {r["role"]: r["items"] for r in doc["roles"]}
        self.assertEqual((items["outfit"], items["accessories"], items["colours"]), (["vest"], ["bag"], ["vest"]))
        self.assertEqual(items["art_style"], [])
        self.assertEqual(doc["intake"]["why"]["finish-art_style"], "default: style source")
        self.assertEqual(next(r for r in doc["roles"] if r["role"] == "art_style")["priority"], 1)
        self.assertEqual(summary["refs"]["finish"]["views"]["main"][0], "art_style*")
        doc["targets"] = {"finish-outfit": {"role": "outfit", "ref": "finish", "view": "main",
                                           "values": {"items": {"vest": {"found": True}}}}}
        with patch.object(refbrief, "load", return_value=doc):
            single_view = RI.summary(self.folder)
        self.assertEqual(single_view["items"], {"finish": ["vest"]})


if __name__ == "__main__":
    unittest.main()
