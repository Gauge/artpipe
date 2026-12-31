"""Fast, generic offline tests for per-character set registries, policy gates, replay checks and sheets."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import main
import set_registry
import sheet


def make_figure(path: Path, size=(120, 180), fg=(40, 140, 210), bg=(200, 200, 200)) -> Path:
    img = Image.new("RGB", size, bg)
    w, h = size
    box = (w // 4, h // 6, 3 * w // 4, 5 * h // 6)
    img.paste(Image.new("RGB", (box[2] - box[0], box[3] - box[1]), fg), (box[0], box[1]))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "PNG")
    return path


def make_recipe(path: Path, input_img: Path, *, seed=17, prompt="keep subject") -> Path:
    job = {
        "steps": [
            {
                "id": "turn",
                "kind": "edit",
                "input": str(input_img),
                "prompt": prompt,
                "seed": seed,
            }
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
    return path


def saturated_pixels(img: Image.Image, box) -> int:
    x0, y0, x1, y1 = box
    crop = img.crop((x0 + 12, y0 + 12, x1 - 12, y1 - 12)).convert("HSV")
    return sum(1 for s in crop.getchannel("S").tobytes() if s > 90)


class SetRegistryTests(unittest.TestCase):
    def setUp(self):
        tmp_base = ROOT / "data/artpipe/tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        td = tempfile.TemporaryDirectory(dir=tmp_base)
        self.addCleanup(td.cleanup)
        self.tmp = Path(td.name)
        self.work = self.tmp / "private_worker"
        self.reg = self.tmp / "shared_registry"
        self.src = make_figure(self.work / "source.png", (100, 160), fg=(50, 150, 90))
        self.img1 = make_figure(self.work / "view_front_v1.png", (120, 180), fg=(35, 120, 220))
        self.img2 = make_figure(self.work / "view_front_v2.png", (120, 180), fg=(220, 90, 45))
        self.rec1 = make_recipe(self.work / "front_v1.json", self.src, seed=21)
        self.rec2 = make_recipe(self.work / "front_v2.json", self.src, seed=22)
        set_registry.init(self.reg, name="hero_set", title="Hero reference set", source_image=str(self.src))

    def test_accept_policy_refuses_known_bad_cases_first(self):
        # 1. Missing recipe file -> refused
        set_registry.add_candidate(
            self.reg,
            "view_front",
            image=str(self.img1),
            gate={"passed": True},
            reviews=[
                {"reviewer": "r1", "type": "blind_vlm", "score": 9.0},
                {"reviewer": "r2", "type": "blind_vlm", "score": 8.5},
            ],
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        with self.assertRaisesRegex(ValueError, "missing recipe"):
            set_registry.accept_candidate(
                self.reg, "view_front", checkout=ROOT, home=self.tmp, validate_fn=main.validate
            )

        # 2. Invalid/unrunnable recipe -> refused
        bad_rec = self.work / "bad_job.json"
        bad_rec.write_text(json.dumps({"steps": [{"id": "x", "kind": "edit", "input": "missing_file.png", "prompt": "p"}]}))
        with self.assertRaisesRegex(ValueError, "not rerunnable"):
            set_registry.accept_candidate(
                self.reg,
                "view_front",
                recipe_file=str(bad_rec),
                checkout=ROOT,
                home=self.tmp,
                validate_fn=main.validate,
            )

        # 3. Failing gate -> cannot attach blind review, and accept is refused
        set_registry.add_candidate(
            self.reg,
            "view_side",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            gate={"passed": False, "summary": "pose_body fail"},
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        with self.assertRaisesRegex(ValueError, "gate fail"):
            set_registry.add_review(
                self.reg, "view_side", reviewer="r1", review_type="blind_vlm", score=9.0
            )
        with self.assertRaisesRegex(ValueError, "passing gate"):
            set_registry.accept_candidate(
                self.reg, "view_side", checkout=ROOT, home=self.tmp, validate_fn=main.validate
            )

        # 4. Self-review + single blind review, or one blind review < 8.0 -> refused
        set_registry.add_candidate(
            self.reg,
            "view_back",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            gate={"passed": True},
            reviews=[
                {"reviewer": "author", "type": "self", "score": 10.0},
                {"reviewer": "r1", "type": "blind_vlm", "score": 8.5},
            ],
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        with self.assertRaisesRegex(ValueError, "at least 2 blind reviews"):
            set_registry.accept_candidate(
                self.reg, "view_back", checkout=ROOT, home=self.tmp, validate_fn=main.validate
            )
        set_registry.add_review(self.reg, "view_back", reviewer="r2", review_type="blind_vlm", score=7.0)
        with self.assertRaisesRegex(ValueError, "score >= 8.0"):
            set_registry.accept_candidate(
                self.reg, "view_back", checkout=ROOT, home=self.tmp, validate_fn=main.validate
            )

        # 5. Valid recipe + gate pass + two blind reviews >= 8.0 -> accepted, self-contained after worker dir deletion
        set_registry.add_candidate(
            self.reg,
            "view_ok",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            runs=["20261217T010101Z-aaaaaaaa"],
            gate={"passed": True, "checks": {"identity": 0.96}},
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        set_registry.add_review(self.reg, "view_ok", reviewer="r1", review_type="blind_vlm", score=8.0, control_score=2.0)
        set_registry.add_review(self.reg, "view_ok", reviewer="r2", review_type="blind_vlm", score=9.0, control_score=3.0)
        shutil.rmtree(self.work)  # Private worktree removed; registry bundled inputs must still validate!
        accepted = set_registry.accept_candidate(
            self.reg, "view_ok", checkout=ROOT, home=self.tmp, validate_fn=main.validate
        )
        self.assertTrue(accepted["ok"] and accepted["rebuildable"])
        self.assertTrue((self.reg / accepted["image"]).is_file())
        self.assertTrue((self.reg / accepted["recipe"]).is_file())

    def test_policy_cannot_be_switched_off_in_the_registry_file(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            set_registry.init(self.tmp / "noreview", name="x", min_blind_reviews=0)
        path = self.reg / "registry.json"
        doc = json.loads(path.read_text())
        doc["policy"].update(require_recipe=False, require_gate=False, min_blind_reviews=0)
        path.write_text(json.dumps(doc))
        set_registry.add_candidate(self.reg, "view_front", image=str(self.img1), checkout=ROOT,
                                   home=self.tmp, validate_fn=main.validate)
        with self.assertRaisesRegex(ValueError, "missing recipe"):
            set_registry.accept_candidate(self.reg, "view_front", checkout=ROOT, home=self.tmp,
                                          validate_fn=main.validate)
        with self.assertRaisesRegex(ValueError, "passing gate"):
            set_registry.accept_candidate(self.reg, "view_front", recipe_file=str(self.rec1), checkout=ROOT,
                                          home=self.tmp, validate_fn=main.validate)
        with self.assertRaisesRegex(ValueError, "at least 1 blind review"):
            set_registry.accept_candidate(self.reg, "view_front", recipe_file=str(self.rec1), gate={"passed": True},
                                          checkout=ROOT,
                                          home=self.tmp, validate_fn=main.validate)

    def test_history_archives_replaced_images_without_deletion(self):
        reviews_ok = [
            {"reviewer": "r1", "type": "blind_vlm", "score": 8.5},
            {"reviewer": "r2", "type": "blind_vlm", "score": 9.0},
        ]
        set_registry.add_candidate(
            self.reg,
            "view_front",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            gate={"passed": True},
            reviews=reviews_ok,
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        set_registry.accept_candidate(self.reg, "view_front", checkout=ROOT, home=self.tmp, validate_fn=main.validate)
        v1_sha = set_registry.sha256_file(self.img1)

        # Stage a candidate and reject it: accepted v1 remains active and rejected candidate is archived
        bad_img = make_figure(self.work / "bad.png", (120, 180), fg=(10, 10, 10))
        set_registry.add_candidate(self.reg, "view_front", image=str(bad_img), checkout=ROOT, home=self.tmp)
        set_registry.reject_candidate(self.reg, "view_front", reason="blurry hands")
        slot = set_registry.status_report(self.reg, slot="view_front")["slot"]
        self.assertEqual(slot["status"], "accepted")
        self.assertEqual(slot["sha256"], v1_sha)
        self.assertEqual(len(slot["archive"]), 1)
        self.assertTrue((self.reg / slot["archive"][0]["image"]).is_file())

        # Stage and accept v2: v1 moves into archive and stays intact on disk
        set_registry.add_candidate(
            self.reg,
            "view_front",
            image=str(self.img2),
            recipe_file=str(self.rec2),
            gate={"passed": True},
            reviews=reviews_ok,
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        set_registry.accept_candidate(self.reg, "view_front", checkout=ROOT, home=self.tmp, validate_fn=main.validate)
        slot = set_registry.status_report(self.reg, slot="view_front")["slot"]
        self.assertEqual(slot["sha256"], set_registry.sha256_file(self.img2))
        self.assertEqual(len(slot["archive"]), 2)
        archived_v1 = slot["archive"][1]
        self.assertEqual(archived_v1["reason"], "replaced_accepted")
        self.assertEqual(archived_v1["sha256"], v1_sha)
        self.assertEqual(set_registry.sha256_file(self.reg / archived_v1["image"]), v1_sha)
        self.assertTrue((self.reg / archived_v1["recipe"]["file"]).is_file())

    def test_import_marks_items_without_rerunnable_recipe_and_parses_gate_report(self):
        gate_doc = {
            "summary": {"pose_a": {"accepted": True, "candidate": 0, "reasons": None}},
            "results": {"pose_a": [{"candidate": 0, "checks": {"pose_body": {"ok": True, "value": 0.01}}}]},
        }
        gate_path = self.work / "gate.json"
        gate_path.write_text(json.dumps(gate_doc))
        imp = set_registry.import_slot(
            self.reg,
            "pose_a",
            image=str(self.img1),
            runs=["20261217T020202Z-bbbbbbbb"],
            seeds=[3],
            edits=["manual local touch-up script"],
            gate=str(gate_path),
            reviews=[{"reviewer": "panel", "type": "blind_agent", "score": 8.2}],
            group="poses",
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        self.assertFalse(imp["rebuildable"])
        self.assertEqual(imp["status_detail"], "accepted, not rebuildable")

        rebuilt = set_registry.import_slot(
            self.reg,
            "expr_calm",
            image=str(self.img2),
            recipe_file=str(self.rec2),
            gate={"passed": True},
            reviews=[{"reviewer": "panel", "type": "blind_agent", "score": 8.75}],
            group="expressions",
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        self.assertTrue(rebuilt["rebuildable"])
        self.assertEqual(rebuilt["status_detail"], "accepted")

        summary = set_registry.status_report(self.reg)
        self.assertEqual(summary["counts"]["accepted"], 2)
        self.assertEqual(summary["counts"]["accepted_rebuildable"], 1)
        self.assertEqual(summary["counts"]["accepted_not_rebuildable"], 1)

    def test_brief_inputs_keep_the_files_their_brief_points_to(self):
        # A brief names its references, prepared views and masks relative to
        # its own folder. Bundling or staging brief.json alone breaks them.
        folder = self.work / "intake"
        make_figure(folder / "references/art.png")
        make_figure(folder / "extract/art/mask_hat.png")
        make_figure(folder / "accuracy/unused.png")
        (folder / "brief.json").write_text(json.dumps({
            "schema": "artpipe.character_brief/1", "name": "hero", "note": "Take the outfit. " * 30,
            "references": {"art": {"file": "references/art.png",
                                   "roles": [{"files": {"mask:hat": "extract/art/mask_hat.png"}}]}},
        }))
        recipe = self.work / "refset.json"
        recipe.write_text(json.dumps({"steps": [{
            "kind": "refset", "id": "views", "input": str(self.src),
            "brief": str(folder / "brief.json"), "images": ["body_front"], "seed": 5}]}))
        set_registry.import_slot(self.reg, "body_front", image=str(self.img1), recipe_file=str(recipe),
                                 gate={"passed": True}, checkout=ROOT, home=self.tmp)
        entry = set_registry.status_report(self.reg, slot="body_front")["slot"]
        bundled = json.loads((self.reg / entry["recipe"]["file"]).read_text())
        brief = self.reg / bundled["steps"][0]["brief"]
        self.assertEqual(brief.name, "brief.json")
        for rel in ("references/art.png", "extract/art/mask_hat.png"):
            self.assertTrue((brief.parent / rel).is_file(), rel)
        self.assertFalse((brief.parent / "accuracy/unused.png").exists())

        seen = {}

        def runner(doc, *, priority=0, timeout=None):
            staged = ROOT / doc["steps"][0]["brief"]
            seen["files"] = [(staged.parent / rel).is_file()
                             for rel in ("brief.json", "references/art.png", "extract/art/mask_hat.png")]
            return {"ok": False, "error": "stop after staging"}

        set_registry.replay_slot(self.reg, "body_front", run_fn=runner, checkout=ROOT, home=self.tmp)
        self.assertEqual(seen["files"], [True, True, True])

    def test_replay_measures_final_pixels_and_fails_known_bad_first(self):
        # Known-bad pixel comparison: wrong colours and wrong dimensions fail first
        wrong_color = make_figure(self.work / "wrong_color.png", (120, 180), fg=(240, 20, 20), bg=(40, 40, 40))
        wrong_size = make_figure(self.work / "wrong_size.png", (80, 120), fg=(35, 120, 220))
        bad1 = set_registry.compare_images(self.img1, wrong_color, max_mae=8.0)
        self.assertFalse(bad1["rebuilds"])
        self.assertGreater(bad1["mae"], 50.0)
        bad2 = set_registry.compare_images(self.img1, wrong_size, max_mae=8.0)
        self.assertFalse(bad2["rebuilds"])
        self.assertFalse(bad2["size_match"])

        # Non-rebuildable slot records rebuilds=False without calling runner
        set_registry.import_slot(
            self.reg, "manual_pose", image=str(self.img1), edits=["hand script"], checkout=ROOT, home=self.tmp
        )
        no_rec = set_registry.replay_slot(
            self.reg, "manual_pose", run_fn=lambda *a, **k: self.fail("must not run"), checkout=ROOT, home=self.tmp
        )
        self.assertFalse(no_rec["ran"])
        self.assertFalse(no_rec["rebuilds"])

        # Rebuildable slot: test known-bad runner output failing, then faithful rebuild passing
        set_registry.import_slot(
            self.reg,
            "view_front",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            gate={"passed": True},
            reviews=[{"reviewer": "r1", "type": "blind_vlm", "score": 8.5}],
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )

        def make_fake_runner(source_image: Path):
            def runner(doc, *, priority=0, timeout=None):
                run_dir = self.tmp / "output/artpipe/20261217T030303Z-12345678"
                step_id = doc["steps"][-1]["id"]
                out_file = run_dir / step_id / "pass-01.png"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_image, out_file)
                manifest = run_dir / "manifest.json"
                manifest.write_text(json.dumps({"id": run_dir.name, "state": "ok"}))
                return {
                    "ok": True,
                    "manifest": f"output/artpipe/{run_dir.name}/manifest.json",
                    "results": {step_id: f"output/artpipe/{run_dir.name}/{step_id}/pass-01.png"},
                }
            return runner

        failed_rep = set_registry.replay_slot(
            self.reg, "view_front", run_fn=make_fake_runner(wrong_color), checkout=ROOT, home=self.tmp, priority=1
        )
        self.assertTrue(failed_rep["ran"])
        self.assertFalse(failed_rep["rebuilds"])

        good_rep = set_registry.replay_slot(
            self.reg, "view_front", run_fn=make_fake_runner(self.img1), checkout=ROOT, home=self.tmp, priority=1
        )
        self.assertTrue(good_rep["rebuilds"])
        self.assertTrue(good_rep["exact_pixels"])
        self.assertEqual(good_rep["mae"], 0.0)
        slot = set_registry.status_report(self.reg, slot="view_front")["slot"]
        self.assertTrue(slot["replay"]["rebuilds"])

    def test_art_sheet_renders_registry_directly_and_keeps_unaccepted_slots_empty(self):
        set_registry.import_slot(
            self.reg,
            "view_000",
            image=str(self.img1),
            recipe_file=str(self.rec1),
            gate={"passed": True},
            reviews=[
                {"reviewer": "r1", "type": "blind_vlm", "score": 9.0},
                {"reviewer": "r2", "type": "blind_vlm", "score": 9.0},
            ],
            group="turnaround",
            label="0 deg front",
            checkout=ROOT,
            home=self.tmp,
            validate_fn=main.validate,
        )
        set_registry.add_candidate(
            self.reg,
            "view_135",
            image=str(self.img2),
            gate={"passed": True},
            reviews=[{"reviewer": "r1", "type": "blind_vlm", "score": 6.0}],
            group="turnaround",
            label="135 deg back-3q",
            checkout=ROOT,
            home=self.tmp,
        )

        out_dir = self.tmp / "checkpoints/C1-reg"
        buf = io.StringIO()
        with (
            mock.patch.object(main, "OUT", self.tmp / "output/artpipe"),
            mock.patch.object(sys, "argv", ["art", "sheet", str(self.reg), "--out", str(out_dir)]),
            contextlib.redirect_stdout(buf),
        ):
            rc = main.cli()
        self.assertEqual(rc, 0, buf.getvalue())
        res = json.loads(buf.getvalue())
        self.assertTrue((out_dir / "latest.png").is_file())
        rendered = Image.open(res["png"]).convert("RGB")
        meta = json.loads(Path(res["report"]).read_text(encoding="utf-8"))
        cells = {(c["row"], c["column"]): c for c in meta["cells"]}

        # Row 0 is Source reference; Row 1 is turnaround: col 0 accepted (figure drawn), col 1 candidate (empty!)
        self.assertFalse(cells[(1, 0)]["empty"])
        self.assertGreater(saturated_pixels(rendered, cells[(1, 0)]["box"]), 400)
        self.assertTrue(cells[(1, 1)]["empty"])
        self.assertEqual(saturated_pixels(rendered, cells[(1, 1)]["box"]), 0)
        self.assertIn("candidate", cells[(1, 1)]["reason"])

        # Journey layout `from` pointing at registry folder imports the best accepted row
        journey = {
            "title": "Journey",
            "columns": ["Slot 1", "Slot 2"],
            "rows": [{"label": "C1 Set", "from": str(self.reg)}],
        }
        j_res = sheet.build(journey, self.tmp / "journey.png", self.tmp, roots=[self.tmp])
        j_cells = {(c["row"], c["column"]): c for c in json.loads(Path(j_res["report"]).read_text())["cells"]}
        self.assertFalse(j_cells[(0, 0)]["empty"])
        self.assertTrue(j_cells[(0, 1)]["empty"])

    def test_cli_set_commands_and_describe(self):
        cli_reg = self.tmp / "cli_set"

        def call_cli(*argv, ok=True):
            buf = io.StringIO()
            with (
                mock.patch.object(main, "OUT", self.tmp / "output/artpipe"),
                mock.patch.object(sys, "argv", ["art", *argv]),
                contextlib.redirect_stdout(buf),
            ):
                code = main.cli()
            self.assertEqual(code, 0 if ok else 1, buf.getvalue())
            return json.loads(buf.getvalue())

        desc = call_cli("describe", "set")
        self.assertEqual(desc["schema"], set_registry.SCHEMA)
        call_cli("set", "init", str(cli_reg), "--name", "cast_a")
        call_cli(
            "set", "add", str(cli_reg), "head_front",
            "--image", str(self.img1),
            "--recipe", str(self.rec1),
            "--gate", '{"passed":true}',
            "--group", "heads",
        )
        call_cli("set", "review", str(cli_reg), "head_front", "--reviewer", "v1", "--type", "vlm", "--score", "8.5")
        call_cli("set", "accept", str(cli_reg), "head_front", ok=False)  # Still only 1 review
        call_cli("set", "review", str(cli_reg), "head_front", "--reviewer", "v2", "--type", "vlm", "--score", "9.0")
        acc = call_cli("set", "accept", str(cli_reg), "head_front")
        self.assertEqual(acc["status"], "accepted")
        st = call_cli("set", "status", str(cli_reg))
        self.assertEqual(st["counts"]["accepted_rebuildable"], 1)
        sh = call_cli("set", "sheet", str(cli_reg), "--out", str(self.tmp / "cli_sheet.png"))
        self.assertEqual(sh["empty"], 0)


class RegistryRecordContractTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.checkout = self.home / "checkout"
        self.reg = self.home / "collection"
        self.source = make_figure(self.home / "sources/main copy.png", (12, 18))
        self.recipe = make_recipe(self.home / "sources/recipe.json", self.source, seed=29)
        self.rev_a = {"reviewer": "one", "type": "human", "score": 8.125, "passed": True}
        self.rev_b = {"reviewer": "two", "type": "human", "score": 9.5}
        set_registry.init(self.reg, name="samples", min_blind_reviews=1)

    def test_load_checks_schema_and_reinitialization_updates_caption_and_policy(self):
        deep = self.home / "parent" / "subfolder" / "deep"
        self.assertTrue(set_registry.init(deep)["ok"])
        self.assertEqual(set_registry.load(deep)[2]["slots"], {})
        bad = self.home / "other.json"
        bad.write_text(json.dumps({"schema": "different", "slots": {}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Expected schema artpipe.set_registry.v1"):
            set_registry.load(bad)
        self.assertFalse(set_registry.is_registry({"schema": None}))
        self.assertFalse(set_registry.is_registry("registry"))
        self.assertEqual(set_registry.init(self.reg, min_blind_reviews=1)["policy"], {
            "min_score": 8.0, "min_blind_reviews": 1, "require_recipe": True, "require_gate": True,
        })

        path = self.home / "tall.tif"
        Image.new("RGB", (2, 4), "red").save(path)
        set_registry.init(self.reg, source_image=str(path))
        set_registry.init(self.reg, source_caption="A source")
        _, _, doc = set_registry.load(self.reg)
        self.assertEqual(doc["source"]["caption"], "A source")
        self.assertEqual((doc["source"]["image"], doc["source"]["size"]), ("inputs/source.tif", [2, 4]))
        image = self.home / "narrow.png"
        Image.new("RGB", (1, 3)).save(image)
        with mock.patch.object(Image, "open", side_effect=AssertionError("the PNG header supplies its size")):
            self.assertEqual(set_registry._image_size(image), [1, 3])

    def test_review_and_gate_normalization_keep_evidence_values(self):
        with self.assertRaisesRegex(ValueError, "Expected review as a JSON object"):
            set_registry.parse_review("[]")
        review = set_registry.parse_review(
            {"reviewer": " Reviewer ", "type": "human", "score": 8.123456, "control_score": 1.23456,
             "passed": True, "note": " local note "},
        )
        self.assertEqual(review, {"reviewer": "Reviewer", "type": "human", "blind": True, "score": 8.1235,
                                  "control_score": 1.2346, "passed": True, "note": "local note"})
        self.assertFalse(set_registry.parse_review(dict(self.rev_a, type="SELF", blind=True))["blind"])
        self.assertNotIn("passed", set_registry.parse_review(dict(self.rev_a, passed=None)))

        self.assertEqual(set_registry.parse_gate({"ok": False, "agree": {"shape": False}}), {
            "passed": False, "summary": "fail", "checks": {"shape": False},
        })
        self.assertEqual(set_registry.parse_gate({"pass": True, "checks": {"shape": .92}}), {
            "passed": True, "summary": "pass", "checks": {"shape": .92},
        })
        report = {"summary": {"front": {"accepted": True, "candidate": 3}},
                  "results": {"front": [{"candidate": 0, "checks": {"unused": False}},
                                        {"candidate": 3, "checks": {"color": {"ok": True, "value": 2},
                                                                     "pose": {"ok": True}, "visible": 1}}]}}
        self.assertEqual(set_registry.parse_gate(report, "front"), {
            "passed": True, "summary": "pass", "checks": {"color": {"ok": True, "value": 2}, "pose": True, "visible": 1},
            "key": "front",
        })

    def test_stage_validation_rejects_bad_paths_and_preserves_artpipe_output_references(self):
        options = {"reg_dir": self.reg, "checkout": self.checkout, "home": self.home}
        invalid = [
            ({}, "expected a job with non-empty steps"),
            ({"steps": [{}]}, "step missing kind"),
            ({"steps": [{"id": "ink", "kind": "edit", "input": 17, "seed": 29}]},
             "expected path string for input"),
            ({"steps": [{"id": "ink", "kind": "edit", "input": "absent.png"}]}, "missing input file absent.png"),
        ]
        for job, error in invalid:
            with mock.patch.object(set_registry.steer, "expand", return_value=job):
                validate = mock.Mock()
                result = set_registry._stage_and_validate_job(job, **options, validate_fn=validate)
            self.assertEqual(result[:2], (False, error))
            validate.assert_not_called()

        def stage_validator(job):
            self.assertEqual(job["steps"][0]["input"], "output/artpipe/run/original.png")
            raise ValueError("validation failed")

        job = {"steps": [{"id": "ink", "kind": "edit", "input": "output/artpipe/run/original.png", "seed": 29}]}
        self.assertEqual(set_registry._stage_and_validate_job(job, **options, validate_fn=stage_validator),
                         (False, "validation failed", [29]))

    def test_recipe_bundling_and_staging_handle_existing_runs_and_copy_fallback(self):
        options = {"reg_dir": self.reg, "checkout": self.checkout, "home": self.home, "validate_fn": None}
        with self.assertRaisesRegex(FileNotFoundError, "Recipe file not found"):
            set_registry._bundle_recipe_file(self.home / "absent.json", dest_rel="recipes/not-found.json", **options)
        existing = make_figure(self.home / "output/artpipe/known/asset/final.png")
        recipe = make_recipe(self.home / "sources/ready.json", existing)
        document, ok, error, seeds = set_registry._bundle_recipe_file(recipe, dest_rel="recipes/ready.json", **options)
        self.assertEqual((ok, error, seeds), (True, None, [17]))
        self.assertEqual(document["steps"][0]["input"], "output/artpipe/known/asset/final.png")
        self.assertEqual(json.loads((self.reg / "recipes/ready.json").read_text()), document)
        stored_relative = make_recipe(self.home / "sources/relative.json", Path("output/artpipe/not-local/asset.png"))
        stray = make_figure(self.reg / "output/artpipe/not-local/asset.png")
        self.assertTrue(stray.is_file())
        relative_doc, ok, error, _ = set_registry._bundle_recipe_file(
            stored_relative, dest_rel="recipes/relative.json", **options,
        )
        self.assertTrue(ok, error)
        self.assertEqual(relative_doc["steps"][0]["input"], "output/artpipe/not-local/asset.png")


        external_relative = make_recipe(self.home / "sources/local.json", Path("main copy.png"))
        local_doc, ok, error, _ = set_registry._bundle_recipe_file(
            external_relative, dest_rel="recipes/local.json", **options,
        )
        self.assertTrue(ok, error)
        local_input = local_doc["steps"][0]["input"]
        self.assertRegex(local_input, r"^inputs/[0-9a-f]{12}-main_copy\.png$")
        self.assertEqual((self.reg / local_input).read_bytes(), self.source.read_bytes())

        staged = self.home / "scratch"
        staged.mkdir()
        with mock.patch.object(set_registry.os, "link", side_effect=OSError("cross-filesystem copy")):
            copied = set_registry._stage_input(self.source, staged, 2)
        self.assertEqual(copied.name, "002-main copy.png")
        self.assertEqual(copied.read_bytes(), self.source.read_bytes())

        album = self.home / "hero sources"
        face = make_figure(album / "refs/face.png", (4, 6))
        brief = album / "brief.json"
        brief.write_text(json.dumps({"schema": "artpipe.character_brief/1", "face": "refs/face.png"}), encoding="utf-8")
        copied = set_registry._stage_input(brief, staged, 3)
        self.assertEqual(copied, staged / "003-hero sources/brief.json")
        self.assertEqual((copied.parent / "refs/face.png").read_bytes(), face.read_bytes())

        compound_recipe = self.home / "composite.json"
        compound_recipe.write_text(json.dumps({"steps": [{"id": "views", "kind": "refset",
                                                          "input": str(self.source), "brief": str(brief)}]}))
        document, ok, error, _ = set_registry._bundle_recipe_file(compound_recipe, dest_rel="recipes/brief.json", **options)
        self.assertTrue(ok, error)
        bundled = document["steps"][0]
        self.assertRegex(bundled["input"], r"^inputs/[0-9a-f]{12}-main_copy\.png$")
        self.assertRegex(bundled["brief"], r"^inputs/[0-9a-f]{12}-hero_sources/brief\.json$")
        self.assertEqual((self.reg / bundled["input"]).read_bytes(), self.source.read_bytes())

    def test_pending_candidates_archive_exact_review_and_recipe_provenance(self):
        candidate = set_registry.add_candidate(
            self.reg, "front", image=str(self.source), recipe_file=str(self.recipe), output_ref="@turn",
            runs=["known-run"], edits=["levels"], reviews=[self.rev_a], group="views", gate={"passed": True},
        )
        empty_entry = set_registry._new_slot("none", "views", None)
        self.assertEqual(empty_entry["recipe"], {"file": None, "output": None, "runs": [], "seeds": [], "edits": []})
        self.assertIsNone(set_registry.status_report(self.reg, slot="front")["slot"]["image"])
        previous_image = self.reg / candidate["candidate_image"]
        previous_recipe = self.reg / candidate["recipe_file"]
        result = set_registry.accept_candidate(self.reg, "front", reviews=[self.rev_b], note="approved on review")
        self.assertEqual(result, {"ok": True, "slot": "front", "status": "accepted", "rebuildable": True,
                                  "image": "images/front.png", "recipe": "recipes/front.json"})
        self.assertFalse(previous_image.exists())
        self.assertFalse(previous_recipe.exists())
        entry = set_registry.status_report(self.reg, slot="front")["slot"]
        self.assertEqual(entry["note"], "approved on review")
        self.assertEqual(entry["group"], "views")
        self.assertEqual(entry["recipe"], {
            "file": "recipes/front.json", "output": "@turn", "runs": ["known-run"], "seeds": [29], "edits": ["levels"],
        })
        self.assertEqual([review["score"] for review in entry["reviews"]], [8.125, 9.5])

        set_registry.add_candidate(self.reg, "front", image=str(self.source), recipe_file=str(self.recipe),
                                   group="retake", note="open", edits=["crop"])
        pending = set_registry.status_report(self.reg, slot="front")["slot"]
        self.assertTrue(pending["candidate"]["image"].startswith("candidates/front/0002-"))
        self.assertEqual(pending["group"], "retake")
        self.assertEqual(pending["status"], "accepted")
        rejected = set_registry.reject_candidate(self.reg, "front", reason="edge crop")
        self.assertEqual(rejected, {"ok": True, "slot": "front", "status": "accepted", "archived": 1})
        entry = set_registry.status_report(self.reg, slot="front")["slot"]
        self.assertIsNone(entry["candidate"])
        self.assertEqual(entry["archive"][0]["note"], "open; rejected: edge crop")
        self.assertEqual(entry["archive"][0]["reason"], "edge crop")

        result = set_registry.import_slot(self.reg, "rear", image=str(self.source), status="rejected",
                                          defects=" face cropped ", report_source="review sheet",
                                          output_ref="@rear", edits=["attempt", ""], runs=["manual-run"], reviews=[self.rev_a])
        self.assertEqual(result, {"ok": True, "slot": "rear", "status": "rejected", "status_detail": "rejected",
                                  "rebuildable": False})
        rear = set_registry.status_report(self.reg, slot="rear")["slot"]
        self.assertEqual(rear["archive"][0]["defects"], "face cropped")
        self.assertEqual(rear["archive"][0]["reviews"], [set_registry.parse_review(self.rev_a)])
        self.assertEqual(rear["archive"][0]["recipe"]["output"], "@rear")
        self.assertEqual(rear["archive"][0]["recipe"]["runs"], ["manual-run"])
        self.assertEqual(rear["archive"][0]["recipe"]["edits"], ["attempt"])
        self.assertFalse(rear["archive"][0]["rebuildable"])
        self.assertTrue((self.reg / rear["archive"][0]["image"]).is_file())
        restaged = set_registry.add_candidate(self.reg, "rear", image=str(self.source))
        self.assertEqual(restaged["status"], "candidate")
        result = set_registry.reject_candidate(self.reg, "rear")
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(set_registry.status_report(self.reg, slot="rear")["slot"]["status_detail"], "rejected")
        self.assertTrue(set_registry.import_slot(self.reg, "other", image=str(self.source), status="rejected")["ok"])

    def test_import_report_and_replay_status_expose_exact_pixel_errors(self):
        a = self.home / "one.png"
        b = self.home / "two.png"
        Image.new("RGBA", (2, 1), (20, 40, 60, 255)).save(a)
        image = Image.new("RGBA", (2, 1), (20, 40, 60, 255))
        image.putpixel((0, 0), (22, 40, 60, 255))
        image.putpixel((1, 0), (20, 43, 60, 255))
        image.save(b)
        res = set_registry.compare_images(a, b, max_mae=.625)
        expected = {"mae": .625, "rmse": 1.2748, "mae_norm": .002451, "psnr_db": 46.02,
                    "changed_fraction": .5, "max_diff": 3, "stored_size": [2, 1], "rebuilt_size": [2, 1],
                    "rebuilds": True, "exact_pixels": False}
        self.assertEqual({k: res[k] for k in expected}, expected)
        res = set_registry.import_slot(self.reg, "manual", image=str(a), not_rebuildable=True,
                                       recipe_file=str(self.recipe), runs=["first", "second"])
        self.assertEqual(set_registry.status_report(self.reg, slot="manual")["slot"]["archive"], [])
        self.assertEqual((res["ok"], res["status_detail"], res["rebuildable"]),
                         (True, "accepted, not rebuildable", False))
        replayed = set_registry.replay_slot(self.reg, "manual", run_fn=mock.Mock(side_effect=AssertionError),
                                            checkout=self.checkout, home=self.home)
        self.assertEqual((replayed["ok"], replayed["ran"], replayed["error"]),
                         (True, False, "slot has no rerunnable recipe"))

        res = set_registry.import_slot(self.reg, "rerun", image=str(a), recipe_file=str(self.recipe), runs=["fixture"])
        self.assertTrue(res["rebuildable"])
        self.assertEqual(set_registry.status_report(self.reg, slot="rerun")["slot"]["recipe"]["runs"], ["fixture"])
        dest = self.home / "output/artpipe/known/step"
        dest.mkdir(parents=True)
        shutil.copyfile(a, dest / "final.png")
        render = mock.Mock(return_value={"ok": True, "manifest": "output/artpipe/known/manifest.json",
                                        "results": {"turn": "output/artpipe/known/step/final.png"}})
        replayed = set_registry.replay_slot(self.reg, "rerun", run_fn=render, checkout=self.checkout, home=self.home)
        self.assertTrue(replayed["ok"])
        self.assertEqual(replayed["mae"], 0.)
        report = set_registry.status_report(self.reg)
        rows = {row["slot"]: row for row in report["slots"]}
        self.assertEqual(rows["rerun"]["replay"], {"rebuilds": True, "mae": 0., "exact_pixels": True})
        self.assertEqual(report["counts"]["replay_verified"], 1)
        self.assertEqual([row["slot"] for row in set_registry.status_report(
            self.reg, status_filter="accepted, not rebuildable")["slots"]], ["manual"])
        (self.reg / res["recipe"]).unlink()
        missing = set_registry.replay_slot(self.reg, "rerun",
                                           run_fn=mock.Mock(side_effect=AssertionError),
                                           checkout=self.checkout, home=self.home)
        self.assertEqual(missing["error"], "missing recipe file recipes/rerun.json")
        stored = set_registry.status_report(self.reg, slot="rerun")["slot"]
        self.assertEqual(stored["replay"]["error"], missing["error"])

        image.putpixel((1, 0), (20, 44, 60, 255))
        image.save(b)
        self.assertEqual(set_registry.compare_images(a, b)["mae_norm"], .002941)

    def test_checkpoint_sheet_preserves_full_review_line_and_count_summary(self):
        with self.assertRaisesRegex(ValueError, "Registry has no slots to render"):
            set_registry.to_sheet_layout({"schema": set_registry.SCHEMA}, self.reg)
        doc = {"schema": set_registry.SCHEMA, "source": {"image": "source.png"}}
        layout = set_registry.to_sheet_layout(doc, self.reg)
        self.assertEqual(layout["title"], "Character set registry")
        self.assertEqual(layout["rows"][0]["cells"], [{"image": "source.png", "caption": "approved character source"}])

        accepted = {"slot": "front", "group": "views", "label": "Front ≤ 0°", "status": "accepted", "rebuildable": True,
                    "image": "front.png", "recipe": {"file": "recipes/front.json", "seeds": [29],
                                                     "runs": ["ending-123456789"]},
                    "gate": {"passed": True}, "reviews": [self.rev_a, self.rev_b]}
        pending = {"slot": "back", "group": "views", "status": "candidate", "rebuildable": False,
                   "note": "x" * 91, "candidate": {"image": "candidate.png", "gate": {"passed": False}}}
        doc.update(title="Default heading", slots={"front": accepted, "back": pending})
        layout = set_registry.to_sheet_layout(doc, self.reg, group="views")
        self.assertEqual(layout["title"], "Default heading")
        self.assertEqual(layout["rows"][0]["label"], "views\n1/2 accepted, 1 rebuildable")
        self.assertEqual(layout["rows"][0]["cells"], [
            {"image": "front.png", "caption": "Front <= 0 deg [accepted]\n"
                                             "seed 29 | run 23456789 | front.json\ngate pass | blind 8.125/9.5 [human]",
             "border": "#20A040"},
            {"empty": "back [candidate]\ngate fail: failed\n" + "x" * 90, "border": "#2B6CB0"},
        ])
        no_gate = dict(pending, candidate={"image": "pending.png"})
        self.assertTrue(set_registry._cell_for_slot(no_gate)["empty"].startswith("back"))
        review_set = dict(accepted, reviews=[self.rev_a, self.rev_b, self.rev_b, self.rev_a])
        self.assertIn("blind mean 8.81 (n=4) [human]", set_registry._cell_for_slot(review_set)["caption"])
        with_candidates = set_registry.to_sheet_layout(doc, self.reg, group="views", include_candidates=True, title="Set A")
        self.assertEqual(with_candidates["title"], "Set A")
        self.assertEqual(with_candidates["rows"][0]["cells"][1], {
            "image": "candidate.png", "caption": "back [candidate]\ngate fail", "border": "#2B6CB0",
        })

    def test_archive_retains_preexisting_images_and_names_suffixless_records(self):
        candidate = set_registry.add_candidate(self.reg, "side", image=str(self.source),
                                               recipe_file=str(self.recipe), reviews=[self.rev_a], gate={"passed": True})
        _, file, doc = set_registry.load(self.reg)
        shared = self.reg / "inputs/shared.png"
        candidate_image = self.reg / candidate["candidate_image"]
        candidate_image.replace(shared)
        doc["slots"]["side"]["candidate"]["image"] = "inputs/shared.png"
        file.write_text(json.dumps(doc), encoding="utf-8")
        self.assertTrue(set_registry.accept_candidate(self.reg, "side")["ok"])
        self.assertTrue(shared.is_file())

        suffixless = self.reg / "inputs/extensionless"
        shutil.copyfile(shared, suffixless)
        archive = {"archive": []}
        set_registry._archive_record(self.reg, "legacy", archive, {"image": "inputs/extensionless"},
                                     reason="imported", status="accepted")
        self.assertEqual(archive["archive"][0]["image"], "archive/legacy/0001-none.png")
        self.assertEqual((self.reg / archive["archive"][0]["image"]).read_bytes(), shared.read_bytes())

    def test_cli_help_status_and_sheet_output_are_stable(self):
        import argparse

        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers()
        set_registry.add_parser(sub)
        actions = next(a for a in sub.choices["set"]._actions if isinstance(a, argparse._SubParsersAction))
        options = actions.choices
        add = options["add"].format_help()
        self.assertIn("candidate raster image copied into the registry", add)
        self.assertIn("short provenance or defect note", add)
        imported = options["import"].format_help()
        self.assertIn("gate JSON object or gate.json path", imported)
        self.assertIn("--report-source REPORT_SOURCE", imported)
        args = parser.parse_args(["set", "import", str(self.reg), "front", "--image", str(self.source)])
        self.assertEqual(args.status, "accepted")

        described = set_registry.describe()
        self.assertEqual(described["statuses"], ["accepted", "candidate", "rejected"])
        self.assertEqual(described["actions"]["init"],
                         "REGISTRY [--name NAME] [--title TITLE] [--source IMG] [--min-score 8.0] [--min-reviews 2]")
        self.assertIn("--status accepted|candidate|rejected", described["actions"]["import"])
        self.assertIn("--review JSON", described["actions"]["accept"])

        set_registry.init(self.reg, source_image=str(self.source))
        args = parser.parse_args(["set", "sheet", str(self.reg), "--out", "out/sheet.png"])
        with mock.patch.object(sheet, "build", return_value={"ok": True}) as build:
            self.assertEqual(set_registry.dispatch(
                args, checkout=self.checkout, home=self.home, validate_fn=None, run_fn=None,
            ), {"ok": True})
        self.assertEqual(build.call_args.args[1], self.home / "out/sheet.png")


if __name__ == "__main__":
    unittest.main()
