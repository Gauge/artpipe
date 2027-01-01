"""Fast, generic offline tests for per-character set registries, policy gates, replay checks and sheets."""

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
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


class SlotTransactionTests(unittest.TestCase):
    """A refused command leaves every file intact and both retry choices open."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.old, self.new, self.other = [
            make_figure(self.root / name, fg=rgb)
            for name, rgb in zip(("old.png", "new.png", "other.png"), ((1, 2, 3), (4, 5, 6), (7, 8, 9)))
        ]
        self.recipe = make_recipe(self.root / "valid.json", make_figure(self.root / "source.png"))
        self.bad = self.root / "invalid.json"
        self.bad.write_text("{")
        self.good = ("--recipe", self.recipe)
        self.approval = ("--gate", '{"passed":true}', "--review", '{"reviewer":"one","type":"human","score":9}')

    def start(self):
        self.reg = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.root)))
        self.assertEqual(self.cli("init", "--min-reviews", "1"), 0)

    def cli(self, action, *args):
        options = [] if action == "init" else ["item"]
        if action == "import":
            options.extend(["--report-source", "fixture"])
        buf = io.StringIO()
        with (mock.patch.object(main, "OUT", self.root / "output/artpipe"),
              mock.patch.object(sys, "argv", ["art", "set", action, str(self.reg), *options, *map(str, args)]),
              contextlib.redirect_stdout(buf)):
            code = main.cli()
        self.response = json.loads(buf.getvalue())
        return code

    def snapshot(self):
        return {p.relative_to(self.reg): p.read_bytes() for p in self.reg.rglob("*") if p.is_file()}

    def test_refused_replacement_and_retries(self):
        for action in ("add", "import"):
            for invalid in (("--recipe", self.bad), ("--recipe", self.root / "absent.json"),
                            (*self.good, "--gate", "not-json"), (*self.good, "--gate", self.bad),
                            (*self.good, "--gate", "{}"), (*self.good, "--review", "{}")):
                for retry in (self.new, self.other):
                    with self.subTest(action=action, invalid=invalid, retry=retry.name):
                        self.start()
                        self.assertEqual(self.cli(action, "--image", self.old, *self.good), 0, self.response)
                        before = self.snapshot()
                        refused = self.cli(action, "--image", self.new, *invalid)
                        unchanged = before == self.snapshot()
                        result = self.cli(action, "--image", retry, *self.good, "--gate", '{"passed":true}')
                        self.assertEqual((refused, unchanged, result), (1, True, 0), self.response)
                        entry = set_registry.load(self.reg)[2]["slots"]["item"]
                        self.assertEqual((self.reg / entry["archive"][0]["image"]).read_bytes(), self.old.read_bytes())
                        self.assertEqual((self.reg / (entry.get("candidate") or entry)["image"]).read_bytes(), retry.read_bytes())

    def test_accept_override_refusal_does_not_publish_inputs(self):
        self.start()
        self.assertEqual(self.cli("add", "--image", self.old), 0)
        before = self.snapshot()
        for options in (("--gate", self.bad), ("--gate", '{"passed":false}'), ("--gate", '{"passed":true}')):
            with self.subTest(options=options):
                self.assertEqual(self.cli("accept", *self.good, *options), 1)
                self.assertEqual(self.snapshot(), before)
        self.assertEqual(self.cli("accept", *self.good, *self.approval), 0, self.response)
        self.assertFalse(list((self.reg / "candidates").rglob("*.json")))

    def test_verified_recipe_can_return_after_manual_import(self):
        for action in ("import", "accept"):
            with self.subTest(action=action):
                self.start()
                self.assertEqual(self.cli("import", "--image", self.old, *self.good), 0)
                self.assertEqual(self.cli("import", "--image", self.new, "--not-rebuildable"), 0)
                if action == "accept":
                    self.assertEqual(self.cli("add", "--image", self.other, *self.good, *self.approval), 0)
                    result = self.cli("accept")
                else:
                    result = self.cli("import", "--image", self.other, *self.good)
                self.assertEqual(result, 0, self.response)
                entry = set_registry.load(self.reg)[2]["slots"]["item"]
                self.assertTrue(entry["rebuildable"])
                self.assertEqual(len(entry["archive"]), 2)
                self.assertEqual((self.reg / entry["image"]).read_bytes(), self.other.read_bytes())

    def test_registry_write_failure_restores_files_before_retry(self):
        for action in ("add", "import", "reject", "accept"):
            with self.subTest(action=action):
                self.start()
                self.assertEqual(self.cli("import", "--image", self.old, *self.good), 0)
                self.assertEqual(self.cli("add", "--image", self.new, *self.good, *self.approval), 0)
                args = ("--image", self.other, *self.good) if action in ("add", "import") else ()
                before = self.snapshot()
                replace = set_registry.os.replace

                def fail_index(src, dst):
                    if Path(dst) == self.reg / "registry.json":
                        raise OSError("index write failed")
                    replace(src, dst)

                with mock.patch.object(set_registry.os, "replace", side_effect=fail_index):
                    self.assertEqual(self.cli(action, *args), 1)
                    self.assertIn("index write failed", str(self.response))
                unchanged = self.snapshot() == before
                self.assertEqual((unchanged, self.cli(action, *args)), (True, 0), self.response)

    def test_rejected_import_collision_does_not_leave_a_candidate(self):
        self.start()
        digest = set_registry.sha256_file(self.new)
        blocked = self.reg / f"archive/item/0001-{digest[:12]}.png"
        blocked.parent.mkdir(parents=True)
        blocked.write_bytes(b"foreign")
        before = self.snapshot()
        args = ("import", "--image", self.new, "--status", "rejected")
        self.assertEqual(self.cli(*args), 1)
        unchanged = before == self.snapshot()
        blocked.unlink()
        self.assertEqual((unchanged, self.cli(*args)), (True, 0), self.response)

    def test_replacement_cannot_consume_its_recipe_input(self):
        for action in ("import", "add", "accept"):
            with self.subTest(action=action):
                self.start()
                first = "import" if action == "import" else "add"
                self.assertEqual(self.cli(first, "--image", self.old, *self.good), 0)
                entry = set_registry.load(self.reg)[2]["slots"]["item"]
                alias = self.reg.parent / (self.reg.name + "-alias.json")
                alias.symlink_to(self.reg / entry["recipe"]["file"])
                before = self.snapshot()
                args = self.approval if action == "accept" else ("--image", self.other)
                self.assertEqual(self.cli(action, "--recipe", alias, *args), 1)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(self.cli(action, *self.good, *args), 0, self.response)

    def test_existing_bundled_input_must_match_on_reuse(self):
        self.start()
        self.assertEqual(self.cli("import", "--image", self.old, *self.good), 0)
        bundled = next((self.reg / "inputs").glob("*.png"))
        original = bundled.read_bytes()
        bundled.write_bytes(b"other data")
        before = self.snapshot()
        result = self.cli("import", "--image", self.new, *self.good)
        unchanged = before == self.snapshot()
        bundled.write_bytes(original)
        self.assertEqual((result, unchanged, self.cli("import", "--image", self.new, *self.good)), (1, True, 0))

    def test_recipe_edits_and_unverified_history_fail_closed(self):
        for case in ("candidate", "accepted", "stale", "archive", "both", "unverified", "unrelated",
                     "edited_image", "missing_archive", "linked_archive", "wrong_status"):
            with self.subTest(case=case):
                self.start()
                action = "add" if case == "candidate" else "import"
                self.assertEqual(self.cli(action, "--image", self.old, *self.good), 0)
                _, _, doc = set_registry.load(self.reg)
                path = self.reg / doc["slots"]["item"]["recipe"]["file"]
                if case not in ("accepted", "candidate"):
                    self.assertEqual(self.cli("import", "--image", self.new, "--not-rebuildable"), 0)
                    _, file, doc = set_registry.load(self.reg)
                    prior = doc["slots"]["item"]["archive"][0]
                    archived = self.reg / prior["recipe"]["file"]
                    if case == "unverified":
                        prior.pop("recipe_sha256", None)
                        file.write_text(json.dumps(doc))
                    if case == "unrelated":
                        prior["recipe"]["file"] = "other.json"
                        shutil.copyfile(archived, self.reg / "other.json")
                        file.write_text(json.dumps(doc))
                    if case == "wrong_status":
                        prior["status"] = "rejected"
                        file.write_text(json.dumps(doc))
                    if case == "edited_image":
                        (self.reg / prior["image"]).write_bytes(b"other data")
                    if case == "missing_archive":
                        archived.unlink()
                    if case == "linked_archive":
                        archived.unlink()
                        archived.symlink_to(path)
                    if case in ("archive", "both"):
                        archived.write_text("{}")
                if case in ("accepted", "candidate", "stale", "both"):
                    path.write_text("{}")
                before = self.snapshot()
                self.assertEqual(self.cli(action, "--image", self.other, *self.good), 1)
                self.assertEqual(self.snapshot(), before)

    def test_failed_restore_keeps_and_reports_the_original_files(self):
        for name in ("images/item.png", "recipes/item.json"):
            with self.subTest(name=name):
                self.start()
                self.assertEqual(self.cli("import", "--image", self.old, *self.good), 0)
                original = self.snapshot()
                replace = os.replace
                failures = []

                def deny(src, dst):
                    if Path(dst) == self.reg / name:
                        failures.append(Path(src))
                        raise PermissionError("persistent refusal")
                    return replace(src, dst)

                with mock.patch.object(os, "replace", deny):
                    self.assertEqual(self.cli("import", "--image", self.new, *self.good), 1)
                self.assertEqual(len(failures), 2)
                backup = failures[-1]
                self.assertTrue(backup.is_file(), self.response)
                self.assertEqual(backup.read_bytes(), original[Path(name)])
                self.assertIn(str(backup), self.response["error"])
                self.assertIn(str(self.reg / name), self.response["error"])
                self.assertEqual(self.snapshot()[Path("registry.json")], original[Path("registry.json")])
                self.assertTrue(set(original.values()).issubset(self.snapshot().values()))

    def test_recipe_cannot_consume_the_file_being_replaced(self):
        for action in ("add", "accept", "import"):
            for alias in ("relative", "absolute", "linked"):
                with self.subTest(action=action, alias=alias):
                    self.start()
                    first = "import" if action == "import" else "add"
                    flags = ("--not-rebuildable",) if first == "import" else ()
                    self.assertEqual(self.cli(first, "--image", self.old, *flags), 0)
                    slot = set_registry.load(self.reg)[2]["slots"]["item"]
                    rel = (slot.get("candidate") or slot)["image"]
                    src = Path(rel) if alias == "relative" else self.reg / rel
                    if alias == "linked":
                        src = self.reg.parent / (self.reg.name + "-link.png")
                        src.symlink_to(self.reg / rel)
                    recipe = make_recipe(self.root / "dependent.json", src)
                    args = self.approval if action == "accept" else ("--image", self.new)
                    before = self.snapshot()
                    self.assertEqual(self.cli(action, *args, "--recipe", recipe), 1, self.response)
                    self.assertIn("dependent.json", self.response["error"])
                    self.assertIn(rel, self.response["error"])
                    self.assertEqual(before, self.snapshot())
                    self.assertEqual(self.cli(action, *args, *self.good), 0, self.response)

    def test_existing_recipe_keeps_direct_and_brief_dependencies(self):
        for brief in (True, False):
            with self.subTest(brief=brief):
                self.start()
                self.assertEqual(self.cli("add", "--image", self.old), 0)
                candidate = set_registry.load(self.reg)[2]["slots"]["item"]["candidate"]["image"]
                source = self.reg / candidate
                if brief:
                    source = self.reg / "brief.json"
                    source.write_text(json.dumps({"schema": "artpipe.character_brief/1", "view": candidate}))
                job = make_recipe(self.root / "other.json", source)
                set_registry.add_candidate(self.reg, "dependent", image=self.other, recipe_file=job)
                other = set_registry.load(self.reg)[2]["slots"]["dependent"]["candidate"]
                before = self.snapshot()
                self.assertEqual(self.cli("reject"), 1)
                self.assertIn(other["recipe"]["file"], self.response["error"])
                self.assertIn(candidate, self.response["error"])
                self.assertEqual(self.snapshot(), before)

    def test_single_publication_faults_restore_and_retry(self):
        new_recipe = make_recipe(self.root / "replacement.json", self.other)
        for action, count in (("add", 10), ("import", 10), ("accept", 10), ("override", 12), ("reject", 6)):
            for fault in range(1, count + 1):
                with self.subTest(action=action, fault=fault):
                    self.start()
                    set_registry.import_slot(self.reg, "item", image=self.old, recipe_file=self.recipe)
                    set_registry.add_candidate(self.reg, "item", image=self.new, recipe_file=self.recipe,
                                               gate={"passed": True}, reviews=[{"reviewer": "a", "type": "human", "score": 9}])
                    commands = {
                        "add": lambda: set_registry.add_candidate(self.reg, "item", image=self.other, recipe_file=new_recipe),
                        "import": lambda: set_registry.import_slot(self.reg, "item", image=self.other, recipe_file=new_recipe),
                        "accept": lambda: set_registry.accept_candidate(self.reg, "item"),
                        "override": lambda: set_registry.accept_candidate(self.reg, "item", recipe_file=new_recipe),
                        "reject": lambda: set_registry.reject_candidate(self.reg, "item"),
                    }
                    before = self.snapshot()
                    replace, calls = os.replace, []

                    def deny_once(src, dst):
                        calls.append(dst)
                        if len(calls) == fault:
                            raise PermissionError("one-shot failure")
                        return replace(src, dst)

                    with mock.patch.object(os, "replace", deny_once), self.assertRaisesRegex(PermissionError, "one-shot"):
                        commands[action]()
                    self.assertEqual(before, self.snapshot())
                    self.assertTrue(commands[action]()["ok"])


class RegistryWriterTests(unittest.TestCase):
    """Interrupt a real writer at a known boundary, without sleeps or a live renderer."""

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.checkout = self.home / "checkout"
        self.image = make_figure(self.home / "alpha.png")
        self.other = make_figure(self.home / "beta.png", fg=(50, 40, 30))
        self.source = make_figure(self.home / "given.png")
        self.recipe = make_recipe(self.home / "job.json", self.source)
        self.reset()

    def reset(self):
        self.reg = Path(self.enterContext(tempfile.TemporaryDirectory(dir=self.home)))
        self.index = self.reg / "registry.json"
        set_registry.init(self.reg, min_blind_reviews=1)

    def slots(self):
        return json.loads(self.index.read_text())["slots"]

    def add(self, slot="alpha", recipe=None):
        # Alternate the two public spellings of the same registry.
        return set_registry.add_candidate(
            self.reg if slot == "alpha" else self.index, slot,
            image=self.image if slot == "alpha" else self.other, recipe_file=recipe or self.recipe,
            gate={"passed": True}, reviews=[{"reviewer": "one", "type": "human", "score": 9}])

    def check_pair(self, slot, source):
        candidate = self.slots()[slot]["candidate"]
        self.assertEqual((self.reg / candidate["image"]).read_bytes(),
                         (self.image if slot == "alpha" else self.other).read_bytes())
        job = json.loads((self.reg / candidate["recipe"]["file"]).read_text())
        valid, error, _ = set_registry._stage_and_validate_job(
            job, reg_dir=self.reg, checkout=ROOT, home=self.home, validate_fn=main.validate)
        self.assertTrue(valid, error)
        self.assertEqual((self.reg / job["steps"][0]["input"]).read_bytes(), source.read_bytes())

    def interleave(self, writer, phase="before_index", *, fail=False, beta_recipe=None):
        load, replace = set_registry.load, os.replace
        attempted = refused = rolling_back = False

        def beta():
            nonlocal attempted, refused
            attempted = True
            try:
                self.assertTrue(self.add("beta", beta_recipe)["ok"])
            except ValueError as exc:
                self.assertRegex(str(exc), "(?i)busy.*retry")
                refused = True

        def after_load(target):
            snapshot = load(target)
            if phase == "after_load" and not attempted:
                beta()
            return snapshot

        def before_replace(src, dst):
            nonlocal rolling_back
            if rolling_back and not attempted:
                beta()
            elif phase == "rollback" and Path(dst) == self.index and not attempted:
                rolling_back = True
                raise OSError("one-shot index error")
            elif phase == "before_index" and Path(dst) == self.index and not attempted:
                beta()
                if fail:
                    raise OSError("one-shot index error")
            return replace(src, dst)

        with (mock.patch.object(set_registry, "load", after_load), mock.patch.object(os, "replace", before_replace)):
            if fail:
                with self.assertRaisesRegex(OSError, "one-shot index error"):
                    writer()
            else:
                self.assertTrue(writer()["ok"])
        self.assertTrue(attempted)
        if refused:
            self.assertNotIn("beta", self.slots())
            self.assertFalse((self.reg / "candidates/beta").exists())
            self.assertTrue(self.add("beta", beta_recipe)["ok"])
        self.assertFalse(list(self.reg.glob(".set-*")))

    def test_two_adds_keep_both_pairs_and_allow_identical_retry(self):
        for phase in ("after_load", "before_index", "serial"):
            with self.subTest(phase=phase):
                self.reset()
                if phase == "serial":
                    self.add()
                    self.add("beta")
                else:
                    self.interleave(self.add, phase)
                self.assertEqual(set(self.slots()), {"alpha", "beta"})
                self.check_pair("alpha", self.source)
                self.check_pair("beta", self.source)
                self.assertTrue(self.add("beta")["ok"])
                self.check_pair("beta", self.source)

    def test_failed_publication_never_retracts_another_slots_input(self):
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.reset()
                source = self.source if shared else self.other
                recipe = make_recipe(self.home / "beta.json", source)
                self.interleave(self.add, fail=True, beta_recipe=recipe)
                self.assertEqual(set(self.slots()), {"beta"})
                self.check_pair("beta", source)
                self.assertTrue(self.add()["ok"])
                self.check_pair("alpha", self.source)
                self.check_pair("beta", source)

    def test_rollback_still_excludes_a_second_writer(self):
        self.interleave(self.add, phase="rollback", fail=True)
        self.assertEqual(set(self.slots()), {"beta"})
        self.check_pair("beta", self.source)

    def test_all_index_writers_preserve_other_commits(self):
        writers = {
            "init": lambda: set_registry.init(self.reg, title="updated"),
            "review": lambda: set_registry.add_review(self.reg, "alpha", reviewer="two", review_type="human", score=8),
            "reject": lambda: set_registry.reject_candidate(self.reg, "alpha"),
            "accept": lambda: set_registry.accept_candidate(self.reg, "alpha"),
            "import": lambda: set_registry.import_slot(self.reg, "new", image=self.image, recipe_file=self.recipe),
            "candidate": lambda: set_registry.import_slot(self.reg, "new", image=self.image, status="candidate"),
            "rejected": lambda: set_registry.import_slot(self.reg, "new", image=self.image, status="rejected"),
            "replay": lambda: self.replay(lambda: None, candidate=True),
        }
        for name, writer in writers.items():
            with self.subTest(writer=name):
                self.reset()
                self.add()
                self.interleave(writer)
                self.assertIn("beta", self.slots())
                self.check_pair("beta", self.source)

    def test_other_process_cannot_publish_during_index_swap(self):
        replace = os.replace
        replies = []

        def before_replace(src, dst):
            if Path(dst) == self.index:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "tools/artpipe/main.py"), "set", "add", str(self.index), "beta",
                     "--image", str(self.other), "--recipe", str(self.recipe)], timeout=10, capture_output=True,
                    text=True, env={**os.environ, "ARTPIPE_HOME": str(self.home)})
                replies.append((result.returncode, json.loads(result.stdout)))
            return replace(src, dst)

        with mock.patch.object(os, "replace", before_replace):
            self.add()
        self.assertEqual(len(replies), 1)
        self.assertEqual(replies[0][0], 1, replies)
        self.assertRegex(replies[0][1]["error"], "(?i)busy.*retry")
        self.assertTrue(self.add("beta")["ok"])
        self.assertEqual(set(self.slots()), {"alpha", "beta"})

    def replay(self, during_run, *, candidate=False, success=False):
        def runner(job, **kwargs):
            during_run()
            if not success:
                return {"ok": False, "error": "synthetic failure"}
            output = "output/artpipe/test/turn/image.png"
            make_figure(self.home / output)
            return {"ok": True, "manifest": "output/artpipe/test/manifest.json", "results": {"turn": output}}

        return set_registry.replay_slot(self.reg, "alpha", run_fn=runner, checkout=self.checkout,
                                        home=self.home, use_candidate=candidate)

    def test_replay_merges_other_writes_during_a_successful_or_failed_run(self):
        second_recipe = make_recipe(self.home / "other.json", self.other)
        for candidate in (True, False):
            for success in (True, False):
                with self.subTest(candidate=candidate, success=success):
                    self.reset()
                    self.add()
                    if not candidate:
                        set_registry.accept_candidate(self.reg, "alpha")

                    def during_run():
                        self.add("beta", second_recipe)
                        set_registry.add_review(self.reg, "alpha", reviewer="later", review_type="human", score=9)

                    result = self.replay(during_run, candidate=candidate, success=success)
                    self.assertEqual(result["ran"], success)
                    self.assertIn("beta", self.slots())
                    entry = self.slots()["alpha"]
                    subject = entry["candidate"] if candidate else entry
                    self.assertEqual(subject["reviews"][-1]["reviewer"], "later")
                    self.assertEqual(subject["replay"]["rebuilds"], success)

    def test_replay_staging_does_not_block_a_shared_input(self):
        self.add()
        self.replay(lambda: self.add("beta"), candidate=True)
        self.check_pair("beta", self.source)

    def test_replay_cannot_attach_to_a_replaced_target(self):
        for candidate in (True, False):
            with self.subTest(candidate=candidate):
                self.reset()
                self.add()
                if not candidate:
                    set_registry.accept_candidate(self.reg, "alpha")
                committed = []

                def replace_target():
                    if candidate:
                        set_registry.reject_candidate(self.reg, "alpha")
                    else:
                        set_registry.import_slot(self.reg, "alpha", image=self.other, not_rebuildable=True)
                    committed.append(self.index.read_bytes())

                with self.assertRaisesRegex(ValueError, "(?i)changed"):
                    self.replay(replace_target, candidate=candidate, success=not candidate)
                self.assertEqual(committed, [self.index.read_bytes()])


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
