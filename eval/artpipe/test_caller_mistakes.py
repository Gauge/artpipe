"""Orders that cannot work are refused at planning, and a failed job leads to the file that has to change."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import caller_files
import comfy_graphs
import execution
import health
import main
import runs


def art(*args):
    """The answer of one command as the caller reads it."""
    out = io.StringIO()
    with patch.object(sys, "argv", ["art", *args]), contextlib.redirect_stdout(out):
        code = main.cli()
    answer = json.loads(out.getvalue())
    assert (code == 0) == bool(answer["ok"]), answer
    return answer


@contextlib.contextmanager
def private_runs(home):
    """Jobs read and write below this folder alone."""
    with (patch.object(main, "ROOT", home), patch.object(main, "OUT", home / "output/artpipe"),
          patch.object(main, "locks", return_value=[]), patch.object(execution, "_backend", return_value={"test": 1}),
          patch.object(execution, "fingerprint", return_value={"code": "1"}), contextlib.redirect_stderr(io.StringIO())):
        yield


class ImpossibleOrders(unittest.TestCase):
    """Planning refuses what the run would refuse, or what would change nothing."""

    def plan(self, **step):
        return art("plan", json.dumps({"steps": [{"id": "a", **step}]}))

    def picture(self, **fields):
        return self.plan(kind="image", prompt="a clay jug", **{
            "engine": "krea2", "steps": 8, "cfg": 1, "size": [1024, 1024], "sampler": "euler", "scheduler": "simple", **fields})

    def test_a_joined_sampler_name_comes_back_in_two_fields(self):
        answer = self.picture(sampler="dpmpp_2m_karras", scheduler="karras")
        self.assertFalse(answer["ok"])
        self.assertIn('"sampler":"dpmpp_2m","scheduler":"karras"', answer["error"])
        self.assertIn("euler", answer["valid"])

    def test_a_pair_written_into_both_fields_comes_back_apart(self):
        self.assertIn('"sampler":"euler","scheduler":"normal"', self.picture(sampler="euler normal", scheduler="euler normal")["error"])
        self.assertIn('"sampler":"euler","scheduler":"flux2"', self.picture(sampler="euler flux2", scheduler="euler flux2")["error"])

    def test_a_made_up_scheduler_is_refused_with_the_names(self):
        answer = self.picture(scheduler="65%")
        self.assertEqual((answer["ok"], answer["field"]), (False, "scheduler"))
        self.assertIn("karras", answer["valid"])
        self.assertNotIn("Write", answer["error"])

    def test_known_names_still_plan(self):
        for sampler, scheduler in (("euler", "simple"), ("cfgpp_ud10_ab", "beta"), ("uni_pc", "kl_optimal")):
            with self.subTest(sampler=sampler):
                self.assertTrue(self.picture(sampler=sampler, scheduler=scheduler)["ok"])

    def test_a_finish_without_a_strength_is_refused(self):
        for fields in ({}, {"sharpen": 0}, {"grain_size": 2}):
            with self.subTest(fields=fields):
                answer = self.plan(kind="finish", input="comfyui_nodes/Artpipe/artpipe-example-painted-lemon.png", **fields)
                self.assertFalse(answer["ok"])
                self.assertIn("sharpen", answer["error"])


    def test_a_recolour_without_a_change_is_refused(self):
        source = "eval/artpipe/shipset/store/objects/photoreal_fern.cutout.alpha.png"
        for fields, said in (({"mode": "shift", "color": "#8B0000"}, '"mode":"map"'), ({}, "stay as it is"),
                             ({"hue": 0, "chroma_scale": 1}, "stay as it is")):
            with self.subTest(fields=fields):
                answer = self.plan(kind="recolour", input=source, **fields)
                self.assertFalse(answer["ok"])
                self.assertIn(said, answer["error"])
        self.assertTrue(self.plan(kind="recolour", input=source, hue=30)["ok"])


class UnchangedResults(unittest.TestCase):
    """A finished edit that shows exactly its source is not a finished edit."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)

    def picture(self, name, color, size=(8, 6), mode="RGB"):
        from PIL import Image
        Image.new(mode, size, color).save(self.home / name)
        return self.home / name

    def test_the_same_picture_is_found_in_another_colour_mode(self):
        source = self.picture("a.png", (10, 20, 30))
        self.assertTrue(health.same_picture(source, self.picture("b.png", (10, 20, 30, 255), mode="RGBA")))
        alpha_only = self.picture("alpha.png", (10, 20, 30, 128), mode="RGBA")
        self.assertEqual(health.picture_change(source, alpha_only),
                         {"changed_pixels": 48, "pixels": 48, "bounds": [0, 0, 8, 6]})
        self.assertFalse(health.same_picture(source, self.picture("c.png", (10, 20, 31))))
        self.assertFalse(health.same_picture(source, self.picture("d.png", (10, 20, 30), size=(6, 8))))
        (self.home / "facts.json").write_text("{}")
        self.assertFalse(health.same_picture(source, self.home / "facts.json"))
        self.assertFalse(health.same_picture(self.home / "gone.png", source))

    def test_the_run_says_so(self):
        self.picture("a.png", (200, 200, 200), size=(64, 64))
        job = {"steps": [{"id": "a", "kind": "recolour", "input": "a.png", "mode": "map", "color": "#8B0000"}]}
        import recolour
        real = recolour.recolour_array
        for change in ("rgb", "alpha", "none"):
            def paint(rgba, **fields):
                out, report = real(rgba, **fields)
                if change == "rgb":
                    return out, report
                out = rgba.copy()
                if change == "alpha":
                    out[3:7, 9:14, 3] = 128
                return out, report
            still = change == "none"
            with self.subTest(change=change), private_runs(self.home), patch.object(recolour, "recolour_array", paint):
                result = main.run(json.loads(json.dumps(job)), alone=True)
                self.assertEqual("Nothing changed" in " ".join(result["warnings"].get("a", ())), still)
                self.assertEqual(result["ok"], not still)
                if still:
                    self.assertEqual(result["state"], "unchanged")
                if change == "alpha":
                    manifest = json.loads((self.home / result["manifest"]).read_text())
                    comparison = manifest["steps"][0]["result"]["comparison"]
                    self.assertEqual((comparison["changed_pixels"], comparison["bounds"]), (20, [9, 3, 14, 7]))


class EditGraphs(unittest.TestCase):
    def test_every_edit_that_keeps_the_rest_passes_the_check_before_the_run(self):
        """Drafts are drawn by steps of their own, so the check has no graph to look at, and must not trip over that."""
        for operation in ("add", "replace", "remove"):
            for extra in ({}, {"outline_only": True}):
                with self.subTest(operation=operation, **extra):
                    graph = comfy_graphs.build({"id": "a", "kind": "edit", "input": "input/a.png", "seed": 1, "keep_unchanged": True,
                                                "operation": operation, "element": "jug", "prompt": "a red jug", "engine": "klein",
                                                "steps": 4, **extra})
                    self.assertTrue(graph is None or all("class_type" in node for node in graph.values()))


class WhereFieldsBelong(unittest.TestCase):
    """An open choice names the place that counts, and a pasted `set` is read as its fields."""
    LAMP = {"engine": "krea2", "steps": 8, "cfg": 1, "size": [1024, 1024], "sampler": "euler", "scheduler": "simple"}

    def test_a_job_file_is_told_that_its_steps_count(self):
        step = {"id": "a", "kind": "image", "prompt": "a lamp"}
        answer = art("plan", json.dumps({"steps": [step], "briefs": {"a": {"goal": "image", "prompt": "a lamp", "engine": "krea2"}}}))
        self.assertEqual(answer["code"], "choose_model")
        self.assertIn("into the step a under `steps`", answer["error"])
        self.assertIn("its engine did nothing", answer["error"])
        self.assertNotIn("did nothing", art("plan", json.dumps({"steps": [step]}))["error"])
        self.assertIn("into the brief, next to `goal`", art("plan", '{"goal":"image","prompt":"a lamp"}')["error"])

    def test_a_pasted_set_counts_as_its_fields(self):
        flat = art("plan", json.dumps({"goal": "image", "prompt": "a lamp", **self.LAMP}))
        self.assertTrue(flat["ok"], flat)
        self.assertEqual(art("plan", json.dumps({"goal": "image", "prompt": "a lamp", "set": self.LAMP}))["steps"], flat["steps"])
        step = {"id": "a", "kind": "image", "prompt": "a lamp", "set": self.LAMP}
        self.assertEqual(art("plan", json.dumps({"steps": [step]}))["steps"][0]["engine"], "krea2")
        twice = art("plan", json.dumps({"steps": [{**step, "steps": 20}]}))
        self.assertIn("a: steps stands both", twice["error"])

    def test_a_goal_used_as_a_kind_comes_back_as_its_brief(self):
        answer = art("plan", '{"steps":[{"id":"a","kind":"second_pass","input":"input/a.png","denoise":0.4}]}')
        self.assertIn('{"goal": "second_pass", "input": "input/a.png", "denoise": 0.4}', answer["error"])
        self.assertTrue(art("plan", '{"steps":[{"id":"a","kind":"no-such"}]}')["error"].endswith("unknown kind: no-such"))


class FailedJobs(unittest.TestCase):
    """From "my job failed" to the place that has to change."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)

    def record(self, run, job, state):
        (self.home / "output/artpipe" / run).mkdir(parents=True)
        (self.home / "output/artpipe" / run / "manifest.json").write_text(json.dumps(
            {"id": run, "owner": {"pid": 1}, "state": state, "job_name": job, "steps": []}, indent=2))

    def test_a_missing_file_names_those_like_it(self):
        for name in ("stage-night.png", "other.png", "stage.txt"):
            (self.home / name).write_bytes(b"")
        problem = caller_files.absent(self.home / "stage.png", "input/stage.png")
        self.assertEqual(problem.valid, ["input/stage-night.png"])
        self.assertIn("missing input/stage.png. The same folder holds stage-night.png", str(problem))
        self.assertEqual(str(caller_files.absent(self.home / "zzz.wav", "input/zzz.wav")), "missing input/zzz.wav")
        self.assertIn("folder in/none does not exist", str(caller_files.absent(self.home / "none/a.png", "in/none/a.png")))

    def test_a_mistake_in_a_job_file_names_that_file(self):
        from PIL import Image

        inputs = self.home / "input"
        inputs.mkdir()
        Image.new("RGB", (1, 1)).save(inputs / "no-such-night.png")
        job = self.home / "scene.json"
        job.write_text(json.dumps({"steps": [{"id": "a", "kind": "cutout", "input": "input/no-such.png"}]}))
        with private_runs(self.home), patch.object(main, "job_path", lambda _: job):
            answer = art("plan", "scene")
            self.assertIn("missing input/no-such.png", answer["error"])
            self.assertIn("The same folder holds no-such-night.png", answer["error"])
            self.assertTrue(answer["job"].endswith("scene.json"))
            self.assertNotIn("job", art("plan", '{"goal":"image","num":1}'))

    def test_a_run_is_found_by_the_name_of_its_job(self):
        self.record("20260101T000000Z-aaaaaaaa", "scene", "failed")
        self.record("20260102T000000Z-bbbbbbbb", "scene", "complete")
        self.record("20260103T000000Z-cccccccc", "other", "failed")
        store = runs.Store(self.home, self.home)
        self.assertEqual([row["run"][-8:] for row in runs.recent(store)], ["cccccccc", "bbbbbbbb", "aaaaaaaa"])
        self.assertEqual(next(runs.recent(store, "scene")),
                         {"run": "20260102T000000Z-bbbbbbbb", "job": "scene", "state": "complete"})

    def test_status_without_a_run_lists_the_latest(self):
        self.assertIn("runs", art("status"))


if __name__ == "__main__":
    unittest.main()
