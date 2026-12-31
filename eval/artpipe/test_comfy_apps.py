"""The simple screens in ComfyUI: the graph a node hands back, the screen data in the files and the way to an ordinary run. No server."""
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import comfy_apps as apps
import comfy_launch
import comfy_server
import main as art

PACK = ROOT / "comfyui_nodes/Artpipe"
SCREENS = sorted((PACK / "example_workflows").glob("*.json"))
FIELDS = {"app": "generate", "words": "a red kettle on a stove", "kind": "Photo", "shape": "Wide", "how_many": 3, "number": 17}


def pack():
    """The nodes, with stand-ins for the two modules of ComfyUI that they import."""
    save = type("SaveImage", (), {"save_images": lambda self, images, prefix, prompt=None: {"ui": {"images": [{"filename": prefix}]}}})
    fakes = {"folder_paths": types.ModuleType("folder_paths"), "nodes": types.ModuleType("nodes")}
    fakes["nodes"].SaveImage = save
    spec = importlib.util.spec_from_file_location("artpipe_pack", PACK / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, fakes):
        spec.loader.exec_module(module)
    return module


def page(fields, **kw):
    with mock.patch.object(art, "stage", lambda name, tag="", **_: "artpipe/" + Path(name).name):
        return apps.page(fields, check=False, **kw)


class Graph(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(apps, "PAGES", "data/artpipe/jobs/inputs/pages-test"))
        self.addCleanup(lambda: __import__("shutil").rmtree(apps.runtime_home / apps.PAGES, ignore_errors=True))

    def check_links(self, graph):
        for node in graph.values():
            for value in node["inputs"].values():
                if isinstance(value, list):
                    self.assertIn(value[0], graph)

    def test_pictures_share_their_loaders_and_keep_their_own_recipe(self):
        answer = page(FIELDS, prefix="1.artpipe.")
        graph = answer["graph"]
        self.check_links(graph)
        kinds = [node["class_type"] for node in graph.values()]
        self.assertEqual([kinds.count(name) for name in ("UNETLoader", "CLIPLoader", "VAELoader", "KSampler", apps.SAVE)], [1, 1, 1, 3, 3])
        self.assertNotIn("SaveImage", kinds)
        self.assertTrue(all(key.startswith("1.artpipe.") for key in graph))
        recipes = [json.loads(node["inputs"]["recipe"]) for node in graph.values() if node["class_type"] == apps.SAVE]
        seeds = [node["inputs"]["seed"] for recipe in recipes for node in recipe.values() if node["class_type"] == "KSampler"]
        self.assertEqual(seeds, [17, 18, 19])
        self.assertEqual(graph[answer["last"]]["inputs"].keys(), {"page", "file_1", "file_2", "file_3"})

    def test_graph_is_the_one_art_would_send(self):
        """The recipe differs from the graph of the same job by the names of files alone."""
        import comfy_graphs
        answer = page({**FIELDS, "how_many": 1})
        recipe = next(json.loads(n["inputs"]["recipe"]) for n in answer["graph"].values() if n["class_type"] == apps.SAVE)
        step = art.validate(art.chosen(apps.generate_job({**FIELDS, "how_many": 1})))["steps"][0]
        graph = comfy_graphs.build(step)
        for g in (graph, recipe):
            for node in g.values():
                node["inputs"].pop("filename_prefix", None)
        self.assertEqual(recipe, graph)

    def test_every_kind_and_shape_gives_a_job(self):
        data = apps.choices()
        for kind in data["kinds"]:
            for shape, size in data["shapes"].items():
                job = apps.generate_job({**FIELDS, "kind": kind, "shape": shape})
                self.assertEqual(job["size"], size)
                self.assertGreater(job["steps"], 0)
                art.chosen(job)

    def test_named_thing_is_found_first_then_cut(self):
        picture = ROOT / "data/artpipe/tmp/apps-test.png"
        picture.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(picture.unlink)
        Image.new("RGB", (64, 64), "white").save(picture)
        name = picture.relative_to(ROOT).as_posix()
        answer = page({"app": "cutout", "picture": name, "what": "the red kettle, a cup: (blue)"})
        self.check_links(answer["graph"])
        texts = [n["inputs"]["text"] for n in answer["graph"].values() if n["class_type"] == "CLIPTextEncode"]
        self.assertEqual(texts, ["the red kettle:8, a cup blue:8", "the red kettle:8", "a cup blue:8"])
        self.assertEqual(answer["pictures"], 3)       # the edge is cut on the processor, afterwards
        self.assertEqual(page({"app": "cutout", "picture": name, "what": "a cup"})["pictures"], 1)
        plain = page({"app": "cutout", "picture": name, "what": " "})
        self.assertIn("RemoveBackground", {n["class_type"] for n in plain["graph"].values()})

    def test_bad_fields_get_a_plain_sentence(self):
        for change in ({"words": "  "}, {"kind": "Gone"}, {"how_many": 99}):
            with self.assertRaises(apps.Plain) as caught:
                apps.generate_job({**FIELDS, **change})
            self.assertTrue(str(caught.exception).endswith("."))

    def test_missing_files_name_the_command(self):
        lacking = types.SimpleNamespace(problems=["models/x"], download=3 * 2**30, fix=lambda: "./art install --component x")
        with mock.patch("installation.Plan", return_value=lacking), self.assertRaises(apps.Plain) as caught:
            apps.ready([])
        self.assertIn("(3.0 GB)", str(caught.exception))
        self.assertIn("./art install --component x", str(caught.exception))

    def test_run_takes_the_pictures_of_the_page_and_no_other(self):
        """`execute` accepts the page's file for the same graph, and refuses when the graph is another one."""
        answer = page({**FIELDS, "how_many": 1})
        folder = apps.runtime_home / apps.PAGES / answer["page"]
        output = apps.runtime_home / "comfyui/output/artpipe" / answer["page"] / "picture"
        output.mkdir(parents=True)
        self.addCleanup(lambda: __import__("shutil").rmtree(output.parent))
        (output / "pass-01_00001_.png").write_bytes(b"picture")
        step = art.validate(art.chosen(apps.generate_job({**FIELDS, "how_many": 1})))["steps"][0]
        import comfy_graphs
        earlier = types.SimpleNamespace(folder=folder, manifest="m", unfinished=[
            {"id": "picture", "graphs": [{"prompt_id": "p", "sandbox_completed": True}]}])
        dest = self.home / "run" / "picture"
        dest.mkdir(parents=True)

        def execute(graph):
            report = {"graphs": []}
            with (mock.patch.object(comfy_graphs, "load_nodes"), mock.patch.object(comfy_graphs, "validate_graph", return_value=[]),
                  mock.patch.object(art, "submit", side_effect=AssertionError("a second prompt")),
                  mock.patch.object(art, "local", side_effect=Path)):
                return art.execute(graph, dest, report, lambda: None, {}, step, "m", None, earlier), report
        path, report = execute(comfy_graphs.build(step))
        self.assertEqual(path.read_bytes(), b"picture")
        self.assertEqual(report["graphs"][0]["reused_from"], "m")
        with self.assertRaisesRegex(ValueError, "Graph changed"):
            execute(comfy_graphs.build({**step, "seed": 99}))

    def test_a_transparent_picture_has_nothing_behind_it(self):
        clear = next(name for name, row in apps.choices()["behind"].items() if row)
        graph = page({**FIELDS, "behind": clear})["graph"]
        self.assertEqual([n["class_type"] for n in graph.values()].count("RemoveBackground"), 3)
        self.assertNotIn("RemoveBackground", {n["class_type"] for n in page({**FIELDS, "behind": "As described"})["graph"].values()})
        self.assertEqual(apps.generate_job(FIELDS), apps.generate_job({**FIELDS, "behind": "As described"}))
        with self.assertRaises(apps.Plain):
            apps.generate_job({**FIELDS, "behind": "Gone"})

    def picture(self, name="apps-test.png", **save):
        path = ROOT / "data/artpipe/tmp" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(path.unlink)
        Image.new("RGB", (96, 64), "white").save(path, **save)
        return path.relative_to(ROOT).as_posix()

    def test_all_drafts_of_a_change_are_one_graph(self):
        answer = page({"app": "change", "picture": self.picture(), "words": "take away the lamp", "how_many": 3, "number": 5})
        self.check_links(answer["graph"])
        kinds = [node["class_type"] for node in answer["graph"].values()]
        self.assertEqual([kinds.count(name) for name in ("UNETLoader", "LoadImage", "SamplerCustomAdvanced", apps.SAVE)], [1, 1, 3, 3])
        self.assertNotIn("SAM3_Detect", kinds)       # joining needs no finder, so it runs on the processor

    def test_change_keeps_the_rest_and_asks_for_words(self):
        job = apps.change_job({"picture": "a.png", "words": " make the jacket green ", "how_many": 1, "number": 5})
        self.assertIs(job["keep_unchanged"], True)
        self.assertTrue(job["prompt"].startswith("make the jacket green. "))
        for change in ({"words": " "}, {"how_many": 0}):
            with self.assertRaises(apps.Plain):
                apps.change_job({"picture": "a.png", "words": "x", "how_many": 1, "number": 5, **change})

    def test_a_photo_on_its_side_is_turned_once(self):
        exif = Image.Exif()
        exif[0x0112] = 6
        self.enterContext(mock.patch.object(apps, "runtime_home", self.home))
        turned = apps.upright(self.picture("apps-turned.jpg", exif=exif))
        with Image.open(turned) as opened:
            self.assertEqual((opened.size, opened.getexif().get(0x0112, 1)), ((64, 96), 1))
        straight = self.picture()
        self.assertEqual(apps.upright(straight), straight)

    def mask(self, step, value):
        (self.home / step).mkdir()
        Image.new("L", (8, 8), value).save(self.home / step / "mask.png")

    def test_names_that_were_not_found_are_said(self):
        steps = apps.cutout_job({"picture": "a.png", "what": "a kettle, a green hat"})["steps"]
        self.mask("find", 255)
        self.mask("name-1", 255)
        self.mask("name-2", 0)
        self.assertEqual(apps.missed(self.home, steps), ["a green hat"])

    def test_nothing_found_is_said(self):
        self.mask("find", 0)
        with self.assertRaisesRegex(apps.Plain, 'Nothing like "a green hat" was found'):
            apps.missed(self.home, apps.cutout_job({"picture": "a.png", "what": "a green hat"})["steps"])

    def test_cutout_is_shown_on_two_grounds(self):
        (self.home / "cutout").mkdir()
        Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(self.home / "cutout/cutout.png")
        pictures, looks, note = apps.cut_files(self.home, ["cutout"], self.home / "made")
        self.assertEqual([name for path, name in pictures], ["cutout.png"])
        self.assertEqual([f.name for f in looks], ["on-magenta.png", "on-dark.png"])
        self.assertEqual(Image.open(looks[0]).getpixel((0, 0)), (255, 0, 255))

    def drafts(self, **facts):
        clean = {"changed_share": .1, "fits": True, "wide_change_taken": False, "line_border_fits": True, "taken_changes": [{"place": "left"}]}
        for step, change in facts.items():
            (self.home / step).mkdir()
            (self.home / step / "changes.json").write_text(json.dumps({**clean, **change}))
            Image.new("RGB", (4, 4)).save(self.home / step / "pass-01.png")
        return apps.change_files(self.home, list(facts))

    def test_the_draft_with_the_fewest_doubts_comes_first(self):
        files = self.drafts(a={"changed_share": 0}, b={"wide_change_taken": True},
                            c={"taken_changes": [{"place": "left"}] * 3}, d={}, e={})
        self.assertEqual([name for path, name in files], ["1-d.png", "2-e.png", "3-c.png", "4-b.png", "5-a.png"])

    def test_an_entirely_unchanged_batch_shows_the_plain_message(self):
        with self.assertRaises(apps.Plain) as error:
            self.drafts(**{step: {"changed_share": 0} for step in ("a", "b", "c", "d")})
        self.assertEqual(str(error.exception),
                         "None of these pictures came out changed. Say what to change in plainer words, or press Run again.")

    def test_sheet_regions_join_nearby_changes_and_leave_out_grain(self):
        source = Image.new("RGBA", (256, 192), (100, 100, 100, 255))
        picture = source.copy()
        draw = ImageDraw.Draw(picture)
        draw.rectangle((20, 30, 45, 55), fill=(150, 100, 100, 255))
        draw.rectangle((57, 30, 77, 55), fill=(150, 100, 100, 255))
        draw.rectangle((130, 100, 155, 125), fill=(100, 100, 100, 60))
        draw.rectangle((194, 100, 220, 125), fill=(101, 101, 101, 255))
        picture.putpixel((220, 35), (255, 255, 255, 255))
        contours = apps.change_contours(source, picture, (224, 168))
        self.assertEqual(len(contours), 2)
        outlines = sorted((c[:, 0, 0].min(), c[:, 0, 0].max()) for c in contours)
        self.assertLess(outlines[0][0], 20 * .875)
        self.assertGreater(outlines[0][1], 77 * .875)
        self.assertLess(outlines[1][0], 130 * .875)
        self.assertGreater(outlines[1][1], 155 * .875)

    def test_sheet_note_names_only_pictures_that_look_unchanged(self):
        source = Image.new("RGBA", (256, 192), (100, 100, 100, 255))
        same = self.home / "same.png"
        source.save(same)
        ImageDraw.Draw(source).rectangle((20, 30, 45, 55), fill=(150, 100, 100, 255))
        changed = self.home / "changed.png"
        source.save(changed)
        sheet = self.home / "What changed.png"
        results = [(path, path.name) for path in (changed, same, same, changed)]
        note = apps.change_sheet(same, results, sheet)
        self.assertEqual(note.splitlines()[0], "Pictures 2 and 3 look unchanged.")
        self.assertEqual(len(note.splitlines()), 2)
        self.assertIn("Small or faint differences may fall outside the lines.", note)
        self.assertTrue(sheet.is_file())

    def test_the_mix_respects_the_join_and_transparency(self):
        before = Image.new("RGBA", (3, 1))
        before.putdata([(37, 23, 17, 0), (200, 0, 0, 255), (0, 0, 255, 0)])
        joined = Image.new("RGBA", (3, 1), (0, 100, 0, 255))
        mask = Image.new("L", (3, 1), 255)
        mask.putpixel((0, 0), 0)
        mask.putpixel((1, 0), 27)  # the joined image already contains the feather
        mixed = apps.mix_change(before, joined, mask, 30)
        self.assertEqual([mixed.getpixel((x, 0)) for x in range(3)],
                         [(37, 23, 17, 0), (140, 30, 0, 255), (0, 100, 0, 77)])


class Keeping(unittest.TestCase):
    """What stays of a page: its run, and the finished pictures in the folder that ComfyUI names."""

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(apps, "runtime_home", self.home))
        self.enterContext(mock.patch.object(art, "submit"))
        import comfy_server
        self.enterContext(mock.patch.object(comfy_server, "GUARD"))
        self.name = "page-" + "a" * 12
        self.folder = self.home / apps.PAGES / self.name
        self.run = self.home / "output/artpipe/RUN"
        self.elsewhere, self.temporary = self.home / "own-output", self.home / "own-temp"
        self.owner = {"address": "http://127.0.0.1:8188", "output": str(self.elsewhere)}

    def page(self, app, job, steps, made):
        self.folder.mkdir(parents=True)
        (self.folder / "page.json").write_text(json.dumps({**self.owner, "app": app, "job": job, "steps": steps}))
        for path in made:
            path = self.elsewhere / "artpipe" / self.name / path
            path.parent.mkdir(parents=True)
            Image.new("L", (4, 4), 255).save(path)

    def keep(self, ok=True, log=False, **files):
        def run(job, previous, job_name):
            for step in ("picture", "find"):        # the run reads ComfyUI's pictures from the usual place
                self.seen = getattr(self, "seen", []) + [p.name for p in self.home.glob(f"comfyui/output/artpipe/{self.name}/{step}/*")]
            for name in files.get("made", ()):
                (self.run / name).parent.mkdir(parents=True)
                Image.new("RGBA", (4, 4)).save(self.run / name)
            self.run.mkdir(parents=True, exist_ok=True)
            if log:
                (self.run / "error.log").write_text("deep inside")
            return {"ok": ok, "error": "Traceback: deep inside", "manifest": "output/artpipe/RUN/manifest.json"}
        with mock.patch.object(art, "run", run):
            return apps.keep(self.name, str(self.elsewhere), str(self.temporary))

    def left(self):
        return sorted(p.relative_to(self.home).as_posix() for p in self.home.rglob("*") if p.is_file())

    def test_only_finished_pictures_stay_outside_the_run(self):
        steps = apps.cutout_job({"picture": "a.png", "what": "a cup"})
        self.page("cutout", steps, ["find"], ["find/pass-01_1.png"])
        answer = self.keep(made=["cutout/cutout.png"])
        self.assertEqual(answer["note"], "")
        self.assertEqual(self.seen, ["pass-01_1.png"])
        self.assertEqual([(f["type"], f["subfolder"], f["filename"]) for f in answer["files"]],
                         [("output", "artpipe/RUN", "cutout.png"), ("temp", "artpipe/RUN", "on-magenta.png"), ("temp", "artpipe/RUN", "on-dark.png")])
        self.assertEqual(self.left(), sorted([
            "output/artpipe/RUN/cutout/cutout.png", "output/artpipe/RUN/page/page.json", "output/artpipe/RUN/page/on-magenta.png",
            "output/artpipe/RUN/page/on-dark.png", "own-output/artpipe/RUN/cutout.png", "own-temp/artpipe/RUN/on-magenta.png",
            "own-temp/artpipe/RUN/on-dark.png"]))

    def test_automatic_cutout_shows_no_note(self):
        job = apps.cutout_job({"picture": "a.png", "what": ""})
        self.page("cutout", job, ["cutout"], ["cutout/pass-01_1.png"])
        answer = self.keep(made=["cutout/cutout.png"])
        self.assertEqual(answer["note"], "")

    def test_generate_keeps_the_picture_with_a_sampler_step_count(self):
        job = apps.generate_job({**FIELDS, "kind": "Anime", "shape": "Square", "how_many": 1})
        self.assertIsInstance(job["steps"], int)
        self.page("generate", job, ["picture"], ["picture/pass-01_1.png"])
        answer = self.keep(made=["picture/pass-01.png"])
        self.assertTrue(answer["ok"])
        self.assertEqual(answer["files"], [{"filename": "picture.png", "subfolder": "artpipe/RUN", "type": "output"}])
        self.assertEqual((self.elsewhere / "artpipe/RUN/picture.png").read_bytes(),
                         (self.run / "picture/pass-01.png").read_bytes())

    def test_strength_reuses_the_full_change_after_an_automatic_number(self):
        run = self.home / "output/artpipe/20260101T000000Z-a1b2c3d4"
        (run / "page").mkdir(parents=True)
        (run / "change").mkdir()
        sample = self.home / "input.png"
        Image.new("RGBA", (4, 4), (0, 0, 0, 255)).save(sample)
        shutil.copyfile(sample, run / "page/source.png")
        result = run / "change/pass-01.png"
        Image.new("RGBA", (4, 4), (100, 100, 100, 255)).save(result)
        Image.new("L", (4, 4), 255).save(run / "change/mask.png")
        (run / "change/changes.json").write_text(json.dumps(
            {"changed_share": 1., "fits": True, "wide_change_taken": True, "line_border_fits": True}))
        fields = {"app": "change", "picture": str(sample), "words": "make it lighter", "how_many": 1, "number": 9,
                  "output": str(self.elsewhere), "change_session": "test", "automatic_number": True}
        prefix = "2.artpipe."
        owner = {"address": os.environ.get("ARTPIPE_PAGE_ADDRESS", ""), "output": str(self.elsewhere)}
        slot, initial = apps.change_record(fields, owner, prefix, apps.change_job(fields), sample.read_bytes())
        record = {"steps": ["change"], "change_slot": slot.name, "change": initial}
        art.write(run / "page/page.json", record)
        first = apps.keep_change(run, ["change"], self.elsewhere, self.temporary, record)
        self.assertEqual((self.elsewhere / first["files"][0]["subfolder"] / first["files"][0]["filename"]).read_bytes(), result.read_bytes())
        with mock.patch.object(art, "_stage_external_inputs", side_effect=lambda job: (job, {})), \
             mock.patch.object(art, "local", return_value=sample), mock.patch.object(art, "chosen") as build:
            for strength, number in ((30, 10), (60, 11), (100, 12)):
                answer = apps.page({**fields, "strength": strength, "number": number}, prefix=prefix, check=False)
                self.assertEqual([row["class_type"] for row in answer["graph"].values()], [apps.DONE])
                out = apps.keep(answer["page"], str(self.elsewhere), str(self.temporary))
                self.assertEqual(out["run"], first["run"])
                self.assertEqual(len(out["files"]), 2)
                item, preview = out["files"]
                self.assertEqual(preview["type"], "temp")
                self.assertEqual(preview["filename"], "What changed.png")
                self.assertEqual(Path(preview["subfolder"]).name, str(strength))
                self.assertTrue((self.temporary / preview["subfolder"] / preview["filename"]).is_file())
                saved = self.elsewhere / item["subfolder"] / item["filename"]
                self.assertEqual(item["filename"], "1-change.png" if strength == 100 else f"1-change-strength-{strength}.png")
                with Image.open(saved) as im:
                    self.assertEqual(im.getpixel((0, 0)), (strength, strength, strength, 255))
                if strength == 100:
                    self.assertEqual(saved.read_bytes(), result.read_bytes())
            build.assert_not_called()
        self.assertEqual(len(list(self.elsewhere.rglob("*.png"))), 3)
        self.assertIsNone(apps.previous_change(slot, {**initial, "number": 13}, True))  # Run again with the same strength
        self.assertIsNone(apps.previous_change(slot, {**initial, "number": 13, "strength": 30}, False))
        self.assertIsNone(apps.previous_change(slot, {**initial, "key": "new source", "strength": 30}, True))
        other, hold = apps.change_record({**fields, "change_session": "other"}, owner, prefix, apps.change_job(fields), sample.read_bytes())
        self.assertNotEqual(other, slot)
        self.assertIsNone(apps.previous_change(other, hold, True))

    def test_a_failed_run_leaves_the_sentence_to_the_page_and_its_log_to_the_details(self):
        for log in (True, False):
            with self.subTest(log=log):
                self.page("generate", {}, ["picture"], ["picture/pass-01_1.png"])
                with self.assertRaises(RuntimeError) as caught:
                    self.keep(ok=False, log=log)
                request = io.StringIO(json.dumps({"page": self.name, "output": "", "temporary": ""}))
                with mock.patch.object(sys, "stdin", request), mock.patch.object(apps, "keep", side_effect=caught.exception):
                    answer = apps.command(types.SimpleNamespace(half="keep"))
                self.assertEqual((answer["ok"], answer["code"], answer["error"]), (False, "page_failed", ""))     # the node has the sentence
                self.assertIn("deep inside", answer["details"])
                self.assertEqual(str(self.run / "error.log") in answer["details"], log)
                self.assertEqual(self.left(), ["output/artpipe/RUN/error.log"] * log + ["output/artpipe/RUN/page/page.json"])
                shutil.rmtree(self.run)

    def test_left_over_pages_go_after_a_day(self):
        self.page("generate", {}, ["picture"], ["picture/pass-01_1.png"])
        apps.clear_left_over(self.owner)
        self.assertEqual(len(self.left()), 2)
        apps.clear_left_over(self.owner, age=-1)
        self.assertEqual(self.left(), [])

    def test_nobody_clears_the_pages_of_another_port_or_output_folder(self):
        self.page("generate", {}, ["picture"], ["picture/pass-01_1.png"])
        for other in ({"address": "http://127.0.0.1:8190"}, {"output": str(self.home / "third")}, {"address": ""}):
            apps.clear_left_over({**self.owner, **other}, age=-1)
            self.assertEqual(len(self.left()), 2, other)
        (self.folder / "page.json").write_text("[]")        # nobody's
        apps.clear_left_over(self.owner, age=-1)
        self.assertEqual(len(self.left()), 2)


class Address(unittest.TestCase):
    """A page works only with the ComfyUI it runs in, whatever the settings name."""

    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        far = "http://127.0.0.1:%d"
        self.asked = {name: self.stand_in(name) for name in ("page", "far")}
        self.far = far % self.asked["far"][0]
        setup = self.home / "data/artpipe/setup.json"
        setup.parent.mkdir(parents=True)
        setup.write_text(json.dumps({"settings": {
            "roles": {"generate": "far", "judge": "eyes", "vision": "eyes"},
            "endpoints": {"far": {"type": "comfy", "url": self.far, "location": "local"}, "comfy": {"url": self.far},
                          "eyes": {"type": "openai", "url": self.far, "model": "m", "location": "local"}}}}))
        self.env = {"ARTPIPE_SETUP_FILE": str(setup), "ARTPIPE_COMFY_URL": self.far,
                    "ARTPIPE_VLM_URL": self.far, "ARTPIPE_VLM_MODEL": "m"}
        self.page = {"ARTPIPE_PAGE_ADDRESS": far % self.asked["page"][0]}

    def stand_in(self, name):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        paths = []

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                paths.append(self.path)
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                found = re.search(rb'filename="([^"]+)"', body)
                sent = json.dumps({"name": found[1].decode(), "subfolder": "artpipe"} if found else {}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(sent)))
                self.end_headers()
                self.wfile.write(sent)
            do_GET = do_POST = answer

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port, paths

    def test_settings_name_nothing_else(self):
        import art_config
        without = art_config.load(home=self.home, env=self.env)
        self.assertEqual(without.role("generate")[0], "far")
        cfg = art_config.load(home=self.home, env={**self.env, **self.page}, job={"roles.generate": "far"})
        info = art_config.comfy(cfg)
        self.assertEqual((info["url"], info["problem"], info["local"]), (self.page["ARTPIPE_PAGE_ADDRESS"], None, True))
        for role in art_config.ROLES:
            endpoint = cfg.endpoint(cfg.role(role)[0])
            self.assertIn((endpoint or {}).get("url"), (None, info["url"]), role)
        with self.assertRaises(art_config.ConfigProblem):
            art_config.load(home=self.home, env={**self.env, "ARTPIPE_PAGE_ADDRESS": "http://192.0.2.1:8188"})

    def test_picture_and_questions_go_to_the_page_alone(self):
        import subprocess
        picture = self.home / "a.png"
        Image.new("RGB", (64, 64), "white").save(picture)
        script = ("import sys; sys.path.insert(0, 'tools/artpipe'); import types, comfy_apps as a; a.ready = lambda steps: None; "
                  "print(a.command(types.SimpleNamespace(half='page')))")
        request = json.dumps({"app": "change", "picture": str(picture), "words": "make it red", "how_many": 1, "number": 1})

        def start(env):
            return subprocess.run([sys.executable, "-B", "-c", script], input=request, text=True, capture_output=True, cwd=ROOT,
                                  env={**os.environ, **self.env, **env})
        start({})
        self.assertTrue(self.asked["far"][1])       # the settings alone would send it there
        self.asked["far"][1].clear()
        done = start(self.page)
        self.assertIn("does not have everything the screen needs", done.stdout, done.stderr[-2000:])
        asked = self.asked["page"][1]
        self.assertIn("/upload/image", asked)
        self.assertTrue(any(path.startswith("/object_info") for path in asked), asked)
        self.assertEqual(self.asked["far"][1], [])


class Screens(unittest.TestCase):
    def test_files_open_as_a_simple_screen(self):
        nodes = pack().NODE_CLASS_MAPPINGS
        self.assertEqual([p.stem for p in SCREENS], ["Change-a-picture", "Cut-out", "Generate-pictures"])
        self.assertEqual(sorted(apps.SCREENS), [p.stem for p in SCREENS])
        for path in SCREENS:
            with self.subTest(path.stem):
                doc = json.loads(path.read_text())
                self.assertTrue(path.with_suffix(".jpg").is_file())
                self.assertIs(doc["extra"]["linearMode"], True)
                by_id = {node["id"]: node for node in doc["nodes"]}
                shown = doc["extra"]["linearData"]
                self.assertTrue(2 <= len(shown["inputs"]) <= 6)
                for key, field, *_ in shown["inputs"]:
                    entry = next(i for i in by_id[key]["inputs"] if i["name"] == field)
                    self.assertEqual(entry["widget"], {"name": field})
                    self.assertTrue(entry["label"])
                self.assertEqual([by_id[key]["type"] for key in shown["outputs"]], ["ArtpipeResult"])
                for link, start, slot, end, place, kind in doc["links"]:
                    self.assertIn(link, by_id[start]["outputs"][slot]["links"])
                    self.assertEqual(by_id[end]["inputs"][place]["link"], link)
                    self.assertEqual(by_id[end]["inputs"][place]["type"], kind)
                for node in doc["nodes"]:
                    if node["type"] in nodes:
                        spec = nodes[node["type"]].INPUT_TYPES()
                        fields = {**spec["required"], **spec.get("optional", {})}
                        self.assertEqual([i["name"] for i in node["inputs"]], list(fields))
                        self.assertTrue(all(spec[1]["tooltip"].endswith(".") for spec in fields.values()))

    def test_a_start_names_the_address_of_each_screen(self):
        links = apps.links(8190)
        self.assertEqual(list(links), ["Generate pictures", "Change a picture", "Cut out"])
        for name, link in links.items():
            address = urlsplit(link)
            query = parse_qs(address.query)
            self.assertEqual((address.netloc, query["source"], query["mode"]), ("127.0.0.1:8190", ["Artpipe"], ["linear"]))
            self.assertRegex(query["template"][0], r"^[a-zA-Z0-9_.-]+$")      # what ComfyUI accepts in an address
            self.assertTrue((PACK / "example_workflows" / (query["template"][0] + ".json")).is_file())
        args = SimpleNamespace(comfy_command="start", profile="default", idle_timeout=0, startup_timeout=None)
        for offered, shown in (({"Artpipe": list(apps.SCREENS)}, list(links)), ({"Artpipe": ["Cut-out"]}, ["Cut out"]), ({}, None)):
            with mock.patch.object(comfy_server, "LOCAL", True), mock.patch.object(comfy_server, "start", return_value={"ok": True}), \
                    mock.patch.object(comfy_server, "api", return_value=offered):
                info = comfy_server.command(args)
            self.assertEqual(list(info["screens"]) if shown else info.get("screens"), shown)
        with mock.patch.object(comfy_server, "start", return_value={"ok": False}):
            self.assertEqual(comfy_server.command(args), {"ok": False})

    def test_start_values_are_on_the_lists(self):
        doc = json.loads((PACK / "example_workflows/Generate-pictures.json").read_text())
        words, kind, shape, behind, count, *_ = doc["nodes"][0]["widgets_values"]
        apps.generate_job({**FIELDS, "words": words, "kind": kind, "shape": shape, "behind": behind, "how_many": count})

    def test_first_click_uses_readme_first_setup_model(self):
        """Opening Generate pictures after README's first setup must run on the first click without extra downloads."""
        doc = json.loads((PACK / "example_workflows/Generate-pictures.json").read_text())
        words, kind, shape, behind, count, *_ = doc["nodes"][0]["widgets_values"]
        job = apps.generate_job({**FIELDS, "words": words, "kind": kind, "shape": shape, "behind": behind, "how_many": count})
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        first = json.loads(re.search(r"./art plan '(\{[^']+\})'", readme).group(1))
        self.assertEqual(job["engine"], first["engine"])
        kinds = apps.choices()["kinds"]
        self.assertEqual(kinds[next(iter(kinds))]["engine"], first["engine"])
        for extra in ("Photo", "Painting"):
            self.assertIn(extra, kinds)
            self.assertEqual(kinds[extra]["engine"], "zimage")

    def test_texts_are_plain(self):
        nodes = pack().NODE_CLASS_MAPPINGS
        texts = [spec[1]["tooltip"] for name in ("ArtpipeGenerate", "ArtpipeChange", "ArtpipeCutOut", "ArtpipeResult")
                 for fields in ("required", "optional") for spec in nodes[name].INPUT_TYPES().get(fields, {}).values()]
        texts += [n.DESCRIPTION for n in nodes.values() if hasattr(n, "DESCRIPTION")]
        texts += [i["label"] for p in SCREENS for node in json.loads(p.read_text())["nodes"] for i in node["inputs"] if "label" in i]
        texts += [*apps.choices()["kinds"], *apps.choices()["behind"]]
        engines = {row["engine"] for row in apps.choices()["kinds"].values()} | {"birefnet", "sam3", "seed", "cfg", "prompt", "mask", "alpha"}
        for text in texts:
            self.assertFalse(engines & set(re.findall(r"\w+", text.lower())), text)
            self.assertNotRegex(text.lower(), r"\bdraw")

    def test_pack_opens_no_connection(self):
        text = (PACK / "__init__.py").read_text()
        self.assertNotRegex(text, r"(?m)^\s*(import|from) (socket|http|urllib|requests|aiohttp)")


class Nodes(unittest.TestCase):
    def test_change_pictures_and_sheet_precede_the_note(self):
        nodes = pack()
        context = types.SimpleNamespace(get_executing_context=lambda: None)
        files = [{"filename": "change.png", "subfolder": "artpipe/run", "type": "output"}]
        with mock.patch.dict(sys.modules, {"comfy_execution.utils": context}), \
             mock.patch.object(nodes, "art", return_value={"note": "The sheet outlines visible changes.", "files": files}):
            self.assertEqual(list(nodes.Result().go("page")["ui"]), ["images", "text"])

    def test_change_keeps_the_number_mode_of_a_saved_screen(self):
        nodes = pack()
        workflow = {"id": "example", "nodes": [{"id": 2, "widgets_values": ["x", 1, 9, "randomize"]}]}
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(client_id="browser")))
        with mock.patch.dict(sys.modules, {"server": server}), mock.patch.object(nodes, "picture_file", return_value="a.png"), \
             mock.patch.object(nodes, "_page") as page_:
            nodes.Change().go(None, "2", {}, extra_pnginfo={"workflow": workflow})
            self.assertTrue(page_.call_args.kwargs["automatic_number"])
            self.assertTrue(page_.call_args.kwargs["change_session"].endswith("/browser/example"))
            self.assertNotIn("strength", page_.call_args.kwargs)  # old workflows still use the default
            nodes.Change().go(None, "2", {}, strength=30)
            self.assertEqual(page_.call_args.kwargs["strength"], 30)
            self.assertFalse(page_.call_args.kwargs["automatic_number"])

    def test_a_sentence_reaches_the_result(self):
        nodes = pack()
        with mock.patch.object(nodes, "art", side_effect=nodes.NotYet("Write a few words.")):
            page, = nodes.Generate().go(node="1", words="", kind="Photo", shape="Square", how_many=1, number=1)
        context = types.ModuleType("comfy_execution.utils")
        context.get_executing_context = lambda: None
        with mock.patch.dict(sys.modules, {"comfy_execution": types.ModuleType("comfy_execution"), "comfy_execution.utils": context}):
            self.assertEqual(nodes.Result().go(page), {"ui": {"text": ["Write a few words."]}})

    def test_the_graph_is_handed_back(self):
        nodes = pack()
        with mock.patch.object(nodes, "art", return_value={"last": "1.artpipe.done", "graph": {"1.artpipe.done": {}}}) as art_:
            self.assertEqual(nodes.Generate().go(node="1", words="x"), {"result": (["1.artpipe.done", 0],), "expand": {"1.artpipe.done": {}}})
        self.assertEqual(art_.call_args.args, ("page", {"app": "generate", "words": "x", "prefix": "1.artpipe."}))

    def test_a_name_needs_the_memory_mode_that_loads_the_finder(self):
        nodes = pack()
        prompt = {"1": {"inputs": {"picture": ["2", 0]}}, "2": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}
        nodes.folder_paths.get_annotated_filepath = lambda name: name
        for mode, cpu, what, starts in ((False, False, "the dog", 0), (False, True, " ", 1),
                                        (True, False, "the dog", 1), (True, True, "the dog", 0)):
            comfy = types.ModuleType("comfy")
            comfy.memory_management = types.SimpleNamespace(aimdo_enabled=mode)
            comfy.model_management = types.SimpleNamespace(cpu_mode=lambda: cpu)
            with self.subTest(mode=mode, cpu=cpu, what=what), mock.patch.dict(sys.modules, {"comfy": comfy}), \
                    mock.patch.object(nodes, "art", return_value={"last": "x", "graph": {}}) as art_:
                nodes.CutOut().go(picture=None, what=what, node="1", prompt=prompt)
                self.assertEqual(art_.call_count, starts)
                if starts:
                    fields = art_.call_args.args[1]
                    self.assertIs(fields["cpu"], cpu)
                    self.assertNotIn("device", apps.cutout_job(fields))


    def test_only_a_whole_answer_goes_to_comfyui(self):
        nodes = pack()
        page = {"ok": True, "last": "1.done", "graph": {"1.done": {"class_type": "ArtpipePageDone", "inputs": {}}}}
        files = {"ok": True, "files": [{"filename": "a.png", "subfolder": "artpipe/RUN", "type": "output"}], "note": ""}
        self.assertTrue(nodes.fits("page", page) and nodes.fits("keep", files))
        for half, answer in (("page", None), ("page", []), ("page", 42), ("page", {**page, "ok": "yes"}), ("page", {**page, "last": 1}), ("page", {**page, "last": "2"}),
                             ("page", {**page, "graph": []}), ("page", {**page, "graph": {"1.done": 3}}), ("page", {**page, "graph": {**page["graph"], "2": {}}}),
                             ("page", {**page, "graph": {"1.done": {"class_type": "ArtpipePageDone"}}}), ("page", {**page, "graph": {"1.done": {"class_type": "", "inputs": {}}}}), ("keep", {"ok": True}), ("keep", {**files, "files": ["a.png"]}),
                             ("keep", {**files, "note": ["x"]}), ("keep", {**files, "files": [{"filename": "a.png"}]})):
            self.assertFalse(nodes.fits(half, answer), (half, answer))

    def test_a_broken_start_ends_in_one_sentence_and_a_log(self):
        nodes = pack()
        with tempfile.TemporaryDirectory() as user:
            nodes.folder_paths.get_user_directory = nodes.folder_paths.get_output_directory = nodes.folder_paths.get_temp_directory = lambda: user
            comfy = {"comfy.cli_args": types.SimpleNamespace(args=types.SimpleNamespace(port=1)),
                     "comfy.model_management": types.SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)}
            shapes = [f"print({json.dumps(json.dumps(shape))})" for shape in (
                ["deep inside"], "deep inside", {"ok": False, "details": {"deep inside": 1}}, {"ok": True, "graph": "deep inside"},
                {"code": "page", "error": ["deep inside"]})]
            for code in (*shapes, "raise SystemExit('deep inside')", "print('{\"ok\": false, \"details\": \"deep inside\"}')", "import os; os.abort()",
                         "print('{\"ok\": false, \"code\": \"runtime_home\", \"error\": \"deep inside\"}')"):
                art_py = Path(user, "art.py")
                art_py.write_text(code)
                with self.subTest(code), mock.patch.dict(sys.modules, {"comfy": types.ModuleType("comfy"), **comfy}), mock.patch.object(nodes, "ROOT", Path(user)):
                    with self.assertRaises(nodes.NotYet) as caught:
                        nodes.art("page", {})
                    said, log = str(caught.exception), Path(user, "artpipe-screens.log")
                    self.assertIn("Press Run again", said)
                    self.assertIn(str(log), said)
                    self.assertNotIn("deep inside", said)
                    self.assertLess(len(said), 250)
            self.assertEqual(log.read_text().count("deep inside"), 8)


class Start(unittest.TestCase):
    def test_each_checkout_and_port_has_its_own_path(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict("os.environ", {comfy_launch.PACK_ENV: ""}):
            files = {}
            for checkout in ("one", "two"):
                (Path(home, checkout) / comfy_launch.PACK).mkdir(parents=True)
                for port in (8188, 8190):
                    files[checkout, port] = Path(comfy_launch.start_flags(Path(home, "comfyui"), [], Path(home, checkout), home, port)[1])
            self.assertEqual(len(set(files.values())), 4)
            for (checkout, _), path in files.items():
                self.assertEqual(json.loads(path.read_text())["artpipe_apps"]["custom_nodes"], str(Path(home, checkout, comfy_launch.PACK)))

    def test_a_start_takes_the_pack_of_the_checkout_that_asked(self):
        with mock.patch.dict("os.environ"):
            os.environ.pop(comfy_launch.PACK_FROM, None)
            self.assertEqual(comfy_launch.checkout(), ROOT)
            self.assertEqual(comfy_launch.handed_on()[comfy_launch.PACK_FROM], str(ROOT))     # for the service that starts it
            self.assertEqual(comfy_launch.pack_note(), {})
            with tempfile.TemporaryDirectory() as other:
                os.environ[comfy_launch.PACK_FROM] = other
                self.assertEqual(comfy_launch.checkout(), Path(other))
                self.assertIn(other, comfy_launch.pack_note()["simple_screens"])

    def test_pack_is_loaded_beside_the_pinned_nodes(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict("os.environ", {comfy_launch.PACK_ENV: ""}):
            comfy = Path(home, "comfyui")
            (comfy / "custom_nodes/ComfyUI-Manager").mkdir(parents=True)
            flags = comfy_launch.start_flags(comfy, [], ROOT, home, 8188)
            self.assertEqual(flags[0], "--extra-model-paths-config")
            row = json.loads(Path(flags[1]).read_text())["artpipe_apps"]
            self.assertEqual((row["base_path"], row["custom_nodes"]), (home, str(ROOT / "comfyui_nodes")))
            self.assertEqual(flags[2:], ["--disable-all-custom-nodes", "--whitelist-custom-nodes", "Artpipe"])
            self.assertEqual([p.name for p in (comfy / "custom_nodes").iterdir()], ["ComfyUI-Manager"])

    def test_pack_can_be_left_out(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict("os.environ", {comfy_launch.PACK_ENV: "0"}):
            self.assertEqual(comfy_launch.start_flags(Path(home, "comfyui"), [], ROOT, home, 8188), [])


if __name__ == "__main__":
    unittest.main()
