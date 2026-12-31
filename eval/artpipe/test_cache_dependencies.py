"""./art run --cache never delivers an old result when a linked or neighbouring file changed."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import wave

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))
import block_needs
import execution
import fake_resvg
import main
import test_capability_trace
import vectorise
from capabilities.trace import run as trace_run
from runs import Run


class CacheDependencies(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(exist_ok=True, parents=True)
        base = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        self.home, self.tree = base / "runtime", base / "checkout"
        self.home.mkdir()
        self.tree.mkdir()
        self.enterContext(mock.patch.object(main, "ROOT", self.tree))
        self.enterContext(mock.patch.object(main, "OUT", self.home / "output/artpipe"))
        self.enterContext(mock.patch.object(main, "locks", return_value=[]))
        self.enterContext(mock.patch.object(execution, "_backend", return_value={"test": 1}))
        self.enterContext(mock.patch.object(execution, "fingerprint", return_value={"code": "1"}))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def picture(self, name, colour):
        path = self.tree / name
        path.parent.mkdir(exist_ok=True)
        Image.new("RGBA", (64, 64), colour).save(path)

    def sound(self, name, seconds):
        with wave.open(str(self.tree / name), "wb") as out:
            out.setparams((1, 2, 16000, 0, "NONE", ""))
            out.writeframes(b"\x00\x02\x00\xfe" * int(8000 * seconds))

    def step(self, kind, cache=True, **options):
        run = Run(self.tree, main.run({"steps": [{"id": "it", "kind": kind, "seed": 1, **options}]}, cache=cache)["manifest"],
                  self.home)
        folder = run.verified("it").parent
        return (run.done["it"].get("cache") or {}).get("state"), {
            p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.suffix in (".png", ".wav")}

    def test_recovery_repeats_only_consumers_of_changed_layer_images(self):
        from PIL import Image

        self.picture("paint.png", "red")
        doc = {"schema": "artpipe.layerset/1", "canvas": {"width": 64, "height": 64},
               "layers": [{"name": "Paint", "image": "paint.png", "z": 0}]}
        (self.tree / "set.json").write_text(json.dumps(doc))
        export = dict(kind="layerexport", layerset="set.json", formats=["parts"])
        independent = dict(id="keep", kind="webimage", input="fixed.png")
        self.picture("fixed.png", "green")
        job = {"steps": [dict(id="first", kind="layerfill", layerset="set.json", engine="cpu"),
                         dict(export, id="used", layerset="@first"),
                         independent, dict(id="last", **export), dict(export, id="after", layerset="@first")]}
        dispatch = execution.dispatch

        def stop(step, *args, **kwargs):
            if step["id"] == "last":
                raise ValueError("stop")
            return dispatch(step, *args, **kwargs)

        with mock.patch.object(execution, "dispatch", stop), self.assertRaises(RuntimeError) as failure:
            main.run(job)
        run = Run(self.tree, failure.exception.manifest, self.home)
        # `after` needs `first` alone, so the failure of `last` does not end it.
        self.assertEqual(list(run.remaining()["carried"]), ["first", "used", "keep", "after"])
        with mock.patch.object(execution, "dispatch", stop), self.assertRaises(RuntimeError) as second:
            main.run(run.remaining())
        repeated = Run(self.tree, second.exception.manifest, self.home)
        self.picture("paint.png", "blue")
        rest = run.remaining()
        again = repeated.remaining()["steps"]
        self.assertEqual({s["id"]: s for s in again}, {s["id"]: s for s in rest["steps"]})
        self.assertEqual([s["id"] for s in again], ["first", "used", "after", "last"])     # a source before what needs it
        self.assertEqual(list(rest["carried"]), ["keep"])
        fresh = Run(self.tree, main.run(rest)["manifest"], self.home)
        for name in ("used", "last"):
            with Image.open(next((fresh.folder / name).rglob("*.png"))) as im:
                self.assertEqual(im.getpixel((10, 10))[:3], (0, 0, 255))
        with self.assertRaisesRegex(ValueError, "recover"):
            run.remaining(retry=True)
        del run.state["source_companions"]
        main.write(run.folder / "manifest.json", run.state)
        with mock.patch.object(sys, "argv", ["art", "recover", run.manifest, "--brief"]):
            self.assertIn("did not record", " ".join(main.main()["warnings"]))

    def stopped(self, job, *names):
        dispatch = execution.dispatch

        def stop(step, *args, **kwargs):
            if step["id"] in names:
                raise ValueError("stop")
            return dispatch(step, *args, **kwargs)

        with mock.patch.object(execution, "dispatch", stop), self.assertRaises(RuntimeError) as failure:
            main.run(job)
        return Run(self.tree, failure.exception.manifest, self.home)

    def layered(self):
        self.picture("paint.png", "red")
        self.picture("fixed.png", "green")
        (self.tree / "set.json").write_text(json.dumps({
            "schema": "artpipe.layerset/1", "canvas": {"width": 64, "height": 64}, "layers": [{"name": "Paint", "image": "paint.png", "z": 0}]}))

    def test_recovery_follows_layouts_views_direction_sheets_and_datasets(self):
        from step_cache import sha

        dispatch = execution.dispatch
        self.picture("fixed.png", "green")
        for name in ("in/paint.png", "in/atlas.png", "in/front.png", "in/cup.png", "far/paint.png"):
            self.picture(name, "red")
        size = {"w": 64, "h": 64}
        view = dict(schema="artpipe.views.v1", reference="front.png", camera={"elevation_deg": 0.0}, views=[
            dict(name="front", file="front.png", yaw=0.0, pitch=0.0)], scale={"canvas": [64, 64], "ground_y_px": 60, "figure_height_px": 55})
        for name, doc in {
            "in/layout.json": {"layers": [{"image": "paint.png"}]},
            "in/far.json": {"layers": [{"input": "far/paint.png"}]},
            "in/full.json": {"layers": [{"input": str(self.tree / "far/paint.png")}]},
            "in/views.json": view,
            "in/atlas.json": {"frames": [{"frame": {"x": 0, "y": 0, **size}, "rotated": False, "trimmed": False, "sourceSize": size,
                                          "spriteSourceSize": {"x": 0, "y": 0, **size},
                                          "duration": 100, "pivot": {"x": 0.5, "y": 1.0}}],
                              "meta": {"image": "atlas.png", "size": size}},
            "in/dirsprite.json": dict(schema="artpipe.dirsprite.v1", atlas="atlas.json", durations_ms=[100],
                                      directions=[dict(index=0, angle=0)],
                                      clips=[dict(name="idle", count=1, loop=True, directions=[dict(index=0, offset=0)])]),
            "in/dataset.json": {"splits": {"train": {"index": "metadata.jsonl"}}},
        }.items():
            (self.tree / name).write_text(json.dumps(doc))
        (self.tree / "in/metadata.jsonl").write_text('{"file_name": "cup.png", "text": "a cup"}\n')
        recolor = [dict(name="coat", source_color="#ff0000", color="#00ff00")]
        # the copy the block itself calls: another test in the same process may have loaded the module again
        profiles = main.steer.registry.hook("loratrain", "weights").__globals__["model_profiles"]

        def train(step, dest, *args, **kwargs):         # training needs a card
            if step["kind"] != "loratrain":
                return dispatch(step, dest, *args, **kwargs)
            (dest / "lora.safetensors").write_bytes(b"adapter")
            return dest / "lora.safetensors", {"sha256": sha(dest / "lora.safetensors")}

        for picture, used in (
            ("in/paint.png", dict(kind="compose", input="in/layout.json")),
            ("in/paint.png", dict(kind="layers", input="in/layout.json")),
            ("far/paint.png", dict(kind="compose", input="in/far.json")),
            ("far/paint.png", dict(kind="compose", input="in/full.json")),
            ("in/front.png", dict(kind="multiview", base="in/views.json", recolor=recolor)),
            ("in/atlas.png", dict(kind="animexport", input="in/dirsprite.json")),
            ("in/cup.png", dict(kind="loratrain", dataset="in/dataset.json")),
        ):
            with (self.subTest(**used), mock.patch.object(execution, "dispatch", train),
                  mock.patch.object(main, "diagnostic_hardware", return_value={}), mock.patch("ways.require_card"),
                  mock.patch.object(profiles, "weight_rows", return_value=[])):
                self.picture(picture, "red")
                run = self.stopped({"steps": [dict(used, id="used"), dict(id="keep", kind="webimage", input="fixed.png"),
                                              dict(id="last", kind="webimage", input="fixed.png")]}, "last")
                self.assertEqual(list(run.remaining()["carried"]), ["used", "keep"])
                self.picture(picture, "blue")
                notes = []
                rest = run.remaining(notes=notes)
                self.assertEqual([[step["id"] for step in rest["steps"]], list(rest["carried"])], [["used", "last"], ["keep"]])
                self.assertIn("changed. Repeating", " ".join(notes))

    def test_recovery_keeps_finished_steps_whose_files_are_gone_or_edited(self):
        self.layered()
        run = self.stopped({"steps": [dict(id="used", kind="layerexport", layerset="set.json", formats=["parts"]),
                                      dict(id="last", kind="webimage", input="fixed.png")]}, "last")
        document = (self.tree / "set.json").read_text()
        for name, change in (("picture gone", lambda: (self.tree / "paint.png").unlink()),
                             ("document edited", lambda: (self.tree / "set.json").write_text(document.replace("paint.png", "fixed.png"))),
                             ("document gone", lambda: (self.tree / "set.json").unlink())):
            with self.subTest(name):
                change()
                notes = []
                rest = run.remaining(notes=notes)
                self.assertEqual([[step["id"] for step in rest["steps"]], list(rest["carried"])], [["last"], ["used"]])
                self.assertEqual(len(notes), 1)
                self.assertIn("Its result is kept", notes[0])
                self.assertEqual(run.remaining(retry=True), rest)
        local = run.store.local
        with mock.patch.object(run.store, "local", side_effect=lambda ref: local(ref) if ref != "set.json" else local("/elsewhere/set.json")):
            self.assertEqual(run.remaining(), rest)

    def test_recovery_reconnects_a_step_named_with_its_run(self):
        self.layered()
        export = dict(kind="layerexport", formats=["parts"])
        run = self.stopped({"steps": [dict(id="first", kind="layerfill", layerset="set.json", engine="cpu"),
                                      dict(export, id="used", layerset="@first")]}, "used")
        rest = run.remaining()
        rest["steps"][0]["layerset"] = f"@{run.folder.name}:first"         # as a trained adapter is named
        again = self.stopped(rest, "used")
        self.assertEqual([step["id"] for step in again.remaining()["steps"]], ["used"])
        self.picture("paint.png", "blue")
        self.assertEqual([(step["id"], step["layerset"]) for step in again.remaining()["steps"]], [("first", "set.json"), ("used", "@first")])

    @unittest.skipIf(os.name == "nt", "creating a link can need extra rights")
    def test_a_neighbour_linked_from_another_folder_counts_by_its_content(self):
        self.picture("in/cup.png", "green")
        (self.tree / "notes.json").write_text("{}")
        (self.tree / "in/notes.json").symlink_to(self.tree / "notes.json")
        states = [self.step("webimage", input="in/cup.png")[0] for _ in range(2)]
        (self.tree / "notes.json").write_text("[]")
        states.append(self.step("webimage", input="in/cup.png")[0])
        self.assertEqual(states, ["miss", "hit", "miss"])

    def test_companions_follow_pages_frames_and_external_gltf_data(self):
        from step_cache import companions, sha
        import struct

        self.picture("sheet.png", "blue")
        self.picture("frames/0000.png", "green")
        (self.tree / "data file.bin").write_bytes(b"vertex")
        for name in ("in/mask.png", "in/atlas.png", "in/cup.png"):
            self.picture(name, "red")
        (self.tree / "in/atlas.json").write_text(json.dumps({"frames": [], "meta": {"image": "atlas.png"}}))
        (self.tree / "in/metadata.jsonl").write_text('{"file_name": "cup.png", "text": "a cup"}\n\n')
        (self.tree / "in/views.json").write_text(json.dumps({"schema": "artpipe.views.v1", "views": [{"file": "cup.png"}]}))
        for name, doc, leaves in [
            ("sheet.json", {"meta": {"pages": [{"image": "sheet.png"}]}}, ["sheet.png"]),
            ("tracks.json", {"frames": [{"coat": {"mask": "sheet.png"}}]}, ["sheet.png"]),
            ("frames.json", {"schema": "artpipe.frames.v1"}, ["frames"]),
            ("frames.json", {"count": 1}, ["frames"]),
            ("flipbook.json", {"schema": "artpipe.flipbook.v1", "image": "sheet.png", "uvs": []}, ["sheet.png"]),
            ("elements.json", {"schema": "artpipe.layerelements/1", "elements": [{"mask": "sheet.png", "alpha": None}]}, ["sheet.png"]),
            ("flatlit.json", {"schema": "artpipe.flatlit/1", "files": {"source": "sheet.png"},
                              "layers": [{"files": {"normal": "frames/0000.png"}}]}, ["sheet.png", "frames/0000.png"]),
            ("set.json", {"layers": [{"image": "sheet.png", "completed": "frames/0000.png"}],
                          "schema": "artpipe.layerset/1"}, ["sheet.png", "frames/0000.png"]),
            ("layout.json", {"layers": [{"image": "sheet.png", "mask": "in/mask.png"}, {"input": "frames/0000.png"}, "gone.png"]},
             ["sheet.png", "in/mask.png", "frames/0000.png"]),
            ("dirsprite.json", {"schema": "artpipe.dirsprite.v1", "atlas": "in/atlas.json"}, ["in/atlas.json", "in/atlas.png"]),
            ("dataset.json", {"splits": {"train": {"index": "in/metadata.jsonl"}, "validation": {"index": "held.jsonl"}}},
             ["in/metadata.jsonl", "in/cup.png"]),
            ("views.json", {"schema": "artpipe.views.v1", "reference": "sheet.png", "views": [{"name": "front", "file": "in/cup.png"}]},
             ["sheet.png", "in/cup.png"]),
            ("frames.json", {"schema": "artpipe.frames.v1", "views_record": "in/views.json"}, ["frames", "in/views.json", "in/cup.png"]),
            ("scene.gltf", {"buffers": [{"uri": "data%20file.bin"}], "images": [
                {"uri": "data:image/png;base64,YQ=="}, {"uri": "sheet.png"}]}, ["sheet.png", "data file.bin"]),
            ("scene.glb", {"images": [{"uri": "sheet.png"}]}, ["sheet.png"]),
        ]:
            path = self.tree / name
            data = json.dumps(doc).encode()
            if name.endswith(".glb"):
                data += b" " * (-len(data) % 4)
                data = struct.pack("<4sIII4s", b"glTF", 2, len(data) + 20, len(data), b"JSON") + data
            path.write_bytes(data)
            self.assertEqual(set(companions(path, main.local)), set(leaves))
        self.assertEqual(companions(path, main.local)["sheet.png"], sha(self.tree / "sheet.png"))
        self.sound("in/hum.wav", 1)                     # only a layout names files of the project
        (self.tree / "audio.json").write_text("{}")
        (self.tree / "in/frames.json").write_text('{"schema": "artpipe.frames.v1"}')
        for name in ("in/hum.wav", "in/frames.json"):
            self.assertEqual(companions(self.tree / name, main.local), {})

    def encode(self):
        self.picture("panel.png", "red")
        job = {"steps": [{"id": "panel", "kind": "webimage", "input": "panel.png", "seed": 1}]}
        return main.run(job, cache=True)["manifest"]

    def test_final_checkpoint_survives_owner_exit(self):
        from argparse import Namespace

        manifest = self.encode()
        path = self.home / manifest
        state = json.loads(path.read_text())
        state["state"] = "running"
        path.write_text(json.dumps(state))
        args = Namespace(outputs=False, full=False, max_bytes=2048)
        with mock.patch("runs.runner_exited", return_value=True):
            record = Run(self.tree, manifest, self.home)
            status = main.run_status(record, args, {})
            self.assertEqual(status["state"], "ok")
            self.assertEqual(status["next"], f"./art bundle {record.manifest} panel")
            self.assertEqual(record.state["state"], "running")
            state["steps"].clear()
            path.write_text(json.dumps(state))
            self.assertEqual(Run(self.tree, manifest, self.home).observed()["state"], "interrupted")

    def test_no_space_during_optional_cache_publish(self):
        import errno

        rename = Path.rename

        def full(path, target):
            if path.parent.name.startswith(".publish-"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return rename(path, target)

        with mock.patch.object(Path, "rename", full):
            record = Run(self.tree, self.encode(), self.home)
        self.assertTrue(record.verified("panel").is_file())
        self.assertIn("No space", " ".join(record.warnings()["panel"]))
        self.assertEqual(list(execution.step_cache.Cache(self.home).root.iterdir()), [])

    def test_a_layer_set_whose_picture_changed_is_run_again(self):
        self.picture("source.png", "green")              # what the layers show together, whatever the hidden one holds
        self.picture("cover.png", "green")
        (self.tree / "layerset.json").write_text(json.dumps({
            "schema": "artpipe.layerset/1", "canvas": {"width": 64, "height": 64},
            "layers": [{"name": "Paint", "image": "paint.png", "z": 0}, {"name": "Cover", "image": "cover.png", "z": 1}]}), encoding="utf-8")
        for kind, options in (("layerfill", {"engine": "cpu"}), ("layerexport", {"formats": ["parts"]}),
                              ("layerclean", {"input": "source.png", "unmix": False}),
                              ("layershadow", {"input": "source.png", "engine": "cpu"})):
            with self.subTest(kind=kind):
                options["layerset"] = "layerset.json"
                self.picture("paint.png", "red")
                red = self.step(kind, **options)
                self.picture("paint.png", "#0000ff80" if kind == "layerclean" else "blue")
                blue = self.step(kind, **options)
                self.assertEqual((red[0], blue[0]), ("bypass", "bypass"))
                self.assertNotEqual(red[1], blue[1])
                self.assertEqual(blue[1], self.step(kind, cache=False, **options)[1])

    def test_a_sidecar_that_appears_changes_or_goes_gives_a_new_result(self):
        self.sound("hit.wav", .5)
        self.sound("bed.wav", 2)
        side = self.tree / "audio.json"

        def mix(**options):
            return self.step("mixpreview", effects=["hit.wav"], music=["bed.wav"], **options)
        bare = mix()
        self.assertEqual([bare[0], mix()], ["miss", ("hit", bare[1])])
        side.write_text('{"loop_samples":[0,8000]}', encoding="utf-8")
        looped = mix()
        self.assertEqual(looped[0], "miss")
        self.assertNotEqual(looped[1], bare[1])
        self.assertEqual(looped[1], mix(cache=False)[1])
        side.write_text('{"loop_samples":[0,4000]}', encoding="utf-8")
        self.assertEqual(mix()[0], "miss")
        side.unlink()
        self.assertEqual(mix(), ("hit", bare[1]))

    def test_plain_pictures_still_hit_and_a_crowded_folder_does_not(self):
        self.picture("in/panel.png", "teal")

        def web(source):
            return self.step("webimage", input=source, formats=["webp"])[0]
        self.assertEqual([web("in/panel.png"), web("in/panel.png")], ["miss", "hit"])
        for i in range(execution.MAX_BESIDE + 1):
            (self.tree / f"in/{i}.json").write_text("{}", encoding="utf-8")
        self.assertEqual(web("in/panel.png"), "bypass")

    def fake_tracer(self):
        """Stand-ins for the tracer and the SVG renderer, so that trace needs no installed package."""
        tool = self.home / "vtracer"
        test_capability_trace._write_fake_vtracer(tool)
        self.enterContext(mock.patch.object(block_needs, "commands", return_value=[]))
        self.enterContext(mock.patch.object(vectorise, "load_resvg", lambda: fake_resvg))
        self.enterContext(mock.patch.object(trace_run, "find_vtracer", return_value=str(tool)))

    def test_a_result_that_names_its_input_is_not_reused_for_another_name(self):
        self.fake_tracer()
        self.picture("first.png", "teal")
        (self.tree / "second.png").write_bytes((self.tree / "first.png").read_bytes())

        def trace(source):
            job = {"steps": [{"id": "it", "kind": "trace", "seed": 1, "input": source}]}
            run = Run(self.tree, main.run(job, cache=True)["manifest"], self.home)
            named = json.loads(run.verified("it", "trace.json").read_text(encoding="utf-8"))["source"]["file"]
            return run.done["it"]["cache"]["state"], named
        self.assertEqual([trace(name) for name in ("first.png", "second.png", "first.png", "second.png")],
                         [("miss", "first.png"), ("miss", "second.png"), ("hit", "first.png"), ("hit", "second.png")])

    def test_a_chained_job_hits_on_its_second_run_whatever_its_steps_are_called(self):
        self.fake_tracer()
        self.picture("panel.png", "teal")

        def chain(first):
            result = main.run({"steps": [
                {"id": first, "kind": "recolour", "seed": 1, "input": "panel.png", "hue": 30},
                {"id": "last", "kind": "trace", "seed": 1, "input": f"@{first}"}]}, cache=True)
            done = Run(self.tree, result["manifest"], self.home).done
            return [done[name]["cache"]["state"] for name in (first, "last")]
        self.assertEqual([chain("warm"), chain("warm"), chain("other")], [["miss"] * 2, ["hit"] * 2, ["hit"] * 2])

    def test_only_files_that_cannot_name_others_are_reused(self):
        self.picture("frames/1.png", "teal")
        (self.tree / "notes.json").write_text("{}", encoding="utf-8")
        for name in ("rig.glb", "page.svg", "set.json", "words.txt", "bare"):
            (self.tree / name).write_bytes(b"x")

        def beside(name):
            with (mock.patch.object(execution.registry, "inputs", return_value=[({"input": name}, "input", "input")])):
                return execution._beside({}, {name: self.tree / name})
        for name in ("rig.glb", "page.svg", "set.json", "words.txt", "bare"):
            self.assertIsNone(beside(name), name)
        self.assertEqual([row["role"] for row in beside("frames")],
                         ["input/name", "input/beside/notes.json", "input/beside/set.json"])
        (self.tree / "frames/frames.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(beside("frames"))

    def test_a_neighbour_that_changes_during_the_step_is_not_kept(self):
        self.picture("panel.png", "teal")
        side, rows = self.tree / "panel.json", [[], [{"role": "input/beside/panel.json", "sha256": "0"}]]
        with mock.patch.object(execution, "_beside", side_effect=rows):
            self.assertEqual(self.step("webimage", input="panel.png", formats=["webp"])[0], "miss")
        self.assertFalse(side.exists())
        self.assertEqual(self.step("webimage", input="panel.png", formats=["webp"])[0], "miss")


if __name__ == "__main__":
    unittest.main()
