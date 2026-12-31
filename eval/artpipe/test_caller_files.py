"""Files a caller hands to a step: what is certain is refused, a doubt is a note, and a failed run names the file. Needs no NumPy."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import caller_files
import main
import registry
import shapes


def broken(doc, place, value):
    doc = copy.deepcopy(doc)
    at = doc
    for key in place[:-1]:
        at = at[key]
    if value == "DEL":
        del at[place[-1]]
    else:
        at[place[-1]] = value
    return doc


ELEMENTS = {"schema": "artpipe.layerelements/1", "width": 8, "height": 8,
            "elements": [{"name": "body", "mask": "p.png"}, {"name": "head", "mask": "p.png"}]}
TREE = {"parts": [{"name": "body", "parent": None}, {"name": "head", "parent": "body", "joint": {"x": 4, "y": 4}}]}
LAYERS = {"schema": "artpipe.layerset/1", "canvas": {"width": 8, "height": 8}, "layers": [{"name": "a", "image": "p.png", "z": 0}]}
LIT = {"schema": "artpipe.flatlit/1", "canvas": {"width": 8, "height": 8}, "files": {"source": "p.png"},
       "layers": [{"name": "a", "group": [], "files": {name: "p.png" for name in caller_files.MAPS}}]}
RELIT = {"schema": "artpipe.flatlit/1", "canvas": {"width": 8, "height": 8}, "light": {},
         "layers": [{"name": "a", "files": {name: "p.png" for name in ("albedo", "shading", "highlight", "normal", "depth", "residual", "mask")}}]}
LAYOUT = {"size": [8, 8], "layers": [{"image": "p.png", "name": "a"}]}
CLOTH = {"vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "triangles": [[0, 1, 2]]}
RIG = {"bones": [{"name": "hip", "length": 9}], "springs": [{"name": "s", "parent": "hip", "links": 2, "link_length": 4}]}
ATLAS = {"frames": [{"frame": {"x": 0, "y": 0, "w": 8, "h": 8}, "duration": 90, "pivot": {"x": .5, "y": .5}}],
         "meta": {"image": "p.png", "size": {"w": 8, "h": 8}}}
MOVE = {"schema": "artpipe.animexport.v1", "image": "p.png", "size": [8, 8], "frames": [{"rect": [0, 0, 8, 8]}],
        "clips": [{"name": "go", "keys": [{"frame": 0, "duration_ms": 90}]}]}
CUES = [{"start": 0, "end": 1, "text": "Hello"}]
SCRIPT = {"speakers": {"a": {"voice": "af_heart", "engine": "kokoro"}}, "lines": [{"id": "l1", "speaker": "a", "text": "Hello."}]}
SPLIT = {"splits": {"train": {"index": "train.jsonl"}}}
GRAPH = {"1": {"class_type": "A", "inputs": {"x": ["2", 0]}}, "2": {"class_type": "B", "inputs": {}}}

# kind, role, a good file, the place that breaks (None: missing), what stands there then, what the message says
DOUBTS = [
    ("layeredge", "elements", ELEMENTS, ("elements", 0, "mask"), 7, r"elements\[0\]\.mask must match one of .*, found 7"),
    ("livesplash", "layerset", LAYERS, ("layers", 0, "z"), None, r"layers\[0\]\.z must be num \(a number\), found null"),
    ("livesplash", "layerset", LAYERS, ("canvas",), "DEL", "the file needs canvas"),
    ("relight", "input", RELIT, ("layers", 0, "files", "depth"), "DEL", r"layers\[0\].files needs depth"),
    ("turn3d", "bundle", LIT, ("canvas", "width"), 9, "canvas is 9 x 8, but p.png is 8 x 8"),
    ("clothbake", "mesh", CLOTH, ("triangles", 0), [0, 1, 9], r"triangles\[0\] is \[0, 1, 9\], expected vertex numbers from 0 to 2"),
    ("haircards", "input", [[[0, 0, 0], [0, 1, 0]]], (0,), [[0, 0, 0]], r"\[0\] must be a list of at least 2, found 1"),
    ("secmotion", "input", RIG, ("springs", 0, "parent"), "zz", r"springs\[0\]\.parent references unknown bone zz"),
    ("secmotion", "input", RIG, ("bones", 0, "keys"), 7, r"bones\[0\]\.keys must match one of null or a list, found 7"),
    ("animmeta", "input", ATLAS, ("frames", 0, "duration"), "DEL", r"frames\[0\] needs duration in milliseconds"),
    ("animmeta", "input", ATLAS, ("frames", 0, "frame", "w"), "wide", r"frames\[0\]\.frame\.w must be num \(a number\), found the text \"wide\""),
    ("tpjson", "input", MOVE, ("clips", 0, "keys", 0, "frame"), 5, r"clips\[0\]\.keys\[0\]\.frame is 5, expected 0 to 0"),
    ("subtitles", "input", CUES, (0, "text"), "DEL", r"\[0\] needs text, found an object with start, end"),
    ("faceanim", "cues", CUES, (0, "end"), 0, r"\[0\] must end after it starts"),
    ("voicefx", "mouth", {"mouthCues": [{"start": 0, "end": 1, "value": "A"}], "metadata": {"duration": 1}},
     ("metadata",), "DEL", "the file needs metadata, found"),
    ("dialoguebank", "script", SCRIPT, ("lines",), {}, "lines must be a list, found an empty object"),
]

# kind, role, a file that no reader can use, what the refusal says
CERTAIN = [
    ("layeredge", "elements", broken(ELEMENTS, ("elements", 1, "mask"), "gone.png"), r"elements\[1\]\.mask names gone.png, which does not lie beside"),
    ("livesplash", "layerset", broken(LAYERS, ("layers", 0, "image"), "gone.png"), r"layers\[0\]\.image names gone.png"),
    ("turn3d", "bundle", broken(LIT, ("layers", 0, "files", "normal"), "gone.png"), r"layers\[0\]\.files\.normal names gone.png"),
    ("animmeta", "input", broken(ATLAS, ("meta", "image"), "gone.png"), "image names gone.png"),
    ("loratrain", "dataset", {"splits": {"train": {"index": "no.jsonl"}}}, "splits.train.index names no.jsonl"),
    ("refset", "spec", {"schema": "artpipe.refset.result.v1"}, "is another kind of record: schema must be artpipe.refset, found artpipe.refset.result.v1"),
    *(("relight", "input", broken(RELIT, ("layers", 0, "files", name), "gone.png"), rf"layers\[0\]\.files\.{name} names gone.png")
      for name in ("albedo", "depth", "residual", "mask")),
    ("relight", "input", ELEMENTS, "schema must be artpipe.flatlit or artpipe.layerset, found artpipe.layerelements/1"),
]

EDITED = {**LAYERS, "canvas": {"width": 8.0, "height": 8}, "provenance": [{"step": "edit"}],
          "layers": [{**LAYERS["layers"][0], "provenance": [{"step": "edit"}]}]}
CELL = ATLAS["frames"][0]
VIEWS = {"schema": "artpipe.dirsprite.v1", "atlas": "atlas.json", "size": [8, 8], "pivot": [.5, .5], "durations_ms": [90],
         "camera": {"type": "orthographic", "ortho_scale": 1, "elevation": 0}, "directions": [{"index": 0, "angle": 0, "mirror_x": False, "source": 0}],
         "clips": [{"name": "go", "loop": True, "events": [], "durations_ms": [90], "directions": [{"offset": 0, "sockets": [{"hand": [1, 2]}]}]}]}
LOOK = {"schema": "artpipe.look.v1", "model": "klein", "style": "", "palette": [], "references": [], "sha256": {}, "loras": [],
        "seed_policy": "step", "look_hash": "abc"}

# kind, role, a file that is unlike the usual one and still read, further fields of the step
USABLE = [
    ("relight", "input", broken(RELIT, ("layers", 0, "files", "mask"), "DEL"), {}), ("relight", "input", EDITED, {}), ("layerexport", "layerset", EDITED, {}),
    ("subtitles", "input", {"cues": CUES}, {"structured": True}), ("subtitles", "input", {"cues": CUES}, {"format": "ttml"}),
    ("lookreview", "look", LOOK, {}), ("portraitset", "look", LOOK, {}),
    ("tpjson", "input", {"frames": [CELL, {**CELL, "page": 1}],
                         "meta": {"pages": [{"image": name, "size": {"w": 8, "h": 8}} for name in ("p.png", "b.png")]}}, {}),
    ("animmeta", "input", {**ATLAS, "schema": "studio/1", "meta": {"image": "p.png", "size": {"w": 8.0, "h": 8}, "padding": 0.0}}, {}),
    ("tpjson", "input", {**ATLAS, "schema": "studio/1", "meta": {**ATLAS["meta"], "padding": 0.0}}, {}),
    ("tpjson", "input", {**ATLAS, "frames": [{**CELL, "pivot": [.5, .25], "sourceSize": None, "sourceOffset": None}]}, {}),
    ("tpjson", "input", VIEWS, {}),
    ("billboardfx", "input", {**ATLAS, "meta": {"size": {"w": 8, "h": 8}}}, {"sheet": "p.png"}),
    ("billboardfx", "input", {**ATLAS, "meta": {**ATLAS["meta"], "image": "folder/p.png"}}, {"sheet": "p.png"}),
    ("pixelanim", "atlas", {"frames": [{"frame": CELL["frame"], "rotated": False, "trimmed": False}], "meta": {"columns": 1}}, {}),
    ("faceanim", "cues", {"mouthCues": CUES}, {}), ("voicefx", "cues", [{"start": 0, "end": 0, "text": "rest"}, *CUES], {}),
    ("atlasmips", "input", {"meta": {"image": "p.png"}, "frames": None}, {}),
    ("animmeta", "metadata", {"events": None}, {}),
    ("compose", "input", {"size": [8, 8]}, {"layers": [{"image": "p.png"}]}),
    ("layeredge", "elements", {**ELEMENTS, "elements": []}, {}), ("layeredge", "elements", broken(ELEMENTS, ("elements", 0, "name"), 7), {}),
]


def picture(side):
    """A square transparent PNG."""
    def chunk(name, data):
        return len(data).to_bytes(4, "big") + name + data + zlib.crc32(name + data).to_bytes(4, "big")
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", side.to_bytes(4, "big") * 2 + b"\x08\x06\0\0\0")
            + chunk(b"IDAT", zlib.compress((b"\0" * (1 + 4 * side)) * side)) + chunk(b"IEND", b""))


class CallerFiles(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.folder / "p.png").write_bytes(picture(8))
        (self.folder / "train.jsonl").write_text(json.dumps({"file_name": "p.png", "text": "a cup"}) + "\n")

    def write(self, doc, name="given.json"):
        path = self.folder / name
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
        return path

    def step(self, kind, role, doc, name="given.json", **more):
        self.write(doc, name)
        if (kind, role) == ("edit", "review"):
            return {"id": "a", "kind": kind, "input": "@x", "cleanup": {"review": name}}
        many = kind in registry.PLUGINS and registry.PLUGINS[kind]["inputs"][role].get("many")
        return {"id": "a", "kind": kind, role: [name] if many else name, **more}

    def local(self, name):
        return self.folder / name

    def test_a_doubt_names_file_field_finding_and_expectation_and_refuses_nothing(self):
        for kind, role, good, place, value, says in DOUBTS:
            with self.subTest(kind=kind, place=place):
                self.assertEqual(caller_files.notes([self.step(kind, role, good)], self.local), [])
                step = self.step(kind, role, broken(good, place, value))
                caller_files.refuse(step, self.local)
                note, = caller_files.notes([step], self.local)
                self.assertRegex(note, f"^a: this probably fails in the run: {role} file given.json.*{says}")

    def test_only_what_is_certain_is_refused(self):
        for kind, role, doc, says in CERTAIN:
            with self.subTest(kind=kind, says=says), self.assertRaisesRegex(ValueError, f"^{role} file given.json.*{says}"):
                caller_files.refuse(self.step(kind, role, doc), self.local)

    def test_text_that_is_no_json_is_refused_and_any_json_is_not(self):
        for kind, role in caller_files.FILES:
            for text, says in (("", "is empty"), ('{"a": [1,', "is not valid JSON: .* at line 1, column ")):
                with self.subTest(kind=kind, role=role, text=text), self.assertRaisesRegex(ValueError, f"^{role} file given.json {says}"):
                    caller_files.refuse(self.step(kind, role, text), self.local)
            for text in ("7", "null", "[]", "[null]", '"zz"', "{}", '{"schema": "studio/1", "elements": 7, "layers": [7], "meta": 7}'):
                with self.subTest(kind=kind, role=role, text=text):
                    step = self.step(kind, role, text)
                    caller_files.refuse(step, self.local)
                    list(caller_files.doubts(step, self.local))

    def test_whatever_a_reader_takes_stays_allowed(self):
        for kind, role, doc, more in USABLE:
            with self.subTest(kind=kind, doc=doc):
                caller_files.refuse(self.step(kind, role, doc, **more), self.local)

    def test_segment_parts_json_accepted_for_layeredge_and_layershadow(self):
        seg = {
            "schema": "artpipe.segment/1", "size": [8, 8], "image": "p.png",
            "parts": [
                {"name": "caster", "found": True, "mask": "p.png"},
                {"name": "missing_one", "found": False, "mask": None},
            ],
        }
        for kind in ("layeredge", "layershadow"):
            with self.subTest(kind=kind):
                step = self.step(kind, "elements", seg, name="parts.json")
                caller_files.refuse(step, self.local)
                self.assertEqual(caller_files.notes([step], self.local), [])
                bad = broken(seg, ("parts", 0, "mask"), "gone.png")
                with self.assertRaisesRegex(ValueError, r"parts\[0\]\.mask names gone.png"):
                    caller_files.refuse(self.step(kind, "elements", bad, name="parts.json"), self.local)

    def test_an_error_of_the_step_is_led_by_the_doubt(self):
        step = self.step("faceanim", "cues", [{"start": 1, "end": 0, "text": "Hi"}])
        self.assertEqual(caller_files.explain(step, self.local, KeyError("end")),
                         "cues file given.json: [0] must end after it starts, found start 1 and end 0 (the step says: 'end')")
        self.assertEqual(caller_files.explain(self.step("faceanim", "cues", CUES), self.local, ValueError("no card")), "no card")

    def test_a_byte_order_mark_is_named_when_a_reader_trips_over_it(self):
        step = self.step("voicefx", "cues", "\ufeff" + json.dumps(CUES))
        caller_files.refuse(step, self.local)
        self.assertEqual(caller_files.notes([step], self.local), [])
        self.assertIn("cues file given.json starts with a byte order mark; save it as UTF-8 without BOM",
                      caller_files.explain(step, self.local, ValueError("Unexpected UTF-8 BOM (decode using utf-8-sig)")))

    def test_planning_leaves_a_large_file_to_the_run(self):
        step = self.step("faceanim", "cues", "{")
        with mock.patch.object(caller_files, "LIMIT", 0):
            caller_files.refuse(step, self.local)
            self.assertEqual(caller_files.notes([step], self.local), [])
        self.assertEqual(len(list(caller_files.doubts(step, self.local))), 1)

    def test_part_tree_beside_the_elements(self):
        for doc, says in ((broken(TREE, ("parts", 1, "joint"), [4, 4]), r"parts\[1\]\.joint must match one of null or an object with x, y"),
                          ("{", "is not valid JSON"), (TREE, None)):
            self.write(doc, "tree.json")
            with self.subTest(says=says):
                found = list(caller_files.doubts(self.step("turn3d", "parts", ELEMENTS, "elements.json"), self.local))
                self.assertEqual(len(found), int(says is not None))
                if says:
                    self.assertRegex(found[0], f"^parts file elements.json: tree.json beside it.*{says}")

    def test_subtitles_and_motion_in_plain_text(self):
        for name, text, says in (("a.vtt", "00:01 --> 00:02\nHi", "starts with WEBVTT"), ("a.srt", "Hello", "no cue line"),
                                 ("a.bvh", "MOTION\n", "starts with HIERARCHY"), ("b.bvh", "Hierarchy\nROOT hip\nMotion\n", None),
                                 ("b.srt", "1\n00:00:01,000 --> 00:00:02,000\nHi\n", None)):
            kind, role = ("retarget", "motion") if name.endswith("bvh") else ("videoexport", "subtitles")
            with self.subTest(name=name):
                step = self.step(kind, role, text, name)
                caller_files.refuse(step, self.local)
                self.assertRegex(" ".join(caller_files.doubts(step, self.local)), f"^{role} file {name}: .*{says}" if says else "^$")


class Briefs(unittest.TestCase):
    def test_nested_values_name_place_and_finding(self):
        base = {"id": "a", "seed": 1}
        for step, says in (
                ({"kind": "image", "prompt": "a cup", "optical_inputs": {"x": 1}}, "optical_inputs must be a list of pictures, found an object with x"),
                ({"kind": "image", "prompt": "a cup", "regions": [{"box": [0, 0, 9], "prompt": "a lid"}]}, "region box needs"),
                ({"kind": "cutout", "input": "$x", "engine": ["birefnet"]}, "engine"),
                ({"kind": "partsplit", "input": "$x", "elements": "$e", "parts": [["head"]]}, r"parts\[0\] must be str \(text\), found a list"),
                ({"kind": "relight", "input": "$x", "emissive": 7}, "emissive must be list"),
                ({"kind": "animate", "count": None, "parts": [{"name": "p", "input": "$x", "keys": [{"frame": 0}]}]}, "count")):
            with self.subTest(kind=step["kind"], says=says), self.assertRaisesRegex(ValueError, says) as caught:
                main.validate({"steps": [{**base, **step}]}, slots={})
            cause = caught.exception
            while cause.__cause__ is not None:
                cause = cause.__cause__
            self.assertIsInstance(cause, ValueError)

    def test_shape_messages(self):
        for value, shape, says in (({"a": 1}, {"a": "str"}, r"^x\.a must be str \(text\), found 1$"), ([1, 2], "num[3]", r"^x must be num\[3\] \(a list of 3 numbers\), found a list \[1, 2\]$"),
                                   ({"b": 1}, {"a?": "int"}, r"^x\.b is not supported, use a$"), ({}, {"a": "int"}, "^x needs a, found an empty object$"),
                                   ([], ["int", 1], "^x must be a list of at least 1, found an empty list$"),
                                   ({"a": "q"}, ("null", {"a": "int"}), r"^x\.a must be int")):
            with self.subTest(says=says), self.assertRaisesRegex(ValueError, says):
                shapes.check(value, shape, "x")
        shapes.check({"b": 1}, {"a?": "int"}, "x", extra=True)


class CommandLine(unittest.TestCase):
    def test_a_doubt_is_a_note_in_plan_and_doctor_and_leads_the_error_of_the_run(self):
        scratch = ROOT / "data/artpipe/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=scratch)))
        home = folder / "home"          # it runs a job, so not in the installation
        home.mkdir()
        cues = folder / "cues.json"
        given = cues.relative_to(ROOT).as_posix()

        def art(*args):
            done = subprocess.run([sys.executable, "-B", str(ROOT / "art.py"), *args], capture_output=True, text=True, cwd=ROOT,
                                  env={**os.environ, "ARTPIPE_HOME": str(home)})
            self.assertNotIn("Traceback", done.stderr)
            return json.loads(done.stdout)

        job = json.dumps({"steps": [{"id": "say", "kind": "subtitles", "input": given}]})
        cues.write_text('[{"start": 0, "end": "1", "text": "Hi"}]')
        says = f'input file {given}: [0].end must be num (a number), found the text "1"'
        for command in (("plan", job), ("doctor", "--job", job)):
            with self.subTest(command=command[0]):
                self.assertIn("say: this probably fails in the run: " + says, art(*command)["warnings"])
        answer = art("run", job)
        self.assertFalse(answer["ok"])
        self.assertIn(says + " (the step says: ", answer["error"])
        self.assertTrue((home / answer["manifest"]).is_file())
        cues.write_text('[{"start": 0,')
        for command in (("plan", job), ("doctor", "--job", job), ("run", job)):
            with self.subTest(command=command[0], broken=True):
                self.assertRegex(json.dumps(art(*command)), f"say: input file {given} is not valid JSON: .* at line 1, column 14")
        (folder / "job.json").write_text('{"steps": [')
        self.assertRegex(art("plan", str(folder / "job.json"))["error"], "^job file .*job.json is not valid JSON: .* at line 1, column 12$")


if __name__ == "__main__":
    unittest.main()
