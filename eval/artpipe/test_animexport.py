"""CPU animation exports."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from atlas_compat_fixture import make_packed_atlas
import animexport
import contract
import flipbook
import main
import runs
import steer


DIRECTIONS = {"south": [0, -1], "east": [1, 0], "north": [0, 1], "west": [-1, 0]}
CLIPS = [action + "_" + facing for facing in DIRECTIONS for action in ("walk", "jump")]


def fixture():
    frames, rows = [], []
    for row, (name, vector) in enumerate(DIRECTIONS.items()):
        rows.append(dict(name=name, vector=vector, **{"from": 4 * row, "to": 4 * row + 3}))
        for i, duration in enumerate([40, 120, 80, 70]):
            frames.append({
                "frame": {"x": 1 + i * 10, "y": 1 + row * 12, "w": 8, "h": 10},
                "duration": duration, "pivot": {"x": 0.5 if i != 3 else 0.25, "y": 0.9},
                "tags": ["contact"] if i % 2 else [],
                "events": (["footstep", {"name": "dust", "payload": "é \n\"}"}] if i == 1 else []),
                "root_motion": [i * 0.125, 0, -0.25, row * 0.5],
            })
    return {
        "frames": frames, "directions": rows,
        "events": [{"frame": 4 * i + 3, "name": "hit"} for i in range(4)],
        "meta": {"image": "atlas.png", "size": {"w": 40, "h": 48}, "padding": 1,
                 "frameTags": [{"name": "walk", "from": 0, "to": 1, "direction": "forward"},
                               {"name": "jump", "from": 2, "to": 3, "loop": False}]},
    }


class AnimationExportTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / "data/artpipe/tmp"
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.source = self.base / "atlas.json"
        self.source.write_text(json.dumps(fixture()))
        self.image = self.base / "atlas.png"
        Image.linear_gradient("L").resize((40, 48)).convert("RGBA").save(self.image)
        self.out = self.base / "package"
        self.out.mkdir()

    def export(self, **settings):
        job = {"input": str(self.source), "name": "Sample", **settings}
        path = animexport.animexport(job, self.out, main.local, self.fail)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_portable_sheets(self):
        # Vary direction count, strip length, playback order and loop policy.
        layouts = [(1, 1), (1, 4), (2, 3), (3, 2), (4, 1), (4, 4), (2, 4), (3, 3), (4, 3), (1, 2)]
        for i, (rows, cols) in enumerate(layouts):
            order = ("forward", "reverse", "pingpong", "pingpong_reverse")[i % 4]
            with self.subTest(rows=rows, cols=cols, order=order):
                doc = fixture()
                del doc["events"]
                doc["directions"] = doc["directions"][:rows]
                doc["frames"] = [f for j, f in enumerate(doc["frames"][:4 * rows]) if j % 4 < cols]
                for row, view in enumerate(doc["directions"]):
                    view.update({"from": row * cols, "to": (row + 1) * cols - 1})
                tag = {"name": "turn", "from": 0, "to": cols - 1, "direction": order, "loop": i % 3 != 0}
                doc["meta"].update(size={"w": cols * 10, "h": rows * 12}, frameTags=[tag])
                data, mirror = animexport._package(animexport.DEFAULTS, flipbook.convert(doc))
                self.assertIsNone(mirror)
                self.assertNotIn("engines", data)
                for clip, view in zip(data["clips"], doc["directions"], strict=True):
                    self.assertEqual((clip["from"], clip["to"]), (view["from"], view["to"]))
                    self.assertEqual((clip["direction"], clip["vector"]), (view["name"], view["vector"]))
                    self.assertEqual(clip["loop"], tag["loop"])
                    indices = [k["frame"] for k in clip["keys"]]
                    self.assertEqual(set(indices), set(range(view["from"], view["to"] + 1)))
                    self.assertEqual(indices[0], view["to" if "reverse" in order else "from"])
                    self.assertEqual(len(indices), cols + (max(0, cols - 2) if "pingpong" in order else 0))
                    elapsed = 0
                    for key in clip["keys"]:
                        index = key["frame"]
                        frame = doc["frames"][index]
                        pivot = frame["pivot"]
                        self.assertEqual(data["frames"][index]["pivot"], [pivot["x"], pivot["y"]])
                        self.assertEqual((key["time_ms"], key["duration_ms"]), (elapsed, frame["duration"]))
                        elapsed += frame["duration"]
                    self.assertEqual(clip["duration_ms"], elapsed)

    def test_neutral_export_metadata(self):
        data = self.export(pixels_per_unit=80)
        self.assertEqual([c["name"] for c in data["clips"]], CLIPS)
        self.assertEqual(set(data["files"]), {"sheet.png"})
        self.assertEqual((self.out / "sheet.png").read_bytes(), self.image.read_bytes())
        self.assertEqual(data["frameTags"], fixture()["meta"]["frameTags"])
        for i, clip in enumerate(data["clips"]):
            durations = [80, 70] if i % 2 else [40, 120]
            self.assertEqual([k["duration_ms"] for k in clip["keys"]], durations)
            self.assertEqual([k["time_ms"] for k in clip["keys"]], [0, durations[0]])
            self.assertEqual(clip["loop"], not i % 2)
            self.assertEqual(clip["keys"][1]["tags"], ["contact"])
            self.assertEqual(clip["keys"][1]["root_motion"], fixture()["frames"][i*2+1]["root_motion"])

    def test_flipbook_detached(self):
        fb = self.base / "flipbook"
        fb.mkdir()
        path = flipbook.flipbook({"input": str(self.source), "origin": "bottom-left"}, fb, main.local, self.fail)
        data = self.export(input=str(path), image=str(self.image))
        self.assertEqual([c["name"] for c in data["clips"]], CLIPS)
        self.assertEqual(data["frames"][3], {"rect": [31, 1, 8, 10], "pivot": [0.25, 0.9]})
        self.assertEqual(data["clips"][1]["keys"][1]["events"][0]["name"], "hit")

    def test_atlas_and_ranges(self):
        atlas = fixture()
        del atlas["directions"], atlas["meta"]["frameTags"]
        self.source.write_text(json.dumps(atlas))
        data = self.export(clips=[
            {"name": "look up", "from": 5, "to": 7, "loop": False}])
        self.assertEqual(data["clips"][0]["name"], "look_up")
        self.assertEqual([key["frame"] for key in data["clips"][0]["keys"]], [5, 6, 7])
        self.assertEqual(data["files"], ["sheet.png"])

    def test_dirsprite_v1(self):
        # Real dirsprite layout: each clip stores its own contiguous takes. The
        # fourth direction references a reflected copy of the second one.
        views = [{"index": i, "angle": 90 * i, "source": i if i != 3 else 1, "mirror_x": i == 3}
                 for i in range(4)]
        info = {"schema": "artpipe.dirsprite.v1", "atlas": "atlas.json", "directions": views,
                "frameTags": [], "events": [], "clips": [], "durations_ms": [],
                "camera": {"type": "orthographic", "pixels_per_unit": 218.5}}
        atlas = {"meta": fixture()["meta"], "frames": []}
        for action, tag in (("Walk", "footstep"), ("Jump", "hit")):
            clip = {"name": action, "count": 2, "loop": action == "Walk", "directions": [],
                    "durations_ms": [45, 99], "events": [{"frame": 1, "tag": tag}],
                    "root_motion": [[0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4]]}
            info["clips"].append(clip)
            for i in range(3):
                index = len(atlas["frames"])
                clip["directions"].append({"index": i, "offset": index})
                info["frameTags"].append({"name": f"{action}/{i:02d}", "from": index,
                                          "to": index + 1, "direction": "forward"})
                info["events"].append({"frame": index + 1, "tag": tag})
                info["durations_ms"].extend(clip["durations_ms"])
                for entry in fixture()["frames"][index:index + 2]:
                    atlas["frames"].append({"frame": entry["frame"], "duration": entry["duration"],
                                            "pivot": {"x": 0.25, "y": 0.75}})
        atlas["meta"].update(frameTags=info["frameTags"], events=info["events"])
        self.source.write_text(json.dumps(atlas))
        path = self.base / "dirsprite.json"
        path.write_text(json.dumps(info))
        horizontal = Image.linear_gradient("L").rotate(90).resize((40, 48)).convert("RGBA")
        horizontal.save(self.image)
        original = self.image.read_bytes()
        data = self.export(input=str(path))
        self.assertEqual(data["pixels_per_unit"], 218.5)
        self.assertNotIn("engines", data)
        self.assertEqual(data["files"], ["sheet.png"])
        self.assertEqual({p.name for p in self.out.iterdir()}, {"animexport.json", "sheet.png"})
        self.assertEqual(data["frameTags"], info["frameTags"])
        self.assertEqual(len(data["clips"]), 8)
        for i, clip in enumerate(data["clips"]):
            self.assertEqual(clip["name"], ("Walk" if i < 4 else "Jump") + f"_{i%4:02d}")
            self.assertEqual([clip["from"], clip["to"]], [k["frame"] for k in clip["keys"]])
            self.assertEqual(clip["vector"], list(DIRECTIONS.values())[i % 4])
            self.assertEqual(clip["loop"], i < 4)
            self.assertEqual(clip["duration_ms"], 144)
            last = clip["keys"][-1]
            self.assertEqual(last["time_ms"], 45)
            self.assertEqual(last["root_motion"], [0.1, 0.2, 0.3, 0.4])
            self.assertEqual(last["events"], [{"tag": "footstep" if i < 4 else "hit",
                                                "frame": (0 if i < 4 else 6) + (0, 2, 4, 2)[i%4] + 1}])
        self.assertEqual(data["size"], [80, 48])
        self.assertEqual(self.image.read_bytes(), original)
        mirrored = data["frames"][data["clips"][3]["keys"][0]["frame"]]
        self.assertEqual(mirrored, {"rect": [51, 1, 8, 10], "pivot": [0.75, 0.75]})
        with Image.open(self.out / "sheet.png") as image:
            self.assertEqual(image.getpixel((51, 1)), horizontal.getpixel((28, 1)))
            self.assertNotEqual(image.getpixel((51, 1)), horizontal.getpixel((21, 1)))
        path.write_text(json.dumps({**info, "atlas": "../atlas.json"}))
        with self.assertRaisesRegex(ValueError, "sibling"):
            self.export(input=str(path))

    def test_nonuniform_source_sizes_are_reconstructed(self):
        atlas, originals = make_packed_atlas(self.base, "variable")
        doc = json.loads(atlas.read_text(encoding="utf-8"))
        doc["frames"][0]["sourceSize"]["w"] += 3
        atlas.write_text(json.dumps(doc), encoding="utf-8")
        out = self.base / "variable-export"
        out.mkdir()
        data = json.loads(animexport.animexport(
            {"input": str(atlas), "name": "Packed"}, out, main.local, self.fail,
        ).read_text(encoding="utf-8"))
        expected = [Image.new("RGBA", (67, 64)), *originals[1:]]
        expected[0].paste(originals[0], (0, 0))
        with Image.open(out / "sheet.png") as sheet:
            for index, frame in enumerate(expected):
                x, y, w, h = data["frames"][index]["rect"]
                self.assertEqual((w, h), frame.size)
                self.assertEqual(sheet.crop((x, y, x+w, y+h)).tobytes(), frame.tobytes())

    def test_bad_data(self):
        doc = fixture()
        for settings in ({"engines": ["godot"]}, {"paperzd": True},
                         {"name": "../a"}, {"pixels_per_unit": float("nan")},
                         {"clips": [{"name": "x", "from": 0, "to": 16}]},
                         {"clips": [{"name": "x", "from": 0, "to": 1, "direction": "N"}]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.export(**settings)
        for bad in ({"events": [{"frame": 17, "name": "off"}]},
                    {"directions": [doc["directions"][0]] * 2},
                    {"meta": {**doc["meta"], "image": "../atlas.png"}},
                    {"meta": {**doc["meta"], "size": {"w": 41, "h": 48}}}):
            self.source.write_text(json.dumps({**doc, **bad}))
            with self.assertRaises(ValueError):
                self.export()
        self.assertEqual(list(self.out.iterdir()), [])

    def test_recovery_checks_indirect_atlas_companions(self):
        folder = self.base / "output/artpipe/interrupted"
        motion = folder / "motion"
        motion.mkdir(parents=True)
        primary = motion / "dirsprite.json"
        primary.write_text("{}")
        for src in (self.source, self.image):
            (motion / src.name).write_bytes(src.read_bytes())
        result = {"path": primary.relative_to(self.base).as_posix(), "sha256": runs.sha(primary)}
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps({
            "id": folder.name, "manifest": manifest.relative_to(self.base).as_posix(), "state": "failed",
            "job": {"steps": [{"id": "motion", "kind": "dirsprite"},
                              {"id": "game", "kind": "animexport", "input": "@motion/dirsprite.json"}]},
            "steps": [{"id": "motion", "state": "ok", "result": result,
                       "files": runs.inventory(motion, result)}, {"id": "game", "state": "failed"}],
        }))
        run = runs.Run(self.base, folder.name, home=self.base)
        self.assertEqual(run.remaining()["steps"][0]["input"], result["path"])
        for src in (self.source, self.image):
            with self.subTest(companion=src.name):
                (motion / src.name).write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "changed output"):
                    run.remaining()
                (motion / src.name).write_bytes(src.read_bytes())

    def test_registry_and_bundle(self):
        spec = contract.describe()["animexport"]
        self.assertIn("clips", spec["options"])
        self.assertNotIn("engines", spec["defaults"])
        job = main.validate({"seed": 23, "steps": [
            {"id": "fx", "kind": "particles", "size": [64, 64], "count": 4, "amount": 8},
            {"id": "uv", "kind": "flipbook", "input": "@fx/atlas.json"},
            {"id": "game", "kind": "animexport", "input": "@uv", "image": "@fx"},
        ]})
        self.assertEqual(steer.resources(job["steps"]), ["cpu"])
        self.assertEqual(steer.runtime_packages(job["steps"][-1:]), ["PIL"])
        with patch.object(main, "ROOT", self.base), patch.object(main, "OUT", self.base / "output/artpipe"):
            result = main.run(job)
            self.assertIn("together with the sheet.png", " ".join(result["warnings"]["game"]))
            run = runs.Run(self.base, result["manifest"], home=self.base)
            review = self.base / run.bundle(["game"])["review"]
            files = json.loads(review.read_text())["assets"][0]["files"]
            self.assertEqual(files, run.done["game"]["files"])
            self.assertEqual({p.name for p in (review.parent / "game").iterdir()}, {"animexport.json", "sheet.png"})
            meta = json.loads((review.parent / "game/animexport.json").read_text())
            self.assertNotIn("engines", meta)
            self.assertEqual(len(meta["clips"]), 1)
            self.assertEqual(len(meta["clips"][0]["keys"]), 4)
            (run.folder / "game/sheet.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed output"):
                run.bundle(["game"])

    def test_packed_atlas_exports_source_size_frames(self):
        import webformats

        atlas, originals = make_packed_atlas(self.base, "export")
        out = self.base / "packed-export"
        out.mkdir()
        path = animexport.animexport(
            {"input": str(atlas), "name": "Packed", "texturepacker": "both"},
            out, main.local, self.fail,
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        with Image.open(out / "sheet.png") as sheet:
            self.assertEqual(sheet.size, tuple(data["size"]))
            for index, expected in enumerate(originals):
                x, y, w, h = data["frames"][index]["rect"]
                self.assertEqual((w, h), expected.size)
                self.assertEqual(sheet.crop((x, y, x+w, y+h)).tobytes(), expected.tobytes())
        tp = json.loads((out / "animexport.tp.json").read_text(encoding="utf-8"))
        decoded = webformats.reconstruct_texturepacker_frames(tp, out / "sheet.png")
        self.assertEqual(len(decoded), len(originals))
        for actual, expected in zip(decoded.values(), originals):
            self.assertEqual(actual.tobytes(), expected.tobytes())

        # The same paged atlas is accepted after conversion to a flipbook.
        flipbook_path = flipbook.flipbook(
            {"input": str(atlas), "name": "Packed"}, atlas.parent, main.local, self.fail,
        )
        flipbook_out = self.base / "flipbook-export"
        flipbook_out.mkdir()
        flipbook_data = json.loads(animexport.animexport(
            {"input": str(flipbook_path), "name": "Packed"},
            flipbook_out, main.local, self.fail,
        ).read_text(encoding="utf-8"))
        self.assertEqual(flipbook_data["size"], data["size"])

    def test_packed_atlas_passes_planning(self):
        atlas, _ = make_packed_atlas(self.base, "planning")
        job = {"steps": [{"id": "export", "kind": "animexport", "input": str(atlas), "name": "Packed"}]}
        validated = main.validate(job, slots={})
        self.assertEqual(validated["steps"][0]["kind"], "animexport")

    def test_packed_atlas_verifies_every_page(self):
        atlas, _ = make_packed_atlas(self.base, "pages")
        doc = json.loads(atlas.read_text(encoding="utf-8"))
        page = atlas.parent / doc["meta"]["pages"][1]["image"]
        original = page.read_bytes()
        try:
            page.unlink()
            with self.assertRaises(FileNotFoundError):
                animexport._load({"input": str(atlas), "name": "Packed"}, main.local)
        finally:
            page.write_bytes(original)
        try:
            Image.new("RGBA", (1, 1)).save(page)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                animexport._load({"input": str(atlas), "name": "Packed"}, main.local)
        finally:
            page.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
