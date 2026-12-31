"""Fast invariant tests for the animmeta capability plugin."""
import json
import re
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import asset25d
import main
import registry
from capabilities.animmeta import core


def _make_atlas(folder: Path, count: int, frame_size=(32, 32), cols=4, pad=2, durations=None):
    folder.mkdir(parents=True, exist_ok=True)
    w, h = frame_size
    cw, ch = w + 2 * pad, h + 2 * pad
    rows = (count + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * cw, rows * ch), (0, 0, 0, 0))
    frames = []
    durations = durations or [80] * count
    for i in range(count):
        x, y = (i % cols) * cw + pad, (i // cols) * ch + pad
        tile = Image.new("RGBA", (w, h), ((40 + i * 35) % 255, 120, 200, 255))
        sheet.paste(tile, (x, y))
        frames.append({
            "filename": f"{i:04d}.png",
            "frame": {"x": x, "y": y, "w": w, "h": h},
            "duration": durations[i],
            "pivot": {"x": 0.5, "y": 1.0},
            "sourceSize": {"w": w, "h": h},
            "sourceOffset": {"x": 0, "y": 0},
            "rotated": False,
            "trimmed": False,
        })
    sheet.save(folder / "atlas.png")
    doc = {
        "frames": frames,
        "meta": {
            "image": "atlas.png",
            "format": "RGBA8888",
            "size": {"w": cols * cw, "h": rows * ch},
            "origin": "top-left",
            "alpha": "straight",
            "blend": "normal",
            "padding": pad,
            "fps": 12.5,
            "loop": True,
            "columns": cols,
            "rows": rows,
            "durationUnit": "ms",
        },
    }
    core.write_json(folder / "atlas.json", doc)
    return folder / "atlas.json"


def _run_record(step: dict, out: Path) -> dict:
    """Run the plugin on a step the caller wrote and read back the record it emits."""
    out.mkdir(parents=True, exist_ok=True)
    return core.read_json(registry.run_module("animmeta").run(step, out, Path, None))


class AnimMetaTests(unittest.TestCase):
    def test_windows_atlas_and_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            atlas = _make_atlas(root, 2)
            doc = json.dumps(core.read_json(atlas), indent=2).replace("\n", "\r\n")
            atlas.write_bytes(doc.encode("utf-8-sig"))
            job = root / "job.json"
            job.write_bytes(b'\xef\xbb\xbf{\r\n"input": "atlas.json"}')
            with mock.patch.object(main, "job_path", return_value=job):
                step = main.read_job(job.name)
            step["input"] = str(root / step["input"])
            result = _run_record(step, root / "out")
            self.assertEqual(len(result["timeline"]["durations_ms"]), 2)
            self.assertFalse((root / "out/animmeta.json").read_bytes().startswith(b"\xef\xbb\xbf"))

    def test_trimmed_pages_round_trip(self):
        import atlaspack

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("source", "packed", "out"):
                (root/name).mkdir()
            src = _make_atlas(root/"source", 2, (20, 18))
            for i, box in enumerate([(2, 4, 13, 12), (4, 2, 13, 14)]):
                tile = Image.new("RGBA", (20, 18))
                tile.paste(("red", "green")[i], box)
                tile.save(root/f"{i:04d}.png")
            packed = atlaspack.atlaspack(dict(frames=["0000.png", "0001.png"], max_size=14,
                                              padding=0, extrude=1, preview=False),
                                         root/"packed", root.joinpath, None)
            mod = registry.run_module("animmeta")
            step = dict(input=str(src), target=str(packed), pixels_per_unit=50,
                        sockets={"tip": [dict(x=.5, y=.25), None]})
            result = mod.run(step, root/"out", Path, None)
            self.assertTrue(mod.measure(step, result)["roundtrip_preserved"])
            package = mod.asset(step, result, dict(kind="animmeta", seed=1, code_sha256="a"*64,
                                                   inputs=[], models=[]))
            asset25d.validate(package, result.parent)
            self.assertEqual(len(package["pages"]), 2)
            original = core.load_sheet(packed)
            for leaf in ("atlas.json", "flipbook.json", "animexport.json", "animmeta.json"):
                data = core.load_sheet(result.with_name(leaf))
                self.assertEqual(data["pixels_per_unit"], 50)
                for i, frame in enumerate(data["frames"]):
                    for field in ("rect", "source_size", "offset", "page", "trimmed"):
                        self.assertEqual(frame[field], original["frames"][i][field])
                    self.assertEqual(frame["pivot"], [.5, 1])
                    self.assertEqual(data["page_paths"][frame["page"]].read_bytes(),
                                     original["page_paths"][frame["page"]].read_bytes())

    def test_multipage_outputs_are_declared_with_concrete_names(self):
        import atlaspack
        from capabilities.animmeta import run as mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("source", "packed"):
                (root / name).mkdir()
            _make_atlas(root / "source", 2, (20, 18))
            for i, box in enumerate([(2, 4, 13, 12), (4, 2, 13, 14)]):
                tile = Image.new("RGBA", (20, 18))
                tile.paste(("red", "green")[i], box)
                tile.save(root / f"{i:04d}.png")
            packed = atlaspack.atlaspack(
                dict(frames=["0000.png", "0001.png"], max_size=14,
                     padding=0, extrude=1, preview=False),
                root / "packed", root.joinpath, None,
            )
            step = {"id": "meta", "kind": "animmeta", "seed": 1, "input": str(packed)}

            declared = registry.outputs(step, resolve=Path)
            self.assertEqual(declared.get("sheet-1.png"), {"type": "image", "deliver": True})
            self.assertNotIn("sheet-*.png", declared)
            self.assertEqual(main.contract.outputs(step, {}, root.joinpath)["sheet-1.png"], "image")
            self.assertIn("sheet-1.png", main.bundle_files([step], root.joinpath)["meta"])

            linked = dict(step, input="@source/atlas.json")
            self.assertNotIn("sheet-1.png", registry.outputs(linked))
            self.assertIn("sheet-1.png", registry.outputs(linked, resolve=lambda _: packed))
            prior = {"source": {"resolved": {linked["input"]: packed}}}
            self.assertEqual(main.contract.outputs(linked, prior)["sheet-1.png"], "image")
            used = {"meta": main.contract.declaration(step, {}, root.joinpath)}
            self.assertEqual(main.contract.reference("@meta/sheet-1.png", used), ("sheet-1.png", "image"))

            # The runtime uses atlas meta.pages, even if extra top-level data exists.
            raw = json.loads(packed.read_text())
            raw["pages"] = [{"ignored": True}]
            packed.write_text(json.dumps(raw))
            wrapper = root / "directions.json"
            wrapper.write_text(json.dumps({"schema": "artpipe.dirsprite.v1", "atlas": "packed/atlas.json"}))
            target = dict(step, input=str(root / "source/atlas.json"), target=str(wrapper))
            self.assertIn("sheet-1.png", registry.outputs(target, resolve=Path))
            out = root / "out"
            out.mkdir()
            mod.run(target, out, Path, None)
            self.assertTrue((out / "sheet-1.png").is_file())
            self.assertNotIn("sheet-1.png", registry.outputs(step, resolve=lambda _: None))

    def test_contract_validation(self):
        with self.assertRaisesRegex(ValueError, "durations_ms"):
            main.plan({"goal": "animmeta", "input": "$atlas", "durations_ms": [0]})
        with self.assertRaisesRegex(ValueError, "frame_tags"):
            main.plan({"goal": "animmeta", "input": "$atlas", "frame_tags": [{"name": "a", "from": 3, "to": 1}]})
        with self.assertRaisesRegex(ValueError, "root_motion"):
            main.plan({"goal": "animmeta", "input": "$atlas", "root_motion": [[1, 2, 3]]})
        with self.assertRaisesRegex(ValueError, "hitboxes"):
            main.plan({"goal": "animmeta", "input": "$atlas", "hitboxes": {"hurt": [{"x": 0, "y": 0, "w": -1, "h": 1}]}})

    def _nested(self, **fields):
        """Contract-check one nested metadata field, as every job step is checked."""
        registry.validate({"kind": "animmeta", **fields})

    def test_frame_tag_direction_accepts_each_order(self):
        for order in ("forward", "reverse", "pingpong", "pingpong_reverse"):
            with self.subTest(order=order):
                self._nested(frame_tags=[{"name": "stride", "from": 0, "to": 3, "direction": order}])
        for order in ("", "Forward", "sideways"):
            with self.subTest(order=order), self.assertRaisesRegex(ValueError, "direction"):
                self._nested(frame_tags=[{"name": "stride", "from": 0, "to": 3, "direction": order}])

    def test_frame_tags_accept_documented_fields(self):
        self._nested(frame_tags=[{"name": "stride", "from": 0, "to": 3,
                                  "direction": "pingpong", "loop": True}])

    def test_nested_entries_reject_undocumented_keys(self):
        for field, entry, value in (
                ("frame_map", "frame_map[0]", [{"source": 0, "mirror": True}]),
                ("frame_tags", "frame_tags[0]", [{"name": "stride", "from": 0, "to": 1, "repeat": False}]),
                ("events", "events[0]", [{"frame": 0, "tag": "step_l", "payload": {}}]),
                ("sockets", "sockets.tip[0]", {"tip": [{"x": .5, "y": .25, "colour": "red"}]}),
                ("hitboxes", "hitboxes.hurt[0]", {"hurt": [{"x": 0., "y": 0., "w": 1., "h": 1.,
                                                            "enabled": False}]})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, re.escape(entry)):
                self._nested(**{field: value})

    def test_frame_map_accepts_documented_entries(self):
        self._nested(frame_map=[0, None, {"source": 2, "flip_x": True,
                                          "offset": [.5, -.25], "scale": [1., 2.]},
                                {"source": None, "flip_x": False}])

    def test_durations_and_events_accept_documented_values(self):
        self._nested(durations_ms=[80, 120],
                     events=[{"frame": 1, "tag": "step_l", "data": {"foot": "L"}},
                             {"frame": 3, "tag": "step_r"}])

    def test_sockets_accept_documented_items(self):
        self._nested(sockets={"tip": [{"x": .5, "y": .25, "angle": 30, "visible": True}, None]})

    def test_hitboxes_accept_documented_items(self):
        self._nested(hitboxes={"hurt": [{"x": .2, "y": .1, "w": .3, "h": .8,
                                         "kind": "hurt", "active": True}, None]})

    def test_root_motion_accepts_null_and_rows(self):
        self._nested(root_motion=[[.1, 0., 0., .2], None])

    def test_describe_publishes_a_shape_for_every_nested_field(self):
        """A mistyped shape key would drop the field from ./art describe and from nested checks."""
        nested = registry.detail(registry.PLUGINS["animmeta"])["nested"]
        self.assertEqual(set(nested), {"frame_map", "frame_tags", "durations_ms", "events",
                                       "sockets", "hitboxes", "root_motion"})

    def test_indexed_export_spec_is_validated(self):
        self._nested(indexed={"transparent": 0, "reserved": {"3": "#ff0000"}})
        with self.assertRaises(ValueError):
            self._nested(indexed={"transparent": 999})

    def test_roundtrip_across_formats_and_mirror_edit(self):
        mod = registry.run_module("animmeta")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src_dir, tgt_dir, out1, out2 = base / "src", base / "tgt", base / "out1", base / "out2"
            for d in (src_dir, tgt_dir, out1, out2):
                d.mkdir()
            src_atlas = _make_atlas(src_dir, 4, (32, 32), cols=4, pad=1, durations=[60, 100, 80, 120])
            # Target sheet: repacked into 2 columns, rescaled 64x64, padded 4, subset to 3 frames.
            tgt_atlas = _make_atlas(tgt_dir, 3, (64, 64), cols=2, pad=4, durations=[50, 50, 50])

            step1 = registry.normalize({
                "id": "m1", "kind": "animmeta", "seed": 1, "input": str(src_atlas),
                "name": "walk", "pixels_per_unit": 32,
                "frame_tags": [{"name": "stride", "from": 0, "to": 3, "direction": "forward", "loop": True}],
                "events": [{"frame": 1, "tag": "step_l", "data": {"foot": "L"}}, {"frame": 3, "tag": "step_r"}],
                "sockets": {"hand": [{"x": 0.25, "y": 0.4, "angle": 30}, {"x": 0.3, "y": 0.45, "angle": 15}, None, {"x": 0.7, "y": 0.5, "angle": -20}]},
                "hitboxes": {"body": [{"x": 0.2, "y": 0.1, "w": 0.3, "h": 0.8, "kind": "hurt"}] * 4},
                "root_motion": [[0.1, 0, 0, 0.2], [0.2, 0, 0, 0.0], [0.1, 0, 0, -0.1], [0.0, 0, 0, 0.0]],
            })
            res1 = mod.run(step1, out1, lambda p: Path(p), None)
            checks = mod.measure(step1, res1)
            self.assertEqual(checks, {"metadata_valid": True, "roundtrip_preserved": True})

            prov = {"kind": "animmeta", "seed": 1, "code_sha256": "a" * 64, "inputs": [], "models": []}
            rec25d = mod.asset(step1, res1, prov)
            asset25d.validate(rec25d, out1)

            # Load back from flipbook.json and animexport.json and project onto edited + mirrored target.
            for companion in ("flipbook.json", "animexport.json"):
                loaded = core.load_sheet(out1 / companion)
                self.assertEqual(loaded["timeline"]["durations_ms"], [60, 100, 80, 120])
                self.assertEqual(len(loaded["events"]), 2)
                self.assertAlmostEqual(loaded["sockets"]["hand"][0]["x"], 0.25)
                self.assertAlmostEqual(loaded["hitboxes"]["body"][0]["w"], 0.3)

            step2 = registry.normalize({
                "id": "m2", "kind": "animmeta", "seed": 1,
                "input": str(out1 / "animexport.json"),
                "target": str(tgt_atlas),
                "frame_map": [
                    {"source": 0, "flip_x": True},
                    {"source": 1, "flip_x": True},
                    {"source": 3, "flip_x": False},
                ],
            })
            res2 = mod.run(step2, out2, lambda p: Path(p), None)
            self.assertEqual(core.load_sheet(res2)["pixels_per_unit"], 64)
            doc2 = core.read_json(res2)
            self.assertEqual(doc2["timeline"]["durations_ms"], [60, 100, 120])
            self.assertEqual(doc2["frameTags"][0]["from"], 0)
            self.assertEqual(doc2["frameTags"][0]["to"], 2)
            self.assertEqual([(e["frame"], e["tag"], e["time_ms"]) for e in doc2["events"]],
                             [(1, "step_l", 60), (2, "step_r", 160)])
            # Mirrored frame 0: x 0.25 -> 0.75, angle 30 -> 150; hitbox x=0.2, w=0.3 -> x=0.5; root_motion dx, dyaw negated.
            self.assertAlmostEqual(doc2["sockets"]["hand"][0]["x"], 0.75)
            self.assertAlmostEqual(doc2["sockets"]["hand"][0]["angle"], 150.0)
            self.assertAlmostEqual(doc2["hitboxes"]["body"][0]["x"], 0.5)
            self.assertEqual(doc2["root_motion"][0], [-0.1, 0.0, 0.0, -0.2])
            self.assertEqual(mod.measure(step2, res2), {"metadata_valid": True, "roundtrip_preserved": True})

    def test_dirsprite_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _make_atlas(base, 4, (24, 24), cols=2, pad=1, durations=[90, 90, 90, 90])
            ds = {
                "schema": "artpipe.dirsprite.v1",
                "atlas": "atlas.json",
                "size": [24, 24],
                "pivot": [0.5, 0.9],
                "padding": 1,
                "directions": [
                    {"index": 0, "angle": 0.0, "source": 0, "mirror_x": False},
                    {"index": 1, "angle": 180.0, "source": 1, "mirror_x": False},
                ],
                "clips": [{
                    "name": "idle", "count": 2, "fps": 10, "loop": True,
                    "durations_ms": [100, 120],
                    "events": [{"frame": 1, "tag": "blink"}],
                    "root_motion": [[0.0, 0.0, 0.0, 0.0], [0.05, 0.0, 0.0, 0.0]],
                    "directions": [
                        {"index": 0, "offset": 0, "folder": "clips/00/00", "sockets": {"head": [[12, 6], [12, 7]]}},
                        {"index": 1, "offset": 2, "folder": "clips/00/01", "sockets": {"head": [[12, 6], [12, 7]]}},
                    ],
                }],
                "frameTags": [
                    {"name": "idle/00", "from": 0, "to": 1, "direction": "forward"},
                    {"name": "idle/01", "from": 2, "to": 3, "direction": "forward"},
                ],
                "events": [{"frame": 1, "tag": "blink"}, {"frame": 3, "tag": "blink"}],
                "durations_ms": [100, 120, 100, 120],
            }
            core.write_json(base / "dirsprite.json", ds)
            loaded = core.load_sheet(base / "dirsprite.json")
            self.assertEqual(loaded["source_schema"], "artpipe.dirsprite.v1")
            self.assertEqual(loaded["timeline"]["durations_ms"], [100, 120, 100, 120])
            self.assertEqual(len(loaded["directions"]), 2)
            self.assertAlmostEqual(loaded["sockets"]["head"][0]["x"], 0.5)
            self.assertAlmostEqual(loaded["sockets"]["head"][0]["y"], 0.25)
            self.assertEqual(loaded["root_motion"][1], [0.05, 0.0, 0.0, 0.0])

    def test_sidecar_replaces_every_field_it_carries(self):
        """An external animmeta.json overwrites density, tags, events, sockets, hitboxes, root motion, directions and timing."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (16, 16), cols=3, pad=1, durations=[70, 90, 110])
            sidecar = {
                "schema": core.SCHEMA,
                "pixels_per_unit": 42,
                "frameTags": [{"name": "stride", "from": 0, "to": 2, "direction": "forward", "loop": True}],
                "events": [{"frame": 1, "tag": "step_l", "time_ms": 70, "data": {"foot": "L"}}],
                "sockets": {"hand": [{"x": 0.25, "y": 0.4}, None, {"x": 0.7, "y": 0.5}]},
                "hitboxes": {"body": [{"x": 0.2, "y": 0.1, "w": 0.3, "h": 0.8}, None, None]},
                "root_motion": [[0.1, 0.0, 0.0, 0.2], None, [0.0, 0.0, 0.0, -0.1]],
                "directions": [{"id": "00", "index": 0, "angle": 0.0, "source": 0,
                                "mirror_x": False, "vector": [0.0, 0.0, 1.0]}],
                "timeline": {"durations_ms": [120, 60, 90], "fps": 8.0},
            }
            sidecar_path = base / "sidecar.json"
            core.write_json(sidecar_path, sidecar)
            out = base / "out"
            record = _run_record(dict(input=str(src), metadata=str(sidecar_path)), out)

            self.assertEqual(record["pixels_per_unit"], 42)
            for field in ("frameTags", "events", "sockets", "hitboxes", "root_motion", "directions"):
                self.assertEqual(record[field], sidecar[field], field)
            self.assertEqual(record["timeline"]["durations_ms"], [120, 60, 90])
            self.assertEqual(record["timeline"]["fps"], 8.0)
            self.assertEqual(core.load_sheet(out / "atlas.json")["timeline"]["durations_ms"], [120, 60, 90])

    def test_sidecar_timeline_is_ignored_when_its_length_differs(self):
        """A sidecar timeline that does not cover every frame leaves the sheet's own timing alone."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (16, 16), cols=3, pad=1, durations=[70, 90, 110])
            sidecar_path = base / "sidecar.json"
            core.write_json(sidecar_path, {"timeline": {"durations_ms": [10, 20], "fps": 5.0}})
            record = _run_record(dict(input=str(src), metadata=str(sidecar_path)), base / "out")
            self.assertEqual(record["timeline"]["durations_ms"], [70, 90, 110])
            self.assertEqual(record["timeline"]["fps"], 12.5)
            self.assertIsNone(record["pixels_per_unit"])

    def test_sidecar_may_carry_only_some_fields(self):
        """A field the sidecar omits keeps the value the sheet already carries."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (16, 16), cols=3, pad=1, durations=[70, 90, 110])
            authored = core.read_json(src)
            authored["meta"]["frameTags"] = [{"name": "idle", "from": 0, "to": 2, "direction": "forward"}]
            authored["meta"]["pixels_per_unit"] = 64
            core.write_json(src, authored)
            sidecar_path = base / "sidecar.json"
            core.write_json(sidecar_path, {"pixels_per_unit": 12})

            record = _run_record(dict(input=str(src), metadata=str(sidecar_path)), base / "out")
            self.assertEqual(record["pixels_per_unit"], 12)
            self.assertEqual([tag["name"] for tag in record["frameTags"]], ["idle"])
            self.assertEqual(record["events"], [])
            self.assertEqual(record["root_motion"], [None, None, None])

    def test_explicit_image_replaces_the_source_sheet(self):
        """An image field names the sheet PNG the source JSON describes, even when it is not the sibling."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 2, (8, 8), cols=2, pad=0)
            with Image.open(base / "src" / "atlas.png") as sheet:
                alt = base / "alt.png"
                Image.new("RGBA", sheet.size, (200, 30, 30, 255)).save(alt)

            out = base / "out"
            record = _run_record(dict(input=str(src), image=str(alt)), out)
            self.assertEqual(record["image"], "sheet.png")
            self.assertEqual((out / "sheet.png").read_bytes(), alt.read_bytes())

    def test_explicit_image_is_the_target_sheet(self):
        """With a target, the image field names the target's PNG while the source keeps its own sheet."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _make_atlas(base / "src", 3, (8, 8), cols=3, pad=0)
            _make_atlas(base / "tgt", 3, (16, 16), cols=3, pad=0)
            repacked = base / "tgt" / "repacked.png"
            Image.new("RGBA", (48, 16), (20, 90, 200, 255)).save(repacked)

            out = base / "out"
            record = _run_record(dict(input=str(base / "src" / "atlas.json"), target=str(base / "tgt" / "atlas.json"),
                                      image=str(repacked)), out)
            self.assertEqual(record["size"], [48, 16])
            self.assertEqual((out / "sheet.png").read_bytes(), repacked.read_bytes())

    def test_target_durations_follow_the_flag(self):
        """keep_target_durations decides whose timing a projected run writes, and defaults to the source's."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (8, 8), cols=3, pad=0, durations=[120, 60, 90])
            tgt = _make_atlas(base / "tgt", 3, (16, 16), cols=3, pad=0, durations=[30, 40, 50])
            step = dict(input=str(src), target=str(tgt))

            kept = registry.normalize({**step, "id": "keep", "kind": "animmeta", "seed": 1,
                                       "keep_target_durations": True})
            self.assertEqual(_run_record(kept, base / "out_keep")["timeline"]["durations_ms"], [30, 40, 50])
            # Both steps are written by the caller: registry.normalize injects the manifest
            # default, so only an omitted flag can tell the two defaults apart.
            self.assertEqual(_run_record(step, base / "out_default")["timeline"]["durations_ms"], [120, 60, 90])

    def test_frame_map_without_target_projects_onto_the_same_sheet(self):
        """A frame_map with no target reorders the sheet's own frames, and its timing follows the map."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (8, 8), cols=3, pad=0, durations=[120, 60, 90])
            record = _run_record(dict(input=str(src), frame_map=[2, 0, 1]), base / "out")
            self.assertEqual(record["timeline"]["durations_ms"], [90, 120, 60])
            self.assertEqual(record["frame_map"][0]["source"], 2)

    def test_self_projection_keeps_the_sheet_order_when_asked(self):
        """With keep_target_durations set, a self-projection keeps the sheet's own order for timing."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 3, (8, 8), cols=3, pad=0, durations=[120, 60, 90])
            record = _run_record(dict(input=str(src), frame_map=[2, 0, 1], keep_target_durations=True), base / "out")
            self.assertEqual(record["timeline"]["durations_ms"], [120, 60, 90])

    def test_record_names_the_source_and_target_schemas(self):
        """The record reports which schema the metadata came from and which sheet it landed on."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _make_atlas(base / "ds", 4, (24, 24), cols=2, pad=1, durations=[100, 120, 100, 120])
            core.write_json(base / "ds" / "dirsprite.json", {
                "schema": "artpipe.dirsprite.v1", "atlas": "atlas.json", "size": [24, 24],
                "pivot": [0.5, 0.9], "padding": 1,
                "directions": [{"index": 0, "angle": 0.0, "source": 0, "mirror_x": False}],
                "frameTags": [{"name": "idle", "from": 0, "to": 3, "direction": "forward"}],
                "events": [{"frame": 1, "tag": "blink"}],
                "durations_ms": [100, 120, 100, 120],
            })
            tgt = _make_atlas(base / "tgt", 4, (32, 32), cols=2, pad=2, durations=[100, 120, 100, 120])
            record = _run_record(dict(input=str(base / "ds" / "dirsprite.json"), target=str(tgt)), base / "out")
            self.assertEqual(record["source_schema"], "artpipe.dirsprite.v1")
            self.assertEqual(record["target_schema"], "artpipe.atlas.v1")
            self.assertEqual(record["directions"][0]["id"], "00")

    def test_record_reports_no_target_schema_without_a_target(self):
        """A run without a target declares no target schema, whatever the source schema was."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 2, (8, 8), cols=2, pad=0)
            record = _run_record(dict(input=str(src)), base / "out")
            self.assertEqual(record["source_schema"], "artpipe.atlas.v1")
            self.assertIsNone(record["target_schema"])

    def test_record_pins_the_emitted_sheet_origin_and_padding(self):
        """The record declares the top-left origin every emitted sheet uses, and the sheet's padding."""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = _make_atlas(base / "src", 2, (8, 8), cols=2, pad=3)
            record = _run_record(dict(input=str(src)), base / "out")
            self.assertEqual(record["origin"], "top-left")
            self.assertEqual(record["padding"], 3)


if __name__ == "__main__":
    unittest.main()
