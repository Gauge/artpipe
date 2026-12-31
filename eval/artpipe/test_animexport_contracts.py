"""Portable animation export validates source timelines and emits exact clips."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import animexport as export
import flipbook


def timeline():
    return {
        "schema": flipbook.SCHEMA, "name": "Original", "image": "atlas.png", "atlas_size": [4, 2],
        "alpha": "premultiplied", "blend": "multiply", "pixels_per_unit": 64, "origin": "top-left", "loop": False,
        "uvs": [[0., 0., .5, 1.], [.5, 0., 1., 1.]], "pivots": [[0., 1.], [1., 0.]],
        "timeline": {"count": 2, "unit": "ms", "durations_ms": [40, 60], "fps": 24.},
    }


class AnimationExportContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = dict(export.DEFAULTS, input="metadata.json")

    def test_validation_accepts_exact_orders_and_labels_in_invalid_fields(self):
        self.assertEqual(export.DETAILS["image"], "optional PNG path or @sheet for a detached flipbook")
        self.assertEqual(export.DETAILS["name"], "1-48 characters, letter then letters, digits, combining marks or underscores")
        cases = (
            ({"unexpected": True}, "unsupported animexport settings"),
            ({"image": ""}, "image must be nonempty text"),
            ({"name": ""}, "name must be nonempty text"),
            ({"pixels_per_unit": 0}, "pixels_per_unit must be positive"),
            ({"texturepacker": "bogus"}, None),
            ({"clips": []}, export.DETAILS["clips"]),
            ({"clips": [{"name": "clip", "from": 0, "to": 1, "unexpected": True}]}, export.DETAILS["clips"]),
            ({"clips": [{"name": "clip", "from": .5, "to": 1}]}, "expected inclusive frame range 0 <= from <= to within sheet"),
            ({"clips": [{"name": "clip", "from": 0, "to": 1, "direction": "up"}]}, "vector must be a finite [x,y] pair"),
            ({"clips": [{"name": "clip", "from": 0, "to": 1, "vector": [0., 1.]}]}, "direction must be nonempty text"),
        )
        for options, detail in cases:
            with self.subTest(options=options), self.assertRaises(ValueError) as caught:
                export.validate(dict(self.job, **options))
            if detail is not None:
                self.assertEqual(str(caught.exception), detail)
        # Entry #29: non-ASCII identifiers and clip names are valid
        for name in ("歩行_01", "Laufen", "walk_01", "चाल", "مَشْي"):
            export.validate(dict(self.job, name=name))
            self.assertEqual(export._identifier(name), name)

    def test_dirsprite_offsets_expand_events_and_preserve_view_vectors(self):
        source = {"directions": [{"index": 0, "angle": 90}, {"index": 1, "source": 0, "angle": 270, "mirror_x": True}],
                  "frameTags": [{"name": "tag", "from": 0, "to": 1}],
                  "clips": [{"name": "turn", "count": 2, "directions": [{"index": 0, "offset": 0}],
                             "durations_ms": [30, 80], "root_motion": [[1, 0, 0, 0], [2, 0, 0, 0]],
                             "events": [{"frame": 0, "name": "step"}]}]}
        doc = timeline()
        export._dirsprite(source, doc)
        self.assertEqual(doc["timeline"]["durations_ms"], [30, 80])
        self.assertEqual(doc["events"], [{"frame": 0, "name": "step"}])
        self.assertEqual(doc["frameTags"], source["frameTags"])
        self.assertEqual(doc["root_motion"], [[1, 0, 0, 0], [2, 0, 0, 0]])
        self.assertEqual(doc["clips"], [
            {"name": "turn", "direction": "00", "angle": 90, "vector": [1., 0.], "from": 0, "to": 1, "loop": False,
             "mirror_x": False},
            {"name": "turn", "direction": "01", "angle": 270, "vector": [-1., 0.], "from": 0, "to": 1, "loop": False,
             "mirror_x": True},
        ])
        default_tags = timeline()
        default_tags["frameTags"] = [{"name": "fallback", "from": 0, "to": 1}]
        without_tags = {key: value for key, value in source.items() if key != "frameTags"}
        export._dirsprite(without_tags, default_tags)
        self.assertEqual(default_tags["frameTags"], [{"name": "fallback", "from": 0, "to": 1}])
        for patch, detail in (
            ({"events": {}}, "^invalid dirsprite events, durations or motion samples$"),
            ({"directions": [{"index": 0, "angle": 90, "source": 3}]}, "^invalid dirsprite view or missing source direction$"),
            ({"directions": [{"index": 0, "angle": 90, "mirror_x": 1}]}, "^invalid dirsprite view or missing source direction$"),
        ):
            with self.subTest(patch=patch), self.assertRaisesRegex(ValueError, detail):
                export._dirsprite(dict(source, **patch), timeline())
        for change, detail in (
            ({"count": 0}, "^invalid dirsprite clip count$"),
            ({"count": 3}, "^invalid dirsprite clip count$"),
            ({"events": [{"frame": 2}]}, "^dirsprite event outside clip$"),
            ({"directions": [{"index": 0, "offset": 1}]}, "^invalid dirsprite direction index or offset$"),
        ):
            info = dict(source, clips=[dict(source["clips"][0], **change)])
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, detail):
                export._dirsprite(info, timeline())

    def test_frames_validate_fractional_rectangles_exact_edges_and_durations(self):
        doc = timeline()
        doc["events"] = [{"frame": 0, "name": "started"}]
        self.assertEqual(export._frames(doc), [
            {"rect": [0, 0, 2, 2], "pivot": [0., 1.], "duration_ms": 40, "events": [{"frame": 0, "name": "started"}]},
            {"rect": [2, 0, 2, 2], "pivot": [1., 0.], "duration_ms": 60},
        ])
        doc = timeline()
        doc.update(atlas_size=[1, 1], uvs=[[0., 0., 1., 1.]], pivots=[[1., 1.]],
                   timeline={"count": 1, "durations_ms": [1]})
        self.assertEqual(export._frames(doc), [{"rect": [0, 0, 1, 1], "pivot": [1., 1.], "duration_ms": 1}])
        self.assertEqual(export._frames(dict(doc, uvs=[[1e-5, 0., 1., 1.]]))[0]["rect"], [0, 0, 1, 1])
        bad = timeline()
        bad["timeline"]["durations_ms"][0] = 0
        with self.assertRaisesRegex(ValueError, "^frame 0: invalid UV, duration or annotation$"):
            export._frames(bad)
        with self.assertRaisesRegex(ValueError, "^invalid flipbook timeline, origin or loop$"):
            export._frames(dict(timeline(), origin="right", loop=False))
        with self.assertRaisesRegex(ValueError, "^frame 0: invalid pixel bounds or pivot$"):
            export._frames(dict(doc, uvs=[[0., 0., 1.00002, 1.]]))
        with self.assertRaisesRegex(ValueError, "^frame 0: invalid pixel bounds or pivot$"):
            export._frames(dict(doc, pivots=[[.5, 1.1]]))
        doc["uvs"][0][2] = 1e-5
        with self.assertRaisesRegex(ValueError, "^frame 0: invalid pixel bounds or pivot$"):
            export._frames(doc)

    def test_clips_keep_state_name_distinct_and_validate_duplicate_blend_positions(self):
        doc = timeline()
        doc["directions"] = [{"name": "east", "vector": [1., 0.], "from": 0, "to": 1,
                              "frameTags": [{"name": "start up", "from": 0, "to": 1, "direction": "reverse"}]}]
        clips = export._clips(self.job, doc, export._frames(doc))
        self.assertEqual(clips, [{
            "name": "start_up_east", "state": "start_up", "label": "start up", "direction": "east",
            "vector": [1., 0.], "loop": False, "duration_ms": 100,
            "keys": [{"frame": 1, "time_ms": 0, "duration_ms": 60}, {"frame": 0, "time_ms": 60, "duration_ms": 40}],
        }])
        bad_tag = doc["directions"][0]["frameTags"][0]
        bad_tag["direction"] = "unknown"
        with self.assertRaisesRegex(ValueError, "^unsupported tag playback order unknown$"):
            export._clips(self.job, doc, export._frames(doc))
        doc["directions"][0]["frameTags"] = ["not a tag"]
        with self.assertRaisesRegex(ValueError, "^expected frameTags objects$"):
            export._clips(self.job, doc, export._frames(doc))
        base = {"name": "walk", "from": 0, "to": 1, "vector": [1., 0.], "direction": "east"}
        for bad, detail in (
            ([dict(base, loop=1)], "^loop must be boolean$"),
            ([dict(base, name="Start")], "^choose a portable, nonreserved clip or direction name"),
            ([dict(base, name="!!!")], "^choose a portable, nonreserved clip or direction name"),
            ([base, dict(base, direction="other")], "^duplicate animation name or blend position for walk_other$"),
            ([base, dict(base, vector=[0., 1.])], "^duplicate animation name or blend position for walk_east$"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, detail):
                export._clips(dict(self.job, clips=bad), timeline(), export._frames(timeline()))

    def test_mirror_duplicates_only_used_frames_and_reflects_sockets_and_pivots(self):
        frame = {"rect": [1, 2, 2, 3], "pivot": [.25, .75]}
        package = {"size": [5, 7], "frames": [frame], "sockets": {"hand": [{"x": .25, "y": .7, "angle": 35}],
                                                                 "foot": [None]},
                   "clips": [{"source_mirror_x": True, "keys": [{"frame": 0}, {"frame": 0}]}]}
        self.assertEqual(export._mirror(package), (5, 0))
        self.assertEqual(package["size"], [10, 7])
        self.assertEqual(package["frames"], [frame, {"rect": [7, 2, 2, 3], "pivot": [.75, .75]}])
        self.assertEqual(package["sockets"], {"hand": [{"x": .25, "y": .7, "angle": 35},
                                                       {"x": .75, "y": .7, "angle": 145}], "foot": [None, None]})
        self.assertEqual(package["clips"][0]["keys"], [{"frame": 1}, {"frame": 1}])
        package["size"] = [16385, 32]
        with self.assertRaisesRegex(ValueError, "^mirrored sheet exceeds 16384 pixels, split the clips$"):
            export._mirror(package)

    def test_entry_preserves_named_receipts_utf8_and_texturepacker_frames(self):
        source = self.root / "metadata.json"
        doc = timeline()
        doc["frameTags"] = [{"name": "é turn", "from": 0, "to": 1}]
        source.write_text(json.dumps(doc))
        Image.new("RGBA", (4, 2), (31, 51, 71, 255)).save(self.root / "atlas.png")
        out = self.root / "out"
        out.mkdir()
        request = {"input": source.name, "name": "Fixture"}
        path = export.animexport(dict(request, texturepacker="both"), out, self.root.joinpath, None)
        text = path.read_text()
        self.assertIn("é turn", text)
        self.assertTrue(text.endswith("\n"))
        package = json.loads(text)
        self.assertEqual({key: package[key] for key in ("schema", "name", "image", "size", "origin", "alpha", "blend",
                                                        "fps", "pixels_per_unit", "files")}, {
            "schema": "artpipe.animexport.v1", "name": "Fixture", "image": "sheet.png", "size": [4, 2],
            "origin": "top-left", "alpha": "premultiplied", "blend": "multiply", "fps": 24.,
            "pixels_per_unit": 64, "files": ["sheet.png"],
        })
        hashed = json.loads((out / "animexport.tp.json").read_text())
        array = json.loads((out / "animexport.tp-array.json").read_text())
        self.assertEqual([entry["frame"] for entry in hashed["frames"].values()],
                         [{"x": 0, "y": 0, "w": 2, "h": 2}, {"x": 2, "y": 0, "w": 2, "h": 2}])
        self.assertEqual(len(array["frames"]), 2)
        custom = self.root / "custom"
        custom.mkdir()
        custom_path = export.animexport(dict(request, pixels_per_unit=.5), custom, self.root.joinpath, None)
        self.assertEqual(json.loads(custom_path.read_text())["pixels_per_unit"], .5)
        source.write_text(json.dumps(dict(doc, atlas_size=[0, 2])))
        with self.assertRaisesRegex(ValueError, "^expected positive atlas_size$"):
            export._load(self.job, self.root.joinpath)
        source.write_text(json.dumps(dict(doc, pixels_per_unit=0)))
        with self.assertRaisesRegex(ValueError, "^pixels_per_unit must be positive$"):
            export.animexport(request, out, self.root.joinpath, None)
        doc["timeline"]["fps"] = float("nan")
        source.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "Out of range float values"):
            export.animexport(request, out, self.root.joinpath, None)

    def test_duplicate_source_filenames_get_unique_names_across_atlas_flipbook_and_animexport(self):
        import atlaspack
        import sprites
        from PIL import Image

        frames = []
        for i in range(6):
            folder = self.root / f"slot_{i}"
            folder.mkdir()
            img = folder / "pixel.png"
            Image.new("RGBA", (16, 16), (30 * i, 120, 200, 255)).save(img)
            frames.append(str(img))
        expected = [f"pixel_{i:02d}.png" for i in range(6)]

        # atlas -> atlas.json + atlas.tp.json
        atlas_dir = self.root / "atlas_dup"
        atlas_dir.mkdir()
        sprites.sprites({"kind": "atlas", "frames": frames, "columns": 6, "texturepacker": "hash"},
                        atlas_dir, Path, None)
        self.assertEqual([f["filename"] for f in json.loads((atlas_dir / "atlas.json").read_text())["frames"]], expected)
        self.assertEqual(list(json.loads((atlas_dir / "atlas.tp.json").read_text())["frames"]), expected)

        # atlaspack -> atlas.json + atlas.tp.json
        pack_dir = self.root / "pack_dup"
        pack_dir.mkdir()
        atlaspack.atlaspack({"kind": "atlaspack", "frames": frames, "texturepacker": "hash"},
                            pack_dir, Path, None)
        self.assertEqual([f["filename"] for f in json.loads((pack_dir / "atlas.json").read_text())["frames"]], expected)
        self.assertEqual(list(json.loads((pack_dir / "atlas.tp.json").read_text())["frames"]), expected)

        # flipbook -> flipbook.json
        fb_dir = self.root / "fb_dup"
        fb_dir.mkdir()
        flipbook.flipbook({"kind": "flipbook", "input": str(atlas_dir / "atlas.json")}, fb_dir, Path, None)
        self.assertEqual(json.loads((fb_dir / "flipbook.json").read_text())["frame_names"], expected)

        # animexport -> animexport.json + animexport.tp.json + animexport.tp-array.json
        ae_dir = self.root / "ae_dup"
        ae_dir.mkdir()
        export.animexport({"kind": "animexport", "input": str(atlas_dir / "atlas.json"),
                           "name": "trot", "texturepacker": "both"}, ae_dir, Path, None)
        self.assertEqual(json.loads((ae_dir / "animexport.json").read_text())["frame_names"], expected)
        legacy = [f"trot_{i:04d}.png" for i in range(6)]
        self.assertEqual(list(json.loads((ae_dir / "animexport.tp.json").read_text())["frames"]), legacy)
        self.assertEqual([f["filename"] for f in json.loads((ae_dir / "animexport.tp-array.json").read_text())["frames"]], legacy)

        # Caller-supplied frame_names override defaults and reject duplicates.
        custom = [f"fox_{i}.png" for i in range(6)]
        custom_dir = self.root / "atlas_custom"
        custom_dir.mkdir()
        sprites.sprites({"kind": "atlas", "frames": frames, "frame_names": custom, "columns": 6},
                        custom_dir, Path, None)
        self.assertEqual([f["filename"] for f in json.loads((custom_dir / "atlas.json").read_text())["frames"]], custom)
        ae_custom = self.root / "ae_custom"
        ae_custom.mkdir()
        export.animexport({"kind": "animexport", "input": str(atlas_dir / "atlas.json"),
                           "name": "trot", "frame_names": custom, "texturepacker": "hash"}, ae_custom, Path, None)
        self.assertEqual(json.loads((ae_custom / "animexport.json").read_text())["frame_names"], custom)
        self.assertEqual(list(json.loads((ae_custom / "animexport.tp.json").read_text())["frames"]), custom)
        with self.assertRaisesRegex(ValueError, "frame_names must be unique"):
            sprites.unique_frame_names(frames, explicit=["dup.png"] * 6)
