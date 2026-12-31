"""Direct, offline checks of the job contract with tiny media fixtures."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))

import contract
import design_views
import edit_recipe
import glbcheck
import looklock
import surface_fields


def png_header(width, height):
    chunk = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + chunk + struct.pack(">I", zlib.crc32(chunk))


class ContractFixtures:
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def check_step(self, kind, **fields):
        return contract.step({"id": "sample", "kind": kind, **fields}, {}, self.folder.joinpath, {})


class ContractTests(ContractFixtures, unittest.TestCase):
    def test_description_reports_required_fields_choices_and_default_engines(self):
        schema = contract.describe()
        self.assertEqual(schema["normalmap"]["required"], ["input"])
        self.assertIn("input", schema["normalmap"]["fields"])
        for kind in ("image", "pose", "edit"):      # the caller chooses
            self.assertNotIn("default_engine", schema[kind])
            self.assertIn("fall back to Klein" if kind == "edit" else "No default", schema[kind]["choose_model"])
        self.assertEqual(schema["image"]["defaults"]["batch_size"], 1)
        self.assertEqual(schema["multiview"]["defaults"]["model"], "sdxl")
        self.assertEqual(schema["vid2sheet"]["defaults"]["fps"], 24)
        self.assertEqual(schema["vid2sheet"]["choices"]["anchor"], ["centroid", "bottom-center", "fixed"])
        self.assertEqual(schema["vid2sheet"]["applies_to"]["gamma"], ["luma"])
        self.assertEqual(schema["vid2sheet"]["applies_to"]["tolerance"], ["key"])
        self.assertIn("distill", schema["edit"]["fields"])
        self.assertEqual(schema["atlaspack"]["required"], [])

    def test_media_outputs_follow_declared_mode_and_flags(self):
        cases = (
            ({"kind": "video"}, {"": "video", "video.mp4": "video", "frames.json": "sequence",
                                  "frames": "directory"}),
            ({"kind": "interpolate"}, {"": "sequence", "frames.json": "sequence", "frames": "directory"}),
            ({"kind": "shadowproxy", "lit_card": False, "diorama": "$scene"},
             {"": "glb", "proxy.glb": "glb", "contact_shadow.png": "image", "shadowproxy.json": "shadowproxy",
              "diorama_lit.glb": "glb"}),
            ({"kind": "voxstack", "preview": False, "export_vox": True},
             {"": "image", "strip.png": "image", "stack.json": "voxstack", "slices": "directory",
              "model.vox": "vox"}),
            ({"kind": "audioqa", "spectrogram": True},
             {"": "audioqa", "audioqa.json": "audioqa", "spectrogram.png": "image"}),
            ({"kind": "music", "stems": ["bass"]},
             {"": "audio", "music.wav": "audio", "audio.json": "metadata", "stem_bass.wav": "audio"}),
            ({"kind": "flipbook", "texturepacker": "both"},
             {"": "flipbook", "flipbook.json": "flipbook", "flipbook.tp.json": "texturepacker",
              "flipbook.tp-array.json": "texturepacker"}),
            ({"kind": "tile", "field": {}}, {"": "image", "albedo.png": "image",
                                             "repeat-check.png": "image", "field.json": "metadata"}),
            ({"kind": "upscale", "tile_size": 256}, {"": "image", "upscaled.png": "image",
                                                     "upscale.json": "metadata", "tiles.json": "metadata",
                                                     "coverage.png": "image", "seams.png": "image"}),
            ({"kind": "layers", "input": "design.ora", "indexed": {}},
             {"": "directory", "layout.json": "layout", "layers": "directory", "composite.png": "image",
              "roundtrip.json": "metadata", "cels": "directory", "cels/timeline.json": "metadata"}),
            ({"kind": "layers", "layers": [{"input": "$foreground"}]},
             {"": "ora", "layers.ora": "ora", "composite.png": "image", "layout.json": "metadata"}),
            ({"kind": "animqa"},
             {"": "animqa", "qa.json": "animqa", "silhouettes.png": "image", "flow.png": "image",
              "contacts.png": "image"}),
            ({"kind": "animqa", "loop": False},
             {"": "animqa", "qa.json": "animqa", "silhouettes.png": "image", "flow.png": "image",
              "contacts.png": "image"}),
            ({"kind": "normalmap"},
             {"": "image", "normal.png": "image", "normalmap.json": "metadata", "repeat-check.png": "image"}),
            ({"kind": "normalmap", "tileable": False},
             {"": "image", "normal.png": "image", "normalmap.json": "metadata"}),
            ({"kind": "normalmap", "preview": False},
             {"": "image", "normal.png": "image", "normalmap.json": "metadata"}),
            ({"kind": "glbcheck"}, {"": "glbcheck", "glbcheck.json": "glbcheck"}),
            ({"kind": "wavcheck"}, {"": "wavcheck", "wavcheck.json": "wavcheck"}),
            ({"kind": "dircheck"}, {"": "dircheck", "dircheck.json": "dircheck"}),
            ({"kind": "qacheck"}, {"": "qacheck", "qacheck.json": "qacheck"}),
            ({"kind": "rig", "morph_targets": [{}]},
             {"": "glb", "rigged.glb": "glb", "skeleton.json": "json"}),
            ({"kind": "retarget", "contacts": True},
             {"": "glb", "animated.glb": "glb", "mapping.json": "json"}),
            ({"kind": "repair", "mode": "inpaint", "tile_size": 256, "grain_patches": []},
             {"": "image", "retouched.png": "image", "tiles.json": "metadata", "coverage.png": "image",
              "seams.png": "image", "grain.json": "json"}),
            ({"kind": "repair", "mode": "img2img"},
             {"": "image", "pass-01.png": "image", "retouched.png": "image", "source.png": "image"}),
        )
        for step, expected in cases:
            with self.subTest(step=step):
                self.assertEqual(contract.outputs(step, {}), expected)
        # The cutout of one element of a layeredge step, which the guides name.
        edge = {"edge": contract.declaration({"kind": "layeredge", "input": "a.png", "elements": "parts.json"}, {})}
        self.assertEqual(("foreground/000.png", "image"), contract.reference("@edge/foreground/000.png", edge))
        for leaf in ("foreground/0.png", "foreground/000.jpg", "foreground/../000.png"):
            self.assertRaises(ValueError, contract.reference, f"@edge/{leaf}", edge)
        for kind, options, expected in (
            ("video", {"frames": 7}, 7), ("vfx3d", {"frames": 4}, 4),
            ("cutoutrig", {"count": 3, "facings": ["front", "side"]}, 6),
            ("vid2sheet", {"max_frames": 6}, 6), ("interpolate", {}, None), ("animate", {}, 24),
        ):
            with self.subTest(kind=kind):
                self.assertEqual(contract.frame_limit({"kind": kind, **options}), expected)

    def test_required_fields_and_template_slots(self):
        self.check_step("normalmap", input="$source")
        self.check_step("edit", prompt="Retouch", input="$source")
        for kind, fields, error in (
            ("normalmap", {}, "sample: missing input"),
            ("normalmap", {"input": "$source", "unknown": 1}, "unsupported keys.*unknown"),
            ("normalmap", {"input": "$0bad"}, "Invalid input slot"),
            ("edit", {"input": "$source"}, "missing prompt"),
            ("edit", {"input": "$source", "prompt": "Retouch", "keep_source": 1}, "keep_source is true or false"),
            ("edit", {"input": "$source", "prompt": "Retouch", "distill": True}, "option of engine qwenedit"),
            ("atlas", {"input": "$source", "frames": ["$frame"]}, "exclusively"),
            ("image", {"prompt": "Sample", "cfg": 0}, "cfg must be positive"),
        ):
            with self.subTest(kind=kind, fields=fields), self.assertRaisesRegex(ValueError, error):
                self.check_step(kind, **fields)
        source = {"kind": "normalmap", "input": "$source"}
        slots = {}
        contract.check_inputs(source, {}, self.folder.joinpath, slots)
        self.assertEqual(slots, {"source": ["image"]})
        with self.assertRaisesRegex(ValueError, "Conflicting types"):
            contract.check_inputs({"kind": "wavcheck", "input": "$source"}, {}, self.folder.joinpath, slots)
        with self.assertRaisesRegex(ValueError, "Bind"):
            contract.check_inputs(source, {}, self.folder.joinpath)

    def test_a_repair_without_a_mask_names_the_other_ways(self):
        with self.assertRaisesRegex(ValueError, "missing mask.*repaint.*element.*box"):
            self.check_step("repair", input="picture.png", prompt="a hat")

    def test_settings_constraints_accept_boundaries_and_reject_invalid_values(self):
        valid = {
            "mesh": {"prediction": "x0", "clip_skip": 24, "shift": 0.01, "steps": 1,
                     "resolution": 512, "texture_size": 1024, "matte": "alpha", "material": "vertex"},
            "particles": {"size": [1, 2], "count": 2, "fps": 1000, "pivot": [0, 1],
                          "durations_ms": [1, 100], "palette": ["#000000", "#abcdef", "#FFFFFF"]},
            "meshprep": {"low": "$mesh", "pivot": [0, 1, -2], "uv_tile": [0, -1],
                         "uv_set": 0, "bake_maps": ["ids", "thickness"], "max_triangles": 4, "texture_size": 64},
            "sfx": {"prompt": "Soft click", "seconds": 0.05, "trim_db": -120, "steps": 16},
            "parallax": {"crop": 1, "depths": [1, 0], "layers": ["a.png", "b.png"]},
        }
        for kind, fields in valid.items():
            with self.subTest(kind=kind):
                contract.settings({"kind": kind, **fields})
        for kind, key, value, error in (
            ("mesh", "prediction", "wrong", "choose prediction"),
            ("mesh", "clip_skip", True, "clip_skip"),
            ("mesh", "clip_skip", 25, "clip_skip"),
            ("mesh", "clip_skip", 0, "clip_skip"),
            ("mesh", "shift", float("inf"), "shift must be positive"),
            ("mesh", "shift", 0, "shift must be positive"),
            ("mesh", "steps", True, "positive integer"),
            ("mesh", "steps", 0, "positive integer"),
            ("mesh", "resolution", 256, "choose resolution"),
            ("mesh", "texture_size", 64, "choose texture_size"),
            ("mesh", "matte", "bad", "choose matte"),
            ("mesh", "material", "bad", "choose material"),
            ("mesh", "prompt", " ", "nonempty text"),
            ("mesh", "prompt", 1, "nonempty text"),
            ("mesh", "style", 1, "must be text"),
            ("mesh", "preview", 1, "must be boolean"),
            ("particles", "size", [1, 0], "width,height"),
            ("particles", "fps", 1001, "cannot exceed 1000"),
            ("particles", "fps", 0, "positive"),
            ("particles", "pivot", [0, 1.1], "normalized pair"),
            ("particles", "durations_ms", [100], "one duration per frame"),
            ("particles", "durations_ms", [0, 100], "positive integers"),
            ("particles", "color", "#000000", "palette exclusively"),
            ("particles", "palette", ["#000000"], "three #rrggbb"),
            ("meshprep", "height", 1, "retains source scale"),
            ("meshprep", "uv_set", -1, "zero-based uv_set"),
            ("meshprep", "uv_tile", [0.0, 1], "2 coordinates"),
            ("meshprep", "pivot", [0, 1], "3 coordinates"),
            ("meshprep", "bake_maps", ["ids", "ids"], "bake_maps supports"),
            ("meshprep", "max_triangles", 3, "integer in"),
            ("meshprep", "texture_size", 4097, "integer in"),
            ("sfx", "seconds", 0.049, "0.05..180"),
            ("sfx", "seconds", 181, "0.05..180"),
            ("sfx", "trim_db", 0, "dB relative"),
            ("sfx", "loop", True, "Loops keep their length"),
            ("sfx", "engine", "acestep", "choose engine"),
            ("sfx", "steps", 0, "positive integer"),
            ("parallax", "crop", 0, "crop must be"),
            ("parallax", "depths", [0, 1], "non-increasing"),
        ):
            with self.subTest(kind=kind, key=key, value=value), self.assertRaisesRegex(ValueError, error):
                contract.settings({"kind": kind, **valid[kind], key: value})

    def test_batch_frames_and_typed_references(self):
        particles = contract.declaration({"kind": "particles", "count": 3, "batch_size": 2, "preview": False}, {})
        used = {"spark": particles}
        self.assertEqual(particles["outputs"], {"": "image", "atlas.png": "image",
                                                "atlas.json": "atlas", "frames": "directory",
                                                "batch/0002/pass-01.png": "image"})
        self.assertEqual(particles["count"], 3)
        for suffix, expected in (
            ("", ("", "image")), ("/=atlas", ("atlas.json", "atlas")),
            ("/frames/0000.png", ("frames/0000.png", "image")),
            ("/frames/0002.png", ("frames/0002.png", "image")),
            ("/batch/0002/pass-01.png", ("batch/0002/pass-01.png", "image")),
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(contract.reference("@spark" + suffix, used), expected)
        for suffix in ("/frames/0003.png", "/frames/00002.png", "/batch/0001/pass-01.png",
                       "/batch/0003/pass-01.png", "/batch/0002/other.png"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "unavailable"):
                contract.reference("@spark" + suffix, used)
        for ref in ("@later", "@spark/../atlas.png"):
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "earlier step reference"):
                contract.reference(ref, used)
        self.assertEqual(list(contract.batch_dirs(self.folder, 3)),
                         [self.folder, self.folder / "batch/0002", self.folder / "batch/0003"])

    def test_packed_layout_reports_do_not_claim_to_be_reusable_layout_inputs(self):
        for step in ({"kind": "layers", "layers": ["background.png"]}, {"kind": "inkpaint"}):
            with self.subTest(kind=step["kind"]):
                used = {"producer": contract.declaration(step, {})}
                self.assertEqual(contract.reference("@producer/layout.json", used), ("layout.json", "metadata"))
                self.assertEqual(contract.reference("@producer/layers.ora", used), ("layers.ora", "ora"))

        portable = contract.outputs({"kind": "layers", "input": "packed.ora"}, {})
        self.assertEqual(portable["layout.json"], "layout")

    def test_optional_outputs_preserve_primary_and_media_types(self):
        mesh = contract.declaration({"kind": "meshprep", "low": "$mesh", "glbpack": True,
                                     "bake_maps": ["ids", "thickness"]}, {})
        self.assertEqual(mesh["outputs"], {"": "glb", "prop.glb": "glb", "prop.packed.glb": "glb",
                                           "projection.json": "metadata", "rear.png": "image",
                                           "ids.png": "image", "thickness.png": "image"})
        self.assertEqual(mesh["named"]["primary"]["path"], "prop.glb")
        sheet = contract.outputs({"kind": "atlas", "texturepacker": "both", "ktx2": True,
                                  "image_formats": ["avif"]}, {})
        self.assertEqual(sheet, {"": "image", "atlas.png": "image", "atlas.json": "atlas",
                                 "preview.webp": "image", "atlas.tp.json": "texturepacker",
                                 "atlas.tp-array.json": "texturepacker", "atlas.ktx2": "ktx2", "atlas.avif": "image"})

    def test_path_locations_leave_text_and_generation_counts_alone(self):
        job = {"kind": "edit", "prompt": "@unchanged", "input": "$base",
               "regions": [{"mask": "$region", "control": "$guide", "prompt": "$unchanged"}],
               "recolor": [{"mask": "$paint", "masks": {"one": "$extra"},
                            "match": {"image": "$match", "mask": "$match_mask"}}],
               "transform": [{"from": "$source", "from_mask": "$cut", "mask": "$destination"}],
               "references": ["$reference"]}
        locations = list(contract.paths(job))
        self.assertEqual([owner[key] for owner, key in locations],
                         ["$region", "$guide", "$paint", "$extra", "$match", "$match_mask",
                          "$destination", "$source", "$cut", "$base", "$reference"])
        for owner, key in locations:
            owner[key] = "bound.png"
        self.assertEqual(job["regions"][0], {"mask": "bound.png", "control": "bound.png", "prompt": "$unchanged"})
        self.assertEqual(job["prompt"], "@unchanged")
        self.assertEqual(job["references"], ["bound.png"])
        self.assertEqual(list(contract.paths({"kind": "video", "frames": 7})), [])

    def test_plan_checks_raster_headers_and_minimum_dimensions(self):
        path = self.folder / "swatch.png"
        for raw, error in (
            (png_header(0, 4), "invalid PNG dimensions"),
            (png_header(8, 8)[:-1], "invalid PNG header"),
            (png_header(8, 8)[:-1] + b"\xff", "invalid PNG header"),
            (b"not an image", "unrecognized raster"),
            (png_header(2, 4), "at least 3x3"),
        ):
            path.write_bytes(raw)
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, error):
                self.check_step("normalmap", input=path.name)
        path.write_bytes(png_header(3, 3))
        self.check_step("normalmap", input=path.name)
        self.assertEqual(contract._image_header(path), (3, 3))
        for name, header in (("photo.jpg", b"\xff\xd8\xff"), ("frame.webp", b"RIFF\0\0\0\0WEBP"),
                             ("frame.avif", b"\0\0\0\x10ftypavif")):
            other = self.folder / name
            other.write_bytes(header)
            self.assertIsNone(contract._image_header(other))


class ContractCatalogTests(unittest.TestCase):
    def test_family_and_mode_schema(self):
        schema = contract.describe()
        self.assertTrue({"effect", "frames", "motion_vectors"} <= set(schema["vfx3d"]["fields"]))
        self.assertEqual(schema["tile3d"]["required"], ["input", "tiles"])
        self.assertIn("model", schema["multiview"]["fields"])
        self.assertNotIn("variant", schema["multiview"]["fields"])
        self.assertEqual(set(schema["meshprep"]["defaults"]) & {"texture_size"}, {"texture_size"})
        self.assertIn("target", contract.REPAIR_MODE_FIELDS["inpaint"])
        self.assertTrue({"crop_context", "feather", "control"} <= contract.REPAIR_MODE_FIELDS["img2img"])
        self.assertNotIn("weight_dtype", schema["pose"]["fields"])
        self.assertEqual(schema["image"]["fields"].count("weight_dtype"), 1)
        self.assertNotIn("", contract.ALL_REPAIR_MODE_FIELDS)
        for name in ("diorama", "impostor"):
            self.assertTrue(schema[name]["defaults"])
        self.assertTrue(schema["diorama"]["options"])
        self.assertTrue(schema["impostor"]["modes"])

    def test_image_authoring_defaults_and_help(self):
        schema = contract.describe()
        self.assertEqual(schema["image"]["defaults"]["seed"], 42)
        self.assertEqual(schema["vid2sheet"]["defaults"]["threshold"], 0.03)
        self.assertIs(schema["depth"]["defaults"]["sky_clip"], False)
        self.assertIs(schema["upscale"]["defaults"]["anchor"], True)
        self.assertEqual(schema["pose"]["defaults"]["weight"], 0.55)
        self.assertEqual(schema["pose"]["defaults"]["denoise"], 0.36)
        self.assertEqual(set(schema["pose"]["prompt_facts"]), {"sdxl", "animagine"})
        edit = schema["edit"]
        self.assertIn("dimensions", edit["defaults"]["size"])
        self.assertEqual(edit["defaults"]["batch_size"], 1)
        recipe = edit["prompt_recipe"]
        self.assertIn("recolour", recipe["source"])
        self.assertIn(" or ", recipe["style"])
        self.assertIn("wins", recipe["prompt"])
        self.assertEqual(schema["image"]["regions"]["prompt"], "optional local text")
        self.assertEqual(schema["image"]["regions"]["weight"], "SDXL 0.55, Klein 1.0")
        self.assertEqual(schema["image"]["regions"]["strength"], 1.0)
        self.assertNotIn("klein", schema["pose"]["regions"])
        self.assertIn("sdxl", schema["repair"]["prompt_facts"])
        self.assertEqual(schema["repair"]["defaults"]["sampler"]["sdxl"], "dpmpp_2m")
        self.assertIn("denoise", schema["inpaint"]["defaults"])
        self.assertIn("made the picture", schema["repair"]["defaults"]["engine"])
        self.assertIn("made the picture", schema["inpaint"]["defaults"]["engine"])
        self.assertEqual(schema["inpaint"]["defaults"]["batch_size"], 1)
        self.assertIn("made the picture", schema["outpaint"]["defaults"]["engine"])
        self.assertEqual(schema["outpaint"]["defaults"]["overlap"], 0)
        self.assertIn("spill", edit["max_leak"])
        self.assertIn("zimage", schema["repair"]["control_type"])
        self.assertEqual(edit["transform"][0]["from_mask"], "image")
        self.assertIn("from", edit["transform"][0])
        self.assertIs(edit["transform"][0]["mirror"], False)
        self.assertIn("defaults.crop_context", edit["crop_context"])
        self.assertIn("source_keypoints", edit["repose"])
        self.assertIn("from", edit["repose"])
        self.assertIn("box", edit["canvas"])
        self.assertEqual(edit["canvas"]["context"], 0)
        self.assertIn("backdrop", edit["cleanup"])
        self.assertIn("mask", schema["img2img"]["recolor"][0])
        self.assertIn("direction", schema["tile3d"]["tiles"])
        self.assertIn("stl_scale", schema["glbcheck"]["options"])
        self.assertEqual(schema["video"]["frames"], "4n+1 in 5..16381")

    def test_repair_and_edit_engine_lists_match_supported_engines(self):
        schema = contract.describe()
        self.assertEqual(set(schema["edit"]["prompt_facts"]), {"klein", "qwenedit"})
        new = {"flux1", "krea2", "chroma", "sd15"}
        self.assertEqual(set(schema["repair"]["prompt_facts"]), {"sdxl", "klein", "animagine", "anime", "zimage"} | new)
        self.assertEqual(set(schema["inpaint"]["prompt_facts"]), {"sdxl", "klein", "animagine", "anime", "zimage"} | new)
        self.assertEqual(set(schema["outpaint"]["prompt_facts"]), {"sdxl", "klein", "animagine", "anime"} | new)
        self.assertEqual(set(schema["img2img"]["prompt_facts"]), {"sdxl", "animagine", "anime", "zimage"} | new)
        self.assertNotIn("no input/references, regions, pose, or repair", schema["repair"]["prompt_facts"]["zimage"])
        root = Path(__file__).resolve().parents[2]
        images_doc = (root / "docs/artpipe/workflows/images.md").read_text(encoding="utf-8")
        repair_doc = (root / "docs/artpipe/kinds/repair.md").read_text(encoding="utf-8")
        self.assertIn("Repairs run on the model that made the picture. By name: `sdxl`, `klein`", images_doc)
        self.assertIn("| `fill` |", repair_doc)

    def test_audio_descriptions_advertise_each_mode(self):
        schema = contract.describe()
        self.assertIn("modes", schema["audioloop"])
        self.assertIn("loop", schema["audio"]["defaults"])
        self.assertEqual(schema["audio"]["defaults"]["batch_size"], 1)
        self.assertEqual(schema["audio"]["goal_defaults"]["score"]["beats_per_bar"], 4)
        self.assertEqual(schema["audio"]["stable_audio"]["modes"]["music"], {"model": "music", "seconds": 24})
        self.assertEqual(schema["sfx"]["defaults"]["engine"], "stable_audio")
        self.assertEqual(schema["sfx"]["defaults"]["seconds"], 3)
        self.assertIn("effect", schema["vfx3d"]["choices"])
        self.assertIn("effect", schema["particles"]["choices"])
        self.assertEqual(schema["music"]["defaults"]["engine"], "acestep_base")
        self.assertEqual(schema["music"]["default_engine"], "acestep_base")
        self.assertEqual(schema["music"]["defaults"]["seconds"], 24)


class ContractHandoffTests(ContractFixtures, unittest.TestCase):
    def test_path_roles_include_only_bindable_files(self):
        for job, expected in (
            ({"kind": "glbcheck", "input": "a.glb", "compare": "b.usd"}, ["b.usd", "a.glb"]),
            ({"kind": "audioloop", "input": "a.wav", "stems": ["b.wav", "c.wav"]}, ["b.wav", "c.wav", "a.wav"]),
            ({"kind": "meshprep", "input": "a.glb", "low": "b.glb", "cage": "c.glb", "decal": "d.png"},
             ["b.glb", "c.glb", "d.png", "a.glb"]),
            ({"kind": "image", "lora": "@learn/lora", "loras": [{"file": "@other/lora"}, {"file": "kept"}]},
             ["@learn/lora", "@other/lora"]),
            ({"kind": "dircheck", "input": "$sheet", "normals": "$normals"}, ["$sheet", "$normals"]),
            ({"kind": "shadowproxy", "input": "$mesh", "depth": "$depth", "normal": None,
              "normals": ["$left", None, "$right"]}, ["$mesh", "$depth", "$left", "$right"]),
            ({"kind": "animexport", "input": "$sheet", "image": "$atlas"}, ["$sheet", "$atlas"]),
            ({"kind": "layers", "layers": [{"image": "$paint", "mask": "$region", "protect": "$protect"},
                                          {"input": "$line"}, "$overlay"]},
             ["$paint", "$region", "$protect", "$line", "$overlay"]),
            ({"kind": "animate", "parts": [{"input": "$sprite"}]}, ["$sprite"]),
            ({"kind": "atlas", "frames": ["$first", "$second"]}, ["$first", "$second"]),
            ({"kind": "sfxvar", "input": ["$one", "$two"]}, ["$one", "$two"]),
        ):
            with self.subTest(job=job):
                self.assertEqual([owner[key] for owner, key in contract.paths(job)], expected)
        with self.assertRaisesRegex(ValueError, "regions must be a list of objects"):
            list(contract.paths({"kind": "image", "regions": ["bad"]}))
        with self.assertRaisesRegex(ValueError, r"parts\[0\] needs input"):
            list(contract.paths({"kind": "animate", "parts": [{}]}))

    def test_dircheck_masks_backend_is_not_a_path_list(self):
        job = {"kind": "dircheck", "input": "$sheet", "masks": "inventory"}
        self.assertEqual([owner[key] for owner, key in contract.paths(job)], ["$sheet"])
        self.check_step("dircheck", input="$sheet", masks="inventory")
        with self.assertRaisesRegex(ValueError, "masks must be one of"):
            self.check_step("dircheck", input="$sheet", masks=["inventory"])

    def test_view_outputs_filter_inherited_entries_and_keep_artifact_types(self):
        inherited = {"left.png": "image", "report.png": "metadata", "nested/x.png": "image",
                     "sheet.png": "image", "control.png": "image", "readme.txt": "image"}
        expected = {"": "views", "views.json": "views", "sheet.png": "image",
                    "left.png": "image", "right.png": "image"}
        for kind in ("image", "pose"):
            step = {"kind": kind, "base": "@source", "views": [{"name": "right"}]}
            for inventory in ({"outputs": inherited}, ["left.png", "sheet.png", "control.png", "nested/x.png", "*.png"]):
                with self.subTest(kind=kind, inventory=inventory):
                    self.assertEqual(contract.outputs(step, {"source": inventory}), expected)
        self.assertEqual(contract.outputs({"kind": "multiview", "angles": [0, 90], "names": ["a", "b"]}, {}), {
            "": "sequence", "frames.json": "sequence", "frames": "directory", "views.json": "views",
            "sheet.png": "image", "a.png": "image", "b.png": "image",
        })

    def test_conditional_artifacts_follow_real_workflows(self):
        for job, leaves in (
            ({"kind": "dirsprite", "views": 4}, {"dirsprite.json": "dirsprite", "clips/00/00/frames.json": "sequence"}),
            ({"kind": "animqa"}, {"qa.json": "animqa"}),
            ({"kind": "normalmap"}, {"normalmap.json": "metadata"}),
            ({"kind": "audio", "stems": ["bass"]}, {"audio.wav": "audio", "stem_bass.wav": "audio"}),
            ({"kind": "sfxvar", "count": 2}, {"variations.json": "variations", "variations": "directory"}),
            ({"kind": "uisound"}, {"uisound.json": "uisound", "cues": "directory"}),
            ({"kind": "pixelize", "upscale": 2}, {"pixelize.json": "palette", "preview.png": "image"}),
            ({"kind": "voxstack"}, {"previews": "directory"}),
            ({"kind": "depth", "mask": "$canopy"}, {"depth.png": "image"}),
            ({"kind": "edit", "transform": []}, {"edited.png": "image", "transform.json": "json"}),
        ):
            with self.subTest(job=job):
                outputs = contract.outputs(job, {})
                self.assertEqual({name: outputs.get(name) for name in leaves}, leaves)
                if job["kind"] in ("sfxvar", "uisound"):
                    audio = {name: kind for name, kind in outputs.items() if name.endswith(".wav")}
                    self.assertTrue(audio)
                    self.assertEqual(set(audio.values()), {"audio"})
        sequence = contract.declaration({"kind": "video", "frames": 2}, {})
        self.assertEqual(contract.outputs({"kind": "litsprite", "input": "@clip/frames"}, {"clip": sequence})["normal"],
                         "directory")
        self.assertEqual(contract.outputs({"kind": "litsprite", "input": "$source"}, {})["litsprite.json"], "litsprite")
        self.assertNotIn("hand_repair.json", contract.outputs({"kind": "edit", "crop_context": 0.2}, {}))

    def test_skeleton_outputs_only_for_generated_control(self):
        for step, emits in (
            ({"kind": "pose"}, True), ({"kind": "pose", "control": "$guide"}, False),
            ({"kind": "pose", "base": "$views"}, False), ({"kind": "pose", "views": []}, False),
            ({"kind": "edit", "pose": "stand_apy"}, True),
            ({"kind": "image", "engine": "klein", "keypoints": [[0, 0, 1]] * 18}, True),
            ({"kind": "image", "engine": "sdxl", "pose": "stand_apy"}, False),
        ):
            with self.subTest(step=step):
                self.assertIs(contract.generates_skeleton(step), emits)
                self.assertIs("control.png" in contract.outputs(step, {}), emits)

    def test_step_validation_without_rendering(self):
        self.check_step("edit", input="$source", transform=[{"name": "detail", "mask": "$mask"}])
        self.check_step("edit", look="$look", prompt="Sample")
        self.check_step("image", prompt="Sample", engine="klein", width=64, height=64)
        for kind, fields, error in (
            ("layers", {"input": "$ora", "layers": ["$paint"]}, "use input or layers exclusively"),
            ("image", {"prompt": "Sample", "engine": "klein", "width": 63}, "divisible by 16 and >=64"),
            ("image", {"prompt": "Sample", "engine": "klein", "height": 66}, "divisible by 16 and >=64"),
            ("mesh", {"input": "$mesh", "resolution": 128}, "choose resolution"),
        ):
            with self.subTest(kind=kind, fields=fields), self.assertRaisesRegex(ValueError, error):
                self.check_step(kind, **fields)

    def test_settings_validate_geometry_and_mode_specific_options(self):
        valid = (
            {"kind": "pose", "reference": "$guide", "strength": 3, "weight": 0},
            {"kind": "image", "engine": "klein", "pose": "stand_apy", "yaw": 360},
            {"kind": "image", "keypoints": [[0, 0.5, 1.0]] * 18, "engine": "klein"},
            {"kind": "outpaint", "pad": [1, 0, 0, 0], "prefill": "reflect", "denoise": 0.9},
            {"kind": "sfx", "engine": "moss", "prompt": "Tap"},
            {"kind": "music", "engine": "acestep", "prompt": "Chords", "batch_size": 2},
            {"kind": "layers", "layers": [{"input": "$img", "blend": "normal", "opacity": 0.5}]},
        )
        for step in valid:
            with self.subTest(step=step):
                contract.settings(step)
        invalid = (
            ({"kind": "image", "engine": "sdxl", "pose": "stand_apy"}, "pose and keypoints on image require engine klein"),
            ({"kind": "image", "engine": "klein", "pose": "stand_apy", "yaw": 361}, "yaw must be"),
            ({"kind": "image", "engine": "klein", "keypoints": [[0, 1, 1, 1]] * 18}, "normalized"),
            ({"kind": "pose", "keypoints": [[0, 1, 1]] * 18, "pose": "stand_apy"}, "use one of pose"),
            ({"kind": "pose", "reference": "$ref", "strength": 11}, "strength must be in"),
            ({"kind": "pose", "reference": "$ref", "strength": "1"}, "strength must be in"),
            ({"kind": "pose", "regions": [{"mask": "$mask", "control": "$guide"}], "controlnet": "x"},
             "place regional guide options"),
            ({"kind": "image", "regions": [{}]}, "supply a mask"),
            ({"kind": "depth", "mask": "$sky"}, "requires sky_clip"),
            ({"kind": "depth", "sky_clip": "yes"}, "sky_clip must be boolean"),
            ({"kind": "outpaint", "pad": [0, 0, 0, 0]}, "at least one positive"),
            ({"kind": "outpaint", "pad": (1, 0, 0, 0)}, "pad needs four"),
            ({"kind": "outpaint", "pad": [1, 0, 0, 0], "prefill": "reflect", "denoise": 1}, "below 1"),
            ({"kind": "repair", "mode": "img2img", "input_tint": "blue"}, "#rrggbb midtone"),
            ({"kind": "edit", "instruction": " "}, "instruction must be nonempty"),
            ({"kind": "edit", "recolor": [{}]}, "recolor"),
            ({"kind": "inpaint", "inpaint_latent": "invalid"}, "inpaint_latent"),
            ({"kind": "inpaint", "grain_patches": [1]}, "grain"),
            ({"kind": "layers", "layers": [{"input": "$img", "blend": "bogus"}]}, "blend"),
            ({"kind": "layers", "layers": [{"input": "$img", "opacity": 1.1}]}, "opacity"),
            ({"kind": "particles", "effect": "sparks", "preset": "smoke"}, "exclusively"),
            ({"kind": "particles", "durations_ms": []}, "positive integers"),
            ({"kind": "parallax", "height": 0}, "height must be positive"),
            ({"kind": "meshprep", "max_miss_fraction": 1.01}, "fraction from 0 to 1"),
            ({"kind": "atlaspack", "trim": 1}, "trim must be boolean"),
            ({"kind": "tile3d", "tiles": "bad"}, "tiles"),
            ({"kind": "voicefx", "input": "$wave", "lowpass_hz": 100, "highpass_hz": 200}, "lowpass_hz"),
        )
        for step, error in invalid:
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, error):
                contract.settings(step)


    def test_reference_roles_bind_consumer_specific_media(self):
        used = {
            "mesh": contract.declaration({"kind": "mesh"}, {}),
            "rig": contract.declaration({"kind": "rig"}, {}),
            "shot": contract.declaration({"kind": "video"}, {}),
            "audio": contract.declaration({"kind": "music"}, {}),
            "still": contract.declaration({"kind": "image"}, {}),
        }
        for job in (
            {"kind": "meshprep", "input": "@mesh", "low": "@mesh", "cage": "@mesh"},
            {"kind": "rig", "input": "@mesh"},
            {"kind": "rig", "input": "@rig", "skeleton": "existing"},
            {"kind": "music", "input": "@audio"},
            {"kind": "dirsprite", "input": "@mesh"},
            {"kind": "litsprite", "input": "@shot/frames"},
            {"kind": "normalmap", "input": "@still"},
        ):
            with self.subTest(job=job):
                contract.check_inputs(job, used, self.folder.joinpath)
        for job, error in (
            ({"kind": "rig", "input": "@mesh", "skeleton": "existing"}, "Existing skeleton requires a rigged GLB"),
            ({"kind": "rig", "input": "@rig"}, "Rig requires a static GLB"),
            ({"kind": "retarget", "input": "@mesh"}, "Retarget requires a rigged GLB"),
            ({"kind": "retarget", "input": "@rig", "motion": "@mesh"}, "mesh is static"),
            ({"kind": "dirsprite", "input": "@mesh", "require_animation": True}, "mesh is static"),
            ({"kind": "normalmap", "input": "@audio"}, "gives audio, expected"),
        ):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, error):
                contract.check_inputs(job, used, self.folder.joinpath)
        slots = {}
        for job, expected in (
            ({"kind": "layers", "input": "$layers"}, {"layers": ["layout", "ora"]}),
            ({"kind": "voxstack", "input": "$model", "palette": "$palette"},
             {"layers": ["layout", "ora"], "model": ["glb", "vox"], "palette": ["palette"]}),
            ({"kind": "pixelize", "input": "$pixels", "palette": "$palette"},
             {"layers": ["layout", "ora"], "model": ["glb", "vox"], "palette": ["palette"], "pixels": ["image"]}),
            ({"kind": "wavcheck", "input": "$audio"}, {"layers": ["layout", "ora"], "model": ["glb", "vox"],
                                                      "palette": ["palette"], "pixels": ["image"], "audio": ["audio"]}),
        ):
            with self.subTest(job=job):
                contract.check_inputs(job, {}, self.folder.joinpath, slots)
                self.assertEqual(slots, expected)
        unpack = contract.declaration({"kind": "layers", "input": "source.ora"}, {})
        self.assertEqual(contract.reference("@layers/layers/01.png", {"layers": unpack}), ("layers/01.png", "image"))
        self.assertEqual(contract.declaration({"kind": "video", "batch_size": 3}, {})["batch_size"], 3)

    def test_plan_validates_local_media_formats_without_decoding(self):
        import json
        from PIL import Image

        def glb(name, asset):
            content = json.dumps(asset).encode()
            content += b" " * (-len(content) % 4)
            data = struct.pack("<4sII", b"glTF", 2, 20 + len(content)) + struct.pack("<I4s", len(content), b"JSON")
            (self.folder / name).write_bytes(data + content)

        valid_glb = {"asset": {"version": "2.0"}}
        glb("static.glb", valid_glb)
        glb("motion.glb", {**valid_glb, "animations": [{"name": "Walk"}]})
        glb("bad.glb", {"asset": {"version": "1.0"}})
        (self.folder / "take.flac").touch()
        (self.folder / "take.wav").touch()
        (self.folder / "take.bvh").touch()
        (self.folder / "wrong.txt").touch()
        (self.folder / "mesh.usd").touch()
        (self.folder / "clip.mp4").touch()
        (self.folder / "unpacked.ora").touch()
        (self.folder / "palette.hex").touch()
        (self.folder / "frames").mkdir()
        (self.folder / "empty").mkdir()
        (self.folder / "frames/0000.png").write_bytes(png_header(5, 5))
        Image.new("L", (5, 5), 0).save(self.folder / "blank.png")
        Image.new("L", (6, 5), 255).save(self.folder / "white.png")
        cases = (
            ({"kind": "atlas", "input": "frames"}, None),
            ({"kind": "atlas", "input": "empty"}, "directory of PNG frames"),
            ({"kind": "layers", "input": "unpacked.ora"}, None),
            ({"kind": "glbcheck", "input": "static.glb", "compare": "mesh.usd"}, None),
            ({"kind": "glbcheck", "input": "static.glb", "compare": "wrong.txt"}, "Compare with one of"),
            ({"kind": "video", "input": "skip.txt"}, "missing"),
            ({"kind": "vid2sheet", "input": "clip.mp4"}, None),
            ({"kind": "vid2sheet", "input": "wrong.txt"}, "MP4"),
            ({"kind": "audioqa", "input": "take.flac"}, None),
            ({"kind": "wavcheck", "input": "take.flac"}, "PCM WAV"),
            ({"kind": "wavcheck", "input": "take.wav"}, None),
            ({"kind": "music", "input": "take.wav"}, "readable PCM16 WAV"),
            ({"kind": "retarget", "input": "static.glb", "motion": "take.bvh"}, None),
            ({"kind": "retarget", "input": "static.glb", "motion": "wrong.txt"}, "Motion needs BVH"),
            ({"kind": "retarget", "input": "static.glb", "motion": "motion.glb"}, None),
            ({"kind": "dirsprite", "input": "static.glb"}, None),
            ({"kind": "dirsprite", "input": "static.glb", "require_animation": True}, "needs animation tracks"),
            ({"kind": "impostor", "input": "bad.glb"}, "Expected glTF 2.0 asset metadata"),
            ({"kind": "pixelize", "input": "blank.png", "palette": "palette.hex"}, None),
            ({"kind": "pixelize", "input": "blank.png", "palette": "mesh.usd"}, "palette file"),
            ({"kind": "edit", "input": "blank.png", "mask": "white.png"}, "source image dimensions must match"),
            ({"kind": "litsprite", "input": ["blank.png", "white.png"], "method": "photometric"},
             "registered images of equal dimensions"),
        )
        for job, error in cases:
            with self.subTest(job=job):
                if error:
                    with self.assertRaisesRegex((ValueError, FileNotFoundError), error):
                        contract.check_inputs(job, {}, self.folder.joinpath)
                else:
                    contract.check_inputs(job, {}, self.folder.joinpath)
        with self.assertRaisesRegex(ValueError, "empty mask"):
            contract.check_inputs({"kind": "edit", "input": "blank.png", "mask": "blank.png"},
                                  {}, self.folder.joinpath, inspect_media=True)
        contract.check_inputs({"kind": "layers", "layers": [{"input": "blank.png", "mask": "blank.png"}]},
                              {}, self.folder.joinpath, inspect_media=True)
        self.assertEqual(contract._image_size(self.folder / "blank.png", {"kind": "compose"}, "mask", True),
                         (5, 5))
        self.assertEqual(contract._image_size(self.folder / "blank.png", {"kind": "autotile", "signatures": {}},
                                              "input", False), (5, 5))
        for ext, data in (("j", b"BM"), ("w", b"RIFF\0\0\0\0WEBP"), ("a", b"\0\0\0\x10ftypavis")):
            path = self.folder / ext
            path.write_bytes(data)
            self.assertIsNone(contract._image_header(path))


    def test_legacy_media_and_shape_boundaries(self):
        from PIL import Image

        (self.folder / "mislabelled.webp").write_bytes(b"RIFF\0\0\0\0WAVE")
        (self.folder / "bare.webp").write_bytes(b"XXXX\0\0\0\0WEBP")
        for name in ("mislabelled.webp", "bare.webp"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unrecognized raster"):
                contract._image_header(self.folder / name)
        # This legitimate IHDR CRC starts with zero. The last three bytes alone
        # represent the same integer, so the length check must reject the short file.
        width = next(w for w in range(1, 2048) if png_header(w, 16)[29] == 0)
        (self.folder / "truncated.png").write_bytes(png_header(width, 16)[:29] + png_header(width, 16)[30:])
        with self.assertRaisesRegex(ValueError, "invalid PNG header"):
            contract._image_header(self.folder / "truncated.png")
        (self.folder / "tile.xpm").write_bytes(b"/* XPM */")
        self.assertIsNone(contract.check_inputs({"kind": "tile3d", "input": "tile.xpm"}, {}, self.folder.joinpath))
        (self.folder / "proxy.usd").touch()
        with self.assertRaisesRegex(ValueError, r"GLB or MagicaVoxel \.vox"):
            contract.check_inputs({"kind": "voxstack", "input": "proxy.usd"}, {}, self.folder.joinpath)
        with self.assertRaisesRegex(ValueError, "directory of PNG frames"):
            contract.check_inputs({"kind": "videodepth", "input": "proxy.usd"}, {}, self.folder.joinpath)
        small = self.folder / "small.png"
        small.write_bytes(png_header(4, 4))
        self.assertEqual(contract._image_size(small, {"kind": "autotile"}, "input", False), (4, 4))
        with self.assertRaisesRegex(ValueError, "signatures need at least 5x5"):
            contract._image_size(small, {"kind": "autotile", "signatures": {}}, "input", False)
        Image.new("L", (5, 5), 0).save(small)
        for job in ({"kind": "autotile"}, {"kind": "normalmap", "signatures": {}}):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, "empty mask"):
                contract._image_size(small, job, "mask", True)
        slots = {}
        for job, name, types in (
            ({"kind": "animqa", "contact_masks": "$masks"}, "masks", ["directory", "image"]),
            ({"kind": "dirsprite", "hdri": "$env"}, "env", ["hdr"]),
            ({"kind": "shadowproxy", "diorama": "$scene"}, "scene", ["glb"]),
            ({"kind": "audioqa", "input": "$track"}, "track", ["aac", "audio", "flac", "mp3", "ogg", "opus"]),
        ):
            with self.subTest(job=job):
                contract.check_inputs(job, {}, self.folder.joinpath, slots)
                self.assertEqual(slots[name], types)

    def test_media_declaration_without_optional_companions(self):
        for job, key, kind in (
            ({"kind": "atlaspack", "preview": False}, "atlas.json", "atlas"),
            ({"kind": "audioloop"}, "", "audio"),
            ({"kind": "edit", "canvas": {"box": [0, 0, 2, 2]}}, "edited.png", "image"),
            ({"kind": "image", "views": [{"name": "left"}]}, "left.png", "image"),
        ):
            with self.subTest(job=job):
                self.assertEqual(contract.outputs(job, {})[key], kind)
        canvas = contract.outputs({"kind": "edit", "canvas": {"box": [0, 0, 2, 2]}}, {})
        self.assertNotIn("changes.png", canvas)
        optical = contract.declaration({"kind": "image", "batch_size": 2, "optical_sizes": [16]}, {})
        self.assertEqual(optical["outputs"]["batch/0002/optical/16-icon.png"], "image")

    def test_repairs_and_sheet_settings_delegate_only_to_their_own_validators(self):
        recolor = [{"name": "trim", "mask": "$mask", "color": "#123456"}]
        self.check_step("repair", mode="img2img", input="$source", recolor=recolor)
        self.check_step("multiview", base="$views", recolor=recolor)
        for job in (
            {"kind": "inpaint", "engine": "sdxl"},
            {"kind": "image", "engine": "klein", "pose": "stand_apy", "yaw": 360},
            {"kind": "repair", "mode": "img2img", "input_tint": "#aabB00"},
            {"kind": "audio", "engine": "acestep", "prompt": "Chords"},
            {"kind": "audio", "engine": "moss", "prompt": "Tap"},
            {"kind": "pose", "regions": [{"mask": "$mask", "control": "$guide"}]},
        ):
            with self.subTest(job=job):
                contract.settings(job)
        for job, error in (
            ({"kind": "repair", "mode": "img2img", "recolor": []}, "recolor needs a nonempty"),
            ({"kind": "inpaint", "prefill": "reflect", "denoise": 1}, "incompatible with repair mode"),
            ({"kind": "image", "palette": "blue"}, "palette must be a list"),
            ({"kind": "pose", "base": "$views"}, "base requires views"),
            ({"kind": "edit", "pose": "stand_apy", "yaw": 361}, "yaw must be in -360..360"),
        ):
            with self.subTest(job=job), self.assertRaisesRegex(ValueError, error):
                contract.settings(job)


class ContractRoutingTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.local = self.root.joinpath
        for name, size in [("main.png", (8, 8)), ("wide.png", (9, 8)), ("four.png", (4, 4))]:
            Image.new("RGB", size, (11, 22, 33)).save(self.root / name)

    def test_describe_includes_animation_fields_and_public_defaults(self):
        info = contract.describe()
        self.assertIn("parts", info["animate"]["fields"])
        self.assertIn("count", info["animate"]["fields"])
        self.assertIn("interpolate", contract.FIELDS)
        self.assertEqual(info["multiview"]["defaults"]["model"], "sdxl")
        self.assertEqual(info["vid2sheet"]["applies_to"]["tolerance"], ["key"])
        self.assertEqual(info["edit"]["defaults"]["batch_size"], 1)
        self.assertEqual(info["edit"]["prompt_recipe"]["style"],
                         f"{edit_recipe.DEFAULT_STYLE} (default), then {' or '.join(edit_recipe.STYLES[1:])}")
        self.assertEqual(info["repair"]["recolor"][0]["color or palette"], "#rrggbb or list")
        for name, expected in looklock.DESCRIPTION.items():
            self.assertEqual(info["looklock"][name], expected)

    def test_path_locations_choose_layer_image_fields_and_keep_text_unresolved(self):
        layer = {"kind": "layers", "layers": ["first.png", {"input": "second.png", "mask": "m.png"},
                                           {"image": "third.png", "protect": "p.png"}]}
        self.assertEqual([(owner[field], field) for owner, field in contract.paths(layer)],
                         [("first.png", 0), ("second.png", "input"), ("m.png", "mask"),
                          ("third.png", "image"), ("p.png", "protect")])
        animation = {"kind": "animate", "parts": [{"name": "coat", "input": "coat.png"}]}
        self.assertEqual([(owner[field], field) for owner, field in contract.paths(animation)], [("coat.png", "input")])
        for spec, expected in [
            ({"kind": "meshprep", "input": "a.glb", "low": "b.glb", "decal": "c.png"}, ["b.glb", "c.png", "a.glb"]),
            ({"kind": "animqa", "input": "atlas.png", "contact_masks": "masks"}, ["atlas.png", "masks"]),
        ]:
            self.assertEqual([owner[field] for owner, field in contract.paths(spec)], expected)

    def test_output_media_match_the_step_kind_and_delivery_contract(self):
        self.assertEqual(contract.frame_limit({"kind": "cutoutrig", "count": 11, "facings": [0, 90, 180]}), 33)
        self.assertIs(contract.generates_skeleton({"kind": "edit", "pose": "a", "base": "previous"}), False)
        self.assertIs(contract.generates_skeleton({"kind": "image", "engine": "sdxl", "pose": "a"}), False)
        self.assertIs(contract.generates_skeleton({"kind": "image", "engine": "klein"}), False)
        self.assertIs(contract.generates_skeleton({"kind": "image", "engine": "klein", "keypoints": "a"}), True)
        self.assertEqual(contract.outputs({"kind": "atlas", "frames": ["a"], "image_formats": ["avif"], "preview": False}, {})["atlas.avif"], "image")
        self.assertEqual(contract.outputs({"kind": "layers", "input": "one.ora", "indexed": {}}, {})["cels/timeline.json"], "metadata")
        self.assertEqual(contract.outputs({"kind": "audioloop", "stems": ["one.wav"]}, {})["audio.json"], "metadata")
        self.assertEqual(contract.outputs({"kind": "audioqa"}, {}), {"": "audioqa", "audioqa.json": "audioqa"})
        self.assertEqual(contract.outputs({"kind": "shadowproxy", "lit_card": True}, {})[""], "glb")
        self.assertEqual(contract.outputs({"kind": "shadowproxy", "lit_card": True}, {})["proxy.glb"], "glb")
        self.assertNotIn("mask.png", contract.outputs({"kind": "img2img"}, {}))
        self.assertIn("mask.png", contract.outputs({"kind": "inpaint"}, {}))
        self.assertEqual(contract.batch_leaf({"kind": "mesh"}), "pass-01.glb")
        self.assertEqual(list(contract.batch_dirs(self.root, 3)), [self.root, self.root / "batch/0002", self.root / "batch/0003"])

    def test_named_base_views_from_virtual_and_local_sources_use_image_companions_only(self):
        used = {"turn": {"outputs": {"front.png": "image", "rear.png": "image", "thumb.jpg": "image", "sheet.png": "image",
                                    "nested/right.png": "image", "left.png": "metadata", "control.png": "image"}}}
        step = {"kind": "image", "base": "@turn", "views": [{"name": "extra"}]}
        self.assertEqual(contract.outputs(step, used), {
            "": "views", "views.json": "views", "sheet.png": "image", "front.png": "image", "rear.png": "image", "extra.png": "image",
        })
        with patch.object(design_views, "load_base_record", return_value=(None, {"views": [{"name": "side"}]})) as load:
            outputs = contract.outputs(step | {"base": "style.json"}, {}, self.local)
        load.assert_called_once_with(self.root / "style.json")
        self.assertEqual(outputs["side.png"], "image")

    def test_slot_types_express_renderer_specific_media_roles(self):
        for kind, field, expected in [
            ("impostor", "input", ["glb"]), ("voxstack", "input", ["glb", "vox"]), ("atlas", "input", ["directory", "sequence"]),
            ("image", "look", ["look"]), ("retarget", "motion", ["bvh", "fbx", "glb"]),
        ]:
            with self.subTest(kind=kind, field=field):
                slots = {}
                contract.check_inputs({"kind": kind, field: "$Asset"}, {}, self.local, slots)
                self.assertEqual(slots, {"Asset": expected})
        used = {"mesh": {"outputs": {"result.glb": "glb"}, "kind": "meshprep"}}
        with self.assertRaisesRegex(ValueError, "meshprep is static. Supply an animated GLB"):
            contract.check_inputs({"kind": "dirsprite", "input": "@mesh/result.glb", "clips": ["walk"]}, used, self.local)

    def test_glb_action_selection_and_related_input_checks_use_the_requested_media_role(self):
        document = {"asset": {"version": "2.0"}, "animations": [{"name": "Capture"}]}
        path = self.root / "body.glb"
        path.touch()
        with (
            patch.object(glbcheck, "_parse_glb_container", return_value=(document, None, None)),
            patch.object(contract.dirsprite, "select_clips") as clips,
        ):
            step = {"kind": "dirsprite", "clips": ["Capture"]}
            contract._check_bake(path, True, False, step)
            clips.assert_called_once_with(step, document)
            clips.reset_mock()
            contract._check_bake(path, True, False, {"kind": "dirsprite", "poses": ["sample"]})
            clips.assert_not_called()
            contract._check_bake(path, True, False, {"kind": "retarget"})
            clips.assert_not_called()
        for extension, step, expected in [
            ("glb", {"kind": "retarget", "motion": "body.glb"}, (path, True, False)),
            ("vrm", {"kind": "rig", "input": "body.vrm"}, (path.with_suffix(".vrm"), False, False)),
        ]:
            path.with_suffix("." + extension).touch()
            with patch.object(contract, "_check_bake") as check:
                contract.check_inputs(step, {}, self.local)
            check.assert_called_once_with(*expected)

    def test_local_raster_sequence_video_and_declared_sidecars_reach_the_right_parser(self):
        vp = self.root / "clip.mp4"
        vp.touch()
        self.assertIsNone(contract.check_inputs({"kind": "vid2sheet", "input": vp.name}, {}, self.local))
        (self.root / "fake.mov").touch()
        with self.assertRaisesRegex(ValueError, "needs MP4, WebM"):
            contract.check_inputs({"kind": "vid2sheet", "input": "fake.mov"}, {}, self.local)
        ap = self.root / "cover.avif"
        ap.write_bytes(b"\0\0\0\x10ftypavif")
        self.assertIsNone(contract.check_inputs({"kind": "pixelize", "input": ap.name}, {}, self.local))
        with self.assertRaisesRegex(ValueError, "use registered PNGs for parallax"):
            contract.check_inputs({"kind": "parallax", "layers": [ap.name]}, {}, self.local)
        with self.assertRaisesRegex(ValueError, "signatures need at least 5x5"):
            contract.check_inputs({"kind": "autotile", "input": "four.png", "signatures": []}, {}, self.local)
        self.assertIsNone(contract.check_inputs({"kind": "autotile", "input": "four.png", "signatures": [], "tile_size": 4}, {}, self.local))
        json_path = self.root / "sheet.json"
        json_path.write_text("{}")
        self.assertIsNone(contract.check_inputs({"kind": "flipbook", "input": json_path.name}, {}, self.local))
        with patch("dircheck.check_path") as check:
            contract.check_inputs({"kind": "dircheck", "input": json_path.name}, {}, self.local)
        check.assert_called_once_with(json_path, inspect_media=False, image_header=contract._image_header)
        with self.assertRaisesRegex(ValueError, "needs a raster image"):
            contract.check_inputs({"kind": "pixelize", "input": json_path.name}, {}, self.local)
        with self.assertRaisesRegex(ValueError, "Compare with one of"):
            contract.check_inputs({"kind": "glbcheck", "compare": "main.png"}, {}, self.local)
        with patch.dict(contract.registry.PLUGINS, {"custom": {"inputs": {"input": {"types": ["asset25d"]}}}}):
            with patch("asset25d.validate") as asset:
                contract.check_inputs({"kind": "custom", "input": json_path.name}, {}, self.local)
            asset.assert_called_once_with({}, self.root)

    def test_equal_dimensions_are_enforced_for_registered_image_layers_and_maps(self):
        for step, message in [
            ({"kind": "upscale", "input": "main.png", "protect": "wide.png"}, "source image dimensions must match"),
            ({"kind": "diorama", "input": "main.png", "masks": ["wide.png"]}, "Expected registered images of equal dimensions"),
        ]:
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, message):
                contract.check_inputs(step, {}, self.local)
        with self.assertRaisesRegex(ValueError, "use width divisible by 16 and >=64"):
            contract.step({"id": "frame", "kind": "image", "prompt": "fixture", "width": 17}, {}, self.local)

    def test_conditional_settings_apply_precise_field_limits_and_compatible_tag_shapes(self):
        for step, message in [
            ({"kind": "image", "prompt": "fixture", "style": False}, "style must be text"),
            ({"kind": "pose", "regions": [{"mask": "a.png", "control": "b.png"}], "denoise": .1}, "require reference"),
            ({"kind": "pose", "regions": [{"mask": "a.png", "control": "b.png"}], "strength": .25},
             "place regional guide options inside each region"),
            ({"kind": "atlas", "fps": 1001}, "fps cannot exceed 1000"),
            ({"kind": "atlas", "pivot": [-.1, 1]}, "pivot must be a normalized pair"),
            ({"kind": "atlas", "pivot": [0, 1.01]}, "pivot must be a normalized pair"),
            ({"kind": "particles", "preset": "unlisted"}, "choose preset from"),
            ({"kind": "particles", "palette": "#ffffff"}, "use three #rrggbb colors"),
            ({"kind": "particles", "palette": ["#112233", "#223344"]}, "use three #rrggbb colors"),
            ({"kind": "particles", "palette": ("#112233", "#223344", "#334455")}, "use three #rrggbb colors"),
            ({"kind": "tile", "size": [3, 4, 5], "field": {}}, "Use size"),
            ({"kind": "tile", "size": [512, 512], "input": "main.png"}, "resize a tiled picture, use upscale or transform"),
            ({"kind": "meshprep", "low": "lo.glb", "bake_maps": "ids"}, "bake_maps supports"),
            ({"kind": "meshprep", "low": "lo.glb", "bake_maps": ["curvature", "curvature"]}, "bake_maps supports"),
            ({"kind": "meshprep", "low": "lo.glb", "max_fallback_fraction": 1.01}, "must be a fraction from 0 to 1"),
            ({"kind": "audio", "engine": "unlisted"}, "choose engine from"),
        ]:
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, message):
                contract.settings(step)
        self.assertIsNone(contract.settings({"kind": "atlas", "pivot": [0, 1], "fps": 1000}))
        self.assertIsNone(contract.settings({"kind": "music", "engine": "stable_audio", "prompt": "soft percussion"}))
        with patch.object(surface_fields, "validate_field") as validate:
            contract.settings({"kind": "tile", "input": "main.png", "field": {"tile": True}})
        validate.assert_called_once_with({"tile": True}, True)

    def test_sfx_guide_and_stable_audio_steps(self):
        import main
        import sound
        import steer

        guide = (Path(__file__).resolve().parents[2] / steer.guide("sfx")).read_text(encoding="utf-8")
        self.assertIn("falling drops", guide)
        self.assertIn("wooden roof", guide)
        self.assertIn('"steps": 16', guide)

        default_graph, _, _ = sound.audio_graph({"kind": "sfx", "prompt": "Night crickets chirping"})
        self.assertEqual(default_graph["6"]["inputs"]["steps"], 8)

        step = main.validate({"goal": "foley", "prompt": "Night crickets chirping", "steps": 16})["steps"][0]
        self.assertEqual(step["steps"], 16)
        crickets_graph, _, _ = sound.audio_graph(step)
        self.assertEqual(crickets_graph["6"]["inputs"]["steps"], 16)

        with self.assertRaisesRegex(ValueError, "steps on audio applies to stable_audio and moss"):
            contract.settings({"kind": "audio", "mode": "music", "prompt": "Folk trio", "steps": 16})


if __name__ == "__main__":
    unittest.main()
