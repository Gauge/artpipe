from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
import json
import tempfile
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import PngInfo
import registry
from picture_choice import KLEIN
import step_cache
from capabilities.portraitset import run as portrait
from capabilities.portraitset.run import run, measure


class PortraitTests(unittest.TestCase):
    def test_locked_style_checks_record_integrity_and_portrait_pins(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "portrait.png"
            Image.new("RGB", (8, 8), "#236789").save(source)
            path = root / "look.json"
            row = {"path": "fixture.safetensors", "sha256": "pinned"}
            record = {"schema": "artpipe.look.v1", "model": "klein", "loras": [],
                      "references": ["portrait"], "seed_policy": "fixed", "seed": 7,
                      "sha256": {row["path"]: row["sha256"], "portrait": step_cache.sha(source)},
                      "style": "soft lighting", "palette": ["#21aabb", "#001122"]}

            def write(changes=(), *, digest=None):
                content = {**record, **dict(changes)}
                path.write_text(json.dumps({**content, "look_hash": digest or step_cache.digest(content)}),
                                encoding="utf-8")

            step = {"model": "klein", "seed": 7}
            with (patch.object(portrait.model_profiles, "metadata", return_value={}),
                  patch.object(portrait.model_profiles, "weight_rows", return_value=[row]),
                  patch.object(portrait.model_registry, "load_locks", return_value=[])):
                write()
                self.assertEqual(portrait.locked_style(step, source, path), "soft lighting Palette: #21aabb, #001122")
                write({"palette": [], "seed_policy": "variable", "seed": 8})
                self.assertEqual(portrait.locked_style(step, source, path), "soft lighting")
                for change, expected in (
                    ({"schema": "other"}, "^Expected a looklock v1 record$"),
                    ({"model": "different"}, "^Use the same model, one portrait reference and no adapters$"),
                    ({"references": []}, "^Use the same model, one portrait reference and no adapters$"),
                    ({"loras": ["fixture"]}, "^Use the same model, one portrait reference and no adapters$"),
                    ({"seed": 8}, "^Use the fixed look seed$"),
                    ({"sha256": {}}, "^Look model or portrait digest changed$"),
                ):
                    write(change)
                    with self.subTest(change=change), self.assertRaisesRegex(ValueError, expected):
                        portrait.locked_style(step, source, path)
                write(digest="wrong")
                with self.assertRaisesRegex(ValueError, "^Look hash drift$"):
                    portrait.locked_style(step, source, path)

    def test_regions_and_drift_measure_exact_pixels(self):
        mask = portrait.region({"face_box": [0, 1, 4, 3]}, "face", (4, 4), Path)
        self.assertEqual(mask.getbbox(), (0, 1, 4, 4))
        with self.assertRaisesRegex(ValueError, "^face_box extends past the portrait$"):
            portrait.region({"face_box": [0, 1, 4, 4]}, "face", (4, 4), Path)
        with self.assertRaisesRegex(ValueError, "^face_box extends past the portrait$"):
            portrait.region({"face_box": [0, 1, 5, 4]}, "face", (4, 6), Path)
        with patch.object(portrait.visual, "_edit_mask", return_value=mask) as load:
            self.assertIs(portrait.region({"face": "mask.png"}, "face", (4, 4), Path), mask)
            load.assert_called_once_with(Path("mask.png"), (4, 4))
        source = Image.new("RGB", (4, 4), (0, 0, 0))
        changed = source.copy()
        changed.paste((30, 0, 0), (0, 1, 4, 4))
        self.assertEqual(portrait.drift(source, changed, mask), {"changed": True, "mae": 10.0})

    def test_reuses_expression_and_blink_with_exact_report_and_consistency(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            source_path = dest / "portrait.png"
            original = Image.new("RGBA", (16, 16), (220, 200, 180, 255))
            original.save(source_path)
            raw_path = dest / "raw.png"
            Image.new("RGB", (16, 16), (40, 80, 120)).save(raw_path)
            step = registry.normalize({"kind": "portraitset", "input": str(source_path), "seed": 7,
                                       "face_box": [2, 2, 10, 8], "eyes_box": [4, 4, 4, 2],
                                       "expressions": [{"name": "smile", "prompt": "Smile", "seed": 11}],
                                       "blink": "Blink", "look": "$look", "sheet": True,
                                       "consistency": True, "min_similarity": .8})
            scores = {"smile": {"face_similarity": .9, "palette_match": .75, "drifted": True},
                      "blink": {"face_similarity": .97, "palette_match": .8, "drifted": False}}

            def preview(job, scratch, resolve, render):
                self.assertTrue(scratch.is_dir())
                return raw_path

            with (patch.object(portrait.visual, "visual", side_effect=preview) as render,
                  patch.object(portrait, "locked_style", return_value="stored style") as style,
                  patch.object(portrait.design_views, "evaluate_consistency", return_value={"views": scores}) as check):
                first = dest / "first"
                first.mkdir()
                output = run(step, first, Path, None)
                self.assertEqual(style.call_args.args, (step, source_path, Path("$look")))
                self.assertEqual([call.args[0]["seed"] for call in render.call_args_list], [11, 7])
                self.assertEqual([call.args[0]["style"] for call in render.call_args_list], ["stored style"] * 2)
                self.assertEqual(check.call_args.kwargs["face_box"], [2, 2, 10, 8])
                self.assertEqual(check.call_args.kwargs["thresholds"], {"min_face_similarity": .8})
                self.assertEqual([(row["normalized"], row["yaw"]) for row in check.call_args.args[0]], [(True, 0.0)] * 2)
                data = json.loads(output.read_text())
                self.assertTrue(output.read_bytes().endswith(b"\n"))
                self.assertEqual((data["base"], data["seed"], data["sheet"], data["size"]),
                                 ("base.png", 7, "sheet.png", [16, 16]))
                for row in data["edits"]:
                    self.assertEqual({key: row[key] for key in scores[row["name"]]}, scores[row["name"]])
                    self.assertEqual(row["sha256"], step_cache.sha(first / row["image"]))
                self.assertEqual([(r["image"], r["inherited"], r.get("layer")) for r in data["edits"]],
                                 [("smile.png", False, None), ("closed.png", False, "blink.png")])

                data["edits"][0].pop("raw_outside")
                data["edits"].append({})
                output.write_text(json.dumps(data), encoding="utf-8")
                metadata = PngInfo()
                metadata.add_text("comment", "approved fixture")
                original.save(first / "base.png", pnginfo=metadata)
                with Image.open(first / "smile.png") as image:
                    opaque = image.convert("RGB")
                opaque.save(first / "smile.png")
                second = dest / "second"
                second.mkdir()
                render.reset_mock()
                inherited = run({**step, "base": str(output)}, second, Path, None)
                render.assert_not_called()
                self.assertEqual((second / "base.png").read_bytes(), (first / "base.png").read_bytes())
                self.assertEqual((second / "blink.png").read_bytes(), (first / "blink.png").read_bytes())
                self.assertEqual((second / "sheet.png").read_bytes(), (first / "sheet.png").read_bytes())
                copied = json.loads(inherited.read_text())["edits"]
                self.assertEqual([(r["inherited"], r["sha256"]) for r in copied],
                                 [(True, step_cache.sha(first / "smile.png")), (True, step_cache.sha(first / "closed.png"))])
                self.assertEqual([row.get("layer") for row in copied], [None, "blink.png"])
                self.assertEqual(copied[0]["raw_outside"], {"changed": False, "mae": 0.0})

                with Image.open(first / "smile.png") as image:
                    damaged = image.copy()
                damaged.putpixel((0, 0), (0, 0, 0, 255))
                damaged.save(first / "smile.png")
                damaged.save(first / "base.png")
                (first / "blink.png").unlink()
                third = dest / "third"
                third.mkdir()
                updated = run({**step, "base": str(output)}, third, Path, None)
                render.assert_called_once()
                self.assertEqual(render.call_args.args[0]["prompt"], "Blink")
                self.assertIs(json.loads(updated.read_text())["edits"][0]["protected"], False)
                with Image.open(third / "base.png") as base:
                    self.assertEqual(base.tobytes(), original.tobytes())

    def test_invalid_base_and_face_masks_stop_before_rendering(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            source = dest / "portrait.png"
            Image.new("RGBA", (8, 8), (180, 160, 140, 0)).save(source)
            base = dest / "set.json"
            step = {"input": str(source), "face_box": [1, 1, 6, 6], "seed": 1, "expressions": ["Smile"]}
            for options, diagnostic in (
                ({"face_box": [0, 0, 8, 8]}, "^Face must leave protected pixels for drift measurement$"),
                ({"eyes_box": [0, 0, 4, 4], "blink": "Blink"}, "^Eyes must fit within face coverage: 44% "),
                ({"eyes_box": [2, 2, 4, 4], "blink": "Blink"}, "^Blink needs opaque eye pixels$"),
            ):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, diagnostic):
                    run({**step, **options}, dest, Path, None)
            for doc, diagnostic in (
                ([], "^base must be a portraitset set[.]json file$"),
                ({"edits": [], "size": [6, 8]}, "^base portrait dimensions differ from input$"),
            ):
                base.write_text(json.dumps(doc))
                with self.subTest(doc=doc), self.assertRaisesRegex(ValueError, diagnostic):
                    run({**step, "base": str(base)}, dest, Path, None)

    def test_locked_portrait_is_a_plugin_input(self):
        import main
        source = {"id": "source", "kind": "portrait", "prompt": "A portrait", **KLEIN}
        record = {"id": "record", "kind": "looklock", "name": "Subject",
                  "model": "klein", "references": ["@source"]}
        for prompt in ("Smile", "Frown", "Blink"):
            with self.subTest(expression=prompt):
                edit = {"kind": "portraitset", "id": "set", "input": "@source",
                        "look": "@record", "face_box": [1, 1, 16, 16], "expressions": [prompt]}
                job = main.plan({"steps": [source, record, edit]})
                step = job["steps"][-1]
                self.assertEqual(step["look"], "@record")
                graph = main.comfy_graphs.build(step)
                self.assertIn("ReferenceLatent", {n["class_type"] for n in graph.values()})

    def test_masks_and_blink(self):
        for mode, size in [("RGB", (64, 64)), ("RGBA", (67, 73)), ("L", (96, 80))]:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder)
                original = Image.new(mode, size, "white")
                if mode == "RGBA":
                    original.putpixel((0, 0), (100, 20, 10, 30))
                original.save(dest / "approved.png")
                step = registry.normalize(dict(kind="portraitset", input="approved.png", seed=17,
                                               face_box=[10, 10, 40, 40], eyes_box=[12, 18, 36, 10],
                                               expressions=["smile", "frown"], blink="close eyes"))
                registry.validate(step)
                def render(graph):
                    path = dest / "raw.png"
                    Image.new("RGB", (64, 64), "blue").save(path)
                    return path
                result = run(step, dest, lambda p: dest / p, render)
                rows = json.loads(result.read_text())["edits"]
                self.assertEqual(len(rows), 3)
                self.assertTrue(all(r["raw_outside"]["changed"] for r in rows))
                self.assertTrue(measure(step, result)["protected"])
                self.assertGreater(measure(step, result)["outside_mae"], 0)
                with Image.open(dest / "blink.png") as layer, Image.open(dest / "closed.png") as closed:
                    composite = Image.alpha_composite(original.convert("RGBA"), layer)
                    self.assertEqual(composite.tobytes(), closed.tobytes())
                    self.assertEqual(layer.getbbox(), (12, 18, 48, 28))
                with self.assertRaises(ValueError):
                    run({**step, "eyes_box": [5, 6, 12, 3]}, dest, lambda p: dest / p, render)
                small = {k: v for k, v in step.items() if k != "eyes_box"}
                for left, fits in ((9, True), (2, False)):      # one lash column past the face, then a third of the eyes
                    eyes = Image.new("L", size)
                    eyes.paste(255, (left, 18, 40, 28))
                    eyes.save(dest / "eyes.png")
                    if fits:
                        run({**small, "eyes": "eyes.png"}, dest, lambda p: dest / p, render)
                        with Image.open(dest / "blink.png") as layer:
                            self.assertGreaterEqual(layer.getbbox()[0], 10)
                    else:
                        with self.assertRaisesRegex(ValueError, "Eyes must fit"):
                            run({**small, "eyes": "eyes.png"}, dest, lambda p: dest / p, render)


class PortraitPlanTests(unittest.TestCase):
    def test_an_eye_mask_grows_to_the_lids_and_a_drawn_area_stays(self):
        from capabilities.portraitset.run import lids
        iris = Image.new("L", (200, 120))
        for x in (60, 124):
            iris.paste(255, (x, 50, x + 14, 60))
        wide = lids(iris)
        for x in (67, 131):                                 # both corners and both lids of each eye
            self.assertTrue(all(wide.getpixel(p) == 255 for p in ((x - 16, 55), (x + 16, 55), (x, 45), (x, 65))))
        self.assertEqual(wide.getpixel((99, 55)), 0)        # the nose between them
        self.assertEqual(wide.getpixel((67, 25)), 0)        # the brow
        self.assertTrue({v for _, v in wide.getcolors()} - {0, 255})     # a soft edge
        both = Image.new("L", (200, 120))
        both.paste(255, (50, 45, 150, 65))
        self.assertEqual(lids(both).tobytes(), both.tobytes())

    def test_expression_labels_prompts_and_seed_boundaries(self):
        from capabilities.portraitset.plan import parse_expressions

        longest = "a" + "b" * 31
        self.assertEqual(parse_expressions([
            " Smile ", {"name": "frown_2-a", "prompt": "Frown", "seed": 0},
            {"name": longest, "prompt": "Relax"}, {"name": "last", "prompt": "Wink", "seed": 2**63 - 1},
        ]), [
            {"name": "expression-00", "file": "expression-00.png", "prompt": " Smile ", "seed": 42},
            {"name": "frown_2-a", "file": "frown_2-a.png", "prompt": "Frown", "seed": 0},
            {"name": longest, "file": longest + ".png", "prompt": "Relax", "seed": 42},
            {"name": "last", "file": "last.png", "prompt": "Wink", "seed": 2**63 - 1},
        ])
        self.assertEqual(parse_expressions(["Smile"], default_seed=17)[0]["seed"], 17)

    def test_expression_validation_preserves_error_contracts(self):
        from capabilities.portraitset.plan import parse_expressions

        for entries, error in (
            ([], "nonempty list"),
            ("Smile", "nonempty list"),
            (["  "], "nonempty prompt strings"),
            ([None], "each expression must be a prompt string"),
            ([{"name": "smile", "prompt": "Smile", "extra": 1}], "unsupported expression fields"),
            ([{"name": "smile", "prompt": ""}], "needs a nonempty prompt"),
            ([{"name": "smile", "prompt": None}], "needs a nonempty prompt"),
            (["Smile", {"name": "expression-00", "prompt": "Frown"}], "duplicate expression output expression-00.png"),
        ):
            with self.subTest(entries=entries), self.assertRaisesRegex(ValueError, error):
                parse_expressions(entries)
        for name in ("base", "sheet", "blink", "closed", "set", "A", "a" * 33, "x y", 1, None):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "invalid or reserved expression name"):
                parse_expressions([{"name": name, "prompt": "Smile"}])
        for seed in (-1, 2**63, True, 0.0):
            with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "nonnegative 63-bit integer"):
                parse_expressions([{"name": "smile", "prompt": "Smile", "seed": seed}])

    def test_preflight_uses_first_expression_and_removes_portrait_only_inputs(self):
        from unittest.mock import patch
        from capabilities.portraitset.plan import preflight

        step = {"kind": "portraitset", "engine": "unused", "input": "base.png", "id": "expression-set",
                "seed": 15, "expressions": ["Smile", "Frown"], "blink": "Close eyes", "face": "face.png",
                "eyes": "eyes.png", "face_box": [0, 0, 20, 20], "eyes_box": [0, 0, 10, 10],
                "sheet": True, "consistency": True, "min_similarity": 0.5, "max_outside_mae": 0.01,
                "base": "unused.png"}
        graph = {"node": {"class_type": "Fixture"}}
        with patch("visual.visual", side_effect=lambda job, dest, paths, finish: finish(graph)) as visual:
            self.assertEqual(preflight(step), graph)
        job, dest, paths, _ = visual.call_args.args
        self.assertEqual(job, {"kind": "edit", "engine": "klein", "id": "expression-set", "input": "base.png",
                               "seed": 15, "prompt": "Smile"})
        self.assertIsNone(dest)
        self.assertIs(paths, Path)

    def test_validate_pairing_box_coordinates_and_similarity_dependency(self):
        from capabilities.portraitset.plan import validate

        base = {"expressions": ["Smile"], "face_box": [0, 0, 1, 1]}
        self.assertIsNone(validate(base))
        self.assertIsNone(validate(dict(base, blink="Close eyes", eyes_box=[0, 0, 1, 2],
                                        min_similarity=0, consistency=True)))
        self.assertIsNone(validate({"expressions": ["Smile"], "face": "face.png"}))
        self.assertIsNone(validate({"expressions": ["Smile"], "blink": "Close eyes"}))
        for overrides, error in (
            ({"expressions": []}, "nonempty list"),
            ({"face": "face.png"}, "either face or face_box"),
            ({"eyes_box": [0, 0, 1, 1]}, "belong to a blink"),
            ({"blink": "Close", "eyes": "e.png", "eyes_box": [0, 0, 1, 1]}, "either eyes or eyes_box"),
            ({"face_box": [0, 0, 1]}, "needs"),
            ({"face_box": [0, -1, 1, 1]}, "needs"),
            ({"face_box": [0, True, 1, 1]}, "needs"),
            ({"face_box": [0, 0, 0, 1]}, "needs"),
            ({"min_similarity": 0}, "min_similarity requires consistency=true"),
        ):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, error):
                validate(dict(base, **overrides))

    def test_output_names_and_dependency_packages_track_options(self):
        from capabilities.portraitset.plan import needs, outputs

        step = {"expressions": ["Smile", {"name": "frown", "prompt": "Frown"}], "face": "f.png", "eyes": "e.png"}
        for options, packages, leaves in (
            ({}, ["PIL"], []),
            ({"blink": "Close eyes"}, ["PIL", "numpy", "scipy"], ["blink.png", "closed.png"]),
            ({"sheet": True}, ["PIL", "numpy", "cv2"], ["sheet.png"]),
            ({"consistency": True}, ["PIL", "numpy", "cv2", "torch", "safetensors"], []),
            ({"blink": "Close", "sheet": True, "consistency": True},
             ["PIL", "numpy", "cv2", "scipy", "torch", "safetensors"], ["blink.png", "closed.png", "sheet.png"]),
        ):
            with self.subTest(options=options):
                self.assertEqual(needs(dict(step, **options)), {"packages": packages})
                self.assertEqual(list(outputs(dict(step, **options)).items()),
                                 [(leaf, {"type": "image", "deliver": True})
                                  for leaf in ["expression-00.png", "frown.png", *leaves]])

    def test_the_face_finder_is_needed_only_when_a_region_is_left_open(self):
        from capabilities.portraitset.plan import needs, weights

        locks = [{"group": "face-points", "path": "a"}, {"group": "klein", "path": "b"}]
        for step, wanted in (({}, True), ({"face": "f"}, False), ({"face": "f", "blink": "Close"}, True),
                             ({"face_box": [0, 0, 9, 9], "blink": "Close", "eyes_box": [1, 1, 2, 2]}, False)):
            with self.subTest(step=step):
                self.assertEqual("onnxruntime" in needs(step)["packages"], wanted)
                self.assertEqual(weights(step, locks), locks[:1] if wanted else [])

    def test_found_regions_hold_the_face_and_keep_the_eyes_inside_it(self):
        face = {"kind": "person", "found_by": "points", "outline": [[40, 30], [100, 30], [100, 110], [40, 110]],
                "eyes": [[55, 60], [85, 60]], "eyes_apart": 30}
        found = portrait.find_regions("p.png", (128, 112), find=lambda path: {"faces": [face]})
        self.assertEqual(found, {"face_box": [36, 24, 68, 88], "eyes_box": [42, 50, 56, 19], "found_by": "points", "face": "person"})
        with self.assertRaisesRegex(ValueError, "Give face_box.*not installed"):
            portrait.find_regions("p.png", (128, 112), find=lambda path: {"faces": [], "missing": {"points": "not installed"}})

    def test_named_expression_rejects_an_out_of_range_inherited_seed(self):
        from capabilities.portraitset.plan import preflight, outputs, validate

        step = {"expressions": [{"name": "smile", "prompt": "Smile"}], "face_box": [0, 0, 1, 1], "seed": 2**63}
        for planner in (preflight, outputs, validate):
            with self.subTest(planner=planner.__name__), self.assertRaisesRegex(ValueError, "63-bit integer"):
                planner(step)
