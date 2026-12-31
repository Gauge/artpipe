"""Tiny offline fixtures for masked guidance, change layers and fractional tracks."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import capacity
import comfy_graphs
import comfy_memory
import contract
import main
import model_profiles as profiles
import pixel_edits
import registry
import runs
import soft_matte
import steer
import vid2sheet
import visual


class Regions(unittest.TestCase):
    def test_two_sdxl_guides_and_subject_roles(self):
        guides = [dict(mask="$left", control="$distance", control_type="depth", strength=.71,
                       reference="$subject", reference_fit="pad", weight=.82),
                  dict(mask="$right", control="$edges", control_type="canny",
                       reference="$style", role="appearance", weight=.27)]
        for kind in ("pose", "illustration", "character"):
            with self.subTest(kind=kind), patch.object(profiles, "_file", side_effect=lambda slot, name, family=None:
                                                       f"comfyui/models/{profiles.FOLDERS[slot]}/{name}"):
                job = dict(kind=kind, id="case", prompt="Two figures", regions=guides)
                if kind == "character":
                    job["engine"] = "sdxl"  # Illustration relies on the regional default.
                slots = {}
                step = main.validate({"steps": [job]}, slots=slots)["steps"][0]
                self.assertEqual(set(slots), {"left", "right", "distance", "edges", "subject", "style"})
                graph = comfy_graphs.build(step)

                def nodes(op):
                    return [v["inputs"] for v in graph.values() if v["class_type"] == op]

                refs = nodes("IPAdapter")
                self.assertEqual([r["weight"] for r in refs], [.82, .27])
                self.assertEqual([r["weight_type"] for r in refs], ["standard", "style transfer"])
                self.assertNotEqual(refs[0]["attn_mask"], refs[1]["attn_mask"])
                self.assertEqual([n["type"] for n in nodes("SetUnionControlNetType")],
                                 ["depth", "canny/lineart/anime_lineart/mlsd"])
                self.assertEqual([n["strength"] for n in nodes("ControlNetApplyAdvanced")], [.71, 1.])
                self.assertEqual([r["mask"] for r in nodes("ConditioningSetMask")],
                                 [ref["attn_mask"] for ref in refs for _ in range(2)])
                self.assertNotIn("control.png", contract.outputs(step, {}))
                deps = steer.dependencies([step], main.locks())
                self.assertEqual({f["group"] for f in deps["files"]}, {"reference", "xinsir-union", "sdxl"})
                self.assertTrue({"IPAdapter", "ConditioningSetMask", "PrepImageForClipVision"} <= deps["nodes"])

    def test_regional_engine_choice_matches_inventory_and_resources(self):
        region = dict(mask="$mask", control="$edges")
        for kind in ("illustration", "character"):
            with self.subTest(kind=kind):
                step = dict(kind=kind, prompt="Snow", id="ice", regions=[region])
                self.assertEqual(steer.backend(step), "comfy/sdxl")
                self.assertEqual(set(profiles.selected([step])), {"sdxl", profiles.DEFAULT_CONTROLNET})
                self.assertEqual(set(profiles.selected([dict(step, engine="klein")])), {"klein"})
                for override in ({"model": "zimage"}, {"engine": "zimage"}):
                    with self.assertRaisesRegex(ValueError, "Z-Image.*regions"):
                        main.validate({"steps": [{**step, **override}]}, slots={})

    def test_estimates_count_distinct_control_files_and_one_reference_stack(self):
        locks = main.locks()
        guide = dict(mask="$mask", control="$depth", reference="$subject")
        base = dict(kind="illustration", regions=[guide])
        selected = profiles.selected([base])
        selected["alias"] = selected[profiles.DEFAULT_CONTROLNET]
        selected["openposexl2"] = profiles.metadata("openposexl2")
        for name in (profiles.DEFAULT_CONTROLNET, "alias", "openposexl2"):
            other = dict(guide, mask="$right", controlnet=name)
            step = dict(base, regions=[guide, other])
            (row, _), = capacity.selections([step], locks, selected)
            groups = {"reference", profiles.DEFAULT_CONTROLNET}
            if name == "openposexl2":
                groups.add(name)
            size = sum(r["bytes"] for r in locks if r["group"] in groups)
            self.assertEqual(row["aux_weights_mib"], (size + 2**20 - 1) // 2**20)

    def test_klein_keeps_the_global_pose_separate(self):
        job = dict(kind="edit", input="$base", prompt="Wave", seed=19, pose="wave",
                   regions=[dict(reference="$coat", mask="$torso", weight=2.5)])
        graph = comfy_graphs.build(job)
        refs = [n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage"]
        self.assertEqual(refs, ["$base", "control.png", "$coat", "$torso"])
        branch, = [n["inputs"] for n in graph.values() if n["class_type"] == "ConditioningSetMask"]
        self.assertEqual(branch["strength"], 2.5)
        self.assertFalse(any(profiles.controls(job)))
        self.assertFalse(any(profiles.ip_references(job)))
        for change in ({"weight": True}, {"role": "appearance"}, {"control": "also.png"}, {"extra": 1}):
            with self.assertRaises(ValueError):
                contract.settings(dict(job, regions=[{**job["regions"][0], **change}]))
        for region in ({"reference": "$a"}, {"mask": "$m"}, {"mask": "$m", "control": "$c",
                         "control_type": "depth", "controlnet": "openposexl2"}):
            with self.assertRaises(ValueError):
                contract.settings(dict(kind="character", engine="sdxl", regions=[region]))


class Images(unittest.TestCase):
    def setUp(self):
        root = ROOT / "data/artpipe/tmp"
        root.mkdir(exist_ok=True, parents=True)
        tmp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.src = self.dest / "input.png"
        self.mask = self.dest / "selection.png"
        self.protect = self.dest / "keep.png"
        Image.new("RGBA", (13, 9), (73, 128, 201, 96)).save(self.src)
        mask = Image.new("L", (13, 9))
        mask.paste(255, (2, 0, 10, 9))
        mask.save(self.mask)
        mask = Image.new("L", (13, 9))
        mask.paste(255, (5, 0, 8, 9))
        mask.putpixel((2, 1), 128)
        mask.save(self.protect)

    def test_cpu_recolor_and_delta_roundtrip(self):
        for kind in ("edit", "img2img"):
            job = dict(goal=kind, input=str(self.src), protect=str(self.protect), seed=6,
                       recolor=[dict(name="paint", mask=str(self.mask), palette=["#ffffff", "#00009f"])])
            step = main.validate(job)["steps"][0]
            self.assertIsNone(comfy_graphs.build(step))
            self.assertEqual(profiles.selected([step]), {})
            self.assertIsNone(profiles.model_id(step))
            self.assertNotIn("engine_licenses", main.plan(job, brief=True))
            self.assertEqual(comfy_memory.batches(self.dest, [step], {}, {}, {"devices": []}), [])
            self.assertEqual(steer.resources([step]), ["cpu"])
            out = visual.visual(step, self.dest, Path, self.fail)
            self.assertIn(out.name, runs.bundle_files([step])["asset"])
            with Image.open(out) as edited, Image.open(self.src) as original, Image.open(self.dest / "changes.png") as layer:
                self.assertEqual(edited.getpixel((3, 1)), (0, 0, 159, 96))
                self.assertEqual(edited.getpixel((6, 1)), (73, 128, 201, 96))
                self.assertEqual(layer.getpixel((2, 1))[-1], 127)
                rebuilt = Image.composite(layer.convert("RGB"), original.convert("RGB"), layer.getchannel("A"))
                self.assertEqual(rebuilt.tobytes(), edited.convert("RGB").tobytes())
            info = json.loads((self.dest / "changes.json").read_text())
            self.assertEqual((info["outside_changed"], info["alpha_max"], info["changed_pixels"]), (0, 0, 45))
            with self.assertRaises(ValueError):
                main.validate(dict(job, prompt="paint"))
            with self.assertRaises(ValueError):
                main.validate(dict(job, recolor=2 * job["recolor"]))

    def test_luminance_and_generated_protection(self):
        samples = np.array([[255, 255, 255], [0, 0, 0], [99, 191, 32], [251, 191, 211]], dtype=np.uint8)

        def luminance(values):
            u = values / 255.
            return np.where(u <= .04045, u / 12.92, ((u + .055) / 1.055) ** 2.4) @ [.2126, .7152, .0722]

        for target in ("#0000ff", "#000000", "#ffffff"):
            mapped = pixel_edits._colors(samples, dict(color=target, preserve_luminance=True))
            np.testing.assert_allclose(luminance(samples), luminance(mapped), atol=1 / 255)
        raw = self.dest / "pass-01.png"
        Image.new("RGB", (16, 16), "yellow").save(raw)
        for kind in ("edit", "img2img"):
            job = dict(kind=kind, input=str(self.src), mask=str(self.mask), protect=str(self.protect),
                       prompt="changed", seed=17)
            out = visual.visual(job, self.dest, Path, lambda _: raw)
            with Image.open(out) as im:
                self.assertEqual(im.size, (13, 9))
                self.assertEqual(im.getpixel((6, 1)), (73, 128, 201, 96))
                self.assertEqual(im.getpixel((4, 1)), (255, 255, 0, 96))

    def test_cutout_reconcile_replays_local_correction_on_the_collected_pass(self):
        from types import SimpleNamespace
        from comfy_reconcile import _finish
        from paths import Store
        from step_cache import content

        raw = self.dest / "pass-01.png"
        record = SimpleNamespace(store=Store(self.dest, self.dest), current={"inputs": {
            p.name: {"path": p.name, "sha256": content(p)} for p in (self.src, self.protect)
        }})
        step = dict(kind="cutout", input=self.src.name)
        raw.write_bytes(self.src.read_bytes())
        self.assertEqual(_finish(step, record, self.dest, [raw]).read_bytes(), self.src.read_bytes())
        step["correction"] = self.protect.name
        output = _finish(step, record, self.dest, [raw])
        with Image.open(output) as image, Image.open(self.protect) as alpha:
            self.assertEqual(image.getchannel("A").tobytes(), alpha.tobytes())
        self.assertTrue((self.dest / "matte.json").is_file())
        self.protect.write_bytes(self.mask.read_bytes())
        with self.assertRaisesRegex(ValueError, "changed input"):
            _finish(step, record, self.dest, [raw])

    def test_strokes_spill_and_bidirectional_soft_keys(self):
        frames = self.dest / "source"
        frames.mkdir()
        for i in range(5):
            Image.new("RGB", (32, 24), (128, 127, 0)).save(frames / f"{i}.png")
        for path, value in ((self.mask, 128), (self.protect, 200)):
            strokes = Image.new("RGBA", (32, 24))
            strokes.paste((value, value, value, 255), (2, 0, 10, 24))
            strokes.putpixel((1, 0), (0, 0, 0, 255))
            strokes.save(path)
        job = dict(kind="vid2sheet", input=str(frames), corrections=[str(self.mask), str(self.protect)],
                   correction_frames=[1, 3], alpha="key", key="#00ff00", spill="#00ff00",
                   padding=0, anchor="fixed")
        contract.settings(job)
        vid2sheet.vid2sheet(job, self.dest, Path, self.fail)
        for i, value in enumerate((128, 128, 164, 200, 200)):
            with Image.open(self.dest / "frames" / f"{i:04d}.png") as image:
                self.assertEqual(image.getpixel((1, 0))[3], 0)
                self.assertEqual(image.getpixel((4, 3))[3], value)
                self.assertEqual(image.getpixel((15, 3))[3], 255)
                if i == 1:
                    self.assertEqual(image.getpixel((4, 3)), (255, 0, 0, 128))
        record = json.loads((self.dest / "matte.json").read_text())["tracks"]["clip"]
        self.assertEqual(len(record), 5)
        self.assertIn("after", record[-1])
        self.assertIn("matte-preview", contract.outputs(job, {}))
        for keys in ([1], [False, 0], [1, 1], [-1, 2]):
            with self.assertRaises(ValueError):
                contract.settings(dict(job, correction_frames=keys))
        with self.assertRaisesRegex(ValueError, "outside"):
            soft_matte.Matte(job, [self.src], (32, 24), Path, self.dest)

    def test_parts_require_registered_named_corrections(self):
        step = dict(kind="maskparts", input="$x", corrections=["$a", "$b"], correction_frames=[0, 0],
                    correction_parts=["one", "two"], parts={"one": {"box": [0, 0, 8, 9]},
                                                            "two": {"box": [8, 0, 14, 9]}})
        registry.validate(step)
        self.assertIn("cv2", registry.needs(step)["packages"])
        self.assertIn("matte.json", registry.outputs(step))
        with self.assertRaises(ValueError):
            registry.validate(dict(step, correction_parts=["one", "missing"]))
        self.assertEqual([o[key] for o, key in contract.paths(step)], ["$x", "$a", "$b"])
        with self.assertRaises(ValueError):
            registry.validate(dict(kind="cutout", spill="blue"))

    def test_part_strokes_do_not_cross_tracks(self):
        from capabilities.maskparts import run as parts

        job = dict(kind="maskparts", input=str(self.src), parts={"one": {"box": [0, 0, 6, 9]},
                                                                "two": {"box": [6, 0, 13, 9]}},
                   corrections=[str(self.protect), str(self.mask)], correction_frames=[0, 0],
                   correction_parts=["two", "one"])
        masks = [Image.new("L", (13, 9), 255)] * 2
        with patch.object(parts, "track", return_value=[masks]):
            parts.run(registry.normalize(job), self.dest, Path, self.fail)
        for name, expected in (("one", (96, 96)), ("two", (48, 0))):
            with Image.open(self.dest / "masks" / f"{name}-0000.png") as image:
                self.assertEqual((image.getpixel((2, 1)), image.getpixel((4, 4))), expected)

    def test_uniform_foreground_resists_an_internal_color_edge(self):
        rgb = np.ones((15, 15, 3), np.float32)
        rgb[7, 7] = 0
        alpha = np.ones((15, 15), np.float32)
        alpha[7, 7] = .996
        np.testing.assert_allclose(soft_matte._edge(rgb, alpha, 3), alpha, atol=1/255)

    def test_a_mask_is_read_as_brightness_whatever_its_colour_mode(self):
        for mode, colour in (("L", 160), ("RGB", (160, 160, 160))):
            path = self.dest / f"mask-{mode}.png"
            Image.new(mode, (13, 9), colour).save(path)
            with self.subTest(mode=mode):
                values = pixel_edits.selection({"mask": path}, Path, (13, 9))
                self.assertEqual(values.mode, "L")
                self.assertEqual(values.getextrema(), (160, 160))

    def test_a_selection_mask_covers_the_input_and_selects_something(self):
        small, blank = self.dest / "small.png", self.dest / "blank.png"
        Image.new("L", (12, 9), 255).save(small)
        Image.new("L", (13, 9), 0).save(blank)
        for key, path in (("mask", small), ("protect", small), ("mask", blank)):
            with self.subTest(key=key, file=path.name):
                with self.assertRaisesRegex(ValueError, "must match the input"):
                    pixel_edits.selection({key: path}, Path, (13, 9))
        values = pixel_edits.selection({"mask": self.mask}, Path, (13, 9))
        self.assertEqual((values.mode, values.size, values.getpixel((5, 4)), values.getpixel((0, 4))),
                         ("L", (13, 9), 255, 0))


class RecolorRules(unittest.TestCase):
    """Which jobs pixel_edits treats as a pixel edit, and which jobs and items its validate accepts."""

    def check(self, item=None, **job):
        """Validate one recolor item inside an otherwise accepted edit job."""
        entry = {"name": "coat", "mask": "m.png", "color": "#ff0000"} if item is None else item
        pixel_edits.validate({"kind": "edit", "id": "case", "input": "a.png", "recolor": [entry], **job})

    def entry(self, **extra):
        return {"name": "coat", "mask": "m.png", **extra}

    def test_only_an_edit_or_an_img2img_repair_takes_a_selection(self):
        taken = (("edit", {}), ("img2img", {}), ("repair", {"mode": "img2img"}))
        refused = ("repair", "inpaint", "outpaint")
        for key, value in (("mask", "m.png"), ("protect", "p.png"), ("recolor", self.entry(color="#ff0000"))):
            for kind, extra in taken:
                with self.subTest(key=key, kind=kind, extra=extra):
                    self.assertTrue(pixel_edits.selected({"kind": kind, key: value, **extra}))
            for kind in refused:
                with self.subTest(key=key, kind=kind):
                    self.assertFalse(pixel_edits.selected({"kind": kind, key: value}))
        self.assertFalse(pixel_edits.selected({"kind": "edit", "prompt": "a coat"}))

    def test_a_recolor_job_keeps_only_what_the_recolor_needs(self):
        self.check()                                 # the job keys a recolor reads
        self.check(mask="m.png", protect="p.png")    # a selection may narrow the whole job
        self.check(kind="repair", mode="img2img")    # a repair names its mode
        self.check(engine="klein")                   # an edit names its engine
        for extra in ({"mode": "inpaint"}, {"engine": "sdxl"}, {"engine": "qwenedit"}, {"prompt": "a coat"}):
            with self.subTest(**extra):
                with self.assertRaisesRegex(ValueError, "Remove"):
                    self.check(**extra)
        for kind, extra in (("repair", {"mode": "img2img", "engine": "klein"}), ("img2img", {"engine": "klein"})):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "Remove"):
                    self.check(kind=kind, **extra)

    def test_a_selection_refuses_a_cutout(self):
        with self.assertRaisesRegex(ValueError, "cutout"):
            pixel_edits.validate({"kind": "edit", "input": "a.png", "mask": "m.png", "cutout": True})

    def test_a_recolor_item_may_carry_a_palette_or_a_match(self):
        self.check(self.entry(palette=["#ff0000", "#0000ff"]))
        self.check(self.entry(match={"image": "ref.png", "mask": "refmask.png"}))
        with self.assertRaisesRegex(ValueError, "recolor needs name"):
            self.check(self.entry(color="#ff0000", tint="warm"))

    def test_recolor_names_are_distinct_and_nonempty(self):
        self.check(self.entry(name="coat", color="#ff0000"))
        for name in ("", "   ", None, 1):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    self.check(self.entry(name=name, color="#ff0000"))
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.check(recolor=[self.entry(name="coat", color="#ff0000")] * 2)

    def test_a_shift_moves_colour_alone(self):
        shift = self.entry(shift=[1, 2, 3])
        self.check(shift)
        self.check(self.entry(shift=[200, -200, 200]))    # each axis is capped at 200
        with self.assertRaisesRegex(ValueError, "shift is"):
            self.check(self.entry(shift=[201, 0, 0]))
        for extra in ({"color": "#ff0000"}, {"palette": ["#ff0000"]}, {"preserve_luminance": True},
                      {"match": {"image": "ref.png", "mask": "refmask.png"}}):
            with self.subTest(**extra):
                with self.assertRaisesRegex(ValueError, "shift is"):
                    self.check({**shift, **extra})

    def test_a_match_names_exactly_one_image_and_its_mask(self):
        match = self.entry(match={"image": "ref.png", "mask": "refmask.png"})
        self.check(match)
        for extra in ({"color": "#ff0000"}, {"palette": ["#ff0000"]}, {"preserve_luminance": True}):
            with self.subTest(**extra):
                with self.assertRaisesRegex(ValueError, "match is"):
                    self.check({**match, **extra})
        for ref in ("ref.png", {"image": "ref.png"}, {"image": "ref.png", "mask": "refmask.png", "box": [0, 0, 1, 1]}):
            with self.subTest(ref=ref):
                with self.assertRaisesRegex(ValueError, "match is"):
                    self.check({**match, "match": ref})

    def test_an_item_names_one_colour_source(self):
        with self.assertRaisesRegex(ValueError, "supply one of"):
            self.check(self.entry())

    def test_colours_are_one_to_256_hex_strings(self):
        self.check(self.entry(color="#ff0000"))
        self.check(self.entry(palette=["#ff0000"] * 256))
        for bad in ([], ["#ff00"], ["#gg0000"], [1], ("#ff0000",), ["#ff0000"] * 257):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "expected 1 to 256"):
                    self.check(self.entry(palette=bad))

    def test_preserve_luminance_is_a_boolean(self):
        for value in (True, False):
            with self.subTest(value=value):
                self.check(self.entry(color="#ff0000", preserve_luminance=value))
        for value in (1, "true", None, [True]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "preserve_luminance"):
                    self.check(self.entry(color="#ff0000", preserve_luminance=value))
