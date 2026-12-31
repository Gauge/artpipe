"""Offline graph, selection and pixel-preservation checks for visual steps."""
import contextlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import contract
import main
import model_profiles as profiles
import steer
import visual


def nodes(graph, op):
    return [(key, node["inputs"]) for key, node in graph.items() if node["class_type"] == op]


def step(kind, **options):
    return main.validate({"goal": kind, "prompt": "Subject", "seed": 17, **options}, slots={})["steps"][0]


def graph(kind, **options):
    return visual.visual(step(kind, **options), None, Path, lambda g: g)


class VisualFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep graph tests independent of installed weights and filesystem links.
        cls.enterClassContext(mock.patch.object(
            profiles, "_file", lambda slot, name, family=None: f"comfyui/models/{profiles.FOLDERS[slot]}/{name}"
        ))
        locks = main.locks()
        cls.enterClassContext(mock.patch.object(main, "locks", return_value=locks))


class IdentityTests(VisualFixture):
    def test_description_matches_edit_and_brief_accepts_steps(self):
        with mock.patch.object(sys, "argv", ["art", "describe", "identity", "--full"]), contextlib.redirect_stdout(StringIO()) as out:
            self.assertEqual(main.cli(), 0)
        self.assertEqual(len(out.getvalue().splitlines()), 1)
        result = json.loads(out.getvalue())
        schema = result["step_fields"]["identity"]
        self.assertEqual(set(schema["fields"]), set(contract.FIELDS["edit"].split()) |
                         {"id", "seed", "variants"})
        self.assertEqual(schema["fixed"], {})
        self.assertEqual(result["related"]["pose"]["defaults"]["controlnet"], "xinsir-union")
        self.assertEqual(step("identity", input="$source", steps=6)["steps"], 6)

    def test_character_regions_are_optional_and_independent_of_global_text(self):
        self.assertFalse(nodes(graph("character"), "ConditioningSetArea"))
        regions = [{"box": [32, 16, 128, 176], "prompt": "Local detail", "strength": 0.65},
                   {"box": [16, 512, 96, 160], "prompt": "Second detail"}]
        g = graph("character", regions=regions)
        (_, area), (_, second) = nodes(g, "ConditioningSetArea")
        self.assertEqual([area[k] for k in ("x", "y", "width", "height")], regions[0]["box"])
        self.assertEqual(area["strength"], 0.65)
        self.assertEqual(second["strength"], 1.0)
        self.assertEqual([v["text"] for _, v in nodes(g, "CLIPTextEncode")],
                         ["Subject", "Local detail", "Second detail", ""])
        self.assertEqual(nodes(g, "KSampler")[0][1]["positive"], [nodes(g, "ConditioningCombine")[-1][0], 0])
        for change in ({"box": [0, 0, 48, 64]}, {"box": [816, 0, 64, 64]}, {"box": [1, 0, 64, 64]},
                       {"strength": True}, {"prompt": " "}, {"typo": "x"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                step("character", regions=[{**regions[0], **change}])
        with self.assertRaises(ValueError):
            step("character", engine="klein", regions=regions)

    def test_pose_uses_one_compatible_control_and_its_license(self):
        for mode, node_type in (("pose", "openpose"), ("depth", "depth"),
                                ("canny", "canny/lineart/anime_lineart/mlsd")):
            g = graph("pose", control="$map", control_type=mode)
            key, loader = nodes(g, "ControlNetLoader")[0]
            branch, selector = nodes(g, "SetUnionControlNetType")[0]
            self.assertEqual(loader["control_net_name"], "xinsir-union-sdxl-1.0.safetensors")
            self.assertEqual(selector, {"control_net": [key, 0], "type": node_type})
            self.assertEqual(nodes(g, "ControlNetApplyAdvanced")[0][1]["control_net"], [branch, 0])
        g = graph("pose", control="$map", controlnet="openposexl2")
        self.assertFalse(nodes(g, "SetUnionControlNetType"))
        self.assertEqual(nodes(g, "ControlNetLoader")[0][1]["control_net_name"], "OpenPoseXL2.safetensors")
        doc = {"steps": [step("pose", model="sdxl")]}
        alt, changed = profiles.derive(doc, "openposexl2")
        self.assertEqual(changed, ["asset"])
        self.assertNotIn("controlnet", doc["steps"][0])
        self.assertEqual(alt["steps"][0]["model"], "sdxl")
        for job, name, license_text in ((doc, "xinsir-union", "Apache-2.0"),
                                        (alt, "openposexl2", "non-commercial")):
            steps = job["steps"]
            required = steer.dependencies(steps, main.locks())
            self.assertEqual({r["group"] for r in required["files"]}, {"sdxl", name})
            self.assertEqual("SetUnionControlNetType" in required["nodes"], name == "xinsir-union")
            self.assertIn(license_text, profiles.catalog()["licenses"][name])
            self.assertEqual(profiles.selected(steps)[name]["license"], profiles.catalog(name)["license"])
            with mock.patch.object(main, "runtime_path", return_value=mock.Mock(is_file=lambda: False)), \
                 mock.patch.object(main, "api", side_effect=ConnectionRefusedError), \
                 mock.patch.object(main, "hardware_info", return_value={"devices": []}):
                doctor = main.doctor(False, steps)
            self.assertEqual(set(doctor["licenses"]), {"sdxl", name})
            self.assertIn(license_text, doctor["licenses"][name])

    def test_reference_can_guide_layout_without_an_unwanted_extra_pass(self):
        for stage, initial, refine in (("initial", True, False), ("refine", False, True), ("both", True, True)):
            opts = dict(control="$map", reference="$subject", reference_stage=stage, reference_fit="pad", weight=0.7)
            g = graph("pose", **opts)
            adapter, inputs = nodes(g, "IPAdapter")[0]
            self.assertEqual(inputs["image"], [nodes(g, "PrepImageForClipVision")[0][0], 0])
            self.assertEqual(inputs["weight"], 0.7)
            passes = nodes(g, "KSampler")
            self.assertEqual(len(passes), 1 + refine)
            self.assertEqual(passes[0][1]["model"] == [adapter, 0], initial)
            self.assertEqual(passes[0][1]["positive"], [nodes(g, "ControlNetApplyAdvanced")[0][0], 0])
            if refine:
                self.assertEqual(passes[1][1]["model"], [adapter, 0])
                self.assertEqual(passes[1][1]["latent_image"], [passes[0][0], 0])
                self.assertEqual((passes[1][1]["denoise"], passes[1][1]["seed"]), (0.36, 1017))
            deps = steer.dependencies([step("pose", **opts)], main.locks())
            self.assertTrue({"IPAdapter", "PrepImageForClipVision"} <= deps["nodes"])
            self.assertEqual(len(deps["files"]), 4)
        g = graph("pose", control="$map", reference="$subject")
        self.assertEqual(len(nodes(g, "KSampler")), 2)
        self.assertFalse(nodes(g, "PrepImageForClipVision"))

    def test_pose_reference_role_is_independent_of_masked_references(self):
        opts = dict(control="$map", reference="$image")
        default = graph("pose", **opts)
        self.assertEqual(default, graph("pose", **opts, role="subject"))
        self.assertEqual(nodes(default, "IPAdapter")[0][1]["weight_type"], "standard")
        g = graph("pose", **opts, role="appearance", reference_stage="initial",
                  regions=[{"reference": "$local", "mask": "$mask"}])
        local, whole = nodes(g, "IPAdapter")
        self.assertIn("attn_mask", local[1])
        self.assertEqual(local[1]["weight_type"], "standard")
        self.assertNotIn("attn_mask", whole[1])
        self.assertEqual(whole[1]["weight_type"], "style transfer")
        self.assertEqual(nodes(g, "KSampler")[0][1]["model"], [whole[0], 0])
        schema = contract.describe()["pose"]
        self.assertEqual(schema["defaults"]["role"], "subject")
        self.assertEqual(list(schema["role"]), schema["regions"]["sdxl"]["role"])

    def test_incompatible_options_fail_before_rendering(self):
        for opts in ({"control_type": "depth"}, {"control_type": "canny", "controlnet": "openposexl2", "control": "$map"},
                     {"control_type": "bogus"}, {"controlnet": "sdxl"}, {"reference_fit": "pad"},
                     {"reference": "$x", "reference_stage": "initial", "denoise": 0.4},
                     {"reference": "$x", "reference_fit": "bad"}, {"reference": "$x", "weight": 3.1},
                     {"role": "appearance"}, {"reference": "$x", "role": "bad"},
                     {"strength": -1}, {"strength": True}):
            with self.subTest(options=opts), self.assertRaises(ValueError):
                step("pose", **opts)
        for amount in (-0.1, True, "#123", "blue"):
            with self.assertRaises(ValueError):
                step("img2img", input="$source", input_tint=amount)
        with self.assertRaises(ValueError):
            step("identity", input="$x", mask="$m", cutout=True)


class PixelTests(VisualFixture):
    def setUp(self):
        root = ROOT / "data/artpipe/tmp"
        root.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name)
        self.src = self.dest / "source-original.png"
        Image.new("RGBA", (69, 81), (90, 140, 190, 73)).save(self.src)
        self.mask = self.dest / "mask.png"
        self.extra = self.dest / "reference.png"
        Image.new("RGB", (80, 80)).save(self.extra)
        self.raw = self.dest / "pass-01.png"
        Image.new("RGB", (80, 96), (200, 140, 80)).save(self.raw)

    def test_identity_mask_preserves_black_and_alpha_at_original_size(self):
        mask = Image.new("L", (69, 81))
        mask.putpixel((1, 0), 255)
        mask.putpixel((2, 0), 128)
        mask.save(self.mask)
        j = step("identity", input=str(self.src), mask=str(self.mask), references=[str(self.extra)])
        path = visual.visual(j, self.dest, Path, lambda g: self.raw)
        self.assertIn(path.name, contract.outputs(j, {}))
        with Image.open(path) as output:
            self.assertEqual(output.size, mask.size)
            self.assertEqual(output.getpixel((0, 0)), (90, 140, 190, 73))
            self.assertEqual(output.getpixel((1, 0)), (200, 140, 80, 73))
            self.assertEqual(output.getpixel((2, 0)), (145, 140, 135, 73))
        self.assertEqual(visual.visual(step("identity", input=str(self.src)), self.dest, Path, lambda g: self.raw),
                         self.raw)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            step("identity", input=str(self.src), mask=str(self.extra))
        Image.new("L", mask.size).save(self.mask)
        with self.assertRaisesRegex(ValueError, "mask"):
            visual.visual(j, self.dest, Path, lambda g: self.fail("empty mask must fail before sampling"))

    def test_masked_batch_references_and_recovery_use_protected_results(self):
        from types import SimpleNamespace
        import comfy_graphs
        import comfy_reconcile

        mask = Image.new("L", (69, 81))
        mask.putpixel((1, 0), 255)
        mask.save(self.mask)
        j = step("identity", input=str(self.src), mask=str(self.mask), batch_size=3)
        used = {j["id"]: {"kind": j["kind"], "outputs": contract.outputs(j, {}), "batch_size": 3}}
        fake = {**j, "input": "@prior", "mask": "@prior/mask.png"}
        self.assertEqual(nodes(comfy_graphs.build(fake), "EmptyFlux2LatentImage")[0][1]["batch_size"], 3)
        from paths import Store
        record = SimpleNamespace(root=self.dest, store=Store(self.dest, self.dest), current={"inputs": {
            str(p): {"path": p.name} for p in (self.src, self.mask)
        }})
        folders = list(contract.batch_dirs(self.dest, 3))
        for i, folder in enumerate(folders):
            folder.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (80, 96), (i*60, 150, 110)).save(folder / self.raw.name)
        self.assertEqual(comfy_reconcile._finish(j, record, self.dest, [self.raw]), self.dest / "edited.png")
        for i, folder in enumerate(folders):
            p = folder / "edited.png"
            ref = f"@{j['id']}/{p.relative_to(self.dest).as_posix()}"
            self.assertEqual(contract.reference_type(ref, used), "image")
            with Image.open(p) as result:
                self.assertEqual(result.getpixel((0, 0)), (90, 140, 190, 73))
                self.assertEqual(result.getpixel((1, 0)), (i*60, 150, 110, 73))

    def test_img2img_tint_changes_encoder_input_only(self):
        original = self.src.read_bytes()
        for opts in ({}, {"input_tint": "#a03010"}):
            graphs = []
            j = step("img2img", input=str(self.src), denoise=0.48, **opts)
            path = visual.visual(j, self.dest, Path, lambda g: graphs.append(g) or self.raw)
            with Image.open(nodes(graphs[0], "LoadImage")[0][1]["image"]) as encoded:
                rgb = encoded.getpixel((0, 0))
                if opts:
                    self.assertGreater(rgb[0], rgb[2])
                else:
                    self.assertEqual(rgb, (90, 140, 190))
            self.assertEqual(nodes(graphs[0], "KSampler")[0][1]["denoise"], 0.48)
            with Image.open(path) as result:
                self.assertEqual(result.getpixel((0, 0)), (200, 140, 80, 73))
            self.assertEqual(self.src.read_bytes(), original)
