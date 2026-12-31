import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import regions
import visual


class RegionContractTests(unittest.TestCase):
    def setUp(self):
        self.job = dict(kind="image", engine="sdxl", size=[160, 128])
        self.box = dict(box=[96, 64, 64, 64], prompt="cool highlights", strength=.4)
        self.ref = dict(mask="matte.png", reference="material.png")
        self.control = dict(mask="matte.png", control="control.png")

    def valid(self, selected_regions, **job):
        self.assertIsNone(regions.validate(self.job | job | {"regions": selected_regions}))

    def invalid(self, selected_regions, message, **job):
        with self.assertRaises(ValueError) as raised:
            self.valid(selected_regions, **job)
        self.assertEqual(str(raised.exception), message)

    def test_box_extents_allow_touching_canvas_and_require_texel_grid_and_prompt(self):
        self.valid([self.box])
        self.valid([self.box | {"box": [0, 0, 64, 64]}])
        self.valid([self.box | {"strength": 10}], engine="anime")
        self.invalid({}, "regions must be a list")
        self.invalid([self.box], "Z-Image does not support regions. Use SDXL or Klein for masked guidance.", engine="zimage")
        self.invalid([None], "expected region object")
        for prompt in (" ", False, 0):
            self.invalid([self.box | {"prompt": prompt}], "region prompt must be nonempty text")
        self.invalid([self.box, self.ref], "use full-canvas masks or text boxes in a step, not both")
        needs = "region box needs anime or SDXL, prompt and optional strength"
        self.invalid([self.box], needs, engine="klein")
        self.invalid([self.box], needs, kind="pose")
        self.invalid([{"box": self.box["box"]}], needs)
        self.invalid([self.box | {"reference": "style.png"}], needs)
        for box in ((0, 0, 64, 64), [0, 0, 64], [0, 0, 64, 64, 0], [False, 0, 64, 64],
                    [-16, 0, 64, 64], [1, 0, 64, 64], [0, 0, 64, 65]):
            with self.subTest(box=box):
                self.invalid([self.box | {"box": box}], "region box needs [x,y,width,height] in multiples of 16 pixels")
        for box in ([112, 64, 64, 64], [96, 80, 64, 64], [96, 64, 48, 64]):
            self.invalid([self.box | {"box": box}], "region must fit the canvas and be at least 64x64")
        self.invalid([self.box | {"strength": 0}], "region strength must be in (0,10]")

    def test_masked_guidance_fields_and_strength_limits_depend_on_engine_and_adapter(self):
        self.valid([self.ref])
        self.valid([self.ref | {"weight": 3, "role": "appearance", "reference_fit": "pad"},
                    self.ref | {"weight": .25, "role": "subject", "reference_fit": "center"}])
        self.valid([self.ref | {"weight": 10}], engine="klein")
        no_mask = "supply a mask and a reference or control on SDXL or Klein"
        self.invalid([self.ref], no_mask, engine="anime")
        self.invalid([{"mask": "mask.png", "prompt": "detail"}], no_mask)
        self.invalid([{"control": "control.png"}], no_mask)
        self.invalid([self.ref | {"role": "background"}], "region role must be subject or appearance")
        self.invalid([self.ref | {"reference_fit": "crop"}], "region reference_fit must be center or pad")
        self.invalid([self.ref | {"role": "subject", "reference_fit": "pad"}],
                     "unsupported klein region fields ['reference_fit', 'role']", engine="klein")
        for strength in (False, 0, -.1, "1", math.inf, math.nan, 3.01):
            self.invalid([self.ref | {"weight": strength}], "region weight must be in (0,3]")
        self.invalid([self.ref | {"weight": 10.1}], "region weight must be in (0,10]", engine="klein")
        self.invalid([self.control | {"strength": 10.1}], "region strength must be in (0,10]")
        self.invalid([self.control | self.ref], "use separate Klein regions for each reference or control", engine="klein")
        self.invalid([self.control | {"control_type": "missing"}], "Choose a compatible controlnet and control_type from "
                     + str(regions.profiles.CONTROL_TYPES))
        with patch.object(regions.profiles, "controlnet", return_value={}) as choose:
            selected = self.control | self.ref | {"control_type": "depth", "controlnet": "example", "strength": .1}
            self.valid([selected])
        choose.assert_called_once_with(selected)
        self.valid([self.control], engine="klein")
        self.invalid([self.control | {"unlisted": True}], "unsupported klein region fields ['unlisted']", engine="klein")


class RegionGraphTests(unittest.TestCase):
    def test_area_conditioning_uses_named_coordinates_and_skips_mask_regions(self):
        graph = visual.Graph()
        nodes = [
            dict(mask="ignore.png", reference="ignore.png"),
            dict(box=[16, 32, 96, 112], prompt="warm", strength=.375),
            dict(box=[48, 64, 80, 128], prompt="cold"),
        ]
        result = regions.areas(graph, {"regions": nodes}, ["clip", 1], ["base", 0])
        self.assertEqual(result, ["6", 0])
        self.assertEqual(list(graph.data.values()), [
            dict(class_type="CLIPTextEncode", inputs=dict(clip=["clip", 1], text="warm")),
            dict(class_type="ConditioningSetArea", inputs=dict(conditioning=["1", 0], x=16, y=32, width=96, height=112, strength=.375)),
            dict(class_type="ConditioningCombine", inputs=dict(conditioning_1=["base", 0], conditioning_2=["2", 0])),
            dict(class_type="CLIPTextEncode", inputs=dict(clip=["clip", 1], text="cold")),
            dict(class_type="ConditioningSetArea", inputs=dict(conditioning=["4", 0], x=48, y=64, width=80, height=128, strength=1.)),
            dict(class_type="ConditioningCombine", inputs=dict(conditioning_1=["3", 0], conditioning_2=["5", 0])),
        ])

    def test_guidance_builds_masked_reference_and_control_branches_from_the_original_conditioning(self):
        graph = visual.Graph()
        selected = [
            dict(box=[0, 0, 64, 64], prompt="ignore"),
            dict(mask="matte-a.png", reference="look.png", reference_fit="pad", weight=.875,
                 role="appearance", prompt="detail"),
            dict(mask="matte-b.png", control="skeleton.png", strength=.25),
            dict(mask="matte-c.png", control="orthographic.png", control_type="canny", prompt="line"),
        ]
        model, clip, pos, neg = ["model", 0], ["clip", 1], ["positive", 0], ["negative", 0]
        controls = [
            dict(family="xinsir-union", files={"controlnet": "union.safetensors"}),
            dict(family="xinsir-union", files={"controlnet": "union.safetensors"}),
        ]
        with patch.object(regions.profiles, "controlnet", side_effect=controls) as control:
            output = regions.guided(graph, {"regions": selected}, Path("fixture").joinpath, model, clip, pos, neg)
        self.assertEqual(output, (["6", 0], ["30", 0], ["28", 0]))
        self.assertEqual([call.args[0] for call in control.call_args_list], selected[2:])
        self.assertEqual(list(graph.data.values()), [
            dict(class_type=name, inputs=values) for name, values in [
                ("LoadImage", dict(image="fixture/matte-a.png")),
                ("ImageToMask", dict(image=["1", 0], channel="red")),
                ("LoadImage", dict(image="fixture/look.png")),
                ("PrepImageForClipVision", dict(image=["3", 0], interpolation="LANCZOS", crop_position="pad", sharpening=0.)),
                ("IPAdapterUnifiedLoader", dict(model=model, preset="PLUS (high strength)")),
                ("IPAdapter", dict(model=["5", 0], ipadapter=["5", 1], image=["4", 0], weight=.875, start_at=0.,
                                   end_at=1., weight_type="style transfer", attn_mask=["2", 0])),
                ("CLIPTextEncode", dict(clip=clip, text="detail")),
                ("ConditioningSetMask", dict(conditioning=["7", 0], mask=["2", 0], strength=1., set_cond_area="default")),
                ("ConditioningCombine", dict(conditioning_1=pos, conditioning_2=["8", 0])),
                ("LoadImage", dict(image="fixture/matte-b.png")),
                ("ImageToMask", dict(image=["10", 0], channel="red")),
                ("ControlNetLoader", dict(control_net_name="union.safetensors")),
                ("SetUnionControlNetType", dict(control_net=["12", 0], type="openpose")),
                ("LoadImage", dict(image="fixture/skeleton.png")),
                ("ControlNetApplyAdvanced", dict(control_net=["13", 0], image=["14", 0], positive=pos, negative=neg,
                                                 strength=.25, start_percent=0., end_percent=.9)),
                ("ConditioningSetMask", dict(conditioning=["15", 1], mask=["11", 0], strength=1., set_cond_area="default")),
                ("ConditioningCombine", dict(conditioning_1=neg, conditioning_2=["16", 0])),
                ("ConditioningSetMask", dict(conditioning=["15", 0], mask=["11", 0], strength=1., set_cond_area="default")),
                ("ConditioningCombine", dict(conditioning_1=["9", 0], conditioning_2=["18", 0])),
                ("LoadImage", dict(image="fixture/matte-c.png")),
                ("ImageToMask", dict(image=["20", 0], channel="red")),
                ("CLIPTextEncode", dict(clip=clip, text="line")),
                ("ControlNetLoader", dict(control_net_name="union.safetensors")),
                ("SetUnionControlNetType", dict(control_net=["23", 0], type="canny/lineart/anime_lineart/mlsd")),
                ("LoadImage", dict(image="fixture/orthographic.png")),
                ("ControlNetApplyAdvanced", dict(control_net=["24", 0], image=["25", 0], positive=["22", 0], negative=neg,
                                                 strength=1., start_percent=0., end_percent=.9)),
                ("ConditioningSetMask", dict(conditioning=["26", 1], mask=["21", 0], strength=1., set_cond_area="default")),
                ("ConditioningCombine", dict(conditioning_1=["17", 0], conditioning_2=["27", 0])),
                ("ConditioningSetMask", dict(conditioning=["26", 0], mask=["21", 0], strength=1., set_cond_area="default")),
                ("ConditioningCombine", dict(conditioning_1=["19", 0], conditioning_2=["29", 0])),
            ]
        ])

    def test_reference_defaults_and_standard_controlnet_without_union_type(self):
        graph = visual.Graph()
        model, pos, neg = ["model", 0], ["pos", 0], ["neg", 0]
        self.assertEqual(regions.reference(graph, model, {"reference": "a.png"}, Path), ["3", 0])
        self.assertEqual(graph.data["3"], dict(class_type="IPAdapter", inputs=dict(
            model=["2", 0], ipadapter=["2", 1], image=["1", 0], weight=.55, start_at=0., end_at=1., weight_type="standard")))
        with patch.object(regions.profiles, "controlnet", return_value=dict(family="pose", files={"controlnet": "p.safetensors"})):
            result = regions.control(graph, {}, "b.png", pos, neg)
        self.assertEqual(result, (["6", 0], ["6", 1]))
        self.assertEqual(graph.data["6"]["inputs"], dict(control_net=["4", 0], image=["5", 0], positive=pos,
                                                        negative=neg, strength=1., start_percent=0., end_percent=.9))
