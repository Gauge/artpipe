"""Tests for fitviews camera partitions, material export, and CUDA solve."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from unittest.mock import Mock, patch

import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/artpipe"), str(ROOT / "tools/artpipe/workbench/inside")]

import glb_maps
import quads as q
from workbench import fitviews as f
from workbench import fitviews_detail as detail
from workbench import fitviews_directions as directions
from workbench import fitviews_gloss as gloss
from workbench import fitviews_paint as paint
from workbench.sight import Sight, from_glb, to_glb

RECIPE = {
    "camera_axes": ["right", "up", "toward_camera"],
    "sun": {"direction_camera": [.36, .48, .8], "strength_watts_per_square_metre": 2.2,
            "angular_diameter_radians": .2},
    "environment": {"type": "constant", "linear_rgb": [.8, .85, .9], "strength": .75},
    "exposure_stops": 0, "tone_curve": "Blender Standard", "display": "sRGB",
    "low_side_override": {"sun_direction_camera": [.96, 0., .28]},
    "image_mapping": {"views": "standard", "details.standard": "standard",
                      "details.low_side": "low_side_override"},
    "render": {"max_bounces": 2},
}


def sheet(folder, size=96):
    cameras = [
        ("front", 0, 0), ("left", 90, 0), ("back", 180, 0), ("right", 270, 0),
        ("top", 0, 90), ("below", 0, -90), ("diagonal_045", 45, 0),
        ("diagonal_135", 135, 0), ("diagonal_225", 225, 0), ("diagonal_315", 315, 0),
        ("raised_045", 45, 40), ("raised_225", 225, 40),
    ]
    views = [{"name": name, "image": f"{name}.png", "yaw": yaw, "pitch": pitch,
              "centre": [0., .04 if abs(pitch) < 90 else 0.], "scale": size / .16, "size": size}
             for name, yaw, pitch in cameras]
    details = [
        {"name": "seam", "standard": "seam.png", "low_side": "seam-side.png",
         "camera": {**views[0], "centre": [0, .037], "scale": size / .08}},
        {"name": "rim", "standard": "rim.png", "low_side": "rim-side.png",
         "camera": {**views[1], "centre": [0, .053], "scale": size / .08}},
    ]
    doc = {"views": views, "details": details, "lighting": RECIPE}
    (folder / "sheet_views.json").write_text(json.dumps(doc))
    files = [v["image"] for v in views] + [d[key] for d in details for key in ("standard", "low_side")]
    for i, image in enumerate(files):
        # Give each placeholder a distinct fingerprint like real captures.
        blank = Image.new("RGBA", (size, size))
        blank.putpixel((0, 0), (i + 1, 0, 0, 0))
        blank.save(folder / image)
    return doc


def part_glb(path, color):
    body = q.turned([(0, 0), (17, 0), (24, 15), (23, 32), (18, 61), (15, 80), (0, 80)], 32)
    q.write(path, {"body": body}, {"body": {"color": color, "rough": .55, "metal": 0.}})


class FitViewsTests(unittest.TestCase):
    def test_nested_mitsuba_description_loads_without_parser_workers(self):
        mitsuba = Mock()
        material = {"type": "normalmap", "bsdf": {"type": "diffuse"}}
        runtime = Mock()
        runtime.thread_count.return_value = 1
        with patch.object(f, "mi", mitsuba, create=True), patch.object(f, "dr", runtime, create=True):
            result = f.load_description(material)
        mitsuba.load_dict.assert_called_once_with(material, parallel=False)
        self.assertIs(result, mitsuba.load_dict.return_value)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=os.environ.get("ART_TEST_TMPDIR"))
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def test_requested_lease_binds_the_card_before_fitting(self):
        calls = []

        @contextmanager
        def lease(job, priority, free):
            calls.append(("acquire", job))
            try:
                yield
            finally:
                calls.append("release")

        options = argparse.Namespace()
        prepared = object()

        def prepare_inputs(args):
            calls.append("prepare")
            return prepared

        with (patch.object(f, "prepare_fit", side_effect=prepare_inputs) as prepare,
              patch("gpu_cards.bind", side_effect=lambda **kw: calls.append(("bind", kw))),
              patch("broker_runner.gpu", side_effect=lease),
              patch.object(f, "run", side_effect=ValueError("fit failed")) as fit):
            with self.assertRaisesRegex(ValueError, "fit failed"):
                f.run_on_card(options, reserve=True)
        prepare.assert_called_once_with(options)
        fit.assert_called_once_with(options, prepared=prepared)
        self.assertEqual(calls, ["prepare", ("bind", {"launching": True}),
                                 ("acquire", {"kind": "direct", "step": "fitviews"}), "release"])

    def test_direct_fit_binds_the_card_without_reserving_it(self):
        options = argparse.Namespace()
        with (patch.object(f, "prepare_fit") as prepare,
              patch("gpu_cards.bind") as bind, patch("broker_runner.gpu") as broker,
              patch.object(f, "run") as fit):
            f.run_on_card(options)
        bind.assert_called_once_with(launching=True)
        broker.assert_not_called()
        prepare.assert_called_once_with(options)
        fit.assert_called_once_with(options, prepared=prepare.return_value)

    def test_direction_proof_needs_two_registered_viewpoints(self):
        content = sheet(self.folder)
        proof_path = self.folder / "proof.json"
        data = {"method": "registered stereo", "verdict": "depth unresolved", "part": "body",
                "camera_pairs": ["seam", "rim"], "minimum_mm": [-10, -20, 3],
                "maximum_mm": [10, 0, 20], "depth_upper_mm": .07, "evidence": "calibrated repeatability"}
        proof_path.write_text(json.dumps(data))
        proof = directions.Proof.read(proof_path)
        views, *_ = f.read_sheet(self.folder, all_views=True)
        self.assertEqual(set(proof.cameras(views)), {"seam", "rim"})
        content["details"][1]["camera"] = content["details"][0]["camera"]
        (self.folder / "sheet_views.json").write_text(json.dumps(content))
        views, *_ = f.read_sheet(self.folder, all_views=True)
        with self.assertRaisesRegex(ValueError, "distinct viewing directions"):
            proof.cameras(views)
        data["depth_upper_mm"] = -1
        proof_path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "stereo depth limit"):
            directions.Proof.read(proof_path)

    def test_direction_fit_needs_a_fine_two_light_change(self):
        y, x = np.mgrid[:96, :96]
        fine = .18*np.sin(x/2.3)*np.exp(-((x-48)**2+(y-48)**2)/550)
        normal = (.4*np.exp(fine)).astype(np.float32)
        grazing = (.4*np.exp(-fine)).astype(np.float32)
        seen = np.ones(normal.shape, bool)
        self.assertGreater(directions.light_structure(normal, grazing, seen)[1].sum(), 100)
        self.assertFalse(directions.light_structure(normal, normal, seen)[1].any())
        flat = np.full_like(normal, .4)
        self.assertFalse(directions.light_structure(normal, flat, seen)[1].any())

    def test_calibrated_direction_does_not_average_opposing_tilts(self):
        tilts = np.array([[0., 0.], [.14, 0.], [-.14, 0.], [.08, 0.]])
        errors = np.array([[.36, .01], [.04, .19], [.04, .25], [.06, .15]])
        chosen, original, best = directions.measured_choice(tilts, errors)
        self.assertGreater(chosen[0, 0], .10)
        np.testing.assert_array_equal(chosen[1], [0., 0.])
        np.testing.assert_array_equal(original, errors[0])
        np.testing.assert_array_equal(best, [.04, .01])

    def test_calibration_penalizes_glare_in_the_gaps(self):
        target = np.full((2, 1), np.log(.49))
        overshoot = directions.measured_cost(target + .39, target)[0]
        undershoot = directions.measured_cost(target - .39, target)[0]
        self.assertGreater(overshoot, undershoot)
        bright = np.full((2, 1), np.log(.81))
        np.testing.assert_array_equal(directions.measured_cost(bright, bright), [0.])

    def test_calibration_uses_the_two_native_exposures_per_camera(self):
        source = self.folder / "source.glb"
        part_glb(source, "#cc9070")
        surface = directions.Surface(source)
        doc = sheet(self.folder)
        pairs = list(directions.registered_details(doc))
        entries = [row for pair in pairs for row in pair]
        replay = {}
        for i, entry in enumerate(entries):
            reference = Image.new("RGBA", (96, 96), (125 + 16*(i % 2), 95, 80, 255))
            reference.save(self.folder / entry["image"])
            replay[i] = np.asarray(Image.new("RGBA", (96, 96), (125, 95, 80, 255)))
        yy, xx = np.mgrid[16:25, 14:23]
        count = xx.size
        samples = Mock(row=yy.ravel(), col=xx.ravel(),
                       point=np.column_stack((xx.ravel() - 18, np.full(count, -12), yy.ravel() + 17)))
        seen = np.ones(count, bool)
        observations = {pair[0]["name"]: Mock(visible=seen, weight=np.ones(count)) for pair in pairs}
        image = np.tile([128, 128, 255], (64, 64, 1)).astype(np.uint8)

        def render(model, model_surface, sheet_doc, folder, rows, max_side, threads):
            self.assertIsNone(max_side)
            self.assertEqual(threads, 1)
            self.assertEqual([row["lighting_role"] for row in rows], ["details.standard", "details.low_side"]*2)
            return {i: np.asarray(Image.open(folder / row["image"]).convert("RGBA"))
                    for i, row in enumerate(rows)}, {}

        with patch.object(directions, "matched_renders", side_effect=render) as renderer, patch("sys.stderr", io.StringIO()):
            edits, before, after = directions.calibrate(source, surface, 0, doc, self.folder, entries,
                                                         replay, samples, observations, seen, seen, image, 1.)
        self.assertEqual(renderer.call_count, 16)
        self.assertEqual(edits.shape, (count, 2))
        self.assertTrue((after <= before).all())

    def test_direction_export_only_adds_normals_and_depth_label(self):
        source = self.folder / "source.glb"
        result = self.folder / "model.glb"
        part_glb(source, "#4d6680")
        original = f.mesh.load(source)
        note = {"description": "fitted from light, depth below 0.07 mm", "measured_shape": False}
        texture = np.tile([129, 120, 254], (16, 16, 1)).astype(np.uint8)
        directions.write_directions(original, original.parts[0].material, texture, note, result)
        exported = f.mesh.load(result)
        for changed, prior in zip(exported.parts, original.parts):
            for attr in ("pos", "tris", "normal", "uv"):
                np.testing.assert_array_equal(getattr(changed, attr), getattr(prior, attr))
        old = original.doc["materials"][original.parts[0].material]
        new = exported.doc["materials"][exported.parts[0].material]
        self.assertEqual(new["pbrMetallicRoughness"], old["pbrMetallicRoughness"])
        self.assertEqual(new["extras"]["artpipe_surface_directions"], note)
        np.testing.assert_array_equal(np.asarray(glb_maps.read(result)[0]["maps"]["normal"]), texture)

    def test_phase_alignment_and_selection_preserve_detail(self):
        rng = np.random.default_rng(17)
        signal = cv2.GaussianBlur(rng.normal(size=(96,96)).astype(np.float32), (0,0), 1.15)
        more_oblique = detail.translate(signal,-2.25,1.5)
        support = np.ones(signal.shape,bool)
        shift = detail.patch_shift(signal,more_oblique,support,5.)
        self.assertIsNotNone(shift)
        np.testing.assert_allclose(shift,[2.25,-1.5],atol=.65)
        rgb = np.dstack([signal]*3)
        worse = np.dstack([more_oblique]*3)
        better = detail.Candidate(rgb,np.zeros_like(rgb),signal,np.ones(signal.shape,np.float32)*2,1.,None,None)
        poorer = detail.Candidate(worse,np.zeros_like(worse),more_oblique,np.ones(signal.shape,np.float32),1.,None,None)
        dominant, seen, normals, evidence = detail.join([better,poorer])
        averaged = detail.join([better,poorer],average=True)[0]
        self.assertLess(np.mean(np.abs(dominant-rgb)),np.mean(np.abs(averaged-rgb)))
        self.assertTrue(seen.all())
        self.assertFalse(evidence.any())
        self.assertFalse(normals.any())

    def test_relief_requires_detail_in_both_lights_and_a_changing_response(self):
        y,x = np.indices((112,112))
        mark = (.25*np.sin(x/2.1) * np.exp(-((x-56)**2+(y-56)**2)/900)).astype(np.float32)
        matte = np.full((112,112,3),.42,np.float32)
        a,b = (matte*np.exp(choice[...,None]) for choice in (mark,-mark))
        use = np.ones(mark.shape,bool)
        _, supported = detail.relief_evidence(a,b,matte,matte,use)
        self.assertGreater(supported.sum(),100)
        self.assertFalse(detail.relief_evidence(a,matte,matte,matte,use)[1].any())
        self.assertFalse(detail.relief_evidence(a,a,matte,matte,use)[1].any())

    def test_moving_glint_changes_normals_without_a_pigment_edge(self):
        y,x = np.indices((64,64))
        paint = np.broadcast_to([.37,.05,.042],(64,64,3)).astype(np.float32)
        glint = (np.abs(y-31)<2) & (x>5) & (x<58)
        bright = paint+.4*glint[...,None]
        area = np.ones(glint.shape,bool)
        active,other = detail.dielectric_glints(bright,paint,paint,paint,area)
        self.assertGreater(active.sum(),100)
        self.assertFalse(other.any())
        self.assertFalse(detail.dielectric_glints(bright,bright,paint,paint,area)[0].any())
        soft = detail.glint_gain(paint+.25*glint[...,None],paint)
        strong = detail.glint_gain(bright,paint)
        self.assertTrue(np.all(soft[glint] < strong[glint]))
        self.assertLess(float(strong.max()),1.)
        measurements = np.zeros((*glint.shape,3),np.float32)
        measurements[active] = [.25,.33,1.]
        sample = detail.Candidate(paint,paint,y,area,1.,None,None,glints=measurements)
        normals,support = detail.merge_normals(np.zeros((*glint.shape,2),np.float32),~area,[sample])
        np.testing.assert_array_equal(support,active)
        self.assertLessEqual(np.linalg.norm(normals,axis=2).max(),detail.GLINT_LIMIT+1e-6)
        self.assertGreater(np.linalg.norm(normals[active],axis=1).max(),detail.RELIEF_LIMIT)
        self.assertFalse(normals[~active].any())

    def test_pigment_wear_requires_a_novel_mark_in_both_lights(self):
        y,x = np.indices((72,72))
        red = np.broadcast_to([.43,.10,.06],(72,72,3)).astype(np.float32)
        chipped = red.copy()
        mark = ((x-39)/6)**2+((y-34)/3)**2 < 1
        chipped[mark] = [.19,.20,.22]
        usable = np.ones(mark.shape,bool)
        _,wear = detail.pigment_wear(chipped,chipped*.66,red,red*.66,usable)
        self.assertGreater(np.count_nonzero(wear & mark),20)
        self.assertFalse(detail.pigment_wear(chipped,red,red,red,usable)[1].any())
        self.assertFalse(detail.pigment_wear(chipped,chipped,chipped,chipped,usable)[1].any())

    def test_fine_structure_reports_registered_error_and_amplitude(self):
        rng = np.random.default_rng(17)
        target = .5 + .16*rng.normal(size=(96,96,3)).astype(np.float32)
        target = np.clip(target,0,1)
        mask = np.ones(target.shape[:2],bool)
        soft = detail.fine_score(target,cv2.GaussianBlur(target,(0,0),2.5),mask)
        exact = detail.fine_score(target,target,mask)
        self.assertEqual(exact["relative_energy"],100.)
        self.assertEqual(exact["band_error"],0.)
        self.assertLess(soft["relative_energy"],40.)
        self.assertGreater(soft["band_error"],50.)

    def test_grain_continuation_uses_same_material_samples(self):
        rng = np.random.default_rng(17)
        seed = cv2.GaussianBlur(rng.normal(0,.14,(96,96)).astype(np.float32),(0,0),1.)
        seen = np.zeros(seed.shape,bool)
        seen[:,:48] = True
        base = np.repeat((.4*np.exp(seed*seen))[...,None],3,axis=2)
        rgb = np.zeros_like(base)
        bank = []
        output, filled = detail.continue_grain(base,rgb,seen,np.ones(seen.shape,bool),17,bank)
        self.assertGreater(filled,0)
        self.assertTrue(bank)
        np.testing.assert_allclose(output[seen],0.)
        self.assertGreater(np.std(output[~seen]),.001)

    def test_reservation_keeps_both_lights_and_duplicate_camera_out_of_fit(self):
        d = sheet(self.folder)
        # A whole image matching the held-out crop must be reserved as well.
        d["views"].append({**d["details"][-1]["camera"], "name": "duplicate", "image": "rim.png"})
        (self.folder / "sheet_views.json").write_text(json.dumps(d))
        fit, val, test, whole, recipe = f.read_sheet(self.folder)
        self.assertEqual({v.name for v in val}, {"raised_045", "diagonal_135"})
        self.assertTrue({"duplicate", "rim (standard)", "rim (low side)", "raised_225"} <= {v.name for v in test})
        self.assertFalse({v.path for v in fit + val} & {v.path for v in test})
        self.assertEqual({v.low_side for v in fit if v.pair == "seam"}, {True, False})
        self.assertEqual(len(whole), 13)
        light = f.read_light(recipe, fit + test)
        crop = next(v for v in test if v.low_side)
        np.testing.assert_allclose(light.toward(crop), np.array([.96, 0., .28]) @ crop.frame()[0])
        np.testing.assert_allclose(light.sky, [.60, .6375, .675])
        self.assertIsNone(f.read_light(None, fit))

    def test_delivery_includes_every_camera_and_both_lights(self):
        sheet(self.folder)
        fit, val, test, whole, _ = f.read_sheet(self.folder, all_views=True)
        self.assertEqual(len(whole), 12)
        self.assertEqual(len(fit), 16)
        self.assertFalse(val or test)
        self.assertEqual({(v.pair,v.low_side) for v in fit if v.pair},
                         {(part,light) for part in ("seam","rim") for light in (False,True)})

    def test_sheet_reports_an_external_image_separately_from_a_duplicate_name(self):
        registration = self.folder / "registration"
        registration.mkdir()
        doc = sheet(registration)
        path = registration / "sheet_views.json"
        Image.new("RGBA", (96, 96)).save(self.folder / "outside.png")
        doc["views"][0]["image"] = "../outside.png"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "front.*outside.png.*resolves outside the sheet folder"):
            f.read_sheet(registration)
        doc["views"][0]["image"] = "front.png"
        doc["views"][1]["name"] = "front"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "duplicate sheet view 'front'"):
            f.read_sheet(registration)

    @unittest.skipUnless(os.environ.get("FITVIEWS_LLVM_TEST") == "1", "requires Mitsuba LLVM")
    def test_one_thread_llvm_renderer_loads_materials_and_renders(self):
        path = self.folder / "part.glb"
        part_glb(path, "#765333")
        sheet(self.folder)
        fit, _, _, _, recipe = f.read_sheet(self.folder)
        model = f.mesh.load(path)
        f.load_renderer(1, backend="llvm")
        light = f.read_light(recipe, fit)
        regions = f.get_regions(model)
        renderer = f.Renderer(model, regions, light, 64, 64, base_size=128)
        pigment = np.asarray(renderer.params[renderer.material_keys[0]["base_color"]])
        self.assertEqual(pigment.shape, (1, 1, 3))
        np.testing.assert_allclose(pigment, f.original_map(regions[0], "base_color", 1))
        renderer.pose(fit[0])
        self.assertIsNone(renderer.denoiser())
        result = np.asarray(renderer.photograph(1, renderer.denoiser()))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(result.max(), 0.1)

    def test_pigment_tint_cannot_cross_into_another_colour_family(self):
        image = np.empty((20,30,3),np.float32)
        image[:,:10] = [.6,.024,.03]
        image[:,10:20] = [.75,.65,.025]
        image[:,20:] = [.65,.63,.61]
        families = paint.families(image)
        self.assertTrue(paint.separated(families,np.ones(families.shape,bool),"body"))
        updated = paint.apply(image,{paint.NAMES.index("red"): np.array([.1,-.05,0.])})
        self.assertGreater(updated[8,5,0],image[8,5,0])
        np.testing.assert_array_equal(updated[:,10:],image[:,10:])
        self.assertFalse(paint.compatible(image[:,10:20], image[:,:10]).any())
        small_mark = np.broadcast_to(image[0,5],(80,80,3)).copy()
        small_mark[30:35,45:50] = image[0,12]
        classes = paint.families(small_mark)
        self.assertTrue(paint.separated(classes,np.ones(classes.shape,bool),"painted_shell"))

    def test_gate_keeps_the_source_when_colour_gets_worse(self):
        self.assertTrue(f.finish_gate({"before":6.7,"after":6.2})["accepted"])
        self.assertFalse(f.finish_gate({"before":6.7,"after":7.7})["accepted"])
        self.assertFalse(f.finish_gate({"before":6.7,"after":None})["accepted"])

    def test_gloss_coat_requires_repeated_directional_evidence(self):
        shot = {"pixels":900,"costs":[.26,.28,.27,.28,.28,.25,.20,.27,.29]}
        self.assertEqual(gloss.choose([shot],0.,0.),0)
        self.assertEqual(gloss.choose([shot,shot],0.,0.),6)
        self.assertEqual(gloss.choose([shot,shot],1.,0.),0)
        shot["absolute_error"] = [[.20,.20] for _ in gloss.BRACKETS]
        shot["absolute_error"][6] = [.20,.25]
        self.assertEqual(gloss.choose([shot,shot],0.,0.),0)

    def test_gloss_keeps_unresolved_narrow_reflections_out_of_broad_roughness(self):
        shot = {"pixels":900,"costs":[.26,.30,.29,.20,.28,.28,.28,.28,.29]}
        self.assertEqual(gloss.choose([shot,shot],0.,0.),3)
        shot["unresolved_glint_pixels"] = 50
        self.assertEqual(gloss.choose([shot,shot],0.,0.),0)

    def test_registered_transform_matches_sight_projection(self):
        sheet(self.folder)
        fit, val, test, *_ = f.read_sheet(self.folder)
        p = np.array([[.02, .01, -.015], [-.03, .04, .009]])
        for view in fit + val + test:
            axes, center, half = view.frame()
            pos = ((p - center) @ axes[:2].T) * [.5 / half, -.5 / half] + .5
            expected, _ = view.camera.project(from_glb(p))
            np.testing.assert_allclose(pos * view.camera.size[0], expected)

    def test_export_bakes_core_pbr_channels_and_preserves_mesh(self):
        src = self.folder / "input.glb"
        part_glb(src, "#883e26")
        source = f.mesh.load(src)
        groups = f.get_regions(source)
        pixels = {
            "base_color": Image.new("RGB", (64, 64), (40, 50, 80)),
            "orm": Image.new("RGB", (64, 64), (255, 100, 255)),
            "normal": Image.new("RGB", (64, 64), (128, 128, 255)),
        }
        target = self.folder / "fit.glb"
        before = src.read_bytes()
        f.save_model(source, groups, [pixels], [{"metallic": 1.}], target)
        self.assertEqual(src.read_bytes(), before)
        output = f.mesh.load(target)
        for a, b in zip(source.parts, output.parts):
            self.assertEqual(a.name, b.name)
            for key in ("pos", "tris", "normal", "uv"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        actual = glb_maps.read(target)[0]["maps"]
        self.assertEqual({key: image.getpixel((1,1)) for key, image in actual.items()},
                         {key: image.getpixel((1,1)) for key, image in pixels.items()})
        self.assertEqual(output.doc["materials"][0]["pbrMetallicRoughness"]["metallicFactor"], 1.)

    def test_constant_clearcoat_survives_export(self):
        src = self.folder / "input.glb"
        part_glb(src, "#883e26")
        plain = f.mesh.load(src)
        coat = {"clearcoatFactor": .6, "clearcoatRoughnessFactor": .2}
        plain.doc["extensionsUsed"] = [f.CLEARCOAT]
        plain.doc["materials"][0]["extensions"] = {f.CLEARCOAT: coat}
        buf = f.GLBuffer()
        buf.data = plain.blob
        buf.views = plain.doc["bufferViews"]
        buf.write(src, plain.doc)
        source = f.mesh.load(src)
        regions = f.get_regions(source)
        self.assertEqual(f.clearcoat(regions[0].material), (.6, .2))
        maps = {key: Image.new("RGB", (64, 64), rgb) for key, rgb in
                {"base_color": (210, 110, 90), "normal": (128, 128, 255), "orm": (255, 100, 255)}.items()}
        output = self.folder / "fit.glb"
        f.save_model(source, regions, [maps], [{"metallic": 0.}], output)
        fitted = f.mesh.load(output)
        self.assertEqual(fitted.doc["extensionsUsed"], [f.CLEARCOAT])
        self.assertEqual(fitted.doc["materials"][0]["extensions"][f.CLEARCOAT], coat)
        if os.environ.get("FITVIEWS_GPU_TEST") == "1":
            f.load_renderer(2)
            light = f.read_light(RECIPE, [])
            renderer = f.Renderer(fitted, f.get_regions(fitted), light, 64, 64)
            key = renderer.material_keys[0]["clearcoat"]
            self.assertAlmostEqual(float(np.asarray(renderer.params[key])[0]), .6)

    def test_explicit_tangent_rotation_and_handedness_round_trip(self):
        # The authored basis uses T=+Y and B=+X on an XY triangle.
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        normal = np.broadcast_to([0., 0., 1.], xyz.shape)
        part = f.mesh.Part(0, 0, 0, "triangle", xyz, normal, np.array([[0, 1, 2]]), xyz[:, :2], None)
        model = f.mesh.Model(self.folder / "unused.glb", {}, b"", [part])
        authored = np.broadcast_to([0., 1., 0., -1.], (3, 4))
        region = f.Region("triangle", "triangle", {}, {}, [0], "clamp", {0: authored})
        basis = f.tangent_frame(model, region, 8)
        values = np.broadcast_to([.2, .4, .89], (8, 8, 3))
        mitsuba = f.convert_normal_frame(values, basis)
        np.testing.assert_allclose(mitsuba, np.broadcast_to([.4, .2, .89], values.shape))
        np.testing.assert_allclose(f.convert_normal_frame(mitsuba, basis, export=True), values)

    def test_shape_export_preserves_triangle_order_and_rejects_inversion(self):
        src = self.folder / "input.glb"
        part_glb(src, "#883e26")
        source = f.mesh.load(src)
        p = source.parts[0]
        moved = p.pos + .0003 * p.normal
        target = self.folder / "deformed.glb"
        self.assertAlmostEqual(f.save_shape(source, {0: (moved, p.normal)}, target)[p.name], .3)
        output = f.mesh.load(target).parts[0]
        np.testing.assert_array_equal(p.tris, output.tris)
        np.testing.assert_allclose(output.pos, moved, atol=1e-8)
        inverted = p.pos * [-1, 1, 1]
        self.assertIsNone(f.save_shape(source, {0: (inverted, p.normal)}, self.folder / "inverted.glb"))

    @unittest.skipUnless(os.environ.get("FITVIEWS_GPU_TEST") == "1", "requires the installed CUDA renderer")
    def test_cuda_improves_held_out_tint_and_respects_shape_pins(self):
        f.load_renderer(2)
        sheet(self.folder)
        initial = self.folder / "input.glb"
        target = self.folder / "target.glb"
        part_glb(initial, "#a65743")
        part_glb(target, "#686c76")
        original = f.mesh.load(target)
        train, val, test, _, recipe = f.read_sheet(self.folder)
        light = f.read_light(recipe, train + val + test)
        renderer = f.Renderer(original, f.get_regions(original), light, 96, 64)
        camera = Sight.read({"at": [0,.02,0], "distance": .45, "size": 96,
                             "yaw": 19, "pitch": 15, "scale": 750, "pixel": [37,50]})
        renderer.pose(f.View("pinhole", target, camera, False))
        sample = np.array([[.25,.3], [.6,.7]], np.float32)
        ray, _ = renderer.sensors["pinhole"].sample_ray(0, 0, f.mi.Point2f(sample.T), f.mi.Point2f(0))
        _, wanted = camera.rays(sample * 96)
        np.testing.assert_allclose(np.asarray(ray.d).T, to_glb(wanted)*1000, atol=1e-6)
        for v in train + val + test:
            renderer.pose(v)
            mask = renderer.hits() >= 0
            img = f.rgb_image(f.display(renderer.render(32), light)).convert("RGBA")
            img.putalpha(Image.fromarray(np.uint8(mask) * 255))
            img.save(v.path)
        out = self.folder / "result"
        options = argparse.Namespace(model=initial, sheet=self.folder, out=out, threads=2, fit_px=96,
                                     map_px=64, detail_px=512, epochs=12, spp=8, eval_px=96, eval_spp=16,
                                     shape_mm=0, diagnostics=False)
        with redirect_stdout(io.StringIO()):
            f.run(options)
        report = json.loads((out / "report.json").read_text())
        before, after = (report["mean_delta_e76"][k] for k in ("before", "after"))
        self.assertLess(after, .85 * before)
        self.assertFalse(set(report["training"]) & set(report["held_out"]))
        self.assertTrue(report["finish_gate"]["accepted"])
        proof = self.folder / "rejected.json"
        for row in report["held_out"].values():
            row["after"]["mean_delta_e76"] = row["before"]["mean_delta_e76"] + 1
        report["mean_delta_e76"]["after"] = f.average(report["held_out"],"after")
        proof.write_text(json.dumps(report))
        delivery = self.folder / "delivery"
        options.out = delivery
        options.all_views = True
        options.qualification = proof
        with redirect_stdout(io.StringIO()):
            f.run(options)
        result = json.loads((delivery / "report.json").read_text())
        self.assertEqual(len(result["training"]),16)
        self.assertFalse(result["held_out"])
        self.assertIsNone(result["mean_delta_e76"])
        self.assertFalse(result["finish_gate"]["accepted"])
        self.assertEqual((delivery / "model.glb").read_bytes(), initial.read_bytes())
        p = original.parts[0]
        weight = np.linspace(0., 1., len(p.pos))
        shape = f.Deformation(p, weight, .0006)
        point, normals, _ = shape.apply(f.dr.full(f.mi.Float, 20, shape.control_count))
        move = np.linalg.norm(np.asarray(point).T - p.pos, axis=1)
        self.assertLessEqual(move.max(), .0006001)
        self.assertLess(np.max(move[shape.weight == 0]), 1e-8)
        self.assertTrue(np.isfinite(np.asarray(normals)).all())
        projective = f.Renderer(original, f.get_regions(original), light, 96, 64, projective=True)
        projective.pose(train[0])
        control = f.dr.zeros(f.mi.Float, shape.control_count)
        f.dr.enable_grad(control)
        point, normals, _ = shape.apply(control)
        projective.params.update({"part0.positions": f.mi.TensorXf(f.dr.ravel(point), shape=p.pos.shape),
                                  "part0.normals": f.mi.TensorXf(f.dr.ravel(normals), shape=p.pos.shape)})
        f.dr.backward(f.dr.mean(projective.render(4, gradient=True)).array)
        grad = np.asarray(f.dr.grad(control))
        self.assertTrue(np.isfinite(grad).all())
        self.assertGreater(np.max(np.abs(grad)), 1e-8)

    @unittest.skipUnless(os.environ.get("FITVIEWS_GPU_TEST") == "1", "requires the installed CUDA renderer")
    def test_unknown_light_reports_recovered_direction(self):
        f.load_renderer(2)
        sheet(self.folder)
        path = self.folder / "input.glb"
        part_glb(path, "#806040")
        model = f.mesh.load(path)
        regions = f.get_regions(model)
        train, *_ = f.read_sheet(self.folder)
        toward = np.array([0, np.sin(np.deg2rad(15)), np.cos(np.deg2rad(15))])
        actual = f.Light(toward, toward, 1.8, np.array([.41]*3), .2, 1., 3, False)
        renderer = f.Renderer(model, regions, actual, 96, 64)
        for v in train:
            renderer.pose(v)
            mask = renderer.hits() >= 0
            img = f.rgb_image(f.display(renderer.render(48), actual)).convert("RGBA")
            img.putalpha(Image.fromarray(np.uint8(mask) * 255))
            img.save(v.path)
        solved, note = f.estimate_light(model, regions, train)
        self.assertGreater(solved.direction @ toward, .87)
        self.assertAlmostEqual(solved.sun, actual.sun, delta=.35)
        self.assertIn(note["confidence"], ("low", "moderate"))
        self.assertIn("worst_single_camera_direction_change_deg", note)


if __name__ == "__main__":
    unittest.main()
