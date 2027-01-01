"""Tests for pigment, gloss and metalness recovered per surface point."""
import argparse
import io
import json
import math
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image
import torch

from test_fitviews import f, glb_maps, part_glb, sheet

surface = f.fitviews_surface
unwrap = f.fitviews_unwrap


def lab(*colours):
    return cv2.cvtColor(np.float32(colours)[None]/255, cv2.COLOR_RGB2Lab)[0]


def costs(matte, metal):
    return np.stack((np.full(len(surface.ROUGH), matte), np.full(len(surface.ROUGH), metal)))


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def test_solving_returns_the_colour_that_made_the_picture(self):
        base = torch.tensor([[.4, .2, .1], [.05, .06, .07]])
        light = [torch.full((2, 3), v) for v in (1.2, .05, .9, .03)]
        for metal in (0., 1.):
            picture = surface.predict(base, *light, metal)
            torch.testing.assert_close(surface.solve(picture, *light, metal), base)

    def test_shades_of_one_hue_share_their_metalness(self):
        light, dark = (170, 140, 80), (102, 84, 48)
        got = surface.metalness(lab(light, dark), [70, 30], [costs(.010, .007), costs(.0100, .0104)], 0., (.2, .2, .2))
        self.assertEqual([m for m, _ in got], [1., 1.])

    def test_rust_on_steel_keeps_its_own_metalness(self):
        steel, rust = (128, 130, 134), (110, 60, 38)
        got = surface.metalness(lab(steel, rust), [70, 30], [costs(.010, .007), costs(.004, .005)], 1., (.2, .2, .2))
        self.assertEqual([m for m, _ in got], [1., 0.])

    def test_input_finish_needs_clear_proof_only_in_its_own_hue(self):
        paint, steel = (150, 40, 35), (128, 130, 134)
        got = surface.metalness(lab(paint, steel), [60, 40], [costs(.0100, .0092), costs(.0100, .0092)], 0., (.3, .02, .02))
        self.assertEqual([m for m, _ in got], [0., 1.])

    def test_dark_wood_is_no_bare_metal(self):
        wood, hollow, steel = (120, 80, 55), (38, 22, 18), (128, 130, 134)
        proof = [costs(.004, .005), costs(.0014, .0006), costs(.010, .007)]
        got = surface.metalness(lab(wood, hollow, steel), [70, 20, 10], proof, 0., (.2, .1, .06))
        self.assertEqual([m for m, _ in got], [0., 0., 1.])

    def test_errors_of_nothing_prove_no_metal(self):
        got = surface.metalness(lab((150, 110, 70)), [100], [costs(2e-5, 1e-6)], 0., (.1, .1, .1))
        self.assertEqual(got[0][0], 0.)

    def test_undecided_metalness_follows_the_input(self):
        for prior, wanted in ((.7, 1.), (.1, 0.)):
            got = surface.metalness(lab((90, 90, 90)), [100], [costs(.01, .01)], prior, (.1, .1, .1))
            self.assertEqual(got[0], (wanted, "input kept, the light does not disprove it"))

    def test_carried_colour_stays_on_its_side_of_a_thin_wall(self):
        points = torch.tensor([[0., 0., 0.], [.1, 0., 0.], [0., 0., -.1]])
        normals = torch.tensor([[0., 0., 1.], [0., 0., 1.], [0., 0., -1.]])
        tone = torch.tensor([[-1., -2., -3.], [0., 0., 0.], [0., 0., 0.]])
        top, base = surface.carry(points, normals, tone, torch.tensor([[1.], [0.], [0.]]), 1.)
        torch.testing.assert_close(top[1]/base[1], tone[0])
        self.assertEqual(float(base[2]), 0.)

    def test_named_pictures_stay_out_of_the_fit(self):
        sheet(self.folder)
        train, validation, test, *_ = f.read_sheet(self.folder, hold_out=("back", "seam"))
        names = {v.name for v in test}
        self.assertEqual(names, {"back", "seam (standard)", "seam (low side)"})
        self.assertFalse(names & {v.name for v in train+validation})
        with self.assertRaises(ValueError):
            f.read_sheet(self.folder, hold_out=("no such picture",))

    def test_gate_refuses_a_fit_that_loses_colour_marks(self):
        def row(error, placed):
            return {"mean_delta_e76": error, "colour_pattern": {"placed_colour": placed, "colour_spread": placed}}
        rows = {"a": {"before": row(5., 80.), "after": row(4., 40.)}}
        self.assertEqual(f.average_pattern(rows, "after")["placed_colour"], 40.)
        self.assertFalse(f.finish_gate({"before": 5., "after": 4.}, rows=rows)["accepted"])
        rows["a"]["after"] = row(4., 79.)
        self.assertTrue(f.finish_gate({"before": 5., "after": 4.}, rows=rows)["accepted"])

    def test_gate_without_a_recorded_light_judges_the_mean_error_only(self):
        def row(error, placed):
            return {"mean_delta_e76": error, "colour_pattern": {"placed_colour": placed, "colour_spread": placed}}
        rows = {"a": {"before": row(8., 80.), "after": row(3., 40.)}, "b": {"before": row(2., 80.), "after": row(3., 80.)}}
        scores = {"before": 5., "after": 3.}
        self.assertFalse(f.finish_gate(scores, rows=rows)["accepted"])
        self.assertTrue(f.finish_gate(scores, rows=rows, recorded_light=False)["accepted"])
        self.assertFalse(f.finish_gate({"before": 3., "after": 5.}, rows=rows, recorded_light=False)["accepted"])

    @staticmethod
    def fine(error, contrast, band):
        return {"mean_delta_e76": error, "fine_structure": {"registered_contrast": contrast, "band_error": band, "relative_energy": 100.}}

    def test_contrast_that_was_mostly_wrong_is_no_loss(self):
        fine = self.fine
        for after, accepted in ((fine(1.5, 92.8, 35.7), True),      # the fine bands come much closer to the picture
                                (fine(1.5, 0., 100.), False),       # one flat colour
                                (fine(1.5, 92.8, 104.), False)):    # less contrast and no closer
            with self.subTest(after=after):
                rows = {"a": {"before": fine(41., 117.5, 105.3), "after": after}}
                self.assertEqual(f.finish_gate({"before": 41., "after": 1.5}, rows=rows)["accepted"], accepted)

    def test_mean_loss_counts_contrast_up_to_the_reference_only(self):
        rows = {"a": {"before": self.fine(9., 140., 90.), "after": self.fine(7., 121., 90.)}}
        self.assertTrue(f.finish_gate({"before": 9., "after": 7.}, rows=rows)["accepted"])

    def test_refused_surface_fit_falls_back_to_the_best_fitted_finish(self):
        fine = self.fine
        source, flat, plain = fine(40., 100., 90.), fine(4., 60., 95.), fine(26., 62., 95.)
        rows = {"surface": {"a": {"before": source, "after": flat}}, "materials": {"a": {"before": source, "after": plain}}}
        self.assertEqual(f.choose_finish({"surface": rows["surface"]})["finish"], "input")
        chosen = f.choose_finish(rows)
        self.assertEqual((chosen["finish"], chosen["accepted"]), ("surface", True))
        rows["surface"]["a"]["after"] = fine(4., 20., 99.)
        self.assertEqual(f.choose_finish(rows)["finish"], "materials")
        rows["materials"]["a"]["after"] = fine(41., 90., 95.)
        self.assertEqual(f.choose_finish(rows)["finish"], "input")
        rows["surface"]["a"]["after"] = fine(4., 99., 90.)
        self.assertEqual(f.choose_finish(rows)["finish"], "surface")

    def test_gate_refuses_a_material_regression_hidden_by_the_mean(self):
        rows = {"good": {"before": {"mean_delta_e76": 8.}, "after": {"mean_delta_e76": 3.}},
                "worse": {"before": {"mean_delta_e76": 2.}, "after": {"mean_delta_e76": 3.}}}
        result = f.finish_gate({"before": 5., "after": 3.}, rows=rows)
        self.assertFalse(result["accepted"])
        self.assertIn("worse", result["reason"])

    def test_reproject_respects_clamped_texture_edges(self):
        chart = SimpleNamespace(parts=torch.tensor([0]), size=2, region=SimpleNamespace(wrap="clamp"),
                                image=lambda values: values.T.reshape(-1, 2, 2))
        shot = SimpleNamespace(owner=torch.zeros((1, 2), dtype=torch.int64), ref=torch.zeros(3, 1, 2),
                               uv=torch.tensor([[[0., 1.]], [[.25, .25]]]))
        values = torch.tensor([[.2], [.8], [.2], [.8]])
        result, coverage = surface.reproject([chart], shot, [(values, torch.ones_like(values))])
        torch.testing.assert_close(coverage, torch.ones_like(coverage))
        torch.testing.assert_close(result, torch.tensor([[[.2, .8]]]))

    def test_report_names_what_got_worse_than_an_earlier_model(self):
        def row(error, contrast, placed):
            return {"mean_delta_e76": error, "fine_structure": {"registered_contrast": contrast},
                    "colour_pattern": {"placed_colour": placed}}
        self.assertEqual(f.worse({"a": {"earlier": row(2., 104., 90.), "fit": row(1.5, 99., 91.)}}), [])
        self.assertEqual(f.worse({"a": {"earlier": row(2., 91., 90.), "fit": row(1.5, 78., 91.)}}),
                         ["a: fine contrast 91 to 78 %"])
        self.assertEqual(len(f.worse({"a": {"earlier": row(2., 91., 90.), "fit": row(2.5, 91., 60.)}})), 2)

    def test_known_blur_is_undone_without_gain_on_plain_colour(self):
        x = torch.arange(64.)
        wave = torch.sin(x*2*np.pi/5)[None, None].expand(1, 64, 64)
        weight = torch.ones(1, 64, 64)
        # The blur of two linear interpolations of one pixel and of the pixel filter.
        blurred = surface.gauss(wave, math.sqrt(surface.PIXEL**2+1/3))
        again = surface.sharpened(blurred, weight, 1.)
        middle = (slice(None), slice(8, -8), slice(8, -8))
        self.assertGreater(float(again[middle].abs().max()), 1.2*float(blurred[middle].abs().max()))
        self.assertLess(float(again[middle].abs().max()), 1.)
        torch.testing.assert_close(surface.sharpened(weight*.4, weight, 1.), weight*.4)

    def test_shade_without_a_clear_gloss_follows_its_sibling(self):
        clear = np.array([14., 15.5, 24., 33., 30., 35.])
        vague = np.array([92., 104., 110., 99., 83., 94.])
        joint = surface.supported(0, [vague, clear], [11., 89.], [0, 1])
        self.assertLess(surface.finest(joint), .2)
        # A shade that speaks clearly keeps its own gloss.
        own = np.array([40., 36., 30., 20., 5., 9.])
        self.assertGreater(surface.finest(surface.supported(0, [own, clear], [11., 89.], [0, 1])), .6)
        self.assertIn(1, surface.shades([[44., 18., 38.], [50., 11., 29.]])[0])
        # Mirrored in itself it may also come out as bright as the open metal, only stronger in hue.
        self.assertIn(1, surface.shades([[54.8, 7.6, 45.2], [54.2, 2.7, 35.9]])[0])
        self.assertEqual(surface.shades([[50., 0., 0.], [45., 40., 30.]])[0], [0])

    def test_colour_maps_are_loaded_as_fine_as_the_cameras_see(self):
        sheet(self.folder)
        views = f.read_sheet(self.folder, all_views=True)[0][:1]
        part_glb(self.folder / "part.glb", "#808080")
        model = f.mesh.load(self.folder / "part.glb")
        regions = f.get_regions(model)
        coarse, fine = (f.map_sides(model, regions, views, 4096, size)[0] for size in (256, 2048))
        self.assertEqual(fine, 8*coarse)
        for p in model.parts:
            p.pos = p.pos+np.float32([50., 0., 0.])
        self.assertEqual(f.map_sides(model, regions, views, 4096, 2048)[0], 256)

    def turned(self, seen, metal=1., hidden=False):
        """A turned part before eight cameras: what each of them takes for its colour is `seen(turn, height, across)`."""
        turn, height = (v.ravel() for v in np.meshgrid(np.linspace(0, 2*np.pi, 360, endpoint=False), np.linspace(0, .1, 60)))
        normal = np.stack((np.sin(turn), 0*turn, np.cos(turn)), 1)
        sheet = SimpleNamespace(point=surface.tensor(.03*normal+np.c_[0*turn, height, 0*turn], "cpu"),
                                normal=surface.tensor(normal, "cpu"))
        looks = surface.Looks("cpu", "cpu")
        for k in range(8):
            at = k*np.pi/4
            axes = np.float32([[np.cos(at), 0, -np.sin(at)], [0, 1, 0], [np.sin(at), 0, np.cos(at)]])
            view = SimpleNamespace(frame=lambda axes=axes: (axes, None, None), low_side=False,
                                   camera=SimpleNamespace(scale=1.))
            facing = normal @ axes[2]
            keep = np.flatnonzero((facing > .2) & ~(hidden & (height > .05)))
            colour = np.repeat(seen(turn[keep], height[keep], normal[keep] @ axes[0])[:, None], 3, 1)
            looks.add(torch.as_tensor(keep), *(surface.tensor(v, "cpu") for v in (colour, colour, facing[keep, None]**4)),
                      shot=SimpleNamespace(view=view))
        mirror, metal = metal > .5, torch.full((len(turn), 1), metal)
        if hidden:
            metal[height <= .05] = 0.
        shares = surface.same_side(looks, metal)
        low, total = torch.zeros(len(turn), 3), torch.zeros(len(turn), 1)
        for (keep, _, broad, trust, view), share in zip(looks, shares):
            say = surface.vote(trust, metal[keep], view)*share
            low[keep] += say*broad
            total[keep] += say
        low = low/total.clamp_min(1e-6)
        joined = low-surface.reflection(sheet, looks, metal, low, shares, mirror=mirror)
        return tuple(v[:, 0].view(60, 360).numpy() for v in (low, joined))

    def test_reflection_that_moves_with_the_camera_leaves_no_ring(self):
        def seen(turn, height, across):
            return .25*np.cos(9*across)*(height > .05)-1
        for metal in (1., 0.):
            before, after = self.turned(seen, metal)
            self.assertGreater(before[45].std(), .03)
            self.assertLess(after.std(1).max(), .25*before[45].std())

    def test_stain_that_stays_on_the_surface_is_no_reflection(self):
        def seen(turn, height, across):
            return -.8*((np.abs(turn-2) < .3) | (np.abs(turn-4.4) < .15))*(np.abs(height-.05) < .02)-1
        for metal in (1., 0.):
            before, after = self.turned(seen, metal)
            np.testing.assert_allclose(after, before, atol=.03)

    def test_metal_that_no_picture_shows_is_left_alone(self):
        before, after = self.turned(lambda turn, height, across: across-1, hidden=True)
        np.testing.assert_array_equal(after, before)

    def test_painted_pattern_is_no_reflection(self):
        def seen(turn, height, across):
            uneven = .1*np.sin(40*turn+50*across)
            return -.8*(np.sin(5*turn+80*height) > .3)+uneven-1
        before, after = self.turned(seen, 0.)
        np.testing.assert_allclose(after, before, atol=.03)

    def test_pictures_from_one_side_share_one_vote(self):
        looks = surface.Looks("cpu", "cpu")
        for axis in ((0, 0, 1), (.1, 0, 1), (1, 0, 0)):
            view = SimpleNamespace(frame=lambda axis=axis: (np.float32([[0]*3, [0, 1, 0], axis]), None, None), low_side=False)
            looks.add(torch.arange(2), *(torch.ones(2, k) for k in (3, 3, 1)), shot=SimpleNamespace(view=view))
        self.assertEqual([float(torch.as_tensor(s).mean()) for s in surface.same_side(looks, torch.ones(2, 1))], [.5, .5, 1.])

    def test_close_picture_of_a_mirror_image_lends_no_marks(self):
        n = 400
        mark = .05*np.sin(np.arange(n))
        mirrored = np.where(np.arange(n) < 200, -.7, 0.)
        said = []
        for scale, trust, off, fine in ((1., .9, 0., mark), (1., .3, 0., mark), (14., .05, mirrored, mark+mirrored/4)):
            view = SimpleNamespace(frame=lambda k=len(said): (np.eye(3, dtype=np.float32)[[k, (k+1) % 3, (k+2) % 3]], None, None),
                                   low_side=False, camera=SimpleNamespace(scale=scale))
            broad = np.repeat((off-1+np.zeros(n))[:, None], 3, 1)
            said.append((SimpleNamespace(view=view), (torch.arange(n), surface.tensor(broad+fine[:, None], "cpu"),
                                                      surface.tensor(broad, "cpu"), torch.full((n, 1), trust))))
        sheet = SimpleNamespace(point=torch.rand(n, 3), normal=torch.zeros(n, 3), seen=lambda i: (torch.arange(n), None))
        shots = type("Shots", (list,), {"home": "cpu", "get": lambda self, i: self[i]})(shot for shot, _ in said)
        with mock.patch.object(surface, "look", lambda sheet, shot, *a: next(v for s, v in said if s is shot)):
            low, detail, *_ = surface.combine(sheet, shots, torch.ones(n, 1), torch.full((n, 1), .1), 1., None)
        np.testing.assert_allclose(low[:, 0], -1, atol=.02)
        np.testing.assert_allclose(detail[:, 0], mark, atol=.01)

    def test_slanted_view_alone_shifts_no_tone_but_shows_strong_marks(self):
        n = 3000
        tone = np.full(n, .5)
        tone[1000:2000] = .42                   # a shade that only a slanted picture shows
        tone[2000:] = .1                        # and a dark mark
        rows = np.repeat(np.log(tone)[:, None], 3, 1)
        sheet = SimpleNamespace(point=surface.tensor(np.c_[np.arange(n), 0*tone, 0*tone], "cpu"),
                                normal=surface.tensor(np.tile([0, 0, 1.], (n, 1)), "cpu"))
        trust = surface.tensor(np.where(np.arange(n) < 1000, .9, .005)[:, None], "cpu")
        centres = lab([188]*3, [89]*3)          # the same two tones as sRGB
        looks = [surface.tensor(rows, "cpu"), torch.zeros(n, 3), trust, torch.ones(n, 1), torch.full((n, 1), .02)]
        value, *_ = surface.complete(sheet, looks, None, centres, .01, torch.zeros(n, 1), torch.ones(n, 1))
        got = torch.exp(value[:, 0]).numpy()
        self.assertGreater(got[1000:2000].mean(), .47)
        self.assertLess(got[2000:].mean(), .2)

    def test_steep_slope_is_no_jump_in_depth(self):
        x = np.broadcast_to(np.arange(40.), (40, 40)).copy()
        self.assertFalse(surface.broken(5*x, 1.)[2:-2, 2:-2].any())
        x[:, 20:] += 6
        jump = surface.broken(5*x, 4.)[2:-2, 2:-2]
        self.assertTrue(jump[:, 17:19].all())
        self.assertFalse(jump[:, :16].any())

    def test_stretched_and_doubled_layouts_are_found(self):
        xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        normal = np.broadcast_to([0., 0., 1.], xyz.shape)
        tris = np.array([[0, 1, 2], [0, 2, 3]])

        def quality(uv, tris=tris):
            return unwrap.layout_quality([f.mesh.Part(0, 0, 0, "plate", xyz, normal, tris, uv, None)])
        self.assertFalse(unwrap.poor(quality(xyz[:, :2])))
        self.assertTrue(unwrap.poor(quality(xyz[:, :2]*[1., .05])))
        folded = xyz[:, :2].copy()
        folded[3] = [1., 0.]
        self.assertGreater(quality(folded)["overlap_share"], .9)
        # One sliver takes the picture and leaves a corner of it to the surface itself.
        points = np.concatenate((xyz, [[0., 0., 1.], [1., 0., 1.], [0., 1e-5, 1.]]))
        corner = np.concatenate((xyz[:, :2]*.1, [[.9, 1.], [1., .9], [1., 1.]]))
        waste = unwrap.layout_quality([f.mesh.Part(0, 0, 0, "plate", points, np.broadcast_to([0., 0., 1.], points.shape),
                                                   np.concatenate((tris, [[4, 5, 6]])), corner, None)])
        self.assertLess(waste["used_share"], .05)
        self.assertTrue(unwrap.poor(waste))

    def test_triangles_on_each_other_in_a_layout_get_room_of_their_own(self):
        # A ribbon wound two and a half times, laid flat by looking at it from one side, and a plate on top of it.
        turn = np.linspace(0, 5*np.pi, 101)
        radius = 1+turn/20
        rim = np.stack((radius*np.cos(turn), np.zeros_like(turn), radius*np.sin(turn)), 1)
        xyz = np.concatenate((rim, rim+[0, 1, 0]))
        low = np.arange(100)
        tris = np.concatenate((np.stack((low, low+1, low+101), 1), np.stack((low+1, low+102, low+101), 1)))
        xyz, tris = np.concatenate((xyz, [[-1, 0, 9], [1, 0, 9], [0, 1, 9]])), np.concatenate((tris, [[202, 203, 204]]))
        points, uv = xyz[tris], xyz[tris][..., :2]/4+.5
        self.assertGreater(unwrap.covering(uv, 512).nnz, 0)
        made = unwrap.separated(uv, points)
        self.assertEqual(unwrap.covering(made, 2048).nnz, 0)
        self.assertGreaterEqual(made.min(), 0)
        self.assertLessEqual(made.max(), 1)
        # Every triangle keeps its form, all at one scale, and the winding stays in a few long sheets.
        before, after = (x-x[:, :1] for x in (uv, made))
        scale = np.abs(after).max()/np.abs(before).max()
        np.testing.assert_allclose(after, before*scale, atol=1e-5)
        sheets = unwrap.connected_components(unwrap.sharing(points, made), directed=False)[0]
        self.assertLessEqual(sheets, 8)
        clean = xyz[:3][None, :, :2]/4+.5
        np.testing.assert_allclose(unwrap.separated(clean, xyz[:3][None]), clean, atol=1e-6)

    def test_small_layout_fills_its_picture_and_keeps_colour_and_shape(self):
        bare, painted = self.folder / "bare.glb", self.folder / "painted.glb"
        part_glb(bare, "#808080")
        model = f.mesh.load(bare)
        ramp = np.zeros((256, 256, 3), np.uint8)
        ramp[..., 0], ramp[..., 1] = np.arange(256)[None], np.arange(256)[:, None]
        glb_maps.replace(bare, {0: {"base_color": Image.fromarray(ramp)}}, painted)
        model = f.mesh.load(painted)
        for part in model.parts:
            part.uv = part.uv*.3+.1
        made, report = unwrap.improve(model, f.get_regions(model), self.folder / "layout.glb")
        self.assertEqual(next(iter(report.values()))["layout"], "same, enlarged")
        after = f.mesh.load(made)
        region = f.get_regions(after)[0]
        for old, new in zip(model.parts, after.parts):
            np.testing.assert_array_equal(old.pos[old.tris], new.pos[new.tris])
            np.testing.assert_array_equal(old.normal[old.tris], new.normal[new.tris])
            self.assertGreater(np.ptp(new.uv, axis=0).max(), .9)
            middle = new.uv[new.tris].mean(1)
            image = np.asarray(region.maps["base_color"].convert("RGB"))
            row, col = (np.clip((middle[:, k]*len(image)).astype(int), 0, len(image)-1) for k in (1, 0))
            wanted = old.uv[old.tris].mean(1)*255
            np.testing.assert_allclose(image[row, col, :2], wanted, atol=6)

    @unittest.skipUnless(os.environ.get("FITVIEWS_GPU_TEST") == "1", "requires the installed CUDA renderer")
    def test_rust_patches_on_metal_arrive_in_unseen_cameras(self):
        size = 256
        bare, worn = self.folder / "bare.glb", self.folder / "worn.glb"
        part_glb(bare, "#808080")
        rng = np.random.default_rng(5)
        noise = cv2.GaussianBlur(rng.random((512, 512)).astype(np.float32), (0, 0), 14)
        rust = noise > np.quantile(noise, .65)
        base = np.where(rust[..., None], [104, 52, 30], [150, 152, 156]).astype(np.uint8)
        orm = np.where(rust[..., None], [255, 215, 0], [255, 95, 255]).astype(np.uint8)
        glb_maps.replace(bare, {0: {"base_color": Image.fromarray(base), "orm": Image.fromarray(orm)}}, worn)
        sheet(self.folder, size)
        f.load_renderer(1)
        train, validation, test, _, recipe = f.read_sheet(self.folder)
        light = f.read_light(recipe, train+validation+test)
        model = f.mesh.load(worn)
        renderer = f.Renderer(model, f.get_regions(model), light, size, 512, base_size=512)
        for v in train+validation+test:
            renderer.pose(v)
            mask = renderer.hits() >= 0
            img = f.rgb_image(f.display(renderer.render(48), light)).convert("RGBA")
            img.putalpha(Image.fromarray(np.uint8(mask)*255))
            img.save(v.path)
        out = self.folder / "result"
        options = argparse.Namespace(model=bare, sheet=self.folder, out=out, threads=1, fit_px=96, map_px=64,
                                     detail_px=1024, epochs=3, spp=8, eval_px=size, eval_spp=16, shape_mm=0,
                                     diagnostics=False, hold_out=["diagonal_225", "raised_045"])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            f.run(options)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(set(report["held_out"]), {"diagonal_225", "raised_045"})
        self.assertTrue(report["finish_gate"]["accepted"], report["finish_gate"])
        self.assertLess(report["mean_delta_e76"]["after"], .5*report["mean_delta_e76"]["before"])
        self.assertGreater(report["colour_pattern"]["after"]["placed_colour"], 70)
        finishes = next(iter(report["materials"].values()))["finishes"]
        steel, red = (sorted(finishes, key=lambda c: c["lab"][1])[k] for k in (0, -1))
        self.assertEqual((steel["metallic"], red["metallic"]), (1., 0.))
        self.assertGreater(red["roughness"], steel["roughness"]+.1)


if __name__ == "__main__":
    unittest.main()
