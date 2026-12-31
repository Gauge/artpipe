"""Measurements on known silhouettes and local geometry without a renderer or weights."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
from capabilities.machine import measure, parts, reading, sheet, train, wheels
from capabilities.machine.solids import ring
from capabilities.machine_read import plan
import art_config
import user_extensions


class MechanicalReading(unittest.TestCase):
    def test_vision_is_required_for_discovery_and_optional_for_circular_inventory(self):
        with TemporaryDirectory() as home:
            cfg = art_config.load(home=Path(home), env={})
            step = {"id": "read", "kind": "machine_read"}
            issue, = user_extensions.job_requirements([step], cfg)
            self.assertEqual((issue["step"], issue["key"]), ("read", "roles.vision"))
            self.assertIn("./art config --set roles.vision=NAME", issue["set"])
            self.assertIn("endpoints.NAME.model=MODEL", issue["set"])
            self.assertEqual(user_extensions.job_requirements([{**step, "layout": "inventory"}], cfg), [])
            named = {**step, "layout": "inventory", "names": True}
            self.assertEqual(user_extensions.job_requirements([named], cfg), [issue])
            art_config.store(["roles.vision=eye", "endpoints.eye.type=openai",
                              f"endpoints.eye.url={cfg.endpoint('comfy')['url']}",
                              "endpoints.eye.model=picture-reader", "endpoints.eye.metered=false"],
                             home=Path(home), env={})
            cfg = art_config.load(home=Path(home), env={})
            self.assertEqual(user_extensions.job_requirements([step, named], cfg), [])

    def test_tooth_count_from_pixels_not_spec(self):
        for n in (8, 18, 32, 64):
            with self.subTest(teeth=n):
                image = np.zeros((512, 512), np.uint8)
                outline = wheels.involute(n, 300/n)
                cv2.fillPoly(image, [np.rint(256+outline).astype("int32")], 225)
                spectrum = measure.tooth_peaks(measure.polar(image, (256, 256), 196))
                self.assertEqual(spectrum[0][1], n)
                self.assertLess(abs(spectrum[0][0]-150), 4)
        self.assertFalse(measure.tooth_peaks(measure.polar(image*0, (256, 256), 196)))

    def test_regular_bolts_and_outlier(self):
        rows = [dict(id=f"b{i}", center=xy, rings=[3]) for i, xy in enumerate(ring(50, 8, (114, 90)))]
        fit = measure.bolt_circles(rows)[0]
        np.testing.assert_allclose(fit["center"], [114, 90])
        self.assertEqual((fit["radius"], fit["observed"], fit["count"]), (50, 8, 8))
        rows[2]["center"] += [8, 11]
        self.assertEqual(measure.bolt_circles(rows)[0]["observed"], 7)
        self.assertFalse(measure.bolt_circles(rows[:3]))

    def test_rim_and_concentric_cut(self):
        mask = np.zeros((220, 220), np.uint8)
        cv2.circle(mask, (110, 120), 91, 1, -1)
        cv2.circle(mask, (110, 120), 18, 0, -1)
        mask[:43, 106:114] = 1
        fit = measure.rim(mask)
        np.testing.assert_allclose(fit["center"], [110, 120], atol=1)
        self.assertAlmostEqual(fit["radius"], 91, delta=1)
        self.assertEqual(len(measure.profiles(mask)[0]["windows"]), 1)

    def test_mask_binding_and_edits(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            source = np.full((200, 260, 4), 0, np.uint8)
            source[35:136, 55:156] = [170, 110, 25, 255]
            Image.fromarray(source).save(root / "test.png")
            Image.fromarray(source[:, :, 3]).save(root / "hub.png")
            edits = dict(hub=dict(center=[100, 80], radius=49, teeth=40, kind="gear"))
            reading.inventory(root/"test.png", root/"read", edits, root)
            data = json.loads((root/"read/parts.json").read_text())
            part = next(p for p in data["parts"] if p["id"] == "hub")
            self.assertEqual(part["box"], [55, 35, 156, 136])
            self.assertEqual(part["mask_method"], "segment")
            self.assertEqual(part["teeth"], 40)
            with self.assertRaises(ValueError):
                plan.validate({"edits": {"../bad": {"radius": 3}}})

    def test_corresponding_vertices_in_moving_spring(self):
        def spring(length):
            return parts.build(dict(kind="spring", shape=dict(length=length, wire=.5, radius=3, turns=5)))

        a, f = spring(15)
        b, g = spring(21)
        np.testing.assert_array_equal(f, g)
        # The centre of each wire cross-section follows the same helix.
        np.testing.assert_allclose(a.reshape(-1, 12, 3).mean(1)[:, :2],
                                   b.reshape(-1, 12, 3).mean(1)[:, :2], atol=1e-8)
        self.assertAlmostEqual(np.ptp(b[:, 2])-np.ptp(a[:, 2]), 6, delta=.05)
        edges = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        self.assertTrue((np.unique(edges, axis=0, return_counts=True)[1] == 2).all())
        with self.assertRaises(ValueError):
            spring(4)

    def test_tooth_phase_and_backlash(self):
        profile = wheels.involute(24, 2)
        radii = np.linalg.norm(profile, axis=1)
        self.assertAlmostEqual(max(radii), 26)
        self.assertAlmostEqual(min(radii), 21.5)
        self.assertGreater(profile[np.argmin(abs(profile[:, 1]))][0], 25.9)
        with self.assertRaises(ValueError):
            wheels.involute(24, 2, backlash=20)

    def test_pairs_preserve_measured_axes(self):
        def pivot(i, center, radius, teeth):
            x, y = center
            return dict(id=f"p{i}", center=center, kind="gear", material="steel", teeth=teeth,
                        radius=radius, measured=dict(hub=4, rings=[4]), mask=f"p{i}.png",
                        box=[x-radius, y-radius, x+radius, y+radius])

        rows = [pivot(0, [50, 60], 30, 20), pivot(1, [126, 60], 45, 30), pivot(2, [50, 148], 18, 12)]
        result = train.train(dict(parts=rows, frame=None, size_px=[200, 180], mask="mask.png"), 150)
        lookup = {p["id"]: p for p in result["parts"]}
        self.assertEqual(len(lookup), len(result["parts"]))
        links = [k for k in result["links"] if k["type"] == "gear"]
        self.assertEqual(len(links), 2)
        for link in links:
            a, b = [lookup[link[side]] for side in ("a", "b")]
            self.assertEqual(a["shape"]["module"], b["shape"]["module"])
            self.assertAlmostEqual(np.linalg.norm(np.subtract(a["at"], b["at"])),
                                   link["module"]*sum(link["teeth"])/2)
        rows[2]["center"] = rows[0]["center"]
        with self.assertRaisesRegex(ValueError, "compound shaft"):
            train.train(dict(parts=rows, frame=None, size_px=[200, 180], mask="mask.png"), 150)

    def test_depth_buffer_clips_and_orders_triangles(self):
        triangle = np.array([[-2, 0, -1], [2, 0, -1], [0, 0, 2]], float)
        def item(y, color):
            return (triangle + [0, y, 0], np.array([[0, 1, 2]]),
                    dict(color=color, metallic=0, roughness=1), np.zeros(3))

        front, rear = item(-1, "#DD0000"), item(1, "#0000DD")
        for objects in ([front, rear], [rear, front]):
            image = sheet._render(objects, 0, 0, 64)
            red, _, blue = image.getpixel((32, 32))
            self.assertGreater(red, blue)

    def test_discovery_requires_agreement_from_different_passes(self):
        from capabilities.machine import look
        left = [50, 30, 200, 300]
        right = [800, 30, 950, 300]
        row = dict(kind="column", name="outer", boxes=[left, right], count=2)
        replies = [[row, row], {"parts": [dict(row, boxes=[right, left], name="support")]},
                   [dict(row, boxes=[left], kind="invalid")]]
        found = look.vote(replies, (200, 100))
        self.assertEqual(len(found), 2)
        self.assertEqual({tuple(p["box"]) for p in found}, {(10, 3, 40, 30), (160, 3, 190, 30)})
        self.assertEqual([p["votes"] for p in found], [2, 2])
        with self.assertRaisesRegex(ValueError, "no part agreed"):
            look.vote([[row, row], [], []], (200, 100))
        self.assertEqual(len(look.views(Image.new("RGB", (400, 200)))), 5)

    def test_visible_ownership_is_disjoint_and_preserves_holes(self):
        from capabilities.machine import mark
        entries = [dict(id="a", kind="plate", name="rear", front=0, count=1), dict(id="b", kind="plate", name="front", front=1, count=1)]
        subject = np.ones((90, 110), bool)
        subject[40:50, 70:80] = False
        masks = dict(a=subject.copy(), b=np.zeros_like(subject))
        masks["b"][10:60, 55:90] = True
        masks["a"][:, :15] = False
        with TemporaryDirectory() as root:
            result = mark.review(Image.new("RGB", (110, 90)), subject, entries, masks, root)
            a, b = [np.asarray(Image.open(Path(root)/p["mask"])) > 127 for p in result["parts"]]
            self.assertFalse((a & b).any())
            self.assertTrue(b[25, 73])
            self.assertFalse(((a | b) & ~subject).any())
            self.assertFalse(result["coverage_pass"])
            self.assertEqual(result["unassigned"][0]["box"][0], 0)
            self.assertEqual(json.loads((Path(root)/"parts.json").read_text()), result)

    def test_gap_cannot_duplicate_known_parts(self):
        from capabilities.machine import look
        box = [0, 0, 1000, 1000]
        row = dict(name="upper", kind="plate", boxes=[box])
        replies = [[row], [row], []]
        area = np.zeros((200, 220), bool)
        area[30:130, 32:132] = True
        found = look.additions(replies, area, [], (32, 30, 132, 130))
        self.assertEqual(found[0]["box"], [32, 30, 132, 130])
        self.assertFalse(look.additions(replies, area, found, (32, 30, 132, 130)))
        area[30:129] = False
        self.assertFalse(look.additions(replies, area, [], (32, 30, 132, 130)))

    def test_repeated_group_can_refuse_a_fragment(self):
        from capabilities.machine import mark
        entries = [dict(id=f"p{i}", kind="bolt/nut", count=5) for i in range(5)]
        masks = {}
        for p in entries:
            ink = np.zeros((50, 50), np.uint8)
            cv2.circle(ink, (25, 25), 10, 1, -1)
            masks[p["id"]] = ink.astype(bool)
        y, x = np.indices((50, 50))
        masks["p2"] = (x >= 10) & (x <= 10 + y // 4)
        self.assertEqual(mark.outliers(entries, masks), {"p2"})

    def test_discovery_preserves_coordinates(self):
        from unittest.mock import patch
        from capabilities.machine import discover
        subject = np.zeros((125, 200, 4), np.uint8)
        subject[25:75, 20:80] = [88, 97, 99, 255]
        row = dict(kind="block", name="face", boxes=[[100, 200, 400, 600]])
        with TemporaryDirectory() as root:
            root = Path(root)
            Image.fromarray(subject).save(root/"item.png")

            def segment_pass(source, folder, parts, mask):
                self.assertEqual(parts[0]["box"], [20, 25, 80, 75])
                return {"p000": mask}

            with patch.object(discover.look, "ask", return_value=[[row], [row], []]), \
                    patch.object(discover, "_segment", side_effect=lambda a,b,c,d: segment_pass(a,b,c,d) if c else {}):
                result = discover.find(root/"item.png", root/"work")
            self.assertTrue(result["coverage_pass"])
            self.assertEqual(result["parts"][0]["visible_box"], [20, 25, 80, 75])
            self.assertTrue((root/"work/numbered.png").is_file())
            self.assertTrue((root/"work/unassigned.png").is_file())

    def test_explosion_stays_near_assembly(self):
        vertices = np.array([[0, 0, 0], [20, 0, 0], [0, 15, 0]], float)
        pieces = {str(d): (vertices, None, None, np.array([0., d, 0.])) for d in (-150, 30, 75)}
        sheet._spread(pieces)
        np.testing.assert_allclose([item[-1][1] for item in pieces.values()], [-10., 2., 5.])

    def test_depth_material_veto_and_visible_gap(self):
        from capabilities.machine import refine
        rgb = np.full((180, 180, 3), 70, np.uint8)
        mask = np.zeros((180, 180), bool)
        mask[10:-10, 10:-10] = True
        rgb[mask] = 190
        rgb[35:65, 50:100] = 70
        front = np.zeros(mask.shape)
        front[mask] = -10
        hidden = refine._channels(rgb, mask, ~mask, front)
        self.assertFalse(hidden[47, 72])
        front[35:65, 50:100] = 0
        visible = refine._channels(rgb, mask, ~mask, front)
        self.assertTrue(visible[47, 72])
        self.assertFalse(visible[90, 90])

    def test_partial_masks_retry_and_preserve_supported_pixels(self):
        from unittest.mock import patch
        from capabilities.machine import discover
        parts = [dict(id="x", name="part", front=0, box=[1, 1, 61, 61])]
        subject = np.ones((62, 62), bool)
        calls = []

        def segment(batch, *, engine, **kwargs):
            calls.append(engine)
            target = Path(batch[0]["out"])/"masks"
            target.mkdir()
            ink = np.zeros(subject.shape, np.uint8)
            if engine == "sam3":
                ink[1:61, 1:31] = 255
            else:
                ink[1:61, 31:61] = 255
            Image.fromarray(ink).save(target/"x.png")

        with TemporaryDirectory() as root, patch("segment.segment_batch", side_effect=segment):
            result = discover._segment("item.png", Path(root), parts, subject)
            self.assertEqual(calls, ["sam3", "sam2"])
            self.assertEqual(result["x"].sum(), 3600)

    def test_common_shape_does_not_change_axes(self):
        from capabilities.machine import fit
        group = [dict(id=str(i), line=[[x, 0], [x, 60]], kind="chain", links=n, width=d)
                 for i, (x, d, n) in enumerate([(2, 9, 11), (80, 10, 12), (140, 10, 14)])]
        fit.common(group)
        self.assertEqual([q["width"] for q in group], [10]*3)
        self.assertEqual([q["links"] for q in group], [12]*3)
        self.assertEqual([q["line"][0][0] for q in group], [2, 80, 140])

    def test_turning_grip_off_hinge_and_fixed_carrier(self):
        from capabilities.machine import relations
        inventory = dict(parts=[dict(id=f"p{i}", number=i, visible_box=[0, 0, 100, 100]) for i in range(4)])
        reading = dict(parts=[dict(id="p0", kind="plate"), dict(id="p1", kind="bearing", width=8,
                        line=[[5, 0], [5, 100]]), dict(id="p2", kind="plate"),
                        dict(id="p3", kind="lever", circle=[52, 52, 10])])
        vote = dict(base=0, relations=[dict(part=1, how="swings", on=0), dict(part=2, how="fixed", on=1),
                                      dict(part=3, how="turns", on=2, by_hand=True)])
        result = relations.supported(reading, inventory, [vote, {}, vote])
        self.assertFalse(result["faults"])
        self.assertTrue(reading["relations"][0]["by_hand"])
        reading["parts"][3]["circle"][0] = 5
        relations.supported(reading, inventory, [vote, vote])
        self.assertNotIn("by_hand", reading["relations"][0])

    def test_contacts_are_separate_from_carriers_and_need_votes(self):
        from capabilities.machine import relations
        inventory = dict(parts=[dict(id=f"p{i}", number=i) for i in range(3)])
        reading = dict(parts=[dict(id="p0", kind="plate"),
                              dict(id="p1", kind="gear", circle=[0, 0, 12]),
                              dict(id="p2", kind="gear", circle=[22, 0, 10])])
        roll = {"part": 2, "how": "rolls", "with": 1}
        turn = dict(part=[1, 2], how="turns", on=0, by_hand=True)
        vote = dict(base=0, relations=[roll, turn, roll])
        one = dict(base=0, relations=[turn])
        relations.supported(reading, inventory, [vote, one, one])
        self.assertEqual(len(reading["relations"]), 2)
        report = relations.supported(reading, inventory, [vote, one, vote])
        self.assertFalse(report["faults"])
        self.assertEqual([r["how"] for r in reading["relations"]], ["turns", "turns", "rolls"])

    def test_refuse_unmeasured_guide(self):
        from capabilities.machine import relations
        inventory = dict(parts=[dict(id=f"p{i}", number=i) for i in range(2)])
        reading = dict(parts=[dict(id="p0", kind="plate"), dict(id="p1", kind="lever")])
        vote = dict(base=0, relations=[dict(part=1, how="slides", on=0, by_hand=True)])
        result = relations.supported(reading, inventory, [vote, vote])
        self.assertIn("no measured guide", result["faults"][0])
        with self.assertRaisesRegex(ValueError, "no agreement"):
            relations.supported(reading, inventory, [vote, {}, {}])

    def test_camera_rays_and_overlapping_surfaces(self):
        from capabilities.machine import camera
        orientation = camera.basis(.15, .24, -.012)
        np.testing.assert_allclose(orientation @ orientation.T, np.eye(3), atol=1e-8)
        view = dict(basis=orientation, focal_px=120., translation_mm=[1., 2., 120.],
                    centre_px=[60., 60.], size_px=[120, 120])
        corners = [[30, 30], [90, 30], [60, 90]]
        projected = np.array([[*xy, depth] for depth in (100, 140) for xy in corners], float)
        xyz = camera.unproject(projected, view)
        np.testing.assert_allclose(camera.project(xyz, view), projected, atol=1e-7)
        front, rear, face = camera.buffers(xyz, [[3, 4, 5], [0, 1, 2]], view)
        self.assertEqual(face[55, 55], 1)
        self.assertAlmostEqual(front[55, 55], 100)
        self.assertAlmostEqual(rear[55, 55], 140)
        self.assertEqual(face[0, 0], -1)

    def test_turned_profile_needs_curvature_and_symmetry(self):
        from capabilities.machine import turning
        support = np.zeros((240, 420), np.uint8)
        cv2.rectangle(support, (32, 81), (389, 146), 1, -1)
        self.assertIsNone(turning.rim_profile(support > 0))
        cv2.ellipse(support, (210, 146), (178, 24), 0, 0, 180, 1, -1)
        item = turning.rim_profile(support > 0)
        self.assertAlmostEqual(item["rim"]["radius"], 179, delta=1)
        self.assertAlmostEqual(item["line"][-1][1], 146, delta=2)
        self.assertEqual(item["profile"][0][0], 0)

    def test_visibility_and_camera_position_are_separate(self):
        from capabilities.machine import positions
        image = np.zeros((400, 400), bool)
        image[20:380, 175:225] = True
        grown = np.zeros_like(image)
        grown[20:380, 170:230] = True
        for delta, expected in ((0, True), (9, False)):
            test = np.roll(grown, delta, axis=1)
            camera = dict(support=["a"])
            projected = np.where(test, 0, -1)
            result = camera, np.where(test, 1., np.inf), None, projected, np.array([[0., -1., 0.]])
            stats = positions.check(image, dict(a=image), result)
            self.assertEqual(camera["accepted"], expected)
            self.assertTrue(stats["a"])

    def test_split_measured_transverse_grip_only(self):
        from capabilities.machine import projection
        mask = np.zeros((210, 340), bool)
        mask[20:45, 25:315] = True
        mask[45:105, 152:188] = True
        grip = dict(outline=[])
        spindle = dict(line=[[170, 105], [170, 210]])
        hub, bar = projection._crossbar(grip, spindle, mask)
        self.assertFalse((hub & bar).any())
        self.assertTrue(np.array_equal(hub | bar, mask))
        self.assertIsNone(projection._crossbar(grip, dict(line=[[230, 105], [230, 210]]), mask))

    def test_measured_camera_fit_reprojects_unequal_axes_without_stretch(self):
        import trimesh
        from capabilities.machine import camera
        mesh = trimesh.creation.box(extents=[1.3, 1., .65])
        with TemporaryDirectory() as folder:
            source = Path(folder)/"body.glb"
            mesh.export(source)
            mask = np.zeros((144, 196), bool)
            mask[22:122, 33:163] = True
            result = camera.fit(source, mask, 80)
            self.assertGreater(result[0]["overlap"], .95)
            scale = np.linalg.svd(np.array(result[0]["proxy_to_mm"])[:3, :3], compute_uv=False)
            np.testing.assert_allclose(scale, scale[0], rtol=1e-6)

    def test_seams_split_a_measured_barrel_into_alternating_bridges(self):
        from capabilities.machine import residual
        gray = np.full((300, 180), 168, np.uint8)
        gray[12:288, 10:51] = 118
        for v in [60, 104, 183, 220]:
            gray[v-1:v+2, 12:49] = 10
        y, x = np.indices(gray.shape)
        shaft = dict(line=[[30, 12], [30, 288]], width=40.)
        own, seams = residual.bridges(gray, shaft, x > 76, (x > 50) & (x <= 76), x <= 50)
        self.assertEqual(len(seams), 4)
        self.assertTrue(own[70, 66] and own[200, 66])
        self.assertFalse(own[140, 66] or own[70, 82])
        self.assertFalse(residual.sleeves(gray*0, shaft["line"], 40))

    def test_residual_attaches_only_matching_material_and_respects_cover(self):
        from capabilities.machine import residual
        mask = np.zeros((210, 240), np.uint8)
        corners = np.array([[60, 40], [180, 40], [180, 170], [60, 170]])
        cv2.fillPoly(mask, [corners], 1)
        mask[60:84, 30:61] = 1
        mask[94:104, 57:61] = 1
        mask[120:134, 140:181] = 0
        mask[135:156, 60:90] = 0
        mask[90:120, 190:219] = 1
        covered = np.zeros_like(mask, bool)
        covered[135:156, 60:90] = True
        contour, stats = residual.contour(mask > 0, corners, covered)
        self.assertEqual(stats["added_px"], 30*24)
        self.assertEqual(stats["removed_px"], 41*14)
        predicted = cv2.fillPoly(np.zeros_like(mask), [contour], 1)
        self.assertTrue(predicted[68, 50] and predicted[141, 70])
        self.assertFalse(predicted[125, 163] or predicted[103, 202])

    def test_recess_needs_a_closed_edge_and_a_horizontal_face(self):
        from capabilities.machine import recesses
        gray = np.full((160, 340), 158, np.uint8)
        mask = np.zeros_like(gray, bool)
        mask[12:140, 20:320] = True
        top = mask.copy()
        top[80:] = False
        for x, y in ((80, 35), (180, 50), (182, 100), (24, 38)):
            cv2.ellipse(gray, (x, y), (24, 4), 0, 0, 360, 18, -1)
        mask[48:52, 175:180] = False
        part = dict(box=[20, 12, 320, 140], side=[-50., 50.])
        cuts, evidence = recesses.measure(gray, mask, top, part, [], lambda xy, _: np.array(xy)[:, 0])
        self.assertEqual(len(cuts), 1)
        self.assertEqual(evidence[0]["at"], [80., 35.])
        self.assertNotIn("down", cuts[0])
        self.assertGreater(np.mean(cuts[0]["outline"], axis=0)[1], 0.)

    def test_rounded_bends_and_sharp_shoulders(self):
        from capabilities.machine import turning
        path = turning._profile(160*np.sqrt(1-np.linspace(0., .999, 80)**2))
        delta = np.diff(path, axis=0)
        self.assertTrue((delta[:, 0] > 0).all())
        bends = np.diff(np.arctan2(delta[:, 1], delta[:, 0]))
        self.assertLess(np.max(abs(np.degrees(bends))), 10.)
        square = turning._profile(np.r_[np.full(20, 45), np.full(20, 12)])
        self.assertEqual(len(square), 4)

    def test_copy_clearest_instance_without_reducing_the_profile(self):
        from capabilities.machine import fit
        profile = [[i, 10-i*.1] for i in range(25)]
        group = [dict(id="a", kind="shaft", line=[[1, 3], [1, 28]], width=19),
                 dict(id="b", kind="shaft", line=[[90, 1], [90, 25]], width=20, profile=profile)]
        reports = dict(a=dict(visible=.85, p95_share=.02), b=dict(visible=.99, p95_share=.01))
        fit.common(group, reports)
        self.assertEqual(group[0]["profile"], profile)
        self.assertEqual(group[0]["line"], [[1, 3.5], [1, 27.5]])
        self.assertEqual(reports["a"]["shape_from"], "b")

    def test_small_shape_pixel_limit(self):
        from capabilities.machine.projection import Cut
        cut = Cut.__new__(Cut)
        cut.report, cut.span, cut.visible = {}, 10, 1.
        cut.edge = np.array([[1., 1.], [9., 1.]])
        cut.score(np.array([[0., 0.], [10., 0.], [10., 6.], [0., 6.]]), "plate", 0., 3.)
        self.assertEqual(cut.report["limit_px"], 1.5)
        self.assertTrue(cut.report["accepted"])

    def test_dark_front_opening_rejects_foreground_part_or_missing_lip(self):
        from capabilities.machine import recesses
        gray = np.full((150, 240), 150, np.uint8)
        mask = np.zeros_like(gray, bool)
        mask[20:130, 20:220] = True
        for x in (22, 85, 158):
            cv2.circle(gray, (x, 80), 9, 20, -1)
        mask[76:84, 154:162] = False
        openings = recesses.front(gray, mask, mask)
        self.assertEqual(len(openings), 1)
        np.testing.assert_allclose(np.mean(openings[0], axis=0), [85, 80], atol=1)

    def test_axial_measurement_resolves_collar_and_flat_ends(self):
        from capabilities.machine import stock
        mask = np.zeros((96, 650), np.uint8)
        cv2.line(mask, (25, 48), (625, 48), 1, 26)
        shape = stock.measure(mask, 140*mask, [[12, 48], [638, 48]], 27)
        self.assertGreater(len(shape["outline"]), 4)
        self.assertTrue(np.isfinite(shape["outline"]).all())
        self.assertLess(np.ptp(shape["outline"][shape["outline"][:, 0] <= 13, 1]), 20)
        mask[28:69, 61:67] = 1
        gray = (mask*np.arange(96)[:, None]*3).astype("uint8")
        shape = stock.measure(mask, gray, [[12, 48], [638, 48]], 27)
        self.assertNotIn("outline", shape)
        self.assertGreater(max(r for s, r in shape["profile"]), 19)

    def test_hollow_only_when_inner_lip_is_visible(self):
        from capabilities.machine import turning
        gray = np.full((170, 320), 140, np.uint8)
        shape = dict(rim=dict(centre=[160, 40], tilt_deg=9., radius=128),
                     line=[[160, 40], [160, 105]], profile=[[0, 128], [12, 112], [65, 32]])
        turning.detail(shape, gray)
        self.assertNotIn("inner_profile", shape)
        cv2.ellipse(gray, (160, 40), (117, 18), 0, 0, 360, 60, -1)
        turning.detail(shape, gray)
        inner = np.array(shape["inner_profile"])
        self.assertTrue(shape["assumed"])
        self.assertEqual(inner[0, 0], 0)
        self.assertLess(inner[-1, 0], 65)
        self.assertTrue((inner[:, 1] < np.interp(inner[:, 0], *np.array(shape["profile"]).T)).all())

    def test_eye_needs_an_enclosed_gap_under_the_pivot(self):
        from capabilities.machine import stock
        subject = np.zeros((140, 160), np.uint8)
        cv2.line(subject, (73, 35), (73, 70), 1, 14)
        cv2.circle(subject, (73, 72), 15, 1, -1)
        self.assertIsNone(stock.eye(subject > 0, (70, 35), 16))
        cv2.circle(subject, (73, 72), 7, 0, -1)
        centre, radius, bore = stock.eye(subject > 0, (70, 35), 16)
        np.testing.assert_allclose(centre, [73, 72])
        self.assertAlmostEqual(radius, 15, delta=1)
        self.assertAlmostEqual(bore, 7, delta=1)
        self.assertIsNone(stock.eye(subject > 0, (35, 35), 16))

    def test_annular_joint_uses_dark_valley_not_attachment(self):
        from capabilities.machine import turning
        picture = np.full((450, 450), 180, np.uint8)
        attached = np.zeros_like(picture)
        self.assertIsNone(turning.joint(picture, [220, 220, 158]))
        cv2.ellipse(picture, (222, 227), (151, 162), 12, 0, 360, 20, 6)
        attached[155:275, :100] = 1
        picture[attached > 0] = 145
        edge = turning.joint(picture, [220, 220, 158], attached > 0)
        np.testing.assert_allclose(edge["centre"], [222, 227], atol=1)
        self.assertLess(edge["p95"], 2.)
        self.assertGreater(np.min(np.ptp(edge["outer"], 0)-np.ptp(edge["inner"], 0)), 10)

    def test_common_axis_distinguishes_measured_from_aligned(self):
        from capabilities.machine import projection
        reading = dict(parts=[dict(id="holder", circle=[120, 116, 100]),
                              dict(id="boss", circle=[120, 116, 15])],
                       relations=[dict(how="turns", part="boss", on="holder", at=[120, 116])])
        reports = dict(holder=dict(joint=dict(centre=[120, 116], axes_px=[195, 205])),
                       boss=dict(centre=[123, 116]))
        projection._axes(reading, reports)
        self.assertFalse(reports["boss"]["common_axis"]["measured_passed"])
        self.assertTrue(reports["boss"]["common_axis"]["passed"])
        reading["parts"][1]["circle"][0] += 4
        projection._axes(reading, reports)
        self.assertFalse(reports["boss"]["accepted"])
