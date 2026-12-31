"""Small manufactured handoffs through assembly, motion and export."""
import json
from pathlib import Path
import shutil
from zipfile import ZipFile
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
import layer_build
import layer_check
import layer_cleanup
import layer_fields
import layer_move
import layerset
from capabilities.layerexport.run import export
from capabilities.livesplash.run import run as preview


SHAPE = 40, 64


def image(rgb, alpha=255):
    out = np.zeros((*SHAPE, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = alpha
    return out


def motion(x, y, distance=9):
    return {"joint": {"x": x, "y": y}, "motion": {"kind": "slide", "to": [x + distance, y],
            "range": [0, distance], "seconds": 2}}


class FieldsTests(unittest.TestCase):
    def test_clear_signed_rest_fades_and_moves_over_translucent_source(self):
        behind = image((70, 90, 110))
        front = image((170, 34, 22), 0)
        front[12:24, 18:30, 3] = 102
        delta = np.zeros((*SHAPE, 3), np.int16)
        delta[14:17, 20:23] = (-9, 7, -4)
        mixed = behind.copy()
        mixed[12:24, 18:30, :3] = [110, 68, 75]
        mixed[..., :3] = mixed[..., :3].astype(np.int16) + delta
        mixed[:, :10, 3] = 176
        rows = [{"name": "tint", "front": front, "behind": behind, "residual": delta,
                 "facts": {"fade_over": {"px": 4}, "blend": "normal"},
                 "open": [{"check": "clear", "at": [18, 12, 30, 24], "say": "measure behind tint", "tried": 1}],
                 "laser_spectrum": np.array([.42, .51], dtype=np.float32), **motion(22, 16)}]
        layers, info = layer_build.assemble(mixed, rows)
        self.assertTrue(info["rest"]["ok"], info)
        self.assertEqual(layers.composite()[2, 2, 3], 176)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = export(layers, folder, formats=("png", "psd", "ora", "parts", "spine", "dragonbones"))
            self.assertIn("residual", result["fields_in_sidecar_only"]["psd"]["tint"])
            self.assertIn("laser_spectrum", result["fields_in_sidecar_only"]["spine"]["tint"])
            with ZipFile(folder / result["files"]["ora"]) as ora:
                self.assertIn("stack.xml", ora.namelist())
            with (folder / result["files"]["psd"]).open("rb") as psd:
                self.assertEqual(psd.read(4), b"8BPS")
            for fmt in ("spine", "dragonbones"):
                self.assertTrue(json.loads((folder / result["files"][fmt]).read_text()))
            parts_path = folder / result["files"]["parts"]
            trim = json.loads(parts_path.read_text())
            part = next(p for p in trim["parts"] if p["name"] == "tint")
            decoded = layer_fields.read(part["fields"], parts_path.parent)
            np.testing.assert_array_equal(decoded["extra"]["carry"]["residual"], delta)
            read = layerset.load(folder / result["files"]["layerset"])
            np.testing.assert_array_equal(read.get("tint").extra["carry"]["laser_spectrum"], rows[0]["laser_spectrum"])
            np.testing.assert_array_equal(read.get("tint").extra["carry"]["residual"], delta)
            self.assertTrue(layer_cleanup.rest_error(read, mixed)["ok"])
            posed = layer_move.Stack(read).stack({"tint": 9}, [0, 0, SHAPE[1], SHAPE[0]])
            np.testing.assert_allclose(posed[15, 21, :3] * 255, [70, 90, 110], atol=1)
            self.assertGreater(posed[15, 32, 0], posed[15, 21, 0])
            checked = layer_check.look(mixed, read, details=True, limits={k: None for k in layer_check.LIMITS if k != "rest"})
            self.assertEqual(checked["findings"][0]["say"], "measure behind tint")
            self.assertEqual(checked["fields"]["tint"]["unknown"], ["laser_spectrum"])
            d = preview({"layerset": result["files"]["layerset"]}, folder / "preview", lambda p: folder / p, None)
            self.assertIn('"restDelta":', (d / "index.html").read_text())
            np.testing.assert_array_equal(np.asarray(Image.open(d / "still.png")), read.composite())

    def test_character_geometry_and_paint_fields_in_one_stack(self):
        src = image((44, 81, 101))
        ground = src.copy()
        rows = [{"name": "ground", "rgba": ground, "role": "scene"}]
        kinds = (
            ("eyelid", {"crease_y": 9, "lid_skin_rgb": [213, 141, 111], "sclera_rgb": [240, 241, 242]}),
            ("tail", {"joints": {"tail_root": {"x": 10, "y": 10, "half": 3}}, "meta": {"species": "creature"}}),
            ("lid", {"opening": {"at": [2, 3], "kind": "hinge"}, "faces": {"back": "reverse"}}),
            ("whole", {"facts": {"engine": "repeat", "seam_delta_e": 1.4}, "way": "repeat"}),
            ("socket", {"report": {"shape": {"depth": 6}, "audit": {"seam": .02}}}),
            ("painted", {"ways": [{"way": "continue", "engine": "cpu"}], "facts": {"tries": 2}}),
        )
        for i, (name, extra) in enumerate(kinds):
            x = 3 + i * 9
            px = image((170 + i, 120, 88), 0)
            px[6:13, x:x+5, 3] = 255
            src[6:13, x:x+5] = px[6:13, x:x+5]
            mask = px[..., 3] > 0
            row = {"name": name, "rgba": px, "role": "object", "mask": mask,
                   "made": mask.astype(np.uint8), **motion(x + 2, 10, 3), **extra}
            if name == "eyelid":
                row.pop("rgba")
                row["soft"] = mask.astype(np.float32)
                row["whole"] = mask.copy()
                row["whole"][6:13, x+5:x+7] = True
            if name == "whole":
                row["box"] = [x, 6, x+5, 13]
                row["rgba"] = px[6:13, x:x+5]
            rows.append(row)
        back = image((88, 124, 145), 0)
        back[6:13, 21:26, 3] = 255
        cover = image((88, 124, 145), 0)
        cover[6:13, 8:10, 3] = 255
        src[6:13, 8:10] = cover[6:13, 8:10]
        shade = image((128, 128, 128), 0)
        shade[26:31, 35:45, 3] = 255
        src[26:31, 35:45, :3] = np.rint(src[26:31, 35:45, :3].astype(float) * 128 / 255).astype(np.uint8)
        rows += [{"name": "reverse", "rgba": back, "visible": False}, {"name": "cover", "rgba": cover},
                 {"name": "cast", "rgba": shade, "role": "shadow",
                  "blend": "multiply", "receiver": "ground", "caster": "socket"}]
        stack, _ = layer_build.assemble(src, rows)
        self.assertTrue(layer_cleanup.rest_error(stack, src)["ok"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = export(stack, folder, formats=("png", "parts"))
            second = layerset.load(folder / result["files"]["layerset"])
            self.assertTrue(layer_cleanup.rest_error(second, src)["ok"])
            t_rows = {r["name"]: r for r in second.tree["parts"]}
            self.assertEqual(t_rows["cast"]["of"], "socket")
            self.assertEqual(t_rows["cast"]["on"], "ground")
            np.testing.assert_array_equal(second.get("eyelid").rgba[8, 8], [213, 141, 111, 255])
            self.assertEqual(t_rows["tail"]["joints"], rows[2]["joints"])
            self.assertEqual(t_rows["lid"]["faces"], {"back": "reverse"})
            self.assertEqual(second.get("socket").extra["carry"]["report"]["shape"]["depth"], 6)
            self.assertEqual(second.get("painted").ways, rows[6]["ways"])
            runner = layer_move.Stack(second)
            for name, _ in kinds:
                px, before = runner.moved(name, {})
                moved, box = runner.moved(name, {name: 3})
                self.assertNotEqual(before, box)
                self.assertGreater(moved[..., 3].sum(), 0)
            d = preview({"layerset": result["files"]["layerset"]}, folder / "preview", lambda p: folder / p, None)
            self.assertIn('"eyelid"', (d / "index.html").read_text())
            if shutil.which("ffmpeg"):
                clip = layer_check.loop(runner, folder, seconds=1, fps=4, width=64)
                self.assertGreater(clip.stat().st_size, 0)

    def test_discovery_preserves_source_opacity_and_new_fields(self):
        src = image((91, 24, 120), 96)
        seg = np.zeros(SHAPE, np.float32)
        seg[8:20, 10:24] = 1
        stack, _ = layer_build.assemble(src, [{"name": "shape", "role": "element", "mask": seg,
                                                "score": 1, "segment_layer": 0, "future": {"v": True}}])
        self.assertTrue(layer_cleanup.rest_error(stack, src)["ok"])
        self.assertEqual(layer_fields.inventory(stack)["shape"]["unknown"], ["future"])


    def test_explicit_part_opacity_survives_sharpening_and_partition(self):
        src = image((90, 110, 126))
        mask = np.zeros(SHAPE, np.float32)
        mask[8:20, 10:24] = 1
        alpha = mask * .17
        rows = [{"name": "rim", "role": "part", "mask": mask, "alpha": alpha, "opacity": .8, "score": 1},
                {"name": "holder", "role": "figure", "mask": mask, "score": 1}]
        rows[0]["figure"] = "holder"
        stack, _ = layer_build.assemble(src, rows)
        rim = stack.get("rim")
        self.assertEqual(rim.opacity, .8)
        np.testing.assert_array_equal(rim.alpha, np.rint(alpha * 255).astype(np.uint8))
        self.assertTrue(layer_cleanup.rest_error(stack, src)["ok"])
        byte_alpha = mask.astype(np.uint8)
        standalone, _ = layer_build.assemble(src, [
            {"name": "veil", "role": "part", "mask": mask, "alpha": byte_alpha},
        ])
        np.testing.assert_array_equal(standalone.get("veil").alpha, byte_alpha)
        self.assertTrue(layer_cleanup.rest_error(standalone, src)["ok"])

    def test_scale_stays_on_angled_crease_and_clips_in_the_same_pose(self):
        import layer_motion
        import layer_tree

        parent = image((119, 91, 50))
        patch = image((195, 70, 36), 0)
        patch[11:16, 10:40, 3] = 255
        aperture = np.zeros(SHAPE, bool)
        aperture[11:27, 17:33] = True
        aperture[12:14, 16:34] = True
        rest = parent.copy()
        rest[aperture & (patch[..., 3] > 0)] = patch[aperture & (patch[..., 3] > 0)]
        rows = [
            {"name": "head", "rgba": parent, "role": "object",
             "joint": {"x": 24, "y": 16}, "motion": {"kind": "turn", "range": [0, 50], "seconds": 2}},
            {"name": "lid", "rgba": patch, "role": "object", "parent": "head", "clip_to": aperture,
             "motion": {"kind": "scale_from", "line": [[10, 11], [39, 11]], "range": [0, 3], "seconds": 2}},
        ]
        stack, report = layer_build.assemble(rest, rows)
        self.assertTrue(report["rest"]["ok"], report)
        self.assertEqual(layer_tree.problems(stack.tree, stack), [])
        panel = layer_tree.row_map(stack.tree)["lid"]["clip_to"]
        mover = layer_move.Stack(stack)
        canvas = [0, 0, SHAPE[1], SHAPE[0]]
        for angle in (0, 20, 50):
            previous = 0
            for step in (0, .75, 1.5, 2.25, 3):
                with self.subTest(angle=angle, step=step):
                    pose = {"head": angle, "lid": step}
                    lid = mover.stack(pose, canvas, names=["lid"])[..., 3]
                    aperture_alpha = mover.stack(pose, canvas, names=[panel])[..., 3]
                    self.assertTrue((lid[aperture_alpha == 0] == 0).all())
                    self.assertTrue((lid <= aperture_alpha + 1e-6).all())
                    line = [[20, 11], [29, 11]]
                    np.testing.assert_allclose(layer_motion.points(stack.tree, "lid", pose, line),
                                               layer_motion.points(stack.tree, "head", pose, line), atol=1e-10)
                    crease_inset = layer_motion.points(stack.tree, "head", pose, [[21, 13], [26, 13], [29, 13]])
                    jj, ii = np.rint(crease_inset.T).astype(int)
                    self.assertTrue((lid[ii, jj] > .85).all())
                    self.assertGreater(lid.sum(), previous)
                    previous = lid.sum()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = export(stack, folder, formats=("png", "parts", "spine", "dragonbones", "psd"))
            read = layerset.load(folder / result["files"]["layerset"])
            self.assertTrue(layer_cleanup.rest_error(read, rest)["ok"])
            self.assertIn("clip_to", result["fields_in_sidecar_only"]["psd"]["lid"])
            self.assertIn("clip_to", result["left_out"]["lid"])
            live = preview({"layerset": result["files"]["layerset"]}, folder / "eye", lambda p: folder / p, None)
            self.assertIn('"clipTo":', (live / "index.html").read_text())

    def test_hatch_slide_uses_named_slot_and_keeps_rest(self):
        back = image((77, 94, 113))
        hatch = image((190, 140, 49), 0)
        hatch[14:25, 8:22, 3] = 255
        slot = image((0, 0, 0), 0)
        slot[16:23, 12:29, 3] = 255
        rest = back.copy()
        overlap = (slot[..., 3] > 0) & (hatch[..., 3] > 0)
        rest[overlap] = hatch[overlap]
        rows = [{"name": "deck", "role": "scene", "rgba": back},
                {"name": "hatch", "rgba": hatch, "clip_to": "slot", **motion(16, 20, 12)},
                {"name": "slot", "role": "effect", "rgba": slot, "visible": False}]
        stack, report = layer_build.assemble(rest, rows)
        self.assertTrue(report["rest"]["ok"], report)
        mover = layer_move.Stack(stack)
        frame = mover.stack({"hatch": 12}, [0, 0, SHAPE[1], SHAPE[0]], names=["hatch"])
        self.assertTrue((frame[slot[..., 3] == 0, 3] == 0).all())
        self.assertEqual(np.count_nonzero(frame[..., 3]), 63)


class RealRows(unittest.TestCase):
    """What rows of the finder, the head and the see-through builder asked of the assembly that made-up ones did not."""

    def test_the_finders_certainty_is_no_opacity(self):
        src = image((90, 120, 60))[..., :3]
        src[:, 30:] = (200, 60, 40)
        left = np.zeros(SHAPE, bool)
        left[:, :30] = True
        sure = np.where(left, .75, .3).astype(np.float32)
        rows = [{"name": "wall", "role": "scene", "mask": left, "whole": left, "soft": sure},
                {"name": "door", "role": "object", "mask": ~left, "whole": ~left, "soft": 1 - sure}]
        tree = {"camera": {"focal_px": 50, "by": "guess"}, "parts": [{"name": "wall", "role": "scene", "sure": .4},
                {"name": "house", "role": "object"}, {"name": "door", "role": "object", "of": "house"}]}
        layers, info = layer_build.assemble(src, rows, tree=tree)
        self.assertTrue(info["rest"]["ok"], info["rest"])
        self.assertEqual(int((np.sum([la.alpha > 0 for la in layers.layers], axis=0) != 1).sum()), 0)
        self.assertEqual([p["name"] for p in layers.tree["parts"]], ["wall", "house", "door"])
        self.assertEqual(layers.tree["camera"], tree["camera"])

    def test_what_no_row_covers_is_named_and_measured(self):
        src = image((90, 120, 60))[..., :3]
        mask = np.ones(SHAPE, bool)
        mask[5:9, 6:16] = False
        layers, info = layer_build.assemble(src, [{"name": "wall", "role": "scene", "mask": mask, "soft": mask * 1.}])
        self.assertEqual(info["unnamed"], {"unnamed": {"px": 40, "box": [6, 5, 16, 9]}})
        self.assertTrue(info["rest"]["ok"])

    def test_hidden_paint_from_a_colour_says_how_it_came(self):
        src = image((90, 120, 60))
        src[10:20, 10:20, :3] = (240, 240, 240)
        lash = np.zeros(SHAPE, bool)
        lash[10:14, 10:20] = True
        eye = np.zeros(SHAPE, bool)
        eye[14:20, 10:20] = True
        rows = [{"name": "eye", "role": "character", "mask": eye, "alpha": eye * 1., "soft": eye * 1., "whole": eye | lash,
                 "sclera_rgb": [250, 251, 252]},
                {"name": "lash", "role": "character", "mask": lash, "alpha": lash * 1., "soft": lash * 1.}]
        layers, info = layer_build.assemble(src, rows)
        white = layers.get("eye")
        self.assertEqual((white.ways[0]["way"], white.made[11, 11], white.made[15, 11]), ("flat", 1, 0))
        self.assertEqual(white.rgba[11, 11].tolist(), [250, 251, 252, 255])
        self.assertEqual(layers.validate(), [])
        self.assertTrue(info["rest"]["ok"])

    def clear(self):
        behind = image((70, 90, 110))
        front = image((170, 34, 22), 0)
        front[12:24, 18:30, 3] = 102
        delta = np.zeros((*SHAPE, 3), np.int16)
        delta[14:20, 20:26] = (-30, 20, -14)
        post = image((20, 30, 40), 0)
        post[18:24, 18:24, 3] = 255
        src = behind[..., :3].copy()
        src[12:24, 18:30] = [110, 68, 75]
        src = (src.astype(np.int16) + delta).astype(np.uint8)
        src[post[..., 3] > 0] = (20, 30, 40)
        facts = {"kind": "pane", "blend": "normal", "ready": True, "has_occluder": True, "fade_over": {"px": 4}, "checks": {
            "ghost": {"passed": True, "status": "checked"}, "front_holes": {"passed": None, "status": "not checked", "reason": "naturally open"},
            "rest_ok": False}}
        return src, {"name": "pane", "role": "object", "front": front, "behind": behind, "facts": facts, **motion(22, 16)}, delta, post

    def test_occluder_stays_above_and_a_correction_of_its_own_row_goes_to_its_front(self):
        src, row, delta, post = self.clear()
        for rows in ([{**row, "residual": delta, "occluder": post}],
                     [row, {"name": "fit", "role": "effect", "of": "pane", "residual": delta, "fade_over": {"px": 12}},
                      {"name": "pane_occluder", "role": "occluder", "rgba": post}]):
            layers, info = layer_build.assemble(src, rows)
            self.assertEqual([la.name for la in layers.ordered()], ["pane_behind", "pane", "pane_occluder"])
            self.assertTrue(info["rest"]["ok"], info["rest"])
            self.assertEqual(layers.validate(), [])
            stack = layer_move.Stack(layers)
            still, there = stack.moved("pane_occluder", {})
            moved, then = stack.moved("pane_occluder", {"pane": 9})
            self.assertEqual(there, then)
            np.testing.assert_array_equal(still, moved)
        self.assertEqual(layers.get("pane").extra["carry"]["fade_over"], {"px": 12})
        with self.assertRaises(ValueError):
            layer_build.assemble(src, [{**row, "residual": delta}, {"name": "fit", "of": "pane", "residual": delta}])

    def test_not_checked_is_never_read_as_passed(self):
        src, row, delta, post = self.clear()
        layers, _ = layer_build.assemble(src, [{**row, "residual": delta, "occluder": post}])
        want = {"ghost": "checked", "front_holes": "not checked", "rest_ok": "failed"}
        self.assertEqual(layer_fields.inventory(layers)["pane"]["checks"], want)
        seen = layer_check.look(src, layers, details=True, limits={k: None for k in layer_check.LIMITS if k != "rest"})
        self.assertIn(("producer front_holes", "pane", "naturally open"), [(r["check"], r["name"], r["reason"]) for r in seen["not_measured"]])
        self.assertTrue(any("rest_ok" in f["say"] for f in seen["findings"]))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(export(layers, Path(tmp), formats=("png",))["builder_checks"], {"pane": want})

    def test_the_animation_starts_as_the_picture(self):
        from capabilities.cutoutrig.run import layerset_rig

        src, row, delta, post = self.clear()
        glow = image((250, 200, 120), 0)
        glow[2:30, 4:40, 3] = 150
        lit = src.astype(np.float64) + glow[..., :3] * (glow[..., 3:] / 255)
        lit = np.rint(np.clip(lit, 0, 255)).astype(np.uint8)
        layers, info = layer_build.assemble(lit, [{**row, "residual": delta, "occluder": post},
                                                  {"name": "glow", "role": "object", "rgba": glow, "blend": "add"}])
        self.assertTrue(info["rest"]["ok"], info["rest"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = layers.save(Path(tmp) / "set")
            layerset_rig({"layerset": "x", "count": 4, "fps": 2, "loop": True}, Path(tmp) / "rig", lambda _: folder)
            first = np.asarray(Image.open(Path(tmp) / "rig/frames/0000.png").convert("RGB")).astype(int)
        self.assertLessEqual(int(np.abs(first - lit).max()), 1)

    def test_a_mattes_hidden_part_holds_nothing_of_what_covers_it(self):
        src = image((90, 120, 60))[..., :3]
        src[10:20, 20:40] = (220, 30, 30)
        low, top = np.zeros(SHAPE, np.float32), np.zeros(SHAPE, np.float32)
        low[5:30, 10:50] = 1
        top[10:20, 20:40] = 1
        rows = [{"name": n, "role": "element", "mask": m, "alpha": m, "score": s, "segment_layer": 0} for n, m, s in (("low", low, .9), ("top", top, .8))]
        layers, _ = layer_build.assemble(src, rows)
        names = [la.name for la in layers.ordered()]
        under = layers.get(min(("low", "top"), key=names.index))
        self.assertEqual(int(((under.alpha > 0) & (under.rgba[..., 0] == 220)).sum()) * (under.name == "low"), 0)
        self.assertTrue(layer_cleanup.rest_error(layers, src)["ok"])

    def test_order_does_not_turn_certainty_into_opacity(self):
        src = image((90, 120, 60))[..., :3]
        rows = [{"name": n, "role": "object", "order": k, "mask": m, "soft": m * .7}
                for k, (n, m) in enumerate((("up", np.arange(SHAPE[0])[:, None].repeat(SHAPE[1], 1) < 20), ("down", np.arange(SHAPE[0])[:, None].repeat(SHAPE[1], 1) >= 20)))]
        layers, info = layer_build.assemble(src, rows)
        self.assertTrue(info["rest"]["ok"])
        self.assertEqual({la.name for la in layers.layers if la.alpha.any()}, {"up", "down"})

    def test_the_animation_keeps_a_clipped_lid_in_its_opening(self):
        from capabilities.cutoutrig.run import layerset_rig

        head, white, lid = image((200, 150, 120)), image((240, 240, 245), 0), image((90, 60, 40), 0)
        white[14:28, 18:46, 3] = 255
        lid[14:18, 10:54, 3] = 255
        rest = head.copy()
        rest[14:28, 18:46] = white[14:28, 18:46]
        rest[14:18, 18:46] = lid[14:18, 18:46]
        layers, info = layer_build.assemble(rest, [
            {"name": "head", "role": "character", "rgba": head, "joint": {"x": 32, "y": 36}, "motion": {"kind": "turn", "range": [0, 20], "seconds": 4}},
            {"name": "white", "role": "character", "rgba": white, "parent": "head"},
            {"name": "lid", "role": "character", "rgba": lid, "parent": "head", "clip_to": "white",
             "motion": {"kind": "scale_from", "line": [[10, 14], [54, 14]], "range": [0, 2.4], "seconds": 2}}])
        self.assertTrue(info["rest"]["ok"], info["rest"])
        with tempfile.TemporaryDirectory() as tmp:
            folder = layers.save(Path(tmp) / "set")
            rig = json.loads(layerset_rig({"layerset": "x", "count": 8, "fps": 4, "loop": False}, Path(tmp) / "rig", lambda _: folder).read_text())
            runner = layer_move.Stack(layers)
            for i in (0, 3, 5):
                frame = np.asarray(Image.open(Path(tmp) / f"rig/frames/{i:04}.png"))
                pose = {n: b["keys"][i]["value"] for n, b in rig["bones"].items() if b.get("keys")}
                opening = runner.stack(pose, [0, 0, SHAPE[1], SHAPE[0]], names=["white"])[..., 3]
                dark = (frame[..., 3] > 250) & (frame[..., :3].astype(int).sum(-1) < 280)
                self.assertGreater(int(dark.sum()), 60)
                self.assertEqual(int((dark & (opening == 0)).sum()), 0)

    def test_an_opaque_source_with_alpha_is_cut_like_one_without(self):
        src = image((91, 24, 120))
        seg = np.zeros(SHAPE, np.float32)
        seg[8:20, 10:24] = 1
        seg[7, 10:24] = .45
        got = [layer_build.assemble(s, [{"name": "shape", "role": "element", "mask": seg, "score": 1, "segment_layer": 0}])[0]
               for s in (src, src[..., :3])]
        for a, b in zip(*(g.ordered() for g in got)):
            np.testing.assert_array_equal(a.rgba, b.rgba)

    def test_a_shared_bend_poses_both_halves_of_the_limb(self):
        import layer_motion, layer_move
        rows = [{"name": n, "role": "part", "mask": np.zeros((80, 60), bool), "parent": p, "joint": {"x": 30, "y": y},
                 "motion": {"kind": "turn", "range": [-40, 40]}} for n, p, y in (("upper", None, 10), ("lower", "upper", 40))]
        rows[0]["mask"][10:40, 24:36] = rows[1]["mask"][40:70, 24:36] = True
        got = layer_build.assemble(np.full((80, 60, 3), 120, np.uint8), rows)[0]
        got.tree["bend_groups"] = [{"driver": "lower", "members": ["upper", "lower"], "pivot": [30, 40],
                                    "zone": [[30, 20], [30, 60]]}]
        stack, v = layer_move.Stack(got), {"lower": 30.0}
        picture, box = stack.moved("upper", v)
        a = picture[34 - box[1], :, 3]
        want = layer_motion.points(got.tree, "upper", v, np.array([[30.0, 34.5]]))[0, 0]
        self.assertGreater(abs(want - 30), .5)
        self.assertAlmostEqual(float((a * (np.arange(len(a)) + box[0] + .5)).sum() / a.sum()), want, delta=.3)

    def test_two_fronts_and_a_board_over_them(self):
        src, low, delta, _ = self.clear()
        behind = layer_build.assemble(image((70, 90, 110)), [{**low, "residual": delta}])[0].composite()
        front = image((30, 160, 90), 0)
        front[8:30, 10:40, 3] = 90
        a = front[..., 3:] / 255
        more = np.zeros((*SHAPE, 3), np.int16)
        more[10:28, 12:38] = (6, -5, 4)
        seen = np.rint(behind[..., :3] * (1 - a) + front[..., :3] * a).astype(np.int16) + more
        board = image((9, 8, 7), 0)
        board[6:16, 8:44, 3] = 255
        seen[board[..., 3] > 0] = (9, 8, 7)
        layers, info = layer_build.assemble(seen.astype(np.uint8), [
            {**low, "residual": delta}, {"name": "upper", "role": "object", "front": front, "residual": more, "fade_over": {"px": 3}, **motion(12, 9)},
            {"name": "board", "role": "object", "rgba": board}])
        self.assertTrue(info["rest"]["ok"], info["rest"])
        for values in ({"pane": 9}, {"upper": 9}, {"pane": 3, "upper": 2}):
            posed = layer_move.Stack(layers).stack(values, [0, 0, SHAPE[1], SHAPE[0]])
            np.testing.assert_allclose(posed[6:16, 8:44, :3] * 255, np.broadcast_to((9, 8, 7), (10, 36, 3)), atol=.01)


if __name__ == "__main__":
    unittest.main()
