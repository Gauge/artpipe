"""Tests for Piece 1 Part B: rich parts.json, sibling tree/masks beside PSD/ORA, tree-driven livesplash and cutoutrig."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))
sys.path.insert(0, str(ROOT / "eval/artpipe"))

import layer_fixture  # noqa: E402
import layer_motion  # noqa: E402
import layer_tree  # noqa: E402
import layerset  # noqa: E402
import registry  # noqa: E402


class PartBExportsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_old_export_parts_has_no_new_fields_and_is_byte_identical(self):
        ls = layerset.LayerSet(32, 24)
        px = np.full((24, 32, 4), (100, 120, 140, 255), dtype=np.uint8)
        ls.add("bg", px, role="background")
        p1 = ls.export_parts(self.tmp / "a")
        p2 = ls.export_parts(self.tmp / "b")
        self.assertEqual(p1.read_bytes(), p2.read_bytes())
        doc = json.loads(p1.read_text(encoding="utf-8"))
        self.assertNotIn("camera", doc)
        self.assertNotIn("picture", doc)
        row = doc["parts"][0]
        for k in ("of", "parent", "motion", "side", "depth", "made_share", "open"):
            self.assertNotIn(k, row)

    def test_save_masks_false_still_preserves_made(self):
        ls = layerset.LayerSet(16, 16)
        bg = np.full((16, 16, 4), (40, 60, 80, 255), dtype=np.uint8)
        fg = np.zeros((16, 16, 4), dtype=np.uint8)
        fg[4:12, 4:12] = (200, 100, 50, 255)
        made = np.zeros((16, 16), dtype=np.uint8)
        made[4:12, 4:12] = 1
        ls.add("bg", bg, role="background", made=made, ways=[{"way": "continue"}])
        ls.add("fg", fg)
        path = ls.save(self.tmp / "nomask", masks=False)
        back = layerset.load(path)
        np.testing.assert_array_equal(back.get("bg").made, made)
        self.assertEqual(back.validate(), [])

    def test_psd_and_ora_carry_the_corrections_as_one_top_layer(self):
        import io
        import psd
        import xml.etree.ElementTree as ET
        from zipfile import ZipFile

        ls = layerset.LayerSet(24, 20)
        ls.add("ground", np.full((20, 24, 4), (222, 196, 180, 255), np.uint8), role="background")
        shadow = np.zeros((20, 24, 4), np.uint8)
        shadow[8:17, 6:15] = (160, 150, 140, 120)
        ls.add("shadow", shadow, blend="multiply", z=1)
        shoulder = np.zeros_like(shadow)
        shoulder[9:13, 10:13] = (50, 70, 90, 255)
        front = ls.add("front", shoulder, z=2)
        import layer_cleanup
        patch = layer_cleanup.rest_patch(ls, front, ([2], [2]), np.array([[11, 22, 33]], np.uint8), top=True)
        patch.extra["rest_delta"] = {"box": [2, 2, 3, 3], "pixels": np.zeros((1, 1, 3), np.int16)}
        side = layer_cleanup.rest_patch(ls, ls.get("ground"), ([18, 18], [20, 21]), np.array([[1, 2, 3], [4, 5, 6]], np.uint8), top=True)
        before, rest = ls.names(), ls.composite()
        with ZipFile(ls.export_ora(self.tmp / "ora")) as archive:
            stack = ET.fromstring(archive.read("stack.xml"))
            names = [l.get("name") for l in stack.iter("layer")][::-1]
            overlay = next(l for l in stack.iter("layer") if l.get("name") == layerset.AT_REST)
            alpha = np.asarray(Image.open(io.BytesIO(archive.read(overlay.get("src")))).convert("RGBA"))
        doc = psd.read(ls.export_psd(self.tmp / "a.psd"))
        self.assertEqual(names, ["ground", "shadow", "front", "At rest (hide when moving)"])
        self.assertEqual([r["name"] for r in doc["layers"]], names)
        top = doc["layers"][-1]["rgba"]
        for got in (alpha, top):                         # what blends, and what was corrected
            self.assertEqual(int(np.count_nonzero(got[..., 3])), 81 - 12 + 3)
            np.testing.assert_array_equal(got[got[..., 3] == 255], rest[got[..., 3] == 255])
        self.assertEqual(ls.names(), before)             # the set keeps each correction with its carrier
        self.assertEqual({ls.rest_patch_carrier(p) for p in (patch, side)}, {"front", "ground"})
        bare = ls.one_rest_layer()
        np.testing.assert_array_equal(bare.composite(), rest)
        ls.layers = [la for la in ls.layers if not ls.rest_patch_carrier(la)]
        self.assertIs(ls.one_rest_layer(), ls)           # nothing to correct, no such layer

    def test_a_psd_of_a_set_in_linear_light_shows_the_same_picture(self):
        import psd

        ls = layerset.LayerSet(40, 30, space="linear")
        ls.add("ground", np.full((30, 40, 4), (200, 180, 150, 255), np.uint8), role="background")
        arm = np.zeros((30, 40, 4), np.uint8)
        arm[5:25, 10:20] = (40, 60, 90, 255)
        arm[5:25, 9] = arm[5:25, 20] = (40, 60, 90, 128)
        ls.add("arm", arm, z=1)
        shown = ls.composite().astype(int)
        out = np.zeros((30, 40, 3))
        for row in psd.read(ls.export_psd(self.tmp / "linear.psd"))["layers"]:      # as a painting program blends, in sRGB
            a = row["rgba"][..., 3:] / 255
            out = row["rgba"][..., :3] * a + out * (1 - a)
        self.assertLessEqual(np.abs(np.rint(out) - shown[..., :3]).max(), 1)

    def test_layerexport_writes_tree_and_masks_beside_psd_ora_and_rich_parts(self):
        ls, _, _ = layer_fixture.build()
        link = {"to": "anna_arm_l", "why": "caller placement"}
        layer_tree.row_map(ls.tree)["coat_arm_l"]["moves_with"] = link
        src = ls.save(self.tmp / "stack")
        out_dir = self.tmp / "exp"
        mod = registry.run_module("layerexport")
        res_path = mod.run({"layerset": str(src), "formats": ["psd", "ora", "parts"], "verify": False},
                           out_dir, Path, None)
        doc = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["files"]["tree"], "tree.json")
        self.assertEqual(doc["files"]["masks"], "masks")
        self.assertTrue((out_dir / "tree.json").is_file())
        self.assertTrue((out_dir / "masks").is_dir())
        self.assertEqual(layer_tree.load(out_dir / "tree.json"), ls.tree)
        # Fixture's figure_shadow is multiply inside folder `anna`, so ORA lifts it and notes it in `baked`.
        self.assertTrue(any(b["layer"] == "figure_shadow" and b["rule"] == "isolation" and b.get("format") == "ora"
                            for b in doc["baked"]))
        self.assertEqual(doc["validate"], [])
        # PSD-only on the fixture needs nothing baked.
        res_psd = json.loads(mod.run({"layerset": str(src), "formats": ["psd"]}, self.tmp / "exp_psd", Path, None).read_text())
        self.assertEqual(res_psd["baked"], [])

        parts_doc = json.loads((out_dir / "parts_export/parts.json").read_text(encoding="utf-8"))
        self.assertEqual(parts_doc["camera"], ls.tree["camera"])
        self.assertEqual(parts_doc["picture"], ls.tree["picture"])
        by_name = {p["name"]: p for p in parts_doc["parts"]}
        door = by_name["door"]
        self.assertEqual(door["role"], "object")
        self.assertEqual(door["parent"], "wall")
        self.assertEqual(door["motion"]["kind"], "hinge")
        self.assertIn("made_share", door)
        self.assertIn("open", door)
        self.assertIsNotNone(door["depth"])
        sleeve = by_name["coat_arm_l"]
        self.assertEqual(sleeve["role"], "clothing")
        self.assertEqual(sleeve["of"], "coat")
        self.assertEqual(sleeve["parent"], "anna_arm_l")
        self.assertEqual(sleeve["moves_with"], link)
        self.assertEqual(sleeve["side"], "l")

        # Screen blend is reported in Live2D `baked` notes.
        ls.get("figure_shadow").blend = "screen"
        src2 = ls.save(self.tmp / "stack2")
        res2 = json.loads(mod.run({"layerset": str(src2), "formats": ["psd"]}, self.tmp / "exp2", Path, None).read_text())
        self.assertTrue(any(b["layer"] == "figure_shadow" and b["rule"] == "blend" for b in res2["baked"]))

    def test_layerset_load_reads_dict_tree_and_rows_alias(self):
        # Match the format written by layertruth scenes (tree: {file, sha256}, rows instead of parts).
        ls = layerset.LayerSet(16, 16)
        px = np.full((16, 16, 4), (50, 90, 120, 255), dtype=np.uint8)
        ls.add("sky", px, role="background")
        path = ls.save(self.tmp / "truth_like")
        tree_file = path.parent / "tree.json"
        tree_file.write_text(json.dumps({
            "schema": "artpipe.parttree/1", "picture": [0, 0, 16, 16],
            "camera": {"focal_px": 20.0, "by": "truth"},
            "rows": [{"name": "sky", "role": "scene", "parent": None}],
        }), encoding="utf-8")
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["tree"] = {"file": "tree.json", "sha256": layer_tree.file_digest(tree_file)}
        path.write_text(json.dumps(doc), encoding="utf-8")
        back = layerset.load(path)
        self.assertEqual([r["name"] for r in back.tree["parts"]], ["sky"])
        self.assertEqual(back.validate(), [])

    def test_uncovered_static_children_do_not_uncover_each_other(self):
        w, h = 100, 80
        ls = layerset.LayerSet(w, h)
        bg = np.full((h, w, 4), (100, 120, 140, 255), dtype=np.uint8)
        body = np.zeros((h, w, 4), dtype=np.uint8)
        body[20:60, 30:70] = (80, 100, 160, 255)
        badge = np.zeros((h, w, 4), dtype=np.uint8)
        badge[30:50, 40:60] = (220, 180, 40, 255)
        ls.add("bg", bg, role="background")
        ls.add("body", body, role="figure")
        ls.add("badge", badge, role="part")
        tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene", "parent": None},
                {"name": "body", "role": "character", "parent": None},
                {"name": "badge", "role": "clothing", "parent": "body"},
            ],
        }
        unc = layer_motion.uncovered(ls, tree, step=15.0, free=0.08)
        # Static child `badge` moves rigidly with its root `body`, so it never uncovers `body`.
        self.assertFalse(unc["body"].any())
        # The rigid figure group still uncovers the border of `bg` behind it!
        self.assertTrue(unc["bg"][22, 32])

    def _scene(self, src, **step):
        step = {"kind": "livesplash", "layerset": str(src), **step}
        registry.validate(step)
        out = registry.run_module("livesplash").run(step, self.tmp / f"out{len(list(self.tmp.iterdir()))}", Path, None)
        html = (out / "index.html").read_text(encoding="utf-8")
        scene = json.loads(re.search(r"const scene = (\{.*?\});\nconst canvas", html, re.S).group(1))
        return out, scene, json.loads((out / "review.json").read_text(encoding="utf-8"))

    def test_livesplash_drives_motions_from_tree(self):
        ls, _, _ = layer_fixture.build()
        out, scene, review = self._scene(ls.save(self.tmp / "stack"), play={"*": True})
        by_name = {p["name"]: p for p in scene["parts"]}
        # The arm rides on the hub, whose own tilted turn is sent once.
        self.assertEqual((by_name["wheel_arm_1"]["motion"], by_name["wheel_arm_1"]["chain"]), ("matrix", ["wheel_hub"]))
        self.assertEqual(len(scene["moves"]["wheel_hub"]["matrices"]), 72)
        # The door passes edge-on and has a back.
        self.assertIn("b", scene["moves"]["door"]["facing"])
        self.assertTrue((out / by_name["door"]["back"]["image"]).is_file())
        # The coat tail bends as a mesh, not along the chord.
        self.assertEqual(by_name["coat_tail"]["motion"], "mesh")
        self.assertEqual(len(by_name["coat_tail"]["frames_xy"]), 72)
        # Her limbs swing and no light is known: her shadow stays, and review.json says why.
        self.assertIsNone(by_name["figure_shadow"]["motion"])
        sh_row = next(s for s in review["shadows"] if s["layer"] == "figure_shadow")
        self.assertEqual(sh_row["of"], "anna")
        self.assertEqual((sh_row["mode"], sh_row["max_shift_px"]), ("left", 0.0))
        self.assertIn("left as drawn", sh_row["why"])

    def test_only_what_somebody_asked_for_moves_and_at_its_own_pace(self):
        ls, _, _ = layer_fixture.build()
        with self.assertRaisesRegex(ValueError, "nothing would move.*wheel_hub"):
            self._scene(ls.save(self.tmp / "still"))
        next(p for p in ls.tree["parts"] if p["name"] == "door")["motion"]["seconds"] = 9
        src = ls.save(self.tmp / "stack")
        _, scene, review = self._scene(src)
        self.assertEqual({n: m["period"] for n, m in scene["moves"].items()}, {"door": 9.0})
        self.assertIn({"name": "wheel_hub", "why": "nobody asked for it"}, review["still"])
        self.assertEqual(review["shadows"], [])
        _, scene, _ = self._scene(src, play={"wheel_hub": -20, "door": False})
        self.assertEqual({n: m["period"] for n, m in scene["moves"].items()}, {"wheel_hub": -20.0})
        with self.assertRaisesRegex(ValueError, "sky"):
            self._scene(src, play={"sky": 3})
        with self.assertRaisesRegex(ValueError, "leave motions out"):
            registry.validate({"kind": "livesplash", "layerset": "x", "motions": {"a": "wave"}, "play": {"a": 1}})

    def test_the_page_puts_every_corner_where_layer_motion_puts_it(self):
        """The products the page forms from single moves equal `matrix` over the whole chain."""
        import layer_motion
        ls, _, _ = layer_fixture.build()
        _, scene, _ = self._scene(ls.save(self.tmp / "stack"), play={"*": True})
        runs, _ = layer_motion.running(ls.tree, [la.name for la in ls.layers if la.visible], {"*": True},
                                       faces=[la.name for la in ls.layers])
        for part in scene["parts"]:
            if part["motion"] is None:
                continue
            x, y = part["x"], part["y"]
            corners = np.array([[x, y], [x + part["width"], y], [x, y + part["height"]]], float)
            for k in (0, 11, 40):
                got = np.array(part["frames_xy"][k]).reshape(-1, 2)[[0, 5, 42]] if part["motion"] == "mesh" else corners
                m = np.eye(3)
                for name in part["chain"]:
                    m = m @ np.array(scene["moves"][name]["matrices"][k]).reshape(3, 3)
                got = np.c_[got, np.ones(3)] @ m.T
                vals = {n: layer_motion.loop_value(r, k / 72) for n, r in runs.items()}
                if part["chain"] and part["chain"][0].startswith("__shadow__"):
                    sh_m = layer_motion.shadow_motion(ls.tree, part["name"], vals, box=ls.get(part["name"]).bbox())["matrix"]
                    want_h = np.c_[corners, np.ones(3)] @ sh_m.T
                    want = want_h[:, :2] / want_h[:, 2:]
                else:
                    want = layer_motion.points(ls.tree, part["name"], vals, corners)
                self.assertLess(np.abs(got[:, :2] / got[:, 2:] - want).max(), 0.05, part["name"])

    def test_cutoutrig_from_layerset_uses_finished_joint_paint_only(self):
        ls, _, _ = layer_fixture.build()
        src = ls.save(self.tmp / "stack")
        step = {"kind": "cutoutrig", "layerset": str(src), "count": 6, "fps": 12, "loop": True, "spacing": 8, "play": {"*": True, "wheel_hub": -0.25}}
        registry.validate(step)
        dest = self.tmp / "rig"
        dest.mkdir()
        rig_path = registry.run_module("cutoutrig").run(step, dest, Path, None)
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        self.assertEqual(rig["source"], "layerset")
        self.assertFalse(rig["joint_paint_added"])
        self.assertEqual((rig["loops"]["wheel_hub"], rig["loops"]["door"]), (-2, 1))
        told = {s["name"]: s["why"] for s in rig["still"]}
        self.assertIn("instead of 6", told["door"])  # half a second of clip cannot hold its loop
        self.assertNotIn("wheel_hub", told)
        self.assertEqual(len(rig["clips"][0]["frames"]), 6)
        self.assertTrue((dest / "layers.ora").is_file())
        self.assertTrue((dest / "frames/playback.json").is_file())
        # Exported layer rasters are byte-identical to the input layerset (no joint paint added!).
        for name in ("anna_arm_r", "coat_tail", "door", "door_back", "wheel_arm_1"):
            got = np.asarray(Image.open(dest / rig["layers"][name]).convert("RGBA"))
            np.testing.assert_array_equal(got, ls.get(name).rgba)
        # Frame 0 matches rest composite; later frames differ as parts move.
        f0 = np.asarray(Image.open(dest / rig["clips"][0]["frames"][0]).convert("RGBA"))
        f2 = np.asarray(Image.open(dest / rig["clips"][0]["frames"][2]).convert("RGBA"))
        self.assertGreater(int(np.abs(f2.astype(int) - f0.astype(int)).max()), 20)
        # Shadow motion is recorded in rig.json too.
        self.assertTrue(any(s["layer"] == "figure_shadow" and s["mode"] == "left" and s["why"] for s in rig["shadows"]))

    def test_ora_keeps_a_shadow_in_the_folder_that_holds_its_ground(self):
        ls = layerset.LayerSet(60, 40)
        full = np.full((40, 60, 4), (200, 200, 200, 255), dtype=np.uint8)
        def patch(x0, y0, x1, y1, colour):
            px = np.zeros((40, 60, 4), dtype=np.uint8)
            px[y0:y1, x0:x1] = colour
            return px
        ls.add("floor", full, role="background")
        ls.add("s1", patch(5, 30, 40, 38, (90, 90, 90, 255)), role="shadow", blend="multiply", group=("chair",))
        ls.add("seat", patch(10, 10, 40, 30, (150, 60, 40, 255)), group=("chair",))
        ls.add("s2", patch(12, 12, 30, 20, (90, 90, 90, 255)), role="shadow", blend="multiply", group=("chair", "cushion"))
        ls.add("cushion", patch(15, 8, 25, 16, (60, 90, 40, 255)), group=("chair", "cushion"))
        self.assertEqual(layerset.ora_folders(ls), {"floor": [], "s1": [], "seat": ["chair"], "s2": ["chair"], "cushion": ["chair", "cushion"]})
        self.assertEqual([(b["layer"], b["to_group"]) for b in layerset.ora_baked(ls)], [("s1", []), ("s2", ["chair"])])

    def test_a_leaf_seen_from_the_edge_keeps_fine_lines_whole(self):
        # Dark grooves on white, squeezed to a quarter: gathered pixels give an even tone, picked ones broken lines.
        run = registry.run_module("cutoutrig")
        px = np.full((80, 160, 4), 255, dtype=np.uint8)
        px[:, ::7, :3] = 0
        out = run._warp_rgba_projective(px, np.array([[0.25, 0.02, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), (160, 80))
        inner = out[10:70, 10:35, 0].astype(float)
        self.assertLess(inner.std(), 45.0)
        self.assertAlmostEqual(inner.mean(), 255 * 6 / 7, delta=12.0)

    def test_ora_rest_preview_keeps_a_carried_colour_correction(self):
        from io import BytesIO
        from zipfile import ZipFile
        from PIL import Image

        ls = layerset.LayerSet(8, 8)
        ground = np.full((8, 8, 4), (100, 110, 120, 255), np.uint8)
        ls.add("ground", ground, role="background")
        tint = np.zeros((8, 8, 3), np.int16)
        tint[2:4, 3:5] = (11, -7, 20)
        piece = np.zeros_like(ground)
        piece[0, 0] = (10, 20, 30, 255)
        ls.add("piece", piece, extra={"carry": {"residual": tint}})
        rest = ls.composite()
        self.assertTupleEqual(tuple(rest[2, 3]), (111, 103, 140, 255))
        with ZipFile(ls.export_ora(self.tmp / "ora_rest")) as z, Image.open(BytesIO(z.read("mergedimage.png"))) as im:
            np.testing.assert_array_equal(np.asarray(im), rest)

    def test_ora_uses_auto_isolation_and_lifts_nonnormal_grouped_layers(self):
        import xml.etree.ElementTree as ET
        import zipfile

        ls, _, _ = layer_fixture.build()
        ora = ls.export_ora(self.tmp / "ora")
        with zipfile.ZipFile(ora) as z:
            root = ET.fromstring(z.read("stack.xml"))
        top = root.find("stack")
        # All nested stacks use isolation="auto".
        nested = [st for st in top.iter("stack") if st is not top]
        self.assertTrue(nested)
        for st in nested:
            self.assertEqual(st.get("isolation"), "auto")
        # figure_shadow (multiply) is lifted directly under top stack at its exact z order.
        top_layers = [ch.get("name") for ch in top if ch.tag == "layer"]
        self.assertIn("figure_shadow", top_layers)
        # Normal layers stay inside their folders.
        all_leaves = [el.get("name") for el in top.iter("layer")][::-1]
        self.assertEqual(all_leaves, [la.name for la in ls.ordered()])

    def test_walk_uses_tree_roles_sides_and_joints_not_names(self):
        ls, _, _ = layer_fixture.build()
        # Run walk on original fixture and on a copy with all character parts renamed to opaque IDs.
        src1 = ls.save(self.tmp / "named")
        rename = {
            "anna": "ent_0", "anna_trunk": "ent_1", "anna_head": "ent_2",
            "anna_hair_back": "ent_3", "anna_hair_front": "ent_4",
            "anna_arm_r": "ent_5", "anna_arm_l": "ent_6",
            "anna_leg_r": "ent_7", "anna_leg_l": "ent_8",
            "coat": "ent_9", "coat_trunk": "ent_10", "coat_tail": "ent_11",
            "coat_arm_r": "ent_12", "coat_arm_l": "ent_13",
            "figure_shadow": "ent_14", "pole": "ent_15", "pole_front": "ent_16", "pole_back": "ent_17",
        }
        ls2 = ls.copy()
        for la in ls2.layers:
            if la.name in rename:
                la.name = rename[la.name]
        tree2 = ls2.tree
        for p in tree2["parts"]:
            if p["name"] in rename:
                p["name"] = rename[p["name"]]
            for k in ("parent", "of", "on", "stratum_of"):
                if p.get(k) in rename:
                    p[k] = rename[p[k]]
            if isinstance(p.get("over"), list):
                p["over"] = [rename.get(o, o) for o in p["over"]]
            if isinstance(p.get("held_by"), list):
                p["held_by"] = [rename.get(o, o) for o in p["held_by"]]
        for o in tree2.get("orders", ()):
            o["front"] = rename.get(o["front"], o["front"])
            o["behind"] = rename.get(o["behind"], o["behind"])
        self.assertEqual(ls2.validate(), [])
        src2 = ls2.save(self.tmp / "opaque")

        mod = registry.run_module("cutoutrig")
        d1, d2 = self.tmp / "rig1", self.tmp / "rig2"
        d1.mkdir()
        d2.mkdir()
        r1 = json.loads(mod.run({"kind": "cutoutrig", "layerset": str(src1), "motion": "walk", "count": 8, "fps": 8, "loop": True}, d1, Path, None).read_text())
        r2 = json.loads(mod.run({"kind": "cutoutrig", "layerset": str(src2), "motion": "walk", "count": 8, "fps": 8, "loop": True}, d2, Path, None).read_text())

        # Keyframes of every limb are identical regardless of opaque names!
        for orig, opq in (("anna_arm_r", "ent_5"), ("anna_arm_l", "ent_6"), ("anna_leg_r", "ent_7"), ("anna_leg_l", "ent_8")):
            self.assertEqual(r1["bones"][orig]["keys"], r2["bones"][opq]["keys"])
        # Verify contralateral counter-phase at quarter-cycle (frame 2 of 8):
        # r_arm and l_leg move in phase (positive peak); l_arm and r_leg move opposite (negative peak).
        ar_k2 = r2["bones"]["ent_5"]["keys"][2]["value"]
        al_k2 = r2["bones"]["ent_6"]["keys"][2]["value"]
        lr_k2 = r2["bones"]["ent_7"]["keys"][2]["value"]
        ll_k2 = r2["bones"]["ent_8"]["keys"][2]["value"]
        self.assertGreater(ar_k2, 20.0)
        self.assertLess(al_k2, -20.0)
        self.assertLess(lr_k2, -10.0)
        self.assertGreater(ll_k2, 10.0)

    def test_flow_blends_nonrepeating_texture_in_livesplash_and_cutoutrig(self):
        w, h = 160, 80
        ls = layerset.LayerSet(w, h)
        bg = np.full((h, w, 4), (40, 50, 60, 255), dtype=np.uint8)
        stream = np.zeros((h, w, 4), dtype=np.uint8)
        # Strong non-repeating horizontal colour gradient + diagonal ripples inside a tapered band.
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (xx >= 20) & (xx < 140) & (np.abs(yy - 40) <= 14 - 0.04 * np.abs(xx - 80))
        t = (xx - 20.0) / 120.0
        ripple = 22.0 * np.sin(xx * 0.25 + yy * 0.35)
        stream[mask, 0] = np.clip(30 + 170 * t + ripple, 0, 255)[mask].astype(np.uint8)
        stream[mask, 1] = np.clip(90 + 80 * (1.0 - t) + ripple, 0, 255)[mask].astype(np.uint8)
        stream[mask, 2] = np.clip(210 - 110 * t + ripple, 0, 255)[mask].astype(np.uint8)
        stream[mask, 3] = 255
        ls.add("bg", bg, role="background")
        ls.add("stream", layerset.bleed_colour(stream, 2), role="effect")
        ls.tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "parts": [
                {"name": "bg", "role": "scene", "parent": None, "box": [0, 0, w, h]},
                {"name": "stream", "role": "effect", "parent": None, "box": ls.get("stream").bbox(),
                 "motion": {"kind": "flow", "line": [[20, 40], [140, 40]], "range": [30, 60], "seconds": 2.0}},
            ],
        }
        self.assertEqual(ls.validate(), [])
        src = ls.save(self.tmp / "flow_stack")

        # 1) livesplash
        out, scene, rev = self._scene(src)
        by_name = {p["name"]: p for p in scene["parts"]}
        self.assertEqual(by_name["stream"]["motion"], "flow")
        self.assertTrue((out / by_name["stream"]["flow"]["more"]).is_file())
        fl = rev["flow"][0]
        self.assertTrue(fl["blended"])
        self.assertGreater(fl["seam_before"]["mean"], 80.0)
        self.assertLess(fl["seam_after"]["mean"], 12.0)
        self.assertLess(fl["max_step_after"], 15.0)

        # 2) cutoutrig
        rig_dir = self.tmp / "flow_rig"
        rig_dir.mkdir()
        rig_path = registry.run_module("cutoutrig").run(
            {"kind": "cutoutrig", "layerset": str(src), "count": 6, "fps": 6, "loop": True},
            rig_dir, Path, None,
        )
        rig = json.loads(rig_path.read_text(encoding="utf-8"))
        self.assertEqual(len(rig["flow"]), 1)
        self.assertTrue(rig["flow"][0]["blended"])
        f0 = np.asarray(Image.open(rig_dir / rig["clips"][0]["frames"][0]).convert("RGBA"))
        f3 = np.asarray(Image.open(rig_dir / rig["clips"][0]["frames"][3]).convert("RGBA"))
        # Outside the stream outline, pixels remain untouched background!
        np.testing.assert_array_equal(f0[~mask], bg[~mask])
        np.testing.assert_array_equal(f3[~mask], bg[~mask])
        # Inside the stream outline, texture genuinely scrolls!
        self.assertGreater(int(np.abs(f3[mask, :3].astype(int) - f0[mask, :3].astype(int)).max()), 40)

    def test_shadow_plane_projection_in_livesplash_and_cutoutrig(self):
        # Hinged door casting a shadow onto an exact 3D ground plane under directional light.
        w, h = 240, 180
        focal = 280.0
        K = np.array([[focal, 0.0, w / 2.0], [0.0, focal, h / 2.0], [0.0, 0.0, 1.0]])
        # Ground plane at y = 0.45 in camera space (z from 3.0 to 5.0, x from -1.0 to 1.0).
        g3 = np.array([[-1.0, 0.45, 5.0], [1.0, 0.45, 5.0], [1.0, 0.45, 3.0], [-1.0, 0.45, 3.0]])
        g_uv = (g3 @ K.T); g_uv = g_uv[:, :2] / g_uv[:, 2:3]
        # Vertical door hinged on left at (-0.3, -0.45..0.45, 4.0), width 0.5 along +x.
        d3 = np.array([[-0.3, -0.45, 4.0], [-0.3, 0.45, 4.0], [0.2, 0.45, 4.0], [0.2, -0.45, 4.0]])
        d_uv = (d3 @ K.T); d_uv = d_uv[:, :2] / d_uv[:, 2:3]
        L_dir = np.array([-0.4, -1.0, -0.3])  # light from upper-left-front
        d_ray = -L_dir / np.linalg.norm(L_dir)
        # Cast rest door corners onto ground plane y = 0.45.
        t_hit = (0.45 - d3[:, 1]) / d_ray[1]
        s3_rest = d3 + t_hit[:, None] * d_ray[None, :]
        s_uv_rest = (s3_rest @ K.T); s_uv_rest = s_uv_rest[:, :2] / s_uv_rest[:, 2:3]

        import cv2
        ls = layerset.LayerSet(w, h)
        ground = np.full((h, w, 4), (160, 150, 135, 255), dtype=np.uint8)
        sh_img = np.zeros((h, w, 4), dtype=np.uint8)
        cv2.fillPoly(sh_img, [np.rint(s_uv_rest).astype(np.int32)], (120, 120, 120, 255))
        door_img = np.zeros((h, w, 4), dtype=np.uint8)
        cv2.fillPoly(door_img, [np.rint(d_uv).astype(np.int32)], (150, 95, 55, 255))
        ls.add("ground", ground, role="background")
        ls.add("door_shadow", sh_img, role="shadow", blend="multiply")
        ls.add("door", door_img, role="element")
        ls.tree = {
            "schema": "artpipe.parttree/1", "width": w, "height": h,
            "camera": {"focal_px": focal, "by": "caller"},
            "light": {"dir": L_dir.tolist(), "by": "caller"},
            "parts": [
                {"name": "ground", "role": "scene", "parent": None, "box": [0, 0, w, h],
                 "plane": g_uv.tolist(), "size": [2.0, 2.0]},
                {"name": "door_shadow", "role": "shadow", "of": "door", "on": "ground", "parent": None,
                 "box": ls.get("door_shadow").bbox()},
                {"name": "door", "role": "object", "parent": None, "box": ls.get("door").bbox(),
                 "motion": {"kind": "hinge", "range": [-40, 50], "plane": d_uv.tolist(), "size": [0.9, 0.5], "seconds": 4.0}},
            ],
        }
        self.assertEqual(ls.validate(), [])
        # Exact analytical verification at both positive (+45) and negative (-30) hinge angles!
        for ang in (45.0, -30.0):
            th = np.radians(ang)
            r2_a = np.array([np.cos(th), 0.0, -np.sin(th)])
            d3_a = np.array([[-0.3, -0.45, 4.0], [-0.3, 0.45, 4.0],
                             [-0.3, 0.45, 4.0] + 0.5 * r2_a, [-0.3, -0.45, 4.0] + 0.5 * r2_a])
            s3_a = d3_a + ((0.45 - d3_a[:, 1]) / d_ray[1])[:, None] * d_ray[None, :]
            s_uv_a = (s3_a @ K.T); s_uv_a = s_uv_a[:, :2] / s_uv_a[:, 2:3]
            sh_res = layer_motion.shadow_motion(ls.tree, "door_shadow", {"door": ang})
            self.assertEqual(sh_res["mode"], "plane", f"ang={ang}")
            self.assertEqual(sh_res["on"], "ground")
            self.assertGreater(sh_res["opacity"], 0.0)
            got_h = np.c_[s_uv_rest, np.ones(4)] @ sh_res["matrix"].T
            got_uv = got_h[:, :2] / got_h[:, 2:3]
            np.testing.assert_allclose(got_uv, s_uv_a, atol=1e-4)

        # Planes know only their proportion: a ground told in another unit gives the same shadow, a wrong light is refused.
        runs = ["door"]
        for unit in (1.0, 1.3, 0.4):
            tree_u = json.loads(json.dumps(ls.tree))
            tree_u["parts"][0]["size"] = [2.0 * unit, 2.0 * unit]
            fit = layer_motion.shadow_fits(tree_u, ls.ordered(), runs)["door_shadow"]
            self.assertAlmostEqual(fit["unit"] * unit, 1.0, delta=0.05)
            self.assertGreater(fit["match"], 0.8)
            sh = layer_motion.shadow_motion(tree_u, "door_shadow", {"door": 45.0}, fit=fit)
            ref = layer_motion.shadow_motion(ls.tree, "door_shadow", {"door": 45.0})
            a, b = (np.c_[s_uv_rest, np.ones(4)] @ m["matrix"].T for m in (sh, ref))
            self.assertLess(np.abs(a[:, :2] / a[:, 2:] - b[:, :2] / b[:, 2:]).max(), 6.0)
        tree_l = json.loads(json.dumps(ls.tree))
        tree_l["light"]["dir"][0] *= -1.0
        fit = layer_motion.shadow_fits(tree_l, ls.ordered(), runs)["door_shadow"]
        self.assertLess(fit["match"], layer_motion.SHADOW_MATCH)
        sh = layer_motion.shadow_motion(tree_l, "door_shadow", {"door": 45.0}, fit=fit)
        self.assertIn("do not explain", sh["why"])

        # Static parent's shadow (`of: "frame"`) must stay still when its child (`parent: "frame"`) moves.
        tree_frame = {
            **ls.tree,
            "parts": [
                *ls.tree["parts"],
                {"name": "frame", "role": "object", "parent": None, "box": [10, 10, 40, 100]},
                {"name": "frame_shadow", "role": "shadow", "of": "frame", "parent": None, "box": [10, 100, 40, 120]},
            ],
        }
        tree_frame["parts"][2] = {**tree_frame["parts"][2], "parent": "frame"}
        self.assertEqual(layer_motion.caster_drivers(tree_frame, "frame_shadow", ["door"]), [])
        self.assertEqual(layer_motion.shadow_motion(tree_frame, "frame_shadow", {"door": 30.0})["mode"], "rest")

        # Receiver clipping: a shadow with `over: ["post"]` must stay strictly inside `post` when its caster shifts it.
        ls_clip = layerset.LayerSet(120, 80)
        sky = np.full((80, 120, 4), (180, 200, 230, 255), dtype=np.uint8)
        post = np.zeros((80, 120, 4), dtype=np.uint8)
        post[20:70, 20:50] = (150, 140, 130, 255)
        sh_p = np.zeros((80, 120, 4), dtype=np.uint8)
        sh_p[30:60, 25:45] = (60, 60, 60, 255)
        mover = np.zeros((80, 120, 4), dtype=np.uint8)
        mover[10:25, 25:45] = (200, 90, 60, 255)
        ls_clip.add("sky", sky, role="background")
        ls_clip.add("post", post, role="element")
        ls_clip.add("sh_p", sh_p, role="shadow", blend="multiply")
        ls_clip.add("mover", mover, role="element")
        ls_clip.tree = {
            "schema": "artpipe.parttree/1", "width": 120, "height": 80,
            "parts": [
                {"name": "sky", "role": "scene", "parent": None, "box": [0, 0, 120, 80]},
                {"name": "post", "role": "object", "parent": None, "box": [20, 20, 50, 70]},
                {"name": "sh_p", "role": "shadow", "of": "mover", "over": ["post"], "parent": "post", "box": [25, 30, 45, 60]},
                {"name": "mover", "role": "object", "parent": None, "box": [25, 10, 45, 25],
                 "joint": {"x": 35, "y": 17}, "motion": {"kind": "slide", "range": [0, 50], "to": [85, 17], "seconds": 2.0}},
            ],
        }
        c_src = ls_clip.save(self.tmp / "clip_stack")
        _, c_scene, _ = self._scene(c_src)
        sh_part = next(p for p in c_scene["parts"] if p["name"] == "sh_p")
        self.assertIn("clip", sh_part)
        c_rig_dir = self.tmp / "clip_rig"
        c_rig_dir.mkdir()
        c_rig = json.loads(registry.run_module("cutoutrig").run(
            {"kind": "cutoutrig", "layerset": str(c_src), "count": 4, "fps": 4, "loop": True},
            c_rig_dir, Path, None,
        ).read_text())
        # At frame 1 (max shift right by +50 px), sky to the right of `post` (x >= 55, y in 30..60) must stay untouched sky!
        f1 = np.asarray(Image.open(c_rig_dir / c_rig["clips"][0]["frames"][1]).convert("RGBA"))
        np.testing.assert_array_equal(f1[30:60, 55:110], sky[30:60, 55:110])

        # Verify livesplash and cutoutrig both move `door_shadow` on `ground`!
        src = ls.save(self.tmp / "sh_stack")
        _, scene, rev = self._scene(src)
        self.assertEqual(rev["shadows"][0]["mode"], "plane")
        self.assertEqual(rev["shadows"][0]["on"], "ground")
        self.assertGreater(rev["shadows"][0]["max_shift_px"], 5.0)
        rig_dir = self.tmp / "sh_rig"
        rig_dir.mkdir()
        rig = json.loads(registry.run_module("cutoutrig").run(
            {"kind": "cutoutrig", "layerset": str(src), "count": 4, "fps": 4, "loop": True},
            rig_dir, Path, None,
        ).read_text())
        self.assertEqual(rig["shadows"][0]["mode"], "plane")
        self.assertEqual(rig["shadows"][0]["on"], "ground")

    def test_rig_files_follow_the_tree_with_and_without_a_bend(self):
        ls, paint = layerset.LayerSet(200, 200), np.full((200, 200, 4), (90, 120, 160, 255), np.uint8)

        def part(name, x0, y0, x1, y1):
            rgba = np.zeros_like(paint)
            rgba[y0:y1, x0:x1] = paint[y0:y1, x0:x1]
            ls.add(name, rgba)

        for name, *box in (("post", 5, 150, 25, 190), ("upper", 40, 20, 60, 100), ("lower", 40, 90, 60, 160),
                           ("sign", 120, 20, 180, 40), ("door", 120, 60, 160, 120), ("reed", 170, 100, 176, 180)):
            part(name, *box)
        turn = {"kind": "turn", "range": [-20, 40], "seconds": 2}
        ls.tree = {"schema": "artpipe.parttree/1", "width": 200, "height": 200, "parts": [
            {"name": "post"}, {"name": "upper", "joint": {"x": 50, "y": 20}, "motion": turn},
            {"name": "lower", "parent": "upper", "joint": {"x": 50, "y": 95}, "motion": {**turn, "range": [-50, 30]}},
            {"name": "sign", "joint": {"x": 122, "y": 30}, "motion": turn},
            {"name": "door", "motion": {"kind": "hinge", "range": [0, 30], "size": [3, 2],
                                        "plane": [[120, 60], [120, 120], [160, 120], [160, 60]]}},
            {"name": "reed", "motion": {"kind": "bend", "range": [-9, 9], "line": [[173, 180], [173, 100]]}}],
            "bend_groups": [{"driver": "lower", "members": ["lower", "upper"], "pivot": [50, 95],
                             "zone": [[50, 85], [50, 105]]}]}
        self.assertEqual(ls.validate(), [])
        dest = self.tmp / "rigs"
        done = json.loads(registry.run_module("layerexport").run(
            {"layerset": str(ls.save(self.tmp / "rig_src")), "formats": ["spine", "dragonbones"]}, dest, Path, None).read_text())
        self.assertEqual(sorted(done["left_out"]), ["door", "reed"])
        spine = json.loads((dest / "spine/skeleton.json").read_text())
        dragon = json.loads((dest / "dragonbones/skeleton.json").read_text())["armature"][0]
        skin = {k: v[k] for k, v in spine["skins"][0]["attachments"].items()}
        self.assertEqual({k for k, v in skin.items() if v.get("type") == "mesh"}, {"upper", "lower", "sign"})
        self.assertEqual(len(skin["sign"]["vertices"]), 8)                # no bend: a plain quad that turns
        self.assertEqual(set(spine["animations"]), {"upper", "lower", "sign"})
        self.assertEqual(set(spine["animations"]["lower"]["attachments"]["default"]), {"upper", "lower"})
        for clip in dragon["animation"]:
            name = clip["name"]
            lo, hi = layer_tree.row_map(ls.tree)[name]["motion"]["range"]
            for line in clip["ffd"]:
                rest = np.reshape(skin[line["slot"]]["vertices"], (-1, 2)) * [1, -1]
                keys = spine["animations"][name]["attachments"]["default"][line["slot"]][line["slot"]]["deform"]
                for at in (0, 13, 32):
                    want = layer_motion.points(ls.tree, line["slot"], {name: lo + (hi - lo) * at / 32}, rest) - rest
                    for got in (np.reshape(line["frame"][at]["vertices"], (-1, 2)),
                                np.reshape(keys[at]["vertices"], (-1, 2)) * [1, -1]):
                        self.assertLess(np.abs(got - want).max(), .6)
        # The whole arm turns at the shoulder too, and both pieces stay together at the elbow.
        both = {"upper": 40, "lower": 30}
        seam = [[42, 95], [58, 95]]
        np.testing.assert_allclose(*(layer_motion.points(ls.tree, n, both, seam) for n in ("upper", "lower")))
        self.assertGreater(np.abs(layer_motion.points(ls.tree, "upper", {"upper": 40}, seam) - seam).max(), 20)

    def test_a_lifted_arm_leaves_as_a_bone_that_bends_it(self):
        ls, paint = layerset.LayerSet(200, 200), np.full((200, 200, 4), (90, 120, 160, 255), np.uint8)
        for name, x0, y0, x1, y1 in (("body", 20, 20, 60, 180), ("arm", 55, 30, 75, 150), ("tool", 60, 140, 90, 150), ("arm_rest", 54, 29, 76, 151)):
            rgba = np.zeros_like(paint)
            rgba[y0:y1, x0:x1] = paint[y0:y1, x0:x1]
            ls.add(name, rgba)
        ls.get("arm_rest").extra.update(rest_only=True, seen_of="arm")
        turn = {"kind": "turn", "range": [-30, 30]}
        ls.tree = {"schema": "artpipe.parttree/1", "width": 200, "height": 200, "parts": [
            {"name": "body"}, {"name": "arm", "parent": "body", "joint": {"x": 65, "y": 45},
                               "motion": {"kind": "bend", "range": [-40, 40], "line": [[65, 50], [65, 80]]}},
            {"name": "tool", "parent": "arm", "joint": {"x": 65, "y": 145}, "motion": turn}, {"name": "arm_rest", "parent": "arm"}]}
        done = json.loads(registry.run_module("layerexport").run(
            {"layerset": str(ls.save(self.tmp / "arm_src")), "formats": ["spine", "dragonbones"]}, self.tmp / "arm", Path, None).read_text())
        self.assertEqual(done["left_out"], {})
        spine, dragon = (json.loads((self.tmp / "arm" / kind / "skeleton.json").read_text()) for kind in ("spine", "dragonbones"))
        dragon = dragon["armature"][0]
        self.assertEqual(spine["bones"][1], {"name": "arm", "parent": "root", "x": 65, "y": -65})
        self.assertEqual(dragon["bone"][1], {"name": "arm", "parent": "root", "transform": {"x": 65, "y": 65}})
        swing = spine["animations"]["arm"]
        self.assertEqual([key["value"] for key in swing["bones"]["arm"]["rotate"]], [15, -15])       # its y axis points up
        self.assertEqual(swing["slots"]["arm_rest"]["attachment"][0]["name"], None)
        clip = next(clip for clip in dragon["animation"] if clip["name"] == "arm")
        self.assertEqual([key["rotate"] for key in clip["bone"][0]["rotateFrame"]], [-15, 15])
        self.assertEqual([(slot["name"], slot["displayFrame"][0]["value"]) for slot in clip["slot"]], [("arm_rest", -1)])

        def turned(xy, degrees):
            a = np.radians(degrees)
            return (xy - [65, 65]) @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]] + [65, 65]

        for name in ("arm", "tool"):
            mesh = spine["skins"][0]["attachments"][name][name]
            values, held = iter(mesh["vertices"]), []
            for count in values:
                held.append([[next(values) for _ in range(4)] for _ in range(count)])
            shown = dragon["skin"][0]["slot"][[part["name"] for part in dragon["skin"][0]["slot"]].index(name)]["display"][0]
            weights, rest = iter(shown["weights"]), np.reshape(shown["vertices"], (-1, 2))
            other = [{next(weights): next(weights) for _ in range(count)} for count in weights]
            self.assertEqual(len(held), len(mesh["uvs"]) // 2)
            for degrees in (-15, 0, 15):
                stands = {0: np.zeros(2), 1: np.array([65, 65])}
                got = np.array([sum(w * (at if k == 0 else turned(at, degrees)) for k, x, y, w in row for at in [stands[k] + [x, -y]]) for row in held])
                want = layer_motion.points(ls.tree, name, {"arm": degrees}, rest)
                self.assertLess(np.abs(got - want).max(), 1.5)
                again = np.array([sum(w * (at if k == 0 else turned(at, degrees)) for k, w in row.items()) for at, row in zip(rest, other)])
                np.testing.assert_allclose(again, got, atol=.02)
            self.assertEqual([bone for bone in shown["bonePose"][::7]], [0, 1])
        # The tool keeps its own clip, with the offset once for each bone that holds a vertex.
        mesh = spine["skins"][0]["attachments"]["tool"]["tool"]
        keys = spine["animations"]["tool"]["attachments"]["default"]["tool"]["tool"]["deform"]
        self.assertEqual(len(keys[0]["vertices"]), 2 * (len(mesh["vertices"]) - len(mesh["uvs"]) // 2) // 4)

    def test_a_rig_export_without_any_motion_is_the_picture(self):
        ls = layerset.LayerSet(20, 20)
        ls.add("only", np.full((20, 20, 4), 255, np.uint8))
        done = json.loads(registry.run_module("layerexport").run(
            {"layerset": str(ls.save(self.tmp / "still")), "formats": ["spine", "dragonbones"]}, self.tmp / "out", Path, None).read_text())
        self.assertEqual(done["left_out"], {})
        self.assertEqual(json.loads((self.tmp / "out/spine/skeleton.json").read_text())["animations"], {})


if __name__ == "__main__":
    unittest.main()
