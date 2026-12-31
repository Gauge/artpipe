"""Single work on single layers of a finished set: what it hands over, and that all else stays. The modules that draw are stood in for."""
from __future__ import annotations

import importlib.machinery
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

import layer_cleanup  # noqa: E402
import layer_fields  # noqa: E402
import layer_move  # noqa: E402
import layer_work as lw  # noqa: E402
import layerset  # noqa: E402
from PIL import Image, ImageColor, ImageFilter  # noqa: E402

W, H = 160, 120


def disc(cx, cy, rx, ry, soft=0):
    y, x = np.mgrid[0:H, 0:W]
    m = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).filter(ImageFilter.GaussianBlur(soft / 2)) if soft else m) / 255


def scene(soft=0):
    """A cart behind a post on a wall, as a finished set: (layers, picture)."""
    y, x = np.mgrid[0:H, 0:W]
    wall = np.dstack([90 + x // 2, 120 + y // 2, np.full_like(x, 150)]).astype(np.uint8)
    cart, post = disc(70, 60, 45, 30, soft), disc(100, 60, 12, 50, soft)
    rows = [{"name": "wall", "role": "scene", "rgba": np.dstack([wall, np.full((H, W), 255, np.uint8)])},
            {"name": "cart", "role": "object", "rgba": np.dstack([np.full((H, W), 200), 60 + x, 40 + y, np.rint(cart * 255)]).astype(np.uint8),
             "joint": {"x": 30, "y": 60, "half": 5}, "motion": {"kind": "swing", "range": [-20, 20]}},
            {"name": "post", "role": "object", "rgba": np.dstack([np.full((H, W, 3), 40), np.rint(post * 255)]).astype(np.uint8)}]
    if not soft:
        rows[1]["rgba"][post > 0, 3] = 0                    # what the post hides is not there yet
    flat = np.zeros((H, W, 3))
    for r in rows:
        a = r["rgba"][..., 3:] / 255
        flat = flat * (1 - a) + r["rgba"][..., :3] * a
    picture = np.rint(flat).astype(np.uint8)
    layers, _ = layer_fields.assemble(picture, rows, profile="rig", name="scene")
    layer_cleanup.restore_exact(layers, picture, tolerance=.5)
    return layers, np.dstack([picture, np.full((H, W), 255, np.uint8)])


def halves(old, soft=0):
    """The layer as two pieces with a common soft edge: (rows, tree)."""
    x = np.mgrid[0:H, 0:W][1]
    cut = int(x[old[..., 3] > 0].mean())
    left = np.clip((cut - x) / max(soft, 1) + .5, 0, 1) if soft else (x < cut).astype(float)
    a = old[..., 3] / 255
    front = old.copy()
    front[..., 3] = np.rint(a * left * 255)
    behind = old.copy()
    behind[..., 3] = np.rint(np.divide(a * (1 - left), 1 - a * left, out=np.zeros_like(a), where=a * left < 1) * 255)
    tree = {"schema": "artpipe.parttree/1", "width": W, "height": H, "parts": [{"name": "box", "role": "object"}, {"name": "wheel", "role": "object", "parent": "box",
            "joint": {"x": 40, "y": 70, "half": 4}, "motion": {"kind": "turn", "range": [0, 360]}}]}
    return [{"name": "box", "role": "object", "rgba": behind}, {"name": "wheel", "role": "object", "rgba": front}], tree


def module(name, **calls):
    """A stand-in for a module that is not in this version."""
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, None)
    m.__dict__.update(calls)
    return mock.patch.dict(sys.modules, {name: m})


def whole_proposal(propose):
    """Fake the learned RGBA, then use the actual connected transfer."""
    import layer_rounds

    def connected(rgb, alpha, thing, tree, **kw):
        result = propose(rgb, alpha, thing, tree, **kw)
        if not result.get("accepted"):
            return result
        cover = thing["cover_mask"]
        if not cover.any():
            return {"accepted": False, "reason": "no cover mask"}
        full = result["full_rgba"]
        draft = np.where((full[..., 3] > 0)[..., None], full[..., :3], rgb)
        return {**result, "draft_rgb": draft,
                "prepared": layer_rounds.connected_whole_plate(rgb, draft, cover, seam="off")}
    return mock.patch.object(layer_rounds, "whole_thing", side_effect=connected)


def splitter(soft=0, spoil=0):
    def apart(rgba, tree, **kw):
        apart.asked = [p["say"] for p in tree["parts"]]
        rows, parts = halves(rgba, soft)
        if spoil:
            rows[0]["rgba"] = rows[0]["rgba"][:, ::-1].copy()
        return rows, parts
    return module("layer_apart", apart=apart, to_assembly_rows=lambda r: r, propose_tree=lambda kind, subject: {"parts": [{"name": "box"}, {"name": "wheel", "over": ["box"]}], "questions": ["How many wheels?"]})


class WorkTests(unittest.TestCase):
    def test_a_missing_piece_says_so(self):
        with mock.patch.object(lw.importlib.util, "find_spec", return_value=None):
            self.assertIn("`layer_apart` is not in this version", lw.missing("apart"))
            with self.assertRaisesRegex(lw.Refused, "not in this version"):
                lw.run(*scene(), "apart", "cart", into=["box"])
        self.assertIn("There is no work called", lw.missing("polish"))

    def test_a_divided_layer_keeps_the_picture_with_soft_edges_and_moves(self):
        for soft in (0, 1, 3, 10):
            layers, picture = scene(soft)
            with self.subTest(soft=soft), splitter(soft):
                was = layers.copy()
                out, rep = lw.run(layers, picture, "apart", "cart", say="hand cart", into=["box", "wheel"])
                self.assertTrue(rep["rest"]["ok"])
                self.assertEqual(rep["new"], ["box", "wheel"])
                self.assertEqual([la.name for la in out.ordered()], ["wall", "box", "wheel", "post"])
                for n in ("wall", "post"):
                    self.assertTrue(np.array_equal(out.get(n).rgba, was.get(n).rgba))
                self.assertTrue(np.array_equal(layers.get("cart").rgba, was.get("cart").rgba))
                cart, box = lw.row(out.tree, "cart"), lw.row(out.tree, "box")
                self.assertEqual((cart["motion"]["kind"], box["parent"], lw.row(out.tree, "wheel")["parent"]), ("swing", "cart", "box"))
                stack = layer_move.Stack(out)
                full = [0, 0, W, H]
                still = stack.stack({}, full)
                for driver in ("cart", "wheel"):
                    self.assertGreater(np.abs(stack.stack({driver: 20.}, full) - still).max(-1).__gt__(.1).sum(), 60)

    def test_the_result_survives_saving_and_is_told_in_words_and_one_picture(self):
        layers, picture = scene()
        with splitter(), tempfile.TemporaryDirectory() as tmp:
            out, rep = lw.run(layers, picture, "apart", "cart", into=["box", "wheel"])
            again = layerset.load(out.save(Path(tmp) / "set"))
            self.assertEqual(again.provenance[-1]["new"], ["box", "wheel"])
            self.assertIn("cart now is 2 layers, from back to front: box", lw.words(layers, out, rep))
            with Image.open(lw.look(layers, out, rep, picture, tmp)) as im:
                self.assertGreater(im.height, 500)

    def test_pieces_that_do_not_give_back_the_layer_are_refused(self):
        layers, picture = scene()
        with splitter(spoil=1), mock.patch.object(layer_cleanup, "restore_exact", return_value=0):
            with self.assertRaisesRegex(lw.Refused, "Put together again, the pieces of cart differ"):
                lw.run(layers, picture, "apart", "cart", into=["box", "wheel"])

    def test_apart_asks_for_the_parts(self):
        with splitter(), self.assertRaisesRegex(lw.Refused, r"A first idea: box \(stratum back\), wheel \(stratum front\)\. How many wheels"):
            lw.run(*scene(), "apart", "cart")

    def test_a_proposal_without_order_goes_from_front_to_back(self):
        with splitter(), mock.patch.object(sys.modules["layer_apart"], "propose_tree", lambda kind, subject: {"parts": [{"name": n} for n in ("lid", "band", "box")]}):
            with self.assertRaisesRegex(lw.Refused, r"lid \(stratum front\), band \(stratum none\), box \(stratum back\)"):
                lw.run(*scene(), "apart", "cart")

    def test_what_the_caller_says_of_a_part_reaches_its_row(self):
        layers, picture = scene()
        with splitter():
            out, _ = lw.run(layers, picture, "apart", "cart", into=[{"name": "wheel", "say": "wheel", "part": "front wheel", "stratum": "none"},
                                                                    {"name": "body", "say": "body", "parts": [{"name": "box", "say": "box", "parent": "wheel"}]}])
            wheel, box = lw.row(out.tree, "wheel"), lw.row(out.tree, "box")
            self.assertEqual((wheel["part"], wheel["stratum"], box["parent"]), ("front wheel", "none", "wheel"))
            with self.assertRaisesRegex(lw.Refused, "box should hang on axle, which is not among"):
                lw.run(layers, picture, "apart", "cart", into=["wheel", {"name": "box", "say": "box", "parent": "axle"}])

    def test_a_set_without_a_tree_can_be_divided(self):
        layers, picture = scene()
        layers.tree = None
        with splitter():
            out, rep = lw.run(layers, picture, "apart", "cart", into=["box", "wheel"])
        self.assertTrue(rep["rest"]["ok"])
        self.assertEqual([lw.row(out.tree, n)["role"] for n in ("wall", "cart", "box")], ["scene", "object", "object"])
        self.assertIsNone(layers.tree)

    def test_again_with_other_words_keeps_later_work_on_others(self):
        layers, picture = scene()
        with splitter():
            one, _ = lw.run(layers, picture, "apart", "cart", into=["box", "wheel"])
            two, _ = lw.run(one, picture, "apart", "post", into=["box", "wheel"])
            self.assertEqual({"post_box", "post_wheel"} & set(two.names()), {"post_box", "post_wheel"})
            with self.assertRaisesRegex(lw.Refused, "already divided into box"):
                lw.run(two, picture, "apart", "cart", into=["box", "wheel"])
            three, rep = lw.run(two, picture, "apart", "cart", into=["box", "wheel"], say="a barrow", before=layers)
        self.assertEqual(sorted(three.names()), sorted(two.names()))
        self.assertTrue(np.array_equal(three.get("post_box").rgba, two.get("post_box").rgba))
        back, _ = lw.run(two, picture, "back", "cart", before=layers)
        self.assertEqual([la.name for la in back.ordered()], ["wall", "cart", "post_box", "post_wheel"])
        self.assertTrue(np.array_equal(back.get("cart").rgba, layers.get("cart").rgba))
        self.assertEqual(lw.row(back.tree, "cart"), lw.row(layers.tree, "cart"))

    def test_pieces_can_be_joined_first(self):
        layers, picture = scene()
        with splitter():
            one, _ = lw.run(layers, picture, "apart", "cart", into=["box", "wheel"])
            two, rep = lw.run(one, picture, "apart", "cart", along=["box", "wheel"], into=["wheel", "box"])
            self.assertEqual((sorted(two.names()), rep["rest"]["ok"]), (sorted(one.names()), True))
            self.assertEqual(lw.row(two.tree, "cart")["motion"]["kind"], "swing")
            three, _ = lw.run(one, picture, "apart", "post", along=["wheel"], into=["box", "wheel"])
            self.assertEqual([lw.row(three.tree, n)["parent"] for n in ("post_box", "wheel")], ["post", "post_box"])
            back, _ = lw.run(three, picture, "back", "post", before=one)
            for n in one.names():
                self.assertTrue(np.array_equal(back.get(n).rgba, one.get(n).rgba), n)
                self.assertEqual(lw.row(back.tree, n), lw.row(one.tree, n))
            with self.assertRaisesRegex(lw.Refused, "no layer 'nose'"):
                lw.run(one, picture, "apart", "post", along=["nose"], into=["a"])

    def test_hidden_paint_is_laid_only_under_a_cover(self):
        for soft in (0, 1, 3, 10):
            layers, picture = scene(soft)
            layers.get("cart").rgba[disc(100, 60, 6, 40) > 0, 3] = 0
            paint = np.dstack([np.full((H, W), 200), np.full((H, W), 90), np.full((H, W), 60)]).astype(np.uint8)
            offer = {"accepted": True, "full_rgba": np.dstack([paint, (disc(70, 60, 45, 30, soft) * 255).astype(np.uint8)]),
                     "candidate_id": "whole_1", "facts": {"candidate_seed": 5}}
            seen = []
            with self.subTest(soft=soft), whole_proposal(lambda pic, vis, thing, tree, **kw: seen.append(thing) or offer):
                want = layers.composite()
                if soft == 10:
                    self.assertFalse((lw.cover(layers, "cart") >= 1).any())
                    with self.assertRaisesRegex(lw.Refused, "nothing was laid"):
                        lw.run(layers, want, "whole", "cart", say="a hand cart")
                    np.testing.assert_array_equal(layers.composite(), want)
                    continue
                out, rep = lw.run(layers, want, "whole", "cart", say="a hand cart")
                self.assertTrue(rep["rest"]["ok"])
                cart = out.get("cart")
                self.assertEqual((cart.rgba[60, 100, 3], cart.ways[cart.made[60, 100] - 1]["way"]), (255, "peel"))
                np.testing.assert_array_equal(cart.alpha, offer["full_rgba"][..., 3])
                self.assertGreater(rep["painted_px"], 200)
                self.assertEqual((seen[0]["say"], seen[0]["cover_mask"][60, 100]), ("a hand cart", True))

    def test_whole_keeps_soft_seen_paint_and_rejects_partial_cover_offers(self):
        layers, _ = scene(3)
        old = layers.get("cart")
        old.rgba[55, 95] = [185, 84, 23, 1]
        layers.get("post").rgba[55, 95, 3] = 205
        before = old.rgba.copy()
        picture = layers.composite()
        rgba = np.full((H, W, 4), 255, np.uint8)
        seen = {}

        def offer(rgb, alpha, thing, tree, **kwargs):
            seen.update(alpha=int(alpha[55, 95]), cover=thing["cover_mask"][55, 95])
            return {"accepted": True, "full_rgba": rgba, "candidate_id": "whole_1"}

        with whole_proposal(offer):
            out, report = lw.run(layers, picture, "whole", "cart")
        self.assertEqual(seen, dict(alpha=1, cover=False))
        np.testing.assert_array_equal(out.get("cart").rgba[55, 95], rgba[55, 95])
        self.assertTrue(report["rest"]["ok"])

    def test_whole_uses_layer_rounds_and_is_not_a_trial(self):
        from capabilities.layerwork import plan

        layers, picture = scene()
        full = {"accepted": True, "full_rgba": np.full((H, W, 4), 255, np.uint8), "candidate_id": "whole_2",
                "candidates_sheet": "candidates.png", "facts": {"notes": ["soft rim note"]}}
        with whole_proposal(lambda *a, **kw: full):
            out, rep = lw.run(layers, picture, "whole", "cart")
        self.assertFalse(out.provenance[-1].get("trial"))
        self.assertFalse(any("trial" in n.lower() for n in plan.plan_notes({"do": "whole"})))
        self.assertIn("Used emptied candidate whole_2.", lw.words(layers, out, rep))
        self.assertIn("Note: soft rim note.", lw.words(layers, out, rep))
        users = [p.name for p in Path(lw.__file__).parent.rglob("*.py") if "layer_alone" in p.read_text(encoding="utf-8") or "layer_peel" in p.read_text(encoding="utf-8")]
        self.assertEqual(users, [])

    def test_the_sentences_tell_failed_drafts_and_keep_the_layers_own_name(self):
        layers, _ = scene()
        failed = [{"id": "cart_2", "edit_model": "flux3_klein", "seed": 18, "error": "no answer"}]
        base = {"layer": "cart", "new": [], "changed": ["cart"], "painted_px": 0, "rest": {"ok": True, "max": 0}}
        told = lw.words(layers, layers, {**base, "do": "hidden", "hidden": {
            "candidates_sheet": "candidates.png", "peel_state": "peel.json", "failed_drafts": failed}})
        self.assertIn("All drafts are on candidates.png.", told)
        self.assertIn("cart_2 with flux3_klein, seed 18: no answer", told)
        told = lw.words(layers, layers, {**base, "do": "under", "under": {
            "failed_drafts": {"post": failed}, "part_behind": {"needs_part_behind": ["box"]}}})
        self.assertIn("Not drawn for post: cart_2", told)
        self.assertIn("Check the paint behind cart on box.", told)

    def test_only_covers_at_the_layers_own_edge_can_hide_some_of_it(self):
        for soft in (0, 3):
            layers, picture = scene(soft)
            row = {"name": "sign", "role": "object", "rgba": np.zeros((H, W, 4), np.uint8)}
            row["rgba"][5:25, 130:155] = (20, 60, 90, 255)
            layers, _ = layer_fields.assemble(picture, [*({"name": la.name, "role": la.role, "rgba": la.rgba} for la in layers.ordered()), row], profile="rig", name="scene")
            seen = []
            with self.subTest(soft=soft), whole_proposal(lambda pic, vis, thing, tree, **kw: seen.append(thing["cover_mask"]) or {"accepted": False, "reason": "stop"}):
                with self.assertRaises(lw.Refused):
                    lw.run(layers, picture, "whole", "cart")
            self.assertEqual((bool(seen[0][60, 100]), bool(seen[0][15, 100]), bool(seen[0][5:25, 130:155].any())), (True, True, False))

    def test_whole_forwards_covers_neighbours_pick_and_emptied(self):
        import hidden_drafts

        layers, picture = scene(0)
        got = {}
        kept = tempfile.TemporaryDirectory()
        self.addCleanup(kept.cleanup)
        state = f"{kept.name}/peel_state.json"
        hidden_drafts.stand(kept.name, layers, "cart", picture, [("post", layers.get("post").alpha > 127)])

        def fake_whole(rgb, alpha, thing, tree, **kwargs):
            got.update(kwargs)
            return {"accepted": True, "full_rgba": np.full((H, W, 4), 255, np.uint8), "candidate_id": "tight_1"}

        with whole_proposal(fake_whole):
            out, rep = lw.run(
                layers, picture, "whole", "cart",
                say="wooden cart",
                covers=[{"layer": "post", "words": ["post", "sign"], "belongs": "shadow", "behind": "cart"}],
                neighbours=["tree"],
                include=["rear wheel"],
                exclude=["leaf"],
                pick={"candidate": "tight_1", "places": [{"box": [10, 10, 40, 40], "candidate": "whole_1"}]},
                emptied=state,
            )
        self.assertTrue(rep["rest"]["ok"])
        self.assertEqual(got["neighbours"], ["tree"])
        self.assertEqual(got["include"], ["rear wheel"])
        self.assertEqual(got["exclude"], ["leaf"])
        self.assertEqual(got["pick"]["candidate"], "tight_1")
        self.assertEqual(got["emptied"], state)
        self.assertEqual(got["covers"][0]["words"], ["post", "sign"])

    def test_whole_cover_respects_clipped_occluders(self):
        layers, _ = scene(3)
        layers.get("post").rgba[55, 100, 3] = 255
        layers.get("cart").rgba[55, 100, 3] = 1
        self.assertEqual(lw.cover(layers, "cart")[55, 100], 1)
        lw.row(layers.tree, "post")["clip_to"] = "cart"
        self.assertAlmostEqual(lw.cover(layers, "cart")[55, 100], 1 / 255, places=6)

    def test_no_drawing_leaves_the_set_as_it_was(self):
        layers, picture = scene()
        none = {"accepted": False, "reason": "too little of it shows"}
        with whole_proposal(lambda *a, **k: none), self.assertRaisesRegex(lw.Refused, "too little of it shows"):
            lw.run(layers, picture, "whole", "cart")

    def test_a_module_may_not_touch_other_layers(self):
        layers, picture = scene()

        def redo(s, tree, asks, **kw):
            s = s.copy()
            s.get("wall").rgba[60, 100, 0] += 9               # hidden by the post, so the picture is the same
            return s, tree
        with mock.patch("layer_rounds.redo", redo), self.assertRaisesRegex(lw.Refused, "wall changed, though"):
            lw.run(layers, picture, "hidden", "cart")

    def test_a_joint_is_needed_before_what_it_uncovers(self):
        with module("joint_under", run_joint=None), self.assertRaisesRegex(lw.Refused, "post has no part that it hangs on"):
            lw.run(*scene(), "under", "post")

    def test_openings_go_to_what_lies_behind(self):
        layers, picture = scene()
        hole = disc(40, 60, 6, 6) > 0
        for shown in (layers.get("cart").rgba, picture):              # the wall is seen there
            shown[hole] = layers.get("wall").rgba[hole]

        def exact(rgb, rows, owner, depth, only=None):
            new = owner.copy()
            new[hole] = [r["name"] for r in rows].index("wall")
            return new, [], []
        with mock.patch("layer_gaps.exact", exact):
            out, rep = lw.run(layers, picture, "gaps", "cart", depth=np.zeros((H, W), np.float32))
        self.assertEqual(rep["changed"], ["cart"])                    # the wall has its paint already
        self.assertFalse(out.get("cart").alpha[hole].any())
        self.assertTrue(np.array_equal(out.get("wall").rgba[hole], picture[hole]))
        self.assertEqual(rep["opened"], {"places": 1, "pixels": int(hole.sum())})
        self.assertIn("where the picture shows what lies behind", lw.words(layers, out, rep))
        near = ndimage.binary_dilation(hole, iterations=2)            # beyond the soft border of the opening nothing moved
        for n in layers.names():
            np.testing.assert_array_equal(out.get(n).rgba[~near], layers.get(n).rgba[~near])

    def test_what_differs_from_the_ground_or_has_none_behind_is_asked_and_stays_to_the_byte(self):
        for case in ("differs", "unknown"):
            with self.subTest(case=case):
                layers, picture = scene()
                hole = disc(40, 60, 6, 6) > 0
                if case == "unknown":
                    for shown in (layers.get("cart").rgba, picture):
                        shown[hole] = layers.get("wall").rgba[hole]
                    layers.get("wall").rgba[layers.get("cart").alpha > 0] = 0
                hair = np.zeros((H, W), bool)
                hair[70:72, 40:60] = True                               # a cutout loses such a line: neither opened nor asked

                def exact(rgb, rows, owner, depth, only=None):
                    new = owner.copy()
                    new[hole | hair] = [r["name"] for r in rows].index("wall")
                    return new, [], []
                with mock.patch("layer_gaps.exact", exact):
                    out, rep = lw.run(layers, picture, "gaps", "cart", depth=np.zeros((H, W), np.float32))
                for n in layers.names():
                    np.testing.assert_array_equal(out.get(n).rgba, layers.get(n).rgba)
                self.assertEqual(rep["asked_openings"], ["P1"])
                self.assertNotIn("opened", rep)
                self.assertIn("P1 on cart may be open too", lw.words(layers, out, rep))
                import layer_matte
                np.testing.assert_array_equal(layer_matte.gap_mask(lw._may_open(out.tree, "cart")[0], (H, W)), hole)
                done, told = lw.run(out, picture, "gaps", "cart", places={"P1": "drop"})
                self.assertEqual(told["answered"]["opened"], ["P1"])
                self.assertFalse(done.get("cart").alpha[hole].any())

    def test_no_hair_stays_between_an_opening_and_the_asked_part_beside_it(self):
        layers, picture = scene()
        x = np.mgrid[:H, :W][1]
        hole = disc(48, 60, 12, 12) > 0
        for shown in (layers.get("cart").rgba, picture):
            shown[hole] = layers.get("wall").rgba[hole]
            shown[hole & (x < 48), :3] += 40                        # half of it is lighter than what lies behind

        def exact(rgb, rows, owner, depth, only=None):
            return np.where(hole, 0, owner), [], []
        with mock.patch("layer_gaps.exact", exact):
            out, rep = lw.run(layers, picture, "gaps", "cart", depth=np.zeros((H, W), np.float32))
        self.assertEqual((rep["opened"]["places"], len(rep["asked_openings"])), (1, 1))
        done, _ = lw.run(out, picture, "gaps", "cart", places={"ALL": "drop"})
        self.assertFalse(done.get("cart").alpha[hole].any())

    def test_a_shade_on_what_is_seen_through_an_opening_still_counts_as_the_ground(self):
        layers, picture = scene()
        hole = disc(48, 60, 9, 9) > 0
        for shown in (layers.get("cart").rgba, picture):
            shown[hole, :3] = np.rint(layers.get("wall").rgba[hole, :3] * .7)
            shown[hole, 3] = 255

        def exact(rgb, rows, owner, depth, only=None):
            new = owner.copy()
            new[hole] = [r["name"] for r in rows].index("wall")
            return new, [], []
        with mock.patch("layer_gaps.exact", exact):
            out, rep = lw.run(layers, picture, "gaps", "cart", depth=np.zeros((H, W), np.float32))
        self.assertFalse(out.get("cart").alpha[hole].any())
        self.assertNotIn("asked_openings", rep)
        self.assertLessEqual(rep["rest"]["max"], 1)

    def test_the_faint_outer_edge_of_a_thing_is_no_opening_and_gives_the_cutout_no_colour(self):
        layers, picture = scene()
        cart, post = layers.get("cart"), layers.get("post").alpha > 0
        faint = (disc(70, 60, 53, 38) > 0) & (cart.alpha == 0) & ~post
        cart.rgba[faint] = np.r_[0, 255, 0, 3].astype(np.uint8)
        layers.get("wall").rgba[(faint | post)] = 0
        layers.get("post").rgba[..., 3] = np.maximum(layers.get("post").alpha, np.uint8(255) * faint)
        picture, asked = layers.composite(), []

        def exact(rgb, rows, owner, depth, only=None):
            asked.append(rgb)
            return np.where(faint, 0, owner), [], []
        with mock.patch("layer_gaps.exact", exact):
            out, rep = lw.run(layers, picture, "gaps", "cart")
        self.assertFalse((asked[0][faint] == [0, 255, 0]).all(axis=1).any())
        np.testing.assert_array_equal(out.get("cart").rgba, cart.rgba)
        self.assertNotIn("asked_openings", rep)

    def test_a_thing_with_a_cover_and_no_painted_part_is_cut_out_without_the_cover(self):
        layers, picture = scene()
        asked = []

        def exact(rgb, rows, owner, depth, only=None):
            asked.append((rgb, [r["name"] for r in rows]))
            return owner.copy(), [], []
        with mock.patch("layer_gaps.exact", exact):
            lw.run(layers, picture, "gaps", "cart")
        self.assertEqual(asked[0][1], ["wall", "cart"])
        post = layers.get("post").alpha == 255
        np.testing.assert_array_equal(asked[0][0][post], layers.get("wall").rgba[post, :3])

    def test_openings_soft_edges_keep_exact_rest_on_1_3_10_px_edges(self):
        """layerwork do=gaps preserves exact rest (<= 1 level) across 1, 3, and 10 px soft opening edges."""
        layers, picture = scene()
        for blur in (1, 3, 10):
            with self.subTest(soft=blur):
                hole_soft = disc(45, 60, 16, 16, soft=blur)
                cart_vis = (layers.get("cart").alpha > 0).astype(np.float32)
                for shown in (layers.get("cart").rgba, picture):         # the wall is seen in the hole, softly at its edge
                    shown[..., :3] = np.where((cart_vis > 0)[..., None], np.rint(shown[..., :3] * (1 - hole_soft[..., None]) + layers.get("wall").rgba[..., :3] * hole_soft[..., None]), shown[..., :3])
                soft_alpha = np.clip(cart_vis * (1.0 - hole_soft), 0.0, 1.0).astype(np.float32)

                def fake_exact(rgb, rows, owner, depth, only=None, **kw):
                    idx = [r["name"] for r in rows].index("cart")
                    new = owner.copy()
                    new[(owner == idx) & (soft_alpha < 0.5)] = [r["name"] for r in rows].index("wall")
                    alphas = [None] * len(rows)
                    alphas[idx] = soft_alpha
                    facts = [{} for _ in rows]
                    facts[idx] = {"status": "ok", "watched": True}
                    return new, alphas, facts

                with mock.patch("layer_gaps.exact", fake_exact):
                    out, rep = lw.run(layers, picture, "gaps", "cart", depth=np.zeros((H, W), np.float32))
                self.assertTrue(rep["rest"]["ok"])
                self.assertLessEqual(rep["rest"]["max"], 1)
                self.assertIn("cart", rep["changed"])
                np.testing.assert_array_equal(out.get("wall").rgba, layers.get("wall").rgba)
                # Interior of the hole is opened and soft rim pixels exist
                self.assertEqual(int(out.get("cart").alpha[60, 45]), 0)
                if blur >= 3:
                    soft_px = int(((out.get("cart").alpha > 0) & (out.get("cart").alpha < 255)).sum())
                    self.assertGreater(soft_px, 10)

    def test_glass_keeps_its_name_and_what_shows_through_it_lies_beside(self):
        layers, picture = scene()

        def split(rgba, region, thing, tree, **kw):
            front, behind = np.zeros((H, W, 4), np.uint8), np.dstack([rgba[..., :3], np.full((H, W), 255, np.uint8)])
            self.assertTrue(np.array_equal(rgba[0, 0, :3], want[0, 0, :3]))     # the picture around it, no black
            front[region] = (255, 255, 255, 51)
            behind[region, :3] = np.clip((rgba[region][:, :3] - 51.) / .8, 0, 255).round()
            return {"front": front, "behind": behind}
        x = np.mgrid[0:H, 0:W][1]
        layers.get("cart").rgba[..., :3] = np.dstack([x + 60] * 3)
        want = layers.composite()
        with module("layer_clear", split=split, as_row=lambda r, name: {**r, "name": name, "role": "object"}):
            out, rep = lw.run(layers, want, "clear", "cart")
        self.assertEqual([la.name for la in out.ordered()], ["wall", "cart_behind", "cart", "post"])
        self.assertEqual(int(out.get("cart").alpha.max()), 51)
        self.assertEqual((lw.row(out.tree, "cart")["motion"]["kind"], lw.row(out.tree, "cart_behind").get("parent")), ("swing", None))

    def test_a_given_set_takes_the_place_of_the_layer(self):
        layers, picture = scene()
        rows, tree = halves(layers.get("cart").rgba)
        piece, _ = layer_fields.assemble(layers.get("cart").rgba, rows, profile="rig", name="coat", tree=tree)
        out, rep = lw.run(layers, picture, "give", "cart", piece=piece)
        self.assertEqual(rep["new"], ["box", "wheel"])
        with self.assertRaisesRegex(lw.Refused, "same canvas"):
            lw.run(layers, picture, "give", "cart", piece=layerset.LayerSet(8, 8))


class KindTests(unittest.TestCase):
    def test_plan_asks_for_what_the_work_needs(self):
        from capabilities.layerwork import plan

        with mock.patch.object(lw, "missing", return_value=None):
            for step, says in (({"do": "apart"}, "into"), ({"do": "give"}, "piece"), ({"do": "back"}, "before")):
                with self.assertRaisesRegex(ValueError, says):
                    plan.validate(step)
            plan.validate({"do": "gaps"})
        with mock.patch.object(lw, "missing", return_value="not here"), self.assertRaisesRegex(ValueError, "not here"):
            plan.validate({"do": "whole"})
        self.assertEqual((plan.vram_mib({"do": "gaps"}), plan.vram_mib({"do": "whole"})), (0, None))

    def test_saved_whole_draft_still_needs_sam3(self):
        from capabilities.layerwork import plan
        from layer_matte import PIXELMATTE_RAM_MIB
        from segment import SAM3_RAM_MIB, SAM3_VRAM_MIB

        for reuse in ("behind", "emptied"):
            step = {"do": "whole", reuse: "saved"}
            self.assertEqual(plan.needs(step)["group"], "cuda")
            self.assertEqual(plan.vram_mib(step), SAM3_VRAM_MIB)
            self.assertEqual(plan.ram_mib(step), SAM3_RAM_MIB)
            self.assertIn("SAM 3", " ".join(plan.plan_notes(step)))
        fresh = {"do": "whole"}
        self.assertEqual(plan.needs(fresh)["group"], "comfy/klein")
        self.assertIn("SAM 3", " ".join(plan.plan_notes(fresh)))
        self.assertEqual(plan.licence(fresh)["edge"]["engine"], "vitmatte_base")
        self.assertIn("vitmatte_base", {r["group"] for r in plan.weights({"do": "whole", "emptied": "saved"}, [])})
        alternate = {"do": "whole", "emptied": "saved", "matte": "pixelmatte"}
        self.assertGreaterEqual(plan.ram_mib(alternate), PIXELMATTE_RAM_MIB)
        self.assertIn("pixelmatte", {r["group"] for r in plan.weights(alternate, [])})

    def test_the_step_writes_set_picture_and_words(self):
        from capabilities.layerwork.run import run

        layers, picture = scene()
        with splitter(), tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            layers.save(tmp / "in")
            Image.fromarray(picture).save(tmp / "in/picture.png")
            rows, tree = halves(layers.get("cart").rgba)
            layer_fields.assemble(layers.get("cart").rgba, rows, profile="rig", name="coat", tree=tree)[0].save(tmp / "coat")
            (tmp / "out").mkdir()
            step = {"kind": "layerwork", "do": "give", "layer": "cart", "layerset": str(tmp / "in/layerset.json"), "input": str(tmp / "in/picture.png"), "piece": str(tmp / "coat/layerset.json")}
            path = run(step, tmp / "out", Path, None)
            self.assertEqual(sorted(layerset.load(path).names()), ["box", "post", "wall", "wheel"])
            self.assertTrue((tmp / "out/look.png").is_file())
            self.assertIn("All other layers are unchanged", (tmp / "out/look.txt").read_text())

    def test_eyewear_moves_clear_apertures_and_leaves_dark_lenses_whole(self):
        h, w = 24, 24
        head = np.full((h, w, 4), (52, 82, 110, 255), np.uint8)
        glasses = np.zeros_like(head)
        glasses[4:20, 4:20] = (60, 35, 18, 255)
        opening = np.zeros((h, w), bool)
        opening[6:18, 6:18] = True
        glasses[opening] = (136, 142, 149, 255)
        ls = layerset.LayerSet(w, h)
        ls.add("head", head)
        ls.add("glasses", glasses)
        picture = ls.composite()
        got, report = lw.run(ls, picture, "eyewear", "head", eyewear="glasses",
                             eyewear_mode="clear", lens_mask=opening)
        self.assertTrue(report["rest"]["ok"])
        self.assertEqual(set(got.names()), {"head", "glasses"})
        np.testing.assert_array_equal(got.get("glasses").rgba[~opening], glasses[~opening])
        self.assertFalse(got.get("glasses").alpha[opening].any())
        np.testing.assert_array_equal(got.get("head").rgba[opening], glasses[opening])
        dark, report = lw.run(ls, picture, "eyewear", "head", eyewear="glasses", eyewear_mode="dark")
        np.testing.assert_array_equal(dark.get("glasses").rgba, glasses)
        self.assertEqual(report["changed"], [])

    def test_a_clear_lens_opens_under_a_strand_and_over_a_shadow(self):
        h, w = 24, 24
        head = np.full((h, w, 4), (52, 82, 110, 255), np.uint8)
        glasses, strand = np.zeros_like(head), np.zeros_like(head)
        glasses[4:20, 4:20] = (60, 35, 18, 255)
        opening = np.zeros((h, w), bool)
        opening[6:18, 6:18] = True
        glasses[opening] = (136, 142, 149, 255)
        for x, a in ((10, 90), (11, 255), (12, 90)):
            strand[:, x] = (20, 12, 8, a)
        shade = np.full((h, w, 4), (150, 140, 170, 255), np.uint8)
        ls = layerset.LayerSet(w, h)
        for name, rgba, blend in (("head", head, "normal"), ("glasses_shadow", shade, "multiply"), ("glasses", glasses, "normal"),
                                  ("strand", strand, "normal")):
            ls.add(name, rgba, blend=blend)
        got, report = lw.run(ls, ls.composite(), "eyewear", "head", eyewear="glasses", eyewear_mode="clear", lens_mask=opening)
        self.assertTrue(report["rest"]["ok"])
        self.assertFalse(got.get("glasses").alpha[opening].any())
        np.testing.assert_array_equal(got.get("strand").rgba, strand)
        self.assertFalse(got.get("glasses_shadow").alpha[opening].any())
        np.testing.assert_array_equal(got.get("glasses_shadow").rgba[~opening], shade[~opening])
        np.testing.assert_array_equal(got.get("head").rgba[opening], glasses[opening])

    def test_the_emptied_state_of_another_run_is_a_file_the_plan_follows(self):
        import registry

        step = {"kind": "layerwork", "do": "whole", "layer": "a", "input": "a.png", "layerset": "l.json", "emptied": "@one:whole/work/whole/peel_state.json"}
        self.assertIn("emptied", [role for _, _, role in registry.inputs(step)])

    def test_a_saved_mode_becomes_usable_when_its_module_is_installed(self):
        import importlib
        import sys
        import registry
        from capabilities.layerwork import plan

        mode = "artpipe_walk_test_creature"
        saved = {"kind": "layerwork", "do": "creature", "layer": "cart", "input": "a.png", "layerset": "layerset.json"}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(lw.PLACES, {"creature": (mode, "split a creature")}), \
                mock.patch.object(sys, "path", [folder, *sys.path]):
            self.assertNotIn("creature", registry.detail(registry.PLUGINS["layerwork"])["modes"])
            with self.assertRaisesRegex(ValueError, "not in this version"):
                plan.validate(saved)
            (Path(folder) / f"{mode}.py").write_text("READY = True\n")
            importlib.invalidate_caches()
            plan.validate(saved)
            self.assertEqual(registry.detail(registry.PLUGINS["layerwork"])["modes"]["creature"]["status"], "available")

    def test_describe_omits_modes_not_in_this_version(self):
        import registry
        from capabilities.layerwork import plan

        spec = registry.PLUGINS["layerwork"]
        unshipped = {"apart", "creature", "clear"}
        compact = registry.detail(spec, full=False)
        full = registry.detail(spec, full=True)
        self.assertTrue(unshipped.isdisjoint(compact["modes"]))
        self.assertTrue(unshipped.isdisjoint(full["modes"]))
        self.assertTrue(unshipped.isdisjoint(full["options"]["do"]["enum"]))
        self.assertTrue(unshipped.isdisjoint({w["set"]["do"] for w in plan.mode_ways()}))
        for bad in sorted(unshipped):
            with self.assertRaises(ValueError):
                registry.validate({"kind": "layerwork", "do": bad, "layer": "cart", "input": "a.png", "layerset": "layerset.json"})

    def test_modes_are_detected_dynamically_across_describe_route_and_guide(self):
        import registry
        import steer
        import ways
        from capabilities.layerwork import plan

        def fake_missing(do):
            return None if do in ("gaps", "give", "back", "apart") else f"{do} missing"

        with mock.patch.object(lw, "missing", side_effect=fake_missing):
            desc = registry.detail(registry.PLUGINS["layerwork"])
            self.assertEqual(desc["modes"]["apart"]["status"], "available")
            self.assertNotIn("creature", desc["modes"])
            mw = {w["set"]["do"]: w for w in plan.mode_ways() if "finder" not in w["set"]}
            self.assertIn("apart", mw)
            self.assertNotIn("creature", mw)
        self.assertEqual((plan.vram_mib({"do": "shadow", "finder": "cpu"}), plan.ram_mib({"do": "give"})), (0, 2048))
        self.assertEqual((plan.needs({"do": "shadow"}), plan.needs({"do": "gaps"})), ({"group": "cuda", "cacheable": False}, {}))
        self.assertIn("FLUX.2 Klein", " ".join(plan.plan_notes({"do": "whole", "seed": 17})))
        self.assertIn("SAM 3", " ".join(plan.plan_notes({"do": "shadow", "seed": 17})))

    def numbered(self):
        """(set, picture, real openings, a light on the thing). Three places look like the ground. All were left solid and numbered."""
        import layer_matte
        import layer_rounds
        from layerset import LayerSet
        from scipy.ndimage import gaussian_filter

        y, x = np.mgrid[:120, :160]
        byte = lambda v: np.rint(v).clip(0, 255).astype(np.uint8)  # noqa: E731
        box = lambda a, b, c, d: (x >= a) & (x < c) & (y >= b) & (y < d)  # noqa: E731
        thing, gaps, light = box(20, 10, 140, 105), box(40, 30, 60, 60) | box(70, 30, 90, 60), box(105, 40, 115, 50)
        ground = np.dstack([150 + (x // 4 % 2) * 20, 165 + y // 6, 140 + (y // 5 % 2) * 14]).astype(float)
        dark = np.where(box(0, 44, 160, 120), .8, 1)[..., None]           # a shadow lies on the ground, also behind the thing
        share = gaussian_filter((thing & ~gaps).astype(float), .7)[..., None]
        picture = byte(np.where(light[..., None], [165, 170, 145], [200, 60, 50]) * share + ground * dark * (1 - share))
        made = gaussian_filter(thing.astype(float), .7) > .02
        full = np.full(thing.shape, 255, np.uint8)
        layers = LayerSet(160, 120, profile="scene")
        layers.add("wall", np.dstack([byte(np.where(made[..., None], ground + [6, -4, 5], ground)), full]), z=0.0, role="background", made=made.astype(np.uint8), ways=[{"way": "test"}])
        layers.add("shade", np.dstack([np.full((*thing.shape, 3), 204, np.uint8), np.where(dark[..., 0] < 1, 255, 0)]).astype(np.uint8), z=1.0, role="shadow", blend="multiply")
        layers.add("grille", np.dstack([picture, np.where(made, 255, 0)]).astype(np.uint8), z=2.0)
        places = layer_matte.gap_places(gaps | light)
        layers.tree = {"parts": [{"name": "wall", "role": "scene", "parent": None}, {"name": "shade", "role": "shadow", "of": "grille", "parent": None},
                                 {"name": "grille", "role": "object", "parent": None, "open": [layer_rounds.may_open(places)]}], "orders": []}
        return layers, picture, gaps & (share[..., 0] < .02), light

    def rack(self, *, wall_there=False, soft=False):
        """A rack of bars before a wall, its right half painted by a model behind a case: (set, picture, bars, seen part of the case).
        `soft`: the case has a soft edge, under which the rack is painted too. `wall_there`: the wall behind that half is painted too, as it is seen between the bars, or "other", in another colour."""
        from layerset import LayerSet

        y, x = np.mgrid[:120, :200]
        full = np.full(x.shape, 255, np.uint8)
        thing, bars = (x >= 20) & (x < 180) & (y >= 20) & (y < 100), (x // 5 % 4 == 0)
        wall = np.dstack([140 + y // 8, 160 + x // 20, 150 + 0 * x]).astype(np.uint8)
        drawn = np.where((thing & bars)[..., None], np.uint8([190, 50, 40]), wall)
        case = np.where((x >= 100) & (y >= 10) & (y < 112), 255, 0).astype(np.uint8)
        if soft:
            case[10:112, 99] = 100
        under = case == 255
        layers = LayerSet(200, 120, profile="scene")
        ground = np.dstack([wall, np.where(thing & under & (not wall_there), 0, full)]).astype(np.uint8)
        if wall_there != True:  # noqa: E712
            ground[thing & under, :3] = [90, 110, 100] if wall_there else 0
        ground[thing & ~under] = np.dstack([wall, full])[thing & ~under]
        layers.add("wall", ground, z=0.0, role="background", made=(thing & under & bool(wall_there)).astype(np.uint8), ways=[{"way": "test"}])
        layers.add("rack", np.dstack([drawn, np.where(thing, 255, 0)]).astype(np.uint8), z=1.0, made=(thing & (case > 0)).astype(np.uint8), ways=[{"way": "test"}])
        layers.add("case", np.dstack([np.full((*x.shape, 3), 60, np.uint8), case]), z=2.0)
        layers.tree = {"parts": [{"name": n, "role": r, "parent": None} for n, r in (("wall", "scene"), ("rack", "object"), ("case", "object"))], "orders": []}
        return layers, layers.composite(), thing & bars, thing & under

    @staticmethod
    def red_is_solid(asked):
        def exact(rgb, rows, owner, depth, only=None, **kw):
            asked.append(rgb.copy())
            k = [r["name"] for r in rows].index("rack")
            red = (rgb[..., 0] > 180) & (owner == k)
            new = np.where((owner == k) & ~red, 0, owner)
            alphas = [None] * len(rows)
            alphas[k] = red.astype(np.float32)
            return new, alphas, [{} for _ in rows]
        return mock.patch("layer_gaps.exact", exact)

    def test_gaps_in_the_painted_part_open_by_the_picture_without_the_cover(self):
        for soft in (False, True):
            with self.subTest(soft=soft):
                layers, picture, bars, under = self.rack(wall_there=True, soft=soft)
                asked = []
                with self.red_is_solid(asked):
                    out, told = lw.run(layers, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
                    again, skipped = lw.run(out, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32))
                self.assertEqual(len(asked), 1)                         # and the second call finds all of it open
                self.assertEqual(skipped["skipped"], "already_opened")
                self.assertTrue((asked[0][under & bars] == [190, 50, 40]).all())
                clear = lw.cover(layers, "rack") == 0
                self.assertTrue((asked[0][clear] == picture[clear, :3]).all())      # what is seen is there as in the source
                np.testing.assert_array_equal(out.get("rack").alpha > 0, bars)
                self.assertFalse(out.get("rack").made[out.get("rack").alpha == 0].any())
                self.assertTrue(out.get("rack").made[under & bars].all())
                self.assertFalse(out.get("rack").made[under & ~bars].any())
                self.assertLessEqual(told["rest"]["max"], 1)
                self.assertEqual(told["painted_part"]["opened_px"], int((under & ~bars).sum()))
                wall = out.get("wall")
                self.assertTrue(wall.made[under & ~bars].all())
                off = lambda s: lw.flat(s, lambda q: q.name != "case")  # noqa: E731
                np.testing.assert_array_equal(wall.rgba[under], layers.get("wall").rgba[under])     # its own paint goes on without the thing's
                np.testing.assert_array_equal(off(out)[under], off(layers)[under])
                self.assertIn("painted under a cover was opened", lw.words(layers, out, told))

    def test_gaps_in_the_painted_part_are_asked_where_the_wall_behind_is_missing_or_another(self):
        for wall_there in (False, "other"):
            with self.subTest(wall_there=wall_there):
                layers, picture, bars, under = self.rack(wall_there=wall_there)
                with self.red_is_solid([]):
                    out, told = lw.run(layers, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
                np.testing.assert_array_equal(out.get("rack").alpha[under], layers.get("rack").alpha[under])
                self.assertFalse(out.get("rack").alpha[(np.mgrid[:120, :200][1] < 95) & ~bars].any())
                self.assertEqual(told["painted_places"], told["asked_openings"])
                opened, told = lw.run(out, picture, "gaps", "rack", places={"ALL": "drop"}, pixel_art=False)
                np.testing.assert_array_equal(opened.get("rack").alpha > 0, bars)
                self.assertLessEqual(told["rest"]["max"], 1)

    def test_an_opening_leaves_the_paint_that_a_layer_behind_has_also_where_it_is_half_clear(self):
        layers, picture, bars, under = self.rack(wall_there=True)
        half = under & ~bars
        layers.get("wall").rgba[half] = (25, 80, 210, 128)
        with self.red_is_solid([]):
            asked, told = lw.run(layers, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
        np.testing.assert_array_equal(asked.get("wall").rgba[under], layers.get("wall").rgba[under])
        np.testing.assert_array_equal(asked.get("rack").rgba[under], layers.get("rack").rgba[under])
        self.assertTrue(told["asked_openings"])                         # a half clear ground is not known
        out, told = lw.run(asked, picture, "gaps", "rack", places={"ALL": "drop"}, pixel_art=False)
        np.testing.assert_array_equal(out.get("wall").rgba[under], layers.get("wall").rgba[under])
        self.assertFalse(out.get("rack").alpha[half].any())
        self.assertLessEqual(told["rest"]["max"], 1)

    def test_an_opening_never_paints_over_what_lies_behind_it(self):
        """A layer behind that has paint keeps it, seen openly or under a soft cover. The picture at rest lies in the correction of the thing."""
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        y, x = np.mgrid[:100, :120]
        hole, full = (x >= 40) & (x < 70) & (y >= 30) & (y < 60), np.full(x.shape, 255, np.uint8)
        wall = np.full((100, 120, 3), (150, 160, 170), np.uint8)
        for tag, off, veil, cover_a, by_number in (("near", 5, 0, 0, False), ("near", 5, 0, 0, True), ("other", 90, 0, 0, True),
                                                   ("glass", 40, 128, 0, True), ("soft cover", 5, 0, 100, True)):
            with self.subTest(tag, by_number=by_number):
                layers = LayerSet(120, 100, profile="scene")
                layers.add("wall", np.dstack([wall, full]), z=0., role="background")
                if veil:
                    layers.add("glass", np.dstack([np.full_like(wall, 90), np.where(hole, veil, 0)]).astype(np.uint8), z=.5)
                thing = np.where(hole[..., None], wall - off, np.uint8([190, 50, 40])).astype(np.uint8)
                layers.add("thing", np.dstack([thing, full]), z=1.)
                if cover_a:
                    layers.add("case", np.dstack([np.full_like(wall, 60), np.full_like(full, cover_a)]), z=2.)
                layers.tree = {"parts": [{"name": la.name, "role": "scene" if la.name == "wall" else "object", "parent": None} for la in layers.ordered()], "orders": []}
                if by_number:
                    lw.row(layers.tree, "thing")["open"] = [layer_rounds.may_open(layer_matte.gap_places(hole))]
                picture = layers.composite()

                def cut(rgb, rows, owner, depth, only=None, **kw):
                    k = [r["name"] for r in rows].index("thing")
                    return np.where(hole, 0, owner), [None] * k + [np.where(hole, 0, 1).astype(np.float32)] + [None] * (len(rows) - k - 1), [{} for _ in rows]
                with mock.patch("layer_gaps.exact", cut):
                    out, told = lw.run(layers, picture, "gaps", "thing", pixel_art=False, depth=np.zeros(x.shape, np.float32), **({"places": {"P1": "drop"}} if by_number else {}))
                self.assertFalse(out.get("thing").alpha[hole].any())
                for n in layers.names() - {"thing"}:
                    np.testing.assert_array_equal(out.get(n).rgba, layers.get(n).rgba)
                patches = [la for la in out.layers if out.rest_patch_carrier(la) == "thing"]
                self.assertEqual(len(patches), 1)
                self.assertTrue(patches[0].extra["rest_only"])
                self.assertLessEqual(np.abs(out.composite().astype(int) - picture).max(), 1)
                again, _ = lw.run(out, picture, "gaps", "thing", pixel_art=None)
                np.testing.assert_array_equal(again.composite(), out.composite())

    def test_seen_paint_goes_before_drawn_paint_but_not_before_own_or_half_clear_paint(self):
        import layer_matte

        layers, picture, gaps, _ = self.numbered()
        wall, x = layers.get("wall"), np.mgrid[:120, :160][1]
        p1 = layer_matte.gap_mask(lw._may_open(layers.tree, "grille")[0], gaps.shape) & gaps
        xs = np.unique(np.nonzero(p1)[1])
        third = [p1 & (x >= a) & (x < b) for a, b in zip((0, *xs[[len(xs) // 3, 2 * len(xs) // 3]]), (*xs[[len(xs) // 3, 2 * len(xs) // 3]], 999))]
        wall.made[p1] = 1
        wall.rgba[p1] = (20, 90, 40, 255)
        wall.made[third[1]] = 0                                         # its own
        wall.rgba[third[2], 3] = 128                                    # half clear
        out, told = lw.run(layers, picture, "gaps", "grille", places={"P1": "drop"}, pixel_art=False)
        got = out.get("wall")
        self.assertFalse(got.made[third[0]].any())
        self.assertFalse((got.rgba[third[0], :3] == (20, 90, 40)).all(axis=1).any())
        for kept in third[1:]:
            np.testing.assert_array_equal(got.rgba[kept], wall.rgba[kept])
            np.testing.assert_array_equal(got.made[kept], wall.made[kept])
        self.assertFalse(out.get("grille").alpha[p1].any())
        self.assertLessEqual(told["rest"]["max"], 1)

    def test_a_small_thing_inside_an_opening_stays(self):
        layers, picture, bars, under = self.rack(wall_there=True)
        layers.layers = [la for la in layers.layers if la.name != "case"]
        layers.get("rack").made = layers.get("wall").made = None
        pin = np.zeros(bars.shape, bool)
        pin[50:53, 31:34] = True
        self.assertFalse((pin & bars).any())
        layers.get("rack").rgba[pin, :3] = (150, 40, 60)                # the cutout misses it
        out, told = None, None
        with self.red_is_solid([]):
            out, told = lw.run(layers, layers.composite(), "gaps", "rack", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
        np.testing.assert_array_equal(out.get("rack").rgba[pin], layers.get("rack").rgba[pin])
        np.testing.assert_array_equal(out.get("wall").rgba, layers.get("wall").rgba)
        self.assertGreater(told["opened"]["pixels"], 2000)

    def test_a_kept_place_stays_kept_through_a_new_cutout_and_a_file(self):
        import tempfile

        import layer_matte
        import layer_rounds
        import layerset

        layers, picture, bars, under = self.rack(wall_there=True)
        layers.layers = [la for la in layers.layers if la.name != "case"]
        layers.get("rack").made = None
        picture, gap = layers.composite(), layers.get("rack").alpha > 0
        gap &= ~bars
        core = ndimage.binary_erosion(gap, iterations=2) & (np.mgrid[:120, :200][1] < 40)       # a number lies inside the area it is about
        lw.row(layers.tree, "rack")["open"] = [layer_rounds.may_open(layer_matte.gap_places(core))]
        kept, _ = lw.run(layers, picture, "gaps", "rack", places={"P1": "keep"}, pixel_art=False)
        self.assertFalse(lw._may_open(kept.tree, "rack"))
        with tempfile.TemporaryDirectory() as tmp:
            kept = layerset.load(kept.save(Path(tmp) / "set"))
        with self.red_is_solid([]):
            out, told = lw.run(kept, picture, "gaps", "rack", way="matte", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
        whole = ndimage.label(gap)[0]
        whole = whole == whole[core][0]
        np.testing.assert_array_equal(out.get("rack").alpha[whole], 255)
        self.assertFalse(out.get("rack").alpha[gap & (np.mgrid[:120, :200][1] >= 45)].any())    # the others open
        self.assertNotIn("asked_openings", told)

    def test_what_is_seen_stays_with_the_thing_where_the_peeled_picture_lacks_it(self):
        layers, picture, bars, under = self.rack(wall_there=True)
        rack = layers.get("rack")
        rack.rgba[under], rack.made = 0, None                           # nothing is known of it under the case
        spot = np.zeros(bars.shape, bool)
        spot[40:70, 40:75] = True
        rack.rgba[spot, :3] = (200, 45, 45)
        picture = layers.composite()
        peeled = np.where(bars[..., None], np.uint8([190, 50, 40]), layers.get("wall").rgba[..., :3])
        bars_only = bars & ~spot

        def exact(rgb, rows, owner, depth, only=None, source_map_out=None, **kw):
            k = [r["name"] for r in rows].index("rack")
            source_map_out[k] = np.where(spot[..., None], layers.get("wall").rgba[..., :3], peeled)
            alphas = [None] * len(rows)
            alphas[k] = bars_only.astype(np.float32)
            return np.where(bars_only, k, 0), alphas, [{"whole_behind": True} if i == k else {} for i in range(len(rows))]
        with mock.patch("layer_gaps.exact", exact):
            out, told = lw.run(layers, picture, "gaps", "rack", peeled=peeled, depth=np.zeros(bars.shape, np.float32), pixel_art=False)
        np.testing.assert_array_equal(out.get("rack").rgba[spot], rack.rgba[spot])
        np.testing.assert_array_equal(out.get("wall").rgba, layers.get("wall").rgba)
        self.assertTrue(told["asked_openings"])
        self.assertGreater(int((out.get("rack").alpha[under & bars] > 0).sum()), 500)       # what the case hides comes from the peeled picture

    def test_a_saved_gap_candidate_adds_nothing_to_the_thing(self):
        import tempfile

        layers, picture, bars, under = self.rack(wall_there=True)
        layers.layers = [la for la in layers.layers if la.name != "case"]       # nothing stands in front
        layers.get("rack").made = None
        picture, wider = layers.composite(), bars.copy()
        wider[38:82, 16:20] = wider[38:82, 180:186] = True
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(np.uint8(255) * wider).save(Path(tmp) / "A_alpha.png")
            (Path(tmp) / "meta.json").write_text("{}")
            out, told = lw.run(layers, picture, "gaps", "rack", from_candidates=tmp, depth=np.zeros(bars.shape, np.float32), pixel_art=False, dest=tmp)
        before, after = layers.get("rack").alpha, out.get("rack").alpha
        self.assertFalse((after > before).any())
        np.testing.assert_array_equal(after > 0, bars)
        self.assertLessEqual(told["rest"]["max"], 1)

    def test_a_part_painted_later_is_opened_though_the_seen_part_was_done(self):
        layers, picture, bars, under = self.rack(wall_there=True)
        layers.provenance = [{"step": "layerwork", "do": "gaps", "layer": "rack", "changed": ["rack"]},
                             {"step": "layerwork", "do": "whole", "layer": "rack", "changed": ["rack"]}]
        asked = []
        with self.red_is_solid(asked):
            out, told = lw.run(layers, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32))
        self.assertEqual(len(asked), 1)
        self.assertNotIn("skipped", told)
        self.assertFalse(out.get("rack").alpha[under & ~bars].any())

    def test_a_strip_of_paint_behind_a_seam_is_no_painted_part(self):
        layers, picture, bars, under = self.rack()
        rack = layers.get("rack")
        rack.made[:, 103:] = 0
        rack.rgba[:, 103:, 3] = 0
        asked = []
        with self.red_is_solid(asked):
            lw.run(layers, picture, "gaps", "rack", depth=np.zeros(bars.shape, np.float32), pixel_art=False)
        self.assertEqual(len(asked), 1)

    def test_numbered_places_in_the_painted_part_say_so_and_open(self):
        import tempfile
        import layer_matte
        import layer_rounds

        layers, picture, bars, under = self.rack()
        thing = layers.get("rack").alpha > 0
        x = np.mgrid[:120, :200][1]
        places = layer_matte.gap_places(thing & ~bars & ((x < 60) | (x >= 120) & (x < 160)))
        lw.row(layers.tree, "rack")["open"] = [layer_rounds.may_open(places)]
        painted = [p["id"] for p in places if p["at"][0] >= 100]
        with mock.patch("layer_gaps.exact", side_effect=AssertionError("a model was asked")), tempfile.TemporaryDirectory() as tmp:
            out, told = lw.run(layers, picture, "gaps", "rack", places={painted[0]: "drop", "P1" if painted[0] != "P1" else "P2": "drop"}, pixel_art=False, dest=tmp)
            self.assertEqual(told["painted_places"], painted[1:])
            left = lw._may_open(out.tree, "rack")
            self.assertEqual([p["id"] for p in left if p.get("painted")], painted[1:])
            self.assertIn("painted by a model", lw.row(out.tree, "rack")["open"][0]["say"])
            at = layer_matte.gap_mask(next(p for p in places if p["id"] == painted[0]), picture.shape[:2])
            self.assertFalse(out.get("rack").alpha[at].any())
            self.assertTrue(out.get("wall").made[at].all())
            self.assertIn(painted[0], told["answered"]["opened"])
            self.assertEqual(len(told["answered"]["opened"]), 2)
            self.assertLessEqual(told["rest"]["max"], 1)

    def test_all_numbered_places_open_in_one_call_with_exceptions_and_without_a_model(self):
        layers, picture, gaps, light = self.numbered()
        no_model = mock.patch("layer_gaps.exact", side_effect=AssertionError("a model was asked"))
        with no_model:
            out, told = lw.run(layers, picture, "gaps", "grille", places={"all": "drop", "P3": "keep"})
        self.assertEqual(told["answered"]["opened"], ["P1", "P2"])
        self.assertEqual(out.get("grille").alpha[gaps].max(), 0)
        self.assertEqual(out.get("grille").alpha[light].min(), 255)
        self.assertLessEqual(told["rest"]["max"], 1)
        wall = out.get("wall")
        self.assertFalse(wall.made[gaps].any())                         # the ground is seen there now, and without the shadow that lies on it
        np.testing.assert_allclose(wall.rgba[gaps][:, :3].astype(int), np.where((np.mgrid[:120, :160][0] >= 44)[gaps][:, None], picture[gaps] / .8, picture[gaps]), atol=1.5)
        self.assertFalse([o for p in out.tree["parts"] for o in p.get("open") or ()])
        self.assertRegex(lw.words(layers, out, told), r"Opened P1, P2 on grille, \d+ pixels\. P3 stays solid\.")
        with no_model:
            one, told = lw.run(layers, picture, "gaps", "grille", places={"P2": "drop"})
            self.assertEqual([p["id"] for p in lw._may_open(one.tree, "grille")], ["P1", "P3"])
            two, _ = lw.run(one, picture, "gaps", "grille", places={"P1": "drop"})      # the others keep their numbers
            np.testing.assert_array_equal(two.get("grille").alpha[gaps], 0)
            with self.assertRaisesRegex(lw.Refused, "no place P9. There are P1, P2, P3"):
                lw.run(layers, picture, "gaps", "grille", places={"P9": "drop"})
            with self.assertRaisesRegex(lw.Refused, "wall has no numbered places"):
                lw.run(layers, picture, "gaps", "wall", places={"ALL": "drop"})

    def test_places_opens_carrier_rest_patch_and_gives_seen_colour_to_lower_carrier_not_its_rest_patch(self):
        import layer_cleanup
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        # Example A: carrier carries `grille_rim_rest` over top half of P1 and a soft outer rim near P1
        layers, picture, gaps, _ = self.numbered()
        p1_mask = layer_matte.gap_mask(lw._may_open(layers.tree, "grille")[0], picture.shape[:2])
        ys, xs = np.nonzero(p1_mask)
        top_half = p1_mask & (np.mgrid[:120, :160][0] < int(np.median(ys)))
        outer_rim = np.zeros_like(p1_mask)
        oy, ox = max(0, int(ys.min()) - 1), int(xs.min())
        layers.get("grille").rgba[oy, ox, 3] = 40
        outer_rim[oy, ox] = True
        layer_cleanup.rest_patch(layers, layers.get("grille"), top_half | outer_rim, picture[top_half | outer_rim, :3], suffix="rim_rest")
        out, told = lw.run(layers, picture, "gaps", "grille", places={"P1": "drop"})
        self.assertEqual(out.get("grille").alpha[p1_mask & gaps].max(), 0)
        self.assertLess(int(out.get("grille").alpha[oy, ox]), 128)
        for patch in (la for la in out.layers if out.rest_patch_carrier(la) == "grille"):      # it shows at rest only, and what the picture has
            at = p1_mask & (patch.alpha > 0)
            np.testing.assert_allclose(patch.rgba[at, :3].astype(int), picture[at, :3], atol=1)
        self.assertLessEqual(told["rest"]["max"], 1)

        # Example B: `box_rim_rest` sits between `box` (z=1) and `grille` (z=2)
        h, w = 80, 100
        box_m = np.zeros((h, w), bool)
        box_m[10:70, 10:90] = True
        p1 = np.zeros((h, w), bool)
        p1[25:45, 35:65] = True
        pic = np.full((h, w, 3), (200, 60, 50), np.uint8)
        pic[p1] = (80, 130, 190)
        full = np.full((h, w), 255, np.uint8)
        ls = LayerSet(w, h, profile="scene")
        ls.add("wall", np.dstack([np.full((h, w, 3), (40, 40, 40), np.uint8), full]), z=0.0, role="background")
        box_rgba = np.zeros((h, w, 4), np.uint8)
        box_rgba[box_m] = (10, 10, 10, 255)
        ls.add("box", box_rgba, z=1.0)
        ls.add("grille", np.dstack([pic, full]), z=2.0)
        ls.tree = {"parts": [
            {"name": "wall", "role": "scene", "parent": None},
            {"name": "box", "role": "object", "parent": None},
            {"name": "grille", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(p1))]},
        ], "orders": []}
        layer_cleanup.rest_patch(ls, ls.get("box"), p1, np.full((int(p1.sum()), 3), (12, 12, 12), np.uint8), suffix="rim_rest")
        out_b, told_b = lw.run(ls, pic, "gaps", "grille", places={"P1": "drop"})
        self.assertLessEqual(told_b["rest"]["max"], 1)
        for kept in ("box", "box_rim_rest"):                            # both had paint there
            np.testing.assert_array_equal(out_b.get(kept).rgba, ls.get(kept).rgba)
        patch = next(la for la in out_b.layers if out_b.rest_patch_carrier(la) == "grille")
        np.testing.assert_array_equal(patch.rgba[p1, :3], pic[p1])

    def test_place_stays_shut_whole_and_keeps_number_when_rest_cannot_hold(self):
        import layer_matte

        layers, picture, _, _ = self.numbered()
        # Make P1 bright inside the 0.8 multiply shadow zone (y >= 44) so unshading clips 240/0.8=300->255->204
        p1 = layer_matte.gap_mask(lw._may_open(layers.tree, "grille")[0], picture.shape[:2])
        p2 = layer_matte.gap_mask(lw._may_open(layers.tree, "grille")[1], picture.shape[:2])
        bad_part = p1 & (np.mgrid[:120, :160][0] >= 44)
        pic = picture.copy()
        pic[bad_part] = (240, 240, 240)
        layers.get("grille").rgba[bad_part, :3] = (240, 240, 240)
        # Keep P2 strictly above the shadow (or darken P2 to a safe colour) so P2 can open cleanly
        p2_low = p2 & (np.mgrid[:120, :160][0] >= 44)
        pic[p2_low] = (120, 120, 120)
        layers.get("grille").rgba[p2_low, :3] = (120, 120, 120)
        layers.get("shade").rgba[p2_low, 3] = 0
        layers.get("wall").rgba[p1 | p2] = 0                            # nothing lies behind, so the wall would need the colour itself

        out, told = lw.run(layers, pic, "gaps", "grille", places={"ALL": "drop", "P3": "keep"})
        self.assertEqual(told["answered"]["opened"], ["P2"])
        self.assertEqual(told["answered"]["stayed_shut"], ["P1"])
        self.assertEqual(out.get("grille").alpha[p1].min(), 255)
        self.assertEqual([p["id"] for p in lw._may_open(out.tree, "grille")], ["P1"])
        self.assertLessEqual(told["rest"]["max"], 1)
        real_opened = int(((layers.get("grille").alpha > 0) & (out.get("grille").alpha == 0) & p2).sum())
        self.assertEqual(told["answered"]["pixels"], real_opened)
        sentence = lw.words(layers, out, told)
        self.assertIn(f"Opened P2 on grille, {real_opened} pixels.", sentence)
        self.assertIn("P1 stayed shut", sentence)

    def test_empty_or_invalid_places_dict_refused_at_plan_and_direct_without_model(self):
        from capabilities.layerwork import plan as lw_plan

        layers, picture, _, _ = self.numbered()
        for bad in ({}, {"foo": "drop"}):
            with self.assertRaises(ValueError):
                lw_plan.validate({"do": "gaps", "layer": "grille", "places": bad})
        with (mock.patch("layer_depth.estimate", side_effect=AssertionError("depth model started")),
              mock.patch("layer_gaps.exact", side_effect=AssertionError("gaps model started"))):
            with self.assertRaisesRegex(lw.Refused, "cannot be empty"):
                lw.run(layers, picture, "gaps", "grille", places={})
            with self.assertRaisesRegex(lw.Refused, "Unknown places key"):
                lw.run(layers, picture, "gaps", "grille", places={"foo": "drop"})

    def test_already_open_place_changes_nothing_and_missing_mask_raises_refused(self):
        import layer_matte

        layers, picture, _, _ = self.numbered()
        p1 = layer_matte.gap_mask(lw._may_open(layers.tree, "grille")[0], picture.shape[:2])
        layers.get("grille").rgba[p1, 3] = 0
        layers.get("wall").rgba[p1, :3] = picture[p1]
        pic_now = layers.composite()[..., :3]
        before_rgba = layers.get("grille").rgba.copy()
        out, told = lw.run(layers, pic_now, "gaps", "grille", places={"P1": "drop"})
        np.testing.assert_array_equal(out.get("grille").rgba, before_rgba)
        self.assertEqual(told["changed"], [])
        self.assertTrue(any("already open" in n for n in told.get("notes") or ()))

        # Missing mask raises Refused with words instead of raw KeyError
        layers2, pic2, _, _ = self.numbered()
        lw._may_open(layers2.tree, "grille")[0].pop("mask")
        with self.assertRaisesRegex(lw.Refused, "has no mask"):
            lw.run(layers2, pic2, "gaps", "grille", places={"P1": "drop"})

    def test_keep_warns_when_picture_behind_still_holds_piece_of_thing(self):
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        h, w = 80, 100
        p1 = np.zeros((h, w), bool)
        p1[20:35, 20:35] = True  # draft left thing colour standing in wall behind P1
        p2 = np.zeros((h, w), bool)
        p2[20:35, 55:70] = True  # draft cleanly painted ground behind P2
        thing_col = np.array([210, 120, 60], np.uint8)
        ground_col = np.array([45, 90, 150], np.uint8)

        wall = np.dstack([np.broadcast_to(ground_col, (h, w, 3)).copy(), np.full((h, w), 255, np.uint8)])
        wall[p1, :3] = thing_col  # remain left standing in background behind P1
        part = np.zeros((h, w, 4), np.uint8)
        part[10:70, 10:90, :3] = thing_col
        part[10:70, 10:90, 3] = 255

        ls = LayerSet(w, h, profile="scene")
        ls.add("wall", wall, z=0.0, role="background")
        ls.add("part", part, z=1.0)
        places = [
            {**layer_matte.gap_places(p1)[0], "id": "P1"},
            {**layer_matte.gap_places(p2)[0], "id": "P2"},
        ]
        ls.tree = {"parts": [
            {"name": "wall", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(places)]},
        ], "orders": []}
        pic = ls.composite()[..., :3]

        out, told = lw.run(ls, pic, "gaps", "part", places={"ALL": "keep"})
        self.assertEqual(told["answered"]["kept"], ["P1", "P2"])
        self.assertEqual(told["answered"]["behind_holds"], ["P1"])
        words = lw.words(ls, out, told)
        self.assertIn("P1 stays part of part, and the picture behind still holds a piece of part there", words)
        self.assertNotIn("P2 stays part of part", words)
        self.assertEqual(lw._may_open(out.tree, "part"), [])

    def test_write_limit_protects_hair_keep_places_and_unrelated_rest_patches(self):
        import layer_cleanup
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        # 1a. Opening P1 two pixels below a soft hair rim with an unrelated rest correction
        h, w = 80, 100
        ground = np.full((h, w, 4), (40, 100, 160, 255), np.uint8)
        part = np.zeros((h, w, 4), np.uint8)
        part[16:64, 16:84] = (200, 70, 60, 255)
        hair = np.zeros((h, w), bool)
        hair[12:16, 20:80] = True
        part[hair] = (200, 70, 60, 140)
        p1 = np.zeros((h, w), bool)
        p1[18:25, 30:40] = True   # 70 px, 2 px below soft hair
        part[p1] = (40, 100, 160, 255)
        ls = LayerSet(w, h, profile="scene")
        ls.add("ground", ground, z=0.0, role="background")
        ls.add("part", part, z=1.0)
        ls.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(p1))]},
        ], "orders": []}
        # Put a rest patch on hair AND 1 pixel above P1 (outside P1)
        patch_m = hair.copy()
        patch_m[16:18, 30:40] = True
        layer_cleanup.rest_patch(ls, ls.get("part"), patch_m, np.full((int(patch_m.sum()), 3), (180, 80, 90), np.uint8), suffix="rim_rest")
        pic = ls.composite()[..., :3]
        orig_part = ls.get("part").rgba.copy()
        orig_patch = ls.get("part_rim_rest").rgba.copy()

        out, told = lw.run(ls, pic, "gaps", "part", places={"P1": "drop"})
        self.assertEqual(told["answered"]["opened"], ["P1"])
        self.assertLessEqual(told["rest"]["max"], 1)
        self.assertIn("write_limit", told["answered"])
        # Hair and unrelated rest patch must be byte-for-byte unchanged
        np.testing.assert_array_equal(out.get("part").rgba[hair], orig_part[hair])
        np.testing.assert_array_equal(out.get("part_rim_rest").rgba[patch_m], orig_patch[patch_m])

        # 1b. Touching P1/P2 with soft P2 answered keep: P2 must be byte-for-byte unchanged
        ls2 = LayerSet(w, h, profile="scene")
        ls2.add("ground", ground.copy(), z=0.0, role="background")
        p2_part = np.full((h, w, 4), (200, 70, 60, 255), np.uint8)
        m1 = np.zeros((h, w), bool)
        m1[20:30, 20:30] = True
        m2 = np.zeros((h, w), bool)
        m2[20:30, 30:40] = True
        p2_part[m1] = (40, 100, 160, 255)
        p2_part[m2] = (140, 80, 100, 190)
        ls2.add("part", p2_part, z=1.0)
        pl = [
            {**layer_matte.gap_places(m1)[0], "id": "P1"},
            {**layer_matte.gap_places(m2)[0], "id": "P2"},
        ]
        ls2.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(pl)]},
        ], "orders": []}
        pic2 = ls2.composite()[..., :3]
        orig_m2 = ls2.get("part").rgba[m2].copy()
        out2, told2 = lw.run(ls2, pic2, "gaps", "part", places={"ALL": "drop", "P2": "keep"})
        self.assertEqual(told2["answered"]["opened"], ["P1"])
        self.assertEqual(told2["answered"]["kept"], ["P2"])
        np.testing.assert_array_equal(out2.get("part").rgba[m2], orig_m2)

    def test_partially_covered_place_stays_open_and_names_remaining_pixels_and_cover(self):
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        h, w = 80, 100
        m1 = np.zeros((h, w), bool)
        m1[20:30, 20:30] = True  # 100 px
        cover_m = np.zeros((h, w), bool)
        cover_m[20:30, 21:30] = True  # covers 90 of 100 px

        # Case A: opening P1 under an opaque cover leaves 90 px -> P1 must NOT settle
        ls = LayerSet(w, h, profile="scene")
        ls.add("ground", np.full((h, w, 4), (40, 100, 160, 255), np.uint8), z=0.0, role="background")
        part = np.full((h, w, 4), (200, 70, 60, 255), np.uint8)
        part[m1] = (40, 100, 160, 255)
        ls.add("part", part, z=1.0)
        cov = np.zeros((h, w, 4), np.uint8)
        cov[cover_m] = (30, 180, 70, 255)
        ls.add("cover", cov, z=2.0)
        ls.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(m1))]},
            {"name": "cover", "role": "object", "parent": None},
        ], "orders": []}
        pic = ls.composite()[..., :3]
        out, told = lw.run(ls, pic, "gaps", "part", places={"P1": "drop"})
        self.assertEqual(told["answered"]["opened"], [])
        self.assertEqual(len(told["answered"]["partial"]), 1)
        self.assertEqual(told["answered"]["partial"][0]["id"], "P1")
        self.assertEqual(told["answered"]["partial"][0]["remaining_pixels"], 90)
        self.assertEqual(told["answered"]["partial"][0]["covered_by"], ["cover"])
        self.assertEqual([p["id"] for p in lw._may_open(out.tree, "part")], ["P1"])
        self.assertIn("90 pixels left", lw.words(ls, out, told))
        self.assertIn("cover", lw.words(ls, out, told))

    def test_back_restores_completely_removed_rest_patch(self):
        import layer_cleanup
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        h, w = 80, 100
        m1 = np.zeros((h, w), bool)
        m1[20:30, 20:30] = True
        ls = LayerSet(w, h, profile="scene")
        ls.add("ground", np.full((h, w, 4), (40, 100, 160, 255), np.uint8), z=0.0, role="background")
        part = np.full((h, w, 4), (200, 70, 60, 255), np.uint8)
        part[m1] = (40, 100, 160, 255)
        ls.add("part", part, z=1.0)
        ls.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(m1))]},
        ], "orders": []}
        layer_cleanup.rest_patch(ls, ls.get("part"), m1, np.full((100, 3), (40, 100, 160), np.uint8), suffix="rim_rest")
        pic = ls.composite()[..., :3]

        opened, told = lw.run(ls, pic, "gaps", "part", places={"P1": "drop"})
        self.assertNotIn("part_rim_rest", opened.names())
        restored, _ = lw.run(opened, pic, "back", "part", before=ls)
        self.assertIn("part_rim_rest", restored.names())
        np.testing.assert_array_equal(restored.get("part").rgba, ls.get("part").rgba)
        np.testing.assert_array_equal(restored.get("part_rim_rest").rgba, ls.get("part_rim_rest").rgba)
        np.testing.assert_array_equal(restored.get("ground").rgba, ls.get("ground").rgba)
        self.assertEqual([la.name for la in restored.ordered()], [la.name for la in ls.ordered()])

    def test_refreshed_sheet_uses_real_ids_warns_on_omitted_cards_and_refuses_stale_sheet(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        import cutout
        import layer_matte
        import layer_rounds
        import layer_steps
        from layerset import LayerSet

        layers, picture, _, _ = self.numbered()
        # Stamp initial sheet
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "r1"
            d2 = Path(td) / "r2"
            sheets1 = layer_steps.openings_sheets(picture, layers, d1)
            self.assertEqual(sheets1, {"grille": "openings/grille.png"})
            old_sid = layer_steps.places_sheet_id(layers.tree, "grille")
            self.assertTrue(old_sid)

            # Settle P1 with dest=d2 -> writes refreshed sheet with P2, P3 and new sheet_id
            out, told = lw.run(layers, picture, "gaps", "grille", places={"sheet": old_sid, "P1": "drop"}, dest=d2)
            self.assertEqual(told["answered"]["openings_sheet"], "openings/grille.png")
            new_sid = told["answered"]["sheet_id"]
            self.assertNotEqual(new_sid, old_sid)
            self.assertTrue((d2 / "openings/grille.png").is_file())
            self.assertIn("openings/grille.png", lw.words(layers, out, told))

            # Stale answer for old_sid is refused with one sentence naming the new sheet
            with self.assertRaisesRegex(lw.Refused, rf"older sheet.*openings/grille\.png.*{new_sid}"):
                lw.run(out, picture, "gaps", "grille", places={"sheet": old_sid, "P2": "drop"})

            # Check renderer prints real ID "P2" (not row index "P1") and prints omission notice for > 24 offers
            drawn_text = []
            orig_text = cutout.ImageDraw.ImageDraw.text if hasattr(cutout, "ImageDraw") else None
            from PIL import ImageDraw
            real_text = ImageDraw.ImageDraw.text
            def spy_text(self_d, xy, text, *args, **kwargs):
                drawn_text.append(str(text))
                return real_text(self_d, xy, text, *args, **kwargs)
            with mock.patch.object(ImageDraw.ImageDraw, "text", spy_text):
                layer_steps.openings_sheets(picture, out, Path(td) / "r3")
            self.assertTrue(any(t == "P2" or t.startswith(("P2 ", "P2,")) for t in drawn_text), drawn_text)
            self.assertFalse(any(t == "P1" or t.startswith(("P1 ", "P1,")) for t in drawn_text), drawn_text)

            # > 24 offers: omission notice appears on sheet
            drawn_text.clear()
            big_h, big_w = 240, 240
            src_big = np.full((big_h, big_w, 3), (40, 100, 160), np.uint8)
            cut_big = np.full((big_h, big_w, 4), (200, 70, 60, 255), np.uint8)
            offers = []
            for idx in range(30):
                r, c = divmod(idx, 6)
                y0, x0 = 10 + r * 30, 10 + c * 30
                offers.append({
                    "id": f"P{idx + 5}",
                    "box": [x0, y0, x0 + 6, y0 + 6],
                    "pixels": 36,
                    "kind": "may be an opening",
                    "local_mask": np.ones((6, 6), bool),
                })
            with mock.patch.object(ImageDraw.ImageDraw, "text", spy_text):
                cutout.render_pocket_offers_sheet(src_big, cut_big, offers, Path(td) / "many.png", sheet_id="deadbeef")
            self.assertTrue(any("Showing 24 of 30 places in detail" in t for t in drawn_text), drawn_text)
            self.assertTrue(any("P5 may be an opening" in t for t in drawn_text), drawn_text)

    def test_a_place_with_a_small_mask_is_drawn_whole_where_it_lies(self):
        """The sheet of a layer hands over each place with its own small mask, and a wide opening is seen to both ends."""
        import cutout

        source = np.full((300, 400, 3), (40, 100, 160), np.uint8)
        layer = np.full((300, 400, 4), (200, 70, 60, 255), np.uint8)
        box = [120, 40, 340, 240]
        with tempfile.TemporaryDirectory() as td:
            sheet = Path(td) / "sheet.png"
            cutout.render_pocket_offers_sheet(source, layer, [{"id": "P7", "box": box, "pixels": 220 * 200, "kind": "may be an opening",
                                                               "local_mask": np.ones((200, 220), bool)}], sheet, sheet_id="cafe")
            with Image.open(sheet) as im:
                rgb = np.asarray(im.convert("RGB")).astype(int)
        rim = np.abs(rgb - np.array(ImageColor.getrgb(cutout._OFFER_COLOURS[0]))).max(axis=2) == 0
        y, x = np.nonzero(rim[300:, :])                 # below the overview, at 200 %
        self.assertEqual((x.max() - x.min() + 1, y.max() - y.min() + 1), (2 * 220 + 2, 2 * 200 + 2))

    def test_refused_place_does_not_veto_touching_valid_place(self):
        import layer_matte
        import layer_rounds
        from layerset import LayerSet

        # P1 (impossible: bright colour inside 0.8 multiply shadow between ground and part -> clips >255)
        # touches P2 (valid: dark colour inside same shadow -> unshades cleanly within 0..255)
        h, w = 80, 100
        m1 = np.zeros((h, w), bool)
        m1[20:30, 20:30] = True  # 100 px
        m2 = np.zeros((h, w), bool)
        m2[20:30, 30:40] = True  # 100 px, directly touching P1 along x=30
        ls = LayerSet(w, h, profile="scene")
        ls.add("ground", np.full((h, w, 4), (40, 100, 160, 255), np.uint8), z=0.0, role="background")
        sh = np.zeros((h, w, 4), np.uint8)
        sh[15:35, 15:45] = (204, 204, 204, 255)  # 0.8 multiply shadow between ground and part
        ls.add("shade", sh, z=0.5, blend="multiply", role="shadow")
        part = np.full((h, w, 4), (100, 60, 50, 255), np.uint8)
        part[m1] = (240, 240, 240, 255)  # 240 / 0.8 = 300 -> clips -> P1 cannot open
        part[m2] = (80, 120, 140, 255)   # 80..140 / 0.8 = 100..175 -> fits -> P2 CAN open!
        ls.add("part", part, z=1.0)
        pl = [
            {**layer_matte.gap_places(m1)[0], "id": "P1"},
            {**layer_matte.gap_places(m2)[0], "id": "P2"},
        ]
        ls.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "shade", "role": "shadow", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(pl)]},
        ], "orders": []}
        pic = ls.composite()[..., :3]
        ls.get("ground").rgba[m1 | m2] = 0

        out, told = lw.run(ls, pic, "gaps", "part", places={"ALL": "drop"})
        self.assertEqual(told["answered"]["stayed_shut"], ["P1"])
        self.assertEqual(told["answered"]["opened"], ["P2"])
        self.assertEqual(told["answered"]["pixels"], 100)
        self.assertEqual(out.get("part").alpha[m1].min(), 255)
        self.assertEqual(out.get("part").alpha[m2].max(), 0)
        self.assertEqual([p["id"] for p in lw._may_open(out.tree, "part")], ["P1"])
        self.assertLessEqual(told["rest"]["max"], 1)

    def test_damaged_compressed_place_mask_raises_plain_refused(self):
        import base64
        layers, picture, _, _ = self.numbered()
        # Truncated zlib payload -> must raise Refused with a plain sentence, never raw zlib.error
        layers.tree["parts"][2]["open"][0]["places"][0]["mask"] = base64.b64encode(b"\x78\x9c\x01\x02").decode()
        with self.assertRaisesRegex(lw.Refused, "damaged mask"):
            lw.run(layers, picture, "gaps", "grille", places={"P1": "drop"})
        # Invalid base64 payload -> same plain sentence
        layers.tree["parts"][2]["open"][0]["places"][0]["mask"] = "%%%not-base64%%%"
        with self.assertRaisesRegex(lw.Refused, "damaged mask"):
            lw.run(layers, picture, "gaps", "grille", places={"P1": "drop"})

    def test_linear_space_overlap_keep_legacy_completed_and_mask_sheet_id(self):
        import tempfile
        from pathlib import Path
        import layer_matte
        import layer_rounds
        import layer_steps
        from layerset import LayerSet

        # 1. Linear blend space preserved in working window under half-opacity cover
        h, w = 80, 80
        m1 = np.zeros((h, w), bool)
        m1[20:30, 20:30] = True
        ls = LayerSet(w, h, profile="scene", space="linear")
        ls.add("ground", np.full((h, w, 4), (40, 100, 160, 255), np.uint8), z=0.0, role="background")
        part = np.full((h, w, 4), (200, 70, 60, 255), np.uint8)
        part[m1] = (40, 100, 160, 128)
        ls.add("part", part, z=1.0)
        top = np.zeros((h, w, 4), np.uint8)
        top[20:35, 18:40] = (25, 240, 100, 128)
        ls.add("top", top, z=2.0)
        ls.tree = {"schema": "artpipe.parttree/1", "width": w, "height": h, "parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(m1))]},
            {"name": "top", "role": "object", "parent": None},
        ], "orders": []}
        pic = ls.composite()[..., :3]
        sub = lw._crop_set(ls, np.s_[0:75, 0:75])
        self.assertEqual(sub.space, "linear")
        self.assertEqual(int(np.abs(sub.composite().astype(np.int16)[..., :3] - pic[:75, :75]).max()), 0)
        out_lin, told_lin = lw.run(ls, pic, "gaps", "part", places={"P1": "drop"}, pixel_art=True)
        self.assertEqual(told_lin["answered"]["opened"], ["P1"])
        self.assertLessEqual(told_lin["rest"]["max"], 1)

        # 2. Overlapping drop + keep: keep wins on shared 40 px, drop stays open as partial
        m2 = np.zeros((h, w), bool)
        m2[20:30, 26:36] = True  # shares 40 px with m1
        ls_ov = LayerSet(w, h, profile="scene")
        ls_ov.add("ground", np.full((h, w, 4), (40, 100, 160, 255), np.uint8), z=0.0, role="background")
        part_ov = np.full((h, w, 4), (200, 70, 60, 255), np.uint8)
        part_ov[m1 | m2] = (40, 100, 160, 255)
        ls_ov.add("part", part_ov, z=1.0)
        pl = [{**layer_matte.gap_places(m1)[0], "id": "P1"}, {**layer_matte.gap_places(m2)[0], "id": "P2"}]
        ls_ov.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(pl)]},
        ], "orders": []}
        pic_ov = ls_ov.composite()[..., :3]
        orig_m2 = ls_ov.get("part").rgba[m2].copy()
        out_ov, told_ov = lw.run(ls_ov, pic_ov, "gaps", "part", places={"ALL": "drop", "P2": "keep"})
        self.assertEqual(told_ov["answered"]["kept"], ["P2"])
        self.assertEqual(told_ov["answered"]["opened"], [])
        self.assertEqual(told_ov["answered"]["pixels"], 60)
        self.assertEqual(told_ov["answered"]["kept_overlap"]["P1"], {"pixels": 40, "kept_by": ["P2"]})
        self.assertEqual(told_ov["answered"]["partial"][0]["remaining_pixels"], 40)
        self.assertEqual(told_ov["answered"]["partial"][0]["kept_by"], ["P2"])
        np.testing.assert_array_equal(out_ov.get("part").rgba[m2], orig_m2)
        self.assertEqual([p["id"] for p in lw._may_open(out_ov.tree, "part")], ["P1"])

        # 3. Legacy completion-only mask outside window stays intact after windowed open
        ls_leg = LayerSet(240, 160, profile="scene")
        g_leg = np.full((160, 240, 4), (49, 100, 149, 255), np.uint8)
        far_comp = np.zeros((160, 240), bool)
        far_comp[120:128, 207:215] = True  # 64 px far outside the P1 window
        ls_leg.add("ground", g_leg, z=0.0, role="background", completed=far_comp.copy())
        p_leg = np.full((160, 240, 4), (200, 70, 60, 255), np.uint8)
        pm = np.zeros((160, 240), bool)
        pm[20:30, 20:30] = True
        p_leg[pm] = (49, 100, 149, 255)
        ls_leg.add("part", p_leg, z=1.0)
        ls_leg.tree = {"parts": [
            {"name": "ground", "role": "scene", "parent": None},
            {"name": "part", "role": "object", "parent": None, "open": [layer_rounds.may_open(layer_matte.gap_places(pm))]},
        ], "orders": []}
        pic_leg = ls_leg.composite()[..., :3]
        out_leg, _ = lw.run(ls_leg, pic_leg, "gaps", "part", places={"P1": "drop"})
        self.assertEqual(int((out_leg.get("ground").completed & far_comp).sum()), 64)

        # 4. Sheet sign follows mask bits (1 moved pixel changes sign) & legacy stale refusal writes new sheet
        aa, ab = m1.copy(), m1.copy()
        aa[25, 25] = False
        ab[25, 26] = False
        t_a = {"parts": [{"name": "part", "role": "object", "open": [layer_rounds.may_open(layer_matte.gap_places(aa))]}]}
        t_b = {"parts": [{"name": "part", "role": "object", "open": [layer_rounds.may_open(layer_matte.gap_places(ab))]}]}
        self.assertNotEqual(layer_steps.places_sheet_id(t_a, "part"), layer_steps.places_sheet_id(t_b, "part"))
        with tempfile.TemporaryDirectory() as td:
            dest_p = Path(td)
            cur_sid = layer_steps.places_sheet_id(ls_leg.tree, "part")
            with self.assertRaisesRegex(lw.Refused, rf"openings/part\.png.*{cur_sid}"):
                lw.run(ls_leg, pic_leg, "gaps", "part", places={"sheet_id": "00000000", "P1": "drop"}, dest=dest_p)
            self.assertTrue((dest_p / "openings/part.png").is_file())

        # 5. Legacy set containing a place opened by itself gives a plain re-lift message, not 'has no place'
        p3_legacy = {**layer_matte.gap_places(m2)[0], "id": "P3"}
        ls_leg.tree["parts"][1]["open"].append({"check": "opened", "at": p3_legacy["at"], "tried": 0, "hint": True, "pixels": 100, "places": [p3_legacy], "say": "legacy"})
        with self.assertRaisesRegex(lw.Refused, r"earlier state.*lift part again"):
            lw.run(ls_leg, pic_leg, "gaps", "part", places={"P3": "keep"})

        # 6. Ranges and comma lists in `places`, with single numbers beating ranges regardless of dict order
        from cutout import normalize_places
        norm1 = normalize_places({"P1-P5": "drop", "P2,P4": "keep"})
        norm2 = normalize_places({"P2,P4": "keep", "P1-P5": "drop"})
        self.assertEqual(norm1, {"P1": "drop", "P2": "keep", "P3": "drop", "P4": "keep", "P5": "drop"})
        self.assertEqual(norm2, norm1)
        with self.assertRaises(ValueError):
            normalize_places({"P5-P2": "drop"})
        # End-to-end range + list answer through layerwork do=gaps
        layers_r, pic_r, gaps_r, light_r = self.numbered()
        out_r, told_r = lw.run(layers_r, pic_r, "gaps", "grille", places={"P3": "keep", "P1-P3": "drop"})
        self.assertEqual(told_r["answered"]["opened"], ["P1", "P2"])
        self.assertEqual(told_r["answered"]["kept"], ["P3"])
        self.assertEqual(out_r.get("grille").alpha[gaps_r].max(), 0)
        self.assertEqual(out_r.get("grille").alpha[light_r].min(), 255)

    def test_gap_owner_keeps_first_equal_share_and_leaves_empty_pixels_unowned(self):
        import layer_gaps

        h, w = 8, 10
        left = np.zeros((h, w, 4), np.uint8)
        right = left.copy()
        left[:, 2:8] = (200, 90, 30, 255)
        right[:, 4:6] = (20, 90, 150, 255)
        layers = layerset.LayerSet(w, h)
        for name, pixels in (("base", left), ("panel", right)):
            layers.add(name, pixels)
        weights = {"base": left[..., 3] / 255.0, "panel": right[..., 3] / 255.0}

        def exact(rgb, rows, owner, depth, **kwargs):
            np.testing.assert_array_equal(owner[:, 4:6], 0)
            np.testing.assert_array_equal(owner[:, :2], -1)
            return owner, [], []

        with (mock.patch.object(layerset.LayerSet, "visible_masks", return_value=weights),
              mock.patch.object(layer_gaps, "exact", side_effect=exact)):
            out, told = lw.run(layers, layers.composite(), "gaps", "panel", depth=np.zeros((h, w)))
        self.assertEqual((told["changed"], told["notes"]), ([], ["No opening was found in panel. The set is unchanged."]))
        np.testing.assert_array_equal(out.composite(), layers.composite())

    def test_gap_soft_rim_keeps_translucent_source_coverage(self):
        import layer_gaps

        h, w = 25, 31
        layers = layerset.LayerSet(w, h)
        layers.add("ground", np.full((h, w, 4), (30, 55, 100, 35), dtype=np.uint8))
        layers.add("panel", np.full((h, w, 4), (130, 60, 30, 150), dtype=np.uint8))
        cover = np.zeros((h, w, 4), np.uint8)
        cover[:, 10:20] = (200, 70, 20, 70)
        layers.add("glass", cover)
        picture = layers.composite()

        def exact(rgb, rows, owner, depth, **kwargs):
            alpha = np.ones((h, w), np.float32)
            alpha[4:21, 6:23] = 0.4
            return owner.copy(), [None, alpha, None], [{}, {}, {}]

        with (mock.patch.object(layer_gaps, "exact", side_effect=exact),
              mock.patch.object(layer_gaps, "unmix_rim", side_effect=lambda rgb, mask, alpha, **kw: (rgb, alpha, {}))):
            result, report = lw.run(layers, picture, "gaps", "panel", depth=np.zeros((h, w)))
        for name in layers.names():
            np.testing.assert_array_equal(result.get(name).rgba, layers.get(name).rgba)
        self.assertEqual(report["rest"]["max"], 0)
        self.assertEqual(report["asked_openings"], ["P1"])          # nothing opaque is known behind it

    def test_gaps_in_pixel_art_opens_whole_cells_and_invents_no_colour(self):
        import layer_gaps

        cell, n = 4, 16
        up = lambda a: np.asarray(a).repeat(cell, 0).repeat(cell, 1)  # noqa: E731
        ring = np.zeros((n, n), bool)
        ring[3:13, 3:13] = True
        hole = np.zeros((n, n), bool)
        hole[6:10, 6:10] = True
        colours = np.full((n, n, 3), (250, 240, 215), np.uint8)
        colours[ring] = (15, 27, 22)
        colours[ring & ~hole & (np.indices((n, n)).sum(axis=0) % 2 == 0)] = (39, 68, 47)
        colours[hole] = (250, 240, 215)
        picture, thing = up(colours), up(ring)
        layers = layerset.LayerSet(n * cell, n * cell)
        layers.add("ground", np.dstack([picture, np.where(thing, 0, 255).astype(np.uint8)]), role="background")
        layers.add("frame", np.dstack([picture, np.where(thing, 255, 0).astype(np.uint8)]))
        alpha = up(ring & ~hole).astype(np.float32)

        def exact(rgb, rows, owner, depth, **kwargs):
            new = owner.copy()
            new[up(hole)] = 0
            return new, [None, alpha], [{}, {"pixel_grid": {"grid_size": cell, "grid_offset": [0, 0]}}]

        with mock.patch.object(layer_gaps, "exact", side_effect=exact):
            result, _ = lw.run(layers, np.dstack([picture, np.full(thing.shape, 255, np.uint8)]), "gaps", "frame", depth=np.zeros(thing.shape))
        for la in (result.get("ground"), result.get("frame")):
            self.assertTrue(np.isin(la.alpha, (0, 255)).all(), la.name)
        shown = result.get("ground").rgba[result.get("ground").alpha > 0][:, :3]
        self.assertEqual(int((shown != (250, 240, 215)).any(axis=1).sum()), 0)

    def test_gap_does_not_repaint_an_intermediate_receiver_under_two_covers(self):
        import layer_gaps

        h, w = 28, 36
        opening = np.s_[9:19, 13:23]
        layers = layerset.LayerSet(w, h)
        for name, colour in (
            ("ground", (20, 70, 170, 255)),
            ("veil", (130, 45, 30, 75)),
            ("panel", (200, 170, 50, 255)),
            ("glass_a", (60, 120, 200, 78)),
            ("glass_b", (50, 180, 80, 49)),
        ):
            pixels = np.zeros((h, w, 4), np.uint8)
            if name in ("ground", "panel"):
                pixels[:] = colour
            else:
                pixels[opening] = colour
            if name == "panel":                                     # what lies behind is seen in the opening
                pixels[opening] = layers.composite()[opening]
            layers.add(name, pixels)
        picture = layers.composite()

        def exact(rgb, rows, owner, depth, **kwargs):
            alpha = np.ones((h, w), np.float32)
            alpha[opening] = 0
            owners = owner.copy()
            owners[opening] = 0
            return owners, [None, None, alpha, None, None], [{}, {}, {}, {}, {}]

        with mock.patch.object(layer_gaps, "exact", side_effect=exact):
            result, report = lw.run(layers, picture, "gaps", "panel", depth=np.zeros((h, w)))
        for name in layers.names() - {"panel"}:                      # they show it already, so only the panel goes
            np.testing.assert_array_equal(result.get(name).rgba, layers.get(name).rgba)
        self.assertFalse(result.get("panel").alpha[opening].any())
        self.assertLessEqual(report["rest"]["max"], 1)

    def test_gaps_clears_partial_cover_border_loops_and_holds_exact_rest(self):
        """Item 1a: opened pixels under a soft front edge (0 < cov_above < 1) are cleared with exact rest."""
        import layer_cleanup

        h, w = 80, 100
        bg_rgb = np.full((h, w, 3), (30, 80, 40), dtype=np.uint8)
        # Fence layer covers [10:70, 10:90] with white slats and the ground seen inside [20:60, 35:65]
        fence = np.zeros((h, w, 4), dtype=np.uint8)
        fence[10:70, 10:90] = (240, 240, 240, 255)
        fence[20:60, 35:65, :3] = bg_rgb[20:60, 35:65]
        # Foreground grass patch overlaps the middle of the gap with a 2-px soft anti-aliased border!
        grass = np.zeros((h, w, 4), dtype=np.uint8)
        grass[32:52, 42:58] = (55, 130, 35, 255)
        grass[30:32, 40:60] = (55, 130, 35, 110)   # 0 < cov < 0.5
        grass[52:54, 40:60] = (55, 130, 35, 190)   # 0.5 <= cov < 1.0
        grass[30:54, 40:42] = (55, 130, 35, 140)
        grass[30:54, 58:60] = (55, 130, 35, 90)

        ls = layerset.LayerSet(w, h)
        ls.add("background", np.dstack([bg_rgb, np.full((h, w), 255, np.uint8)]), z=0, role="background")
        ls.add("fence", fence, z=1, role="element")
        ls.add("grass", grass, z=2, role="element")
        pic = ls.composite()

        # Mock exact() opens the entire gap [20:60, 35:65] (alpha=0) and keeps slats (alpha=1)
        def fake_exact(rgb, rows, owner, depth, **kw):
            a_f = (fence[..., 3] > 0).astype(np.float32)
            a_f[20:60, 35:65] = 0.0
            new_own = owner.copy()
            new_own[(owner == 1) & (a_f == 0)] = 0
            return new_own, [np.ones((h, w), np.float32), a_f, (grass[..., 3] > 0).astype(np.float32)], [{}, {"status": "ok"}, {}]

        import layer_gaps
        with mock.patch.object(layer_gaps, "exact", side_effect=fake_exact), \
                mock.patch("layer_depth.estimate", return_value=[np.zeros((h, w), np.float32)]):
            out, rep = lw.run(ls, pic, "gaps", "fence")

        # Every single partial-cover border pixel inside the gap must be opened (0 dark-loop pixels!)
        cov = lw.cover(ls, "fence")
        gap_partial = (cov > 0) & (cov < 1.0)
        gap_partial[:20, :] = False; gap_partial[60:, :] = False; gap_partial[:, :35] = False; gap_partial[:, 65:] = False
        self.assertGreater(int(gap_partial.sum()), 50)
        self.assertEqual(int((out.get("fence").alpha[gap_partial] > 0).sum()), 0)
        self.assertTrue(layer_cleanup.rest_error(out, pic)["ok"])

    def test_gaps_closes_behind_cover_partial_seam_and_skips_redundant_second_pass(self):
        """Item 1b + 2b: whole_behind fills 0 < cov_above < 1 seam with exact rest; second default gaps pass skips."""
        import layer_cleanup

        h, w = 80, 100
        bg_rgb = np.full((h, w, 3), (200, 195, 185), dtype=np.uint8)
        chair = np.zeros((h, w, 4), dtype=np.uint8)
        chair[15:65, 15:85] = (95, 65, 45, 255)
        # Front pot covers middle of chair, with a semi-transparent border band (cov = 0.55) where chair was cut away
        pot = np.zeros((h, w, 4), dtype=np.uint8)
        pot[28:54, 42:58] = (140, 80, 50, 255)
        pot[25:28, 39:61] = (140, 80, 50, 140)
        pot[54:57, 39:61] = (140, 80, 50, 140)
        chair[pot[..., 3] > 0] = 0

        ls = layerset.LayerSet(w, h)
        ls.add("background", np.dstack([bg_rgb, np.full((h, w), 255, np.uint8)]), z=0, role="background")
        ls.add("chair", chair, z=1, role="element")
        ls.add("pot", pot, z=2, role="element")
        pic = ls.composite()

        calls = []

        def fake_exact(rgb, rows, owner, depth, **kw):
            calls.append(1)
            a_c = np.zeros((h, w), dtype=np.float32)
            a_c[15:65, 15:85] = 1.0
            joined = np.full((h, w, 3), (95, 65, 45), dtype=np.uint8)
            if isinstance(kw.get("source_map_out"), dict):
                kw["source_map_out"][1] = joined
            return owner.copy(), [np.ones((h, w), np.float32), a_c, (pot[..., 3] > 0).astype(np.float32)], [{}, {"status": "ok", "whole_behind": True}, {}]

        import layer_gaps
        with mock.patch.object(layer_gaps, "exact", side_effect=fake_exact), \
                mock.patch("layer_depth.estimate", return_value=[np.zeros((h, w), np.float32)]):
            out1, _ = lw.run(ls, pic, "gaps", "chair", peeled=np.full((h, w, 3), (95, 65, 45), dtype=np.uint8))
            # Second default call without new options must skip re-running exact()!
            out2, rep2 = lw.run(out1, pic, "gaps", "chair")

        cov = lw.cover(ls, "chair")
        seam = (cov > 0) & (cov < 1.0)
        self.assertGreater(int(seam.sum()), 50)
        self.assertEqual(int((out1.get("chair").alpha[seam] == 0).sum()), 0)
        self.assertTrue(layer_cleanup.rest_error(out1, pic)["ok"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(rep2.get("skipped"), "already_opened")

    def test_whole_takes_a_new_tip_past_the_cover_and_keeps_rest(self):
        layers = layerset.LayerSet(64, 64)
        ground = np.full((64, 64, 4), 255, np.uint8)
        layers.add("paper", ground.copy(), role="background", z=0)
        target = np.zeros_like(ground)
        target[30:48, 23:43] = (190, 70, 25, 255)
        target[42, 44] = (253, 253, 253, 255)
        layers.add("head", target, z=1)
        cover = np.zeros_like(ground)
        cover[14:30, 18:48] = (70, 40, 20, 255)
        layers.add("hat", cover, z=2)
        source = layers.composite()
        alpha = np.zeros(source.shape[:2], np.uint8)
        alpha[8:48, 23:43] = 255
        alpha[39:47, 23] = 110
        raw = ground[..., :3].copy()
        raw[alpha == 255] = (190, 70, 25)
        raw[alpha == 110] = source[alpha == 110, :3]
        out, report = lw.run(layers, source, "whole", "head", covers=["hat"], behind_rgb=raw, mask=alpha, dest=None)
        self.assertTrue(report["rest"]["ok"])
        self.assertTrue(np.array_equal(out.composite(), source))
        self.assertTrue(np.array_equal(out.get("head").alpha, alpha))
        self.assertGreater(report["whole"]["draft_lift"]["written"], 0)
        self.assertEqual(report["whole"]["draft_lift"]["released_old_outline"]["head"], 1)
        out.get("hat").visible = False
        opened = out.composite()[..., :3]
        np.testing.assert_array_equal(opened[8:31, 24:43], raw[8:31, 24:43])
        np.testing.assert_array_equal(opened[42, 44], source[42, 44, :3])

    def test_a_draft_that_took_the_thing_itself_away_is_refused(self):
        from layerset import LayerSet
        ground = np.full((60, 80, 4), (90, 140, 90, 255), np.uint8)
        layers = LayerSet(80, 60)
        layers.add("wall", ground, z=0, role="background")
        for z, (name, place, colour) in enumerate((("lower", np.s_[26:34, 5:75], (120, 70, 30)), ("upper", np.s_[5:55, 34:44], (60, 90, 170))), 1):
            rgba = np.zeros_like(ground)
            rgba[place] = (*colour, 255)
            layers.add(name, rgba, z=z)
        source, before = layers.composite(), layers.copy()
        found = np.zeros(source.shape[:2], np.uint8)
        found[26:34, 34:44] = 255                           # all that the matte still meets
        with self.assertRaisesRegex(lw.Refused, "took lower away too: 80 of its 560 pixels were left.*`pick` another"):
            lw.run(layers, source, "whole", "lower", covers=["upper"], behind_rgb=ground[..., :3], mask=found, dest=None)
        np.testing.assert_array_equal(layers.get("lower").rgba, before.get("lower").rgba)

    def test_whole_passes_removal_fields_to_shared_fill(self):
        import layer_fill_shared

        layers, source = scene()
        with (mock.patch.object(layer_fill_shared, "fill_behind", return_value={"reason": "stop before matting"}) as fill,
              mock.patch("layer_rounds._run_segment_specs", return_value={
                  k: [np.ones_like(source[..., 0])] for k in ("region_0", "region_1")
              })):
            with self.assertRaisesRegex(lw.Refused, "stop before matting"):
                lw.run(layers, source, "whole", "cart", covers=["post"], show_target="hole",
                       goes_too=["cast shadow"], neighbours=["wheel"], stands_on="pavement", dest=None)
        for field, expected in (("show_target", "hole"), ("stands_on", "pavement")):
            self.assertEqual(fill.call_args.kwargs[field], expected)
        self.assertEqual(fill.call_args.kwargs["goes_too"][0]["name"], "cast shadow")
        self.assertEqual(fill.call_args.kwargs["neighbours"][0]["name"], "wheel")

    def test_whole_leaves_the_shade_of_the_cover_with_the_cover(self):
        for how, seam in (("shadow", "off"), ("rest", "off"), ("shadow", "auto"), ("rest", "auto")):
            with self.subTest(how=how, seam=seam):
                layers = layerset.LayerSet(64, 64)
                blank = np.zeros((64, 64, 4), np.uint8)
                layers.add("paper", np.full_like(blank, 255), role="background", z=0, id=1)
                plate = blank.copy()
                plate[20:50, 8:56] = (150, 155, 160, 255)
                part = plate.copy()
                part[20:34, 14:28] = 0
                layers.add("plate", part, z=1, id=2)
                arm = blank.copy()
                arm[4:34, 14:28] = (220, 180, 20, 255)
                shade = blank.copy()
                shade[24:32, 28:62] = (30, 30, 30, 255)
                layers.add("arm", arm, z=3, id=3)
                parts = [{"name": n, "id": i, "role": "object"} for i, n in enumerate(("paper", "plate", "arm"), 1)]
                if how == "shadow":
                    layers.add("arm_shadow", shade, z=2, role="shadow", blend="multiply", id=4)
                    parts.append({"name": "arm_shadow", "id": 4, "role": "shadow", "of": "arm"})
                else:
                    layers.add("arm_draft_rest", shade, z=2, id=4, extra={"rest_only": True, "seen_of": "arm"})
                    parts.append({"name": "arm_draft_rest", "id": 4, "role": "object", "parent": "arm"})
                layers.tree = {"parts": parts}
                source = layers.composite()
                raw = source[..., :3].copy()
                raw[arm[..., 3] > 0] = 255
                raw[20:34, 14:28] = plate[30, 30, :3]
                out, report = lw.run(layers, source, "whole", "plate", covers=["arm"], behind_rgb=raw, mask=plate[..., 3], seam=seam, dest=None)
                self.assertTrue(report["rest"]["ok"])
                np.testing.assert_array_equal(out.composite(), source)
                np.testing.assert_array_equal(out.get("plate").rgba[24:32, 30:56, :3], plate[24:32, 30:56, :3])
                np.testing.assert_array_equal(out.get("plate").rgba[21:33, 15:27], plate[21:33, 15:27])

    def test_whole_puts_hidden_rim_behind_an_explicit_lower_cover(self):
        layers = layerset.LayerSet(64, 64)
        ground = np.full((64, 64, 4), 255, np.uint8)
        layers.add("paper", ground.copy(), role="background", z=0)
        cover = np.zeros_like(ground)
        cover[26:55, 18:48] = (70, 40, 20, 255)
        layers.add("head", cover, z=1)
        target = np.zeros_like(ground)
        target[12:26, 14:52] = (190, 150, 65, 255)
        layers.add("hat", target, z=2)
        source = layers.composite()
        alpha = np.zeros(source.shape[:2], np.uint8)
        alpha[12:36, 18:48] = 255
        raw = ground[..., :3].copy()
        raw[alpha > 0] = (190, 150, 65)
        out, report = lw.run(layers, source, "whole", "hat", covers=["head"], behind_rgb=raw, mask=alpha, dest=None)
        back = out.get("hat_back")
        self.assertTrue(report["rest"]["ok"])
        self.assertLess(back.z, out.get("head").z)
        self.assertEqual(lw.row(out.tree, back.name)["parent"], "hat")
        np.testing.assert_array_equal(out.composite(), source)
        out.get("head").visible = False
        np.testing.assert_array_equal(out.composite()[27:35, 18:48, :3], raw[27:35, 18:48])

    def test_whole_can_complete_a_part_twice_with_separate_rest_corrections(self):
        layers = layerset.LayerSet(48, 36)
        blank = np.zeros((36, 48, 4), np.uint8)
        layers.add("paper", np.full_like(blank, 255), role="background", z=0)
        tiny = blank.copy()
        tiny[16, 4] = (130, 40, 30, 255)
        layers.add("part", tiny, z=1)
        for k, (name, x, colour) in enumerate((("left", 8, 65), ("right", 22, 110)), 2):
            cover = blank.copy()
            cover[8:26, x:x+18] = (colour, colour, colour, 180)
            cover[9:25, x+1:x+16, 3] = 255
            cover[16, 22, 3] = 180
            layers.add(name, cover, z=k)
        source = layers.composite()
        alpha = blank[..., 3].copy()
        alpha[12:21, 4:40] = 255
        raw = np.full_like(source[..., :3], 255)
        raw[alpha > 0] = (130, 40, 30)
        first, report = lw.run(layers, source, "whole", "part", covers=["right", "left"],
                               behind_rgb=raw, mask=alpha, seam="off", dest=None)
        patches = report["whole"]["draft_lift"]["rest_patches"]
        self.assertEqual(set(patches), {"left", "right"})
        self.assertEqual(first.get(patches["left"]).alpha[16, 22], 0)
        self.assertGreater(first.get(patches["right"]).alpha[16, 22], 0)
        kept = first.copy()
        kept.get("right").visible = False
        np.testing.assert_array_equal(kept.composite()[16, 8], source[16, 8])
        np.testing.assert_array_equal(first.composite(), source)

        alpha[12:14, 20:35] = 0
        raw[alpha == 0] = 255
        again, report = lw.run(first, source, "whole", "part", covers=["right", "left"],
                               behind_rgb=raw, mask=alpha, seam="off", dest=None)
        np.testing.assert_array_equal(again.get("part").alpha, alpha)
        np.testing.assert_array_equal(again.composite(), source)

    def test_whole_keeps_an_existing_back_and_places_a_new_one_behind_the_lower_cover(self):
        ls = layerset.LayerSet(48, 36)
        blank = np.zeros((36, 48, 4), np.uint8)
        ls.add("paper", np.full_like(blank, 255), role="background", z=0)
        for name, x0, x1, z in (("scarf", 26, 42, 1), ("hat_back", 8, 20, 2), ("head", 6, 22, 3), ("hat", 8, 42, 4)):
            rgba = blank.copy()
            y0 = 16 if name == "hat_back" else 5
            y1 = 13 if name == "hat" else 32
            rgba[y0:y1, x0:x1] = (int(z)*35, 70, 50, 255)
            ls.add(name, rgba, z=z, id=ls.next_id())
        ls.tree = {"parts": [{"name": la.name, "id": la.id, "role": "object"} for la in ls.layers]}
        lw.row(ls.tree, "hat_back").update(parent="hat", stratum="back", stratum_of="hat")
        source = ls.composite()
        old = ls.get("hat_back").rgba.copy()
        alpha = ls.get("hat").alpha.copy()
        alpha[16:26, 29:39] = 255
        raw = np.full_like(source[..., :3], 255)
        raw[alpha > 0] = (140, 70, 50)
        # This old saved state has a raster but no cover names. Its mask uniquely matches the scarf.
        saved = {"cover_mask": ls.get("scarf").alpha, "candidates": [{"id": "draft", "joined_rgb": raw}]}
        result, report = lw.run(ls, source, "whole", "hat", emptied=saved, mask=alpha, seam="off", dest=None)
        np.testing.assert_array_equal(result.get("hat_back").rgba, old)
        self.assertLess(result.get("hat_back_2").z, result.get("scarf").z)
        np.testing.assert_array_equal(result.get("hat_back_2").alpha[16:26, 29:39], 255)
        np.testing.assert_array_equal(result.composite(), source)
        self.assertEqual(report["whole"]["covers"]["named"], ["scarf"])

    def test_whole_refuses_uncovered_top_or_unblocked_layer_with_clear_message(self):
        layers, picture = scene(0)
        # Real layer_rounds.whole_thing runs on CPU with zero runner/GPU calls when no cover exists.
        # 1) Topmost layer: nothing lies above post
        with self.assertRaisesRegex(lw.Refused, "Nothing lies above post.*another seed or words cannot help"):
            lw.run(layers, picture, "whole", "post")
        # 2) All solid covers kept in leave_covers
        with self.assertRaisesRegex(lw.Refused, "kept by leave_covers.*Remove a cover from leave_covers"):
            lw.run(layers, picture, "whole", "cart", leave_covers=["post"])
        # 3) A layer sits above cart elsewhere, with no overlap on cart's visible pixels
        far_layers = layerset.LayerSet(W, H)
        far_layers.add("wall", layers.get("wall").rgba.copy(), z=0, role="background")
        far_layers.add("cart", layers.get("cart").rgba.copy(), z=1, role="element")
        sign = np.zeros((H, W, 4), dtype=np.uint8)
        sign[5:25, 130:155] = (20, 60, 90, 255)
        far_layers.add("sign", sign, z=2, role="element")
        far_pic = far_layers.composite()
        with self.assertRaisesRegex(lw.Refused, "No layer above cart covers its visible edge.*another seed or words cannot help"):
            lw.run(far_layers, far_pic, "whole", "cart")

    def test_a_layers_own_correction_at_rest_may_change_with_it_and_no_other(self):
        """Rounds leave `cart_rim_rest`: whatever is done to the cart may write on it, whatever is done to the post may not."""
        import layer_cleanup

        layers, picture = scene(0)
        spot = (np.array([60]), np.array([60]))
        layer_cleanup.rest_patch(layers, layers.get("cart"), spot, picture[spot][:, :3], suffix="rim_rest")
        layers.renumber()
        after = layers.copy()
        more = (np.array([61]), np.array([61]))
        layer_cleanup.rest_patch(after, after.get("cart"), more, picture[more][:, :3], suffix="rim_rest")
        self.assertEqual(after.names(), layers.names())
        lw.check(layers, after, ["cart"], [], picture)
        with self.assertRaisesRegex(lw.Refused, "cart_rim_rest changed"):
            lw.check(layers, after, ["post"], [], picture)

    def test_whole_leaves_the_correction_a_layer_already_carries_right(self):
        """The seen paint kept for the picture at rest is what shows there, the older correction included."""
        import layer_cleanup

        layers, picture = scene(0)
        spot = (np.array([60, 60]), np.array([40, 41]))
        picture[spot] = [30, 200, 90, 255]
        layer_cleanup.rest_patch(layers, layers.get("cart"), spot, picture[spot][:, :3], suffix="rim_rest")
        layers.renumber()
        self.assertTrue(layer_cleanup.rest_error(layers, picture)["ok"])
        seen = np.zeros((H, W), bool)
        seen[spot] = True
        offer = {"accepted": True, "full_rgba": np.full((H, W, 4), 255, np.uint8), "candidate_id": "whole_1", "rest_seen": seen}
        with whole_proposal(lambda *a, **k: offer):
            out, report = lw.run(layers, picture, "whole", "cart")
        self.assertTrue(report["rest"]["ok"])
        np.testing.assert_array_equal(out.composite()[spot], picture[spot])

    def test_whole_turns_made_paint_that_now_shows_into_seen_paint(self):
        """The outline draws back by a pixel; what lay beneath already has the colour of the picture and loses only its mark."""
        for soft in (0, 1, 3):
            with self.subTest(soft=soft):
                layers, _ = scene(soft)
                cart, wall = layers.get("cart"), layers.get("wall")
                rim = (cart.alpha == 255) & (np.arange(W) < 40) & (np.arange(H)[:, None] == 60)
                picture = layers.composite()
                wall.rgba[rim], wall.made = picture[rim], rim.astype(np.uint8)
                wall.ways, wall.completed = [{"way": "continue"}], rim.copy()
                full = np.full((H, W, 4), 255, np.uint8)
                full[rim] = 0
                offer = {"accepted": True, "full_rgba": full, "candidate_id": "whole_1", "outer_rim": rim}
                self.assertFalse(layers.validate())
                with whole_proposal(lambda *a, **k: offer):
                    out, report = lw.run(layers, picture, "whole", "cart")
                self.assertTrue(report["rest"]["ok"])
                self.assertFalse(out.validate())
                self.assertFalse(out.get("wall").made[rim].any())
                np.testing.assert_array_equal(out.get("wall").rgba[rim], picture[rim])

    def test_whole_drops_a_guess_that_the_whole_thing_does_not_reach(self):
        """Colour carried on under a cover goes where the drawn outline ends; seen paint and paint under a cover that stays do not."""
        for soft in (0, 1, 3):
            with self.subTest(soft=soft):
                layers, _ = scene(soft)
                cart, post = layers.get("cart"), layers.get("post")
                guess = (post.alpha > 0) & (cart.alpha == 0)
                cart.rgba[guess] = [185, 84, 23, 255]
                cart.made = np.where(guess, 1, 0).astype(np.uint8)
                cart.ways, cart.completed = [{"way": "continue"}], guess
                picture = layers.composite()
                full = np.zeros((H, W, 4), np.uint8)
                full[disc(70, 60, 45, 30, 0) > 0] = [200, 100, 80, 255]
                offer = {"accepted": True, "full_rgba": full, "candidate_id": "whole_1"}
                with whole_proposal(lambda *a, **k: offer):
                    out, report = lw.run(layers, picture, "whole", "cart")
                self.assertTrue(report["rest"]["ok"])
                got, deep = out.get("cart"), guess & (post.alpha == 255) & (full[..., 3] == 0)
                self.assertGreater(deep.sum(), 200)
                self.assertFalse(got.alpha[deep].any() or got.made[deep].any())
                np.testing.assert_array_equal(got.alpha, full[..., 3])

    def test_whole_keeps_all_rendered_drafts_including_failed_joins_with_numbers(self):
        import json
        from PIL import Image
        import layer_rounds
        from capabilities.layerwork import run as lw_run

        src = np.full((60, 80, 3), 120, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_path = root / "raw_unjoined.png"
            Image.fromarray(np.full((60, 80, 3), 180, dtype=np.uint8)).save(raw_path)
            raw_cands = [
                {"id": "whole_1", "mode": "whole", "seed": 17, "score": 0.912, "image": src,
                 "notes": ["minor_edge"], "composite": {"fits": True, "seam_de": 8.4}},
                {"id": "whole_2", "mode": "whole", "seed": 18, "score": 0.42, "image": src,
                 "notes": ["join_not_fit"], "composite": {"fits": False, "seam_de": 35.6}},
            ]
            failed_joins = [
                {"id": "tight_1", "mode": "tight", "seed": 17, "raw_path": str(raw_path),
                 "notes": ["line_border_broken"], "composite": {"fits": False, "border_de": 37.1}},
            ]
            mat = layer_rounds._materialize_candidates(raw_cands, src, failed_joins=failed_joins)
            self.assertEqual([c["id"] for c in mat], ["whole_1", "whole_2", "tight_1"])
            self.assertIn("s17", layer_rounds._candidate_label(mat[0]))
            self.assertIn("seam dE 8.4", layer_rounds._candidate_label(mat[0]))
            self.assertIn("join_unfit", layer_rounds._candidate_label(mat[1]))
            self.assertIn("raw_draft_unjoined", mat[2]["notes"])

            cover_m = np.zeros((60, 80), dtype=bool)
            cover_m[10:40, 20:50] = True
            state_p, sheet_p = layer_rounds._save_whole_state(root / "whole", cover_m, mat)
            self.assertTrue(Path(sheet_p).is_file())
            doc = json.loads(state_p.read_text(encoding="utf-8"))
            self.assertEqual([c["id"] for c in doc["candidates"]], ["whole_1", "whole_2", "tight_1"])
            self.assertEqual(doc["candidates"][1]["metrics"]["seam_de"], 35.6)
            self.assertEqual(doc["candidates"][2]["metrics"]["border_de"], 37.1)

            # capabilities/layerwork/run.py must copy candidates.png to dest/ even when layer_work.run raises Refused
            layers, pic = scene(0)
            ls_dir = root / "in_ls"
            layers.save(ls_dir)
            pic_p = root / "pic.png"
            Image.fromarray(pic).save(pic_p)
            dest = root / "out_step"
            dest.mkdir()

            def refuse_after_sheet(*a, **kw):
                wdir = Path(kw["dest"]) / "whole"
                wdir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(src).save(wdir / "candidates.png")
                raise lw.Refused("simulated refusal after rendering")

            step = {"kind": "layerwork", "do": "whole", "layer": "cart", "layerset": str(ls_dir / "layerset.json"), "input": str(pic_p)}
            with mock.patch.object(lw, "run", side_effect=refuse_after_sheet):
                with self.assertRaisesRegex(lw.Refused, "simulated refusal"):
                    lw_run.run(step, dest, Path, None)
            self.assertTrue((dest / "candidates.png").is_file())


if __name__ == "__main__":
    unittest.main()
