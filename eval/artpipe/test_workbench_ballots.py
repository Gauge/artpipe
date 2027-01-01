"""What the split settles by itself and how sheets are filled beside old edges."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from workbench import ballots, complete, membrane, parts3d, regrow  # noqa: E402


def picture(cover, sure, pixels=100.):
    """One ballot over as many triangles as `cover` has rows."""
    cover = np.array(cover, np.float32)
    count = len(cover)
    return ballots.Ballot(np.arange(count), np.ones(count, np.float32), np.full(count, pixels, np.float32), cover, np.array(sure, float))


class Votes(unittest.TestCase):
    def test_the_wording_that_names_the_whole_object_loses(self):
        # Triangles 0-4 are the lid, 5-19 the body. The first wording of the lid catches everything.
        lid, body, every = (np.arange(20) < 5) * 1., (np.arange(20) >= 5) * 1., np.ones(20)
        polls = [picture(np.column_stack((every, lid, body)), (.9, .7, .8)) for _ in range(6)]
        picks, steady, _ = ballots.choose(np.ones(20), polls, [0, 0, 1], 2)
        self.assertEqual(picks, [[1], [2]])
        self.assertTrue((steady > ballots.WEAK).all())
        share, _ = ballots.tally(20, polls, picks)
        np.testing.assert_array_equal(share.argmax(1), 1 - lid)

    def test_wordings_are_tried_once_and_the_callers_first(self):
        self.assertEqual(ballots.wordings("oil_tank", ["Round Tank", "round tank"])[:2], ["round tank", "oil tank"])
        self.assertLessEqual(len(ballots.wordings("a", [f"word {n}" for n in range(20)])), ballots.MOST)

    def test_only_a_part_whose_words_failed_gets_what_is_left(self):
        share = np.array([[.9, 0.], [0., 0.]])
        np.testing.assert_allclose(ballots.leftover(share, np.array([.8, .1]))[:, 1], [ballots.LEFT * .1, ballots.LEFT])
        np.testing.assert_array_equal(ballots.leftover(share, np.array([.8, .8])), share)

    def test_a_loose_piece_named_from_end_to_end_in_some_pictures(self):
        whole = SimpleNamespace(shell=np.repeat([0, 1], 5))
        piece, half = np.repeat([0., 1.], 5)[:, None], (np.arange(10) >= 8)[:, None] * 1.
        quiet = [picture(np.zeros((10, 1)), [0.]) for _ in range(6)]
        share = np.zeros((10, 1))
        found = ballots.entire(whole, [picture(piece, [.7])] * 2 + quiet, [[0]], share)
        np.testing.assert_array_equal(found[:, 0], np.repeat([0, ballots.LEFT], 5))
        for polls in ([picture(piece, [.7])] + quiet, [picture(half, [.7])] * 4 + quiet):      # once only, or a part of the piece
            np.testing.assert_array_equal(ballots.entire(whole, polls, [[0]], share), share)

    def test_a_loose_piece_speaks_with_one_voice(self):
        whole = SimpleNamespace(shell=np.repeat([0, 1, 2], 10), area=np.ones(30))
        split = np.r_[np.tile([.7, .5], (4, 1)), np.tile([.1, .5], (6, 1))]             # two names over the same place
        both = np.r_[np.tile([.9, 0.], (5, 1)), np.tile([0., .9], (5, 1))]             # two names, a place for each
        share = np.r_[split, both, np.tile([0., .8], (10, 1))]
        out = ballots.single(whole, share, np.ones(30))
        np.testing.assert_allclose(out[:10], np.tile([.34, .5], (10, 1)))
        np.testing.assert_allclose(out[10:], share[10:])
        skin = SimpleNamespace(shell=np.r_[np.zeros(28, int), 1, 1], area=np.ones(30))  # one skin over everything
        np.testing.assert_array_equal(ballots.single(skin, share, np.ones(30)), share)

    def test_inner_surface_is_one_question(self):
        whole = SimpleNamespace(area=np.ones(4))
        rows = ballots.questions(whole, np.arange(4), np.ones(4, bool), np.zeros(4, int), np.array([[.4, .3], [.4, .3], [.1, 0], [0, .1]]),
                                 np.zeros((4, 3)), ["lid", "body", "rest"], 0, np.array([1., 1, 0, 0]))
        self.assertEqual([(r["patches"], r["choices"]) for r in rows], [([0, 1], ["lid", "body"]), ([2, 3], ["lid"])])


class Sheets(unittest.TestCase):
    def test_an_old_edge_between_two_rim_points_is_not_used_again(self):
        angle = np.arange(6) * np.pi / 3
        rim = np.column_stack((np.cos(angle), np.sin(angle), 0 * angle))
        fan = np.array([(0, k, k + 1) for k in range(1, 5)])
        for old in ([(0, 2)], [(0, 2), (0, 3), (1, 3), (1, 4), (1, 5)]):
            joined = np.zeros((6, 6), bool)
            for a, b in old:
                joined[a, b] = joined[b, a] = True
            points, faces = membrane.part_ways(rim, fan, joined)
            complete.check_sheet(points, faces, [np.arange(6)[::-1]])
            sides = {tuple(sorted(e)) for f in faces.tolist() for e in zip(f, f[1:] + f[:1])}
            self.assertFalse(sides & set(old))


def rings(path):
    """A flat plate with a round hole in the middle. Its edge is folded down 5 mm, and a lid closes the hole down there."""
    turn = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    rows = [(20, -5.), (20, -2.5), *((r, 0.) for r in range(20, 101, 3))]
    points = np.array([(r * np.cos(a), r * np.sin(a), z) for r, z in rows for a in turn] + [(0, 0, -5.)]) / 1000
    at = lambda row, k: row * 60 + k % 60
    plate = [f for row in range(len(rows) - 1) for k in range(60) for f in (
        (at(row, k), at(row + 1, k), at(row + 1, k + 1)), (at(row, k), at(row + 1, k + 1), at(row, k + 1)))]
    lid = [(len(points) - 1, at(0, k), at(0, k + 1)) for k in range(60)]
    scene = trimesh.Scene()
    for name, faces in (("plate", plate), ("lid", lid)):
        look = trimesh.visual.TextureVisuals(uv=np.full((len(points), 2), .5), material=trimesh.visual.material.PBRMaterial(
            baseColorTexture=Image.new("RGB", (8, 8), (120, 90, 60))))
        mesh = trimesh.Trimesh(points[:, [0, 2, 1]] * (1, 1, -1), faces, visual=look, process=False)
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    path.write_bytes(scene.export(file_type="glb"))
    return path


class Edges(unittest.TestCase):
    def test_a_torn_edge_beside_the_cut_goes_and_the_flat_plate_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            whole = parts3d.Whole(rings(Path(folder) / "plate.glb"))
        torn = complete.flaps({"without": ["lid"]}, whole, np.zeros(len(whole), bool))
        self.assertGreater(torn.sum(), 100)
        self.assertTrue((whole.centre[torn][:, 2] < 0).all())

    def test_numbered_fill_requires_a_new_proposal_when_flap_cleanup_changes(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(complete, "picture_of_holes"), patch.object(complete, "views"):
            root = Path(folder)
            source = rings(root / "plate.glb")
            source_hash = parts3d.file_hash(source)
            Image.new("RGB", (8, 8)).save(root / "gap.png")
            order_path = root / "order.json"

            def order(**choices):
                order_path.write_text(json.dumps(dict(model=source.name, without=["lid"], out="out", **choices)))
                return complete.read_order(order_path)

            old = complete.propose(order(flaps="keep"))
            rim = next(hole for hole in old["holes"] if hole["way"] == "smooth")
            number = str(rim["hole"])
            hole_choice = {"holes": {number: "open"}}
            kept = complete.fill(order(flaps="keep", **hole_choice))
            out = root / "out"
            model = out / kept["result"]
            kept_hash = parts3d.file_hash(model)
            kept_count = len(parts3d.Whole(model))

            for choice in (hole_choice, {"pictures": {number: "gap.png"}}):
                with self.assertRaisesRegex(ValueError, "run complete.py propose again"):
                    complete.fill(order(flaps="remove", **choice))
                self.assertEqual(parts3d.file_hash(model), kept_hash)
                self.assertFalse((out / "before_filling.glb").exists())

            legacy = root / "legacy"
            legacy.mkdir()
            old["selection"].pop("flaps")
            (legacy / "holes.json").write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError, "run complete.py propose again"):
                complete.fill({**order(flaps="keep", **hole_choice), "out": str(legacy)})
            with self.assertRaisesRegex(ValueError, "holes.json"):
                complete.propose({**order(), "out": str(legacy)})

            fresh = complete.propose(order())
            updated = next(hole for hole in fresh["holes"] if hole["hole"] == rim["hole"])
            self.assertEqual((rim["middle_mm"][2], updated["middle_mm"][2]), (-5., 0.))
            with self.assertRaisesRegex(ValueError, "complete.glb"):
                complete.fill(order(flaps="remove", **hole_choice))
            revised = root / "revised"
            revised.mkdir()
            (revised / "holes.json").write_bytes((out / "holes.json").read_bytes())
            filled = complete.fill({**order(flaps="remove", **hole_choice), "out": str(revised)})
            self.assertEqual(filled["redone_triangles"], {"plate": 240})
            self.assertEqual(kept_count - len(parts3d.Whole(revised / filled["result"])), 240)
            self.assertEqual(parts3d.file_hash(model), kept_hash)
            self.assertIn({**updated, "way": "open", "why": "as ordered"}, filled["holes"])
            self.assertEqual(parts3d.file_hash(source), source_hash)

    def test_a_band_is_told_from_the_two_skins_of_a_hollow_body(self):
        turn = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        ring = lambda r, z: np.column_stack((r * np.cos(turn), r * np.sin(turn), np.full(40, z)))
        quad = lambda a, b: [f for k in range(40) for f in ((a + k, b + k, b + (k + 1) % 40), (a + k, b + (k + 1) % 40, a + (k + 1) % 40))]
        hole = lambda first, points: SimpleNamespace(loop=np.arange(first, first + 40), rim=points[first:first + 40])
        for inner, expected in (([(46, 0.), (43, 0.)], True), ([(53, -3.), (56, -3.)], False)):
            points = np.vstack([ring(r, z) for r, z in [(50, 0.), (53, 0.), *inner]])
            faces = np.array(quad(0, 40) + quad(80, 120))
            self.assertEqual(complete.face_each_other(SimpleNamespace(points=points), faces, hole(0, points), hole(80, points)), expected)


class Hollow(unittest.TestCase):
    def test_a_frame_sees_the_outside_and_an_inner_skin_does_not(self):
        box = trimesh.creation.box((1, 1, 1)).subdivide()
        inside = box.triangles[:, ::-1]
        lid = box.triangles_center[:, 2] > .49
        self.assertLess(membrane.openness(inside[~lid], np.concatenate((inside, box.triangles))), .05)
        floor = np.abs(box.triangles_center[:, 2]) > .49
        sides = inside[~floor]                          # a frame open above and below
        self.assertGreater(membrane.openness(box.triangles[~floor], sides), .6)


class Pattern(unittest.TestCase):
    def setUp(self):
        self.known, self.wanted = np.ones((120, 160), bool), np.zeros((120, 160), bool)
        self.wanted[:, 110:] = True
        self.known &= ~self.wanted
        self.grain = np.random.default_rng(1).normal(0, .01, (120, 160, 1))

    def fill(self, picture):
        return regrow.grow(np.where(self.known[..., None], picture, 0), self.known, self.wanted, seed=2)[0][self.wanted]

    def test_wide_patches_go_on_into_the_gap(self):
        x, y = np.meshgrid(np.arange(160), np.arange(120))
        rust = ((x // 15 + y // 15) % 2 == 0)[..., None]
        made = self.fill(np.where(rust, .2, .8) + np.repeat(self.grain, 5, 2))
        self.assertGreater(made[:, 0].std(), .15)               # the patches differ by .6, an even tone would give about 0
        self.assertLess(((made[:, 0] > .35) & (made[:, 0] < .65)).mean(), .35)

    def test_a_single_mark_is_not_repeated(self):
        picture = np.full((120, 160, 5), .7) + self.grain
        picture[50:56, 60:66] = .1
        self.assertGreater(self.fill(picture)[:, 0].min(), .55)


if __name__ == "__main__":
    unittest.main()
