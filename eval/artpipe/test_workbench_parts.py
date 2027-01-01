"""Splitting a one-skin model into named parts and filling what the cut leaves open, on a turned body with a known knob."""
from contextlib import redirect_stdout
from io import StringIO
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from workbench import complete, membrane, parts3d, separate  # noqa: E402
from workbench.settle import settle  # noqa: E402
from workbench.triangle_tree import numba_lib  # noqa: E402
from workbench.verify_edit import check  # noqa: E402

NECK = 60.                       # height in mm where the knob starts
RED, BLUE = (190, 60, 50), (50, 80, 190)


class ProtectedSurfaceCrossings(unittest.TestCase):
    wall = [[0, -4, -4], [0, 4, -4], [0, 0, 4]]
    donor = [[-2, -2, 0], [2, -2, 0], [0, 2, 0]]
    seam = [wall[1], wall[0], [2, 0, -4]]

    def verify(self, old, new, *, wall_shift=0, tolerance=0):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        region = {"id": "patch", "part": "fill", "allow": ["shape", "colour"]}
        for side, patch in (("before", old), ("after", new)):
            scene = trimesh.Scene()
            wall = (np.array(self.wall) + [wall_shift if side == "after" else 0, 0, 0]).tolist()
            for name, triangles in (("wall", [wall]), ("fill", patch)):
                if triangles:
                    points = np.asarray(triangles).reshape(-1, 3) / 1000
                    mesh = trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3), process=False)
                    scene.add_geometry(mesh, node_name=name)
            (folder / (side + ".glb")).write_bytes(scene.export(file_type="glb"))
            if patch:
                field = "before_triangles" if side == "before" else "triangles"
                region[field] = [{"node": "fill", "first": 0, "count": len(patch)}]
        order = folder / "order.json"
        order.write_text(json.dumps({
            "version": 1, "before": "before.glb", "after": "after.glb",
            "parts": [{"id": "wall", "before": ["wall"], "after": ["wall"]},
                      {"id": "fill", "before": ["fill"] if old else [], "after": ["fill"]}],
            "regions": [region], "position_tolerance_mm": tolerance,
        }))
        return check(order)

    def test_added_donor_crosses_preserved_wall(self):
        report = self.verify([], [self.donor])
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["max_aligned_corner_mm"], 0)
        self.assertEqual(report["checks"]["shape"]["matched_protected_triangles"], 1)
        self.assertEqual(report["checks"]["shape"]["surface_crossing_pairs"], 1)
        self.assertEqual(report["checks"]["colour"]["status"], "pass")
        self.assertEqual(report["regions"][0]["crossing_triangles"], 0)
        issue, = report["issues"]
        self.assertIn("crosses a protected surface", issue["why"])
        self.assertEqual(issue["location"]["node"], "fill")
        self.assertEqual(issue["protected_location"]["node"], "wall")

    def test_shared_edge_and_bounded_edits_pass(self):
        inside = (np.array(self.donor) + [3, 0, 0]).tolist()
        for triangle in (self.seam, inside):
            with self.subTest(triangle=triangle):
                self.assertEqual(self.verify([], [triangle])["status"], "pass")

    def test_unchanged_crossing_within_an_edit_region_passes(self):
        self.assertEqual(self.verify([self.donor], [self.donor, self.seam])["status"], "pass")

    def test_crossings_use_aligned_wall_after_coordinates(self):
        close = [[.01, -2, 0], [.03, -2, 0], [.02, 2, 0]]
        for old in ([], [close]):
            with self.subTest(preexisting_triangle=bool(old)):
                report = self.verify(old, [close], wall_shift=.02, tolerance=.05)
                self.assertEqual(report["status"], "fail")
                self.assertAlmostEqual(report["max_aligned_corner_mm"], .02)
                self.assertEqual(report["checks"]["shape"]["matched_protected_triangles"], 1)
                self.assertEqual(report["checks"]["shape"]["surface_crossing_pairs"], 1)
                issue, = report["issues"]
                self.assertAlmostEqual(issue["protected_location"]["at_mm"][0], .02)

    def test_existing_crossing_survives_alignment_without_a_new_failure(self):
        report = self.verify([self.donor], [self.donor], wall_shift=.02, tolerance=.05)
        self.assertAlmostEqual(report["max_aligned_corner_mm"], .02)
        self.assertEqual(report["status"], "pass")


def turned(path, open_top=False):
    """A body 60 mm high with a round knob on its narrow neck, all one skin. The body is red, the knob blue."""
    body = [(0, 0), (20, 0), (40, 0), *((40 - .2 * t, t) for t in range(5, 46, 5)), (26, 52), (18, 57), (10, NECK)]
    knob = [(10 + 7 * np.sin(a), NECK + 9 - 9 * np.cos(a)) for a in np.linspace(.35, 2.4, 8)] + [(6, 78), (0, 78)]
    line = np.array(body if open_top else body + knob, float)
    fine = [line[0]]
    for a, b in zip(line, line[1:]):
        steps = max(1, int(np.linalg.norm(b - a) // 3))
        fine += [a + (b - a) * k / steps for k in range(1, steps + 1)]
    mesh = trimesh.creation.revolve(np.array(fine) / 1000, sections=48)
    points = mesh.vertices
    image = np.zeros((512, 512, 3), np.uint8)
    split = round(512 * (1 - (NECK + 1) / 82))
    image[:split], image[split:] = BLUE, RED
    image[split:, ::32] = (170, 50, 40)
    uv = np.column_stack((np.arctan2(points[:, 1], points[:, 0]) / (2 * np.pi) + .5, (points[:, 2] * 1000 + 1) / 82))
    look = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(image), roughnessFactor=.6, metallicFactor=0.))
    mesh = trimesh.Trimesh(points[:, [0, 2, 1]] * (1, 1, -1), mesh.faces, visual=look, process=False)
    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="thing", geom_name="thing")
    path.write_bytes(scene.export(file_type="glb"))
    return path


def by_colour(batch, **_):
    """Stands in for the segmenter: blue is the knob, red is the body."""
    answer = []
    for entry in batch:
        rgb = np.asarray(Image.open(entry["image"]).convert("RGB"), float)
        rows = []
        for name in entry["parts"]:
            mask = rgb[..., 2] > 1.5 * rgb[..., 0] if name.startswith("knob") else rgb[..., 0] > 1.5 * rgb[..., 2]
            Image.fromarray((mask * 255).astype(np.uint8)).save(Path(entry["out"]) / f"{name}.png")
            rows.append({"name": name, "found": bool(mask.any()), "mask": f"{name}.png", "confidence": .9})
        answer.append({"parts": rows})
    return answer


@unittest.skipUnless(numba_lib.is_dir(), "needs the compiled loops of the altvisual package")
class Parts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        turned(cls.folder / "thing.glb")
        cls.order = {"model": "thing.glb", "parts": ["body", "knob"], "out": "split"}
        cls.proposal = separate.propose(cls.read(cls.order, separate), segmenter=by_colour)
        cls.cut = separate.cut_parts(cls.read(cls.order, separate))
        cls.parts = cls.folder / "split/parts.glb"

    @classmethod
    def read(cls, order, tool):
        (cls.folder / "order.json").write_text(json.dumps(order))
        return tool.read_order(cls.folder / "order.json")

    def fill(self, **order):
        name = self.id().rsplit(".", 1)[1]
        answer = complete.fill(self.read({"model": "split/parts.glb", "out": name, **order}, complete))
        return answer, parts3d.Whole(self.folder / name / "complete.glb"), json.loads((self.folder / name / "verify.json").read_text())

    def test_border_lies_in_the_neck_and_nothing_changes(self):
        self.assertEqual(self.proposal["not_found"], [])
        self.assertTrue(self.cut["every_triangle_unchanged"])
        self.assertEqual(self.cut["put_back_together"]["largest_step_of_255"], 0)
        after = parts3d.Whole(self.parts)
        for node, name in after.names.items():
            high = after.centre[after.node == node][:, 2]
            wrong = high < NECK - 3 if name == "knob" else high > NECK + 3
            self.assertFalse(wrong.any(), name)

    def test_explicit_cut_that_misses_is_reported(self):
        with self.assertRaisesRegex(ValueError, "contains no whole triangles"):
            self.fill(parts=["body"], cut_out=[{"part": "body", "box_mm": [[900, 900, 900], [910, 910, 910]]}])

    def test_source_rows_lead_back_to_the_model(self):
        whole, after = parts3d.Whole(self.folder / "thing.glb"), parts3d.Whole(self.parts)
        rows = np.load(self.folder / "split/source_triangles.npz")
        for node, name in after.names.items():
            np.testing.assert_allclose(after.tri[after.node == node], whole.tri[rows[name]], atol=1e-4)

    def test_correction_moves_a_patch_to_a_new_part(self):
        knob = next(r["patch"] for r in self.proposal["patches"] if r["part"] == "knob")
        label, names, patch, _ = separate.decided(
            self.read({**self.order, "changes": [{"patch": knob, "part": "stopper"}]}, separate), self.folder / "split",
            parts3d.Whole(self.folder / "thing.glb"))
        self.assertEqual({names[k] for k in np.unique(label[patch == knob])}, {"stopper"})

    def test_a_name_without_surface_is_said_first(self):
        def blind(batch, **how):
            answer = by_colour(batch, **how)
            for row in (row for entry in answer for row in entry["parts"]):
                row["found"] &= not row["name"].startswith("spout")
            return answer
        said = separate.propose(self.read({**self.order, "parts": ["body", "knob", "spout"], "out": "lost", "closer": 0}, separate),
                                segmenter=blind)
        self.assertEqual(said["not_found"], ["spout"])
        self.assertTrue(said["next"].startswith("Not enough views supported spout."))

    def test_wrong_orders_are_refused_in_plain_words(self):
        for tool, order, words in (
                (separate, {}, "needs"), (separate, {**self.order, "part": 1}, "unknown fields"),
                (separate, {**self.order, "parts": ["a", "A"]}, "used twice"),
                (complete, {"model": "x.glb", "holes": {"1": "glue"}}, "one of these ways"),
                (complete, {"model": "x.glb", "holes": {"1": {"way": "copy"}}}, "mirror"),
                (complete, {"model": "x.glb", "widen_mm": 2}, "without")):
            with self.subTest(words=words), self.assertRaisesRegex(ValueError, words):
                self.read(order, tool)
        with self.assertRaisesRegex(ValueError, "no proposal"):
            separate.cut_parts(self.read({**self.order, "out": "nowhere"}, separate))
        with self.assertRaisesRegex(ValueError, "has \\['body'"):
            complete.fill(self.read({"model": "split/parts.glb", "without": ["lid"]}, complete))

    def test_removed_part_leaves_a_closed_body_with_old_triangles_untouched(self):
        answer, after, verify = self.fill(without=["knob"], flaps="keep")
        self.assertEqual(answer["open_edges"], {"body": 0})
        self.assertEqual(answer["status"], "not checked")
        self.assertEqual(answer["crossings"]["pairs"], 0)
        before = parts3d.Whole(self.parts)
        body = before.node == next(n for n, name in before.names.items() if name == "body")
        np.testing.assert_array_equal(before.tri[body], after.tri[:body.sum()])
        region = next(r for r in verify["regions"] if r["id"].startswith("hole_"))
        self.assertEqual((region["shape"], region["colour"]), ("generated", "generated"))
        self.assertEqual(region["triangles"][0]["first"], body.sum())
        self.assertEqual(region["triangles"][0]["first"] + region["triangles"][0]["count"], len(after))
        checked = check(Path(after.path).with_name("verify.json"))
        self.assertEqual(checked["status"], "pass", checked["issues"])
        self.assertEqual(checked["checks"]["shape"]["surface_crossing_pairs"], 0)
        new = after.tri[body.sum():]
        self.assertLess(np.abs(new[..., 2] - NECK).max(), 9)
        _, _, _, batch = after.batches[-1]
        material = after.scene.doc["materials"][batch.material]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        tone = np.asarray(after.scene.texture(material).convert("RGB"), float).mean((0, 1))
        self.assertGreater(tone[0], 2 * tone[2])              # the body's red, not the knob's blue

    def test_fill_keeps_draft_when_verifier_cannot_run(self):
        self.read({"model": "split/parts.glb", "out": "unchecked", "without": ["knob"], "flaps": "keep"}, complete)
        with patch.object(complete.verify_edit, "check", side_effect=ValueError("unsupported verifier input")):
            with redirect_stdout(StringIO()) as stdout:
                code = complete.main(["fill", str(self.folder / "order.json")])
        report = json.loads(stdout.getvalue())
        self.assertEqual(code, 1)
        self.assertFalse(report["ok"])
        self.assertEqual(report["status"], "not checked")
        self.assertIn("unsupported verifier input", report["crossings"]["why"])
        self.assertIn("verify3d again", report["crossings"]["next"])
        out = self.folder / "unchecked"
        self.assertEqual(json.loads((out / "complete.json").read_text()), report)
        for name in ("complete.glb", "complete.png", "verify.json"):
            self.assertTrue((out / name).is_file())

    def test_an_opening_of_the_model_stays_open_until_asked(self):
        turned(self.folder / "cup.glb", open_top=True)
        kept = complete.fill(self.read({"model": "cup.glb", "out": "cup_kept"}, complete))
        self.assertEqual([h["way"] for h in kept["holes"]], ["open"])
        self.assertEqual(kept["open_edges"]["thing"], 48)
        shut = complete.fill(self.read({"model": "cup.glb", "out": "cup_shut", "holes": {"1": "flat"}}, complete))
        self.assertEqual(shut["open_edges"]["thing"], 0)

    def test_cut_out_place_copied_from_the_turned_part_lies_on_the_old_surface(self):
        order = {"parts": ["body"], "cut_out": [{"part": "body", "box_mm": [[15, -15, 8], [60, 15, 38]]}]}
        answer, after, verify = self.fill(**order, holes={"1": {"way": "copy", "turn": 180}})
        self.assertEqual(answer["holes"][0]["way"], "copy")
        self.assertGreater(answer["redone_triangles"]["body"], 20)
        run = next(r for r in verify["regions"] if r["id"] == "hole_1")["triangles"][0]
        body = np.flatnonzero(after.node == next(n for n, name in after.names.items() if name == "body"))
        new = after.tri[body[run["first"]:run["first"] + run["count"]]].reshape(-1, 3)
        self.assertLess(np.abs(np.hypot(new[:, 0], new[:, 1]) - (40 - .2 * new[:, 2])).max(), .5)
        self.assertTrue(any(r["id"] == "redone_body" for r in verify["regions"]))

    def test_widened_gap_takes_a_strip_of_the_staying_part(self):
        answer, after, verify = self.fill(without=["knob"], widen_mm=6)
        self.assertGreater(answer["redone_triangles"]["body"], 40)
        self.assertEqual(answer["open_edges"], {"body": 0})
        counted = sum(run["count"] for r in verify["regions"] if r["id"] == "redone_body" for run in r["before_triangles"])
        self.assertEqual(counted, answer["redone_triangles"]["body"])

    def test_given_picture_colours_only_the_gap(self):
        Image.new("RGB", (64, 64), (40, 200, 40)).save(self.folder / "drawn.png")
        answer, after, _ = self.fill(without=["knob"], pictures={"1": "drawn.png"})
        self.assertIn("drawn picture drawn.png", answer["holes"][0]["notes"])
        names = [m.get("name", "") for m in after.scene.doc["materials"]]
        self.assertEqual(sum(n.endswith("generated") for n in names), 1)


@unittest.skipUnless(numba_lib.is_dir(), "needs the compiled loops of the altvisual package")
class Hidden(unittest.TestCase):
    """A board stuck through a block: its middle was hidden."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def order(self, tool, **order):
        (self.folder / "order.json").write_text(json.dumps(order))
        return tool.read_order(self.folder / "order.json")

    def save(self, name, **boxes):
        """Boxes as (size, colour, triangles to leave out below and above a height) in millimetres, Z up."""
        scene = trimesh.Scene()
        for part, (size, colour, gap) in boxes.items():
            mesh = trimesh.creation.box(extents=size)
            for _ in range(4):
                mesh = mesh.subdivide()
            high = np.abs(mesh.triangles_center[:, 2])
            mesh.update_faces(high >= gap)
            points = mesh.vertices / 1000
            image = Image.new("RGB", (64, 64), colour)
            look = trimesh.visual.TextureVisuals(uv=points[:, [0, 2]] * 5 + .5, material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=image, roughnessFactor=.5, metallicFactor=0.))
            scene.add_geometry(trimesh.Trimesh(points[:, [0, 2, 1]] * (1, 1, -1), mesh.faces, visual=look, process=False),
                               node_name=part, geom_name=part)
        (self.folder / name).write_bytes(scene.export(file_type="glb"))

    def test_cut_then_repaint_never_replaces_the_source_or_an_existing_model(self):
        self.save("source.glb", board=((10, 10, 100), (200, 60, 50), 0), block=((40, 40, 40), (60, 80, 200), 0))
        original = (self.folder / "source.glb").read_bytes()
        cut = [{"part": "block", "triangles": [{"first": 0, "count": 1}]}]
        for name in ("source", "occupied", "fresh"):
            with self.subTest(name=name):
                out = self.folder / name
                out.mkdir()
                destination = out / "repainted.glb"
                model = f"{name}/repainted.glb" if name == "source" else "source.glb"
                order = self.order(complete, model=model, out=name, without=["block"], flaps="keep",
                                   colour="plain", repaint="uncovered", cut_out=cut)
                if name == "fresh":
                    self.assertGreater(complete.fill(order)["repainted_triangles"]["board"], 0)
                    self.assertTrue(destination.is_file())
                else:
                    before = original if name == "source" else b"unrelated"
                    destination.write_bytes(before)
                    with self.subTest("refusal"), self.assertRaisesRegex(ValueError, "repainted.glb"):
                        complete.fill(order)
                    self.assertEqual(destination.read_bytes(), before)
                    self.assertEqual(list(out.iterdir()), [destination])
                self.assertEqual((self.folder / "source.glb").read_bytes(), original)

    def test_covered_surface_gets_new_colours_and_keeps_its_shape(self):
        self.save("model.glb", board=((10, 10, 100), (200, 60, 50), 0), block=((40, 40, 40), (60, 80, 200), 0))
        answer = complete.fill(self.order(complete, model="model.glb", without=["block"], repaint="uncovered", out="bare"))
        self.assertEqual(answer["open_edges"], {"board": 0})
        before, after = (parts3d.Whole(self.folder / f) for f in ("model.glb", "bare/complete.glb"))
        board = before.tri[before.node == next(n for n, name in before.names.items() if name == "board")]
        rows = lambda tri: np.array(sorted(np.round(tri, 3).reshape(len(tri), -1).tolist()))
        np.testing.assert_allclose(rows(board), rows(after.tri), atol=2e-3)
        regions = json.loads((self.folder / "bare/verify.json").read_text())["regions"]
        region = next(r for r in regions if r["id"] == "repainted_board")
        self.assertEqual(region["allow"], ["colour"])
        new = after.tri[region["triangles"][0]["first"]:]
        self.assertEqual(len(new), answer["repainted_triangles"]["board"])
        self.assertLess(np.abs(new[..., 2]).max(), 30)        # only where the block was, give or take one triangle

    def test_generated_piece_shows_only_where_the_part_was_missing(self):
        self.save("model.glb", board=((10, 10, 100), (200, 60, 50), 19), block=((40, 40, 40), (60, 80, 200), 0))
        self.save("whole_board.glb", board=((10, 10, 100), (90, 90, 90), 0))
        proposal = complete.propose(self.order(complete, model="model.glb", without=["block"], out="p"))
        number = str(proposal["holes"][0]["hole"])
        with self.assertRaisesRegex(ValueError, "no hole 99"):
            complete.propose(self.order(complete, model="model.glb", without=["block"], out="p", holes={"99": "flat"}))
        answer = complete.fill(self.order(complete, model="model.glb", without=["block"], out="bare",
                                          holes={number: {"way": "piece", "file": "whole_board.glb"}}))
        self.assertTrue(any("fits what is left of the part to 0.0 mm" in n for n in answer["holes"][0]["notes"]))
        after = parts3d.Whole(self.folder / "bare/complete.glb")
        middle = after.tri[np.abs(after.centre[:, 2]) < 15].reshape(-1, 3)
        self.assertGreater(len(middle), 100)
        self.assertAlmostEqual(np.abs(middle[:, :2]).max(), 5, places=2)


class Seams(unittest.TestCase):
    def test_a_band_between_two_near_loops_closes_without_crossing_the_middle(self):
        turn = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        ring = lambda r, z: np.column_stack((r * np.cos(turn), r * np.sin(turn), np.full(60, z)))
        one, two = ring(100, 0.), ring(94, 3.)[::-1]
        points, faces = membrane.ribbon(one, two, 10, np.zeros((120, 120), bool))
        self.assertTrue(membrane.proper(faces, [np.arange(60), np.arange(60, 120)], len(points)))
        self.assertGreater(np.linalg.norm(points[:, :2], axis=1).min(), 90)

    def test_a_bent_seam_closes_across_its_short_way(self):
        turn = np.linspace(0, 1.5 * np.pi, 60)
        arc = lambda r: np.column_stack((r * np.cos(turn), r * np.sin(turn), 0 * turn))
        rim = np.vstack((arc(100), arc(94)[::-1]))
        points, faces = membrane.strip(rim, 10, np.zeros((120, 120), bool))
        self.assertTrue(membrane.proper(faces, [np.arange(120)], len(points)))
        corner = points[faces]
        area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), axis=1).sum() / 2
        self.assertLess(area, 1.02 * .75 * np.pi * (100 ** 2 - 94 ** 2))

    def test_unseen_surface_takes_the_votes_of_near_surface_of_its_colour(self):
        whole = type("Whole", (), {"centre": np.array([[0., 0, 0], [10, 0, 0], [4, 0, 0]]), "size": 100.})
        share, seen = separate.lend(whole, np.array([[1., 0], [0, 1], [0, 0]]), np.array([1., 1, 0]),
                                    np.array([[1., 1, 1], [0, 0, 0], [0, 0, 0]]))
        self.assertEqual(share[2].tolist(), [0, 1])
        self.assertAlmostEqual(seen[2], separate.LENT)


class Settle(unittest.TestCase):
    def test_labels_are_the_cheapest_there_are(self):
        rng = np.random.default_rng(4)
        pairs = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (1, 4)])
        for _ in range(10):
            cost, weight = rng.random((5, 2)), rng.random(len(pairs)) * .6
            price = lambda label: cost[np.arange(5), label].sum() + weight[label[pairs[:, 0]] != label[pairs[:, 1]]].sum()
            best = min(price(np.array(row)) for row in itertools.product(range(2), repeat=5))
            self.assertAlmostEqual(price(np.asarray(settle(cost, pairs, weight))), best, places=5)


if __name__ == "__main__":
    unittest.main()
