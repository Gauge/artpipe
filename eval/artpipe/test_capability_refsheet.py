"""Offline coverage for the reference sheet job."""

import json
import math
import cv2
import numpy as np
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.refsheet import beside, even_camera, even_light, front_list, light, measure, plan, run, things, turn, wardrobe  # noqa: E402


def pose(profile=False):
    im = Image.new("RGBA", (416, 608))
    d = ImageDraw.Draw(im)
    d.rectangle((100, 32, 209 if profile else 315, 400), fill="green")
    d.rectangle((132, 400, 163, 578), fill="black")
    if not profile:
        d.rectangle((253, 400, 284, 578), fill="black")
    return im


class Sheet(unittest.TestCase):
    def test_outer_sheet_preflight_declares_its_draw_and_cutout_dependencies(self):
        import main
        import model_profiles
        import registry
        import steer

        locks = main.locks()
        for edit, matte in (("klein", "feynobg"), ("qwenedit", "birefnet")):
            step = {"id": "sheet", "kind": "refsheet", "character": "$character", "work": "output/sheet-work",
                    "edit_engine": edit, "cutout_engine": matte}
            drawing = {"id": "view", "kind": "edit", "engine": edit}
            cutout = registry.normalize({"id": "cut", "kind": "cutout", "engine": matte})
            child = steer.dependencies([drawing, cutout], locks)
            outer = steer.dependencies([step], locks)
            with self.subTest(edit=edit, matte=matte):
                files = {row["path"] for row in child["files"]}
                self.assertTrue(files)
                self.assertEqual({row["path"] for row in outer["files"]}, files)
                self.assertTrue(child["nodes"] <= outer["nodes"])
                self.assertIn(f"comfy/{model_profiles.model_id(drawing)}", steer.resources([step]))

    def test_what_a_piece_clothes_says_whether_a_plural_name_stays(self):
        one = lambda name, wear, strap=False: front_list.single(dict(name=name, wear=wear, strap=strap))
        self.assertEqual([one("green trousers", "legs"), one("wide culottes", "legs"), one("round glasses", "face"), one("dark overalls", "trunk")],
                         ["green trousers", "wide culottes", "round glasses", "dark overalls"])
        self.assertEqual([one("thigh straps", "legs", True), one("tall boots", "feet"), one("brass rings", "none"), one("green dress", "none")],
                         ["thigh strap", "tall boot", "brass ring", "green dress"])

    def setUp(self):
        self.points = turn.points
        off = patch.object(turn, "points", return_value={})     # the pose model is not part of these tests
        off.start()
        self.addCleanup(off.stop)

    @staticmethod
    def stand(left, right, nose=0, ears=60):
        """Points of a figure 1000 px tall. left, right: how far the toes lie to the right of the heel, nose: to the right of the shoulders."""
        out = {"nose": (400 + nose, 100, 0.9), "l_ear": (400 + ears, 100, 0.9), "r_ear": (400 - ears, 100, 0.9), "l_shoulder": (500, 200, 0.9), "r_shoulder": (300, 200, 0.9)}
        for side, x, long_ in (("l", 450, left), ("r", 350, right)):
            out |= {f"{side}_heel": (x, 950, 0.8), f"{side}_big_toe": (x + long_ - 5, 980, 0.8), f"{side}_small_toe": (x + long_ + 5, 970, 0.8)}
        return out

    def test_feet_that_stay_in_front_are_seen(self):
        front, sides = self.stand(59, -57), [self.stand(-119, -100, -85, 5), self.stand(110, 129, 85, 5)]
        # as measured on finished sheets: (angle, left foot, right foot, right or wrong)
        for angle, left, right, good in ((45, -82, -103, True), (45, 89, -109, False), (135, -92, -14, True), (135, -76, 33, False), (225, 42, 103, True), (225, -55, 72, False), (315, 96, 84, True), (315, 92, -73, False)):
            with self.subTest(angle=angle, left=left):
                q = turn.turned(angle, self.stand(left, right), sides, front)[turn.FEET]
                self.assertEqual(q["value"] <= q["limit"], good)
        self.assertEqual(turn.turned(90, sides[0], sides, front), {})
        hidden = {n: q for n, q in self.stand(-82, -103).items() if "heel" not in n}
        self.assertNotIn(turn.FEET, turn.turned(45, hidden, sides, front))          # a robe down to the ground
        self.assertNotIn(turn.FEET, turn.turned(45, self.stand(-82, -103), [{}, {}], front))
        for nose, ears, good in ((-60, 57, True), (60, 57, False), (-90, -28, False)):      # a head turned the right way, the wrong way, and away
            q = turn.turned(45, self.stand(-82, -103, nose, ears), sides, front)[turn.HEAD]
            self.assertEqual(q["value"] <= q["limit"], good, q)

    def test_one_buckle_belongs_to_one_strap(self):
        # straps crossed on the chest whose mask runs on into the belt below them, and a belt with its hanging end
        things_ = [dict(box=[298, 345, 532, 882]), dict(box=[297, 605, 533, 882]), dict(box=[120, 700, 210, 730]), dict(box=[120, 760, 210, 790])]
        seen = [([390, 620, 450, 670], 0), ([388, 618, 452, 668], 1), ([150, 700, 170, 730], 2), ([150, 760, 170, 790], 3)]
        self.assertEqual(front_list.owners(seen, things_), {1: 1, 2: 1, 3: 1})
        self.assertEqual(front_list.owners([], things_), {})

    def test_a_panel_in_front_hides_nothing_from_behind(self):
        dress = dict(name="green dress", where="torso", side="middle", box=[200, 300, 620, 900], wear="trunk", strap=False)
        apron = dict(name="beige apron", where="front of torso", side="middle", box=[275, 350, 550, 860], wear="trunk", strap=False, front_only=True)
        coat = dict(apron, name="red coat", box=[190, 290, 630, 910], front_only=False)
        self.assertFalse(front_list.covers(apron, dress))
        self.assertFalse(front_list.covers(dict(apron, front_only=False), dress))      # what is larger cannot be hidden
        self.assertTrue(front_list.covers(coat, dress))
        things_ = [dict(dress, beneath=[1], under=None, marks=None), dict(apron, beneath=[], under=None, marks=None)]
        found = front_list.places_from(things_, measure.register(pose(), 0)[0])
        self.assertTrue(found["beige apron"]["front_only"])
        back, front = beside.worn(things_, found, 180), beside.worn(things_, found, 45)
        self.assertIn("of the beige apron only its thin strings, tied behind, for it covers the front alone", back)
        self.assertNotIn("Layers", back)
        self.assertIn("beige apron over the green dress", front)

    def test_fringe_scales_at_256_1024_and_4096(self):
        for side in (256, 1024, 4096):
            # Narrow vertical strip of height `side` with a dark figure and a 0.6%-wide grey rim on its edge.
            w = max(64, side // 16)
            arr = np.full((side, w, 4), (190, 190, 190, 0), dtype=np.uint8)
            rim = max(1, round(0.006 * side))
            y0, y1 = side // 8, 7 * side // 8
            x0, x1 = w // 4, 3 * w // 4
            arr[y0:y1, x0:x1] = (190, 190, 190, 255)
            arr[y0 + rim:y1 - rim, x0 + rim:x1 - rim] = (40, 40, 50, 255)
            share, _ = measure.fringe(Image.fromarray(arr, "RGBA"))
            self.assertGreater(share, 0.2, f"side={side}: share={share}")

    def test_vlm_and_ecc_failures_record_not_checked_status(self):
        import vlm_client
        with things.check_errors() as faults:
            im = pose()
            with patch.object(vlm_client, "configured", return_value=True), \
                 patch.object(vlm_client, "use_role"), \
                 patch.object(vlm_client, "ask_json", side_effect=TimeoutError("vlm timed out")), \
                 patch.object(vlm_client, "ask_result", side_effect=TimeoutError("vlm timed out")):
                status = {}
                things.extra({"looks": "bag", "side": "left", "over": None}, "bag", 180, im, im.convert("RGB"), status=status)
                self.assertEqual(status["status"], "not checked")
                self.assertIn("timed out", status["error"])
                self.assertIsNone(beside.ask("q", [im]))
                self.assertIsNone(light.dark_eyes(im.convert("RGB"), im))
                self.assertEqual(light.spots(im.convert("RGB"), im), {})
                self.assertEqual(front_list.quick("q", im.convert("RGB")), {})
            ecc_status = {}
            with patch.object(cv2, "findTransformECC", side_effect=cv2.error("no convergence")):
                even_light.onto(im, im.convert("RGB"), np.asarray(im)[..., 3] > 127, status=ecc_status)
            self.assertEqual(ecc_status["status"], "not checked")
            self.assertIn("even_light.onto_ecc", ecc_status["check"])
        self.assertEqual({r["check"].split(".")[0] for r in faults},
                         {"things", "beside", "light", "front_list", "even_light"})
        from concurrent.futures import ThreadPoolExecutor

        with things.check_errors() as next_sheet, ThreadPoolExecutor(2) as pool:
            list(things.check_tasks(pool, lambda label: things._record_error(label, "failed"), ["left", "right"]))
        self.assertEqual({r["check"] for r in next_sheet}, {"left", "right"})
        self.assertEqual(things.current_errors(), [])

    def test_a_panel_on_the_back_is_measured(self):
        apron = dict(name="beige apron", box=[140, 100, 240, 300], front_only=True)

        def figure(panel, ties=False, body=(120, 190, 160)):
            image = Image.new("RGBA", (400, 400))
            pen = ImageDraw.Draw(image)
            pen.rectangle((100, 50, 300, 350), fill=(*body, 255))
            if panel:
                pen.rectangle(panel, fill=(235, 225, 205, 255))
            if ties:
                pen.rectangle((100, 150, 300, 162), fill=(235, 225, 205, 255))
            return image
        front = figure((140, 100, 240, 300))
        for back, bad in ((figure((160, 100, 260, 300)), True), (figure(None, True), False), (figure(None), False)):
            self.assertEqual(front_list.panels(front, back, [apron]), ["beige apron"] if bad else [])
        same = figure((140, 100, 240, 300), body=(233, 224, 204))
        self.assertEqual(front_list.panels(same, same, [apron]), [])         # both of one colour: nothing can be told
        self.assertEqual(front_list.panels(front, figure((160, 100, 260, 300)), [dict(apron, front_only=False)]), [])

    def test_stripes_keep_both_colours(self):
        image, mask = np.full((120, 60, 3), 200, "uint8"), np.zeros((120, 60), bool)
        mask[10:110, 10:50] = True

        def striped(one, two, high):
            image[:] = one
            for y in range(0, 120, 20):
                image[y:y + high] = two
            return front_list.tones(Image.fromarray(image), mask)[0]
        self.assertEqual(striped((235, 220, 190), (170, 45, 45), 8), "beige and red")
        self.assertEqual(striped((240, 240, 240), (15, 15, 15), 8), "white and black")
        self.assertEqual(striped((40, 60, 120), (12, 12, 14), 8).split()[-1], "blue")            # its folds
        self.assertEqual(striped((235, 220, 190), (170, 45, 45), 3), "beige")                     # a trimming
        self.assertEqual(front_list.coloured("red and cream striped sock", "beige and red", {"red", "beige"}), "beige and red striped sock")

    def test_the_words_for_a_thing_on_the_wrong_side_keep_what_belongs_there(self):
        row = dict(over=None, small=True, zone="thigh", count=1)
        found = {"holster": dict(row, side="left"), "strap": dict(row, side="both"), "pouch": dict(row, side="left", zone="hip")}
        seen = {"holster": dict(count=1, position="middle"), "strap": dict(count=2, position="both"), "pouch": dict(count=1, position="middle")}
        text = things.wrong(90, [], [], seen, seen, found)
        self.assertIn("The thigh on this side carries the strap only.", text)
        self.assertIn("The hip on this side is plain clothing.", text)

    def test_the_words_for_pale_colours(self):
        for rgb, word in (((183, 178, 167), "beige"), ((139, 140, 145), "grey"), ((143, 127, 133), "pink"), ((170, 45, 45), "red"), ((60, 57, 52), "dark grey"), ((190, 192, 194), "light grey"), ((92, 46, 54), "dark red")):
            self.assertEqual(things.colour(rgb), word, rgb)

    def test_the_foot_that_points_the_wrong_way_is_turned_about_its_ankle(self):
        image = Image.new("RGBA", (800, 1000))
        pen = ImageDraw.Draw(image)
        for x, toe in ((300, -80), (450, 80)):                      # the picture's left foot is right for a turn to the left
            pen.rectangle((x - 20, 100, x + 20, 960), fill=(200, 40, 40, 255))
            pen.rectangle((min(x - 20, x + toe), 930, max(x + 20, x + toe), 980), fill=(90, 60, 40, 255))
        spots = {}
        for side, x, toe in (("r", 300, -80), ("l", 450, 80)):
            spots |= {f"{side}_ankle": (x, 920, 0.9), f"{side}_heel": (x + (15 if toe < 0 else -15), 975, 0.9), f"{side}_big_toe": (x + toe, 975, 0.9), f"{side}_small_toe": (x + toe, 970, 0.9)}
        solid = lambda q: np.asarray(q.getchannel("A")) > 127
        new = solid(turn.flipped(spots, 45, image))
        self.assertTrue(new[960, 375] and new[960, 225])
        self.assertFalse(new[960, 520])                               # nothing is left of the old one
        np.testing.assert_array_equal(new[:890], solid(image)[:890])  # the legs stay
        spots["l_big_toe"] = spots["l_small_toe"] = (370, 975, 0.9)
        self.assertIsNone(turn.flipped(spots, 45, image))
        self.assertIsNone(turn.flipped({}, 45, image))

    def test_the_seam_of_a_turned_foot_lies_where_the_leg_is_even(self):
        pixels = np.zeros((200, 100, 4), float)
        pixels[:, 30:71] = (200, 40, 40, 255)
        pixels[:60, 30:45, :3] = 0                                     # a mark on one side alone, down to row 60
        row, axis = turn.joined(pixels, pixels[..., 3] > 0, range(20, 100))
        self.assertGreaterEqual(row, 60)
        self.assertEqual(axis, 50)

    def test_where_the_turned_foot_meets_the_other_one_the_nearer_covers(self):
        grey, blue = (90, 60, 40, 255), (40, 60, 90, 255)
        for near, seen in (("l", blue), ("r", grey)):
            image = Image.new("RGBA", (800, 1000))
            pen, spots = ImageDraw.Draw(image), {}
            for side, x, toe, colour in (("r", 300, -110, grey), ("l", 400, 110, blue)):      # the l foot points the wrong way
                low = 980 if side == near else 965
                pen.rectangle((x - 20, 100, x + 20, low - 20), fill=(200, 40, 40, 255))
                pen.rectangle((min(x - 20, x + toe), low - 40, max(x + 20, x + toe), low), fill=colour)
                spots |= {f"{side}_ankle": (x, 910, 0.9), f"{side}_heel": (x, low, 0.9), f"{side}_big_toe": (x + toe, low, 0.9), f"{side}_small_toe": (x + toe, low, 0.9)}
            new = np.asarray(turn.flipped(spots, 45, image))
            self.assertEqual(tuple(new[955, 305]), seen)
            self.assertEqual((new[955, 335, 3], new[955, 470, 3]), (255, 0))

    def test_turned_feet_count_only_when_they_measure_right(self):
        cut = measure.register(pose(), 45)[0]
        sides = [self.stand(-120, -120), self.stand(120, 120)]
        even, one_out = self.stand(80, -76), self.stand(110, -10)
        for value, front, used in ((10, even, "feet.png"), (40, even, None), (10, one_out, None), (10, {}, None)):
            with TemporaryDirectory() as d, patch.object(turn, "flipped", return_value=cut), patch.object(turn, "turned", return_value={turn.FEET: dict(value=value, limit=25)}):
                got = run.new_feet(Path(d), cut, {}, 45, sides, front)
                self.assertEqual(got and got[2].name, used)

    def test_what_is_not_installed_stops_the_step_with_the_command(self):
        from capabilities.refsheet import draw as jobs
        lacks = json.dumps(dict(ok=False, error="Missing models (1051432134 bytes). view: engine=feynobg is not installed", fix_cmd="./art install cutout"))
        for said, kind, words in ((lacks, jobs.NotReady, "Run ./art install cutout, then"), (json.dumps(dict(ok=False, error="mask is empty")), ValueError, "mask is empty"), ("no json", ValueError, "no json")):
            fault = jobs.failed(Path("000-0"), said)
            self.assertIs(type(fault), kind)
            self.assertIn(words, str(fault))
        drawn = []

        def fake(take, spec):
            drawn.append(take.name)
            raise jobs.failed(take, lacks)
        with TemporaryDirectory() as w, patch.object(run, "draw", side_effect=fake), self.assertRaisesRegex(ValueError, "./art install cutout"):
            run.build(dict(age=40, height=1.7, words="a gardener", style="ink"), None, Path(w) / "work", Path(w) / "sheet", 5)
        self.assertEqual(drawn, ["000-0"])

    def test_a_thing_added_at_the_shoulder_leaves_the_head_alone(self):
        spots = self.stand(80, -76)                                      # nose 400,100 and shoulders at 200
        whole = Image.new("L", (800, 1000), 255)
        mask = np.asarray(turn.beside_head(whole, spots))
        self.assertEqual((mask[100, 400], mask[165, 400], mask[60, 400]), (0, 0, 0))      # nose, chin, brow
        self.assertEqual((mask[200, 500], mask[190, 400], mask[100, 600]), (255, 255, 255))      # shoulder, throat, beside the head
        self.assertIs(turn.beside_head(whole, {}), whole)

    def test_points_come_from_the_step_or_are_empty(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "k.json"
            path.write_text(json.dumps({"subjects": [{"points": {"nose": {"x": 1, "y": 2, "confidence": 0.5}}}]}))
            self.assertEqual(self.points("a.png", Path(d), lambda take, spec: path), {"nose": (1, 2, 0.5)})
            path.write_text('{"subjects": []}')
            self.assertEqual(self.points("a.png", Path(d), lambda take, spec: path), {})

            def gone(take, spec):
                raise ValueError("Missing onnxruntime")
            self.assertEqual(self.points("a.png", Path(d), gone), {})

    def test_a_view_with_wrong_feet_is_drawn_twice_more_then_marked(self):
        register = run.register

        def upright(image, angle, front, alpha):
            cut, view, stats, _ = register(image, angle, front, alpha)
            return cut, view, stats, {}
        for good_from, drawn, marked in ((1, 2, []), (9, 3, ["045"])):       # (the try from which the feet are right, drawings of 045, what the step says)
            with self.subTest(good_from=good_from), TemporaryDirectory() as w:
                work, words = Path(w), []
                pose().save(work / "drawn.png")

                def fake(take, spec):
                    if take.name.startswith("045-") and take.name != "cut":
                        words.append(spec["steps"][0]["prompt"])
                    return work / "drawn.png"

                def found(drawing, take, draw):
                    key = drawing.parent.name if drawing.name == "turn.png" else drawing.name[:3]
                    if key.startswith("045"):
                        return self.stand(-82, -103) if int(key[4:]) >= good_from else self.stand(89, -109)
                    return self.stand(*{"090": (-119, -100), "270": (110, 129), "135": (-92, -60), "225": (60, 103), "315": (96, 84)}.get(key[:3], (59, -57)), nose=0, ears=0)
                with patch.object(turn, "points", side_effect=found), patch.object(run, "observe", return_value={}), patch.object(run, "spots", return_value={}), patch.object(run, "dark_eyes", return_value=0), patch.object(
                        run, "complete", return_value=[]), patch.object(run, "draw", side_effect=fake), patch.object(run, "register", side_effect=upright):
                    run.build(dict(age=40, height=1.7, words="a gardener", style="ink"), None, work, work / "sheet", 1)
                step = json.loads((work / "sheet/step.json").read_text())
                self.assertEqual((len(words), step["feet_not_usable"]), (drawn, marked))
                self.assertNotIn("Both shoes point", words[0])
                self.assertIn("Both shoes point the same way, towards the left edge", words[1])
                self.assertEqual([q for q in step["to_check"] if "legs and feet" in q], ["View 045: legs and feet do not turn with the body, they are 40 degrees off. The later steps take nothing from them."] if marked else [])

    def drawing(self):
        """A brown coat with a soft edge on a grey ground that runs darker, and its true outline."""
        yy, xx = np.mgrid[:1216, :832].astype("float32")
        pic = np.repeat((150 + 40 * yy / 1216)[..., None], 3, 2)
        body = (abs(xx - 416) < 130) & (yy > 60) & (yy < 1130)
        pic[body] = (190, 160, 110)
        return Image.fromarray(cv2.GaussianBlur(pic, (0, 0), 1.2).round().astype("uint8")), body.astype("uint8")

    def test_ground_left_inside_the_outline_is_refused(self):
        image, body = self.drawing()
        for grown, passes in ((1, True), (9, False)):
            alpha = Image.fromarray(cv2.dilate(body, np.ones((grown, grown), np.uint8)) * 255)
            cut = Image.merge("RGBA", (*image.split(), alpha))
            q = measure.register(image, 0, alpha=cut)[-1]["ground left on the rim fraction"]
            self.assertEqual(q["value"] <= q["limit"], passes, q)

    def test_the_cut_out_comes_from_the_cutout_step(self):
        image, body = self.drawing()
        with self.assertRaisesRegex(ValueError, "no cut-out"):
            measure.silhouette(image)
        with self.assertRaisesRegex(ValueError, "another size"):
            measure.silhouette(image, image.resize((416, 608)))
        speck = body.copy()
        speck[20:24, 20:24] = 1
        alpha = Image.merge("RGBA", (*image.split(), Image.fromarray(speck * 255)))
        self.assertEqual(measure.bounds(measure.silhouette(image, alpha)[0]), (287, 61, 546, 1130))
        self.assertEqual(run.cutting("a.png")["steps"][0]["kind"], "cutout")

    def test_an_opaque_drawing_is_cut_and_a_rim_alone_is_no_reason_to_draw_again(self):
        image, body = self.drawing()
        with TemporaryDirectory() as w, patch.object(run, "observe", return_value={}):
            work = Path(w)
            image.save(work / "drawn.png")
            grown = cv2.dilate(body, np.ones((9, 9), np.uint8)) * 255
            Image.merge("RGBA", (*image.split(), Image.fromarray(grown))).save(work / "cut.png")
            asked = []

            def fake(take, spec):
                asked.append((take.name, spec["steps"][0]["kind"]))
                return work / ("cut.png" if take.name == "cut" else "drawn.png")

            with patch.object(run, "draw", side_effect=fake):
                run.build(dict(age=40, height=1.7, words="a gardener", style="ink"), None, work, work / "sheet", 1)
            self.assertEqual(asked[:2], [("000-0", "character"), ("cut", "cutout")])
            step = json.loads((work / "sheet/step.json").read_text())
            rim = "ground left on the rim fraction"
            self.assertIn(rim, step["attempts"]["045"][0]["faults"])
            self.assertEqual(len(step["attempts"]["045"]), 1)       # not drawn again for the rim alone
            self.assertTrue(any(rim in line and "View 045" in line and "below the crown" in line for line in step["open"]))

    def test_path(self):
        for work in ["output", "../output/x", "output/../x", "/output/a"]:
            with self.assertRaises(ValueError):
                plan.validate(dict(work=work))

    def test_a_question_without_an_answer_is_asked_again(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "inventory.json"
            self.assertIsNone(run.remembered(path))
            for seen, kept in (({"coat": None, "belt": {"count": 1, "position": "middle"}}, False), ({"belt": {"count": 1, "position": "middle"}}, True)):
                path.write_text(json.dumps(seen))
                self.assertEqual(run.remembered(path), seen if kept else None)

    def test_a_busy_model_is_named_and_asked_again_at_the_end(self):
        """All places of the vision model were taken: the report said only 'unchecked' and nobody asked again."""
        late, slow = TimeoutError("no slot"), wardrobe.vlm_client.RequestFailed({"error": "no reply", "outcome": "stalled"})
        coat = {"count": 1, "position": "middle"}
        with patch.object(wardrobe.vlm_client, "configured", return_value=True):
            for fault, answer in ((late, False), (slow, False), (wardrobe.vlm_client.RequestFailed({"error": "refused", "outcome": "request_failed"}), None)):
                with patch.object(wardrobe, "ask", side_effect=[coat, fault]):
                    seen = wardrobe.observe(pose(), ["coat", "belt"])
                self.assertEqual(seen, {"coat": {**coat, "stratum": "none"}, "belt": answer})
                self.assertIn("belt" + (" unchecked" if answer is None else " not checked: the picture model was busy"), wardrobe.compare(0, {"coat": coat, "belt": coat}, seen))
            # (free at the end, what the report says)
            for free, told in ((True, set()), (False, {"wardrobe, arm, pouch and scar not checked: the picture model was busy"})):
                with self.subTest(free=free), TemporaryDirectory() as w:
                    work, drawn = Path(w), []
                    pose().save(work / "drawn.png")

                    def ask(image, prompt):
                        if len(drawn) < 8 or not free:      # busy until the last view is drawn
                            raise TimeoutError
                        return {"names": [{"name": "coat", "stratum": "front"}]} if "List only" in prompt else {"count": 1, "position": "middle", "stratum": "front"}

                    def fake(take, spec):
                        drawn.append(take.name[:3]) if take.name[:3] not in drawn else None
                        return work / "drawn.png"
                    register = run.register

                    def upright(image, angle, front, alpha):
                        cut, view, stats, _ = register(image, angle, front, alpha)
                        return cut, view, stats, {}
                    with patch.object(wardrobe, "ask", side_effect=ask) as asked, patch.object(run, "spots", return_value={}), patch.object(run, "dark_eyes", return_value=0), patch.object(run, "complete", return_value=[]) as listing, patch.object(run, "draw", side_effect=fake), patch.object(run, "register", side_effect=upright):
                        run.build(dict(age=40, height=1.7, words="a gardener", style="ink"), None, work, work / "sheet", 1)
                    step = json.loads((work / "sheet/step.json").read_text())
                    self.assertEqual({line.split(" needs review for ")[1].rstrip(".") for line in step["open"] if "needs review" in line}, told)
                    self.assertEqual(json.loads((work / "progress.json").read_text())["open"], step["open"])
                    self.assertNotIn("wardrobe", step["attempts"]["000"][0])
                    self.assertEqual(step["attempts"]["180"][0]["items"].get("coat"), {**coat, "stratum": "front"} if free else None)
                    self.assertEqual(listing.call_count, 1)
                    if not free:
                        self.assertEqual(asked.call_count, 9)      # once for each view, then one more and no further waiting

    def test_stride(self):
        for profile in (True, False):
            q = measure.register(pose(profile), 90)[-1]["profile foot gap fraction"]
            self.assertEqual(q["value"] <= q["limit"], profile)

    def test_counts(self):
        front = {"bag": dict(position="left", count=1)}
        self.assertEqual(
            wardrobe.compare(180, front, front)["bag side discrepancy"]["value"], 1
        )
        self.assertEqual(
            wardrobe.compare(180, front, {"bag": dict(position="right", count=1)})[
                "bag side discrepancy"
            ]["value"],
            0,
        )
        self.assertTrue(wardrobe.compare(90, front, {}))

    HOLSTER = dict(box=[330, 560, 372, 700], looks="leather holster", colour="dark brown", zone="thigh", side="left", over=None, small=True)
    SHIRT = dict(box=[400, 250, 440, 400], looks="ribbed shirt", colour="dark blue", zone="chest", side="middle", over="coat", small=True)

    def test_a_thing_is_told_with_colour_height_and_side(self):
        for angle, told in ((0, "person's own right, the left side"), (180, "person's own right, the right side"), (270, "near thigh")):
            self.assertIn(told, things.phrase(self.HOLSTER, angle))
        found = {"holster": self.HOLSTER, "shirt": self.SHIRT}
        back = things.listed(found, 180)
        self.assertIn("one single dark brown leather holster only at the thigh", back)
        self.assertIn("two black leather straps", things.phrase(dict(self.HOLSTER, looks="two leather straps", colour="black"), 180))
        self.assertNotIn("shirt", back)                                  # what is named is drawn, also when it is named as hidden
        self.assertNotIn("holster", things.listed(found, 90))
        self.assertNotIn("outermost", back)
        found["coat"] = dict(self.SHIRT, box=[300, 200, 530, 560], over=None, small=False)
        self.assertIn("The coat is the outermost layer and unbroken", things.listed(found, 180))
        self.assertEqual(things.without("a guard, dark shirt, brown coat, with a shirt that is worn thin", found, 180), "a guard, brown coat, with a shirt that is worn thin")
        self.assertIn("dark shirt", things.without("a guard, dark shirt", found, 0))
        found.pop("coat")
        self.assertIn("ribbed shirt", things.listed(found, 45))
        front = {n: dict(count=1, position="left") for n in found}
        none = {n: dict(count=0, position="hidden") for n in found}
        self.assertEqual(things.missing(180, front, none, found), ["holster"])
        self.assertEqual(things.missing(90, front, none, found), [])
        self.assertEqual(things.missing(180, front, {"holster": None}, found), [])     # no answer is no proof
        self.assertNotIn("shirt count discrepancy", wardrobe.compare(180, front, none, found))
        self.assertIn("left out one single dark brown leather holster", things.wrong(180, [], ["holster"], front, none, found))

    def test_a_coat_hides_only_what_lies_inside_it(self):
        coat = dict(box=[200, 190, 630, 610], side="middle", over="straps")
        found = {"coat": coat, "holster": dict(self.HOLSTER, over="coat"), "shirt": dict(self.SHIRT), "straps": dict(box=[290, 200, 540, 470], side="both", over="coat")}
        self.assertEqual({n: t["over"] for n, t in things.really_covered(found).items()}, {"coat": None, "holster": None, "shirt": "coat", "straps": None})

    def test_a_thing_on_the_wrong_side_is_drawn_again(self):
        found, front = {"holster": self.HOLSTER}, {"holster": dict(count=1, position="left")}
        self.assertEqual(things.misplaced(180, front, found), ["holster"])
        self.assertEqual(things.misplaced(180, {"holster": dict(count=1, position="right")}, found), [])
        self.assertEqual(things.misplaced(180, {"holster": dict(count=2, position="both")}, found), ["holster"])
        self.assertEqual(things.misplaced(90, front, found), ["holster"])     # worn on the far side
        self.assertEqual(things.misplaced(270, front, found), [])
        for angle in (45, 135, 225, 315):                                     # one alone may stand on either side there, two are one too many
            self.assertEqual(things.misplaced(angle, {"holster": dict(count=2, position="both")}, found), ["holster"])
            self.assertEqual(things.misplaced(angle, {"holster": dict(count=1, position="right")}, found), [])
            self.assertEqual(things.misplaced(angle, {"holster": dict(count=2, position="both")}, {"holster": dict(self.HOLSTER, count=2)}), [])
        self.assertEqual(things.misplaced(180, {"shirt": dict(count=1, position="middle")}, {"shirt": self.SHIRT}), ["shirt"])
        self.assertIn("belongs on the right side of the picture, on the person's own right thigh", things.wrong(180, [], [], front, front, found))

    def test_only_the_thing_too_many_is_taken_away(self):
        cut, view, _, _ = measure.register(pose(), 0)
        boxes = {"boxes": [[330, 470, 370, 570], [630, 470, 670, 570]]}
        with patch.object(things.vlm_client, "configured", return_value=True), patch.object(things.vlm_client, "ask_json", return_value=boxes):
            x0, y0, x1, y1 = things.extra(self.HOLSTER, "holster", 180, cut, view).getbbox()
            self.assertTrue(x1 < 416 and y0 < 0.47 * 1216 and y1 > 0.57 * 1216)     # left in the picture is the wrong side from behind
            both = things.extra(dict(self.SHIRT, side="middle"), "belt", 180, cut, view).getbbox()
            self.assertGreater(both[2], 416)
        with patch.object(things.vlm_client, "configured", return_value=True), patch.object(things.vlm_client, "ask_json", side_effect=TimeoutError):
            self.assertIsNone(things.extra(self.HOLSTER, "holster", 180, cut, view).getbbox())
        self.assertIn("plain back of the coat", things.take_off("a.png", "m.png", self.SHIRT, "shirt", 1)["steps"][0]["prompt"])

    STRAPS = [dict(name="brown strap", where="upper right thigh, left side of picture"), dict(name="brown strap", where="lower right thigh, left side of picture"),
              dict(name="black glove", where="left hand, right side of picture"), dict(name="blue knit shirt", where="torso")]

    def test_only_another_kind_or_colour_is_a_fault(self):
        for was, now, bad in (("dark blue knit shirt", "dark collared shirt", False), ("black tactical pants", "plain black trousers", False), ("black tactical pants", "blue jeans", True), ("brown leather jacket", "tan coat", False),
                              ("brown leather jacket", "red leather jacket", True), ("white scarf", "white belt", True), ("black boots", "dark grey shoes", False), ("black boots", "dark brown boot", False), ("black trousers", "dark blue trousers", True), ("leather satchel", "leather hat", True), ("silver amulet", "round pendant", False)):
            self.assertEqual(beside.other_kind(was, now), bad, (was, now))
        rows = [dict(state="missing", why="", now=None), dict(state="missing", why="", now=None), dict(state="hidden", why="behind the coat", now=None), dict(state="different", why="other cut", now="blue cotton shirt")]
        self.assertEqual(beside.told("180", self.STRAPS, rows), ["View 180: the brown strap (upper right thigh, lower right thigh) is missing. The front shows it."])
        rows[3]["now"] = "red shirt"
        self.assertEqual(beside.told("180", self.STRAPS, rows)[1], "View 180: the blue knit shirt (torso) is drawn as red shirt.")
        self.assertEqual([beside.side(t) for t in self.STRAPS], ["left", "left", "right", "middle"])

    def test_both_pictures_are_compared_in_one_question(self):
        full = {"things": [dict(n=n, state="seen", why="there") for n in range(1, 5)]}
        with patch.object(beside.vlm_client, "configured", return_value=True):
            for reply, good in ((dict(ok=True, parsed=full), True), (dict(ok=True, parsed={"things": full["things"][:3]}), False), (dict(ok=False, error="busy"), False), (dict(ok=True, parsed=[]), False)):
                with patch.object(beside.vlm_client, "ask_result", return_value=reply) as asked:
                    self.assertEqual(bool(beside.compared(pose(), pose(), 180, self.STRAPS)), good)
                self.assertTrue(asked.call_args.kwargs["thinking"])
                self.assertEqual(max(asked.call_args.args[1][0].size), 608)
            with patch.object(beside.vlm_client, "ask_result", side_effect=TimeoutError):
                self.assertIsNone(beside.compared(pose(), pose(), 180, self.STRAPS))
                self.assertEqual(front_list.gather(pose()), [])

    def test_a_missing_thing_is_added_and_counts_only_if_less_is_wrong(self):
        cut, view, _, _ = measure.register(pose(), 0)
        seen, lost = dict(state="seen", why="", now=None), dict(state="missing", why="", now=None)
        strapped = [dict(t, side=beside.side(t), box=[380, 600 + 30 * n, 410, 620 + 30 * n]) for n, t in enumerate(self.STRAPS)]
        for after, taken in (([seen] * 4, True), ([lost, lost, seen, seen], False), ([seen, seen, lost, seen], False), (None, False)):
            with self.subTest(taken=taken), TemporaryDirectory() as d, patch.object(run, "compared", side_effect=[[lost, lost, seen, seen], after]), patch.object(run, "edited", side_effect=lambda take, c, v, *rest, **kw: (c.copy(), v.copy())) as made:
                new, _, rows, repairs = run.settle(180, cut, view, (cut, view), strapped, Path(d), "front.png", 5,
                                                  edit_engine="qwenedit", sampling={"steps": 12}, cutout_engine="ben2")
                self.assertEqual(made.call_count, 1)
                self.assertEqual(made.call_args.kwargs["cutout_engine"], "ben2")
                repair, = made.call_args.args[-1]["steps"]
                self.assertEqual((repair["engine"], repair["steps"]), ("qwenedit", 12))                            # two straps on one thigh are one edit
                self.assertEqual((new is not cut, repairs[0]["taken"]), (taken, taken))
                self.assertEqual(rows[0]["state"], "seen" if taken else "missing")
        with TemporaryDirectory() as d, patch.object(run, "compared", return_value=None) as asked:
            self.assertEqual(run.settle(180, cut, view, (cut, view), strapped, Path(d), "front.png", 5)[2:], (None, []))
            self.assertEqual(list(Path(d).iterdir()), [])                       # asked again by a later run
        front, found = {"holster": dict(count=1, position="left")}, {"holster": self.HOLSTER}
        row = dict(items={"holster": dict(count=0, position="hidden")})
        self.assertTrue(things.sentences({"180": row}, front, found))
        self.assertEqual(things.sentences({"180": dict(row, beside=[seen])}, front, found), [])

    def test_the_list_of_the_front_gives_the_words_for_a_view(self):
        rows = [dict(name="black shoulder strap", where="over right shoulder, left side of picture"), dict(name="black shoulder strap with loop", where="over left shoulder, right side of picture"), dict(name="metal belt buckle", where="waist"),
                dict(name="dark band/zip on shirt", where="chest"), dict(name="brown leather belt with metal buckle", where="waist, center"), dict(name="green pouch/holster", where="outer right thigh, left side of picture"),
                dict(name="tan strap (upper)", where="right thigh, left side of picture"), dict(name="tan strap (lower)", where="right thigh, left side of picture"), dict(name="tan strap (upper)", where="left thigh, right side of picture"),
                dict(name="black trousers", where="legs"), dict(name="red coat with white collar", where="torso"), dict(name=None), "?"]
        listed = beside.tidy(rows)
        self.assertEqual([t["name"] for t in listed], ["black shoulder strap", "black shoulder strap with loop", "metal belt buckle", "dark zip", "brown leather belt with metal buckle", "green holster", "tan strap", "tan strap", "tan strap", "black trousers", "red coat with white collar"])
        rows = [dict(n=n, wear="legs" if n == 10 else "trunk" if n == 11 else "none", strap=n in (1, 2, 5, 7, 8, 9), part_of={3: 5, 4: 11, 5: 5}.get(n)) for n in range(1, 12)]
        with patch.object(front_list, "quick", return_value={"things": rows}):
            listed = front_list.traits(pose(), listed)
        self.assertEqual([t["name"] for t in listed][1:5], ["black shoulder strap with loop", "brown leather belt with metal buckle", "green holster", "tan strap"])      # parts of other things are no things
        self.assertEqual([t["wear"] for t in listed][-2:], ["legs", "trunk"])
        counts = beside.counted(listed)
        self.assertEqual(counts["tan strap"], dict(count=3, position="both", stratum="none"))
        self.assertEqual(counts["green holster"], dict(count=1, position="left", stratum="none"))
        found = {"brown leather belt with metal buckle": dict(self.SHIRT, over="red coat with white collar"), "red coat with white collar": dict(self.SHIRT, box=[300, 200, 530, 560], over=None),
                 "black trousers": dict(self.SHIRT, over=None, details="knee pads, tan straps, zipped pockets")}
        back = beside.worn(listed, found, 180)
        self.assertIn("black shoulder strap, one on each side (over right shoulder, over left shoulder)", back)
        self.assertIn("two tan straps on the person's own right (upper right thigh, lower right thigh), the right side of the picture and one on the person's own left (upper left thigh), the left side", back)
        self.assertIn("one green holster on the person's own right (outer right thigh), the right side of the picture", back)
        self.assertIn("black trousers (legs), with knee pads, zipped pockets", back)
        self.assertIn("red coat with white collar (torso)", back)
        self.assertNotIn("belt", back)
        self.assertIn("The red coat with white collar is the outermost layer", back)
        self.assertNotIn("holster", beside.worn(listed, found, 90))                # on the far side
        self.assertIn("belt", beside.worn(listed, found, 45))
        said = things.wrong(180, [], [], {"tan strap": dict(count=3, position="both")}, {"tan strap": dict(count=2, position="both")}, {"tan strap": dict(self.HOLSTER, side="both", count=3)}, lambda name: beside.told_number(listed, name, 180))
        self.assertIn("Draw every one of these: two tan straps on the person's own right", said)
        self.assertNotIn("one on each side", said)
        thing = dict(self.HOLSTER, named="tan strap", count=2)
        self.assertIn("two tan strap only at the thigh", things.phrase(thing, 180))
        self.assertEqual(things.misplaced(180, {"tan strap": dict(count=2, position="right")}, {"tan strap": thing}), [])

    def test_the_views_follow_the_front_drawn_in_even_light(self):
        """The mending of single places set the front back to the first drawing."""
        with TemporaryDirectory() as d:
            work = Path(d)
            pose().save(work / "drawn.png")
            bright = Image.merge("RGBA", (*(b.point(lambda v: v // 2 + 90) for b in pose().split()[:3]), pose().getchannel("A")))
            register = run.register
            with patch.object(run, "observe", return_value={}), patch.object(run, "complete", return_value=[]), patch.object(run, "spots", return_value={}), patch.object(run, "dark_eyes", return_value=2), patch.object(
                    run, "even", return_value=(register(bright, 0)[0], None, "drawn once more")), patch.object(run, "draw", return_value=work / "drawn.png"), patch.object(
                    run, "register", side_effect=lambda *a: (*register(*a)[:3], {})), patch.object(run, "mirrored", wraps=run.mirrored) as turned:
                run.build(dict(age=40, height=1.7, words="a gardener", style="real"), None, work, work / "sheet", 1)
            self.assertEqual(turned.call_args.args[0].name, "000-light.png")
            first, new = (np.asarray(Image.open(work / "sheet" / f"{n}.png").convert("RGB")).astype(int) for n in ("front_first", "view_000"))
            self.assertGreater(new[600, 416].sum(), first[600, 416].sum() + 100)

    def test_mask_order_questions_reach_the_refsheet_by_name(self):
        view = Image.new("RGB", (40, 40))
        things = [dict(name="red panel", box=[2, 2, 30, 30]), dict(name="blue strap", box=[4, 4, 34, 34])]
        with TemporaryDirectory() as d:
            path = Path(d)
            (path / "parts.json").write_text(json.dumps({"stratum_check": {"questions": [
                {"about": ["t00", "t01"], "at": [4, 5, 30, 29]}
            ]}}))
            with patch.object(front_list, "draw", return_value=path / "parts.json"):
                front_list.masks(view, things, path)
        questions = front_list.doubts(things)
        self.assertEqual(len(questions), 1)
        for expected in ("red panel", "blue strap", "[4, 5, 30, 29]", "Both masks were kept"):
            self.assertIn(expected, questions[0])

    def test_the_list_counts_boxes_and_measures_colours(self):
        view = Image.new("RGB", (400, 600), (192, 192, 192))
        pen = ImageDraw.Draw(view)
        pen.rectangle((100, 50, 300, 560), fill=(24, 24, 25))
        pen.rectangle((100, 50, 300, 300), fill=(120, 62, 35))
        pen.rectangle((150, 50, 250, 90), fill=(225, 205, 165))
        pen.rectangle((180, 250, 220, 270), fill=(60, 60, 62))
        for box in ((110, 350, 180, 365), (110, 390, 180, 405), (220, 350, 290, 365)):
            pen.rectangle(box, fill=(110, 70, 40))
        cut = Image.merge("RGBA", (*view.split(), Image.fromarray(((np.asarray(view) != 192).any(-1) * 255).astype("uint8"))))
        said = [dict(name="blue jacket with cream collar", where="upper body"), dict(name="grey belt", where="waist"), dict(name="green trousers", where="legs"), dict(name="grey straps", where="thighs, both sides")]
        more = [dict(name="red amulet", where="chest"), dict(name="grey belt", where="waist")]
        asked = []

        def think(text, pictures):
            if text.startswith("The red box"):
                return {"on_top": "blue" if "red box marks the belt" in text else "red" if "red box marks the strap" in text else "none"}
            asked.append(text)
            return {"things": said if text == beside.LIST else more if text.startswith(front_list.PART) else []}

        def look(text, picture):
            if text.startswith("These things"):
                boxes = [[[250, 83, 750, 500]], [[450, 416, 550, 450]], [[250, 500, 750, 933]], [[275, 583, 450, 675], [550, 583, 725, 608], [550, 583, 725, 610]], []]
                return {"things": [dict(n=n, boxes=b) for n, b in enumerate(boxes, 1)]}
            if text.startswith("The picture shows a figure and these"):
                return {"things": [dict(n=n, wear=w, strap=n in (2, 4), part_of=None) for n, w in enumerate(("trunk", "none", "legs", "none", "none"), 1)]}
            if text.startswith("The picture is a part"):         # three straps lay in one box of the whole picture
                many = picture.height / picture.width > 0.5
                return {"pieces": [[130, 200, 870, 370], [130, 640, 870, 810], [130, 645, 870, 810]] if many else [[130, 300, 870, 700]], "buckles": [[400, 210, 500, 350]] if many else []}
            return {"knee_pads": True, "folds": False, "seam": "yes"}

        def cut_masks(view_, things_, take):
            pic, out = np.asarray(view_).astype(int), {}
            for n, t in enumerate(things_):
                out[n] = np.zeros((600, 400), bool)
                x, y, r, b = t["box"]
                out[n][y:b, x:r] = (abs(pic[y:b, x:r] - (110, 70, 40)).max(-1) < 9) if "strap" in t["name"] else True
            return out
        band = np.zeros((100, 200), bool)
        band[40:50, 10:80] = band[42:52, 110:190] = band[70:80, 20:180] = True
        self.assertEqual(sorted(front_list.strands(band)), [[10, 40, 190, 52], [20, 70, 180, 80]])      # something hangs over the first
        with TemporaryDirectory() as d, patch.object(front_list, "ask", side_effect=think), patch.object(front_list, "quick", side_effect=look), patch.object(front_list, "masks", side_effect=cut_masks):
            things_ = front_list.complete(view, cut, Path(d))
        self.assertEqual(len(asked), 6)                                  # the list, four enlarged parts, what it still lacks
        self.assertEqual([t["name"] for t in things_], ["dark brown jacket with cream collar" if front_list.tones(view, np.pad(np.ones((250, 200), bool), ((50, 300), (100, 100))))[0] == "dark brown" else "brown jacket with cream collar",
                                                        "dark grey belt", "black trousers", *["dark brown strap" if "dark brown strap" in {t["name"] for t in things_} else "brown strap"] * 3])
        self.assertEqual([t["side"] for t in things_][3:], ["left", "left", "right"])
        self.assertEqual([t["under"] for t in things_], [None, 0, None, None, None, None])
        self.assertEqual(things_[2]["marks"], "pads at the knees")
        found = front_list.places_from(things_, cut)
        belt = found["dark grey belt"]
        self.assertEqual((belt["over"], belt["side"]), (things_[0]["name"], "middle"))
        strap = found[things_[3]["name"]]
        self.assertEqual((strap["count"], strap["side"]), (3, "both"))
        self.assertEqual([t["beneath"] for t in things_], [[], [0], [3, 4, 5], [], [], []])
        self.assertEqual([t["stratum"] for t in things_], ["front", "back", "back", "front", "front", "front"])
        self.assertEqual(belt["stratum"], "back")
        self.assertIn("brown strap over the black trousers", beside.worn(things_, found, 180))
        self.assertIn("2. dark grey belt: waist, under " + things_[0]["name"], front_list.lines(things_))
        self.assertIn("two", beside.worn(things_, found, 180))
        self.assertNotIn("belt", beside.worn(things_, found, 180))
        self.assertEqual(front_list.shown(view, things_).size, view.size)

    def test_when_two_counts_disagree_a_third_decides_or_the_caller_is_asked(self):
        view = Image.new("RGB", (400, 600), (192, 192, 192))
        pen = ImageDraw.Draw(view)
        for y in (200, 240, 280):
            pen.rectangle((100, y, 200, y + 12), fill=(110, 70, 40))
        pen.rectangle((140, 200, 146, 292), fill=(110, 70, 40))          # a bridge joins the three
        cut = Image.merge("RGBA", (*view.split(), Image.new("L", view.size, 255)))
        mask = (np.asarray(view) != 192).any(-1)
        row = dict(name="brown bands", where="thigh", wear="none", strap=True, box=[100, 200, 201, 293])
        three = [[100, 200, 201, 213], [100, 240, 201, 253], [100, 280, 201, 293]]
        for third, count, asked in ((3, 3, 0), (1, 1, 0), (2, 3, 1), (None, 3, 1)):
            with TemporaryDirectory() as d, patch.object(front_list, "traits", return_value=[row]), patch.object(front_list, "located", return_value=[dict(row, name="brown band")]), patch.object(
                    front_list, "masks", return_value={0: mask}), patch.object(front_list, "pieces", return_value=(three, [])), patch.object(front_list, "ask", return_value={"count": third}), patch.object(front_list, "marked", return_value=None):
                things_ = front_list.complete(view, cut, Path(d), [row])
            self.assertEqual((len(things_), len(front_list.doubts(things_))), (count, asked))

    def test_a_doubled_thing_is_taken_away_in_its_own_outline(self):
        cut, view, _, _ = measure.register(pose(), 0)
        thing, twice, once = dict(self.HOLSTER, count=1), dict(count=2, position="both"), dict(count=1, position="left")
        wide = beside.out_of_place("holster", thing, 45, cut, cut)
        left, _, right, _ = measure.bounds(cut)
        self.assertGreater(sum(wide.getbbox()[::2]) / 2, (left + right) / 2)       # it is listed on the left of the picture
        x, y, r, b = wide.getbbox()
        own, strap = np.zeros(view.size[::-1], bool), np.zeros(view.size[::-1], bool)
        own[y + 20:b - 20, x + 10:x + 40] = own[y + 50:y + 70, x + 40:r] = strap[y + 50:y + 70, x + 40:r] = True      # the search takes the strap for a part of it
        found = {"holster": thing, "strap": dict(thing, box=[thing["box"][2], thing["box"][1] + 20, thing["box"][2] + 90, thing["box"][1] + 40], count=2, side="both"), "trousers": dict(thing, box=[100, 300, 700, 1100], side="middle")}
        best = (1, 0, None, cut, view, {}, {"holster": twice}, [], ["holster"], [], 5)
        for parts, seen, taken in (({0: own, 1: strap}, once, True), ({0: own, 1: strap}, twice, False), ({0: own, 1: strap, 2: own}, once, True), ({1: strap}, once, False), ({}, once, False)):
            with TemporaryDirectory() as d, patch.object(run, "out_of_place", return_value=wide), patch.object(run, "masks", return_value=parts) as searched, patch.object(run, "observe", return_value={"holster": seen}), patch.object(
                    run, "edited", side_effect=lambda take, c, v, *rest, **kw: (c.copy(), v.copy())) as made:
                better = run.mend(best, "holster", 45, {}, {"holster": once}, found, Path(d) / "mend", "front.png", 5, cut)
                self.assertEqual(bool(better), taken)
                self.assertEqual([t["name"] for t in searched.call_args.args[1]], ["holster", "strap"])
                if made.called:
                    mask = np.asarray(made.call_args.args[3])
                    self.assertEqual((mask[y + 60, x + 20], mask[y + 60, r - 10]), (255, 0))

    def test_what_is_out_of_place_is_looked_for_where_it_must_not_be(self):
        cut = measure.register(pose(), 0)[0]
        for thing, middle in ((self.HOLSTER, 351), (dict(self.SHIRT, box=[380, 500, 450, 540]), 415)):      # the front's own side from behind is the wrong one
            for state in ("seen", "missing", None):
                with patch.object(beside, "second_look", return_value=state) as looked:
                    box = beside.out_of_place("thing", thing, 180, cut, cut).getbbox()
                self.assertEqual(bool(box), state == "seen")
                there = looked.call_args.args[4]
                self.assertLess(abs((there[0] + there[2]) / 2 - middle), 5)

    def test_a_belt_over_the_coat_is_taken_off_only_when_both_looks_see_it(self):
        cut, view, _, _ = measure.register(pose(), 0)
        coat = dict(name="red coat", where="torso", side="middle", box=[300, 200, 530, 600], under=None, wear="trunk")
        belt = dict(name="brown belt", where="waist", side="middle", box=[380, 500, 450, 540], under=0, wear="none")
        seen, gone = dict(state="seen", why="", now=None), dict(state="hidden", why="", now=None)
        for first_, second, edits, taken in ((seen, "seen", 1, True), (seen, "missing", 0, False), (gone, "seen", 0, False)):
            with TemporaryDirectory() as d, patch.object(run, "compared", side_effect=[[seen, first_], [seen, gone]]), patch.object(beside, "second_look", return_value=second), patch.object(
                    run, "edited", side_effect=lambda take, c, v, *rest, **kw: (c.copy(), v.copy())) as made:
                new, _, rows, repairs = run.settle(180, cut, view, (cut, view), [coat, belt], Path(d), "front.png", 5)
            self.assertEqual((made.call_count, new is not cut, len(repairs)), (edits, taken, edits))

    def test_what_seems_missing_is_looked_at_enlarged(self):
        band = dict(name="black band", where="chest", box=[180, 200, 236, 206])
        lost = dict(state="missing", why="", now=None)
        for answer, state in (("seen", "seen"), ("hidden", "missing"), ("missing", "missing"), ("perhaps", "missing")):
            with patch.object(beside.vlm_client, "configured", return_value=True), patch.object(beside.vlm_client, "ask_json", return_value={"state": answer}) as asked:
                rows = beside.looked_twice(pose(), pose(), 180, [band, band], [lost, dict(lost, state="seen")], lambda t: t["box"])
            self.assertEqual([r["state"] for r in rows], [state, "seen"])
            self.assertEqual(asked.call_count, 1)
            self.assertGreater(asked.call_args.args[1][0].width, 400)

    def test_a_corrected_list_wins_and_a_wrong_one_is_named(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "things.json"
            path.write_text(json.dumps([dict(name="red scarf", box=[1, 2, 30, 40]), dict(name="coat", box=[0, 0, 90, 90], side="middle", under=0)]))
            things_ = front_list.corrected(path)
            self.assertEqual((things_[0]["side"], things_[0]["under"], things_[1]["under"]), ("middle", None, 0))
            for bad, word in (([], "holds a list"), ([dict(name="x")], "box"), ([dict(name="x", box=[1, 2, 3, 4], side="up")], "side"), ([dict(name="x", box=[1, 2, 3, 4], under=0)], "under")):
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, word):
                    front_list.corrected(path)

    def test_what_is_still_wrong_is_said_in_plain_sentences(self):
        front = {"holster": dict(count=1, position="left"), "belt": dict(count=1, position="middle"), "leg strap": dict(count=2, position="both")}
        found = {"holster": self.HOLSTER, "belt": dict(self.SHIRT), "leg strap": dict(self.HOLSTER, side="both")}
        seen = {"holster": dict(count=2, position="both"), "belt": dict(count=1, position="middle"), "leg strap": dict(count=1, position="left")}
        lines = things.sentences({"000": dict(items=front), "180": dict(items=seen), "270": dict(items={n: dict(count=0, position="hidden") for n in front})}, front, found)
        self.assertEqual(lines[:3], ["View 180: there is one holster too many. The front shows one.", "View 180: the belt lies over the coat. On the front it is under it.",
                                     "View 180: only 1 of 2 is seen of the leg strap."])
        self.assertIn("View 270: the holster is missing. The front shows it.", lines)
        self.assertFalse([line for line in lines if "270" in line and "belt" in line])      # covered from there
        self.assertEqual(things.sentences({"180": dict(items={"holster": None, "belt": False})}, front, found), [])
        self.assertIn("black boots with laces and a shaft up to the knee", things.listed({"boots": dict(self.HOLSTER, side="both", colour="black", small=False, details="laces and a shaft up to the knee")}, 180))

    def test_hard_light_on_the_face_is_named(self):
        places = dict(eye_left=[20, 40, 50, 60], eye_right=[70, 40, 100, 60], cheek_left=[20, 80, 50, 110], cheek_right=[70, 80, 100, 110])
        good = Image.new("RGB", (120, 140), (205, 170, 150))
        pen = ImageDraw.Draw(good)
        for x in (20, 70):
            pen.rectangle((x, 40, x + 29, 59), fill=(225, 220, 218))
            pen.ellipse((x + 6, 40, x + 24, 59), fill=(30, 22, 20))      # a big dark iris is no shadow
        self.assertIsNone(light.told(light.measure(good, places)))
        for box, colour, word in (((0, 62, 119, 139), (240, 165, 60), "strongly coloured"),):
            bad = good.copy()
            ImageDraw.Draw(bad).rectangle(box, fill=colour)
            self.assertIn(word, light.told(light.measure(bad, places)))
        self.assertIsNone(light.told(light.measure(good, {})))
        self.assertIsNone(light.told(light.measure(good, places, 0)))
        self.assertIn("eyes lie in deep shadow", light.told(light.measure(good, places, 1)))
        view, cut = Image.new("RGB", (832, 1216), "white"), self.lit(0)
        with patch.object(light.vlm_client, "configured", return_value=True):
            for reply, dark in (({"eye_left": "dark", "eye_right": "clear"}, 1), ({"eye_left": "covered", "eye_right": "covered"}, 0), ({"eye_left": "dim", "eye_right": "clear"}, None), ([], None), (TimeoutError, None)):
                with patch.object(light.vlm_client, "ask_json", side_effect=[reply]):
                    self.assertEqual(light.dark_eyes(view, cut), dark)

    def lit(self, shadow=0.0, moved=0):
        """A head on a body with a face lit from one side: shadow is the share of light its right half loses."""
        rgb, alpha = np.full((1216, 832, 3), 192, "float32"), np.zeros((1216, 832), "uint8")
        yy, xx = np.mgrid[:1216, :832]
        xx = xx - moved
        for where, colour in (((abs(xx - 416) < 60) & (yy > 60) & (yy < 215), (205, 165, 145)), ((abs(xx - 416) < 150) & (yy >= 210) & (yy < 1150), (120, 70, 40))):
            rgb[where], alpha[where] = colour, 255
        for y, half in ((128, 12), (165, 7), (185, 20)):
            rgb[(abs(yy - y) < 3) & (abs(abs(xx - 416) - (24 if y == 128 else 0)) < half)] = (60, 40, 35)
        rgb[(yy > 230) & (yy < 1140) & ((yy // 40 + xx // 50) % 2 == 0) & (alpha > 0)] *= 0.93
        rgb[(alpha > 0) & (xx > 416)] *= 1 - shadow
        return Image.fromarray(np.dstack([rgb.round().astype("uint8"), alpha]))

    def halves(self, figure):
        """Steps of lightness between the cheeks"""
        light_ = even_light.lab(np.asarray(figure.convert("RGB")))[..., 0]
        left, right = (np.median(light_[y:b, x:r]) for x, y, r, b in (self.PLACES["cheek_left"], self.PLACES["cheek_right"]))
        return abs(left - right)

    PLACES = dict(eye_left=[378, 116, 406, 140], eye_right=[426, 116, 454, 140], cheek_left=[372, 144, 404, 176], cheek_right=[428, 144, 460, 176])

    def test_only_the_light_comes_from_the_drawing(self):
        given, drawn = self.lit(0.45), self.lit(0, moved=5)             # the edit has moved the figure by 5 pixels
        before = self.halves(given)
        self.assertGreater(before, 20)
        figure = np.asarray(drawn)[..., 3] > 127
        there, outline = even_light.onto(given, drawn.convert("RGB"), figure)
        mask = np.asarray(given)[..., 3] > 127
        self.assertGreater((mask & outline).sum() / (mask | outline).sum(), 0.98)
        new = even_light.lay_on(given, there, self.PLACES, outline)
        after = self.halves(new)
        self.assertLess(after, 10)
        self.assertTrue((np.asarray(new)[..., 3] == np.asarray(given)[..., 3]).all())
        self.assertIsNone(even_light.other_person(given, new, there, outline, {"coat": [290, 400, 540, 900]}))
        red = np.asarray(new).copy()
        red[230:, :, 1:3] //= 6
        red = Image.fromarray(red)
        self.assertIn("the coat would change from", even_light.other_person(given, red, there, outline, {"coat": [290, 400, 540, 900]}))
        self.assertIn("another outline", even_light.other_person(given, new, there, np.roll(outline, 40, 1), {}))

    def test_a_burnt_highlight_is_not_filled(self):
        given = np.asarray(self.lit(0.4)).copy()
        given[600:612, 380:400, :3] = 255
        given = Image.fromarray(given)
        new = even_light.lay_on(given, self.lit(0).convert("RGB"), self.PLACES)
        self.assertTrue((np.asarray(new)[600:612, 380:400, :3] == 255).all())

    def test_who_made_the_front_decides_whether_the_drawing_replaces_it(self):
        given, calls = self.lit(0.45), []

        def draw(place, spec):
            calls.append(place.name)
            path = place.parent / f"{place.name}-made.png"
            self.lit(0).save(path) if place.name == "cut" else self.lit(0).convert("RGB").save(path)
            return path
        same, more = lambda figure: None, lambda figure: "it shows another number of the belt"
        hard = even_light.lay_on
        with TemporaryDirectory() as d, patch.object(even_light, "spots", return_value=self.PLACES), patch.object(even_light, "dark_eyes", side_effect=lambda flat, figure: 2 * (self.halves(figure) > 20)):
            def ask(name, ours, things_=same, shading_mode="realistic"):
                (Path(d) / name).mkdir()
                return even_light.even(given, "front.png", Path(d) / name / "light", draw, run.cutting, [1, 2, 3], shading_mode, self.PLACES, {}, things_, ours)
            new, offer, said = ask("a", False)
            self.assertTrue(new and not offer and "Its light was evened" in said)
            with patch.object(even_light, "dark_eyes", return_value=0):
                self.assertEqual(ask("b", False, shading_mode="stylized"), (None, None, None))      # its shadows are meant
            # Entry #21: shading_mode is explicit (not guessed from English style words)
            checks = {"cheek contrast": {"value": 30, "limit": 12}, "eyes in shadow": {"value": 0, "limit": 0}}
            self.assertEqual(even_light.out_of_order("realistic", checks), {"cheek contrast": checks["cheek contrast"]})
            self.assertEqual(even_light.out_of_order("stylized", checks), {})
            with self.assertRaises(ValueError):
                even_light.out_of_order("Fotografie Porträt", checks)
            with patch.object(even_light, "lay_on", side_effect=lambda g, *rest: g):       # light alone does not help
                new, offer, said = ask("c", True)
                self.assertTrue(new and not offer and "front_first.png" in said)
                new, offer, said = ask("e", False)
                self.assertTrue(offer and not new and "front_proposal.png" in said and "stays" in said)
                calls.clear()
                new, offer, said = ask("f", True, more)
                self.assertTrue(not new and not offer and "after 3 tries, because it shows another number of the belt" in said)
                self.assertEqual(len(calls), 6)
            with patch.object(even_light, "dark_eyes", side_effect=lambda flat, figure: 2 if figure is given else None):                 # no answer is no proof of good light
                new, offer, said = ask("h", True)
                self.assertTrue(not new and "nobody could tell" in said)
            with patch.object(even_light, "spots", return_value={}), patch.object(even_light, "lay_on", side_effect=lambda g, *rest: g), patch.object(
                    even_light, "job", return_value={}), patch.object(self, "lit", return_value=given):      # the drawing is as dark, and nobody points at its eyes
                new, offer, said = ask("g", True)
                self.assertTrue(not new and "the drawing too has" in said)
        self.assertIs(even_light.lay_on, hard)

    def test_black_trousers_do_not_turn_blue_with_the_light(self):
        given, blue = np.asarray(self.lit(0)).copy(), np.asarray(self.lit(0)).copy()
        given[600:1140, 280:550, :3], blue[600:1140, 280:550, :3] = (22, 24, 24), (30, 38, 60)
        given[700:730, 280:550, :3] = blue[700:730, 280:550, :3] = (90, 60, 40)     # a brown strap in the same box
        given, blue, box = Image.fromarray(given), Image.fromarray(blue), {"pants": [270, 600, 560, 1140]}
        new = np.asarray(even_light.lead_back(blue, given, box, box)).astype(int)
        self.assertLess(np.ptp(new[900, 416, :3]), 6)
        self.assertGreater(new[900, 416, 0], 28)                         # as light as in the drawing
        self.assertLess(abs(new[715, 416, :3] - (90, 60, 40)).max(), 6)
        self.assertLess(abs(new[400, 416, :3] - np.asarray(blue).astype(int)[400, 416, :3]).max(), 3)


    def test_the_colour_of_a_strap_is_not_that_of_the_trousers(self):
        view, mask = Image.new("RGB", (200, 200), (30, 34, 48)), np.ones((200, 200), bool)
        ImageDraw.Draw(view).rectangle((60, 90, 140, 102), fill=(92, 58, 34))
        self.assertIn("brown", things.own_colour(view, mask, (55, 80, 145, 112)))
        self.assertIn("brown", things.own_colour(view, mask, (55, 80, 145, 112), {"blue", "black"}))   # that is the cloth round about
        for rgb, word in (((12, 12, 13), "black"), ((190, 40, 35), "red"), ((40, 70, 170), "blue"), ((235, 235, 235), "white"), ((205, 180, 135), "beige"), ((60, 130, 60), "green")):
            self.assertIn(word, things.colour(rgb))

    def test_the_place_from_the_front_is_mirrored_from_behind(self):
        cut = measure.register(pose(), 0)[0]
        x0, y0, x1, y1 = things.place(self.HOLSTER, 180, cut).getbbox()
        self.assertGreater(x0, 416)
        self.assertTrue(y0 < 560 and y1 > 700)
        self.assertLess(things.place(self.HOLSTER, 0, cut).getbbox()[2], 416)

    def test_a_front_on_dark_ground_comes_to_grey_without_its_rim(self):
        dark, alpha = np.full((1216, 832, 3), (30, 45, 70), "float32"), np.zeros((1216, 832), "float32")
        alpha[80:1150, 300:540] = 1
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.5)
        pic = dark * (1 - alpha[..., None]) + np.array((150, 90, 50)) * alpha[..., None]
        image = Image.fromarray(pic.round().astype("uint8"))
        with TemporaryDirectory() as d:
            with Image.open(things.on_grey(image, Image.merge("RGBA", (*image.split(), Image.fromarray((alpha * 255).round().astype("uint8")))), Path(d) / "f.png")) as out:
                new = np.asarray(out).astype(int)
        self.assertTrue((abs(new[:60] - 192) <= 1).all())
        self.assertGreaterEqual(new[600, 280:560, 0].min(), 149)         # nowhere darker than coat or ground
        self.assertLessEqual(abs(new[600, 420] - (150, 90, 50)).max(), 1)

    def test_a_missing_thing_is_named_and_at_last_added_alone(self):
        """Four back views without the holster: each further try got only another seed."""
        for added in (True, False):
            with self.subTest(added=added), TemporaryDirectory() as w:
                work, asked = Path(w), {}
                pose().save(work / "drawn.png")

                def fake(take, spec):
                    asked[take.name] = spec["steps"][0]
                    if take.name.endswith("-mend0"):
                        with Image.open(work / "180-mend0/before.png") as before:
                            ImageDraw.Draw(before).rectangle((0, 0, 831, 1215), fill=(90, 50, 20))
                            before.save(work / "new.png")
                        return work / "new.png"
                    if take.name == "cut" and (take.parent / "after.png").exists():
                        with Image.open(take.parent / "after.png") as after, Image.open(work / "drawn.png") as drawn:
                            alpha = measure.register(drawn, 0)[0].getchannel("A")
                            Image.merge("RGBA", (*after.split(), alpha)).save(take.parent / "a.png")
                        return take.parent / "a.png"
                    return work / "drawn.png"

                def seen(view, inventory, found=None):
                    late = list(asked)[-2:]
                    there = not late or not any(k.startswith("180") for k in late) or added and "180-mend0" in asked
                    there = there and not any(k.startswith("090") for k in late)      # on the far side
                    return {"holster": dict(count=int(there), position="hidden" if not there else "right" if any(k.startswith("180") for k in late) else "left")}
                register = run.register

                def upright(image, angle, front, alpha):
                    return *register(image, angle, front, alpha)[:3], {}
                with patch.object(run, "observe", side_effect=seen), patch.object(run, "places", return_value={"holster": self.HOLSTER}), patch.object(
                        run, "draw", side_effect=fake), patch.object(run, "register", side_effect=upright):
                    run.build(dict(age=40, height=1.7, words="a gardener", style="ink"), None, work, work / "sheet", 5, 2)
                self.assertIn("one single dark brown leather holster only at the thigh", asked["180-0"]["prompt"])
                self.assertNotIn("left out", asked["180-0"]["prompt"])
                self.assertIn("The last drawing left out one single dark brown leather holster", asked["180-1"]["prompt"])
                self.assertIn("mask", asked["180-mend0"])
                with Image.open(asked["180-0"]["input"]) as flipped, Image.open(work / "drawn.png") as drawn:
                    self.assertTrue((np.asarray(flipped)[:, ::-1] == np.asarray(drawn)).all())
                step = json.loads((work / "sheet/step.json").read_text())
                self.assertEqual("View 180: the holster is missing. The front shows it." in step["to_check"], not added)
                if not added:
                    self.assertEqual(step["state"], "needs a look")
                with Image.open(work / "sheet/look.jpg") as look:
                    self.assertTrue(400 < look.height <= 1000 and look.width <= 2000)
                self.assertEqual([(r["view"], r["thing"], r["what"], r["taken"]) for r in step["repairs"]], [("180", "holster", "added", added)])
                self.assertEqual(asked["090-0"]["references"][0].endswith("180-mend0/after.png"), added)
                with Image.open(work / "sheet/view_180.png") as view, Image.open(work / "180-mend0/before.png") as before:
                    new, old = np.asarray(view).astype(int), np.asarray(before).astype(int)
                self.assertEqual((abs(new - old).max(2) > 40).any(), added)
                self.assertFalse((abs(new - old)[:, :400].max(2) > 3).any())     # only at its own place

    def test_retry_and_camera(self):
        with TemporaryDirectory() as w, patch.object(run, "observe", return_value={}):
            work = Path(w)
            given = work / "given"
            given.mkdir()
            front = given / "front.png"
            pose().save(front)
            profile = work / "profile.png"
            pose(True).save(profile)
            out = work / "sheet"

            def fake(take, spec):
                step = spec["steps"][0]
                back = take.name.startswith("180")                               # on the grey of the other views, for the back as in a mirror
                self.assertEqual(step["input"], str(take / "mirrored.png" if back else work / "000-0/front.png"))
                return profile if take.name == "270-0" else front

            with patch.object(run, "draw", side_effect=fake) as draw:
                run.build(
                    dict(age=23, height=1.7, words="a gardener", style="ink"),
                    given,
                    work,
                    out,
                    123,
                )
            self.assertEqual(draw.call_count, 10)
            step = json.loads((out / "step.json").read_text())
            self.assertEqual(len(step["attempts"]["090"]), 4)
            self.assertIsNone(step["seeds"]["000"])
            self.assertIn(
                "profile foot gap fraction", step["attempts"]["090"][0]["faults"]
            )
            camera = json.loads((out / "camera.json").read_text())
            self.assertEqual(len(camera["views"]), 8)
            masks = {}
            for a in ("0", "90", "180", "270"):
                with Image.open(out / f"cut_{int(a):03}.png") as im:
                    masks[a] = np.asarray(im.getchannel("A")) > 127
            at = even_camera.reach(camera, masks)
            for a, v in camera["views"].items():
                with Image.open(out / f"cut_{int(a):03}.png") as image:
                    self.assertEqual(image.size, measure.SIZE)
                    _, top, _, sole = measure.bounds(image)
                    turn = math.radians(int(a))
                    ahead = math.cos(turn)
                    near = (
                        abs(ahead) * at["toe" if ahead >= 0 else "heel"]
                        + abs(math.sin(turn)) * at["side"]
                    )
                    self.assertAlmostEqual(
                        even_camera.metres(camera, v, top, ahead * at["crown"] * 1.7),
                        1.7,
                        places=5,
                    )
                    self.assertAlmostEqual(
                        even_camera.metres(camera, v, sole - 1, near * 1.7), 0, places=5
                    )

    def test_distinctive_sleeve(self):
        im = pose()
        ImageDraw.Draw(im).rectangle((275, 155, 308, 189), fill="blue")
        cut = measure.register(im, 0)[0]
        marks, _ = measure.accents(cut, 0)
        self.assertEqual([m["name"] for m in marks], ["sleeve"])
        for back, wrong in [
            (cut, 1),
            (cut.transpose(Image.Transpose.FLIP_LEFT_RIGHT), 0),
        ]:
            _, ch = measure.accents(back, 180, marks)
            self.assertEqual(ch["sleeve colour on reversed side"]["value"], wrong)

    def test_repeated_patch_on_diagonal(self):
        im = pose()
        ImageDraw.Draw(im).rectangle((275, 155, 308, 189), fill="blue")
        marks = measure.accents(measure.register(im, 0)[0], 0)[0]
        ImageDraw.Draw(im).rectangle((108, 155, 141, 189), fill="blue")
        _, checks = measure.accents(measure.register(im, 225)[0], 225, marks)
        fault = checks["sleeve colour on both sides"]
        self.assertGreater(fault["value"], fault["limit"])

    def test_rear_crown(self):
        cam = dict(height_m=0.9,distance_m=4.7,picture_size=[832,1216],
                   views={a: dict(tilt_down_degrees=0,axis_column=416) for a in ("0","180")})
        rows = dict.fromkeys(cam["views"], (60, 1150))
        with patch.object(even_camera, "reach", return_value=dict(even_camera.REACH,crown=-0.07)):
            new = even_camera.calibrate(cam, rows, {}, 1.8)
        heights = [even_camera.metres(new,v,60) for v in new["views"].values()]
        self.assertLess(abs(heights[0]-heights[1]),0.02)
