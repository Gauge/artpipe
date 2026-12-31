from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from capabilities.dress_stack.courses import arrange, translate_supports


class RecordedPaths(TestCase):
    def test_list_of_surfaces_keeps_identifiers(self):
        rows = [dict(id="x",over=["outer","body"]),dict(id="y",over=["inner","outer"])]
        translate_supports(rows)
        self.assertEqual(rows[0]["over"],"outer")
        self.assertEqual(rows[0]["supports"],["outer","body"])
        self.assertNotIn("over",rows[1])
        self.assertEqual(rows[1]["supports"],["inner","outer"])

    def test_recorded_mark_does_not_need_supplemental_folder(self):
        with TemporaryDirectory() as folder:
            marks = Path(folder)/"090"
            marks.mkdir()
            pixels = np.zeros((48,160),np.uint8)
            pixels[16:24,8:144] = 255
            for key,mask in (("n",pixels),("a",np.indices(pixels.shape)[1]<20),
                             ("b",np.indices(pixels.shape)[1]>128)):
                Image.fromarray(mask).save(marks/(key+".png"))
            row = dict(id="n",form="band",over=["base"],courses=[
                dict(ends=[dict(piece="a",held="sewn"),dict(piece="b",held="tied")])])
            translate_supports([row])
            arrange([row],Path(folder))
            path = row["courses"][0]
            self.assertEqual(path["ends"][0]["held"],"sewn")
            self.assertEqual(path["width_px"],8)
            self.assertAlmostEqual(path["ends"][0]["overlap_px"],12,delta=2)
            self.assertTrue(row["fitted"])

    def test_round_course_stays_closed(self):
        row = dict(id="x",form="band",lies="round",courses=[dict(ends=[dict(piece="itself")]*2)])
        arrange([row],Path("."))
        self.assertTrue(row["trunk"])
        self.assertNotIn("courses",row)

    def test_a_free_end_lies_on_what_the_band_runs_over(self):
        with TemporaryDirectory() as folder:
            marks = Path(folder)/"000"
            marks.mkdir()
            x = np.indices((48,160))[1]
            strip = np.zeros((48,160),bool)
            strip[16:24,8:144] = True
            for key,mask in (("n",strip),("a",x<20),("b",(x>30)&~strip),("c",(x>20)&(x<30)&~strip)):
                Image.fromarray((mask*255).astype(np.uint8)).save(marks/(key+".png"))
            for over in (["b"],["c","b"],["body"]):
                with self.subTest(over=over):
                    row = dict(id="n",form="band",over=list(over),lies="hangs",courses=[
                        dict(ends=[dict(piece="free",held="hangs"),dict(piece="a",held="")])])
                    translate_supports([row])
                    arrange([row],Path(folder))
                    path = row["courses"][0]
                    self.assertEqual({e["piece"]:e["held"] for e in path["ends"]},{"free":"hangs","a":""})
                    self.assertTrue(all("xy" in e and "overlap_px" in e for e in path["ends"]))
                    self.assertEqual(next(e for e in path["ends"] if e["piece"]=="free")["overlap_px"],0)
                    self.assertEqual(path.get("over",row.get("over")),"b" if "b" in over else "body")

    def test_a_band_without_marks_is_named_and_the_next_one_is_measured(self):
        with TemporaryDirectory() as folder:
            (Path(folder)/"000").mkdir()
            strip = np.zeros((48,160),np.uint8)
            strip[16:24,8:144] = 255
            for key in ("n","m"):
                Image.fromarray(strip).save(Path(folder)/"000"/(key+".png"))
            rows = [dict(id=key,form="band",over=["body"],courses=[dict(ends=[dict(piece=piece,held="")]*2)])
                    for key,piece in (("n","gone"),("m","free"))]
            translate_supports(rows)
            told = {}
            arrange(rows,Path(folder),told.__setitem__)
            self.assertEqual(list(told),["n"])
            self.assertIn("gone",told["n"])
            self.assertEqual(rows[1]["courses"][0]["width_px"],8)
