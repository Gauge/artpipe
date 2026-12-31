import unittest

import numpy as np

from band_measure import measure


class Measure(unittest.TestCase):
    def test_crossing_has_two_returns_and_one_transverse_course(self):
        front = np.zeros((200,200),bool)
        front[20:72,50:60] = front[20:72,140:150] = True
        front[70:190,40:160] = True
        rear = np.zeros_like(front)
        for y in range(20,120):
            rear[y,30+y:40+y] = rear[y,160-y:170-y] = True
        rear[120:130,35:165] = True
        out = measure({"id":"a","over":["b","body"],"material":"thick leather"},{"000":front,"180":rear})
        self.assertEqual(out["thickness"],.0035)
        self.assertEqual(out["waist_anchor"]["xy"][1],124)
        self.assertEqual(len(out["courses"]),3)
        self.assertEqual([c["over"] for c in out["courses"]],["b"]*3)
        self.assertEqual(out["courses"][-1]["width_px"],10)

    def test_attachment_overlap_measured_on_either_end(self):
        band = np.zeros((120,260),bool)
        band[40:50,10:240] = True
        left = np.zeros_like(band)
        left[:,:20] = True
        right = np.zeros_like(band)
        right[:,220:] = True
        row = {"id":"x","courses":[{"ends":[{"piece":"a"},{"piece":"b"}]}]}
        out = measure(row,{"000":band},attachments={"a":{"000":left},"b":{"000":right}},edge_m=.004)
        course = out["courses"][0]
        self.assertEqual(out["thickness"],.004)
        self.assertEqual(course["width_px"],10)
        self.assertAlmostEqual(course["ends"][0]["overlap_px"],10,delta=2)
        self.assertAlmostEqual(course["ends"][1]["overlap_px"],20,delta=2)
        self.assertNotIn("width_px",row["courses"][0])

    def test_two_views_keep_separate_sewing_records(self):
        y,x = np.indices((180,200))
        front = (abs(x-y-10)<12)&(y>20)&(y<165)
        paths = [{"ends":[{"piece":"a","held":"sewn"},{"piece":"b","held":"tied"}]} for _ in range(2)]
        out = measure(dict(id="x",form="band",over=["base"],courses=paths),
                      {"000":front,"180":front[:,::-1]})
        self.assertEqual([c["view"] for c in out["courses"]],["000","180"])
        for c in out["courses"]:
            self.assertEqual([e["held"] for e in c["ends"]],["sewn","tied"])
            self.assertGreater(c["width_px"],15)
            self.assertTrue(all(e["overlap_unknown"] for e in c["ends"]))


class BandInventoryUsesProperties(unittest.TestCase):
    def test_supports_and_paths_use_wearing_properties_of_arbitrary_labels(self):
        from pathlib import Path
        from band_build import band_labels, shoulder_supports

        rows = [
            {"id": "first", "form": "band", "trunk": True},
            {"id": "second", "form": "band", "crossed": True},
            {"id": "third", "fit_kind": "shoulders"},
            {"id": "fourth", "fit_kind": "wrap"},
        ]
        self.assertEqual(band_labels(rows, {}, None, None), [("second", "crossed"), ("first", "transverse")])
        paths = [Path(key) / "object.glb" for key in ("third", "fourth")]
        self.assertEqual(shoulder_supports(paths, rows), (paths[0],))
