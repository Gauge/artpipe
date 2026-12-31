"""The dressed copy may take up small contacts but must keep visible skin."""
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/artpipe"))
from capabilities.objectfit.hidden_skin import covered, relief


def camera():
    return dict(height_m=0, distance_m=4, middle_row=200, views={
        str(a): dict(turn=a, axis_column=200, tilt_down_degrees=0, focal_pixels=2000)
        for a in range(0,360,45)})


class HiddenSkin(unittest.TestCase):
    def test_requires_all_views(self):
        box = trimesh.creation.box(extents=[.1,.2,.1])
        points = np.array([[0.,0.,0.], [.07,0.,0.]])
        views = camera()
        self.assertEqual(covered(points, box, views).tolist(), [True,False])
        del views["views"]["90"]
        self.assertFalse(covered(points,box,views).any())

    def test_clearance_is_capped_shared_and_protects_both_ends(self):
        body = trimesh.creation.icosphere(subdivisions=3, radius=.1)
        source = body.vertices.copy()
        # A recess below the outer rim leaves a concealed contact.
        shell = trimesh.creation.icosphere(subdivisions=3, radius=.12)
        shell.vertices[(shell.vertices[:,2]>.10)] *= .74
        pieces = {label:(shell,[0,1,0],True) for label in ("first","second")}
        changes, report = relief(body,pieces,camera())
        self.assertTrue(report["first"]["body_review"])
        self.assertGreater(len(changes),0)
        self.assertTrue((np.abs(changes[:,1])<=.09).all())
        self.assertLessEqual(np.linalg.norm(changes[:,3:],axis=1).max(),.005000001)
        np.testing.assert_array_equal(source,body.vertices)
