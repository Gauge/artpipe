"""Geometry fixtures for a fitted outer layer pressing the cloth below it."""

import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.wrap_module.press import collar_foot, press_under


def flat_patch(x,y,z):
    points = np.array([[a,b,z] for b in y for a in x])
    faces = []
    for row in range(len(y)-1):
        for col in range(len(x)-1):
            a = row*len(x)+col
            b = a+len(x)
            faces.extend(((a,a+1,b),(a+1,b+1,b)))
    return trimesh.Trimesh(points,faces,process=False)


def sleeve(radius, heights):
    angles = np.linspace(0.,2.*np.pi,64,endpoint=False)
    points = np.array([[radius*np.cos(angle),radius*np.sin(angle),z]
                       for z in heights for angle in angles])
    faces = []
    for row in range(len(heights)-1):
        for i in range(len(angles)):
            a,b = row*64+i,row*64+(i+1)%64
            faces.extend(((a,b,a+64),(b,b+64,a+64)))
    return trimesh.Trimesh(points,faces,process=False)


class PressUnderTests(unittest.TestCase):
    def test_standing_collar_above_rim_is_not_pressed(self):
        collar = flat_patch([-.04,.04],[.985,.996,1.,1.015],.01)
        rim = np.array([[-.04,1.,.01],[.04,1.,.01]])
        weights = collar_foot(rim,collar).reshape(-1,2)
        np.testing.assert_allclose(weights[:,0],[1.,.5,0.,0.])
        np.testing.assert_allclose(weights[:,0],weights[:,1])

    def test_flat_plate_leaves_a_pressed_overlap_and_preserves_uv(self):
        skin = flat_patch([-.2,.2],[-.2,.2],0.)
        plate = flat_patch([-.05,.05],[-.05,.05],.020)
        cloth = flat_patch(np.arange(-.13,.131,.01),[-.005,.005],.031)
        uv = cloth.vertices[:,:2].copy()
        cloth.visual = trimesh.visual.TextureVisuals(uv=uv)
        result,stats = press_under(cloth,plate,skin)
        x = cloth.vertices[:,0]
        deck = np.abs(x)<.061
        np.testing.assert_allclose(result.vertices[deck,2],.017,atol=1.e-7)
        np.testing.assert_allclose(result.vertices[np.abs(x)>.125,2],.031,atol=1.e-7)
        np.testing.assert_allclose(result.vertices[:,:2],cloth.vertices[:,:2])
        np.testing.assert_array_equal(result.visual.uv,uv)
        np.testing.assert_array_equal(result.faces,cloth.faces)
        self.assertEqual(stats["skin_limited"],0)

    def test_fixed_shell_presses_shallow_body_crossings_to_the_inner_wall(self):
        plate = trimesh.creation.box((.30,.20,.002))
        plate.apply_translation([0.,0.,.021])
        body = trimesh.util.concatenate([
            flat_patch([-.12,-.10],[-.02,.02],.026),
            flat_patch([-.05,-.03],[-.02,.02],.036),
            flat_patch([.03,.05],[-.02,.02],.015),
            flat_patch([.10,.12],[-.02,.02],.026),
        ])
        keep = body.vertices[:,0]>.09
        measurements = {}
        result, report = press_under(body,plate,body,max_penetration=.010,
                                     gap=.001,protected=keep,metrology=measurements)
        np.testing.assert_allclose(result.vertices[:4,2],.019,atol=1.e-8)
        np.testing.assert_allclose(result.vertices[4:],body.vertices[4:])
        self.assertEqual(report["over_limit_vertices"],4)
        self.assertEqual(report["protected_vertices"],4)
        self.assertAlmostEqual(report["maximum_crossing_mm"],14.)
        np.testing.assert_array_equal(result.faces,body.faces)

    def test_round_plate_is_skin_limited_when_the_space_is_too_small(self):
        skin = sleeve(.10,[-.20,-.10,0.,.10,.20])
        plate = sleeve(.104,[-.06,0.,.06])
        cloth = sleeve(.13,[-.02,0.,.02])
        result,stats = press_under(cloth,plate,skin)
        radii = np.linalg.norm(result.vertices[:,:2],axis=1)
        np.testing.assert_allclose(radii,.102,atol=1.e-4)
        np.testing.assert_allclose(result.vertices[:,2],cloth.vertices[:,2],atol=1.e-7)
        self.assertEqual(stats["skin_limited"],len(cloth.vertices))


if __name__ == "__main__":
    unittest.main()
