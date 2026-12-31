"""Check support order, rigid mounts and fixed-height band seating."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import trimesh

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools/artpipe"))
from capabilities.objectfit.wrap_module.reseat import reseat_supported


def support(z):
    return trimesh.Trimesh([[-1.,-1.,z],[1.,-1.,z],[1.,1.,z],[-1.,1.,z]],
                           [[0,1,2],[0,2,3]],process=False)


class ReseatTests(unittest.TestCase):
    def test_rigid_mount_turns_without_altering_distances(self):
        original = support(.2)
        pressed = original.copy()
        matrix = trimesh.transformations.rotation_matrix(.25,[0.,1.,0.])
        matrix[:3,3] = [0.,0.,-.04]
        pressed.apply_transform(matrix)
        pendant = trimesh.creation.box((.04,.06,.008))
        pendant.apply_translation([0.,0.,.216])
        result = reseat_supported({"fixture":pendant},{"cloth":(original,pressed)},
                                  {"fixture":{"kind":"rigid","supports":["cloth"],"clearance":.003}})["fixture"]
        np.testing.assert_allclose(pdist(result.mesh.vertices),pdist(pendant.vertices),atol=1.e-7)
        normal = pressed.face_normals[0]
        gap = (result.mesh.vertices-pressed.vertices[0])@normal
        self.assertAlmostEqual(float(gap.min()),.003,places=6)
        self.assertFalse(np.allclose(result.report["rotation"],np.eye(3)))

    def test_upright_mount_keeps_its_horizontal_axis_level(self):
        original = support(.2)
        pressed = original.copy()
        matrix = trimesh.transformations.euler_matrix(.3,.35,0.)
        pressed.apply_transform(matrix)
        pendant = trimesh.creation.box((.04,.06,.008))
        pendant.apply_translation([0.,0.,.216])
        result = reseat_supported({"fixture":pendant},{"cloth":(original,pressed)},
                                  {"fixture":{"kind":"rigid","supports":["cloth"],
                                              "upright":True}})["fixture"]
        rotation = np.asarray(result.report["rotation"])
        self.assertAlmostEqual(rotation[1,0],0.,places=7)
        np.testing.assert_allclose(rotation[:,2],pressed.face_normals[0],atol=1.e-7)
        np.testing.assert_allclose(pdist(result.mesh.vertices),pdist(pendant.vertices),atol=1.e-7)

    def test_band_preserves_height_and_its_attachment_uses_the_reseated_band(self):
        original = support(.22)
        pressed = support(.19)
        band = trimesh.creation.box((.04,.16,.006))
        band.apply_translation([0.,0.,.233])
        rail = np.array([[0.,y,.233] for y in np.linspace(-.08,.08,12)])
        clasp = trimesh.creation.box((.012,.025,.004))
        clasp.apply_translation([0.,0.,.244])
        result = reseat_supported(
            {"strap":band,"clasp":clasp},{"cloth":(original,pressed)},
            {"clasp":{"kind":"rigid","supports":["strap"],"clearance":.001},
             "strap":{"kind":"band","supports":["cloth"],"rail":rail,"clearance":.003,
                      "axis":[0.,0.,0.]}})
        strap = result["strap"]
        np.testing.assert_allclose(strap.mesh.vertices[:,1],band.vertices[:,1])
        self.assertAlmostEqual(float(strap.mesh.vertices[:,2].min()),.193,places=6)
        self.assertAlmostEqual(float(result["clasp"].mesh.vertices[:,2].min()),
                               float(strap.mesh.vertices[:,2].max())+.001,places=6)


    def test_ordered_band_clears_a_round_support_without_changing_height(self):
        body = trimesh.creation.cylinder(radius=.100,height=.30,sections=64)
        body.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1.,0.,0.]))
        band = trimesh.creation.box((.010,.080,.004))
        band.apply_translation([0.,0.,-.099])
        rail = np.array([[0.,y,-.099] for y in np.linspace(-.04,.04,9)])
        record = {"kind":"band","supports":["cloth"],"ordered_support":"cloth",
                  "axis":[0.,0.,0.],"clearance":.003,"rail":rail}
        result = reseat_supported({"strap":band},{"cloth":(body,body)},{"strap":record})["strap"]
        np.testing.assert_allclose(result.mesh.vertices[:,1],band.vertices[:,1])
        points = result.mesh.vertices
        outer = .100-abs(points[:,0])*np.tan(np.pi/64)
        self.assertGreaterEqual(float((-points[:,2]-outer).min()),.00295)


if __name__ == "__main__":
    unittest.main()
