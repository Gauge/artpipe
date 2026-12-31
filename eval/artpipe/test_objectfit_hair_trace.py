"""Automatic guide extraction uses masks in registered drawing pixels."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from capabilities.objectfit import character, hair_trace
from capabilities.objectfit.hair_confirm import parse_answer
from capabilities.objectfit.hair_coverage import coverage, coverage_review
from capabilities.objectfit.hair_comb import comb_field, geodesic_flow, strand_field
from capabilities.objectfit.hair_surface import anatomical_ears, rear_ear_clearance
from capabilities.objectfit.long_hair import flat_strands, seat_nape_tip, tail_tip_width


class HairTrace(unittest.TestCase):
    def test_mask_skeleton_has_measured_width_and_tip(self):
        image = Image.new("1", (120, 120))
        draw = ImageDraw.Draw(image)
        draw.polygon([(37,20),(52,20),(57,58),(68,96),(55,108),(45,80),(39,60)],fill=1)
        path = hair_trace.medial_path(np.asarray(image), [45,20])
        self.assertEqual(len(hair_trace.samples(path)),9)
        self.assertEqual(path[-1,1],108)
        self.assertGreater(path[len(path)//2,2],4)

    def test_staged_auto_overrides_authored_guides_and_copies_ears(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            marks = root/"2-layers/hair"
            ear_dir = root/"3-base/labels/135"
            for p in (marks,ear_dir,root/"1-sheet",root/"5-rig"):
                p.mkdir(parents=True)
            angles = ("000","090","135","180","270")
            cam = {"image_size":[120,120],"views":{a:{"turn":int(a)} for a in angles}}
            (root/"1-sheet/camera.json").write_text(json.dumps(cam))
            (root/"5-rig/rig.glb").touch()
            (marks/"line.json").write_text('{"sentinel":true}')
            for angle in angles:
                shape = Image.new("RGBA",(120,120))
                ImageDraw.Draw(shape).ellipse((31,24,89,75), fill=(132,121,115,255))
                shape.save(marks/f"object_{angle}.png")
            ear = Image.new("L",(120,120))
            ImageDraw.Draw(ear).ellipse((41,57,49,66),fill=255)
            ear.save(ear_dir/"ear.png")
            inventory = root/"2-layers/step.json"
            layers = [{"id":"hair","form":"hair","hair_guides":"auto"}]
            inventory.write_text(json.dumps({"layers":layers}))
            answer = {"answer":{"kind":"cap","plaits":0}}
            with patch("paths.code_root",root), patch.object(hair_trace,"local_confirmation",return_value=answer) as confirm:
                _,path,objects,_ = character.staged(inventory,root)
                character.staged(inventory,root)
            confirm.assert_called_once()
            guide = objects[0]["line"]
            self.assertNotIn("sentinel",guide)
            self.assertEqual(guide["trace_kind"],"cap")
            self.assertIn("135",guide["ear_outlines"])
            self.assertIn("000",guide["part"])
            copied = path.parent/"hair-trace"/"ear_135.png"
            np.testing.assert_array_equal(np.asarray(ear),np.asarray(Image.open(copied)))
            self.assertEqual(set(json.loads(path.read_text())["pieces"]["hair"]["masks"]),
                             {"000","090","135","180","270"})

    def test_coverage_counts_only_hair_visible_in_the_depth_buffer(self):
        cam = {"image_size":[80,80],"distance_m":3.,"height_m":0.,"views":{
            "000":{"turn":0.,"tilt_down_degrees":0.,"focal_pixels":120.,"axis_column":40.,"middle_row":40.}}}
        skin = trimesh.creation.box(extents=(1.,1.,.12))
        piece = trimesh.creation.box(extents=(.35,.35,.02))
        piece.apply_translation([0.,0.,.08])
        label = np.zeros((80,80),bool)
        label[34:47,34:47] = True
        proof = coverage(skin,{"cap":piece},cam,{"000":{"hair":label,"face":label}})
        self.assertEqual(proof["000"]["hair"]["hair_percent"],100)
        self.assertFalse(proof["000"]["face"]["pass"])
        piece.apply_translation([0.,0.,-.16])
        proof = coverage(skin,{"cap":piece},cam,{"000":{"hair":label}})
        self.assertEqual(proof["000"]["hair"]["hair_percent"],0)
        self.assertEqual(proof["000"]["hair"]["unrendered_percent"],0)

    def test_registered_base_ids_carry_the_ear_regions_between_heads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root/"model.npz"
            body = root/"body.npz"
            np.savez(model,points=[[1,0,0],[0,1,0],[0,0,1]],base_ids=[9,3,7],
                     region=["ear_l","skin","ear_r"])
            np.savez(body,points=[[.5,0,0],[0,0,.5],[0,.5,0]],base_ids=[9,7,3])
            np.testing.assert_array_equal(anatomical_ears(body,model),[[.5,0,0],[0,0,.5]])
            self.assertIsNone(anatomical_ears(body))

    def test_rear_ear_clearance_protects_pinna_projection_and_spares_the_face(self):
        y,z = np.meshgrid(np.linspace(1.60,1.65,12),np.linspace(-.13,-.11,7))
        ear = np.c_[np.full(y.size,.082),y.ravel(),z.ravel()]
        probe = np.array([[.086,1.625,-.15],[.075,1.625,-.15],[.086,1.625,-.10]])
        margin = rear_ear_clearance(probe,ear)
        self.assertLess(margin[0],0.)
        self.assertGreater(margin[1],0.)
        self.assertTrue(np.isinf(margin[2]))

    def test_comb_field_converges_without_changing_meridian(self):
        azimuth = np.linspace(0.,2.*np.pi,36,endpoint=False)
        latitude = np.array([.28,.63,1.,1.57,2.14,2.51,2.86])
        a,b = np.meshgrid(azimuth,latitude)
        points = np.column_stack(((np.sin(b)*np.cos(a)).ravel(),
                                  (np.sin(b)*np.sin(a)).ravel(),np.cos(b).ravel()))
        longitude,along,flow = comb_field(points,points,np.array([0.,0.,1.]))
        angles = np.exp(2j*np.pi*longitude.reshape(a.shape))
        np.testing.assert_allclose(angles, np.broadcast_to(angles[0],a.shape),atol=1.e-7)
        np.testing.assert_allclose(np.einsum("ij,ij->i",points,flow),0.,atol=1.e-7)
        pigment,relief = strand_field(longitude,along)
        self.assertGreater(np.ptp(pigment),.40)
        self.assertTrue(np.all((relief>=0.)&(relief<=1.)))

    def test_label_review_checks_each_view_and_the_mean_independently(self):
        scores = {"000":{"hair":{"hair_percent":92.,"pass":True}},
                  "090":{"hair":{"hair_percent":99.,"pass":True}},
                  "180":{"hair":{"hair_percent":99.,"pass":True},
                         "negative":{"hair_percent":7.,"pass":False}}}
        review = coverage_review(scores)
        self.assertEqual(review["mean_hair_percent"],96.67)
        self.assertEqual(review["retry"],["180/negative"])
        del scores["090"]
        scores["180"]["hair"]["hair_percent"] = 95.
        self.assertIn("mean/hair",coverage_review(scores)["retry"])

    def test_geodesic_comb_flows_down_surface_distance_to_tie(self):
        cap = trimesh.creation.icosphere(subdivisions=3,radius=.10)
        tie = np.array([.014,.027,.105])
        distance,flow,seed = geodesic_flow(cap.vertices,cap.faces,cap.vertex_normals,tie)
        target = cap.vertices[np.argmin(np.linalg.norm(cap.vertices-tie,axis=1))]
        along = cap.vertices @ (target/.10)
        middle = (along>-.079)&(along<.078)
        tangent = target/.10-cap.vertex_normals*(cap.vertex_normals@target/.10)[:,None]
        cosine = np.sum(flow[middle]*tangent[middle],axis=1)/np.linalg.norm(tangent[middle],axis=1)
        self.assertGreater(np.quantile(cosine,.05),.90)
        self.assertAlmostEqual(float(distance.min()),0.)
        self.assertEqual(float(distance[seed]),0.)

    def test_nape_tip_chooses_the_shoulder_instead_of_air(self):
        cloth = trimesh.creation.box(extents=(.30,.04,.18))
        root = np.array([.075,.13,-.01])
        tip = np.array([.115,.055,.025])
        end = seat_nape_tip(root,tip,np.array([0.,.04,0.]),1,[cloth])
        self.assertAlmostEqual(end[1],cloth.bounds[1,1]+.006)
        self.assertLess(abs(end[0]-tip[0]),.013)
        self.assertGreater(end[0],root[0])

    def test_tail_tip_width_survives_silhouette_narrowing(self):
        phase = np.linspace(0.,1.,11)
        rail = np.c_[np.zeros(len(phase)),-.20*phase,np.zeros(len(phase))]
        radius = np.full((len(phase),2),.006)
        strands = flat_strands(rail,radius,phase,np.array([80,80,80]),np.array([160,160,160]),
                               np.full((16,16),.5),lanes=4)
        mesh = trimesh.util.concatenate([strand for strand,_ in strands])
        self.assertEqual(tail_tip_width(mesh,strands),3.)
        points = mesh.vertices.reshape(-1,4,3)
        lower = np.concatenate([t[::4]>=2./3 for _,t in strands])
        self.assertTrue(np.all(abs(points[lower,3,0]-points[lower,1,0]) >= .003-1.e-9))

    def test_unrecognized_confirmation_cannot_override_the_geometry(self):
        self.assertIsNone(parse_answer('{"kind":"plaited","plaits":"two"}'))
        self.assertEqual(parse_answer('{"kind":"plaited","plaits":2}'),{"kind":"plaited","plaits":2})
