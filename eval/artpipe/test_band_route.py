import unittest
import numpy as np
import trimesh

from band_route import Surface, anchor, route, solid


class SurfaceBands(unittest.TestCase):
    def test_end_width_and_sewn_overlap(self):
        vertices = np.array([(x,y,0.) for y in np.linspace(-.1,.1,9) for x in np.linspace(-.2,.2,17)])
        faces = [[n,n+1,n+18,n+17] for n in range(136) if n%17<16]
        surface = Surface(trimesh.Trimesh(vertices,faces,process=False))
        marks = np.array([[-.15,0.,0.],[.15,0.,0.]])
        line = route(surface,marks,.04,[.01,.005])
        mesh,_ = solid(surface,line,.04)
        self.assertTrue(mesh.is_watertight)
        rows = mesh.vertices.reshape(-1,28,3)
        np.testing.assert_allclose(rows[[0,-1]].mean(1),[[-.16,0,0],[.155,0,0]],atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(rows[:,0]-rows[:,13],axis=1),.04,atol=1.e-6)

    def test_near_wall_owns_mark(self):
        mesh = trimesh.creation.box(extents=[.7,.5,.3])
        camera = dict(views={"0":dict(turn=0,focal_pixels=400,axis_column=128)},distance_m=2.,height_m=0.,middle_row=128)
        point,_ = anchor(mesh,camera,dict(view="000",xy=[128,128]))
        np.testing.assert_allclose(point,[0,0,.15],atol=1.e-6)

    def test_cannot_bridge_disconnected_shells(self):
        mesh = trimesh.creation.icosphere(radius=.1,subdivisions=2)
        surface = Surface(mesh+mesh.copy().apply_translation([.5,0,0]))
        with self.assertRaisesRegex(ValueError,"disconnected"):
            route(surface,[[.1,0,0],[.4,0,0]],.025,[0,0])

    def test_twist_is_limited_after_seating(self):
        from band_tension import frames, audit, stretch
        width = .04
        d = np.linspace(0,.4,61)
        path = np.column_stack([d,d*0,d*0+.0015])
        angle = np.sin(30*d)
        normal = np.column_stack([d*0,np.sin(angle),np.cos(angle)])
        axis,n = frames(path,normal,width)
        mesh = trimesh.Trimesh(np.zeros((28*len(d),3)),[[0,1,28]],process=False)
        stretch(mesh,path,axis,n,np.full(len(d),width))
        surface = Surface(trimesh.creation.box(extents=[1,1,.1]).apply_translation([0,0,-.05]))
        result = audit(mesh,surface,False)
        self.assertLessEqual(result["twist_deg_per_width"],5)
        self.assertEqual(len(result["inner_gap_mm"]),len(path))

    def test_continuous_loop_with_separate_inner_wall(self):
        from band_route import ring
        from band_tension import audit, stretch, seat
        shell = trimesh.creation.cylinder(radius=.1,height=.2,sections=48)
        shell.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
        surface = Surface(shell)
        line = ring(surface,np.array([0,0,.1]),.025)
        mesh,_ = solid(surface,line,.025,closed=True)
        normal = line/np.linalg.norm(line,axis=1)[:,None]
        line = seat(surface,line,normal,.025,closed=True)
        stretch(mesh,line,np.tile([0,1,0],(len(line),1)),normal,np.full(len(line),.025))
        self.assertTrue(mesh.is_watertight)
        self.assertEqual(mesh.euler_number,0)
        result = audit(mesh,surface,True)
        np.testing.assert_allclose(result["inner_gap_mm"],1.5,atol=.2)

    def test_ends_tuck_without_narrowing_or_twisting(self):
        from band_tension import audit, stretch, underpass
        surface = Surface(trimesh.creation.box(extents=[1,1,.1]).apply_translation([0,0,-.05]))
        width = .04
        d = np.linspace(.3,0,45)
        path = np.column_stack([d*.3,d,d*0+.0015])
        mesh,_ = solid(surface,path,width)
        normal = np.tile([0.,0.,1.],(len(path),1))
        axis = np.tile(np.array([-1.,.3,0.])/np.hypot(1,.3),(len(path),1))
        stretch(mesh,path,axis,normal,np.full(len(path),width))
        ring = np.array([[0.,0.,.003]])
        self.assertEqual(underpass(mesh,width,ring,normal[:1]),0)
        rows = mesh.vertices.reshape(-1,28,3)
        self.assertAlmostEqual(rows[-1,:,2].mean(),-.004,delta=.0005)
        np.testing.assert_allclose(np.linalg.norm(rows[:,13]-rows[:,0],axis=1),width)
        self.assertLessEqual(audit(mesh,surface,False)["twist_deg_per_width"],5)

    def test_depth_adjustment_preserves_sewn_projection(self):
        from band_tension import finish_contact, stretch, audit
        from band_surface import project
        mesh = trimesh.creation.box(extents=[1,1,.1]).apply_translation([0,0,-.05])
        surface = Surface(mesh)
        d = np.linspace(.1,0,21)
        path = np.column_stack([d*.3,d,d*0+.004])
        solid_mesh,_ = solid(surface,path,.04)
        normal = np.tile([0.,0.,1.],(len(path),1))
        axis = np.tile(np.array([-1.,.3,0.])/np.hypot(1,.3),(len(path),1))
        stretch(solid_mesh,path,axis,normal,np.full(len(path),.04))
        camera = dict(views={"0":dict(turn=0,focal_pixels=400,axis_column=128)},distance_m=2.,height_m=0.,middle_row=128)
        contacts = finish_contact(solid_mesh,surface,.04,[],{-1:"000"},camera)
        inner = solid_mesh.vertices.reshape(-1,28,3)[:,:14].mean(1)
        np.testing.assert_allclose(project(path,camera,"000")[0],project(inner,camera,"000")[0],atol=.001)
        gaps = audit(solid_mesh,surface,False)["inner_gap_mm"]
        self.assertAlmostEqual(gaps[0],1.5,delta=.1)
        self.assertIn(len(d)-1,contacts)
