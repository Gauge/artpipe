"""B-rep measurements and mating checks for the precision workbench."""

from dataclasses import dataclass
from math import isfinite, tau, ulp

from build123d import Compound, Plane, Shape, Solid, Vector, Vertex
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError, BRepCheck_Shell
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Line, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus
from OCP.GProp import GProp_GProps
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_OUT, TopAbs_VERTEX
from OCP.collections import List_TopoDS_Shape
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Pnt2d

EPS = 1e-7  # OCCT confusion in millimetres


def bounds(body):
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(body.wrapped, box, False, False)
    limits = box.Get()
    return limits.Xmin, limits.Ymin, limits.Zmin, limits.Xmax, limits.Ymax, limits.Zmax


def exact_volume(body):
    """Adaptive B-rep integration, independent of the face parameterisation and STL."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(body.wrapped, props, Eps=1e-11, OnlyClosed=True)
    return props.Mass()


def boundary_witnesses(body):
    for edge in body.edges():
        for fraction in (0.0, 0.37, 0.73):
            yield edge.position_at(fraction)
    classifier = BRepClass_FaceClassifier()
    for face in body.faces():
        surface = BRepAdaptor_Surface(face.wrapped)
        u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
        for fu in (0.17, 0.5, 0.83):
            for fv in (0.17, 0.5, 0.83):
                u, v = u0 + fu * (u1 - u0), v0 + fv * (v1 - v0)
                classifier.Perform(face.wrapped, gp_Pnt2d(u, v), EPS, True)
                if classifier.State() == TopAbs_IN:
                    yield Vector(surface.Value(u, v))


def geometry_fidelity(original, readback, v0, v1, length_limit, volume_limit, name):
    """Compare analytic material regions, and screen both spline boundaries at CAD witnesses."""
    pair = original, readback
    analytic = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
    if all(BRepAdaptor_Surface(f.wrapped).GetType() in analytic for solid in pair for f in solid.faces()):
        common = Compound(boolean_shape(BRepAlgoAPI_Common, original.wrapped, readback.wrapped))
        shared = sum(map(exact_volume, common.solids()))
        difference = max(0, v0 - shared) + max(0, v1 - shared)
        if difference > volume_limit:
            raise ValueError(f"STEP readback changed {name} geometry by {difference:g} mm³ of symmetric difference")
        return {"method": "two-way material difference", "symmetric_difference_mm3": difference,
                "difference_limit_mm3": volume_limit}

    margin = max(length_limit, *(BRep_Tool.MaxTolerance_s(solid.wrapped, kind)
                                 for solid in pair for kind in (TopAbs_VERTEX, TopAbs_EDGE, TopAbs_FACE)))
    count, observed = 0, 0.0
    for source, target in (pair, pair[::-1]):
        faces = [(face, bounds(face)) for face in target.faces()]
        boundary = Compound(target.shells())
        for point in boundary_witnesses(source):
            vertex = Vertex(*point)
            near = (face for face, extent in faces
                    if all(extent[i] - margin <= x <= extent[i + 3] + margin for i, x in enumerate(point)))
            distance = min((vertex.distance_to(face) for face in near), default=float("inf"))
            if not isfinite(distance) or distance > margin:
                # An optimised bounding box can omit a curved trim at the tolerance scale.
                distance = vertex.distance_to(boundary)
            if not isfinite(distance) or distance > margin:
                raise ValueError(f"STEP readback changed {name} geometry near {tuple(point)} mm "
                                 f"(boundary witness at distance {distance:g} mm)")
            observed = max(observed, distance)
            count += 1
    return {"method": "two-way boundary witnesses", "witnesses": count,
            "max_witness_distance_mm": observed, "distance_limit_mm": margin, "full_equivalence_checked": False}


def closed_solid(shape, name):
    """Accept one valid solid per name, with no stray sheets or edges."""
    if not isinstance(shape, Shape) or shape.wrapped is None:
        raise ValueError(f"{name}: expected one valid closed solid")
    solids = shape.solids()
    if len(solids) != 1 or not BRepCheck_Analyzer(shape.wrapped).IsValid():
        raise ValueError(f"{name}: expected one valid closed solid")
    solid = solids[0]
    for members in ("faces", "edges", "vertices"):
        if set(getattr(shape, members)()) != set(getattr(solid, members)()):
            raise ValueError(f"{name}: geometry outside the named solid")
    if solid.volume <= 0 or any(
        BRepCheck_Shell(shell.wrapped).Closed() != BRepCheck_NoError for shell in solid.shells()
    ):
        raise ValueError(f"{name}: expected a positive volume and closed shells")
    return solid


@dataclass(frozen=True)
class CylinderAt:
    """Select a cylindrical face using a witness on its side, away from other faces."""

    body: str
    point: tuple
    pick_mm: float = 0.01

    def __post_init__(self):
        if len(self.point) != 3 or not all(map(isfinite, self.point)) or not isfinite(self.pick_mm) or self.pick_mm <= 0:
            raise ValueError("cylinder witness needs a finite XYZ point and positive picking distance")

    def find(self, bodies):
        body = bodies[self.body]
        witness = Vertex(*self.point)
        found = []
        for face in body.faces():
            surface = BRepAdaptor_Surface(face.wrapped)
            if surface.GetType() != GeomAbs_Cylinder:
                continue
            distance, _, on_face = witness.distance_to_with_closest_points(face)
            if distance > self.pick_mm:
                continue
            cylinder = surface.Cylinder()
            origin, axis = Vector(cylinder.Location()), Vector(cylinder.Axis().Direction())
            radial = on_face - origin - axis * (on_face - origin).dot(axis)
            bore = face.normal_at(on_face).dot(radial) < 0
            found.append(Cylinder(face, origin, axis, cylinder.Radius(), bore))
        if len(found) != 1:
            raise ValueError(f"{self.body} near {self.point}: expected one cylindrical face, found {len(found)}")
        return found[0]


@dataclass(frozen=True)
class Cylinder:
    face: object
    origin: Vector
    axis: Vector
    radius: float
    bore: bool

    def band(self):
        """Axial limits of a full, uninterrupted cylindrical face."""
        u0, u1, v0, v1 = BRepTools.UVBounds_s(self.face.wrapped)
        if abs(u1 - u0 - tau) > EPS or len(self.face.wires()) != 1:
            raise ValueError("fit requires an uninterrupted 360-degree cylindrical band")
        # On a simple full band each trim is a seam or an end circle in UV.
        for edge in self.face.edges():
            curve = BRepAdaptor_Curve2d(edge.wrapped, self.face.wrapped)
            if curve.GetType() != GeomAbs_Line:
                raise ValueError("fit band needs straight seam and end trims in cylinder coordinates")
            start, end = curve.Value(curve.FirstParameter()), curve.Value(curve.LastParameter())
            along_u = abs(start.Y() - end.Y()) <= EPS
            on_end = min(abs(start.Y() - v0), abs(start.Y() - v1)) <= EPS
            if not (along_u and on_end or abs(start.X() - end.X()) <= EPS and
                    min(abs(start.X() - u0), abs(start.X() - u1)) <= EPS):
                raise ValueError("fit band contains an interior trim")
        return self.origin + self.axis * v0, self.origin + self.axis * v1


def parallel(a, b):
    if a.axis.cross(b.axis).length > 1e-9:
        raise ValueError("cylinder axes are not parallel")
    return (b.origin - a.origin).cross(a.axis).length


def wall(body, point, direction):
    """Length of the material interval containing point along the specified line."""
    if (len(point) != 3 or len(direction) != 3 or not all(map(isfinite, (*point, *direction)))
            or Vector(*direction).length <= EPS):
        raise ValueError("wall probe needs a finite interior point and a nonzero XYZ direction")
    classifier = BRepClass3d_SolidClassifier(body.wrapped, gp_Pnt(*point), EPS)
    if classifier.State() != TopAbs_IN:
        raise ValueError("wall witness must be strictly inside the material")
    lo_x, lo_y, lo_z, hi_x, hi_y, hi_z = bounds(body)
    reach = Vector(hi_x - lo_x, hi_y - lo_y, hi_z - lo_z).length + 1
    cut = IntCurvesFace_ShapeIntersector()
    cut.Load(body.wrapped, EPS)
    cut.Perform(gp_Lin(gp_Pnt(*point), gp_Dir(*direction)), -reach, reach)
    if not cut.IsDone():
        raise ValueError("cannot intersect the wall with the measuring line")
    distances = [cut.WParameter(i) for i in range(1, cut.NbPnt() + 1)]
    before = max((d for d in distances if d < -EPS), default=None)
    after = min((d for d in distances if d > EPS), default=None)
    if before is None or after is None:
        raise ValueError("wall measuring line must exit the material in both directions")
    # Check the neighbouring intervals, including when an exit lies on a seam.
    previous = max((d for d in distances if d < before - EPS), default=-reach)
    following = min((d for d in distances if d > after + EPS), default=reach)
    axis = Vector(*direction).normalized()
    for distance in ((previous + before) / 2, (after + following) / 2):
        outside = Vector(*point) + distance * axis
        classifier.Perform(gp_Pnt(*outside), EPS)
        if classifier.State() != TopAbs_OUT:
            raise ValueError("wall line meets a tangent or boundary; move its witness")
    return after - before


def within(value, limits):
    lo, hi = limits
    rounding = 64 * ulp(max(1.0, abs(lo), abs(hi), abs(value)))
    return lo - rounding <= value <= hi + rounding


def boolean_shape(operation, a, b):
    arguments, tools = List_TopoDS_Shape(), List_TopoDS_Shape()
    arguments.Append(a)
    tools.Append(b)
    cut = operation()
    cut.SetArguments(arguments)
    cut.SetTools(tools)
    cut.SetRunParallel(False)
    cut.Build()
    if not cut.IsDone() or cut.Shape().IsNull():
        raise ValueError("CAD intersection or subtraction failed")
    return cut.Shape()


def fit_geometry(bore, shaft, kind):
    if not bore.bore or shaft.bore:
        raise ValueError("fit requires an internal bore and an external shaft")
    parallel(bore, shaft)
    first, last = bore.band()
    shaft_ends = shaft.band()
    offset = max((point - first).cross(bore.axis).length for point in shaft_ends)
    if offset > EPS:
        raise ValueError(f"fit cylinders are not coaxial (offset {offset:g} mm)")
    a, b = sorted((point - first).dot(bore.axis) for point in shaft_ends)
    start, end = max(a, 0.0), min(b, (last - first).length)
    if end - start <= EPS:
        raise ValueError("fit bands have no axial engagement")
    gap = 2 * (bore.radius - shaft.radius)
    if not fit_sign(kind, gap):
        raise ValueError(f"{kind} fit has wrong sign (hole minus shaft is {gap:g} mm)")
    envelope = None
    if kind == "press":
        plane = Plane(first + bore.axis * start, z_dir=bore.axis)
        outer = Solid.make_cylinder(shaft.radius, end - start, plane)
        inner = Solid.make_cylinder(bore.radius, end - start, plane)
        envelope = closed_solid(Shape.cast(boolean_shape(BRepAlgoAPI_Cut, outer.wrapped, inner.wrapped)),
                                "press-fit annulus")
    return gap, end - start, envelope


def fit_sign(kind, gap):
    if kind == "press":
        return gap < -EPS
    if kind == "clearance":
        return gap > EPS
    return gap >= -EPS
