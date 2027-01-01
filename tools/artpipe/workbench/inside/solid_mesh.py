"""Millimetre STL export and continuous mesh-to-B-rep deviation checks."""

from collections import Counter
from math import cos, isfinite, pi, tau
import struct

import numpy as np
from build123d import Compound, Vertex
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools
from OCP.GeomAbs import (GeomAbs_BSplineCurve, GeomAbs_Circle, GeomAbs_Cylinder, GeomAbs_Line,
                         GeomAbs_Plane, GeomAbs_Sphere)
from OCP.IMeshTools import IMeshTools_Parameters
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt2d

from assemble import arrays
from mesh_intersections import intersections
from mesh_topology import closed_edges
from solid_geometry import EPS

MAX_DISTANCE_QUERIES = 80_000
MAX_SURFACE_WITNESSES = 400_000


def coordinates(point):
    return point.X(), point.Y(), point.Z()


def perimeter(face, poly, location, triangles):
    """Verify the triangulated face boundary uses the CAD edge polygons, seams included."""
    boundary = Counter(tuple(sorted((a, b))) for triangle in triangles
                       for a, b in zip(triangle, np.roll(triangle, -1)))
    expected = set()
    edges = []
    explorer = TopExp_Explorer(face.wrapped, TopAbs_EDGE)
    while explorer.More():
        edge = TopoDS.Edge(explorer.Current())
        explorer.Next()
        polygon = BRep_Tool.PolygonOnTriangulation_s(edge, poly, location)
        if polygon is None or not polygon.HasParameters() or polygon.NbNodes() < 2:
            return None
        nodes = [polygon.Node(i) - 1 for i in range(1, polygon.NbNodes() + 1)]
        params = [polygon.Parameter(i) for i in range(1, polygon.NbNodes() + 1)]
        expected.update(tuple(sorted(pair)) for pair in zip(nodes, nodes[1:]))
        edges.append((edge, nodes, params))
    if expected != {pair for pair, count in boundary.items() if count == 1}:
        return None
    return edges


def planar_bound(surface, points, edges):
    plane = surface.Plane()
    normal = coordinates(plane.Axis().Direction())
    flat = np.max(np.abs((points - coordinates(plane.Location())) @ normal))
    trim = 0.0
    for edge, nodes, params in edges:
        curve = BRepAdaptor_Curve(edge)
        kind = curve.GetType()
        if kind not in (GeomAbs_Line, GeomAbs_Circle):
            return None
        step = max(abs(b - a) for a, b in zip(params, params[1:]))
        if kind == GeomAbs_Circle and step > np.pi:
            return None
        sagitta = curve.Circle().Radius() * (1 - cos(step / 2)) if kind == GeomAbs_Circle else 0.0
        error = np.linalg.norm(points[nodes] - [coordinates(curve.Value(p)) for p in params], axis=1).max()
        trim = max(trim, sagitta + error)
    # Moving the polygonal trims to their exact curves by at most trim preserves
    # winding outside that neighbourhood. There, the projected triangles are in the face.
    return float(flat + trim)


def cylindrical_bound(face, surface, poly, points, triangles, edges):
    if not poly.HasUVNodes():
        return None
    uv = np.array([(poly.UVNode(i).X(), poly.UVNode(i).Y()) for i in range(1, poly.NbNodes() + 1)])
    radius = surface.Cylinder().Radius()
    trim_error = 0.0
    for edge, nodes, params in edges:
        curve = BRepAdaptor_Curve2d(edge, face.wrapped)
        kind = curve.GetType()
        linear_spline = kind == GeomAbs_BSplineCurve and curve.BSpline().NbPoles() == 2
        if kind != GeomAbs_Line and not linear_spline:
            return None
        # UV chords of these edges are exact, including the two sides of a seam.
        curve_uv = np.array([(point.X(), point.Y()) for point in map(curve.Value, params)])
        # STEP readers may choose the other periodic copy of a seam p-curve.
        curve_uv[:, 0] += tau * round((uv[nodes[0], 0] - curve_uv[0, 0]) / tau)
        difference = np.abs(uv[nodes] - curve_uv)
        if difference.max() > 1e-10:
            return None
        trim_error = max(trim_error, (difference[:, 0] * radius + difference[:, 1]).max())
    exact = [coordinates(surface.Value(u, v)) for u, v in uv]
    error = np.linalg.norm(points - exact, axis=1).max()
    span = np.ptp(uv[triangles, 0], axis=1).max()
    # Linear interpolation of a cylinder point in UV has error at most
    # half the second derivative bound (radius) times the variance of U.
    return float(error + radius * span**2 / 8 + trim_error)


def full_sphere(face):
    surface = BRepAdaptor_Surface(face.wrapped)
    if surface.GetType() != GeomAbs_Sphere or len(face.wires()) != 1:
        return None
    sphere = surface.Sphere()
    u0, u1, v0, v1 = BRepTools.UVBounds_s(face.wrapped)
    area = 4 * pi * sphere.Radius() ** 2
    if abs(u1 - u0 - tau) <= EPS and abs(v1 - v0 - pi) <= EPS and abs(area - face.area) <= area * 1e-9:
        return sphere
    return None


def spherical_bound(sphere, triangles):
    radial = triangles - coordinates(sphere.Location())
    center = radial.mean(axis=1)
    lengths = np.linalg.norm(center, axis=1)
    unit = np.divide(center, lengths[:, None], out=np.zeros_like(center), where=lengths[:, None] > 0)
    # A radial supporting plane gives a lower radius for every convex
    # combination of the vertices. The largest vertex radius is an upper bound.
    low = max(0, np.einsum("ijk,ik->ij", radial, unit).min())
    high = np.linalg.norm(radial, axis=2).max()
    return float(max(sphere.Radius() - low, high - sphere.Radius()))


def facet_groups(solid, limit, *, witnesses=False, mesh_hint=None):
    BRepTools.Clean_s(solid.wrapped)
    if mesh_hint is None:
        mesh = BRepMesh_IncrementalMesh(solid.wrapped, limit / 8, False, 0.1, False)
    else:
        chord, angle, minimum = mesh_hint
        if not all(isfinite(x) and x > 0 for x in (chord, angle, minimum)) or angle >= 3.14:
            raise ValueError("mesh_hint needs positive chord mm, angle radians below pi, and minimum edge mm")
        params = IMeshTools_Parameters()
        params.Deflection = params.DeflectionInterior = chord
        params.Angle = params.AngleInterior = angle
        params.MinSize = minimum
        params.InParallel = False
        mesh = BRepMesh_IncrementalMesh(solid.wrapped, params)
    if not mesh.IsDone():
        raise ValueError("CAD tessellation failed")
    for face in solid.faces():
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face.wrapped, location)
        if poly is None or not poly.NbTriangles():
            raise ValueError("CAD tessellation omitted a face")
        trsf = location.Transformation()
        points = np.array([coordinates(poly.Node(i).Transformed(trsf)) for i in range(1, poly.NbNodes() + 1)])
        triangles = np.array([poly.Triangle(i).Get() for i in range(1, poly.NbTriangles() + 1)]) - 1
        if face.wrapped.Orientation() == TopAbs_REVERSED:
            triangles = triangles[:, [0, 2, 1]]
        surface = BRepAdaptor_Surface(face.wrapped)
        kind, bound = surface.GetType(), None
        if kind == GeomAbs_Sphere and (sphere := full_sphere(face)) is not None:
            bound = spherical_bound(sphere, points[triangles])
        if kind in (GeomAbs_Plane, GeomAbs_Cylinder):
            edges = perimeter(face, poly, location, triangles)
            if edges is not None and kind == GeomAbs_Plane:
                bound = planar_bound(surface, points, edges)
            if edges is not None and kind == GeomAbs_Cylinder:
                bound = cylindrical_bound(face, surface, poly, points, triangles, edges)
        if witnesses:
            uv = None
            if poly.HasUVNodes():
                uv = np.array([poly.UVNode(i).Coord() for i in range(1, poly.NbNodes() + 1)])[triangles]
            yield points[triangles], bound, face, uv
        else:
            yield points[triangles], bound


def write_stl(path, triangles):
    facets = np.zeros(len(triangles), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    facets["v"] = triangles
    if not np.isfinite(facets["v"]).all():
        raise ValueError("STL requires finite float32 coordinates")
    a, b, c = facets["v"].astype(float).transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normal, axis=1)
    if np.any(lengths == 0):
        raise ValueError("STL has degenerate triangles after float32 rounding")
    facets["n"] = normal / lengths[:, None]
    with path.open("wb") as out:
        out.write(b"Artpipe solid | millimetres".ljust(80, b"\0"))
        out.write(struct.pack("<I", len(triangles)))
        out.write(facets.tobytes())


def check_mesh(triangles):
    """Weld by the serialized coordinates and check oriented edges and vertex fans."""
    points, indices = np.unique(triangles.reshape(-1, 3), return_inverse=True, axis=0)
    faces = indices.reshape(-1, 3)
    closed_edges(faces, len(points))
    if np.any(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                     triangles[:, 2] - triangles[:, 0]), axis=1) == 0):
        raise ValueError("STL has a collinear triangle")
    if hit := next(intersections(triangles, faces, EPS), None):
        i, j, _ = hit
        raise ValueError(f"intersecting STL triangles {i} and {j}")
    a, b, c = (triangles - points[0]).transpose(1, 0, 2)
    volume = float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)
    if volume <= 0:
        raise ValueError("STL has no positive oriented volume")
    return volume


def check_deviation(groups, exact, triangles, limit, *, source_faces=None):
    boundary = Compound(exact.shells())  # distance to the material boundary, including cavities
    tolerance = max(BRep_Tool.MaxTolerance_s(exact.wrapped, kind) for kind in (TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX))
    margin = max(EPS, tolerance)
    queries, witnesses, sampled, upper, adaptive, offset = 0, 0, 0.0, 0.0, 0, 0

    def distance(point, face):
        nonlocal queries, sampled
        if queries >= MAX_DISTANCE_QUERIES:
            raise ValueError(f"could not certify STL deviation within {limit:g} mm (distance query limit)")
        queries += 1
        vertex = Vertex(*point)
        measured = (face if face is not None else boundary).distance_to(vertex)
        if face is not None and measured + margin > limit:
            measured = boundary.distance_to(vertex)
        if not isfinite(measured) or measured < 0:
            raise ValueError("CAD returned an invalid distance to the exact boundary")
        sampled = max(sampled, measured)
        if measured + margin > limit:
            raise ValueError(f"STL sample deviation {measured:g} mm exceeds the {limit:g} mm budget including CAD tolerance")
        return measured + margin

    for group_index, (original, bound) in enumerate(groups):
        face, uv = source_faces[group_index] if source_faces is not None else (None, None)
        read = triangles[offset:offset + len(original)]
        offset += len(original)
        rounding = np.linalg.norm(original - read, axis=2).max()
        if bound is not None and bound + rounding + margin <= limit:
            centers = read.mean(axis=1)
            sphere = full_sphere(face) if face is not None else None
            if sphere is not None:
                observed = np.abs(np.linalg.norm(centers - coordinates(sphere.Location()), axis=1) - sphere.Radius()).max()
                if observed + margin > limit:
                    raise ValueError(f"STL sphere sample deviation {observed:g} mm exceeds the {limit:g} mm budget")
                sampled = max(sampled, float(observed))
            else:
                for center in centers:
                    distance(center, face)
            upper = max(upper, bound + rounding + margin)
            continue
        adaptive += len(read)
        # The UV centroid can supply a point on the exact trimmed face. Its
        # distance is an upper bound even when it is not the closest point.
        surface = BRepAdaptor_Surface(face.wrapped) if face is not None and uv is not None else None
        classifier = BRepClass_FaceClassifier() if surface is not None else None
        todo = list(zip(read, uv)) if uv is not None else [(triangle, None) for triangle in read]
        while todo:
            triangle, params = todo.pop()
            center = triangle.mean(axis=0)
            measured = None
            if params is not None:
                if witnesses >= MAX_SURFACE_WITNESSES:
                    raise ValueError(f"could not certify STL deviation within {limit:g} mm (surface witness limit)")
                witnesses += 1
                u, v = params.mean(axis=0)
                classifier.Perform(face.wrapped, gp_Pnt2d(u, v), EPS, True)
                if classifier.State() in (TopAbs_IN, TopAbs_ON):
                    measured = np.linalg.norm(center - coordinates(surface.Value(u, v))) + margin
            if measured is None or measured > limit:
                measured = distance(center, face)
            # Distance to a closed set is 1-Lipschitz. The farthest point from
            # this center in the subtriangle is one of its three vertices.
            cover = measured + np.linalg.norm(triangle - center, axis=1).max()
            if cover <= limit:
                upper = max(upper, cover)
                continue
            # Bisect the longest edge so thin triangles do not spawn four
            # children at every level. Subdivide the matching UV triangle too.
            i = int(np.argmax(np.linalg.norm(triangle - np.roll(triangle, -1, axis=0), axis=1)))
            a, b, c = np.roll(triangle, -i, axis=0)
            midpoint = (a + b) / 2
            first = second = None
            if params is not None:
                p, q, r = np.roll(params, -i, axis=0)
                uv_mid = (p + q) / 2
                first, second = np.array((p, uv_mid, r)), np.array((uv_mid, q, r))
            todo.extend(((np.array((a, midpoint, c)), first), (np.array((midpoint, b, c)), second)))
    return {"surface_bound_mm": float(upper), "max_sample_mm": sampled, "distance_queries": queries,
            "surface_witnesses": witnesses, "adaptive_triangles": adaptive, "cad_tolerance_mm": margin}


def export_checked(path, exact, limit, *, mesh_hint=None):
    groups, serialized, sources = [], [], []
    # Periodic seams and pole nodes can differ by kernel roundoff. Snap below
    # CAD confusion and account for the displacement in the surface check.
    grid = min(EPS, limit / 64)
    for original, bound, face, uv in facet_groups(exact, limit, witnesses=True, mesh_hint=mesh_hint):
        snapped = (np.rint(original / grid) * grid).astype("<f4")
        a, b, c = snapped.transpose(1, 0, 2)
        distinct = np.any(a != b, axis=1) & np.any(b != c, axis=1) & np.any(c != a, axis=1)
        if not distinct.any():
            raise ValueError("STL rounding collapsed a CAD face")
        groups.append((original[distinct], bound))
        sources.append((face, uv[distinct] if uv is not None else None))
        serialized.append(snapped[distinct])
    expected = np.concatenate(serialized)
    write_stl(path, expected)
    vertices, faces = arrays(path)
    triangles = vertices[faces]
    if triangles.shape != expected.shape or not np.array_equal(triangles, expected):
        raise ValueError("STL readback changed the triangle data")
    volume = check_mesh(triangles)
    return {"triangles": len(triangles), "closed": True, "mesh_volume_mm3": volume,
            **check_deviation(groups, exact, triangles, limit, source_faces=sources)}
