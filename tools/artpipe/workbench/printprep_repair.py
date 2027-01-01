"""Resolve folded triangle skins without smoothing retained source facets."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import manifold3d as mf
import numpy as np
import trimesh

from workbench.printprep_geometry import EPS, bound_distance, from_solid, to_solid, union


def exact_worker(python, mode, mesh):
    """Send a plain triangle mesh to the explicitly enabled CGAL process."""
    if python is None:
        raise ValueError("crossing-shell repair needs --crossing-python with libigl/CGAL, or a repaired source mesh")
    program = Path(__file__).with_name("printprep_cgal.py")
    with TemporaryDirectory(prefix="print-crossings-") as folder:
        source, output = Path(folder) / "source.npz", Path(folder) / "result.npz"
        np.savez(source, vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces, dtype=np.int64))
        command = [str(Path(python).expanduser().absolute()), "-I", str(program), mode, str(source), str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            reason = result.stderr.strip() or f"process returned {result.returncode}"
            raise ValueError(f"separate crossing-repair process failed: {reason}")
        with np.load(output, allow_pickle=False) as arrays:
            return dict(arrays)


def validate_boundary(python, vertices, triangles, label):
    mesh = trimesh.Trimesh(vertices, triangles, process=False)
    mesh.remove_unreferenced_vertices()
    if not mesh.is_volume:
        raise ValueError("extracted boundary does not enclose an oriented volume")
    stock = to_solid(mesh, label)
    # Exact constructions are rounded when stored in a double mesh. Remove
    # only rounding-sized slivers if converting back exposes an intersection.
    precision = max(8 * EPS, float(mesh.extents.max()) * 2e-8)
    for candidate, snap in [(stock, 0.), (stock.set_tolerance(precision), precision),
                            (stock.set_tolerance(precision * 8), precision * 8)]:
        stored = from_solid(candidate)
        if stored.is_volume and not len(exact_worker(python, "first", stored)["crossings"]):
            return candidate, stored, snap
    raise ValueError("the reconstructed skin still intersects at storage precision")


def repair_crossed_shell(shell, label, limit, python=None):
    hits = exact_worker(python, "audit", shell)["crossings"]
    if not len(hits):
        return to_solid(shell, label), {"operation": "exact audit cleared near contacts", "surface_bound_mm": 0.0}
    failures = []
    for operation, method in (("union", "local exact self-union"), ("boundary", "inside/outside boundary reconstruction")):
        try:
            data = exact_worker(python, operation, shell)
            solid, mesh, snap = validate_boundary(python, data["vertices"], data["faces"], label)
        except (RuntimeError, ValueError, IndexError) as error:
            failures.append(str(error))
            continue
        directions = [bound_distance(shell, mesh, limit), bound_distance(mesh, shell, limit)]
        if not all(row["passed"] for row in directions):
            fail = next(row for row in directions if not row["passed"])
            failures.append(f"surface change exceeds or cannot certify {limit:g} mm at {fail['at_mm']}")
            continue
        return solid, {"operation": method, "exact_pairs_before": len(hits), "exact_pairs_after": 0,
                       "source_faces_touched_by_intersections": len(np.unique(hits)),
                       "source_faces_with_no_retained_patch": len(shell.faces) - len(np.unique(data["parents"])),
                       "storage_snap_mm": snap, "surface_bound_mm": max(d["certified_bound_mm"] for d in directions),
                       "source_to_repair": directions[0], "repair_to_source": directions[1],
                       "earlier_attempts": failures}
    raise ValueError(f"{label}: crossing skin could not be repaired: " + "; ".join(failures))


def fill_geometric_contacts(stock, radius):
    """Fill tiny neighborhoods of coincident boundary sectors in one body."""
    from workbench.printprep_ops import axes

    mesh = from_solid(stock)
    unique, inverse, counts = np.unique(np.asarray(mesh.vertices), axis=0,
                                        return_inverse=True, return_counts=True)
    if not np.any(counts > 1) or (counts > 1).sum() > 512:
        return None
    packed = trimesh.Trimesh(unique, inverse.reshape(-1)[mesh.faces], process=False)
    packed.update_faces((packed.area_faces > 0) & packed.unique_faces())
    edges = packed.edges_unique[np.bincount(packed.edges_unique_inverse) > 2]
    repairs = [mf.Manifold.sphere(radius, 16).translate(tuple(point))
               for point in unique[counts > 1]]
    for start, end in unique[edges]:
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length > EPS:
            transform = np.column_stack((axes(delta), start))
            repairs.append(mf.Manifold.cylinder(length, radius, circular_segments=16).transform(transform))
    return stock + union(repairs)
