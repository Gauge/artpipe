"""Build-plate directions, named 3MF/STL files and a CPU-rendered proof sheet."""

import json
from pathlib import Path
import re
import tempfile
import unicodedata
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import trimesh

from capabilities.retexture import raster
from paths import entry_name
from workbench.printprep_geometry import EPS, bound_distance, from_solid, to_solid
from workbench.printprep_ops import axes, verify
from workbench.sight import Sight


CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
TYPES = "http://schemas.openxmlformats.org/package/2006/content-types"
PART = "/3D/3dmodel.model"
INK = (34, 45, 57)
COLOURS = [(72, 151, 167), (224, 141, 91), (147, 134, 196), (111, 174, 131),
           (196, 159, 79), (176, 118, 151), (97, 130, 169), (201, 124, 113)]


def candidate_directions(mesh, resin):
    axes_candidates = np.vstack((np.eye(3)[[2, 1, 0]], -np.eye(3)[[2, 1, 0]]))
    normals = -mesh.face_normals
    _, rows, groups = np.unique(np.round(normals, 2), return_index=True, return_inverse=True, axis=0)
    total = np.bincount(groups.reshape(-1), weights=mesh.area_faces)
    strongest = normals[rows[np.argsort(-total, kind="stable")[:16]]]
    votes = [*axes_candidates, *strongest]
    if resin:
        for angle in [20, 35, 50]:
            for yaw in [0, 90, 180, 270]:
                a, b = np.radians([angle, yaw])
                votes.append([np.sin(a)*np.cos(b), np.sin(a)*np.sin(b), np.cos(a)])
    seen = set()
    for up in votes:
        if np.linalg.norm(up) < EPS:
            continue
        key = tuple(np.round(up, 3))
        if key not in seen:
            yield np.asarray(up)
            seen.add(key)


def orientation(mesh, settings, bed=None, max_z=None, drains=()):
    area = mesh.area_faces
    total = mesh.area
    layer = settings["layer_mm"]
    slope = np.sin(np.radians(settings["overhang_degrees"]))
    resin = settings["technology"] == "resin"
    candidates = []
    for up in candidate_directions(mesh, resin):
        rotation = np.eye(3) if np.allclose(up, [0, 0, 1], atol=EPS) else axes(up).T
        points = mesh.vertices @ rotation.T
        lo, hi = points.min(0), points.max(0)
        size = hi - lo
        if max_z is not None and size[2] > max_z + EPS:
            continue
        if bed is not None and np.any(size[:2] > np.asarray(bed) + EPS):
            if np.any(size[[1, 0]] > np.asarray(bed) + EPS):
                continue
            rotation = np.stack((-rotation[1], rotation[0], rotation[2]))
            lo, hi = np.array([-hi[1], lo[0], lo[2]]), np.array([-lo[1], hi[0], hi[2]])
            size = hi - lo
        dot = mesh.face_normals @ rotation[2]
        above = points[mesh.faces, 2].max(1) - lo[2] > layer + EPS
        hanging = (dot < -slope - EPS) & above
        contact = (~above) & (dot < -0.95)
        base = float(area[contact] @ -dot[contact])
        overhang = float(area[hanging].sum())
        down_projected = float(area[hanging] @ -dot[hanging])
        if resin:
            score = (down_projected + 0.25 * base) / total
        else:
            # Prefer a wide stable foot, with diminishing returns past a substantial first layer.
            score = overhang / total + 0.20 * np.exp(-8 * base / max(size[0] * size[1], EPS))
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, -lo
        entries = [max(0., float(np.asarray(row["entry_mm"]) @ rotation[2] - lo[2]))
                   for row in drains if "entry_mm" in row]
        if entries:
            score += 0.25 * min(entries) / max(size[2], EPS)
        candidates.append({"up_in_assembly": up.tolist(), "overhang_mm2": overhang,
                           "overhang_percent": 100 * overhang / total,
                           "projected_overhang_mm2": down_projected, "base_area_mm2": base,
                           "drain_entries_above_plate_mm": entries,
                           "size_mm": size.tolist(), "print_from_assembly": transform.tolist(),
                           "score": float(score)})
    if not candidates:
        raise ValueError("no tested orientation fits the supplied build limits")
    candidates.sort(key=lambda row: (row["score"], row["size_mm"][2]))
    return candidates


def orientations(job, bed, max_z=None):
    return {name: orientation(from_solid(piece), job.settings, bed, max_z,
                              job.hollows.get(name, {}).get("drains", []))
            for name, piece in job.pieces.items()}


def layout(candidates, gap, bed, multiple=False):
    margin = gap / 2
    if multiple and bed is not None:
        shelves = []
        result = {}
        ordered = sorted(candidates.items(), key=lambda entry: -entry[1][0]["size_mm"][1])
        for name, options in ordered:
            row = options[0].copy()
            width, depth = row["size_mm"][:2]
            for i, plate in enumerate(shelves, 1):
                for shelf in plate:
                    y, shelf_depth, x = shelf
                    if depth <= shelf_depth + EPS and x + width <= bed[0] - margin + EPS:
                        shelf[2] += width + gap
                        break
                else:
                    y = plate[-1][0] + plate[-1][1] + gap
                    if y + depth > bed[1] - margin + EPS:
                        continue
                    x = margin
                    plate.append([y, depth, x + width + gap])
                break
            else:
                x = y = margin
                shelves.append([[y, depth, x + width + gap]])
                i = len(shelves)
            result[name] = {**row, "tray_xy_mm": [x, y], "plate": i}
        return result
    x = y = margin
    row_depth = 0.
    result = {}
    plate = 1
    for name, options in candidates.items():
        row = options[0].copy()
        width, depth = row["size_mm"][:2]
        if bed is not None and x + width > bed[0] - margin + EPS:
            x, y, row_depth = margin, y + row_depth + gap, 0.
        if bed is not None and y + depth > bed[1] - margin + EPS:
            raise ValueError("the selected orientations do not fit one plate; use --multiple-plates or a larger bed")
        row["tray_xy_mm"] = [x, y]
        row["plate"] = plate
        result[name] = row
        x += width + gap
        row_depth = max(row_depth, depth)
    return result


def write_3mf(path, meshes, shifts):
    model = ET.Element("model", unit="millimeter", attrib={"xmlns": CORE, "xml:lang": "en-US"})
    resources, build = ET.SubElement(model, "resources"), ET.SubElement(model, "build")
    for i, (name, mesh) in enumerate(meshes.items(), 1):
        obj = ET.SubElement(resources, "object", id=str(i), type="model", name=name)
        geo = ET.SubElement(obj, "mesh")
        points, triangles = ET.SubElement(geo, "vertices"), ET.SubElement(geo, "triangles")
        points.extend(ET.Element("vertex", x=format(x, ".16g"), y=format(y, ".16g"), z=format(z, ".16g"))
                      for x, y, z in mesh.vertices)
        triangles.extend(ET.Element("triangle", v1=str(a), v2=str(b), v3=str(c)) for a, b, c in mesh.faces)
        x, y = shifts[name]
        ET.SubElement(build, "item", objectid=str(i), transform=f"1 0 0 0 1 0 0 0 1 {x:.16g} {y:.16g} 0")
    rels = ET.Element("Relationships", xmlns=REL)
    ET.SubElement(rels, "Relationship", Id="rel0", Target=PART,
                  Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel")
    types = ET.Element("Types", xmlns=TYPES)
    ET.SubElement(types, "Default", Extension="rels",
                  ContentType="application/vnd.openxmlformats-package.relationships+xml")
    ET.SubElement(types, "Default", Extension="model",
                  ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml")
    with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        for name, tree in [(PART[1:], model), ("_rels/.rels", rels), ("[Content_Types].xml", types)]:
            archive.writestr(name, ET.tostring(tree, encoding="utf-8", xml_declaration=True))


def stl_geometry(mesh, name, limit):
    from workbench.inside.mesh_intersections import intersections
    from workbench.inside.mesh_topology import closed_edges
    from workbench.printprep_repair import fill_geometric_contacts

    # The STL stores float32 positions without indices. Check the geometry
    # that a reader can reconstruct from exactly those positions.
    def quantize(source, dtype):
        points, index = np.unique(source.vertices.astype(dtype), return_inverse=True, axis=0)
        index = index.reshape(-1)
        reduced = trimesh.Trimesh(points, index[source.faces], process=False)
        reduced.remove_unreferenced_vertices()
        error = float(np.max(np.linalg.norm(source.vertices - points[index], axis=1)))
        return reduced, error

    def sound(source):
        if not source.is_volume:
            return False
        try:
            closed_edges(source.faces, len(source.vertices))
        except ValueError:
            return False
        return next(intersections(source.triangles, source.faces, EPS), None) is None

    reduced, error = quantize(mesh, np.float32)
    if np.all(reduced.area_faces > 0) and error <= limit and sound(reduced):
        return reduced, {"encoding": "binary", "coordinate_rounding_mm": error}
    # A float32 merge can collapse one or more triangles already below
    # storage resolution. Remove those faces, check the healed connectivity
    # and certify the actual stored surface in both directions.
    tolerance = min(limit, 16 * np.max(np.abs(mesh.vertices)) * np.finfo(np.float32).eps)
    stock = to_solid(mesh, name)
    _, vertex_ids, counts = np.unique(mesh.vertices, axis=0, return_inverse=True, return_counts=True)
    touching = counts[vertex_ids.reshape(-1)] > 1
    for contact_pad in (0., -limit / 10, limit / 5, limit / 2):
        solid = stock
        if contact_pad:
            if contact_pad < 0 and touching.any():
                inset = mesh.copy()
                inset.vertices[touching] += contact_pad * mesh.vertex_normals[touching]
                healed = to_solid(inset, name)
            else:
                healed = fill_geometric_contacts(stock, contact_pad) if contact_pad > 0 else None
            if healed is None:
                continue
            solid = healed
        for snap in dict.fromkeys([0., tolerance, min(4*tolerance, limit), min(16*tolerance, limit)]):
            candidate = from_solid(solid.set_tolerance(snap)) if snap or contact_pad else mesh
            for dtype, encoding in [(np.float32, "binary"), (np.float64, "ascii")]:
                reduced, error = quantize(candidate, dtype)
                reduced.update_faces((reduced.area_faces > 0) & reduced.unique_faces())
                reduced.remove_unreferenced_vertices()
                if reduced.body_count != mesh.body_count or not sound(reduced):
                    continue
                bounds = [bound_distance(a, b, limit) for a, b in [(mesh, reduced), (reduced, mesh)]]
                if all(row["passed"] for row in bounds):
                    return reduced, {"encoding": encoding, "coordinate_rounding_mm": error, "snap_mm": snap,
                                     "contact_inset_mm": max(0., -contact_pad), "contact_pad_mm": max(0., contact_pad),
                                     "simplified_surface_bound_mm": max(row["certified_bound_mm"] for row in bounds)}
    raise ValueError(f"{name} cannot be stored as a closed, positive-volume STL within {limit:g} mm")


def filename(name, used):
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", ascii_name).strip(".-")[:96] or "piece"
    try:
        entry_name(safe + ".stl", "STL")
    except ValueError:
        safe = "piece-" + safe
    candidate, i = safe, 1
    while candidate.casefold() in used:
        i += 1
        candidate = f"{safe}-{i}"
    used.add(candidate.casefold())
    return candidate + ".stl"


def panel(meshes, yaw, pitch, size, palette=None):
    points = np.concatenate([mesh.vertices for mesh in meshes.values()])
    surface = trimesh.util.concatenate(list(meshes.values()))
    camera = Sight(yaw, pitch, 0, 1., [0, 0, 0], [0, 0])
    uv, _ = camera.project(points)
    lo, hi = uv.min(0), uv.max(0)
    scale = min((size[0] - 60) / max(hi[0] - lo[0], EPS), (size[1] - 42) / max(hi[1] - lo[1], EPS))
    uv = (uv - (lo + hi)/2) * scale + np.asarray(size)/2
    visible = raster.nearest_faces(uv, surface.faces, -points @ camera.back, size)
    light = camera.back + 0.70 * camera.up - 0.45 * camera.right
    light /= np.linalg.norm(light)
    shaded = 0.53 + 0.47 * np.maximum(surface.face_normals @ light, 0.)
    colours = np.repeat([palette[name] if palette else COLOURS[i % len(COLOURS)]
                         for i, name in enumerate(meshes)],
                        [len(mesh.faces) for mesh in meshes.values()], axis=0)
    shaded_colour = np.asarray(colours * shaded[:, None], dtype=np.uint8)
    image = np.empty((size[1], size[0], 3), dtype=np.uint8)
    image[:] = [244, 247, 248]
    use = visible >= 0
    image[use] = shaded_colour[visible[use]]
    return Image.fromarray(image)


def picture(path, assembled, printable, names, arranged, target_height):
    # Keep matching piece colours across assembled and actual print positions.
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=16)
    panel_size = (596, 520)
    width = 1256
    palette = {name: COLOURS[i % len(COLOURS)] for i, name in enumerate(assembled)}
    legend = [(names[name], palette[name]) for name in assembled]
    plate_count = max(row["plate"] for row in arranged.values())
    columns = min(4, int(np.ceil(np.sqrt(plate_count))))
    plates = {i: {} for i in range(1, plate_count + 1)}
    for name, mesh in printable.items():
        row = arranged[name]
        plates[row["plate"]][name] = mesh.copy().apply_translation([*row["tray_xy_mm"], 0.])
    tile = (panel_size[0] // columns - 4, 144) if plate_count > 1 else panel_size
    height = (panel_size[1] if plate_count == 1 else
              max(panel_size[1], int(np.ceil(plate_count / columns)) * (tile[1] + 23)))
    entries_per_row = 3
    legend_height = 31 * int(np.ceil(len(legend) / entries_per_row))
    page = Image.new("RGB", (width, 110 + height + legend_height), (255, 255, 255))
    page.paste(panel(assembled, 28, 19, panel_size, palette), (24, 66))
    draw = ImageDraw.Draw(page)
    for i, meshes in plates.items():
        row, column = divmod(i - 1, columns)
        x, y = 636 + column * (tile[0] + 4), 66 + row * (tile[1] + 23)
        page.paste(panel(meshes, 20, 38, tile, palette), (x, y))
        if plate_count > 1:
            draw.text((x+4, y+tile[1]+2), f"Plate {i:02}", fill=INK, font=small)
    draw.text((24, 25), f"Assembled  /  {target_height:g} mm tall", fill=INK, font=font)
    draw.text((636, 25), "Build plate layout" if plate_count == 1 else f"Layout across {plate_count} plates",
              fill=INK, font=font)
    for i, (name, colour) in enumerate(legend):
        x, y = 26 + (i % entries_per_row) * 406, height + 90 + (i // entries_per_row) * 31
        draw.rounded_rectangle((x, y+4, x+15, y+19), radius=3, fill=colour)
        label = name
        while draw.textlength(label, font=small) > 360:
            label = label[:-2].rstrip("…") + "…"
        draw.text((x+24, y), label, fill=INK, font=small)
    page.save(path)


def export(job, out, gap, bed, max_z=None, multiple=False):
    checks = verify(job)
    out = Path(out)
    if out.exists():
        raise ValueError("choose a new export directory to keep earlier files intact")
    usable_bed = [dimension - gap for dimension in bed] if bed is not None else None
    if usable_bed is not None and min(usable_bed) <= 0:
        raise ValueError("the bed dimensions must exceed the layout gap")
    candidates = orientations(job, usable_bed, max_z)
    arranged = layout(candidates, gap, bed, multiple)
    assembled = {name: from_solid(solid) for name, solid in job.pieces.items()}
    printable, filenames, used = {}, {}, set()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".printprep-") as tmp:
        folder = Path(tmp)
        package = folder / "files"
        package.mkdir()
        for name, mesh in assembled.items():
            moved = mesh.copy().apply_transform(arranged[name]["print_from_assembly"])
            printable[name] = moved
            stl, precision = stl_geometry(moved, name, min(job.history["assembly_limit_mm"] / 4, 0.01))
            path = package / filename(name, used)
            header = (path.stem + " | millimeter").encode("ascii")[:80].ljust(80, b" ")
            if precision["encoding"] == "binary":
                blob = trimesh.exchange.stl.export_stl(stl)
                path.write_bytes(header + blob[80:])
            else:
                stl.metadata["name"] = (path.stem + " mm")[:80]
                path.write_text(trimesh.exchange.stl.export_stl_ascii(stl), encoding="ascii")
            filenames[name] = path.name
            checks["pieces"][name]["stl_precision"] = precision
            checks["pieces"][name]["stl"] = path.name
        plate_files = {}
        plates = max(row["plate"] for row in arranged.values())
        for i in range(1, plates + 1):
            plate_name = "plate.3mf" if plates == 1 else f"plate-{i:02d}.3mf"
            shifts = {name: row["tray_xy_mm"] for name, row in arranged.items() if row["plate"] == i}
            write_3mf(package / plate_name, {name: printable[name] for name in shifts}, shifts)
            plate_files[plate_name] = list(shifts)
        picture(package / "pieces.png", assembled, printable, filenames, arranged,
                job.history["normalization"]["target_height_mm"])
        checks.update({"units": "millimeter", "settings": job.settings, "layout": arranged,
                       "plates": plate_files,
                       "bed_xy_mm": bed, "max_z_mm": max_z, "layout_gap_mm": gap,
                       "layout_edge_margin_mm": gap / 2,
                       "status": "review_thin_features" if any(
                           row["walls"]["below_threshold_samples"] or row["walls"]["below_detail_width_samples"]
                           or row["gaps"]["below_threshold_samples"] or row["close_creases"]["candidate_pairs"]
                           for row in checks["pieces"].values())
                       else "geometry_checked"})
        (package / "print.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
        package.rename(out)
    return checks
