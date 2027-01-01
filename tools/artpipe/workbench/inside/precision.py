"""Export named engineering solids and a measuring sheet from a build123d script."""

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from math import isclose, isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from build123d import Compound, ExportSVG, Unit, export_step, import_step, section
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.collections import Sequence_TCollection_AsciiString
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader

from measurement_json import decode_measurements, finite_number as number
from solid_geometry import (EPS, CylinderAt, boolean_shape, bounds, closed_solid, exact_volume, fit_geometry,
                            fit_sign, geometry_fidelity, parallel, wall, within)
from solid_mesh import export_checked

STEP_MM = 1e-6
VOLUME_MM3 = 1e-6


def interval(values):
    return isinstance(values, (list, tuple)) and len(values) == 2 and all(map(number, values)) and values[0] <= values[1]


def text(value):
    return isinstance(value, str) and bool(value.strip())


def file_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", value):
        raise ValueError(f"{value!r}: use a name starting with a letter, then letters, digits, _ or -")
    if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", value, re.I):
        raise ValueError(f"{value!r}: reserved filename")


@dataclass(frozen=True)
class Reading:
    value: float
    tolerance: tuple
    where: str
    kind: str
    source: str | None
    uncertainty_mm: float | None = None

    @property
    def limits(self):
        lo, hi = self.tolerance
        return self.value + lo, self.value + hi


def read_measurements(path):
    """Read a JSON list of name, value, tolerance and where records in mm or mm³."""
    rows = decode_measurements(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("measurements must be a JSON list")
    result = {}
    for index, row in enumerate(rows, 1):
        fields = {"name", "value", "tolerance", "where"}
        optional = {"kind", "source", "uncertainty_mm"}
        if not isinstance(row, dict) or not fields <= row.keys() or row.keys() - (fields | optional):
            raise ValueError(f"measurement {index}: expected name, value, tolerance, where, optional kind, source and uncertainty_mm")
        name, value, tolerance, where = (row[key] for key in ("name", "value", "tolerance", "where"))
        kind, source = row.get("kind", "measured"), row.get("source")
        if not text(name) or name in result or not number(value) or value <= 0 or not text(where):
            raise ValueError(f"measurement {index}: require a unique name, positive finite value and measuring location")
        if number(tolerance) and tolerance >= 0:
            tolerance = (-tolerance, tolerance)
        if not interval(tolerance) or not all(number(value + delta) and value + delta >= 0 for delta in tolerance):
            raise ValueError(f"{name}: use a nonnegative tolerance or ascending signed deviations yielding valid limits")
        if kind not in ("measured", "standard", "reference", "assumed") or (source is not None and not text(source)):
            raise ValueError(f"{name}: kind must be measured, standard, reference or assumed, with a text source if given")
        if kind in ("standard", "reference") and source is None:
            raise ValueError(f"{name}: cite the source of a standard or image reference dimension")
        uncertainty = row.get("uncertainty_mm")
        if uncertainty is not None and (not number(uncertainty) or uncertainty < 0 or name.endswith(".volume")):
            raise ValueError(f"{name}: uncertainty_mm must be a nonnegative finite length")
        result[name] = Reading(value, tuple(tolerance), where, kind, source, uncertainty)
    return result


@dataclass(frozen=True)
class Dimension:
    name: str
    kind: str
    location: object

    def measure(self, bodies):
        if self.kind == "diameter":
            return 2 * self.location.find(bodies).radius
        if self.kind == "spacing":
            a, b = (pick.find(bodies) for pick in self.location)
            if not (a.bore and b.bore):
                raise ValueError("hole spacing requires two internal cylindrical faces")
            return parallel(a, b)
        body, at, direction = self.location
        return wall(bodies[body], at, direction)


def diameter(name, cylinder: CylinderAt):
    return Dimension(name, "diameter", cylinder)


def spacing(name, first: CylinderAt, second: CylinderAt):
    return Dimension(name, "spacing", (first, second))


def thickness(name, body, at, along):
    return Dimension(name, "thickness", (body, tuple(at), tuple(along)))


@dataclass(frozen=True)
class Fit:
    name: str
    kind: str
    bore: str  # diameter probe name
    shaft: str  # diameter probe name
    gap_mm: tuple  # signed diametral limits, hole minus shaft


@dataclass(frozen=True)
class Thread:
    body: str
    standard: str
    designation: str
    pitch_mm: float
    form: str  # marked or modelled
    where: str
    hand: str | None = None
    role: str | None = None


def read_step(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError("STEP readback failed")
    lengths, angles, solid_angles = (Sequence_TCollection_AsciiString() for _ in range(3))
    reader.FileUnits(lengths, angles, solid_angles)
    units = {lengths.Value(i).ToCString().casefold() for i in range(1, lengths.Length() + 1)}
    if units != {"millimetre"}:
        raise ValueError(f"STEP readback expected millimetres, found {sorted(units)}")
    return import_step(path)


def roundtrip(original, path, volume_limit=VOLUME_MM3):
    assembly = read_step(path)
    names = [child.label for child in assembly.children]
    if sorted(names) != sorted(original) or len(assembly.solids()) != len(original):
        raise ValueError(f"STEP readback changed the named bodies: {names}")
    bodies, report = {}, {}
    for child in assembly.children:
        name = child.label
        bodies[name] = solid = closed_solid(child, f"STEP {name}")
        before, after = bounds(original[name]), bounds(solid)
        difference = max(abs(a - b) for a, b in zip(before, after))
        v0, v1 = exact_volume(original[name]), exact_volume(solid)
        if difference > STEP_MM or not isclose(v0, v1, abs_tol=volume_limit, rel_tol=1e-9):
            raise ValueError(f"STEP readback changed {name}: bounds by {difference:g} mm, volume by {abs(v0 - v1):g} mm³")
        fidelity = geometry_fidelity(original[name], solid, v0, v1, STEP_MM,
                                     max(volume_limit, max(abs(v0), abs(v1)) * 1e-9), name)
        report[name] = {"closed": True, "bounds_mm": after, "max_bound_delta_mm": difference,
                        "source_volume_mm3": v0, "volume_mm3": v1, "volume_delta_mm3": abs(v0 - v1),
                        "geometry_fidelity": fidelity}
    return bodies, report


def measure_all(original, bodies, dimensions, readings, body_stats, volume_limit):
    def all_values(shapes, after_step):
        values = {}
        boxes = {name: bounds(body) for name, body in shapes.items()}
        for i, axis in enumerate("xyz"):
            span = max(box[i + 3] for box in boxes.values()) - min(box[i] for box in boxes.values())
            values[f"assembly.{axis}"] = (span, "extent", f"assembly along {axis.upper()}")
        for name in shapes:
            coordinates = boxes[name]
            for i, axis in enumerate("xyz"):
                values[f"{name}.{axis}"] = (coordinates[i + 3] - coordinates[i], "extent", f"{name} along {axis.upper()}")
            checked = body_stats[name]
            volume = checked["volume_mm3"] if after_step else checked["source_volume_mm3"]
            values[f"{name}.volume"] = (volume, "volume", name)
        for dim in dimensions:
            if not text(dim.name) or dim.name in values:
                raise ValueError(f"dimension names must be unique: {dim.name!r}")
            try:
                values[dim.name] = (dim.measure(shapes), dim.kind, asdict(dim)["location"])
            except (KeyError, ValueError) as exc:
                raise ValueError(f"{dim.name}: {exc}") from exc
        return values

    before, after = all_values(original, False), all_values(bodies, True)
    if unknown := readings.keys() - after.keys():
        raise ValueError(f"measurements without geometry probes: {', '.join(sorted(unknown))}")
    result, errors = {}, []
    for name, (actual, kind, probe) in after.items():
        old = before[name][0]
        limit = max(volume_limit, abs(old) * 1e-9) if kind == "volume" else STEP_MM
        if not isfinite(actual) or not isfinite(old) or abs(actual - old) > limit:
            errors.append(f"{name}: dimension changed in STEP readback ({old:g} to {actual:g})")
        reading = readings.get(name)
        row = {"cad": actual, "unit": "mm³" if kind == "volume" else "mm", "kind": kind, "probe": probe,
               "evidence": reading.kind if reading else "assumed", "status": "unchecked",
               "measurement": "measured" if reading and reading.kind == "measured" else "assumed"}
        if reading:
            lo, hi = reading.limits
            if not (within(actual, (lo, hi)) and within(old, (lo, hi))):
                errors.append(f"{name}: outside tolerance [{lo:.12g}, {hi:.12g}], before STEP {old:.12g}, after {actual:.12g}")
            row.update(reference=reading.value, tolerance=reading.tolerance, where=reading.where, source=reading.source,
                       status="within tolerance")
            if reading.uncertainty_mm is not None:
                row["uncertainty_mm"] = reading.uncertainty_mm
        result[name] = row
    if errors:
        raise ValueError("\n".join(errors))
    return result


def check_fits(bodies, dimensions, readings, fits):
    diameters = {dim.name: dim.location for dim in dimensions if dim.kind == "diameter"}
    result, allowed = {}, {}
    for fit in fits:
        if not text(fit.name) or fit.name in result or fit.kind not in ("clearance", "sliding", "press"):
            raise ValueError(f"invalid or repeated fit: {fit.name!r}")
        if not interval(fit.gap_mm) or not all(fit_sign(fit.kind, gap) for gap in fit.gap_mm):
            raise ValueError(f"{fit.name}: specify signed diametral fit limits in mm")
        try:
            bore, shaft = diameters[fit.bore], diameters[fit.shaft]
            if bore.body == shaft.body:
                raise ValueError("mating features must be on different bodies")
            pair = tuple(sorted((bore.body, shaft.body)))
            gap, length, envelope = fit_geometry(bore.find(bodies), shaft.find(bodies), fit.kind)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{fit.name}: {exc}") from exc
        if not within(gap, fit.gap_mm):
            raise ValueError(f"{fit.name}: diametral gap {gap:g} mm is outside {fit.gap_mm}")
        if envelope is not None:
            allowed.setdefault(pair, []).append(envelope)
        row = {**asdict(fit), "bodies": pair, "cad_gap_mm": gap, "axial_engagement_mm": length}
        if fit.bore in readings and fit.shaft in readings:
            hole_min, hole_max = readings[fit.bore].limits
            shaft_min, shaft_max = readings[fit.shaft].limits
            stack = (hole_min - shaft_max, hole_max - shaft_min)
            if not all(fit_sign(fit.kind, v) and within(v, fit.gap_mm) for v in stack):
                raise ValueError(f"{fit.name}: tolerance stack {stack} mm violates the declared {fit.kind} fit")
            row.update(stack_mm=stack, stack_evidence=[readings[k].kind for k in (fit.bore, fit.shaft)])
        result[fit.name] = row

    overlaps = []
    for pair in combinations(sorted(bodies), 2):
        a, b = (bodies[name].wrapped for name in pair)
        common = boolean_shape(BRepAlgoAPI_Common, a, b)
        volume = sum(solid.volume for solid in Compound(common).solids())
        remaining = common
        if volume > 0:
            for envelope in allowed.get(pair, ()):
                remaining = boolean_shape(BRepAlgoAPI_Cut, remaining, envelope.wrapped)
        excess = sum(solid.volume for solid in Compound(remaining).solids())
        if excess > VOLUME_MM3:
            raise ValueError(f"{' / '.join(pair)}: {excess:g} mm³ overlap outside declared press-fit bands")
        overlaps.append({"bodies": pair, "interference_mm3": volume, "unallowed_mm3": excess})
    return result, overlaps


def write_sections(folder, bodies, sections):
    for name in sections:
        file_name(name)
    if len({name.casefold() for name in sections}) != len(sections):
        raise ValueError("section names must be unique on case-insensitive filesystems")
    palette = ("#637f9e", "#d59a54", "#74a18a", "#bc747c", "#a18bb3")
    result = {}
    for name, plane in sections.items():
        svg = ExportSVG(unit=Unit.MM, margin=2)
        areas = {}
        for index, (body, solid) in enumerate(bodies.items()):
            cut = section(solid, plane)
            if cut.faces():
                color = palette[index % len(palette)]
                svg.add_layer(body, fill_color=color, line_color="#253345", line_weight=0.08)
                svg.add_shape(plane.to_local_coords(cut), body)
            areas[body] = sum(face.area for face in cut.faces())
        if not any(areas.values()):
            raise ValueError(f"section {name}: plane misses all solid material")
        filename = f"section-{name}.svg"
        svg.write(folder / filename)
        result[name] = {"file": filename, "areas_mm2": areas, "origin_mm": tuple(plane.origin),
                        "normal": tuple(plane.z_dir), "x_dir": tuple(plane.x_dir), "y_dir": tuple(plane.y_dir),
                        "svg_y": "negative plane Y"}
    return result


def dimension_number(value, deviations=(), digits=9):
    """Keep rounding error below a tenth of the smallest requested deviation."""
    if not deviations:
        return f"{value:.{digits}g}"
    threshold = min((abs(delta) for delta in deviations if delta), default=0) / 10
    for precision in range(digits, 18):
        rendered = f"{value:.{precision}g}"
        if abs(float(rendered) - value) <= threshold:
            return rendered
    return str(value)


def signed_delta(value):
    return f"{'+' if value >= 0 else '-'}{str(abs(value)).removesuffix('.0')}"


def write_sheet(path, report):
    def cell(value):
        return " ".join(str(value).splitlines()).replace("|", r"\|")

    def xyz(vector):
        return "(" + ", ".join(f"{value:g}" for value in vector) + ")"

    def cylinder(pick):
        return f"{pick['body']} at {xyz(pick['point'])}"

    def location(row):
        probe = row["probe"]
        if row["kind"] == "diameter":
            return cylinder(probe)
        if row["kind"] == "spacing":
            return " and ".join(map(cylinder, probe))
        if row["kind"] == "thickness":
            body, point, direction = probe
            return f"{body} at {xyz(point)} along {xyz(direction)}"
        return probe

    lines = ["# Measuring sheet", "", "Coordinates are in millimetres. Tolerances use each row's unit.", "",
             "| Dimension | CAD | Reference | Tolerance | Evidence | Where |",
             "|---|---:|---:|---:|---|---|"]
    for name, row in report["dimensions"].items():
        unit = row["unit"]
        deviations = row.get("tolerance", ())
        reading = f"{dimension_number(row['reference'], deviations)} {unit}" if "reference" in row else "—"
        tolerance = " / ".join(map(signed_delta, deviations)) or "—"
        where = row["where"] if "where" in row else location(row)
        if row.get("source"):
            where = f"{where}. {row['source']}"
        evidence = {"standard": "assumed (standard reference)", "reference": "assumed (image reference)"}.get(
            row["evidence"], row["measurement"])
        if "uncertainty_mm" in row:
            where = f"{where} • reading uncertainty ±{row['uncertainty_mm']:.4g} mm"
        lines.append("| " + " | ".join(map(cell, (name, f"{dimension_number(row['cad'], deviations)} {unit}", reading, tolerance,
                                                   evidence, where))) + " |")
    lines += ["", "## Fits", ""]
    for name, row in report["fits"].items():
        lo, hi = row["gap_mm"]
        stack = "unchecked without both diameter limits"
        if "stack_mm" in row:
            stack = f"{row['stack_mm'][0]:+.9g} to {row['stack_mm'][1]:+.9g} mm ({', '.join(row['stack_evidence'])})"
        lines.append(f"- {name}, {row['kind']}, {row['bore']} minus {row['shaft']}. CAD gap "
                     f"{row['cad_gap_mm']:+.9g} mm, limits {lo:+.9g} to {hi:+.9g} mm. Stack {stack}.")
    if not report["fits"]:
        lines.append("No fits declared.")
    lines += ["", "## Threads", ""]
    for row in report["threads"]:
        lines.append(f"- {row['body']}, {row['where']}. {row['standard']} {row['designation']}, "
                     f"pitch {row['pitch_mm']:g} mm, {row['form']}. {row['check']}.")
    if not report["threads"]:
        lines.append("No threads declared.")
    for row in report.get("screws", ()):
        lo, hi = row["axial_play_limits_mm"]
        lines.append(f"- {row['name']}. Diametral play {row['diametral_play_mm']:g} mm. "
                     f"Centred total axial play bracket {lo:g} to {hi:g} mm in STEP. See screw-plan.json for the motion check.")
    lines += ["", "## Export checks", "", f"Requested STL distance limit {report['mesh_limit_mm']:g} mm.",
              f"STEP volume readback limit {report['step_volume_limit_mm3']:g} mm³ or one part per billion, whichever is larger.", ""]
    for name, row in report["bodies"].items():
        mesh = row["stl"]
        lines.append(f"- {name}. Closed STEP and STL. STEP bound and volume changes {row['max_bound_delta_mm']:.3g} mm "
                     f"and {row['volume_delta_mm3']:.3g} mm³. STL distance at most {mesh['surface_bound_mm']:.6g} mm.")
        fidelity = row["geometry_fidelity"]
        if "witnesses" in fidelity:
            lines.append(f"  STEP geometry screened at {fidelity['witnesses']} boundary witnesses in both directions. "
                         "Full surface equivalence is unchecked.")
        else:
            lines.append(f"  STEP material symmetric difference {fidelity['symmetric_difference_mm3']:.6g} mm³.")
    for row in report["overlap"]:
        a, b = row["bodies"]
        lines.append(f"- {a} / {b}. Overlap {row['interference_mm3']:.6g} mm³, outside press bands {row['unallowed_mm3']:.6g} mm³.")
    path.write_text("\n".join([*lines, ""]), encoding="utf-8")


def export(folder, bodies, measurements, *, mesh_mm, dimensions=(), fits=(), threads=(), sections=None,
           drawing=None, screws=(), mesh_hint=None, step_volume_mm3=VOLUME_MM3):
    """Write a new folder only after the STEP, measurement, fit and mesh checks pass."""
    folder = Path(folder)
    if folder.exists() or folder.is_symlink():
        raise ValueError(f"export folder already exists: {folder}")
    if not number(mesh_mm) or mesh_mm <= EPS:
        raise ValueError(f"mesh_mm must be a finite distance greater than {EPS:g} mm")
    if not number(step_volume_mm3) or step_volume_mm3 <= 0:
        raise ValueError("step_volume_mm3 must be a finite positive volume comparison limit")
    if not bodies:
        raise ValueError("export needs at least one named body")
    if isinstance(mesh_hint, Mapping) and (unmapped := mesh_hint.keys() - bodies.keys()):
        raise ValueError(f"tessellation hints name absent bodies: {', '.join(sorted(unmapped))}")
    for name in bodies:
        file_name(name)
        if name.casefold() == "assembly":
            raise ValueError("body name 'assembly' is reserved for the STEP root and overall dimensions")
    if len({name.casefold() for name in bodies}) != len(bodies):
        raise ValueError("body names must also be unique on case-insensitive filesystems")
    dimensions, fits, threads = tuple(dimensions), tuple(fits), tuple(threads)
    screws = tuple(screws)
    thread_rows = []
    for thread in threads:
        if (thread.body not in bodies or not all(map(text, (thread.standard, thread.designation, thread.where)))
                or not number(thread.pitch_mm) or thread.pitch_mm <= 0 or thread.form not in ("marked", "modelled")
                or thread.hand not in (None, "right", "left") or thread.role not in (None, "internal", "external")):
            raise ValueError(f"invalid thread metadata: {thread!r}")
        check = "sheet callout only" if thread.form == "marked" else "thread pitch and gauge dimensions unchecked"
        thread_rows.append({**asdict(thread), "check": check})
    original = {name: closed_solid(shape, name) for name, shape in bodies.items()}
    readings = read_measurements(measurements)
    moving = {screw.moving for screw in screws}
    if len(moving) != len(screws) or len({screw.name for screw in screws}) != len(screws):
        raise ValueError("give each screw removal a unique moving body and name")
    for screw in screws:
        if screw.fixed in moving:
            raise ValueError(f"{screw.name}: the mating body must stay in place")
        matching = {name: {thread.role for thread in threads if thread.body == name and thread.form == "modelled"
                           and thread.hand == screw.thread.hand and isclose(thread.pitch_mm, screw.thread.pitch_mm)}
                    for name in (screw.moving, screw.fixed)}
        if not any(a in matching[screw.moving] and b in matching[screw.fixed]
                   for a, b in (("external", "internal"), ("internal", "external"))):
            raise ValueError(f"{screw.name}: give both bodies matching opposite thread declarations")
    # Copy individually so identical instances with different names stay distinct in STEP.
    named = [deepcopy(shape) for shape in original.values()]
    for name, shape in zip(original, named):
        shape.label = name
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        step = stage / "assembly.step"
        if not export_step(Compound(label="assembly", children=named), step, unit=Unit.MM):
            raise ValueError("STEP export failed")
        checked, stats = roundtrip(original, step, step_volume_mm3)
        measured = measure_all(original, checked, dimensions, readings, stats, step_volume_mm3)
        check_fits(original, dimensions, readings, fits)
        fit_rows, overlaps = check_fits(checked, dimensions, readings, fits)
        for name, solid in checked.items():
            try:
                hint = mesh_hint.get(name) if isinstance(mesh_hint, Mapping) else mesh_hint
                stats[name]["stl"] = export_checked(stage / f"{name}.stl", solid, mesh_mm, mesh_hint=hint)
            except ValueError as exc:
                raise ValueError(f"{name}: {exc}") from exc
        report = {"ok": True, "units": "mm", "mesh_limit_mm": mesh_mm, "step_volume_limit_mm3": step_volume_mm3,
                  "bodies": stats,
                  "dimensions": measured, "fits": fit_rows, "overlap": overlaps, "threads": thread_rows,
                  "sections": write_sections(stage, checked, sections or {})}
        if screws:
            report["screws"] = [screw.check_play(checked, VOLUME_MM3) for screw in screws]
            plan = {"parts": list(checked), "leave": sorted(set(checked) - moving),
                    "remove": [screw.removal() for screw in screws]}
            manifest = {"units": "mm", "stl": {name: f"{name}.stl" for name in checked}}
            (stage / "screw-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
            (stage / "screw-meshes.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if drawing is not None:
            from precision_drawing import write_drawing

            report["drawing"] = write_drawing(stage, drawing, checked, report, sections or {})
        (stage / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_sheet(stage / "measurements.md", report)
        stage.rename(folder)
    return report
