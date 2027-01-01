"""A4 drawings of STEP readback geometry and its measured dimensions."""

from dataclasses import dataclass
from math import ceil, floor, hypot, isclose
from xml.etree import ElementTree as XML

import ezdxf
from build123d import Compound, Plane, section
from ezdxf.enums import TextEntityAlignment
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.GCPnts import GCPnts_QuasiUniformDeflection

from precision import dimension_number, signed_delta

WIDTH, HEIGHT = 297, 210  # A4 landscape, paper millimetres
PLOT_MM = 0.015
STYLES = {
    "frame": ("#59616b", 0.25), "view": ("#171e27", 0.30), "section": ("#171e27", 0.35),
    "hatch": ("#657180", 0.15), "dimension": ("#344156", 0.20), "rule": ("#a4adb8", 0.15),
}


@dataclass(frozen=True)
class Mark:
    dimension: str
    point: tuple  # local view X/Y, mm


@dataclass(frozen=True)
class CutLine:
    label: str
    start: tuple
    end: tuple


@dataclass(frozen=True)
class View:
    name: str
    plane: Plane
    cut: bool = False
    marks: tuple = ()
    # Automatic overall dimension on each cardinal axis, if specified.
    axes: tuple = (None, None)
    cut_line: CutLine | None = None


@dataclass(frozen=True)
class Drawing:
    title: str
    views: tuple = ()


class Paper:
    """Single paper-space geometry for both output formats."""

    def __init__(self):
        self.paths, self.labels = [], []

    def path(self, points, layer):
        points = list(points)
        if len(points) > 1:
            self.paths.append((points, layer))

    def line(self, a, b, layer="dimension"):
        self.path((a, b), layer)

    def box(self, x, y, w, h, layer="frame"):
        self.path(((x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)), layer)

    def text(self, x, y, value, size=2.75, *, align="start", rotation=0):
        self.labels.append((x, y, value, size, align, rotation))

    def save(self, folder, name):
        svg = XML.Element("svg", xmlns="http://www.w3.org/2000/svg", width=f"{WIDTH}mm", height=f"{HEIGHT}mm",
                          viewBox=f"0 0 {WIDTH} {HEIGHT}")
        XML.SubElement(svg, "rect", width=str(WIDTH), height=str(HEIGHT), fill="white")
        dxf = ezdxf.new("R2013", units=ezdxf.units.MM)
        dxf.layouts.rename(dxf.layout().name, "A4 Drawing")
        dxf.layouts.set_active_layout("A4 Drawing")
        space = dxf.layout("A4 Drawing")
        space.page_setup(size=(WIDTH, HEIGHT), margins=(0, 0, 0, 0), units="mm", name="A4")
        dxf.header["$TILEMODE"] = 0
        for layer, (_, width) in STYLES.items():
            dxf.layers.new(layer, dxfattribs={"lineweight": round(width * 100)})
        dxf.layers.new("text")
        for points, layer in self.paths:
            color, width = STYLES[layer]
            XML.SubElement(svg, "polyline", points=" ".join(f"{x:.5f},{y:.5f}" for x, y in points),
                           stroke=color, attrib={"stroke-width": str(width), "fill": "none", "stroke-linejoin": "round"})
            space.add_lwpolyline([(x, HEIGHT - y) for x, y in points], dxfattribs={"layer": layer})
        for x, y, value, size, anchor, rotation in self.labels:
            attrs = {"x": str(x), "y": str(y), "font-size": str(size), "font-family": "monospace",
                     "fill": "#171e27", "text-anchor": anchor}
            if rotation:
                attrs["transform"] = f"rotate({rotation} {x} {y})"
            XML.SubElement(svg, "text", attrs).text = value
            justify = {"start": TextEntityAlignment.LEFT, "middle": TextEntityAlignment.CENTER,
                       "end": TextEntityAlignment.RIGHT}[anchor]
            # DXF text height is cap height while SVG font-size is em height.
            space.add_text(value, height=size * 0.73, rotation=-rotation,
                           dxfattribs={"layer": "text"}).set_placement((x, HEIGHT - y), align=justify)
        XML.indent(svg, space="  ")
        XML.ElementTree(svg).write(folder / f"{name}.svg", encoding="utf-8", xml_declaration=True)
        dxf.saveas(folder / f"{name}.dxf")


def polyline(edge):
    curve = BRepAdaptor_Curve(edge.wrapped)
    points = GCPnts_QuasiUniformDeflection(curve, PLOT_MM)
    if not points.IsDone():
        raise ValueError("could not plot a CAD edge")
    result = [(points.Value(i).X(), points.Value(i).Y()) for i in range(1, points.NbPoints() + 1)]
    if not edge.is_forward:
        result.reverse()
    return result


def view_paths(view, bodies):
    if view.cut:
        cut_paths, faces = [], []
        for index, body in enumerate(bodies.values()):
            cut = view.plane.to_local_coords(section(body, view.plane))
            for face in cut.faces():
                wires = []
                for wire in face.wires():
                    segments = [polyline(edge) for edge in wire.order_edges()]
                    cut_paths.extend(segments)
                    wires.extend(segments)
                faces.append((wires, (-1) ** index))
        return cut_paths, faces
    solid = Compound(list(bodies.values()))
    at = view.plane.origin
    # Pass tuples so a world origin of (0, 0, 0) is a valid look-at point.
    edges, _ = solid.project_to_viewport(tuple(at + view.plane.z_dir * 1000), tuple(view.plane.y_dir), tuple(at))
    return [polyline(edge) for edge in edges], []


def hatch(paper, paths, direction):
    segments = [(a, b) for line in paths for a, b in zip(line, line[1:])]
    levels = [x + direction * y for pair in segments for x, y in pair]
    if not levels:
        return
    for k in range(ceil(min(levels) / 2), floor(max(levels) / 2) + 1):
        level = k * 2 + 0.173  # keep lines away from common coordinate-grid vertices
        hits = []
        for (x0, y0), (x1, y1) in segments:
            a, b = x0 + direction * y0, x1 + direction * y1
            if min(a, b) <= level < max(a, b):
                hits.append(y0 + (y1 - y0) * (level - a) / (b - a))
        hits.sort()
        for a, b in zip(hits[::2], hits[1::2]):
            paper.line((level - direction * a, a), (level - direction * b, b), "hatch")


def label_width(value, size):
    # The drawings use one monospace advance per character, with a layout reserve.
    return len(value) * size * 0.66


def wrap(value, width, size):
    limit = max(1, int(width / (size * 0.66)))
    words, lines = str(value).split(), []
    line = ""
    for word in words:
        if line and len(line) + 1 + len(word) > limit:
            lines.append(line)
            line = ""
        while len(word) > limit:
            lines.append(word[:limit])
            word = word[limit:]
        line = f"{line} {word}" if line else word
    return [*lines, line] if line else lines


def scale_label(scale):
    return f"{scale:g}:1" if scale >= 1 else f"1:{1 / scale:g}"


def display_size(row, key):
    value, deviations = row[key], row.get("tolerance", ())
    if "uncertainty_mm" in row and deviations:
        compact = f"{value:.2f}"
        threshold = min((abs(d) for d in deviations if d), default=0) / 10
        if abs(float(compact) - value) <= threshold:
            return compact
    return dimension_number(value, deviations, digits=7)


def tolerance_label(row):
    if "tolerance" not in row:
        return "—"
    lo, hi = row["tolerance"]
    return f"±{signed_delta(hi)[1:]}" if -lo == hi else f"{signed_delta(lo)}/{signed_delta(hi)}"


def size_label(row):
    nominal = display_size(row, "reference") + " " + tolerance_label(row) if "reference" in row else display_size(row, "cad")
    return nominal + (" A" if row["measurement"] == "assumed" else "")


def arrow(paper, tip, dx, dy):
    x, y = tip
    paper.path(((x + dx - dy * 0.33, y + dy + dx * 0.33), tip,
                (x + dx + dy * 0.33, y + dy - dx * 0.33)), "dimension")


def width_dimension(paper, left, right, bottom, row):
    y = bottom + 4
    value = size_label(row)
    for x, inward in ((left, 1.3), (right, -1.3)):
        paper.line((x, bottom + 1), (x, y + 1.2))
        arrow(paper, (x, y), inward, 0)
    paper.line((left, y), (right, y))
    paper.text((left + right) / 2, y + 3.4, value, align="middle")


def height_dimension(paper, left, top, bottom, row):
    x = left - 4
    for y, inward in ((top, 1.3), (bottom, -1.3)):
        paper.line((x - 1.2, y), (left - 1, y))
        arrow(paper, (x, y), 0, inward)
    paper.line((x, top), (x, bottom))
    paper.text(x - 1.3, (top + bottom) / 2, size_label(row), align="middle", rotation=-90)


def cutting_plane(paper, start, end, label):
    x, y = start
    length = hypot(end[0] - x, end[1] - y)
    if length < 6 or len(label) != 1 or not label.isalpha():
        raise ValueError("cutting plane needs two distinct points and a single-letter mark")
    dx, dy = (end[0] - x) / length, (end[1] - y) / length
    for i in range(ceil(length / 5)):
        a, b = i * 5, min(i * 5 + 3, length)
        if b > a:
            paper.line((x + dx * a, y + dy * a), (x + dx * b, y + dy * b))
    for px, py in (start, end):
        tip = px + 2.4 * dy, py - 2.4 * dx
        paper.line((px, py), tip)
        arrow(paper, tip, -dy, dx)
        paper.text(px - 0.8 * dy, py + 3.0 * dx, label, 2.65, align="middle")


def extent_label(view, values, name, direction, span):
    axis = max(range(3), key=lambda i: abs(direction[i]))
    row = values.get(name, {})
    if (row.get("kind") != "extent" or not name.endswith("." + "xyz"[axis])
            or not isclose(abs(direction[axis]), 1., rel_tol=0, abs_tol=1e-9)
            or not isclose(row["cad"], span, abs_tol=2 * PLOT_MM)):
        raise ValueError(f"{view.name}: {name!r} must be an extent on the displayed axis spanning the full view; "
                         "use a leader for a local dimension")
    return row


def draw_view(paper, view, paths, faces, top, ids, values):
    if not paths or not any(paths):
        raise ValueError(f"drawing view {view.name!r} has no geometry")
    coords = [p for path in paths for p in path]
    lo_x, hi_x = min(p[0] for p in coords), max(p[0] for p in coords)
    lo_y, hi_y = min(p[1] for p in coords), max(p[1] for p in coords)
    if min(hi_x - lo_x, hi_y - lo_y) <= 0:
        raise ValueError(f"drawing view {view.name!r} has collapsed bounds")
    if len(view.marks) > 4:
        raise ValueError(f"use up to four leaders per view ({view.name})")
    geo_width = 101 if view.marks else 118
    fit = min(geo_width / (hi_x - lo_x), 34 / (hi_y - lo_y))
    scales = (20, 10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
    scale = next((candidate for candidate in scales if candidate <= fit), fit)
    mid_x, mid_y = (lo_x + hi_x) / 2, (lo_y + hi_y) / 2
    x_center = 76 if view.marks else 79
    y_center = top + 24

    def project(point):
        x, y = point
        return x_center + (x - mid_x) * scale, y_center - (y - mid_y) * scale

    heading = f"{view.name.upper()}   {scale_label(scale)}"
    paper.text(12, top + 2.4, heading, 3.3)
    for wires, direction in faces:
        hatch(paper, [[project(p) for p in run] for run in wires], direction)
    for line in paths:
        paper.path([project(p) for p in line], "section" if view.cut else "view")
    left, bottom = project((lo_x, lo_y))
    right, upper = project((hi_x, hi_y))
    if view.cut_line:
        cut = view.cut_line
        start, end = project(cut.start), project(cut.end)
        if not all(16 < x < 144 and top + 6 < y < top + 42 for x, y in (start, end)):
            raise ValueError(f"cutting-plane marks leave the drawing panel ({view.name})")
        cutting_plane(paper, start, end, cut.label)
    if view.axes[0]:
        row = extent_label(view, values, view.axes[0], tuple(view.plane.x_dir), hi_x - lo_x)
        width_dimension(paper, left, right, bottom, row)
    if view.axes[1]:
        row = extent_label(view, values, view.axes[1], tuple(view.plane.y_dir), hi_y - lo_y)
        height_dimension(paper, left, upper, bottom, row)
    selected = [(project(mark.point), ids[mark.dimension]) for mark in view.marks]
    for point, tag in selected:
        x, y = point
        if not left - 0.5 <= x <= right + 0.5 or not upper - 0.5 <= y <= bottom + 0.5:
            raise ValueError(f"leader {tag} is outside {view.name}")
    for i, (point, tag) in enumerate(sorted(selected, key=lambda row: row[0][1])):
        y = top + 12 + 7 * i
        paper.path((point, (132, y), (139, y)), "dimension")
        arrow(paper, point, (132 - point[0]) * 1.4 / hypot(132 - point[0], y - point[1]),
              (y - point[1]) * 1.4 / hypot(132 - point[0], y - point[1]))
        paper.text(140, y + 0.8, tag)


def table_entries(report):
    ids, entries = {}, []
    for name, row in report["dimensions"].items():
        tag = ids[name] = f"D{len(entries) + 1:02}"
        evidence = "ASSUMED" if row["measurement"] == "assumed" else "MEASURED"
        reference = display_size(row, "reference") if "reference" in row else "—"
        caption = name.replace("_", " ").replace(".", " ")
        if caption.rsplit(" ", 1)[-1] in ("x", "y", "z"):
            caption = caption[:-1] + caption[-1].upper()
        cad, tol = display_size(row, "cad"), tolerance_label(row)
        columns = cad, reference, tol, evidence
        if any(label_width(value, 2.65) > width for width, value in zip((20, 17, 24, 16), columns)):
            entries.append((tag, f"{caption}. CAD {cad}. Ref. {reference}. Limit deltas {tol}. {evidence}."))
        else:
            entries.append((tag, caption, *columns))
    for i, (name, row) in enumerate(report["fits"].items(), 1):
        tag = ids[f"fit:{name}"] = f"F{i:02}"
        a, b = row["gap_mm"]
        notes = f"{name}, {row['kind']}. CAD {row['cad_gap_mm']:+.5g} mm, limits {a:+.5g} to {b:+.5g} mm."
        entries.append((tag, notes))
    for i, row in enumerate(report["threads"], 1):
        tag = ids[f"thread:{i}"] = f"T{i:02}"
        notes = (f"{row['body']}, {row['designation']}. {row['standard']}. "
                 f"Pitch {row['pitch_mm']:.6g} mm, {row['form']}. {row['where']}")
        entries.append((tag, notes))
    for i, row in enumerate(report.get("screws", ()), 1):
        tag = ids[f"screw:{row['name']}"] = f"S{i:02}"
        lo, hi = row["axial_play_limits_mm"]
        entries.append((tag, f"{row['name']}. Diametral play {row['diametral_play_mm']:g} mm. "
                             f"STEP axial play {lo:g} to {hi:g} mm."))
    return ids, entries


def data_pages(entries):
    pages, page, y = [], [], 32
    for entry in entries:
        tag, description, *rest = entry
        lines = wrap(description, 34 if rest else 115, 2.65)
        height = max(4.5, 3.25 * len(lines) + 1.2)
        if height > 149:
            raise ValueError(f"drawing entry {tag} is too long to print on A4")
        if y + height > 184:
            pages.append(page)
            page, y = [], 32
        page.append((y, y + height, tag, lines, rest))
        y += height
    return [*pages, page]


def write_drawing(folder, drawing, bodies, report, sections):
    title = drawing.title
    if not title.strip() or label_width(title, 4.4) > 260:
        raise ValueError("drawing title is empty or too long for A4")
    views = drawing.views or (View("Front", Plane.XZ, axes=("assembly.x", "assembly.z")),
                              View("Plan", Plane.XY, axes=("assembly.x", "assembly.y")),
                              *(View(f"Section {name}", plane, cut=True) for name, plane in sections.items()))
    ids, entries = table_entries(report)
    data = data_pages(entries)
    page_count = max(len(data), ceil(len(views) / 3))
    filenames = []
    for page in range(page_count):
        paper = Paper()
        paper.box(8, 8, WIDTH - 16, HEIGHT - 16)
        paper.line((8, 20), (WIDTH - 8, 20), "rule")
        paper.line((154, 20), (154, 188), "rule")
        paper.line((8, 188), (WIDTH - 8, 188), "rule")
        paper.text(12, 16.3, title, 4.4)
        paper.text(12, 193.4, "Lengths in mm. Volumes in mm³. A / ASSUMED means no physical measurement.")
        paper.text(12, 198.0, "STEP is the dimensional master. DXF is paper space at the printed view scales.")
        paper.text(285, 198.0, f"A4   {page + 1}/{page_count}", align="end")
        for i, view in enumerate(views[page * 3:page * 3 + 3]):
            paths, faces = view_paths(view, bodies)
            draw_view(paper, view, paths, faces, 24 + i * 54, ids, report["dimensions"])
        if page < len(data):
            for x, label in ((158, "ID"), (168, "DIMENSION / NOTE"), (203, "CAD"), (224, "REF."),
                             (243, "LIMIT DELTAS"), (269, "EVIDENCE")):
                paper.text(x, 28, label, 2.45)
            paper.line((157, 29.4), (285, 29.4), "frame")
            for a, b, tag, lines, rest in data[page]:
                paper.text(158, a + 1.1, tag, 2.65)
                for i, line in enumerate(lines):
                    paper.text(168, a + 1.1 + 3.25 * i, line, 2.65)
                for x, width, value in zip((203, 224, 243, 269), (20, 17, 24, 16), rest):
                    if label_width(value, 2.65) > width:
                        raise ValueError(f"drawing number in {tag} is too long for its column")
                    paper.text(x, a + 1.1, value, 2.65)
                paper.line((157, b - 2), (285, b - 2), "rule")
        name = "drawing" if page_count == 1 else f"drawing-{page + 1:02}"
        paper.save(folder, name)
        filenames.append({"svg": name + ".svg", "dxf": name + ".dxf"})
    return filenames
