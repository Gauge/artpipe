"""Unified CPU vectorise building block (block 10).

Converts raster icons, logos with lettering, line-art pages, flat-vector
characters, pixel sprites and cel/flat images into clean editable SVGs in
three explicit modes:
- ``silhouette``: monochrome closed foreground paths (from alpha or luminance,
  fixed or local adaptive threshold, or Manifold polygon contours with offset
  and stroke bands), preserving interior holes and letter counters.
- ``layered``: N-colour (or explicit ``palette``) vector layers with Oklab
  alpha defringing, normal-guided anti-aliased boundary unmixing, 8-connected
  minimum-area speckle absorption, and ``stacked`` (gap-free overlapping) or
  ``cutout`` (disjoint mosaic) layering.
- ``lineart``: dark/ink stroke extraction on transparent or opaque paper
  backgrounds (fixed or local adaptive threshold), preserving thin strokes and
  enclosed letter counters.

Uses pinned in-process ``resvg_py`` (0.5.0 / resvg 0.48.1) with pre-parse XML
safety validation for deterministic SVG rasterisation, VTracer 1.0.0 for curve
tracing, Manifold 3.2.1 for exact boolean contour offsets, ``transform`` for
image loading/scaling, ``recolour`` + ``checks.colour`` for perceptual colour
quantisation, and ``compose`` for target-scale light/dark preview sheets.

Heavy dependencies (NumPy, Pillow, OpenCV, SciPy) are imported lazily inside
runtime functions so planning and CLI startup stay stdlib-only.
"""

from __future__ import annotations

import importlib.util
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

import paths

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)

MODES = ("layered", "silhouette", "lineart")
TRACE_SOURCE = "spline"      # VTracer mode whose output is refitted in spline mode (measured, see REPORT.md)
DEFAULT_CORNER_DEG = 135.0   # anchors with an interior angle at or below this stay corners
SMOOTHING_PER_WIDTH = 0.08  # default fit tolerance as a share of the typical stroke/region width (measured)
LAYERED_SUBPIXEL = 3       # label-map upsampling before layered tracing (3x: fewest nodes at equal IoU, measured)
LAYERED_TRACER = "planar"  # "planar" (shared edges, measured default) or "vtracer"
DEFAULT_SMOOTHING = 0.35     # px: maximum deviation of fitted paths from the traced outline
CURVE_MODES = ("spline", "polygon", "pixel")
LAYERINGS = ("stacked", "cutout")
SPACES = ("oklab", "lab", "srgb")
INPUT_SOURCES = ("auto", "alpha", "luma", "luma_inv")

HEX_RGB_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_VIEWBOX_RE = re.compile(r"^\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$")
_PATH_CMD_RE = re.compile(r"([MmLlHhVvCcSsQqTtAaZz])([^MmLlHhVvCcSsQqTtAaZz]*)")
_PATH_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_CMD_ARITY = {
    "M": 2,
    "L": 2,
    "H": 1,
    "V": 1,
    "C": 6,
    "S": 4,
    "Q": 4,
    "T": 2,
    "A": 7,
    "Z": 0,
}
_FORBIDDEN_SVG_TAGS = frozenset({
    "script",
    "foreignobject",
    "iframe",
    "embed",
    "object",
    "audio",
    "video",
})
_SHAPE_TAGS = frozenset({"path", "polygon", "polyline", "rect", "circle", "ellipse"})

_RESVG_MOD = None
_VTRACER_VER_CACHE: dict[str, str] = {}


def _is_int(v) -> bool:
    return type(v) is int


def _is_num(v) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


# ---------------------------------------------------------------------------
# 1. Option validation (stdlib-only)
# ---------------------------------------------------------------------------

def validate_contours_config(config: dict) -> None:
    if not isinstance(config, dict):
        raise ValueError("contours must be an object")
    if set(config) - {"dpi", "offset_px", "offset_mm", "stroke_px", "fill_rule"}:
        raise ValueError("unknown contours field")
    if config.get("fill_rule", "nonzero") not in ("nonzero", "evenodd"):
        raise ValueError("expected nonzero or evenodd")
    for key in ("dpi", "offset_px", "offset_mm", "stroke_px"):
        v = config.get(key, 0)
        if type(v) not in (float, int) or not math.isfinite(v) or abs(v) > 100000:
            raise ValueError(f"invalid contours.{key}")
    if config.get("stroke_px", 0) < 0 or config.get("dpi", 1) <= 0:
        raise ValueError("stroke_px must be nonnegative and dpi positive")
    if "offset_mm" in config and ("dpi" not in config or "offset_px" in config):
        raise ValueError("offset_mm requires dpi and excludes offset_px")


def validate_preview_sizes(sizes) -> list[int]:
    if not isinstance(sizes, list) or not sizes:
        raise ValueError("preview_sizes must be a nonempty list of integer pixel sizes")
    for s in sizes:
        if type(s) is not int or s < 8 or s > 2048:
            raise ValueError("preview_sizes entries must be integers in 8..2048")
    if len(set(sizes)) != len(sizes):
        raise ValueError("preview_sizes must not contain duplicates")
    return list(sizes)


def validate_options(step: dict) -> None:
    """Stdlib-only validation for vectorise options."""
    mode = step.get("mode", "layered")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")

    curve_mode = step.get("curve_mode", "spline")
    if curve_mode not in CURVE_MODES:
        raise ValueError(f"curve_mode must be one of {list(CURVE_MODES)}")

    layering = step.get("layering", "stacked")
    if layering not in LAYERINGS:
        raise ValueError(f"layering must be one of {list(LAYERINGS)}")

    space = step.get("space", "oklab")
    if space not in SPACES:
        raise ValueError(f"space must be one of {list(SPACES)}")

    input_source = step.get("input_source", "auto")
    if input_source not in INPUT_SOURCES:
        raise ValueError(f"input_source must be one of {list(INPUT_SOURCES)}")

    colors = step.get("colors")
    if colors is not None:
        if not _is_int(colors) or not 1 <= colors <= 256:
            raise ValueError("colors must be an integer in 1..256")
        if mode in ("silhouette", "lineart") and colors != 1:
            raise ValueError(f"colors must be 1 (or omitted) when mode={mode!r}")

    palette = step.get("palette")
    if palette is not None:
        if mode != "layered":
            raise ValueError("palette is only supported in mode='layered'")
        if colors is not None:
            raise ValueError("specify either colors or palette, not both")
        if not isinstance(palette, list) or not 1 <= len(palette) <= 256:
            raise ValueError("palette must be a list of 1..256 #RRGGBB hex strings")
        for c in palette:
            if not isinstance(c, str) or not HEX_RGB_RE.fullmatch(c.strip()):
                raise ValueError("palette entries must be #RRGGBB hex strings")

    for key, lo, hi in (
        ("smoothing", 0.0, 64.0),
        ("corner_threshold", 0.0, 180.0),
    ):
        val = step.get(key)
        if val is not None and (not _is_num(val) or not lo <= float(val) <= hi):
            raise ValueError(f"{key} must be a number in {lo}..{hi}")

    for key, lo, hi in (
        ("min_area", 0, 4096),
        ("threshold", 1, 255),
        ("path_precision", 0, 8),
        ("subpixel", 1, 4),
        ("denoise", 0, 9),
        ("adaptive_window", 3, 255),
    ):
        val = step.get(key)
        if val is not None and (not _is_int(val) or not lo <= val <= hi):
            raise ValueError(f"{key} must be an integer in {lo}..{hi}")

    fill_color = step.get("fill_color")
    if fill_color is not None:
        if not isinstance(fill_color, str) or not HEX_RGB_RE.fullmatch(fill_color.strip()):
            raise ValueError("fill_color must be a #RRGGBB hex string")
        if mode == "layered" and step.get("contours") is None:
            raise ValueError("fill_color is only supported in silhouette, lineart or contours mode")

    paper = step.get("paper")
    if paper is not None:
        if not isinstance(paper, list) or len(paper) != 3 or any(not _is_int(v) or not 0 <= v <= 255 for v in paper):
            raise ValueError("paper must be an [R, G, B] integer list in 0..255")

    validate_preview_sizes(step.get("preview_sizes") or [32, 64, 128, 256])

    if step.get("contours") is not None:
        if mode != "silhouette":
            raise ValueError("contours requires mode='silhouette'")
        validate_contours_config(step["contours"])
    elif str(step.get("input", "")).lower().endswith(".json"):
        raise ValueError("polygon input requires contours")

    for gate in ("max_paths", "max_nodes"):
        val = step.get(gate)
        if val is not None and (not _is_int(val) or val < 1):
            raise ValueError(f"{gate} must be a positive integer")


# ---------------------------------------------------------------------------
# 2. Tool discovery & pinned safe SVG rasterisation (resvg-py 0.5.0)
# ---------------------------------------------------------------------------

def find_vtracer() -> str:
    bundled = paths.runtime_path("packages/vtracer/vtracer")
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("vtracer")
    if found:
        return found
    raise FileNotFoundError("vtracer binary not found in packages/vtracer/vtracer or PATH")


def vtracer_version(vtracer_bin: str) -> str:
    cached = _VTRACER_VER_CACHE.get(vtracer_bin)
    if cached is not None:
        return cached
    proc = subprocess.run([vtracer_bin, "--version"], capture_output=True, text=True, timeout=15)
    ver = proc.stdout.strip() or "unknown"
    _VTRACER_VER_CACHE[vtracer_bin] = ver
    return ver


def load_resvg():
    """Load pinned resvg_py (0.5.0 / resvg 0.48.1) from packages/resvg-py-0.5.0."""
    global _RESVG_MOD
    if _RESVG_MOD is not None:
        return _RESVG_MOD

    pkg_root = paths.runtime_path("packages/resvg-py-0.5.0")
    init_py = pkg_root / "resvg_py/__init__.py"
    if init_py.is_file():
        root_str = str(pkg_root)
        added = root_str not in sys.path
        if added:
            sys.path.insert(0, root_str)
        try:
            import resvg_py as mod
            _RESVG_MOD = mod
            return mod
        finally:
            if added and root_str in sys.path:
                sys.path.remove(root_str)

    spec = importlib.util.find_spec("resvg_py")
    if spec is not None:
        import resvg_py as mod
        _RESVG_MOD = mod
        return mod
    return None


def rasterizer_info() -> dict:
    mod = load_resvg()
    if mod is not None:
        return {
            "name": "resvg-py",
            "version": getattr(mod, "__version__", "0.5.0"),
            "resvg_version": getattr(mod, "__resvg_version__", "0.48.1"),
            "license": "MIT AND (Apache-2.0 OR MIT) AND BSD-3-Clause",
        }
    raise FileNotFoundError("No SVG rasteriser found (expected the pinned packages/resvg-py-0.5.0)")


def validate_svg_safe(svg_text: str) -> ET.Element:
    """Reject DTD/entity declarations, scripts, foreignObjects and external URIs before rendering."""
    if not isinstance(svg_text, str) or not svg_text.strip():
        raise ValueError("SVG document is empty")
    upper_head = svg_text.upper()
    if "<!DOCTYPE" in upper_head or "<!ENTITY" in upper_head:
        raise ValueError("unsafe SVG rejected: DOCTYPE and ENTITY declarations are forbidden")

    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValueError(f"invalid SVG XML: {exc}") from exc

    if root.tag.split("}", 1)[-1].lower() != "svg":
        raise ValueError("invalid SVG root element")

    for elem in root.iter():
        local_tag = elem.tag.split("}", 1)[-1].lower()
        if local_tag in _FORBIDDEN_SVG_TAGS:
            raise ValueError(f"unsafe SVG tag <{local_tag}> is forbidden")
        for attr_name, attr_val in elem.attrib.items():
            local_attr = attr_name.split("}", 1)[-1].lower()
            if local_attr.startswith("on"):
                raise ValueError(f"unsafe SVG event attribute {local_attr!r} is forbidden")
            if local_attr == "href" or attr_name == f"{{{XLINK_NS}}}href":
                v = str(attr_val).strip()
                if v and not v.startswith("#"):
                    raise ValueError(f"unsafe external SVG href {v[:64]!r} is forbidden")
            if "url(" in str(attr_val).lower():
                for m in re.finditer(r"url\(\s*['\"]?([^)'\"\s]+)", str(attr_val), flags=re.IGNORECASE):
                    ref = m.group(1).strip()
                    if ref and not ref.startswith("#"):
                        raise ValueError(f"unsafe external SVG url() reference {ref[:64]!r} is forbidden")
    return root


def rasterise_svg(
    svg_source: str | Path,
    width: int,
    height: int,
    *,
    out_png: str | Path | None = None,
    crisp_edges: bool = False,
    background: str | None = None,
    window: tuple[float, float, float, float] | None = None,
):
    """Safely rasterise SVG to an (H, W, 4) uint8 RGBA array (and optionally write out_png).
    `window` draws only a part: left, top, width and height as shares of the picture."""
    import numpy as np
    from PIL import Image

    w, h = int(width), int(height)
    if w < 1 or h < 1 or w > 16384 or h > 16384:
        raise ValueError(f"invalid target raster size {w}x{h}")

    if isinstance(svg_source, Path) or (isinstance(svg_source, str) and not svg_source.lstrip().startswith("<") and Path(svg_source).is_file()):
        svg_path = Path(svg_source)
        svg_text = svg_path.read_text(encoding="utf-8")
    else:
        svg_path = None
        svg_text = str(svg_source)

    root = validate_svg_safe(svg_text)

    mod = load_resvg()
    if mod is not None:
        if "viewBox" not in root.attrib:
            rw = _PATH_NUM_RE.findall(root.attrib.get("width", ""))
            rh = _PATH_NUM_RE.findall(root.attrib.get("height", ""))
            if rw and rh:
                root.set("viewBox", f"0 0 {rw[0]} {rh[0]}")
            else:
                root.set("viewBox", f"0 0 {w} {h}")
        if window:
            x, y, across, down = (float(v) for v in _PATH_NUM_RE.findall(root.attrib["viewBox"]))
            root.set("viewBox", f"{x + window[0] * across} {y + window[1] * down} {window[2] * across} {window[3] * down}")
        root.set("width", str(w))
        root.set("height", str(h))
        if "preserveAspectRatio" not in root.attrib:
            root.set("preserveAspectRatio", "none")
        render_svg = ET.tostring(root, encoding="unicode")
        shape_mode = "crisp_edges" if crisp_edges else "geometric_precision"
        png_bytes = mod.svg_to_bytes(
            svg_string=render_svg,
            dpi=96.0,
            background=background,
            skip_system_fonts=True,
            resources_dir=None,
            shape_rendering=shape_mode,
        )
        if out_png is not None:
            Path(out_png).write_bytes(png_bytes)
        with Image.open(io.BytesIO(png_bytes)) as im:
            return np.asarray(im.convert("RGBA"), dtype=np.uint8)

    raise FileNotFoundError("No SVG rasteriser found (expected the pinned packages/resvg-py-0.5.0)")


def uncovered(svg_text: str, inside, scale: int, tile: int = 8192):
    """Where an SVG drawn `scale` times as large as the mask `inside` leaves pixels of that mask open.
    A large picture is drawn in tiles, for the memory and for the largest side the rasteriser takes."""
    import numpy as np

    height, width = (n * scale for n in inside.shape)
    tile -= tile % scale
    out = np.empty((height, width), bool)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            w, h = min(tile, width - x), min(tile, height - y)
            part = rasterise_svg(svg_text, w, h, crisp_edges=True, window=(x / width, y / height, w / width, h / height))
            within = inside[y // scale : (y + h) // scale, x // scale : (x + w) // scale]
            out[y : y + h, x : x + w] = (part[..., 3] < 128) & within.repeat(scale, 0).repeat(scale, 1)
    return out


# ---------------------------------------------------------------------------
# 3. W3C SVG path geometry parser, coordinate rescaler & corner thresholding
# ---------------------------------------------------------------------------

def _fmt_coord(val: float, precision: int) -> str:
    if abs(val) < 1e-9:
        val = 0.0
    s = f"{val:.{precision}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def parse_path_d(d_str: str) -> list[tuple[str, list[list[float]]]]:
    """Parse an SVG path d attribute into [(cmd_char, [[arg0, ...], ...]), ...]."""
    out: list[tuple[str, list[list[float]]]] = []
    for match in _PATH_CMD_RE.finditer(d_str or ""):
        cmd = match.group(1)
        arity = _CMD_ARITY[cmd.upper()]
        if arity == 0:
            out.append((cmd, []))
            continue
        nums = [float(tok) for tok in _PATH_NUM_RE.findall(match.group(2))]
        tuples: list[list[float]] = []
        for idx in range(0, len(nums) - arity + 1, arity):
            tuples.append(nums[idx : idx + arity])
        if tuples:
            out.append((cmd, tuples))
    return out


def rescale_path_d(d_str: str, inv_scale: float, precision: int = 2) -> str:
    """Scale all spatial SVG path coordinates by inv_scale (preserving arc rotation and flags)."""
    if abs(inv_scale - 1.0) <= 1e-12:
        return d_str
    parts: list[str] = []
    for cmd, tuples in parse_path_d(d_str):
        cu = cmd.upper()
        if cu == "Z":
            parts.append("Z")
            continue
        rendered_tuples: list[str] = []
        for tup in tuples:
            if cu == "A":
                rx = _fmt_coord(tup[0] * inv_scale, precision)
                ry = _fmt_coord(tup[1] * inv_scale, precision)
                rot = _fmt_coord(tup[2], precision)
                la = "1" if int(round(tup[3])) else "0"
                sw = "1" if int(round(tup[4])) else "0"
                x = _fmt_coord(tup[5] * inv_scale, precision)
                y = _fmt_coord(tup[6] * inv_scale, precision)
                rendered_tuples.append(f"{rx},{ry} {rot} {la},{sw} {x},{y}")
            elif cu in ("H", "V"):
                rendered_tuples.append(_fmt_coord(tup[0] * inv_scale, precision))
            else:
                coords = [_fmt_coord(v * inv_scale, precision) for v in tup]
                pairs = [f"{coords[i]},{coords[i + 1]}" for i in range(0, len(coords), 2)]
                rendered_tuples.append(" ".join(pairs))
        parts.append(cmd + " ".join(rendered_tuples))
    return " ".join(parts)


def _path_to_subpaths_abs(d_str: str) -> list[dict]:
    """Convert an SVG path d string into absolute subpaths with anchor points and segment records."""
    subpaths: list[dict] = []
    cur: dict | None = None
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    prev_c2: tuple[float, float] | None = None
    prev_q1: tuple[float, float] | None = None

    for cmd, tuples in parse_path_d(d_str):
        rel = cmd.islower()
        cu = cmd.upper()
        if cu == "Z":
            if cur is not None:
                cur["closed"] = True
                if math.hypot(cx - sx, cy - sy) > 1e-6:
                    cur["segments"].append(("L", (cx, cy), (sx, sy), None, None))
                cx, cy = sx, sy
            prev_c2 = None
            prev_q1 = None
            continue

        for t_idx, tup in enumerate(tuples):
            if cu == "M":
                if t_idx == 0:
                    nx = (cx + tup[0]) if rel else tup[0]
                    ny = (cy + tup[1]) if rel else tup[1]
                    cur = {"start": (nx, ny), "closed": False, "segments": []}
                    subpaths.append(cur)
                    cx, cy = nx, ny
                    sx, sy = nx, ny
                else:
                    nx = (cx + tup[0]) if rel else tup[0]
                    ny = (cy + tup[1]) if rel else tup[1]
                    if cur is None:
                        cur = {"start": (cx, cy), "closed": False, "segments": []}
                        subpaths.append(cur)
                    cur["segments"].append(("L", (cx, cy), (nx, ny), None, None))
                    cx, cy = nx, ny
                prev_c2 = None
                prev_q1 = None
            else:
                if cur is None:
                    cur = {"start": (cx, cy), "closed": False, "segments": []}
                    subpaths.append(cur)
                if cu == "L":
                    nx = (cx + tup[0]) if rel else tup[0]
                    ny = (cy + tup[1]) if rel else tup[1]
                    cur["segments"].append(("L", (cx, cy), (nx, ny), None, None))
                    cx, cy = nx, ny
                    prev_c2 = None
                    prev_q1 = None
                elif cu == "H":
                    nx = (cx + tup[0]) if rel else tup[0]
                    cur["segments"].append(("L", (cx, cy), (nx, cy), None, None))
                    cx = nx
                    prev_c2 = None
                    prev_q1 = None
                elif cu == "V":
                    ny = (cy + tup[0]) if rel else tup[0]
                    cur["segments"].append(("L", (cx, cy), (cx, ny), None, None))
                    cy = ny
                    prev_c2 = None
                    prev_q1 = None
                elif cu == "C":
                    x1 = (cx + tup[0]) if rel else tup[0]
                    y1 = (cy + tup[1]) if rel else tup[1]
                    x2 = (cx + tup[2]) if rel else tup[2]
                    y2 = (cy + tup[3]) if rel else tup[3]
                    nx = (cx + tup[4]) if rel else tup[4]
                    ny = (cy + tup[5]) if rel else tup[5]
                    cur["segments"].append(("C", (cx, cy), (nx, ny), (x1, y1), (x2, y2)))
                    cx, cy = nx, ny
                    prev_c2 = (x2, y2)
                    prev_q1 = None
                elif cu == "S":
                    if prev_c2 is not None:
                        x1 = 2.0 * cx - prev_c2[0]
                        y1 = 2.0 * cy - prev_c2[1]
                    else:
                        x1, y1 = cx, cy
                    x2 = (cx + tup[0]) if rel else tup[0]
                    y2 = (cy + tup[1]) if rel else tup[1]
                    nx = (cx + tup[2]) if rel else tup[2]
                    ny = (cy + tup[3]) if rel else tup[3]
                    cur["segments"].append(("C", (cx, cy), (nx, ny), (x1, y1), (x2, y2)))
                    cx, cy = nx, ny
                    prev_c2 = (x2, y2)
                    prev_q1 = None
                elif cu == "Q":
                    qx = (cx + tup[0]) if rel else tup[0]
                    qy = (cy + tup[1]) if rel else tup[1]
                    nx = (cx + tup[2]) if rel else tup[2]
                    ny = (cy + tup[3]) if rel else tup[3]
                    cur["segments"].append(("Q", (cx, cy), (nx, ny), (qx, qy), None))
                    cx, cy = nx, ny
                    prev_q1 = (qx, qy)
                    prev_c2 = None
                elif cu == "T":
                    if prev_q1 is not None:
                        qx = 2.0 * cx - prev_q1[0]
                        qy = 2.0 * cy - prev_q1[1]
                    else:
                        qx, qy = cx, cy
                    nx = (cx + tup[0]) if rel else tup[0]
                    ny = (cy + tup[1]) if rel else tup[1]
                    cur["segments"].append(("Q", (cx, cy), (nx, ny), (qx, qy), None))
                    cx, cy = nx, ny
                    prev_q1 = (qx, qy)
                    prev_c2 = None
                elif cu == "A":
                    nx = (cx + tup[5]) if rel else tup[5]
                    ny = (cy + tup[6]) if rel else tup[6]
                    cur["segments"].append(("A", (cx, cy), (nx, ny), tuple(tup[:5]), None))
                    cx, cy = nx, ny
                    prev_c2 = None
                    prev_q1 = None
    return subpaths


def _signed_ring_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    acc = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _flatten_subpath(sp, per_curve: int = 6):
    """Dense point list of one parsed subpath (cubics and quadratics sampled), with anchor flags."""
    import numpy as np

    pts = [np.asarray(sp["start"], float)]
    anchor = [True]
    for kind, p0, p1, c1, c2 in sp["segments"]:
        p0 = np.asarray(p0, float)
        p1 = np.asarray(p1, float)
        if kind == "C":
            c1 = np.asarray(c1, float)
            c2 = np.asarray(c2, float)
            for t in np.linspace(0, 1, per_curve + 1)[1:]:
                u = 1 - t
                pts.append(u ** 3 * p0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t ** 3 * p1)
                anchor.append(t == 1.0)
        elif kind == "Q":
            c1 = np.asarray(c1, float)
            for t in np.linspace(0, 1, per_curve + 1)[1:]:
                u = 1 - t
                pts.append(u * u * p0 + 2 * u * t * c1 + t * t * p1)
                anchor.append(t == 1.0)
        else:
            pts.append(p1)
            anchor.append(True)
    P = np.asarray(pts)
    keep = np.ones(len(P), bool)
    keep[1:] = np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6
    P, A = P[keep], np.asarray(anchor)[keep]
    if sp["closed"] and len(P) > 1 and np.linalg.norm(P[0] - P[-1]) < 1e-6:
        P, A = P[:-1], A[:-1]
    return P, A


def _bezier(ctrl, t):
    import numpy as np

    u = 1 - t
    return (u ** 3)[:, None] * ctrl[0] + (3 * u * u * t)[:, None] * ctrl[1] + (3 * u * t * t)[:, None] * ctrl[2] + (t ** 3)[:, None] * ctrl[3]


def _fit_cubic(P, t_l, t_r, tol, depth=0):
    """Schneider fit of points P with unit end tangents; returns a list of 4x2 control arrays."""
    import numpy as np

    n = len(P)
    if n == 2:
        d = np.linalg.norm(P[1] - P[0]) / 3.0
        return [np.array([P[0], P[0] + t_l * d, P[1] + t_r * d, P[1]])]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(seg)])
    u = u / u[-1] if u[-1] > 0 else np.linspace(0, 1, n)
    for _ in range(4):
        b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u * u * (1 - u), u ** 3
        A1, A2 = b1[:, None] * t_l, b2[:, None] * t_r
        C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
        tmp = P - (b0 + b1)[:, None] * P[0] - (b2 + b3)[:, None] * P[-1]
        X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
        det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
        chord = np.linalg.norm(P[-1] - P[0])
        if abs(det) > 1e-12:
            al = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
            ar = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
        else:
            al = ar = chord / 3.0
        if al < 1e-6 * chord or ar < 1e-6 * chord or al > 2 * chord or ar > 2 * chord:
            al = ar = chord / 3.0
        ctrl = np.array([P[0], P[0] + t_l * al, P[-1] + t_r * ar, P[-1]])
        # Newton-Raphson reparameterisation.
        q = _bezier(ctrl, u)
        d1 = 3 * ((1 - u) ** 2)[:, None] * (ctrl[1] - ctrl[0]) + (6 * (1 - u) * u)[:, None] * (ctrl[2] - ctrl[1]) + (3 * u * u)[:, None] * (ctrl[3] - ctrl[2])
        d2 = (6 * (1 - u))[:, None] * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + (6 * u)[:, None] * (ctrl[3] - 2 * ctrl[2] + ctrl[1])
        num = np.sum((q - P) * d1, axis=1)
        den = np.sum(d1 * d1, axis=1) + np.sum((q - P) * d2, axis=1)
        step = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1), 0)
        u = np.clip(u - step, 0, 1)
        u[0], u[-1] = 0.0, 1.0
        u = np.maximum.accumulate(u)
    err = np.linalg.norm(_bezier(ctrl, u) - P, axis=1)
    worst = int(np.argmax(err))
    if err[worst] <= tol or depth > 12:
        return [ctrl]
    worst = min(max(worst, 1), n - 2)
    tc = P[worst + 1] - P[worst - 1]
    tc = tc / (np.linalg.norm(tc) or 1.0)
    return _fit_cubic(P[: worst + 1], t_l, -tc, tol, depth + 1) + _fit_cubic(P[worst:], tc, t_r, tol, depth + 1)


def simplify_lines_d(d_str: str, tolerance: float, *, precision: int = 2) -> str:
    """Douglas-Peucker each closed subpath to straight lines within `tolerance` px (polygon mode)."""
    import cv2
    import numpy as np

    if not tolerance or tolerance <= 0:
        return d_str
    out = []
    for sp in _path_to_subpaths_abs(d_str):
        P, _A = _flatten_subpath(sp)
        if len(P) >= 4 and sp["closed"]:
            Q = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), float(tolerance), True).reshape(-1, 2)
            P = Q if len(Q) >= 3 else P
        out.append("M" + " L".join(f"{_fmt_coord(float(x), precision)},{_fmt_coord(float(y), precision)}" for x, y in P)
                   + (" Z" if sp["closed"] else ""))
    return " ".join(out)


SNAP_CORNER_DEG = 112.5  # corners at most this sharp move onto a supplied exact position (pixel-outline turn)


def fit_points(P, *, closed: bool, tolerance: float, corner_deg: float = 135.0, anchors=None, snap=None,
               reach: float | None = None):
    """Fit a point sequence with few cubic Beziers within `tolerance` px, keeping corners sharp.

    Points whose interior angle (measured between points `reach` px away along the outline) is at most
    corner_deg are corners; the runs between corners are fitted by least-squares cubics (Schneider), split
    until every point lies within tolerance, or drawn as lines when straight within tolerance. Open
    sequences keep both ends. Returns segments [("L", p) | ("C", c1, c2, p)]: an open fit starts at P[0];
    a closed fit starts and ends at the point the last segment ends on. snap (n, 2, 2), optional, gives two
    candidate exact positions per point; a corner at most SNAP_CORNER_DEG sharp moves to the candidate
    farthest outside the chord it cuts.
    """
    import numpy as np

    P = np.array(P, float)
    n = len(P)
    A = np.ones(n, bool) if anchors is None else np.asarray(anchors, bool)
    reach = max(1.5, 3.0 * float(tolerance)) if reach is None else float(reach)
    if closed:
        seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        total = float(seg.sum())
        arc = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        ext = np.concatenate([arc - total, arc, arc + total])
        Pext = np.vstack([P, P, P])
        fwd = np.clip(np.searchsorted(ext, arc + reach + total), 0, 3 * n - 1)
        back = np.clip(np.searchsorted(ext, arc - reach + total, side="right") - 1, 0, 3 * n - 1)
    else:
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(arc[-1])
        Pext = P
        fwd = np.clip(np.searchsorted(arc, arc + reach), 0, n - 1)
        back = np.clip(np.searchsorted(arc, arc - reach, side="right") - 1, 0, n - 1)
    vb = Pext[back] - P
    vf = Pext[fwd] - P
    cosang = np.sum(vb * vf, axis=1) / np.maximum(np.linalg.norm(vb, axis=1) * np.linalg.norm(vf, axis=1), 1e-12)
    interior = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    if not closed:
        interior[0] = interior[-1] = 0.0
    big_enough = total > (4 * reach if closed else 2 * reach)
    cand = A & (interior <= corner_deg) if big_enough else np.zeros(n, bool)
    if not closed:
        cand[0] = cand[-1] = True

    def dist(i, j):
        d = abs(arc[i] - arc[j])
        return min(d, total - d) if closed else d

    corners = []
    for i in sorted(np.nonzero(cand)[0], key=lambda i: (interior[i], i)):
        if (not closed and i in (0, n - 1)) or all(dist(i, j) > reach for j in corners):
            corners.append(int(i))
    corners = sorted(set(corners))
    smooth = set()
    if closed and len(corners) < 2:
        # Loops need two breakpoints; extra ones are smooth joins with a shared tangent.
        first = corners[0] if corners else 0
        far = int(np.argmax(np.linalg.norm(P - P[first], axis=1)))
        for extra in ([first, far] if not corners else [far]):
            if extra not in corners:
                corners.append(extra)
                smooth.add(extra)
        if not cand.any() and first in corners:
            smooth.add(first)
        corners = sorted(corners)

    if snap is not None:
        for c in corners:
            if c in smooth or interior[c] > SNAP_CORNER_DEG:
                continue
            a_, b_ = Pext[back[c]], Pext[fwd[c]]
            chord = b_ - a_
            cn = np.linalg.norm(chord) or 1.0
            off = [abs(float(np.cross(chord, q - a_))) / cn for q in snap[c]]
            P[c] = snap[c][int(np.argmax(off))]
        Pext = np.vstack([P, P, P]) if closed else P

    def tangent_at(i):
        v = Pext[fwd[i]] - Pext[back[i]]
        return v / (np.linalg.norm(v) or 1.0)

    if closed:
        start = corners[0]
        Pc = np.vstack([np.roll(P, -start, axis=0), P[start:start + 1]])
        cs = [(c - start) % n for c in corners] + [n]
        orig = [(c, c in smooth) for c in corners] + [(corners[0], corners[0] in smooth)]
    else:
        Pc = P
        cs = corners
        orig = [(c, False) for c in corners]
    segs = []
    for k in range(len(cs) - 1):
        a, b = cs[k], cs[k + 1]
        run = Pc[a: b + 1]
        chord = float(np.linalg.norm(run[-1] - run[0]))
        dev = float(np.max(np.abs(np.cross(run[-1] - run[0], run - run[0])))) / chord if chord > 1e-9 else np.inf
        if len(run) == 2 or dev <= tolerance:
            segs.append(("L", run[-1]))
            continue
        t_l = run[1] - run[0]
        t_r = run[-2] - run[-1]
        t_l = tangent_at(orig[k][0]) if orig[k][1] else t_l / (np.linalg.norm(t_l) or 1.0)
        t_r = -tangent_at(orig[k + 1][0]) if orig[k + 1][1] else t_r / (np.linalg.norm(t_r) or 1.0)
        for ctrl in _fit_cubic(run, t_l, t_r, tolerance):
            segs.append(("C", ctrl[1], ctrl[2], ctrl[3]))
    return segs


def fit_path_d(d_str: str, tolerance: float, *, corner_deg: float = 135.0, precision: int = 2) -> str:
    """Refit every closed subpath of a traced path with fit_points; tolerance 0 returns the input."""
    import numpy as np

    if not tolerance or tolerance <= 0:
        return d_str

    def fmt(v):
        return _fmt_coord(float(v), precision)

    out = []
    for sp in _path_to_subpaths_abs(d_str):
        P, A = _flatten_subpath(sp)
        if len(P) < 4 or not sp["closed"]:
            out.append("M" + " L".join(f"{fmt(x)},{fmt(y)}" for x, y in P) + (" Z" if sp["closed"] else ""))
            continue
        segs = fit_points(P, closed=True, tolerance=tolerance, corner_deg=corner_deg, anchors=A)
        start = segs[-1][-1]
        parts = [f"M{fmt(start[0])},{fmt(start[1])}"]
        # The closing segment is implied by Z when it is a straight line.
        body = segs[:-1] if segs[-1][0] == "L" else segs
        for sg in body:
            parts.append(("C" + " ".join(f"{fmt(q[0])},{fmt(q[1])}" for q in sg[1:])) if sg[0] == "C"
                         else f"L{fmt(sg[1][0])},{fmt(sg[1][1])}")
        parts.append("Z")
        out.append(" ".join(parts))
    return " ".join(out)


def inspect_svg(svg_source: str | Path) -> dict:
    """Measure exact path, subpath, hole, node, command and colour facts of an SVG document."""
    if isinstance(svg_source, Path) or (isinstance(svg_source, str) and not svg_source.lstrip().startswith("<") and Path(svg_source).is_file()):
        svg_path = Path(svg_source)
        svg_text = svg_path.read_text(encoding="utf-8")
        byte_len = svg_path.stat().st_size
    else:
        svg_text = str(svg_source)
        byte_len = len(svg_text.encode("utf-8"))

    root = validate_svg_safe(svg_text)
    vb = root.attrib.get("viewBox", "")

    path_count = 0
    subpath_count = 0
    closed_subpaths = 0
    hole_subpaths = 0
    node_count = 0
    seg_counts = {"line": 0, "cubic": 0, "quad": 0, "arc": 0}
    fills_ordered: list[str] = []
    per_color: dict[str, dict] = {}

    def _walk_drawable(node):
        for child in node:
            ctag = child.tag.split("}", 1)[-1].lower()
            if ctag in ("defs", "clippath", "mask", "metadata", "title", "desc"):
                continue
            if ctag in _SHAPE_TAGS:
                yield child
            else:
                yield from _walk_drawable(child)

    for elem in _walk_drawable(root):
        tag = elem.tag.split("}", 1)[-1]
        path_count += 1
        raw_fill = elem.attrib.get("fill", "#000000").strip()
        fill_norm = raw_fill.lower() if HEX_RGB_RE.fullmatch(raw_fill) else raw_fill
        if fill_norm.lower() != "none":
            if fill_norm not in per_color:
                fills_ordered.append(fill_norm)
                per_color[fill_norm] = {"color": fill_norm, "path_count": 0, "subpath_count": 0, "node_count": 0}
            per_color[fill_norm]["path_count"] += 1

        if tag == "path":
            d_str = elem.attrib.get("d", "")
            sps = _path_to_subpaths_abs(d_str)
            subpath_count += len(sps)
            elem_nodes = 0
            areas: list[float] = []
            for sp in sps:
                if sp["closed"]:
                    closed_subpaths += 1
                pts = [sp["start"]]
                for kind, _p0, p1, _c1, _c2 in sp["segments"]:
                    pts.append(p1)
                    if kind == "L":
                        seg_counts["line"] += 1
                    elif kind == "C":
                        seg_counts["cubic"] += 1
                    elif kind == "Q":
                        seg_counts["quad"] += 1
                    elif kind == "A":
                        seg_counts["arc"] += 1
                sp_nodes = len(sp["segments"]) if sp["closed"] else (len(sp["segments"]) + 1)
                elem_nodes += max(1, sp_nodes)
                areas.append(_signed_ring_area(pts[:-1] if len(pts) > 1 and pts[0] == pts[-1] else pts))
            if len(areas) > 1:
                outer_sign = 1.0 if areas[0] >= 0.0 else -1.0
                fill_rule = elem.attrib.get("fill-rule", "nonzero").strip().lower()
                for a in areas[1:]:
                    if fill_rule == "evenodd" or (a * outer_sign < 0.0) or abs(a) < abs(areas[0]):
                        hole_subpaths += 1
            node_count += elem_nodes
            if fill_norm in per_color:
                per_color[fill_norm]["subpath_count"] += len(sps)
                per_color[fill_norm]["node_count"] += elem_nodes
        elif tag in ("polygon", "polyline"):
            nums = _PATH_NUM_RE.findall(elem.attrib.get("points", ""))
            pts_n = max(1, len(nums) // 2)
            subpath_count += 1
            if tag == "polygon":
                closed_subpaths += 1
            seg_counts["line"] += pts_n
            node_count += pts_n
            if fill_norm in per_color:
                per_color[fill_norm]["subpath_count"] += 1
                per_color[fill_norm]["node_count"] += pts_n
        else:
            subpath_count += 1
            closed_subpaths += 1
            node_count += 4
            if fill_norm in per_color:
                per_color[fill_norm]["subpath_count"] += 1
                per_color[fill_norm]["node_count"] += 4

    return {
        "viewBox": vb,
        "path_count": path_count,
        "subpath_count": subpath_count,
        "closed_subpath_count": closed_subpaths,
        "hole_subpath_count": hole_subpaths,
        "node_count": node_count,
        "segment_counts": seg_counts,
        "fills": sorted(per_color.keys()),
        "colors_in_order": [per_color[c] for c in fills_ordered],
        "color_count": len(per_color),
        "bytes": byte_len,
    }


def normalize_svg(
    svg_path: Path,
    width: int,
    height: int,
    *,
    coord_scale: float = 1.0,
    path_precision: int = 2,
    fill_color: str | None = None,
    palette_rgb=None,
    fit_tolerance: float | None = None,
    fit_lines: bool = False,
    corner_deg: float = 135.0,
    canonical_hex_lower: bool = False,
) -> dict:
    """Set the native viewBox, rescale subpixel coordinates, refit paths within fit_tolerance px, snap fills."""
    text = svg_path.read_text(encoding="utf-8")
    root = validate_svg_safe(text)
    inv_scale = 1.0 / float(coord_scale) if coord_scale and coord_scale != 1.0 else 1.0

    if inv_scale != 1.0 or "viewBox" not in root.attrib:
        root.set("viewBox", f"0 0 {width} {height}")
    if not root.get("width", "").endswith("mm"):
        root.set("width", str(width))
        root.set("height", str(height))

    pal_arr = None
    pal_hex: list[str] = []
    if palette_rgb is not None:
        import numpy as np
        from checks import colour
        pal_arr = np.asarray(palette_rgb, dtype=np.int32).reshape(-1, 3)
        pal_hex = [colour.rgb_to_hex(row, upper=not canonical_hex_lower) for row in pal_arr]

    paths_list = []
    fills = set()
    def _walk_drawable(node):
        for child in node:
            ctag = child.tag.split("}", 1)[-1].lower()
            if ctag in ("defs", "clippath", "mask", "metadata", "title", "desc"):
                continue
            if ctag in _SHAPE_TAGS:
                yield child
            else:
                yield from _walk_drawable(child)

    for elem in _walk_drawable(root):
        tag = elem.tag.split("}", 1)[-1]
        paths_list.append(elem)
        if tag == "path":
            d_val = elem.attrib.get("d", "")
            if inv_scale != 1.0 and d_val:
                d_val = rescale_path_d(d_val, inv_scale, precision=path_precision)
            if fit_tolerance and d_val:
                d_val = (simplify_lines_d(d_val, fit_tolerance, precision=path_precision) if fit_lines
                         else fit_path_d(d_val, fit_tolerance, corner_deg=corner_deg, precision=path_precision))
            elem.set("d", d_val)
            if fill_color is not None:
                cur = elem.attrib.get("fill", "#000000")
                if cur.lower() != "none":
                    elem.set("fill", fill_color)

        fval = elem.attrib.get("fill")
        if fval is None and pal_arr is not None:
            fval = "#000000"
        if fval and fval.lower() != "none" and HEX_RGB_RE.fullmatch(fval.strip()):
            if pal_arr is not None and len(pal_arr) > 0:
                from checks import colour
                rgb = colour.hex_to_rgb(fval)
                d2 = ((pal_arr[:, 0] - rgb[0]) ** 2 + (pal_arr[:, 1] - rgb[1]) ** 2 + (pal_arr[:, 2] - rgb[2]) ** 2)
                fval = pal_hex[int(d2.argmin())]
                elem.set("fill", fval)
            elif canonical_hex_lower:
                fval = fval.strip().lower()
                elem.set("fill", fval)
        if fval:
            fills.add(fval)

    normalized = ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
    svg_path.write_text(normalized, encoding="utf-8")
    return {
        "viewBox": root.attrib.get("viewBox"),
        "path_count": len(paths_list),
        "fills": sorted(fills),
        "bytes": svg_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 4. Manifold 3.2.1 exact polygon contour engine (unified with trace.contours)
# ---------------------------------------------------------------------------

def contour_rings(mask) -> list[list[tuple[int, int]]]:
    """One closed rectangle per visible scanline run; shared edges cancel in boolean union."""
    import numpy as np

    rows, edges = np.nonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    return [
        [(int(a), int(y)), (int(b), int(y)), (int(b), int(y + 1)), (int(a), int(y + 1))]
        for y, a, b in zip(rows[::2], edges[::2], edges[1::2])
    ]


def contour_intersections(paths_list) -> int:
    """Count non-adjacent edge contacts within and between supplied closed polygon rings."""
    def side(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    segments = []
    for i, path in enumerate(paths_list):
        for j, a in enumerate(path):
            b = path[(j + 1) % len(path)]
            segments.append((min(a[0], b[0]), max(a[0], b[0]), i, j, a, b))
    active, count = [], 0
    for left, right, i, j, a, b in sorted(segments):
        active = [s for s in active if s[0] >= left]
        for _, u, v, c, d in active:
            if i == u and abs(j - v) in (1, len(paths_list[i]) - 1):
                continue
            if max(min(a[1], b[1]), min(c[1], d[1])) > min(max(a[1], b[1]), max(c[1], d[1])):
                continue
            if side(a, b, c) * side(a, b, d) <= 0 and side(c, d, a) * side(c, d, b) <= 0:
                count += 1
        active.append((right, i, j, a, b))
    return count


def read_contour_paths(src: Path) -> tuple[tuple[int, int], list[list[list[float]]]]:
    doc = json.loads(Path(src).read_text(encoding="utf-8-sig"))
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("size"), list)
        or len(doc["size"]) != 2
        or "paths" not in doc
    ):
        raise ValueError("contour input expects size and paths")
    w, h = doc["size"]
    if any(type(v) is not int or not 1 <= v <= 8192 for v in (w, h)):
        raise ValueError("expected pixel size [width,height] in 1..8192")
    raw_paths = doc["paths"]
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("expected closed polygon paths")
    for ring in raw_paths:
        if not isinstance(ring, list) or any(
            not isinstance(p, list)
            or len(p) != 2
            or any(type(x) not in (float, int) or not 0 <= x <= limit for x, limit in zip(p, (w, h)))
            for p in ring
        ):
            raise ValueError("expected [x,y] points inside size")
        if ring and ring[0] == ring[-1]:
            ring.pop()
        if len(ring) < 3:
            raise ValueError("expected at least three points per closed path")
    return (w, h), raw_paths


def write_contour_svg(file: Path, shape, size: tuple[int, int], pad: int, color: str, dpi) -> list[list[list[float]]]:
    polys = shape.to_polygons()
    d = " ".join("M" + " L".join(f"{x + pad:.6f},{y + pad:.6f}" for x, y in ring) + " Z" for ring in polys)
    w, h = size
    width, height = (f"{w * 25.4 / dpi}mm", f"{h * 25.4 / dpi}mm") if dpi else (w, h)
    file.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {w} {h}"><path fill="{color}" fill-rule="nonzero" d="{d}"/></svg>\n',
        encoding="utf-8",
    )
    return [(ring + pad).tolist() for ring in polys]


def build_contours(
    step: dict,
    src: Path,
    dest: Path,
    temp: Path,
    rasterize_fn=None,
    *,
    svg_filename: str = "vector.svg",
):
    """Build exact Manifold 3.2.1 boolean contour SVG + contours.json."""
    import numpy as np
    from PIL import Image
    from capabilities.fracture.run import manifold

    mf = manifold()
    config = step["contours"]
    dpi = config.get("dpi")
    delta = config.get("offset_px", 0) + config.get("offset_mm", 0) * (dpi or 0) / 25.4
    stroke = config.get("stroke_px", 0)
    pad = math.ceil(max(0, delta + stroke / 2))
    supplied = Path(src).suffix.lower() == ".json"
    if supplied:
        (w, h), poly_paths = read_contour_paths(Path(src))
        contacts = contour_intersections(poly_paths)
    else:
        rgba = Image.fromarray(load_rgba(src)[0])
        in_mode = step.get("input_mode", "rgba")
        thresh = int(step.get("threshold", 128))
        if in_mode == "alpha_mask" or (in_mode == "rgba" and rgba.getextrema()[3][0] < 255):
            mask = np.asarray(rgba.getchannel("A")) >= thresh
        else:
            inverse = in_mode == "luma_inv"
            ground = Image.new("RGBA", rgba.size, "black" if inverse else "white")
            luma = np.asarray(Image.alpha_composite(ground, rgba).convert("L"))
            mask = (255 - luma if inverse else luma) < thresh
        w, h = rgba.size
        poly_paths = contour_rings(mask)
        contacts = None

    size = (w + 2 * pad, h + 2 * pad)
    if max(size) > 8192 or size[0] * size[1] > 16777216:
        raise ValueError("offset contour proof exceeds raster budget")
    rule = mf.FillRule.EvenOdd if config.get("fill_rule") == "evenodd" else mf.FillRule.NonZero
    raw = mf.CrossSection(poly_paths, rule)
    if raw.is_empty():
        raise ValueError("empty contour input")

    tolerance = step.get("simplify")
    if tolerance is None:
        tolerance = step.get("smoothing", 0) or 0
    clean = raw.simplify(tolerance) if tolerance else raw
    # Topology guard: never allow curve simplification to discard islands or enclosed counter holes.
    if tolerance and (clean.num_contour() != raw.num_contour() or len(clean.decompose()) != len(raw.decompose())):
        clean, tolerance = raw, 0
    error = (raw - clean).area() + (clean - raw).area()
    result = clean.offset(delta) if delta else clean
    if stroke:
        result = result.offset(stroke / 2) - result.offset(-stroke / 2)
    if result.is_empty():
        raise ValueError("contours collapsed after simplification or offset")

    color = step.get("fill_color") or "#000000"
    original = Path(temp) / "original.svg"
    if supplied:
        write_contour_svg(original, raw, size, pad, color, None)
        if rasterize_fn is not None:
            rasterize_fn(original, Path(temp) / "source.png", *size)
            with Image.open(Path(temp) / "source.png") as im:
                proof = im.convert("RGBA")
        else:
            arr = rasterise_svg(original, size[0], size[1])
            proof = Image.fromarray(arr, mode="RGBA")
    else:
        proof = Image.new("RGBA", size, color)
        proof.putalpha(Image.fromarray(np.pad(mask, pad).astype("uint8") * 255))

    out = write_contour_svg(Path(dest) / svg_filename, result, size, pad, color, dpi)
    (Path(dest) / "contours.json").write_text(json.dumps({"size": size, "paths": out}), encoding="utf-8")
    stats = dict(
        **config,
        applied_offset_px=delta,
        padding_px=pad,
        input_contacts=contacts,
        output_contacts=contour_intersections(out),
        input_vertices=raw.num_vert(),
        output_vertices=result.num_vert(),
        input_rings=raw.num_contour(),
        output_rings=result.num_contour(),
        applied_simplify_px=tolerance,
        simplification_area_error_px2=error,
    )
    return proof, stats


# ---------------------------------------------------------------------------
# 5. Raster loading (via transform), input facts, AA unmixing & mask extraction
# ---------------------------------------------------------------------------

def load_rgba(source, *, exif: str = "apply") -> tuple["np.ndarray", dict]:
    """Load any 8-bit, 16-bit or palette image via transform.load into an 8-bit RGBA array + source metadata."""
    import numpy as np
    import transform

    if isinstance(source, (str, Path)):
        r = transform.load(Path(source), exif=exif)
    elif isinstance(source, transform.Raster):
        r = source
    else:
        import compose
        r = compose._as_raster(source, exif=exif)

    orig_mode = r.mode
    orig_bits = r.bits
    if r.mode == "P":
        has_tr = r.transparency is not None
        exp = transform._expand_palette(r)
        px = exp.px.copy()
        if px.shape[2] == 4:
            px[px[..., 3] == 0, :3] = 0
        else:
            px = np.concatenate([px, np.full((*px.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
        rgba = px.astype(np.uint8)
    else:
        px = r.px
        if r.bits == 16:
            px8 = np.floor(px.astype(np.float64) * (255.0 / 65535.0) + 0.5).astype(np.uint8)
        else:
            px8 = px.astype(np.uint8, copy=True)
        if r.mode == "L":
            rgba = np.concatenate([np.repeat(px8, 3, axis=-1), np.full((*px8.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
        elif r.mode == "LA":
            rgba = np.concatenate([np.repeat(px8[..., :1], 3, axis=-1), px8[..., 1:2]], axis=-1)
            rgba[rgba[..., 3] == 0, :3] = 0
        elif r.mode == "RGB":
            rgba = np.concatenate([px8, np.full((*px8.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
        elif r.mode == "RGBA":
            rgba = px8
            rgba[rgba[..., 3] == 0, :3] = 0
        else:
            raise ValueError(f"unsupported raster mode {r.mode!r}")
        has_tr = bool(np.any(rgba[..., 3] < 250))

    if orig_mode == "P":
        has_tr = bool(has_tr or np.any(rgba[..., 3] < 250))

    h, w = rgba.shape[:2]
    info = {
        "size": {"w": int(w), "h": int(h)},
        "mode": orig_mode,
        "bits": int(orig_bits),
        "has_transparency": has_tr,
    }
    return rgba, info


def measure_input_facts(rgba, *, mode: str = "layered", threshold: int = 128, region=None) -> dict:
    """Measure objective raster suitability facts: gradients, soft alpha fringes, thin strokes and palette density.

    region (bool mask) limits the colour facts to the pixels that will be traced (the ink in lineart mode),
    so paper tone or lighting that is never traced does not count as a gradient.
    """
    import cv2
    import numpy as np
    from scipy import ndimage

    arr = np.asarray(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    alpha = arr[..., 3]
    has_tr = bool(np.any(alpha < 250))
    fg = (alpha >= threshold) if has_tr else np.ones((h, w), dtype=bool)
    if region is not None:
        fg = np.asarray(region, dtype=bool)
    fg_px = int(fg.sum())

    nonzero_a = int(np.sum(alpha > 0))
    soft_a = int(np.sum((alpha >= 1) & (alpha <= 254)))
    soft_alpha_share = round(soft_a / max(1, nonzero_a), 4)

    if fg_px == 0:
        return {
            "size": {"w": int(w), "h": int(h)},
            "foreground_pixels": 0,
            "unique_colors": 0,
            "flat_adjacency_share": 1.0,
            "gradient_ratio": 0.0,
            "has_gradients": False,
            "gradient_status": "none",
            "soft_alpha_share": soft_alpha_share,
            "thin_stroke_share": 0.0,
            "typical_width_px": 0.0,
        }

    rgb_fg = arr[fg, :3]
    packed = (rgb_fg[:, 0].astype(np.int32) << 16) | (rgb_fg[:, 1].astype(np.int32) << 8) | rgb_fg[:, 2].astype(np.int32)
    unique_colors = int(len(np.unique(packed)))

    # Distinguish wide smooth continuous gradients from 1-2 px anti-aliased step edges.
    k3 = np.ones((3, 3), dtype=np.uint8)
    grad3 = (cv2.dilate(arr[..., :3], k3) - cv2.erode(arr[..., :3], k3)).max(axis=-1)
    low_slope = grad3 <= 24

    rgb16 = arr[..., :3].astype(np.int16)
    mh = fg[:, 1:] & fg[:, :-1]
    mv = fg[1:, :] & fg[:-1, :]
    dh = np.max(np.abs(rgb16[:, 1:] - rgb16[:, :-1]), axis=-1)
    dv = np.max(np.abs(rgb16[1:, :] - rgb16[:-1, :]), axis=-1)
    total_pairs = int(mh.sum() + mv.sum())
    if total_pairs > 0:
        flat_pairs = int(np.sum(mh & (dh == 0)) + np.sum(mv & (dv == 0)))
        smooth_h = mh & (dh >= 1) & (dh <= 12) & low_slope[:, 1:] & low_slope[:, :-1]
        smooth_v = mv & (dv >= 1) & (dv <= 12) & low_slope[1:, :] & low_slope[:-1, :]
        grad_pairs = int(smooth_h.sum() + smooth_v.sum())
        flat_share = round(flat_pairs / total_pairs, 4)
        grad_ratio = round(grad_pairs / total_pairs, 4)
    else:
        flat_share = 1.0
        grad_ratio = 0.0

    has_gradients = bool(grad_ratio >= 0.25 and unique_colors > 48 and flat_share < 0.72)
    if not has_gradients:
        gradient_status = "none"
    elif mode == "layered":
        gradient_status = "banded"
    else:
        gradient_status = "unsupported"

    # Measure thin-stroke share on ink/foreground mask.
    if mode == "lineart" and not has_tr:
        luma = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2])
        stroke_mask = luma < threshold
    else:
        stroke_mask = fg
    st_px = int(stroke_mask.sum())
    if 0 < st_px < h * w:
        edt = ndimage.distance_transform_edt(stroke_mask)
        thin_share = round(float(np.sum(stroke_mask & (edt <= 1.6)) / st_px), 4)
        # Typical thickness: area over half the boundary length (exact for a long stroke of constant width).
        edge_px = int(np.sum(stroke_mask & ~ndimage.binary_erosion(stroke_mask)))
        typical_width = round(2.0 * st_px / max(1, edge_px), 3)
    else:
        thin_share = 0.0
        typical_width = float(max(h, w))

    return {
        "size": {"w": int(w), "h": int(h)},
        "foreground_pixels": fg_px,
        "unique_colors": unique_colors,
        "flat_adjacency_share": flat_share,
        "gradient_ratio": grad_ratio,
        "has_gradients": has_gradients,
        "gradient_status": gradient_status,
        "soft_alpha_share": soft_alpha_share,
        "thin_stroke_share": thin_share,
        "typical_width_px": typical_width,
    }


def default_smoothing(facts: dict) -> float:
    """Fit tolerance (px) used when the caller gives none: capped so thin strokes keep their width."""
    width = float(facts.get("typical_width_px") or 0.0)
    if width <= 0:
        return DEFAULT_SMOOTHING
    return round(min(DEFAULT_SMOOTHING, SMOOTHING_PER_WIDTH * width), 3)


UNMIX_POOR_RESIDUAL = 12.0  # sRGB levels: a pixel the nearby swatches explain worse than this is re-examined


def parts(count: int, size: int = 1 << 18):
    """Slices that take a long list of pixels a bit at a time, so that a large picture needs no more memory."""
    return (slice(i, i + size) for i in range(0, count, size))


def unmix_to_palette(rgb_u8, active_mask, palette_rgb, *, space: str = "oklab", sure_delta: float = 0.03, radius: int = 2,
                     accents: bool = False) -> "np.ndarray":
    """Label every active pixel with a palette index, resolving anti-aliased blends by coverage.

    Pixels within `sure_delta` (Oklab distance) of a swatch, on a patch of such pixels, keep it. Every other pixel is explained as a
    two-swatch mix a*A + (1-a)*B in sRGB, where A and B are swatches held by sure pixels within `radius`
    (all swatches if none are near); the pair with the smallest residual wins and the pixel takes A when
    a >= 0.5. An edge ramp between two regions therefore splits at half coverage instead of snapping to an
    unrelated third swatch that happens to lie near the blend (traced anti-aliased fringes).
    Returns int32 indices (-1 outside active_mask).
    """
    import cv2
    import numpy as np
    from checks import colour

    rgb = np.asarray(rgb_u8, dtype=np.uint8)
    act = np.asarray(active_mask, dtype=bool)
    pal = np.asarray(palette_rgb, dtype=np.float32).reshape(-1, 3)
    k = len(pal)
    h, w = act.shape
    idx = np.full((h, w), -1, np.int32)
    if k == 0 or not act.any():
        return idx
    conv = {"oklab": colour.srgb_to_oklab, "lab": lambda x: colour.srgb_to_lab(x) / 100.0, "srgb": lambda x: x / 255.0}[space]
    px, swatches = rgb[act], conv(pal.astype(np.float64))
    near, least = np.empty(len(px), np.int32), np.empty(len(px))
    for part in parts(len(px)):
        apart = conv(px[part].astype(np.float64))[:, None, :] - swatches[None, :, :]
        d = np.linalg.norm(apart, axis=-1)
        # With a palette fitted for accents, a grey pixel must not fall to a strong colour of its own lightness.
        near[part] = (np.linalg.norm(apart * [1.0, 3.0, 3.0], axis=-1) if accents else d).argmin(1)
        least[part] = d.min(1)
    if accents:  # shading, not blends between flat areas: there is nothing to unmix
        idx[act] = near
        return idx
    idx[act] = near
    if k == 1:
        return idx
    close = np.zeros((h, w), bool)
    close[act] = least <= (sure_delta if space != "srgb" else sure_delta * 2)
    # Sure pixels sit on a plateau: close to a swatch and with >= 2 of 8 neighbours close to the same one.
    # A blend can match an unrelated swatch exactly (black + white = grey), but not over a flat patch.
    sure = np.zeros((h, w), bool)
    k3 = np.ones((3, 3), np.float32)
    for a in range(k):
        m = (close & (idx == a)).astype(np.float32)
        sure |= (m > 0) & (cv2.filter2D(m, -1, k3, borderType=cv2.BORDER_CONSTANT) >= 3)
    unsure = act & ~sure
    if not unsure.any():
        return idx
    ker = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    uy, ux = np.nonzero(unsure)
    present = np.zeros((len(uy), k), bool)
    for a in range(k):
        present[:, a] = cv2.dilate((sure & (idx == a)).astype(np.uint8), ker)[uy, ux] > 0
    present[~present.any(1)] = True
    c = rgb[uy, ux].astype(np.float32)
    best_r = np.full(len(uy), np.inf, np.float32)
    best_l = idx[uy, ux].copy()
    for a in range(k):
        ra = np.linalg.norm(c - pal[a], axis=1)
        sel = present[:, a] & (ra < best_r)
        best_r[sel], best_l[sel] = ra[sel], a
        for b in range(a + 1, k):
            ok = present[:, a] & present[:, b]
            if not ok.any():
                continue
            seg = pal[a] - pal[b]
            L2 = float(seg @ seg)
            if L2 < 1e-6:
                continue
            t = np.clip(((c - pal[b]) @ seg) / L2, 0.0, 1.0)
            r = np.linalg.norm(c - (pal[b] + t[:, None] * seg), axis=1)
            sel = ok & (r < best_r - 1e-3)
            best_r[sel] = r[sel]
            best_l[sel] = np.where(t[sel] >= 0.5, a, b)
    # A line narrower than a plateau has no sure pixels of its own colour, so its pixels (that colour mixed
    # with a neighbour) are not explained by the nearby swatches. Those pixels may also mix any swatch with
    # a nearby one, when that explains them at least twice as well.
    poor = np.nonzero(best_r > UNMIX_POOR_RESIDUAL)[0]
    if len(poor):
        cp, pp = c[poor], present[poor]
        alt_r = np.full(len(poor), np.inf, np.float32)
        alt_l = best_l[poor].copy()
        for a in range(k):
            for b in range(k):
                if a == b:
                    continue
                ok = pp[:, b]
                seg = pal[a] - pal[b]
                L2 = float(seg @ seg)
                if L2 < 1e-6 or not ok.any():
                    continue
                t = np.clip(((cp - pal[b]) @ seg) / L2, 0.0, 1.0)
                r = np.linalg.norm(cp - (pal[b] + t[:, None] * seg), axis=1)
                sel = ok & (r < alt_r)
                alt_r[sel] = r[sel]
                alt_l[sel] = np.where(t[sel] >= 0.5, a, b)
        better = alt_r * 2.0 <= best_r[poor]
        best_l[poor[better]] = alt_l[better]
    idx[uy, ux] = best_l
    return idx


def clean_speckles_8conn(idx_map, fg_mask, min_area: int, *, preserve_each_color: bool = True) -> "np.ndarray":
    """Absorb 8-connected components smaller than min_area into nearest kept foreground neighbours."""
    import numpy as np
    from scipy import ndimage

    if min_area <= 1 or not np.any(fg_mask):
        return idx_map.copy()

    out = idx_map.copy()
    st8 = np.ones((3, 3), dtype=np.int32)
    keep = np.zeros_like(fg_mask, dtype=bool)
    for ci in np.unique(out[fg_mask]):
        m = fg_mask & (out == ci)
        lbl, n = ndimage.label(m, structure=st8)
        if n == 0:
            continue
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        big = sizes >= int(min_area)
        if preserve_each_color and not np.any(big):
            big[int(np.argmax(sizes))] = True
        keep |= big[lbl]

    speck = fg_mask & (~keep)
    if np.any(speck) and np.any(keep):
        _, nearest = ndimage.distance_transform_edt(~keep, return_distances=True, return_indices=True)
        out[speck] = out[nearest[0, speck], nearest[1, speck]]
    return out


UNDERLAP = 1.0           # source px an area runs under the neighbours drawn over it
FAINT = 1.2              # an area whose size in px times its Oklab distance to a neighbour is less is not seen on its own


def merge_faint(idx_map, fg_mask, palette_rgb, limit: float = FAINT) -> "np.ndarray":
    """Give small areas to the neighbour of the most similar colour when nobody would miss them.

    A painting falls into thousands of crumbs, one step of colour apart. What stands out stays, however small."""
    import numpy as np
    from checks import colour
    from scipy import ndimage

    out = np.where(fg_mask, idx_map, -1)
    lab = colour.srgb_to_oklab(np.asarray(palette_rgb, np.float64))
    apart = np.linalg.norm(lab[:, None] - lab[None], axis=-1)
    for _ in range(4):
        comp, count = np.zeros(out.shape, np.int64), 0
        for ci in np.unique(out[fg_mask]):
            found, n = ndimage.label(out == ci)
            comp[found > 0] = found[found > 0] + count
            count += n
        of = np.zeros(count + 1, np.int64)
        of[comp.ravel()] = out.ravel()
        size = np.bincount(comp.ravel(), minlength=count + 1)
        pairs = np.concatenate([np.stack([a.ravel(), b.ravel()], 1) for a, b in
                                ((comp[:, 1:], comp[:, :-1]), (comp[1:], comp[:-1]))])
        pairs = pairs[(pairs[:, 0] != pairs[:, 1]) & (pairs > 0).all(1)]
        pairs = np.unique(np.concatenate([pairs, pairs[:, ::-1]]), axis=0)
        a, b = pairs.T
        step = apart[of[a], of[b]]
        # Into something larger only, so two crumbs do not swap colours.
        good = (size[a] * step < limit) & ((size[b] > size[a]) | ((size[b] == size[a]) & (b < a)))
        a, b, step = a[good], b[good], step[good]
        if not len(a):
            break
        first = np.lexsort((-size[b], step, a))
        a, b = a[first], b[first]
        a, at = np.unique(a, return_index=True)
        new = of.copy()
        new[a] = of[b[at]]
        out = np.where(fg_mask, new[comp], out)
    return np.where(fg_mask, out, idx_map)


EDGE_REACH = 2.5         # difference of the two signed distances (px) up to which the source's own edge decides
SPOT = 60                # source px up to which a shape can be lost by moving its border
EDGE_BLEND = 12.0        # sRGB distance of a pixel from its swatch from which it is a blend
EDGE_STEP = 40.0         # sRGB distance of two swatches from which the blend between them can be read


def settle_edges(first, second, lead, rgb, palette_rgb, scale: int, *, skip=None, min_area: int = 4) -> "np.ndarray":
    """Move the border of two flat areas to where the picture's smoothed edge is half way between their colours.

    Labels are whole pixels, so a border made from them alone follows their stairs and a circle comes out wobbly."""
    import cv2
    import numpy as np
    from scipy import ndimage

    pal = np.asarray(palette_rgb, np.float32)
    rgb = np.asarray(rgb, np.float32)
    size = (first.shape[1], first.shape[0])
    # Only blended pixels tell where between them an edge runs. A hard edge is already where it belongs.
    mid = slice(scale // 2, None, scale)
    blend = np.linalg.norm(rgb - pal[first[mid, mid]], axis=-1) > EDGE_BLEND
    blend = cv2.dilate(blend.astype(np.uint8), np.ones((3, 3), np.uint8))
    ask = (lead < EDGE_REACH) & (cv2.resize(blend, size, interpolation=cv2.INTER_NEAREST) > 0)
    if skip is not None:
        ask &= cv2.resize(skip.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) == 0
    y, x = np.nonzero(ask)
    a, b = first[y, x], second[y, x]
    way = pal[a] - pal[b]
    long = (way * way).sum(1)
    clear = long > EDGE_STEP ** 2
    y, x, a, b, way, long = y[clear], x[clear], a[clear], b[clear], way[clear], long[clear]
    fine = cv2.resize(rgb, size, interpolation=cv2.INTER_LINEAR)[y, x]
    share = ((fine - pal[b]) * way).sum(1) / long
    off = np.linalg.norm(fine - (pal[b] + share[:, None] * way), axis=1)
    out = first.copy()
    change = (share < 0.5) & (off < 0.35 * np.sqrt(long))          # a third colour is not a blend of these two
    out[y[change], x[change]] = b[change]
    # Where noise breaks a border into crumbs, the larger area beside a crumb takes it.
    out = clean_speckles_8conn(out, np.ones(out.shape, bool), min_area * scale * scale)
    # A spot of a few pixels is all border. One that would mostly go keeps its first outline.
    moved = out != first
    for ci in np.unique(first[moved]):
        spots, n = ndimage.label(first == ci)
        size, gone = np.bincount(spots.ravel(), minlength=n + 1), np.bincount(spots[moved], minlength=n + 1)
        back = (size <= SPOT * scale * scale) & (gone > 0.3 * size)
        back[0] = False
        out = np.where(back[spots], first, out)
    return out


def settle_outline(up, sdf, cover, scale: int) -> "np.ndarray":
    """Move the outline of the mask `up` (`scale` times as large as `cover`) to where the soft rim is half covered.

    `sdf` is the signed distance to the outline in whole pixels, `cover` from 0 to 1. A line thinner than a pixel never
    covers one: with `most` as its fullest pixel, it is as wide as it should be where the cover falls to most (1 - most / 2)."""
    import cv2
    import numpy as np

    size = (up.shape[1], up.shape[0])
    rim = np.abs(sdf) <= 1.5
    beside = (sdf < -2) & (sdf > -5)
    # On uneven paper the ground has a cover of its own, and half of the ink's is not where the outline is.
    if ((cover >= 0.5) != (sdf > 0))[rim].mean() > 0.05 or beside.any() and np.percentile(cover[beside], 75) > 0.06:
        return up
    soft = ((cover > 0.06) & (cover < 0.94)).astype(np.uint8)
    ask = cv2.dilate(soft, np.ones((3, 3), np.uint8)) * rim
    ask = cv2.resize(ask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    fine = cv2.resize(cover.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    most = cv2.dilate(fine, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * scale + 1,) * 2))
    most = np.maximum(most, 0.2)
    return np.where(ask, fine >= most * (1 - most / 2), up)


INK_SHARE = 0.65         # share of the thin dark lines whose core is nearly black: then a picture is drawn in ink
INK_LIGHTNESS = 0.35     # Oklab lightness of nearly black
INK_STEP = 0.15          # a line is this much darker than both its sides
INK_WIDTH = 0.004        # half the width of a line at most, share of the longer side


def ink_lines(rgb, fg_mask, scale: int = 1):
    """The thin dark outlines of a drawing, found in its full colours: (mask `scale` times as large, seam, colour) or None.

    A line two pixels wide is mostly blends with what lies beside it. Reduced to a palette, those blends fall to one
    swatch here and to another there, and the line comes out dashed. Its cover, from the paper beside it (0) to the
    ink (1), is even along it. `seam` holds the line and its soft rim at the picture's own size."""
    import cv2
    import numpy as np
    from checks import colour
    from scipy import ndimage

    lab = colour.srgb_to_oklab(np.asarray(rgb, np.float64)).astype(np.float32)
    light = np.where(fg_mask, lab[..., 0], 1).astype(np.float32)
    half = max(2, round(INK_WIDTH * max(light.shape)))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1,) * 2)
    beside = cv2.morphologyEx(light, cv2.MORPH_CLOSE, disc)
    step = beside - light
    core = fg_mask & (step > INK_STEP) & (light <= cv2.erode(light, np.ones((3, 3), np.uint8)) + 1e-4)
    if core.sum() < 0.002 * fg_mask.sum() or (light[core] < INK_LIGHTNESS).mean() < INK_SHARE:
        return None
    dark = lab[core & (light <= np.median(light[core]))]
    ink = np.median(dark, axis=0)
    cover = np.clip(step / np.maximum(beside - ink[0], INK_STEP), 0, 1)
    cover[~fg_mask] = 0
    size = (light.shape[1] * scale, light.shape[0] * scale)
    fine = cv2.resize(cover, size, interpolation=cv2.INTER_CUBIC) if scale > 1 else cover
    # A line thinner than a pixel never covers one: its width is where it falls to half of its own peak.
    around = cv2.dilate(fine, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * scale + 1,) * 2))
    line = (fine >= 0.5 * np.clip(around, 0.5, 1)) & (fine > 0.2)
    found, n = ndimage.label(line, structure=np.ones((3, 3)))
    peak = ndimage.maximum(fine, found, np.arange(n + 1)) if n else np.zeros(1)
    size = np.bincount(found.ravel(), minlength=n + 1)
    keep = (peak >= 0.6) & (size >= 6 * scale * scale)
    keep[0] = False
    line = keep[found]
    seam = cv2.resize(line.astype(np.float32), light.shape[::-1], interpolation=cv2.INTER_AREA) > 0
    seam = ndimage.binary_dilation(seam) & ((cover > 0.08) | seam)
    return line, seam & fg_mask, colour.oklab_to_srgb(ink[None].astype(np.float64))[0]


def _clean_binary_mask(mask, min_area: int) -> "np.ndarray":
    """Remove 8-connected foreground dust < min_area while preserving enclosed counter holes >= min_area."""
    import numpy as np
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool).copy()
    if min_area <= 1 or not np.any(m):
        return m
    st8 = np.ones((3, 3), dtype=np.int32)
    lbl, n = ndimage.label(m, structure=st8)
    if n > 0:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        big = sizes >= int(min_area)
        if not np.any(big):
            big[int(np.argmax(sizes))] = True
        m = big[lbl]
    return m


def ink_coverage(luma, *, paper_luma: float | None = None, adaptive: bool = False, window: int = 31) -> tuple["np.ndarray", dict]:
    """Ink coverage 0..1 of dark marks on paper: (paper - luma) / (paper - ink).

    The paper level is the given paper luminance, else the 95th luminance percentile; with adaptive=True
    it is estimated per pixel by a grey closing (max filter over `window` px, then a box mean), which
    follows uneven lighting and paper tone. The ink level is the 0.5th percentile of pixels clearly darker
    than the paper. Returns (coverage float32, facts).
    """
    import cv2
    import numpy as np

    g = np.asarray(luma, dtype=np.float32)
    win = max(3, int(window) | 1)
    if adaptive:
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (win, win))
        paper = cv2.dilate(g, ker)
        paper = cv2.blur(paper, (win, win), borderType=cv2.BORDER_REPLICATE)
        paper = np.maximum(paper, g)
    else:
        level = float(paper_luma) if paper_luma is not None else float(np.percentile(g, 95))
        paper = np.full_like(g, level)
    dark = g < paper - 0.25 * np.maximum(paper - float(g.min()), 1.0)
    ink = float(np.percentile(g[dark], 0.5)) if np.any(dark) else float(g.min())
    span = np.maximum(paper - ink, 8.0)
    cov = np.clip((paper - g) / span, 0.0, 1.0).astype(np.float32)
    return cov, {"paper_luma": round(float(np.median(paper)), 1), "ink_luma": round(ink, 1),
                 "paper_luma_range": [round(float(paper.min()), 1), round(float(paper.max()), 1)]}


def extract_coverage_and_mask(
    rgba,
    *,
    mode: str,
    input_source: str = "auto",
    threshold: int = 128,
    adaptive: bool = False,
    adaptive_window: int = 31,
    paper: tuple[int, int, int] | None = None,
    min_area: int = 2,
) -> tuple["np.ndarray", "np.ndarray", str, dict]:
    """Return (fg_mask, coverage_u8, default_fill_hex, ink_facts) for silhouette or lineart.

    Alpha sources threshold alpha. Luminance sources threshold ink coverage (see ink_coverage), so
    threshold=128 keeps marks covering at least half a pixel on any paper tone.
    """
    import numpy as np
    from scipy import ndimage
    from checks import colour

    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[..., 3]
    has_tr = bool(np.any(alpha < 250))

    src_kind = input_source
    if src_kind == "auto":
        if mode == "silhouette":
            src_kind = "alpha" if has_tr else "luma"
        else:
            # Lineart: transparent cutouts use alpha-weighted ink darkness if RGB varies on opaque backdrop,
            # or alpha directly when background is transparent.
            if has_tr:
                fg_a = alpha >= threshold
                if np.any(fg_a):
                    rgb_fg = arr[fg_a, :3].astype(np.float32)
                    luma_fg = 0.299 * rgb_fg[:, 0] + 0.587 * rgb_fg[:, 1] + 0.114 * rgb_fg[:, 2]
                    white_share = float(np.mean(luma_fg > 235.0))
                    dark_share = float(np.mean(luma_fg < float(threshold)))
                    src_kind = "luma" if (white_share > 0.35 and dark_share > 0.01) else "alpha"
                else:
                    src_kind = "alpha"
            else:
                src_kind = "luma"

    ink_facts: dict = {}
    if src_kind == "alpha":
        cov = alpha.copy()
        mask = cov >= int(threshold)
    else:
        # Composite over the paper colour (white unless given) when transparency exists.
        pr, pg, pb = (int(v) for v in (paper if paper is not None else (255, 255, 255)))
        if has_tr:
            a_f = alpha.astype(np.float32) / 255.0
            r = arr[..., 0].astype(np.float32) * a_f + pr * (1.0 - a_f)
            g = arr[..., 1].astype(np.float32) * a_f + pg * (1.0 - a_f)
            b = arr[..., 2].astype(np.float32) * a_f + pb * (1.0 - a_f)
        else:
            r = arr[..., 0].astype(np.float32)
            g = arr[..., 1].astype(np.float32)
            b = arr[..., 2].astype(np.float32)
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        if src_kind == "luma_inv":
            luma = 255.0 - luma
        paper_l = None if paper is None else 0.299 * pr + 0.587 * pg + 0.114 * pb
        if src_kind == "luma_inv" and paper_l is not None:
            paper_l = 255.0 - paper_l
        cov_f, ink_facts = ink_coverage(luma, paper_luma=paper_l, adaptive=adaptive, window=adaptive_window)
        cov = np.clip(np.rint(cov_f * 255.0), 0, 255).astype(np.uint8)
        mask = cov >= int(threshold)
        if has_tr:
            mask &= alpha >= max(16, min(threshold, 64))
            cov = np.minimum(cov, alpha)
        elif mode == "silhouette":
            # A stamp or a logo has two tones. More of them, away from the edges, are the parts of a thing.
            away = ndimage.binary_erosion(mask, iterations=2) | ndimage.binary_erosion(~mask, iterations=2)
            if (between := float(((cov_f > .15) & (cov_f < .85) & away).mean())) > .1:
                ink_facts = {**ink_facts, "between_tones": round(between, 3)}

    if not np.any(mask):
        raise ValueError(f"{mode} extraction produced an empty foreground at threshold={threshold}")

    cleaned = _clean_binary_mask(mask, min_area)
    # Zero coverage on removed speckles so subpixel upsampling never resurrects removed dust.
    removed = mask & (~cleaned)
    if np.any(removed):
        cov = cov.copy()
        cov[removed] = 0

    # Determine representative fill colour from foreground pixels (darkest ink median for lineart, median RGB for silhouette).
    fg_valid = cleaned & (alpha > 0)
    if np.any(fg_valid) and (mode == "silhouette" or src_kind == "alpha"):
        med_rgb = np.median(arr[fg_valid, :3], axis=0).astype(np.uint8)
        auto_hex = colour.rgb_to_hex(med_rgb)
    else:
        auto_hex = "#000000"
    return cleaned, cov, auto_hex, ink_facts


# ---------------------------------------------------------------------------
# 6. Exact N-colour palette fitting & topological component safeguard
# ---------------------------------------------------------------------------

SWATCH_JND = 0.03    # Oklab distance below which two swatches are not reliably told apart (one JND)
PEAK_RADIUS = 0.02   # sRGB distance (0..1) for counting repeated identical-looking edge colours


def refine_redundant_swatches(edge_rgb, plateau_rgb, pal_rgb, *, min_support: int = 8):
    """Move near-duplicate swatches onto repeated colours that only occur in thin regions.

    Regions thinner than a 3x3 plateau (fine lines, small marks) never reach the plateau sample, so k-means
    can spend their slots splitting a large colour into near-duplicates. A swatch is redundant when it lies
    within half of SWATCH_JND (Oklab) of another swatch that owns more plateau pixels. Each redundant swatch moves
    to the densest edge-colour peak (at least min_support pixels within PEAK_RADIUS) farther than SWATCH_JND
    from every swatch. Returns (palette, swaps, moved-swatch mask).
    """
    import numpy as np
    from checks import colour

    lab = lambda a: colour.srgb_to_oklab(np.asarray(a, np.float64) * 255.0, scale="byte")
    pal = np.asarray(pal_rgb, np.float64) / 255.0
    edge = np.asarray(edge_rgb, np.float64).reshape(-1, 3) / 255.0
    plat = np.asarray(plateau_rgb, np.float64).reshape(-1, 3) / 255.0
    e_step = max(1, len(edge) // 3000)
    p_step = max(1, len(plat) // 20000)
    edge, plat = edge[::e_step], plat[::p_step]
    if len(edge) == 0 or len(pal) < 2:
        return np.asarray(pal_rgb, np.uint8), 0, np.zeros(len(pal_rgb), bool)
    edge_lab, plat_lab = lab(edge), lab(plat)
    dens = (np.linalg.norm(edge[:, None] - edge[None], axis=-1) <= PEAK_RADIUS).sum(1) * e_step
    swaps = 0
    placed = np.zeros(len(pal), bool)  # swatches moved onto thin-region peaks are kept
    while swaps < len(pal):
        pal_lab = lab(pal)
        sw = np.linalg.norm(pal_lab[:, None] - pal_lab[None], axis=-1) + np.eye(len(pal)) * 9
        owned = np.bincount(np.linalg.norm(plat_lab[:, None] - pal_lab[None], axis=-1).argmin(1), minlength=len(pal))
        # Redundant: closer than half a JND to another swatch; drop the one owning fewer plateau pixels.
        redundant = [i for i in range(len(pal)) if not placed[i] and sw[i].min() < SWATCH_JND / 2
                     and owned[i] <= owned[int(sw[i].argmin())]]
        if not redundant:
            break
        drop = min(redundant, key=lambda i: (owned[i], i))
        uncovered = np.linalg.norm(edge_lab[:, None] - pal_lab[None], axis=-1).min(1) > SWATCH_JND
        score = np.where(uncovered, dens, 0)
        best = int(score.argmax())
        if score[best] < min_support:
            break
        near = np.linalg.norm(edge - edge[best], axis=-1) <= PEAK_RADIUS
        pal = pal.copy()
        pal[drop] = np.median(edge[near], axis=0)
        placed[drop] = True
        swaps += 1
    return np.clip(np.rint(pal * 255.0), 0, 255).astype(np.uint8), swaps, placed


def _fit_exact_palette(rgb_pixels, target_k: int, *, space: str = "oklab", seed: int = 0,
                       accents: bool = False) -> "np.ndarray":
    """Fit up to target_k distinct 8-bit RGB swatches; split highest-spread clusters if k-means merges centroids."""
    import numpy as np
    import recolour

    pal = recolour.fit_palette(rgb_pixels, int(target_k), seed=seed, space=space, accents=accents)
    if len(pal) >= target_k:
        return pal[:target_k]

    packed = (
        (rgb_pixels[:, 0].astype(np.int32) << 16)
        | (rgb_pixels[:, 1].astype(np.int32) << 8)
        | rgb_pixels[:, 2].astype(np.int32)
    )
    uniq_packed, counts = np.unique(packed, return_counts=True)
    max_possible = min(int(target_k), len(uniq_packed))
    if len(pal) >= max_possible:
        return pal

    uniq_rgb = np.stack([(uniq_packed >> 16) & 255, (uniq_packed >> 8) & 255, uniq_packed & 255], axis=-1).astype(np.uint8)
    pal_list = [tuple(int(v) for v in row) for row in pal]
    pal_set = set(pal_list)

    # Greedily add weighted farthest distinct RGB colours until len == max_possible.
    pts = recolour._to_space(uniq_rgb, space)
    pal_pts = recolour._to_space(np.asarray(pal_list, dtype=np.uint8), space)
    min_d2 = np.min(np.sum((pts[:, None, :] - pal_pts[None, :, :]) ** 2, axis=-1), axis=1)
    weights = np.sqrt(counts.astype(np.float64))

    while len(pal_list) < max_possible:
        scores = min_d2 * weights
        order = np.argsort(-scores)
        added = False
        for idx in order:
            cand = tuple(int(v) for v in uniq_rgb[int(idx)])
            if cand not in pal_set:
                pal_list.append(cand)
                pal_set.add(cand)
                c_pt = pts[int(idx)]
                min_d2 = np.minimum(min_d2, np.sum((pts - c_pt[None, :]) ** 2, axis=-1))
                added = True
                break
        if not added:
            break
    return np.asarray(pal_list, dtype=np.uint8)


AUTO_COLORS = 8, 32      # colours without a request: at least and at most
OFF_COLOR = 0.05         # Oklab distance at which a colour has visibly become another
LOST_SHARE = 0.004       # a colour with this share of the picture gets a swatch of its own


def needed_palette(rgb_pixels, *, seed: int = 0, accents: bool = False, most: int = AUTO_COLORS[1]) -> "np.ndarray":
    """As many swatches as keep a picture's own colours: eight turn a pale sky and its clouds into one, and skin yellow.

    The commonest colour that is far from its swatch gets a swatch, the others settle round it, until none is left."""
    import numpy as np
    import recolour
    from checks import colour
    from scipy.spatial import cKDTree

    some = np.asarray(rgb_pixels, np.uint8).reshape(-1, 3)
    some = some[::max(1, len(some) // 60000)]
    lab = recolour._to_space(some, "oklab")
    stretch = np.array([1.0, 3.0, 3.0]) if accents else np.ones(3)      # as unmix_to_palette assigns them
    first = recolour.fit_palette(some, AUTO_COLORS[0], seed=seed, space="oklab", accents=accents)
    swatches = recolour._to_space(first, "oklab")
    nearest = lambda: cKDTree(swatches * stretch).query(lab * stretch)[1]
    while len(swatches) < most:
        lost = lab[np.linalg.norm(lab - swatches[nearest()], axis=1) > OFF_COLOR]
        if len(lost) < LOST_SHARE * len(lab):
            break
        tree, tries = cKDTree(lost), lost[::max(1, len(lost) // 1500)]
        around = tree.query_ball_point(tries, 0.8 * OFF_COLOR, return_length=True)
        if around.max() < LOST_SHARE * len(lab):
            break
        lump = lost[tree.query_ball_point(tries[int(around.argmax())], 0.8 * OFF_COLOR)]
        swatches = np.vstack([swatches, np.median(lump, axis=0)])
        for _ in range(4):
            own = nearest()
            count = np.bincount(own, minlength=len(swatches))
            sums = np.stack([np.bincount(own, lab[:, k], len(swatches)) for k in range(3)], axis=1)
            swatches = sums[count > 0] / count[count > 0, None]
    if len(swatches) == len(first):
        return first
    return np.unique(np.asarray(colour.oklab_to_srgb(swatches), np.uint8), axis=0)


def _mask_to_pixel_d(mask) -> str:
    """Exact orthogonal boundary d-string for a small binary component (via Manifold if available, else scanline runs)."""
    try:
        from capabilities.fracture.run import manifold
        mf = manifold()
        polys = mf.CrossSection(contour_rings(mask), mf.FillRule.NonZero).to_polygons()
        return " ".join(
            "M" + " L".join(f"{_fmt_coord(float(x), 2)},{_fmt_coord(float(y), 2)}" for x, y in ring) + " Z"
            for ring in polys
        )
    except Exception:
        return " ".join(
            f"M{a},{y} L{b},{y} L{b},{y + 1} L{a},{y + 1} Z"
            for [(a, y), (b, _), (_, _), (_, _)] in contour_rings(mask)
        )


def _trace_layered_vtracer(vt_bin, tmp_p, svg_path, trace_in, pal_rgb, w, h, *, layering, curve_mode, eff_subpixel,
                           path_precision, optimize, eff_smoothing, corner_eff, target_fg, tgt_idx, eff_min_area) -> int:
    """VTracer colour tracing of a label image, refitted; returns the number of recovered components."""
    import subprocess
    from PIL import Image
    from checks import colour

    prep_path = tmp_p / "prepared.png"
    Image.fromarray(trace_in, mode="RGBA").save(prep_path)
    hex_pal = ",".join(colour.rgb_to_hex(row) for row in pal_rgb)
    vt_mode = TRACE_SOURCE if curve_mode == "spline" else curve_mode
    cmd = [
        vt_bin,
        "--input", str(prep_path),
        "--output", str(svg_path),
        "--clustering", "color-cluster",
        "--hierarchical", layering,
        "--mode", vt_mode,
        "--filter-speckle", "0",
        "--color-precision", "8",
        "--gradient-step", "0",
        "--path-precision", str(min(8, path_precision + (1 if eff_subpixel > 1 else 0))),
        "--optimize", str(optimize),
        "--palette", hex_pal,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not svg_path.is_file():
        raise RuntimeError(f"vtracer failed: {(res.stderr or res.stdout).strip()[:400]}")
    normalize_svg(svg_path, w, h, coord_scale=float(eff_subpixel), path_precision=path_precision, palette_rgb=pal_rgb,
                  fit_tolerance=eff_smoothing, fit_lines=curve_mode == "polygon", corner_deg=corner_eff,
                  canonical_hex_lower=True)
    return _recover_dropped_components_and_holes(svg_path, mode="layered", fg_mask=target_fg, tgt_idx=tgt_idx,
                                                 pal_rgb=pal_rgb, min_area=eff_min_area)


def _trace_mono_vtracer(vt_bin, tmp_p, svg_path, trace_mask, w, h, *, mode, layering, curve_mode, eff_subpixel, path_precision,
                        optimize, eff_smoothing, corner_eff, chosen_fill, target_fg, eff_min_area) -> int:
    """VTracer black-and-white tracing of a mask, refitted; returns the number of recovered components."""
    import subprocess
    import numpy as np
    from PIL import Image

    bw_rgb = np.where(trace_mask[..., None], 0, 255).repeat(3, axis=-1).astype(np.uint8)
    prep_path = tmp_p / "prepared.png"
    Image.fromarray(bw_rgb, mode="RGB").save(prep_path)
    vt_mode = TRACE_SOURCE if curve_mode == "spline" else curve_mode
    cmd = [
        vt_bin,
        "--input", str(prep_path),
        "--output", str(svg_path),
        "--clustering", "bw",
        "--threshold", "128",
        "--hierarchical", layering,
        "--mode", vt_mode,
        "--filter-speckle", "0",
        "--path-precision", str(min(8, path_precision + (1 if eff_subpixel > 1 else 0))),
        "--optimize", str(optimize),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if res.returncode != 0 or not svg_path.is_file():
        raise RuntimeError(f"vtracer failed: {(res.stderr or res.stdout).strip()[:400]}")
    normalize_svg(svg_path, w, h, coord_scale=float(eff_subpixel), path_precision=path_precision, fill_color=chosen_fill,
                  fit_tolerance=eff_smoothing, fit_lines=curve_mode == "polygon", corner_deg=corner_eff,
                  canonical_hex_lower=True)
    return _recover_dropped_components_and_holes(svg_path, mode=mode, fg_mask=target_fg, tgt_idx=None, pal_rgb=None,
                                                 min_area=eff_min_area, fill_hex=chosen_fill)


def _write_planar_svg(svg_path: Path, width: int, height: int, labels, pal_rgb, *, scale: float = 1.0,
                      curve_mode: str = "spline", tolerance: float = 0.35, corner_deg: float = 135.0,
                      layering: str = "stacked", precision: int = 2, under: float = 0.0, lines=None) -> None:
    """Write a label map (-1 transparent) as shared-edge paths (see planar.py). `lines`: (mask, label) drawn on top."""
    import numpy as np
    import planar
    from checks import colour

    root = ET.Element(f"{{{SVG_NS}}}svg", {
        "version": "1.1",
        "width": str(width),
        "height": str(height),
        "viewBox": f"0 0 {width} {height}",
    })
    hexes = [colour.rgb_to_hex(row).lower() for row in np.asarray(pal_rgb, np.int32).reshape(-1, 3)]
    paths = planar.planar_paths(labels, scale=scale, curve_mode=curve_mode, tolerance=tolerance,
                                corner_deg=corner_deg, layering=layering, precision=precision, under=under)
    if lines is not None:
        paths += planar.planar_paths(np.where(lines[0], lines[1], -1), scale=scale, curve_mode=curve_mode,
                                     tolerance=tolerance, corner_deg=corner_deg, precision=precision)
    if layering == "cutout":
        # Nothing overlaps, so each colour can be one path element.
        grouped: dict = {}
        for lab, d in paths:
            grouped.setdefault(lab, []).append(d)
        paths = [(lab, " ".join(ds)) for lab, ds in grouped.items()]
    for lab, d in paths:
        el = ET.SubElement(root, f"{{{SVG_NS}}}path")
        el.set("d", d)
        el.set("fill", hexes[lab])
    ET.ElementTree(root).write(svg_path, encoding="utf-8", xml_declaration=True)


def _write_exact_pixel_svg(
    svg_path: Path,
    width: int,
    height: int,
    *,
    fg_mask,
    tgt_idx,
    pal_rgb,
    layering: str = "stacked",
    fill_hex: str | None = None,
) -> None:
    """Emit exact pixel-grid outlines (nodes only where the outline turns), sharing every edge between colours."""
    import numpy as np
    from checks import colour

    if pal_rgb is None or tgt_idx is None:
        labels = np.where(fg_mask, 0, -1)
        pal = np.asarray([colour.hex_to_rgb(fill_hex or "#000000")])
    else:
        labels = np.where(fg_mask, tgt_idx, -1)
        pal = np.asarray(pal_rgb)
    _write_planar_svg(svg_path, width, height, labels, pal, curve_mode="pixel", tolerance=0.0, layering=layering)


def _recover_dropped_components_and_holes(
    svg_path: Path,
    *,
    mode: str,
    fg_mask,
    tgt_idx,
    pal_rgb,
    min_area: int,
    fill_hex: str | None = None,
) -> int:
    """Ensure VTracer curve fitting never drops active palette colours, small shapes >= min_area, or enclosed holes."""
    import numpy as np
    from scipy import ndimage
    from checks import colour

    h, w = fg_mask.shape
    rendered = rasterise_svg(svg_path, w, h, crisp_edges=True)
    rendered_aa = rasterise_svg(svg_path, w, h, crisp_edges=False) if (mode == "layered" and int(min_area) >= 1) else rendered
    out_fg = rendered[..., 3] >= 128

    root = validate_svg_safe(svg_path.read_text(encoding="utf-8"))
    added = 0
    st8 = np.ones((3, 3), dtype=np.int32)
    area_floor = max(int(min_area), 1)

    if mode == "layered":
        pal_i = np.asarray(pal_rgb, dtype=np.int32)
        out_idx = np.argmin(
            np.sum((rendered[..., :3].astype(np.int32)[..., None, :] - pal_i[None, None, :, :]) ** 2, axis=-1),
            axis=-1,
        )
        present_fills = {
            e.attrib.get("fill", "").strip().lower()
            for e in root.iter()
            if e.tag.split("}", 1)[-1] in _SHAPE_TAGS and e.attrib.get("fill", "").strip().lower() != "none"
        }
        for ci in range(len(pal_i)):
            c_mask = fg_mask & (tgt_idx == ci)
            if not np.any(c_mask):
                continue
            hex_c = colour.rgb_to_hex(pal_i[ci])
            lbl, n = ndimage.label(c_mask, structure=st8)
            if n == 0:
                continue
            sizes = np.bincount(lbl.ravel())
            out_ci = out_fg & (out_idx == ci)
            total_ci = int(c_mask.sum())
            union_ci = int(np.sum(c_mask | out_ci))
            iou_ci = (int(np.sum(c_mask & out_ci)) / union_ci) if union_ci > 0 else 1.0
            tiny_cap = max(64, int(0.002 * h * w))
            if total_ci <= tiny_cap and iou_ci < 0.94:
                # Tiny accent/dot colour (<= 64 px total): replace bloated spline path with exact polygon boundary.
                for parent in root.iter():
                    for child in list(parent):
                        if child.tag.split("}", 1)[-1] == "path" and child.attrib.get("fill", "").strip().lower() == hex_c:
                            parent.remove(child)
                d_str = _mask_to_pixel_d(c_mask)
                if d_str:
                    el = ET.SubElement(root, f"{{{SVG_NS}}}path")
                    el.set("d", d_str)
                    el.set("fill", hex_c)
                    added += 1
                continue
            hit_counts = np.bincount(lbl[out_ci], minlength=n + 1)
            recover_mask = np.zeros_like(c_mask)
            need_color = hex_c not in present_fills
            best_cid = int(np.argmax(sizes[1:]) + 1) if n >= 1 else 0
            for comp_id in range(1, n + 1):
                sz_c = int(sizes[comp_id])
                under_covered = (hit_counts[comp_id] == 0) or (sz_c <= 64 and hit_counts[comp_id] < 0.94 * sz_c)
                if under_covered and (sz_c >= max(area_floor, 2) or (need_color and comp_id == best_cid)):
                    recover_mask |= (lbl == comp_id)
            if np.any(recover_mask):
                d_str = _mask_to_pixel_d(recover_mask)
                if d_str:
                    el = ET.SubElement(root, f"{{{SVG_NS}}}path")
                    el.set("d", d_str)
                    el.set("fill", hex_c)
                    added += 1

        # Close any interior T-junction pinholes left by independent cutout spline rounding when min_area >= 1.
        if int(min_area) >= 1:
            interior_pinholes = ndimage.binary_erosion(fg_mask, iterations=1) & ((~out_fg) | (rendered_aa[..., 3] < 128))
            if np.any(interior_pinholes):
                for ci in np.unique(tgt_idx[interior_pinholes]):
                    ph_c = interior_pinholes & (tgt_idx == int(ci))
                    if np.any(ph_c):
                        d_str = _mask_to_pixel_d(ph_c)
                        if d_str:
                            el = ET.SubElement(root, f"{{{SVG_NS}}}path")
                            el.set("d", d_str)
                            el.set("fill", colour.rgb_to_hex(pal_i[int(ci)]))
                            added += 1

    else:
        # Monochrome silhouette / lineart: recover dropped foreground islands >= area_floor
        # AND punch out any enclosed background counter holes >= area_floor that spline rounding closed over!
        f_hex = (fill_hex or "#000000").lower()
        lbl, n = ndimage.label(fg_mask, structure=st8)
        if n > 0:
            sizes = np.bincount(lbl.ravel())
            hits = np.bincount(lbl[out_fg], minlength=n + 1)
            rec = np.zeros_like(fg_mask)
            for comp_id in range(1, n + 1):
                if sizes[comp_id] >= max(area_floor, 2) and hits[comp_id] == 0:
                    rec |= (lbl == comp_id)
            if np.any(rec):
                d_str = _mask_to_pixel_d(rec)
                if d_str:
                    el = ET.SubElement(root, f"{{{SVG_NS}}}path")
                    el.set("d", d_str)
                    el.set("fill", f_hex)
                    added += 1

    # Preserve enclosed transparent holes that spline rounding closed over.
    bg = ~fg_mask
    bg_lbl, bg_n = ndimage.label(bg)
    if bg_n > 0:
        border_ids = (
            set(np.unique(bg_lbl[0, :]))
            | set(np.unique(bg_lbl[-1, :]))
            | set(np.unique(bg_lbl[:, 0]))
            | set(np.unique(bg_lbl[:, -1]))
        )
        bg_sizes = np.bincount(bg_lbl.ravel())
        out_bg = ~out_fg
        bg_hits = np.bincount(bg_lbl[out_bg], minlength=bg_n + 1)
        closed_holes = np.zeros_like(fg_mask)
        for hid in range(1, bg_n + 1):
            if hid in border_ids:
                continue
            if bg_sizes[hid] >= max(area_floor, 2) and bg_hits[hid] == 0:
                closed_holes |= (bg_lbl == hid)
        if np.any(closed_holes):
            hole_d = _mask_to_pixel_d(closed_holes)
            if hole_d:
                existing_children = list(root)
                for ch in existing_children:
                    root.remove(ch)
                defs_el = ET.SubElement(root, f"{{{SVG_NS}}}defs")
                clip_el = ET.SubElement(defs_el, f"{{{SVG_NS}}}clipPath", {"id": "artpipe-holes"})
                ET.SubElement(
                    clip_el,
                    f"{{{SVG_NS}}}path",
                    {
                        "fill-rule": "evenodd",
                        "clip-rule": "evenodd",
                        "d": f"M0,0 L{w},0 L{w},{h} L0,{h} Z {hole_d}",
                    },
                )
                grp_el = ET.SubElement(root, f"{{{SVG_NS}}}g", {"clip-path": "url(#artpipe-holes)"})
                for ch in existing_children:
                    grp_el.append(ch)
                added += 1

    if added > 0:
        normalized = ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n"
        svg_path.write_text(normalized, encoding="utf-8")
    return added


# ---------------------------------------------------------------------------
# 7. Known-answer metrics & preview contact sheet (via compose and transform)
# ---------------------------------------------------------------------------

def _label_image(rgba, alpha_threshold: int = 128):
    """Exact-colour label map of an RGBA raster: (idx with -1 transparent, palette (K,3) int)."""
    import numpy as np

    fg = rgba[..., 3] >= alpha_threshold
    packed = (rgba[..., 0].astype(np.int64) << 16) | (rgba[..., 1].astype(np.int64) << 8) | rgba[..., 2].astype(np.int64)
    vals, inv = np.unique(packed[fg], return_inverse=True)
    idx = np.full(fg.shape, -1, dtype=np.int32)
    idx[fg] = inv
    pal = np.stack([(vals >> 16) & 255, (vals >> 8) & 255, vals & 255], axis=-1).astype(np.int32) if len(vals) else np.zeros((0, 3), np.int32)
    return idx, pal


def _pixel_corner_count(mask) -> int:
    """Vertices of the pixel-edge outline of a mask: grid points whose 2x2 window holds 1 or 3 pixels, or 2 diagonal ones (counted twice)."""
    import numpy as np

    m = np.pad(mask.astype(np.int8), 1)
    a, b, c, d = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    s = a + b + c + d
    diag = (s == 2) & (a == d)
    return int(np.sum((s == 1) | (s == 3)) + 2 * np.sum(diag))


def _reference_nodes(t_idx, curve_mode: str) -> int:
    """Nodes a faithful outline of the truth needs: pixel-edge corners (pixel mode) or 1 px Douglas-Peucker vertices."""
    import cv2
    import numpy as np

    total = 0
    for lab in np.unique(t_idx):
        if lab < 0:
            continue
        m = (t_idx == lab)
        if curve_mode == "pixel":
            total += _pixel_corner_count(m)
            continue
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for cnt in contours:
            total += max(2, len(cv2.approxPolyDP(cnt, 1.0, True)))
    return total


def _svg_color_subset(svg_text: str, keep_fill: str) -> str:
    root = ET.fromstring(svg_text)

    def prune(node):
        for child in list(node):
            tag = child.tag.split("}", 1)[-1].lower()
            if tag in _SHAPE_TAGS:
                if child.attrib.get("fill", "#000000").strip().lower() != keep_fill:
                    node.remove(child)
            else:
                prune(child)

    prune(root)
    return ET.tostring(root, encoding="unicode")


def truth_regions(t_idx, area_min: int = 3):
    """Connected regions of a label map that a vectoriser must keep: (label, slice, mask, kind).

    A "counter" is a region enclosed by one other label M whose own label also lies just outside M's
    enclosing component: the surface behind M seen through a hole (a letter hole showing the plate or the
    transparent background, a ring's centre). Every other region of a drawn label is a "shape"
    (8-connected); background regions touching the border are skipped, as are regions under area_min px.
    """
    import numpy as np
    from scipy import ndimage

    h, w = t_idx.shape
    edge_vals = np.concatenate([t_idx[0, :], t_idx[-1, :], t_idx[:, 0], t_idx[:, -1]])
    vals, counts = np.unique(edge_vals, return_counts=True)
    bg = int(vals[np.argmax(counts)])
    st8 = np.ones((3, 3), bool)
    boxes = ndimage.find_objects(t_idx + 2)     # label -1 becomes 1
    # One map of numbered regions for all labels, and one for 4-connected ones: a map each would fill the memory.
    maps, found = {eight: np.zeros((h, w), np.int32) for eight in (True, False)}, {True: 0, False: 0}
    labelled: dict[tuple, dict] = {}
    hosts: dict[tuple, tuple] = {}

    def comps(lab, eight):
        key = (lab, eight)
        if key not in labelled:
            box = boxes[lab + 1]
            lbl, n = ndimage.label(t_idx[box] == lab, structure=st8 if eight else None)
            inside, first = lbl > 0, found[eight] + 1
            maps[eight][box][inside] = lbl[inside] + found[eight]
            found[eight] += n
            labelled[key] = {first + i: tuple(slice(a.start + b.start, a.stop + b.start) for a, b in zip(sl, box))
                             for i, sl in enumerate(ndimage.find_objects(lbl))}
        return maps[eight], labelled[key]

    def host_info(m, hid):
        # Labels just outside the host component with its holes filled, and whether it touches the border.
        if (m, hid) not in hosts:
            mlbl, mobjs = comps(m, True)
            sl = mobjs[hid]
            y0, y1 = max(0, sl[0].start - 1), min(h, sl[0].stop + 1)
            x0, x1 = max(0, sl[1].start - 1), min(w, sl[1].stop + 1)
            filled = ndimage.binary_fill_holes(mlbl[y0:y1, x0:x1] == hid)
            outside = ndimage.binary_dilation(filled, structure=st8) & ~filled
            touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
            hosts[(m, hid)] = (set(int(v) for v in np.unique(t_idx[y0:y1, x0:x1][outside])), touches)
        return hosts[(m, hid)]

    out = []
    for lab in np.unique(t_idx):
        lab = int(lab)
        lbl, objs = comps(lab, lab != bg)
        for cid, sl in objs.items():
            comp = lbl[sl] == cid
            if comp.sum() < area_min:
                continue
            touches = sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == h or sl[1].stop == w
            if touches:
                if lab != bg:
                    out.append((lab, sl, comp, "shape"))
                continue
            big = tuple(slice(x.start - 1, x.stop + 1) for x in sl)
            c2 = lbl[big] == cid
            ring = ndimage.binary_dilation(c2, structure=st8) & ~c2
            ring_labs = np.unique(t_idx[big][ring])
            kind = "shape"
            if len(ring_labs) == 1:
                m = int(ring_labs[0])
                ry, rx = np.nonzero(ring)
                hid = int(comps(m, True)[0][big][ry[0], rx[0]])
                around, host_touches = host_info(m, hid)
                if lab in around or (host_touches and lab == bg):
                    kind = "counter"
            if kind == "counter" or lab >= 0:
                out.append((lab, sl, comp, kind))
    return out


def needed_nodes(svg_text: str, tolerance: float, curve_mode: str = "spline") -> int:
    """Nodes the drawn geometry needs: every subpath refitted with fit_points (or Douglas-Peucker lines in
    polygon mode, pixel-edge corners in pixel mode) at `tolerance` px. Bloat = node_count / needed_nodes."""
    import cv2
    import numpy as np

    root = validate_svg_safe(svg_text)
    tol = max(float(tolerance or 0.0), 0.05)
    total = 0
    for elem in root.iter():
        if elem.tag.split("}", 1)[-1] != "path":
            continue
        for sp in _path_to_subpaths_abs(elem.attrib.get("d", "")):
            P, _A = _flatten_subpath(sp)
            if len(P) < 4 or not sp["closed"]:
                total += max(1, len(sp["segments"]))
                continue
            if curve_mode == "pixel":
                d = np.diff(np.vstack([P, P[:1]]), axis=0)
                turn = np.abs(d[:, 0] * np.roll(d, 1, axis=0)[:, 1] - d[:, 1] * np.roll(d, 1, axis=0)[:, 0]) > 1e-9
                total += max(1, int(turn.sum()))
            elif curve_mode == "polygon":
                total += max(1, len(cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), tol, True)))
            else:
                total += max(1, len(fit_points(P, closed=True, tolerance=tol)))
    return total


def compare_svg(
    svg_path,
    truth_rgba,
    *,
    min_area: int = 4,
    curve_mode: str = "spline",
    layers: bool = True,
    info: dict | None = None,
    tolerance: float = DEFAULT_SMOOTHING,
    unsure=None,
) -> dict:
    """Rasterise an SVG at the truth's size and measure it against a known-answer label raster.

    truth_rgba holds exact colours (alpha >= 128 is foreground). Output colours are matched to truth
    colours by Oklab distance (Hungarian); matched colour distances are reported. Returns per-colour IoU, shared-edge gaps wider than 1 px,
    lost shapes, lost enclosed counters, spurious edge slivers, stacking occlusion, node counts and
    their ratio to a reference outline. `unsure` marks pixels about half covered by two colours: either answer is
    right there, so the per-colour IoU leaves them out.
    """
    import numpy as np
    from scipy import ndimage
    from scipy.optimize import linear_sum_assignment
    from checks import colour

    svg_path = Path(svg_path)
    svg_text = svg_path.read_text(encoding="utf-8")
    truth = np.asarray(truth_rgba, dtype=np.uint8)
    h, w = truth.shape[:2]
    t_idx, t_pal = _label_image(truth)
    crisp = rasterise_svg(svg_text, w, h, crisp_edges=True)
    info = info or inspect_svg(svg_text)
    svg_fills = [c["color"] for c in info["colors_in_order"] if HEX_RGB_RE.fullmatch(c["color"])]
    # Output colours are the SVG's declared fills (hidden layers included), rendered pixels mapped to the nearest.
    o_pal = np.asarray([colour.hex_to_rgb(f) for f in svg_fills], np.int32).reshape(-1, 3)
    o_idx = np.full((h, w), -1, np.int32)
    o_on = crisp[..., 3] >= 128
    if len(o_pal) and o_on.any():
        drawn = crisp[o_on, :3]
        o_idx[o_on] = np.concatenate([np.argmin(((drawn[part].astype(np.int32)[:, None, :] - o_pal[None]) ** 2).sum(-1), axis=1)
                                      for part in parts(len(drawn))])
    kt, ko = len(t_pal), len(o_pal)
    st8 = np.ones((3, 3), dtype=bool)

    # Overlap-maximising match between truth labels and rendered output colours.
    inter = np.zeros((kt, ko), np.int64)
    sure = np.ones((h, w), bool) if unsure is None else ~unsure
    both = (t_idx >= 0) & (o_idx >= 0) & sure
    if kt and ko:
        np.add.at(inter, (t_idx[both], o_idx[both]), 1)
    t_area = np.bincount(t_idx[(t_idx >= 0) & sure], minlength=kt) if kt else np.zeros(0, np.int64)
    o_area = np.bincount(o_idx[(o_idx >= 0) & sure], minlength=ko) if ko else np.zeros(0, np.int64)
    union = t_area[:, None] + o_area[None, :] - inter
    iou_mat = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    t2o = np.full(kt, -1)
    o2t = np.full(ko, -1)
    if kt and ko:
        # Colours are matched by Oklab distance (Hungarian): a colour is its identity, so a layer drawn in the
        # wrong place or hidden scores low instead of being re-paired with whatever it now overlaps.
        okl_cost = np.linalg.norm(colour.srgb_to_oklab(t_pal.astype(np.float64))[:, None, :]
                                  - colour.srgb_to_oklab(o_pal.astype(np.float64))[None, :, :], axis=-1)
        rows, cols = linear_sum_assignment(okl_cost)
        t2o[rows] = cols
        o2t[cols] = rows
    per_iou = [float(iou_mat[i, t2o[i]]) if t2o[i] >= 0 else 0.0 for i in range(kt)]
    # Output re-expressed in truth labels (-2: an unmatched extra output colour).
    o_as_t = np.full((h, w), -1, np.int64)
    o_fgm = o_idx >= 0
    o_as_t[o_fgm] = o2t[o_idx[o_fgm]]
    o_as_t[o_fgm & (o_as_t < 0)] = -2

    t_fg, o_fg = t_idx >= 0, o_idx >= 0
    u = int(np.sum(t_fg | o_fg))
    sil_iou = float(np.sum(t_fg & o_fg)) / u if u else 1.0
    if kt:
        okl_t = colour.srgb_to_oklab(t_pal.astype(np.float64))
        de = [float(np.linalg.norm(okl_t[i] - colour.srgb_to_oklab(o_pal[t2o[i]].astype(np.float64)))) * 100.0
              for i in range(kt) if t2o[i] >= 0]
    else:
        de = []

    # Shapes and enclosed counters of the truth, and whether the output kept each one.
    area_min = max(int(min_area), 3)
    lost_shapes, shapes = [], 0
    counters, lost_counters = 0, []
    for lab, sl, comp, kind in truth_regions(t_idx, area_min):
        kept = int(np.sum(o_as_t[sl][comp] == lab)) * 2 >= int(comp.sum())
        if kind == "counter":
            counters += 1
            if not kept:
                lost_counters.append(int(comp.sum()))
        else:
            shapes += 1
            if not kept:
                lost_shapes.append(int(comp.sum()))

    # Shared edges: truth pixels next to a different opaque colour. Gaps are uncovered regions there.
    shared = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a = t_idx[: h - dy, : w - dx]
        b = t_idx[dy:, dx:]
        e = (a >= 0) & (b >= 0) & (a != b)
        shared[: h - dy, : w - dx] |= e
        shared[dy:, dx:] |= e
    # Only fully opaque neighbourhoods count, so outline shrinkage where an edge meets the silhouette is not a gap.
    zone = ndimage.binary_dilation(shared, iterations=1) & ndimage.binary_erosion(t_fg, structure=st8)
    gap_count, gap_max = 0, 0.0
    if zone.any():
        s = 4
        # Uncovered subpixels inside the truth foreground; outside counts as a wall for the width.
        unc = uncovered(svg_text, t_fg, s)
        cand = unc & np.repeat(np.repeat(zone, s, 0), s, 1)
        if cand.any():
            # Width of each candidate from the distance transform of its padded crop (pad > the 1 px limit).
            lbl, n = ndimage.label(cand, structure=st8)
            widths = []
            pad = 3 * s
            for cid, sl in enumerate(ndimage.find_objects(lbl), start=1):
                y0, y1 = max(0, sl[0].start - pad), min(unc.shape[0], sl[0].stop + pad)
                x0, x1 = max(0, sl[1].start - pad), min(unc.shape[1], sl[1].stop + pad)
                edt = ndimage.distance_transform_edt(unc[y0:y1, x0:x1])
                widths.append(float(edt[lbl[y0:y1, x0:x1] == cid].max()) * 2.0 / s)
            gap_count = int(sum(v > 1.0 for v in widths))
            gap_max = max(widths) if widths else 0.0
    aa = rasterise_svg(svg_text, w, h, crisp_edges=False)
    seam_px = int(np.sum(ndimage.binary_erosion(t_fg, iterations=2) & shared & (aa[..., 3] < 250)))

    # Fringe slivers: thin output components along truth edges in a colour the truth does not have within
    # 2 px (an intruding colour, as when an anti-aliased ramp is traced as its own shape). A same-colour
    # region drawn half a pixel off is a position error, which the IoU already measures.
    edge = np.zeros((h, w), bool)
    edge[:, 1:] |= t_idx[:, 1:] != t_idx[:, :-1]
    edge[:, :-1] |= t_idx[:, 1:] != t_idx[:, :-1]
    edge[1:, :] |= t_idx[1:, :] != t_idx[:-1, :]
    edge[:-1, :] |= t_idx[1:, :] != t_idx[:-1, :]
    near_edge = ndimage.distance_transform_edt(~edge) <= 2.0
    slivers = 0
    for j in range(ko):
        m = o_idx == j
        lbl, n = ndimage.label(m, structure=st8)
        if n == 0:
            continue
        sizes = np.bincount(lbl.ravel(), minlength=n + 1)
        own = np.bincount(lbl[(t_idx == o2t[j]) & m], minlength=n + 1) if o2t[j] >= 0 else np.zeros(n + 1, np.int64)
        near = np.bincount(lbl[near_edge & m], minlength=n + 1)
        objs = ndimage.find_objects(lbl)
        cands = [c for c in np.nonzero((own * 2 < sizes) & (near * 5 >= sizes * 4))[0] if c > 0]
        if not cands:
            continue
        has_colour = (t_idx == o2t[j]) if o2t[j] >= 0 else np.zeros((h, w), bool)
        colour_near = ndimage.binary_dilation(has_colour, structure=st8, iterations=2) if has_colour.any() else has_colour
        for cid in cands:
            sl = objs[cid - 1]
            comp = lbl[sl] == cid
            if colour_near[sl][comp].any():
                continue
            if float(ndimage.distance_transform_edt(np.pad(comp, 1)).max()) <= 1.5:
                slivers += 1

    # Stacking: interior truth pixels whose own colour layer is present but hidden under another layer.
    occluded, interior_px = 0, 0
    if layers and kt >= 2 and ko >= 2:
        interior = np.zeros((h, w), bool)
        for lab in range(kt):
            interior |= ndimage.binary_erosion(t_idx == lab, iterations=1)
        interior_px = int(interior.sum())
        wrong = interior & (o_as_t != t_idx)
        if wrong.any():
            for i in range(kt):
                j = t2o[i]
                sel = wrong & (t_idx == i)
                if j < 0 or not sel.any():
                    continue
                fill = colour.rgb_to_hex(o_pal[j])
                if fill not in svg_fills:
                    continue
                own_layer = rasterise_svg(_svg_color_subset(svg_text, fill), w, h, crisp_edges=True)[..., 3] >= 128
                occluded += int(np.sum(sel & own_layer))

    ref_nodes = _reference_nodes(t_idx, curve_mode)
    need = needed_nodes(svg_text, tolerance, curve_mode)
    return {
        "truth_colors": kt,
        "output_colors": int(info["color_count"]),
        "per_color_iou": [round(v, 4) for v in per_iou],
        "min_color_iou": round(min(per_iou), 4) if per_iou else 1.0,
        "mean_color_iou": round(float(np.mean(per_iou)), 4) if per_iou else 1.0,
        "weighted_color_iou": round(float(np.dot(per_iou, t_area) / max(1, t_area.sum())), 4) if per_iou else 1.0,
        "silhouette_iou": round(sil_iou, 4),
        "matched_color_delta_e_max": round(max(de), 2) if de else 0.0,
        "shapes": shapes,
        "lost_shapes": len(lost_shapes),
        "lost_shape_areas": sorted(lost_shapes)[:8],
        "counters": counters,
        "lost_counters": len(lost_counters),
        "shared_edge_px": int(shared.sum()),
        "gaps_over_1px": gap_count,
        "gap_max_px": round(gap_max, 3),
        "aa_seam_px": seam_px,
        "edge_slivers": slivers,
        "occluded_px": occluded,
        "occluded_share": round(occluded / interior_px, 5) if interior_px else 0.0,
        "nodes": int(info["node_count"]),
        "reference_nodes": int(ref_nodes),
        "node_ratio": round(info["node_count"] / max(4, ref_nodes), 4),
        "needed_nodes": int(need),
        "node_bloat": round(info["node_count"] / max(1, need), 4),
    }


def scaled_dims(src_w: int, src_h: int, box: int) -> tuple[int, int]:
    if src_w >= src_h:
        tw = int(box)
        th = max(1, int(round(box * src_h / src_w)))
    else:
        th = int(box)
        tw = max(1, int(round(box * src_w / src_h)))
    return tw, th


def _checker_array(width: int, height: int, *, dark: bool = True) -> "np.ndarray":
    import numpy as np

    tile = 8
    c1 = (38, 42, 50, 255) if dark else (224, 228, 234, 255)
    c2 = (48, 53, 63, 255) if dark else (242, 244, 248, 255)
    yy, xx = np.indices((height, width))
    mask = ((xx // tile) + (yy // tile)) % 2 == 0
    arr = np.empty((height, width, 4), dtype=np.uint8)
    arr[mask] = c1
    arr[~mask] = c2
    return arr


def build_preview_sheet(source_rgba, rendered_items: list[dict]):
    """Build dark/light checkerboard multi-scale preview sheet via transform.resize and compose.compose_layers."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    import compose
    import transform

    src_arr = np.asarray(source_rgba, dtype=np.uint8)
    sh, sw = src_arr.shape[:2]
    pad = 16
    header_h = 20
    font = ImageFont.load_default(size=12)

    orig_w, orig_h = scaled_dims(sw, sh, min(256, max(sw, sh)))
    src_raster = transform.Raster(src_arr, "RGBA")
    thumb_raster, _ = transform.resize(src_raster, (orig_w, orig_h), filter="lanczos", alpha="premultiplied")
    cards: list[tuple[str, np.ndarray]] = [("source", thumb_raster.px)]

    for item in rendered_items:
        if "rgba" in item and item["rgba"] is not None:
            card_arr = np.asarray(item["rgba"], dtype=np.uint8)
        else:
            with Image.open(item["path"]) as im:
                card_arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        ch, cw = card_arr.shape[:2]
        cards.append((f"{item['box']}px ({cw}x{ch})", card_arr))

    cell_w = [max(arr.shape[1], 96, round(font.getlength(f"{title} (light)"))) for title, arr in cards]
    max_h = max(arr.shape[0] for _, arr in cards)
    total_w = sum(cell_w) + pad * (len(cards) + 1)
    row_h = max_h + header_h + pad
    total_h = row_h * 2 + pad

    text_overlay = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(text_overlay)
    layers: list[dict] = []
    z_idx = 0

    for row_idx, dark in enumerate((True, False)):
        y0 = pad + row_idx * row_h
        x = pad
        for (title, card_arr), cw in zip(cards, cell_w):
            tag = title if row_idx == 0 else f"{title} (light)"
            draw.text((x, y0), tag, fill=(220, 226, 236, 255), font=font)
            ch_h, ch_w = card_arr.shape[:2]
            layers.append({
                "image": _checker_array(ch_w, ch_h, dark=dark),
                "x": x,
                "y": y0 + header_h,
                "z": z_idx,
                "blend": "normal",
            })
            z_idx += 1
            layers.append({
                "image": card_arr,
                "x": x,
                "y": y0 + header_h,
                "z": z_idx,
                "blend": "normal",
            })
            z_idx += 1
            x += cw + pad

    layers.append({
        "image": np.asarray(text_overlay, dtype=np.uint8),
        "x": 0,
        "y": 0,
        "z": z_idx,
        "blend": "normal",
    })
    comp_raster, _, _ = compose.compose_layers(
        layers,
        size=[total_w, total_h],
        background="#181a20",
        space="srgb",
        alpha="straight",
    )
    return transform.to_pil(comp_raster)


# ---------------------------------------------------------------------------
# 8. Main vectorise block runner
# ---------------------------------------------------------------------------

def vectorise_image(
    src_path: str | Path,
    dest_dir: str | Path,
    *,
    mode: str = "layered",
    colors: int | None = None,
    palette: list[str] | None = None,
    space: str = "oklab",
    smoothing: float | None = None,
    corner_threshold: float | None = None,
    min_area: int | None = None,
    layering: str = "stacked",
    curve_mode: str = "spline",
    subpixel: int | None = None,
    input_source: str = "auto",
    threshold: int = 128,
    adaptive: bool = False,
    adaptive_window: int = 31,
    defringe: bool = True,
    defringe_aa: bool = True,
    denoise: int = 0,
    fill_color: str | None = None,
    paper: list[int] | None = None,
    path_precision: int = 2,
    optimize: int = 2,
    preview_sizes: list[int] | None = None,
    contours: dict | None = None,
    svg_name: str = "out.svg",
    meta_name: str = "vector.json",
    write_previews: bool = True,
    vtracer_bin: str | None = None,
    seed: int = 0,
) -> dict:
    """Vectorise src_path into dest_dir/{out.svg, preview.png, previews/*, vector.json} and return metadata."""
    import cv2
    import numpy as np
    from PIL import Image
    import recolour
    import transform
    from checks import colour
    from scipy import ndimage

    step_check = {
        "input": str(src_path),
        "mode": mode,
        "colors": colors,
        "palette": palette,
        "space": space,
        "smoothing": smoothing,
        "corner_threshold": corner_threshold,
        "min_area": min_area,
        "layering": layering,
        "curve_mode": curve_mode,
        "subpixel": subpixel,
        "input_source": input_source,
        "threshold": threshold,
        "adaptive": adaptive,
        "adaptive_window": adaptive_window,
        "denoise": denoise,
        "fill_color": fill_color,
        "paper": paper,
        "path_precision": path_precision,
        "preview_sizes": preview_sizes or [32, 64, 128, 256],
        **({"contours": contours} if contours is not None else {}),
    }
    validate_options(step_check)

    src = Path(src_path)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    svg_path = dest / svg_name
    sizes = list(preview_sizes or [32, 64, 128, 256])

    eff_min_area = int(min_area if min_area is not None else (2 if mode == "lineart" else 4))
    rast_info = rasterizer_info()

    with tempfile.TemporaryDirectory(dir=dest) as tmp_dir:
        tmp_p = Path(tmp_dir)
        contour_stats = None
        pal_rgb = None
        tgt_idx = None
        requested_colors: int
        recovered_components = 0
        palette_swaps = 0

        if contours is not None:
            mode_by_source = {"auto": "rgba", "alpha": "alpha_mask", "luma": "luma_white", "luma_inv": "luma_inv"}
            contour_step = {
                "contours": contours,
                "input_mode": mode_by_source[input_source],
                "threshold": threshold,
                "simplify": smoothing or 0,
                "fill_color": fill_color or "#000000",
            }
            proof_pil, contour_stats = build_contours(
                contour_step,
                src,
                dest,
                tmp_p,
                rasterize_fn=lambda s_in, p_out, rw, rh: rasterise_svg(s_in, rw, rh, out_png=p_out),
                svg_filename=svg_name,
            )
            source_rgba = np.asarray(proof_pil.convert("RGBA"), dtype=np.uint8)
            h, w = source_rgba.shape[:2]
            target_fg = source_rgba[..., 3] >= 128
            target_rgba = source_rgba
            input_facts = measure_input_facts(source_rgba, mode="silhouette", threshold=threshold)
            source_info = {"file": src.name, "size": {"w": w, "h": h}, "mode": "silhouette", "bits": 8, "has_transparency": True}
            tool_info = {"tracer": {"name": "manifold3d", "version": "3.2.1"}, "rasteriser": rast_info}
            requested_colors = 1
            eff_subpixel = 1
            eff_smoothing = smoothing
            normalize_svg(
                svg_path,
                w,
                h,
                coord_scale=1.0,
                path_precision=path_precision,
                fill_color=fill_color,
                canonical_hex_lower=True,
            )
        else:
            vt_bin = vtracer_bin or find_vtracer()
            vt_ver = vtracer_version(vt_bin)
            tool_info = {"tracer": {"name": "vtracer", "version": vt_ver}, "rasteriser": rast_info}

            source_rgba, source_info = load_rgba(src)
            source_info["file"] = src.name
            h, w = source_rgba.shape[:2]
            input_facts = measure_input_facts(source_rgba, mode=mode, threshold=threshold)

            if mode == "layered":
                has_tr = source_info["has_transparency"]
                fg_mask = (source_rgba[..., 3] >= threshold) if has_tr else np.ones((h, w), dtype=bool)
                if not np.any(fg_mask):
                    raise ValueError(f"no foreground pixels at threshold={threshold}")

                target_n_hint = len(palette) if palette is not None else int(colors or AUTO_COLORS[0])
                import cutout as _cutout
                work_rgba = _cutout.defringe_rgba(source_rgba, alpha_threshold=threshold) if (defringe and has_tr and input_facts["unique_colors"] > target_n_hint) else source_rgba.copy()
                work_rgb = work_rgba[..., :3].copy()
                if denoise > 0 and input_facts["unique_colors"] > target_n_hint:
                    work_rgb = cv2.bilateralFilter(work_rgb, d=int(denoise), sigmaColor=18, sigmaSpace=3)

                outline = None
                # A flat picture with a given count means its few exact colours, two dark ones included.
                asked = palette is not None or (colors is not None and not input_facts["has_gradients"])
                if curve_mode != "pixel" and layering == "stacked" and not asked and input_facts["unique_colors"] > target_n_hint:
                    fine_px = int(subpixel) if subpixel is not None else 1 if max(w, h) > 1024 else LAYERED_SUBPIXEL
                    outline = ink_lines(work_rgb, fg_mask, fine_px)
                # The blends beside the lines belong to no area, so they take no swatch.
                areas = fg_mask if outline is None or not (fg_mask & ~outline[1]).any() else fg_mask & ~outline[1]
                if palette is not None:
                    parsed_hex = recolour.parse_palette(palette)
                    pal_rgb = recolour.palette_to_rgb(parsed_hex)
                    requested_colors = len(pal_rgb)
                else:
                    req_k = int(colors or AUTO_COLORS[0])
                    requested_colors = req_k
                    # Fit palette preferentially on low-gradient plateau pixels when abundant so edge noise never steals a swatch.
                    k3 = np.ones((3, 3), dtype=np.uint8)
                    grad3 = (cv2.dilate(work_rgb, k3).astype(np.int16) - cv2.erode(work_rgb, k3).astype(np.int16)).max(axis=-1)
                    plateau = areas & (grad3 <= 16)
                    # A shaded picture has no such noise to avoid, and its small bright things are often all detail.
                    shaded = input_facts["has_gradients"]
                    sample_rgb = work_rgb[plateau] if not shaded and int(plateau.sum()) >= max(64, req_k * 16) else work_rgb[areas]
                    # Verify plateau has enough distinct colours; otherwise fit over full foreground.
                    p_pack = (sample_rgb[:, 0].astype(np.int32) << 16) | (sample_rgb[:, 1].astype(np.int32) << 8) | sample_rgb[:, 2].astype(np.int32)
                    if len(np.unique(p_pack)) < req_k:
                        sample_rgb = work_rgb[areas]
                    grown = needed_palette(work_rgb[areas], seed=seed, accents=shaded, most=AUTO_COLORS[1] - (outline is not None)) if colors is None else ()
                    if len(grown) > req_k:
                        pal_rgb, requested_colors = grown, len(grown)
                    else:
                        pal_rgb = _fit_exact_palette(sample_rgb, req_k, space=space, seed=seed, accents=shaded)
                    if defringe_aa and len(pal_rgb) >= 2:
                        pal_rgb, palette_swaps, _moved = refine_redundant_swatches(
                            work_rgb[areas & ~plateau], sample_rgb, pal_rgb, min_support=max(8, eff_min_area))

                    if outline is not None:
                        there = colour.srgb_to_oklab(pal_rgb.astype(np.float64)) - colour.srgb_to_oklab(np.asarray(outline[2], np.float64)[None])
                        if np.linalg.norm(there, axis=1).min() > OFF_COLOR:              # the ink is a colour of its own
                            if len(grown) <= req_k:
                                pal_rgb = _fit_exact_palette(sample_rgb, max(1, req_k - 1), space=space, seed=seed, accents=shaded)
                            pal_rgb = np.unique(np.vstack([pal_rgb, np.asarray(outline[2], np.uint8)[None]]), axis=0)
                            requested_colors = max(requested_colors, len(pal_rgb))

                if defringe_aa and input_facts["unique_colors"] > len(pal_rgb):
                    tgt_idx = unmix_to_palette(work_rgb, fg_mask, pal_rgb, space=space,
                                               accents=palette is None and input_facts["has_gradients"])
                else:
                    work_for_lock = work_rgba.copy()
                    work_for_lock[..., :3] = work_rgb
                    locked = recolour.lock_palette(
                        work_for_lock,
                        pal_rgb,
                        space=space,
                        dither="none",
                        alpha_threshold=threshold if has_tr else None,
                    )
                    pal_i = pal_rgb.astype(np.int32)
                    tgt_idx = np.argmin(
                        np.sum((locked[..., :3].astype(np.int32)[..., None, :] - pal_i[None, None, :, :]) ** 2, axis=-1),
                        axis=-1,
                    )
                if min_area is None and input_facts["unique_colors"] <= len(pal_rgb):
                    # No anti-aliasing: every pixel is drawn on purpose, there is no blend noise to clean.
                    eff_min_area = 1
                if outline is not None:
                    line_mask, seam, ink_rgb = outline
                    ink_i = int(np.linalg.norm(colour.srgb_to_oklab(pal_rgb.astype(np.float64))
                                               - colour.srgb_to_oklab(np.asarray(ink_rgb, np.float64)[None]), axis=1).argmin())
                    # Below the lines the areas go on. All other ink goes up into the same layer, so a line and a black shape are one.
                    black = (tgt_idx == ink_i) & fg_mask
                    seam |= black
                    if (fg_mask & ~seam).any():
                        near = ndimage.distance_transform_edt(~(fg_mask & ~seam), return_distances=False, return_indices=True)
                        tgt_idx = np.where(fg_mask, tgt_idx[tuple(near)], tgt_idx)
                    else:
                        outline = None
                if not asked and min_area is None and eff_min_area > 1 and curve_mode != "pixel":
                    tgt_idx = merge_faint(tgt_idx, fg_mask, pal_rgb)
                if eff_min_area > 1 and curve_mode != "pixel":
                    tgt_idx = clean_speckles_8conn(tgt_idx, fg_mask, eff_min_area, preserve_each_color=(palette is None))

                # Retain only swatches actually present in the locked foreground when explicit palette contains unused swatches.
                active_cis = sorted(int(ci) for ci in np.unique(tgt_idx[fg_mask]))
                if len(active_cis) < len(pal_rgb) and palette is not None:
                    remap = {old_ci: new_ci for new_ci, old_ci in enumerate(active_cis)}
                    pal_rgb = pal_rgb[active_cis]
                    new_tgt = np.zeros_like(tgt_idx)
                    for old_ci, new_ci in remap.items():
                        new_tgt[tgt_idx == old_ci] = new_ci
                    tgt_idx = new_tgt

                prep_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                prep_rgba[fg_mask, :3] = pal_rgb[tgt_idx[fg_mask]]
                prep_rgba[fg_mask, 3] = 255
                target_fg = fg_mask
                target_rgba = prep_rgba

                if curve_mode == "pixel":
                    eff_subpixel = 1
                    eff_smoothing = None
                    _write_exact_pixel_svg(
                        svg_path,
                        w,
                        h,
                        fg_mask=target_fg,
                        tgt_idx=tgt_idx,
                        pal_rgb=pal_rgb,
                        layering=layering,
                    )
                    recovered_components = 0
                else:
                    if subpixel is not None:
                        eff_subpixel = int(subpixel)
                    elif max(w, h) > 1024 or input_facts["unique_colors"] <= len(pal_rgb):
                        # No anti-aliasing means no sub-pixel edge information: trace the exact pixel grid.
                        eff_subpixel = 1
                    else:
                        eff_subpixel = LAYERED_SUBPIXEL
                    eff_smoothing = float(smoothing) if smoothing is not None else default_smoothing(input_facts)

                    if eff_subpixel > 1:
                        # Multi-class Signed Distance Field (SDF) bicubic argmax preserves thin 1-px cel outlines
                        # and 8-connected diagonal junctions without 2x2 staircase node bloat.
                        W2, H2 = w * eff_subpixel, h * eff_subpixel
                        sdf_fg = (ndimage.distance_transform_edt(fg_mask) - ndimage.distance_transform_edt(~fg_mask)).astype(np.float32)
                        fg_up = cv2.resize(sdf_fg, (W2, H2), interpolation=cv2.INTER_CUBIC) >= -0.05
                        if has_tr:
                            fg_up = settle_outline(fg_up, sdf_fg, source_rgba[..., 3] / 255.0, eff_subpixel)
                        best_s = np.full((H2, W2), -1e9, dtype=np.float32)
                        best_i = np.zeros((H2, W2), dtype=np.int32)
                        next_s, next_i = best_s.copy(), best_i.copy()
                        for ci in range(len(pal_rgb)):
                            m_c = fg_mask & (tgt_idx == ci)
                            if not np.any(m_c):
                                continue
                            sdf_c = (ndimage.distance_transform_edt(m_c) - ndimage.distance_transform_edt(~m_c)).astype(np.float32)
                            up_c = cv2.resize(sdf_c, (W2, H2), interpolation=cv2.INTER_CUBIC)
                            better = up_c > best_s
                            second = ~better & (up_c > next_s)
                            next_s[better], next_i[better] = best_s[better], best_i[better]
                            next_s[second], next_i[second] = up_c[second], ci
                            best_s[better] = up_c[better]
                            best_i[better] = ci
                        # What a transparent pixel holds is no colour of the picture.
                        near = ndimage.distance_transform_edt(~fg_mask, return_distances=False, return_indices=True)
                        best_i = settle_edges(best_i, next_i, best_s - next_s, work_rgb[tuple(near)], pal_rgb, eff_subpixel,
                                              skip=None if outline is None else seam, min_area=eff_min_area)
                        trace_in = np.zeros((H2, W2, 4), dtype=np.uint8)
                        trace_in[fg_up, :3] = pal_rgb[best_i[fg_up]]
                        trace_in[fg_up, 3] = 255
                    else:
                        eff_subpixel = 1
                        trace_in = prep_rgba

                    corner_eff = DEFAULT_CORNER_DEG if corner_threshold is None else float(corner_threshold)
                    if LAYERED_TRACER == "planar":
                        if eff_subpixel > 1:
                            labels = np.where(fg_up, best_i, -1)
                        else:
                            labels = np.where(fg_mask, tgt_idx, -1)
                        lines = None
                        if outline is not None:
                            shape = labels.shape
                            sdf = (ndimage.distance_transform_edt(black) - ndimage.distance_transform_edt(~black)).astype(np.float32)
                            lines = (line_mask | (cv2.resize(sdf, shape[::-1], interpolation=cv2.INTER_CUBIC) > 0)) & (labels >= 0), ink_i
                        if eff_subpixel > 1 or lines is not None:
                            # The drawing is measured against what was traced, borders and lines included.
                            shown = labels if lines is None else np.where(lines[0], ink_i, labels)
                            shown = shown[eff_subpixel // 2::eff_subpixel, eff_subpixel // 2::eff_subpixel]
                            tgt_idx = np.where(fg_mask & (shown >= 0), shown, tgt_idx)
                            target_rgba = prep_rgba.copy()
                            target_rgba[fg_mask, :3] = pal_rgb[tgt_idx[fg_mask]]
                        _write_planar_svg(svg_path, w, h, labels, pal_rgb, scale=float(eff_subpixel), curve_mode=curve_mode,
                                          tolerance=eff_smoothing, corner_deg=corner_eff, layering=layering,
                                          precision=path_precision, under=UNDERLAP, lines=lines)
                        recovered_components = 0
                    else:
                        recovered_components = _trace_layered_vtracer(
                            vt_bin, tmp_p, svg_path, trace_in, pal_rgb, w, h, layering=layering, curve_mode=curve_mode,
                            eff_subpixel=eff_subpixel, path_precision=path_precision, optimize=optimize,
                            eff_smoothing=eff_smoothing, corner_eff=corner_eff, target_fg=target_fg, tgt_idx=tgt_idx,
                            eff_min_area=eff_min_area)
            else:
                # silhouette or lineart mode
                requested_colors = 1
                fg_mask, cov_u8, auto_hex, ink_facts = extract_coverage_and_mask(
                    source_rgba,
                    mode=mode,
                    input_source=input_source,
                    threshold=threshold,
                    adaptive=adaptive,
                    adaptive_window=adaptive_window,
                    paper=paper,
                    min_area=eff_min_area,
                )
                # Colour facts over the traced marks only: untraced paper tone or lighting is not a gradient.
                input_facts = measure_input_facts(source_rgba, mode=mode, threshold=threshold, region=fg_mask)
                input_facts.update(ink_facts)
                chosen_fill = (fill_color or auto_hex).strip().lower()
                fill_rgb = colour.hex_to_rgb(chosen_fill)
                target_fg = fg_mask
                target_rgba = np.zeros((h, w, 4), dtype=np.uint8)
                target_rgba[fg_mask, :3] = fill_rgb
                target_rgba[fg_mask, 3] = 255

                # Signed-distance subpixel level-set sampling preserves anti-aliased 1-2 px thin strokes & tiny counters cleanly,
                # while keeping pure binary inputs (has_soft_cov=False) at 1x so crisp right-angle corners stay exact.
                if curve_mode == "pixel":
                    eff_subpixel = 1
                    eff_smoothing = None
                    _write_exact_pixel_svg(
                        svg_path,
                        w,
                        h,
                        fg_mask=target_fg,
                        tgt_idx=None,
                        pal_rgb=None,
                        layering=layering,
                        fill_hex=chosen_fill,
                    )
                    recovered_components = 0
                else:
                    soft_px = int(np.sum((cov_u8 >= 24) & (cov_u8 <= 200)))
                    has_soft_cov = soft_px >= max(8, int(0.05 * int(fg_mask.sum())))
                    thin_share = float(input_facts.get("thin_stroke_share", 0.0))
                    if subpixel is not None:
                        eff_subpixel = int(subpixel)
                    elif max(w, h) > 1024:
                        eff_subpixel = 1
                    elif not has_soft_cov and not adaptive:
                        eff_subpixel = 2 if (thin_share >= 0.45 and max(w, h) <= 512) else 1
                    else:
                        eff_subpixel = LAYERED_SUBPIXEL if not adaptive else 2 if mode == "lineart" else 1

                    eff_smoothing = float(smoothing) if smoothing is not None else default_smoothing(input_facts)

                    if eff_subpixel > 1:
                        if not has_soft_cov and not adaptive:
                            # Binary thin strokes: bilinear >= 0.48 4-connects 0.50 diagonal saddles without dilating 0.25/0.375 axis edges.
                            up_lin = cv2.resize(fg_mask.astype(np.float32), (w * eff_subpixel, h * eff_subpixel), interpolation=cv2.INTER_LINEAR)
                            trace_mask = up_lin >= 0.48
                        else:
                            sdf = (ndimage.distance_transform_edt(fg_mask) - ndimage.distance_transform_edt(~fg_mask)).astype(np.float32)
                            up_sdf = cv2.resize(sdf, (w * eff_subpixel, h * eff_subpixel), interpolation=cv2.INTER_CUBIC)
                            trace_mask = up_sdf >= -0.05
                            if not adaptive:
                                trace_mask = settle_outline(trace_mask, sdf, cov_u8 / 255.0, eff_subpixel)
                        if not np.any(trace_mask):
                            trace_mask = cv2.resize(fg_mask.astype(np.uint8), (w * eff_subpixel, h * eff_subpixel), interpolation=cv2.INTER_NEAREST) >= 1
                    else:
                        eff_subpixel = 1
                        trace_mask = fg_mask

                    corner_eff = DEFAULT_CORNER_DEG if corner_threshold is None else float(corner_threshold)
                    if LAYERED_TRACER == "planar":
                        _write_planar_svg(svg_path, w, h, np.where(trace_mask, 0, -1), np.asarray([fill_rgb]),
                                          scale=float(eff_subpixel), curve_mode=curve_mode, tolerance=eff_smoothing,
                                          corner_deg=corner_eff, layering=layering, precision=path_precision)
                        recovered_components = 0
                    else:
                        recovered_components = _trace_mono_vtracer(
                            vt_bin, tmp_p, svg_path, trace_mask, w, h, mode=mode, layering=layering, curve_mode=curve_mode,
                            eff_subpixel=eff_subpixel, path_precision=path_precision, optimize=optimize,
                            eff_smoothing=eff_smoothing, corner_eff=corner_eff, chosen_fill=chosen_fill,
                            target_fg=target_fg, eff_min_area=eff_min_area)

    svg_facts = inspect_svg(svg_path)
    svg_facts["requested_colors"] = requested_colors
    # Swatches no pixel kept (they only explained anti-aliased blends between other swatches) are dropped.
    svg_facts["colors_dropped"] = max(0, int(requested_colors) - int(svg_facts.get("color_count", 0))) if mode == "layered" else 0
    svg_facts["recovered_components"] = recovered_components
    svg_facts["palette_swaps"] = palette_swaps

    # Self-consistency: the SVG against the label raster the block traced (its quantised target).
    metrics = compare_svg(svg_path, target_rgba, min_area=eff_min_area, curve_mode=curve_mode, info=svg_facts,
                          tolerance=eff_smoothing or 0.0)
    if input_facts["has_gradients"]:
        # Also record end-to-end continuous-source RMSE to quantify gradient banding error as an explicit fact.
        aa_full = rasterise_svg(svg_path, w, h, crisp_edges=False)
        fg_u = target_fg | (aa_full[..., 3] >= 128)
        if np.any(fg_u):
            g_diff = source_rgba[fg_u, :3].astype(np.float32) - aa_full[fg_u, :3].astype(np.float32)
            metrics["source_gradient_rmse"] = round(float(np.sqrt(np.mean(g_diff * g_diff))) / 255.0, 4)

    preview_rows: list[dict] = []
    if write_previews:
        previews_dir = dest / "previews"
        previews_dir.mkdir(parents=True, exist_ok=True)
        rendered_items: list[dict] = []
        crisp_previews = curve_mode == "pixel"
        for box in sizes:
            tw, th = scaled_dims(w, h, box)
            out_png = previews_dir / f"scale-{box}.png"
            rgba_scaled = rasterise_svg(svg_path, tw, th, out_png=out_png, crisp_edges=crisp_previews)
            rendered_items.append({"box": box, "path": out_png, "rgba": rgba_scaled, "size": [tw, th]})
            preview_rows.append({"target_box": box, "file": f"previews/scale-{box}.png", "size": [tw, th]})
        sheet = build_preview_sheet(source_rgba, rendered_items)
        sheet.save(dest / "preview.png")

    meta = {
        "schema": "artpipe.vector.v1",
        "mode": mode,
        "tool": tool_info,
        **({"contours": contour_stats} if contour_stats is not None else {}),
        "source": source_info,
        "input_facts": input_facts,
        "settings": {
            "mode": mode,
            "colors": requested_colors,
            "palette": [c["color"] for c in svg_facts["colors_in_order"]] if palette is not None else None,
            "space": space,
            "smoothing": eff_smoothing,
            "corner_threshold": corner_threshold,
            "min_area": eff_min_area,
            "layering": layering,
            "curve_mode": curve_mode,
            "subpixel": eff_subpixel,
            "input_source": input_source,
            "threshold": threshold,
            "adaptive": adaptive,
            "adaptive_window": adaptive_window if adaptive else None,
            "defringe": defringe,
            "defringe_aa": defringe_aa,
            "denoise": denoise,
            "fill_color": fill_color,
            "paper": list(paper) if (mode == "lineart" and paper is not None) else None,
            "path_precision": path_precision,
            "preview_sizes": sizes,
        },
        "svg": svg_facts,
        "metrics": metrics,
        "previews": preview_rows,
    }
    if meta_name:
        (dest / meta_name).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return meta


def measure_vector_outputs(step: dict, svg_file: Path) -> dict:
    """Structural check measurement for capabilities/vectorise and capabilities/trace."""
    svg_path = Path(svg_file)
    dest = svg_path.parent
    valid_svg = False
    path_count = 0
    node_count = 0
    try:
        info = inspect_svg(svg_path)
        has_vb = bool(_VIEWBOX_RE.fullmatch(info.get("viewBox") or ""))
        path_count = int(info["path_count"])
        node_count = int(info["node_count"])
        valid_svg = has_vb and path_count >= 1
    except Exception:
        valid_svg = False

    expected_sizes = step.get("preview_sizes") or [32, 64, 128, 256]
    previews_ok = (dest / "preview.png").is_file() and all(
        (dest / "previews" / f"scale-{box}.png").is_file() for box in expected_sizes
    )
    result = {"valid_svg": valid_svg, "previews_rendered": previews_ok}
    if step.get("max_paths") is not None:
        result["path_count"] = path_count
    if step.get("max_nodes") is not None:
        result["node_count"] = node_count
    return result
