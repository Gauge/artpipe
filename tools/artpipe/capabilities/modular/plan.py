"""Compute usable sections and check material and snap settings before a run."""
import math
import re

from .toon import KEYS, check


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_grid(size, grid):
    if not positive(grid):
        raise ValueError("A kit grid must be positive")
    for extent in size:
        cells = extent / grid
        if extent and (not math.isfinite(cells) or round(cells) < 1 or abs(cells-round(cells)) > 1e-7):
            raise ValueError("Use module dimensions that are multiples of the kit grid in metres")


def blocks(profile, size):
    rows = profile.get("blocks")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 4096:
        raise ValueError("Supply profile.blocks with 1..4096 named boxes")
    names = set()
    for row in rows:
        if (not isinstance(row, list) or len(row) != 3 or not isinstance(row[0], str)
                or not re.fullmatch(r"[\w-]+", row[0]) or row[0] in names
                or any(not isinstance(p, list) or len(p) != 3 or
                       any(type(x) not in (float, int) for x in p) for p in row[1:])
                or not all(0 <= a < b <= limit for a, b, limit in zip(*row[1:], size))):
            raise ValueError("Expected unique [name, min XYZ, max XYZ] boxes inside the module")
        names.add(row[0])
    if any(min(row[1][i] for row in rows) != 0 or max(row[2][i] for row in rows) != extent
           for i, extent in enumerate(size)):
        raise ValueError("The combined blocks must span the declared size")


def edges(profile):
    """Chamfer width in metres and its seeded per-box reduction fraction."""
    bevel, wear = profile.get("bevel", 0), profile.get("wear", 0)
    if type(bevel) not in (float, int) or not math.isfinite(bevel) or bevel < 0:
        raise ValueError("bevel must be a nonnegative width in metres")
    if type(wear) not in (float, int) or not 0 <= wear <= 1 or (wear and not bevel):
        raise ValueError("wear must be in [0,1] and needs a bevel")


def section(s):
    w, h, d, n = s["width"], s["height"], s["depth"], s["bays"]
    part = s["part"]
    if min(w, d) <= 0 or (part != "sheet" and h <= 0):
        raise ValueError("Dimensions must be positive except sheet height may be zero")
    profile = s["profile"]
    if part in ("blocks", "hull", "sheet", "gable"):
        fields = {"blocks": {"blocks", "bevel", "wear"}, "hull": {"subdivisions", "roundness", "variation", "smooth"},
                  "sheet": {"rows"}, "gable": set()}[part]
        if profile.keys() - fields:
            raise ValueError(f"Expected profile fields from {sorted(fields)}")
        edges(profile)
        if part != "sheet" and n != 1:
            raise ValueError("bays is unused for blocks, hull and gable")
        if part == "blocks":
            blocks(profile, [w, h, d])
        elif part == "hull":
            sub = profile.get("subdivisions", 2)
            if type(sub) != int or not 0 <= sub <= 5 or type(profile.get("smooth", False)) != bool:
                raise ValueError("Supply integer subdivisions 0..5 and boolean smooth")
            for key in ("variation", "roundness"):
                v = profile.get(key, 0)
                if type(v) not in (float, int) or not 0 <= v <= 1:
                    raise ValueError(f"{key} must be in [0,1]")
        else:
            rows = profile.get("rows", n)
            if type(rows) != int or rows < 1 or n * rows > 1048576:
                raise ValueError("Use positive sheet rows and at most 1048576 grid cells")
        return 0, 0, 0
    edges(profile)
    profile = {k: v for k, v in profile.items() if k not in ("bevel", "wear")}
    allowed = {"thickness"}
    if part in ("wall", "door", "stairs", "window"):
        allowed.add("inset")
    if part in ("door", "floor"):
        allowed.add("gap")
    if part in ("floor", "trim"):
        allowed.remove("thickness")
    if profile.keys() - allowed or any(type(v) not in (float, int) or not math.isfinite(v)
                                       or v < 0 for v in profile.values()):
        raise ValueError(f"Expected nonnegative section sizes from {sorted(allowed)}")
    inset = profile.get("inset", 0)
    t = profile.get("thickness", min(w/n, h, d) / 8 if part != "stairs" else h/n/4)
    gap = profile.get("gap", min(w/n, h) / 250 if part == "door" else 0)
    if part == "stairs":
        fits = inset < d/n and t < h/n
    elif part == "table":
        fits = (n+1)*t < w and 2*t < d and t < h
    elif part == "door":
        fits = w > 2*t + (n+1)*gap and h > t + 2*gap and d > 2*inset
    elif part == "floor":
        fits = gap < w/n and (n > 1 or not gap)
    elif part == "roof":
        fits = t < h
    elif part in ("bridge", "fence"):
        fits = w > (n+1)*t and 4*t < h and d >= t and (part == "fence" or d > 2*t)
    else:
        fits = w > (n+1)*t and d > 2*inset and (part != "window" or h > 2*t)
    if t <= 0 or not fits:
        raise ValueError("Profile leaves no usable space within the module")
    return t, inset, gap


def check_materials(step):
    used = set()
    count = len(step.get("maps", []))
    for slot, mat in step["materials"].items():
        if (not slot.strip() or not isinstance(mat, dict) or not mat or
                mat.keys() - {"id", "color", "opacity", "roughness", "metallic", "albedo", "normal", "orm", "band"} - KEYS):
            raise ValueError(f"Invalid material for {slot}")
        check(mat, slot)
        ident = mat.get("id", slot)
        color = mat.get("color", "#ffffff")
        if (not isinstance(ident, str) or not ident.strip() or not isinstance(color, str)
                or not re.fullmatch("#[a-fA-F0-9]{6}", color)):
            raise ValueError("Use nonempty material IDs and #rrggbb colors")
        for key in ("albedo", "normal", "orm"):
            if key in mat:
                if type(mat[key]) != int or not 0 <= mat[key] < count:
                    raise ValueError(f"{key} needs a zero-based index into maps")
                used.add(mat[key])
        for key in ("opacity", "roughness", "metallic"):
            v = mat.get(key, 1)
            if type(v) not in (float, int) or not 0 <= v <= 1:
                raise ValueError(f"{key} must be in [0,1]")
        if "band" in mat:
            v = mat["band"]
            if (step["part"] == "hull" or not isinstance(v, list) or len(v) != 2
                    or any(type(x) not in (int, float) for x in v) or not 0 <= v[0] < v[1] <= 1):
                raise ValueError("Use band [top,bottom] in 0..1 on planar parts")
    if len(used) != count:
        raise ValueError("Reference every image in maps")


def validate(step):
    section(step)
    if "grid" in step:
        check_grid([step[k] for k in ("width", "height", "depth")], step["grid"])
    if min(step.get("uv_scale", 1), step.get("texels_per_meter", 1)) <= 0:
        raise ValueError("uv_scale and texels_per_meter must be positive")
    if "uv_scale" in step and "texels_per_meter" in step:
        raise ValueError("Choose uv_scale or texels_per_meter")
    check_materials(step)


def needs(step):
    return {"solid": step["part"] != "sheet"}
