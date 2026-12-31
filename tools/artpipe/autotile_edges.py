"""Named Wang edges with registered masks and supplied or seeded interiors."""
from collections import Counter
import math

SIDES = "NESW"
BUILTINS = ("base", "transition")


def _file(row, name):
    if not isinstance(row.get(name), str) or not row[name].strip():
        raise ValueError(f"Expected an image path for {name}")


def validate(job):
    signatures = job.get("signatures")
    if job.get("mode", "custom") != "custom" or not isinstance(signatures, list) or not signatures:
        raise ValueError("Use a nonempty signatures list with mode custom")
    if "corner_rule" in job:
        raise ValueError("Custom signatures use shared edge corners, omit corner_rule")
    sources = job.get("edge_sources", {})
    if not isinstance(sources, dict):
        raise ValueError("edge_sources maps labels to {input, side?}")
    for name, spec in sources.items():
        if not isinstance(name, str) or not name.strip() or name in BUILTINS:
            raise ValueError("Use nonempty edge labels other than base and transition")
        if (not isinstance(spec, dict) or set(spec) - {"input", "side"}
                or spec.get("side", "N") not in tuple(SIDES)):
            raise ValueError("Each edge source needs input and optionally side N, E, S or W")
        _file(spec, "input")
    labels = set(BUILTINS) | set(sources)
    used = set()
    for row in signatures:
        if not isinstance(row, dict) or set(row) - {"edges", "mask", "variants"}:
            raise ValueError("Use {edges, mask?, variants?} in signatures")
        edges = row.get("edges")
        if (not isinstance(edges, dict) or set(edges) != set(SIDES)
                or not all(isinstance(v, str) and v in labels for v in edges.values())):
            raise ValueError("Supply N, E, S, W edges using base, transition or names in edge_sources")
        used.update(edges.values())
        if "mask" in row:
            _file(row, "mask")
        variants = row.get("variants", 1)
        if type(variants) is int and variants > 0:
            continue
        if not isinstance(variants, list) or not variants:
            raise ValueError("variants must be a positive count or a nonempty list of overrides")
        for item in variants:
            if not isinstance(item, dict) or set(item) - {"input", "transition", "mask"}:
                raise ValueError("Use {input?, transition?, mask?} per variant")
            if "transition" in item and not any("mask" in x for x in (item, row, job)):
                raise ValueError("A variant transition needs a mask for the interior")
            for key in item:
                _file(item, key)
    if sources.keys() - used:
        raise ValueError(f"Unused edge_sources: {sorted(sources.keys() - used)}")


def paths(job):
    """Nested inputs participate in slot binding, dependencies and recovery."""
    validate(job)
    for source in job.get("edge_sources", {}).values():
        yield source, "input"
    for row in job["signatures"]:
        if "mask" in row:
            yield row, "mask"
        if isinstance(row.get("variants"), list):
            for item in row["variants"]:
                for key in item:
                    yield item, key


def _view(pixels, side):
    """Axis zero points inward. Axis one always runs left to right or top to bottom."""
    if side in "EW":
        pixels = pixels.swapaxes(0, 1)
    return pixels[::-1] if side in "SE" else pixels


def _key(edges, side):
    return ("horizontal" if side in "NS" else "vertical", edges[side])


def _corners(strips, signatures):
    """Unify only endpoints that actually meet. Preserve a real 2x2 block per component."""
    import numpy as np
    links = {}
    for row in signatures:
        for h in "NS":
            for v in "WE":
                a = (*_key(row["edges"], h), v)
                b = (*_key(row["edges"], v), h)
                links.setdefault(a, set()).add(b)
                links.setdefault(b, set()).add(a)

    def block(endpoint):
        axis, label, end = endpoint
        strip = strips[axis, label]
        view = strip[:2, :2] if end in "WN" else strip[:2, :-3:-1]
        return view if axis == "horizontal" else view.swapaxes(0, 1)

    changed = []
    for root in sorted(links):
        pending = [root]
        while pending:
            key = pending.pop()
            if key not in links:
                continue
            pending.extend(links.pop(key))
            if not np.array_equal(block(key), block(root)):
                block(key)[:] = block(root)
                changed.append(dict(endpoint=key, copied_from=root))
    return sorted(changed, key=lambda record: record["endpoint"])


def _fit(pixels, edges, strips, feather):
    """Blend towards each source. Restore both boundary rows verbatim for box reduction."""
    import numpy as np
    from autotile import _blend_rgba

    for side in SIDES:
        strip = strips[_key(edges, side)]
        depth = len(strip)
        view = _view(pixels, side)[:depth]
        if depth > 2:
            t = np.arange(depth - 2, 0, -1)[:, None] / (depth - 1)
            if feather == "smooth":
                t = t*t*(3 - 2*t)
            elif feather == "hard":
                t = t >= .5
            view[2:] = _blend_rgba(strip[2:], view[2:], t)
    for side in SIDES:
        _view(pixels, side)[:2] = strips[_key(edges, side)][:2]


def check_pairs(sheet, entries, size):
    """Audit the actual atlas crops, excluding packing gutters. Each row is a Cartesian product."""
    from PIL import Image
    import numpy as np

    half = tuple((n + 1) // 2 for n in size)
    borders = []
    for entry in entries:
        rect = entry["rect"]
        x, y = rect["x"], rect["y"]
        tile = sheet.crop((x, y, x + rect["w"], y + rect["h"]))
        levels = (np.asarray(tile), np.asarray(tile.resize(half, Image.Resampling.BOX)))
        borders.append({s: tuple(_view(a, s)[0].tobytes() for a in levels) for s in SIDES})

    groups = []
    for side, opposite in ("EW", "SN"):
        labels = sorted({entry["edges"][d] for d in (side, opposite) for entry in entries})
        for label in labels:
            left, right = ([i for i, entry in enumerate(entries) if entry["edges"][d] == label]
                           for d in (side, opposite))
            count = len(left) * len(right)
            # Partition by the two actual byte strings. Matching class products count
            # every ordered pair (including self) without allocating a quadratic matrix.
            first = Counter(borders[i][side] for i in left)
            second = Counter(borders[j][opposite] for j in right)
            exact = sum(n * second[edge] for edge, n in first.items())
            if count != exact:
                i, j = next((i, j) for i in left for j in right if borders[i][side] != borders[j][opposite])
                level = "full" if borders[i][side][0] != borders[j][opposite][0] else "half"
                raise ValueError(f"{level} edge mismatch for {label}: {i}.{side} vs {j}.{opposite}")
            groups.append(dict(sides=side+opposite, label=label, first=left, second=right,
                               pairs=count, exact_both=exact))
    return dict(full=size, half=half, filter="BOX", channels="RGBA",
                legal_pairs=sum(g["pairs"] for g in groups), groups=groups)


def _preview(tiles, groups, fallback, feather="smooth"):
    from PIL import Image

    resample = Image.Resampling.NEAREST if feather == "hard" else Image.Resampling.LANCZOS
    # Show actual legal pairs with gaps between unrelated samples, not an invented map.
    pairs = [g for g in groups if g["pairs"]][:8]
    if not pairs:
        result = fallback.copy()
        result.thumbnail((2048, 2048), resample)
        return result

    tw, th = tiles[0].size
    # Stack horizontal joins in one column and place vertical joins in adjacent pairs.
    across = [g for g in pairs if g["sides"] == "EW"]
    down = [g for g in pairs if g["sides"] == "SN"]
    cols = (2 if across else 0) + min(2, len(down))
    rows = max(len(across), 2 * math.ceil(len(down)/2))
    result = Image.new("RGBA", (cols*(tw+4), rows*(th+4)))
    for i, group in enumerate(across):
        y = i*(th+4) + 2
        result.paste(tiles[group["first"][0]], (4, y))
        result.paste(tiles[group["second"][-1]], (4+tw, y))
    for i, group in enumerate(down):
        x = ((2 if across else 0) + i%2)*(tw+4) + 2
        y = (i//2)*2*(th+4) + 4
        result.paste(tiles[group["first"][0]], (x, y))
        result.paste(tiles[group["second"][-1]], (x, y+th))
    result.thumbnail((2048, 2048), resample)
    return result


def compose(job, cfg, base, transition, mask, resolve):
    from PIL import Image
    import numpy as np
    import sprites
    from autotile import _assemble, _blend_rgba, _resolve_feather

    cfg, feather_meta = _resolve_feather(job, cfg, base, transition)
    size = cfg["tile_size"] or base.size
    if min(size) < 5:
        raise ValueError("signatures need at least 5x5 to leave space between edge strips")
    depth = max(2, round(cfg["border"] * min(size)))
    resample = Image.Resampling.NEAREST if cfg["feather"] == "hard" else Image.Resampling.LANCZOS

    def read(image, mode="RGBA"):
        if isinstance(image, str):
            image = sprites._read(resolve(image))
        if image.size != base.size:
            raise ValueError("Custom masks, variants and edge sources must match the swatches")
        return np.asarray(image.convert(mode).resize(size, resample))

    originals = {"base": read(base), "transition": read(transition)}
    signatures = job["signatures"]
    sources = job.get("edge_sources", {})
    names = list(dict.fromkeys(row["edges"][s] for row in signatures for s in SIDES))
    strips = {}
    for name in names:
        spec = sources.get(name, {})
        donor = originals[name] if name in originals else read(spec["input"])
        for axis, side in (("horizontal", "N"), ("vertical", "W")):
            if any(row["edges"][s] == name for row in signatures for s in ("NS" if side == "N" else "WE")):
                strip = _view(donor, spec.get("side", side))[:depth]
                if strip.shape[1] != _view(donor, side).shape[1]:
                    raise ValueError(f"Length of {name} does not fit the {axis} edge")
                strips[axis, name] = strip.copy()
    overrides = _corners(strips, signatures)
    rng = np.random.default_rng(job.get("seed", 0))

    def tiles():
        for index, row in enumerate(signatures):
            edges = row["edges"]
            variants = row.get("variants", 1)
            auto = type(variants) is int
            if auto:
                if variants > math.prod(size):
                    raise ValueError("More variants than distinct swatch offsets")
                offsets = rng.choice(math.prod(size) - 1, size=variants - 1, replace=False) + 1
            for variant in range(variants if auto else len(variants)):
                override = {} if auto else variants[variant]
                a = read(override["input"]) if "input" in override else originals["base"]
                b = read(override["transition"]) if "transition" in override else originals["transition"]
                shift = [0, 0]
                if auto and variant:
                    dy, dx = divmod(int(offsets[variant-1]), size[0])
                    shift = [dx, dy]
                    a, b = (np.roll(im, shift, axis=(1, 0)) for im in (a, b))
                stencil = override.get("mask", row.get("mask", mask))
                pixels = a.copy() if stencil is None else _blend_rgba(a, b, read(stencil, "L") / 255.)
                _fit(pixels, edges, strips, cfg["feather"])
                yield pixels, dict(edges=edges, signature=index, variant=variant, offset=shift)

    count = sum(v if type(v) is int else len(v) for v in (r.get("variants", 1) for r in signatures))
    result = _assemble(cfg, size, count, tiles())
    entries = result["meta"]["tiles"]
    pairs = check_pairs(result["sheet"], entries, size)
    result["meta"].update(edge_labels=names, edge_checks=pairs, corner_overrides=overrides,
                          edge_depth=depth, locked_depth=2)
    result["meta"].update(feather_meta)
    if cfg["preview"]:
        result["preview"] = _preview(result["tiles"], pairs["groups"], result["sheet"], cfg["feather"])
    return result
