"""Construct a 2.5D scene from one registered backdrop. Planning uses only stdlib."""

import math
from pathlib import Path

import depth_map

FIELDS = (
    "input mode masks threshold fov lit depth invert resolution near far count cuts fill engine prompt steps strength feather "
    "max_triangles split solid proxies preview frames fps dolly"
)
LIMITATIONS = "Results vary from one input to the next. Look at each one before you use it."
DEFAULTS = dict(
    mode="layers",
    fov=50,
    lit=False,
    invert=False,
    resolution=700,
    near=3,
    far=9,
    count=3,
    fill="cpu",
    engine="sdxl",
    prompt="Continue the surrounding background.",
    steps=28,
    strength=0.75,
    feather=12,
    max_triangles=16000,
    split=0.25,
    solid=False,
    preview=True,
    frames=5,
    fps=8,
    dolly=0.06,
)
OPTIONS = {
    "mode": ["layers", "relief", "projection"],
    "fov": "vertical degrees",
    "depth": "registered image, white near, or omit for depth step",
    "masks": "registered foreground masks, back to front, threshold 128 (forces fill=cpu)",
    "cuts": "count-1 ascending thresholds in (0,1), default along the edges of the depth map",
    "fill": ["cpu", "inpaint"],
    "fill_path": "layers mode: cpu continues the colours beside what a nearer card hides, without a model; inpaint paints over that with SDXL/anime (needs ComfyUI). masks use cpu",
    "engine": ["sdxl", "anime"],
    "strength": "inpaint: how far the painting may leave the cpu fill, 0..1; 1 paints new things from nothing",
    "feather": "inpaint transition inside occlusion in pixels, 0 disables",
    "split": "maximum continuous depth jump, 1 disables",
    "solid": "close the back of the relief, so that it is a solid",
    "dolly": "signed fraction of nearest view width",
    "proxies": [
        {"type": "ground", "y": -1, "near": 3, "far": 9},
        {"type": "wall", "x": 2, "near": 3, "far": 9},
        {"type": "card", "distance": 9, "rect": [0, 0, 1, 1]},
    ],
}


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _distances(row):
    a, b = row.get("near"), row.get("far")
    if not (_number(a) and _number(b) and 0 < a < b):
        raise ValueError("expected distances 0 < near < far")


def _proxy(row):
    if not isinstance(row, dict) or row.get("type") not in ("ground", "wall", "card"):
        raise ValueError("proxies need type ground, wall or card")
    if row["type"] == "card":
        d, rect = row.get("distance"), row.get("rect", [0, 0, 1, 1])
        if set(row) - {"type", "distance", "rect"} or not _number(d) or d <= 0:
            raise ValueError("card needs positive distance and optional rect")
        if (
            not isinstance(rect, list)
            or len(rect) != 4
            or not all(map(_number, rect))
            or not (0 <= rect[0] < rect[2] <= 1 and 0 <= rect[1] < rect[3] <= 1)
        ):
            raise ValueError("rect needs normalized [left, top, right, bottom]")
    else:
        _distances(row)
        axis = "y" if row["type"] == "ground" else "x"
        if set(row) - {"type", "near", "far", axis} or not _number(row.get(axis)) or row[axis] == 0:
            raise ValueError(f"{row['type']} needs nonzero {axis}, near and far")
        if axis == "y" and row[axis] > 0:
            raise ValueError("ground y must be negative")


def validate(job):
    if job.get("fill") == "auto":
        raise ValueError("Artpipe 1.0 removed fill=auto. Please choose fill from the two remaining options. "
                         "Use fill=cpu for local gap filling or fill=inpaint for model painting.")
    j = {**DEFAULTS, **job}
    if "masks" in j:
        masks = j["masks"]
        if not isinstance(masks, list) or not 1 <= len(masks) <= 31 or not all(
                isinstance(mask, str) and mask.strip() for mask in masks):
            raise ValueError("Supply 1..31 back-to-front foreground masks")
        if (j["mode"] != "layers" or job.get("fill") == "inpaint" or
                job.keys() & {"depth", "invert", "cuts", "count", "resolution", "engine", "prompt", "steps",
                             "strength", "feather"}):
            raise ValueError("Masks replace depth bands and use CPU fill in layers mode")
        threshold = j.get("threshold", 128)
        if type(threshold) is not int or not 1 <= threshold <= 255:
            raise ValueError("threshold must be an integer in 1..255")
    elif "threshold" in j:
        raise ValueError("threshold requires masks")
    for key in ("mode", "engine", "fill"):
        if j[key] not in OPTIONS[key]:
            raise ValueError(f"choose {key} from {OPTIONS[key]}")
    for key in ("invert", "lit", "solid", "preview"):
        if type(j[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key, low, high in (
        ("count", 2, 32),
        ("steps", 1, 1000),
        ("resolution", 1, 16384),
        ("frames", 2, 120),
        ("fps", 1, 100),
        ("feather", 0, 1024),
        ("max_triangles", 14 if j["solid"] else 2, 200000),
    ):
        if type(j[key]) is not int or not low <= j[key] <= high:
            raise ValueError(f"{key} must be an integer in {low}..{high}")
    if not _number(j["fov"]) or not 0 < j["fov"] < 180:
        raise ValueError("fov must be between 0 and 180 degrees")
    if not _number(j["dolly"]) or not 0 < abs(j["dolly"]) < 1:
        raise ValueError("absolute dolly must be between 0 and 1")
    if not _number(j["split"]) or not 0 < j["split"] <= 1:
        raise ValueError("split must be in (0,1]")
    if not _number(j["strength"]) or not 0 < j["strength"] <= 1:
        raise ValueError("strength must be in (0,1]")
    _distances(j)
    if "cuts" in j:
        cuts = j["cuts"]
        if (
            not isinstance(cuts, list)
            or len(cuts) != j["count"] - 1
            or not all(_number(x) and 0 < x < 1 for x in cuts)
            or cuts != sorted(set(cuts))
        ):
            raise ValueError("cuts needs count-1 ascending depth thresholds in (0,1)")
    if j["mode"] == "projection":
        if not isinstance(j.get("proxies"), list) or not j["proxies"]:
            raise ValueError("projection needs a nonempty proxies list")
        for row in j["proxies"]:
            _proxy(row)
    for valid, keys in (
        (j["mode"] == "layers", "count cuts fill"),
        (j["mode"] == "layers" and j["fill"] != "cpu", "prompt engine steps strength feather"),
        (j["mode"] == "relief", "max_triangles split solid"),
        (j["mode"] == "projection", "proxies"),
        (j["mode"] != "projection", "depth invert near far"),
        (j["mode"] != "projection" and "depth" not in j, "resolution"),
        (j["preview"], "frames fps dolly"),
    ):
        ignored = job.keys() & set(keys.split())
        if ignored and not valid:
            raise ValueError(f"unused options for these settings: {sorted(ignored)}"
                             + (". They belong to fill=inpaint; the default is fill=cpu" if "strength" in keys and j["mode"] == "layers" else ""))


def paints(job):
    """Whether an image model paints what the nearer cards hide."""
    return (job.get("mode", "layers") == "layers" and "masks" not in job
            and job.get("fill", DEFAULTS["fill"]) == "inpaint")


def models(job):
    """Required visual passes."""
    if job.get("mode", "layers") != "projection" and "depth" not in job and "masks" not in job:
        yield "depth"
    if paints(job):
        yield job.get("engine", DEFAULTS["engine"])


def passes(job):
    """The ComfyUI steps inside this one, so that a missing server or node shows before any work."""
    needed = list(models(job))
    if "depth" in needed:
        yield dict(id=job["id"], kind="depth", engine="da3", input=job["input"], resolution=job.get("resolution", DEFAULTS["resolution"]))
    if paints(job):
        yield dict(id=job["id"], kind="inpaint", input=job["input"], mask="hidden.png", engine=needed[-1],
                   prompt=job.get("prompt", DEFAULTS["prompt"]), seed=job.get("seed", 42),
                   steps=job.get("steps", DEFAULTS["steps"]), **_start(job.get("strength", DEFAULTS["strength"])))


def _start(strength):
    """What the model starts from: grey at full strength, else the CPU fill, whose colours keep new things out."""
    return (dict(inpaint_latent="vae_inpaint") if strength == 1 else
            dict(inpaint_latent="noise_mask", differential=32, denoise=strength))


def plan_note(job):
    """What the plan has to say about the fill, else None."""
    return "Masks fill the hidden parts with the colours beside them (fill cpu)." if "masks" in job else None


def outputs(job):
    mode = job.get("mode", "layers")
    count = job.get("count", DEFAULTS["count"]) if mode == "layers" else 1
    if "masks" in job:
        count = len(job["masks"]) + 1
    files = {
        "": "glb",
        "scene.glb": "glb",
        "scene.json": "scene",
        "layers": "directory",
        **{f"layers/{i:02d}.png": "image" for i in range(count)},
    }
    if mode != "projection" and "masks" not in job:
        files["depth.png"] = "image"
    if job.get("preview", True):
        files.update({"frames": "directory", "preview.webp": "image", "reference.png": "image"})
    return files


def resolve_fill(job):
    """Masks always fill on the CPU. Nothing else changes the fill the caller asked for."""
    if "masks" in job:
        job["fill"] = "cpu"


def _depth(j, dest, resolve, render, size):
    import numpy as np
    from PIL import Image
    from visual import visual

    if "depth" in j:
        path = resolve(j["depth"])
    else:
        path = visual(dict(kind="depth", engine="da3", input=j["input"], resolution=j["resolution"]), dest, resolve, render)
    with Image.open(path) as im:
        # Keep all 16 bits for painted displacement. DA3 returns 8-bit RGB.
        if im.mode == "F":
            depth = np.asarray(im)
            if not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > 1:
                raise ValueError("Float depth maps must be normalized to 0..1")
        elif im.mode.startswith("I;16") or im.mode == "I":
            depth = np.asarray(im, dtype=np.float32) / 65535
        else:
            depth = np.asarray(im.convert("L"), dtype=np.float32) / 255
    if "depth" not in j and (not depth.any() or (min(depth.shape) == 1 and min(size) > 1)):
        raise ValueError("Generated depth map is black or collapsed")
    if depth.shape != size[::-1]:
        depth = np.asarray(Image.fromarray(depth).resize(size, Image.Resampling.BILINEAR))
    depth = np.clip(1 - depth if j["invert"] else depth, 0, 1)
    Image.fromarray(np.rint(depth * 65535).astype("uint16")).save(dest / "depth.png")
    return depth


def _row_fill(rgb, mask):
    """Continue the colours on both sides of a hole along the row, the way the camera moves.

    Returns the picture and the mask of rows that have nothing to continue."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    hole = np.asarray(mask.convert("L")) > 0
    if not hole.any() or hole.all():
        return rgb, mask
    colour, known = np.asarray(rgb.convert("RGB"), dtype=np.float32), (~hole).astype(np.float32)
    # A few pixels beside the hole, so that one odd pixel draws no line.
    share = uniform_filter1d(known, 5, axis=1, mode="constant")
    near = uniform_filter1d(colour * known[:, :, None], 5, axis=1, mode="constant") / np.maximum(share, 1e-6)[:, :, None]
    h, w = hole.shape
    x, y = np.arange(w), np.arange(h)[:, None]
    left = np.maximum.accumulate(np.where(hole, -1, x), axis=1)
    right = np.minimum.accumulate(np.where(hole, w, x)[:, ::-1], axis=1)[:, ::-1]
    a = np.where(left >= 0, 1 / np.maximum(x - left, 1.0) ** 2, 0)
    b = np.where(right < w, 1 / np.maximum(right - x, 1.0) ** 2, 0)
    total = a + b
    filled = (near[y, np.maximum(left, 0)] * a[:, :, None] + near[y, np.minimum(right, w - 1)] * b[:, :, None])
    filled /= np.maximum(total, 1e-12)[:, :, None]
    done = hole & (total > 0)
    # Even out the steps between rows inside the hole.
    weight = gaussian_filter1d(done.astype(np.float32), 1.5, axis=0)
    smooth = gaussian_filter1d(filled * done[:, :, None], 1.5, axis=0) / np.maximum(weight, 1e-6)[:, :, None]
    out = np.where(done[:, :, None], np.rint(smooth), colour).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out), Image.fromarray(hole & ~done).convert("L")


def _cpu_fill(rgb, mask):
    """Continue colours along the rows. Rows without any get them from a mip pyramid."""
    from PIL import Image

    rgb, mask = _row_fill(rgb, mask)
    pyramid = []
    while mask.getbbox():
        pyramid.append((rgb, mask))
        size = ((rgb.width + 1) // 2, (rgb.height + 1) // 2)
        rgba = rgb.convert("RGBA")
        rgba.putalpha(mask.convert("L").point(lambda x: 255 - x))
        reduced = rgba.resize(size, Image.Resampling.BOX)
        rgb = reduced.convert("RGB")
        mask = reduced.getchannel("A").point(lambda x: 255 if x == 0 else 0)
    for original, mask in reversed(pyramid):
        rgb = Image.composite(rgb.resize(original.size, Image.Resampling.BILINEAR), original, mask)
    return rgb


def _repair(j, dest, source, image, occluded, row, i, render):
    from PIL import Image, ImageFilter
    import repaint

    # Dilate depth cliffs for the repair context. Keep some context
    # even when the visible part is narrower than the dilation.
    mask = Image.fromarray(occluded).convert("L")
    dilated = mask.filter(ImageFilter.MaxFilter(5))
    context = dilated if dilated.getextrema()[0] == 0 else mask
    extension = _cpu_fill(image.convert("RGB"), context)
    if j["fill"] == "cpu":
        return extension
    work = dest / f"repair-{i:02d}"
    work.mkdir()
    context.save(work / "hidden.png")
    if j["strength"] < 1:
        source = work / "start.png"
        extension.save(source)
    row["seed"] = (j.get("seed", 42) + i) % 2**63
    step = dict(
        kind="inpaint",
        input=source,
        mask=work / "hidden.png",
        engine=j["engine"],
        prompt=j["prompt"],
        seed=row["seed"],
        steps=j["steps"],
        **_start(j["strength"]),
    )

    def checked_render(graph):
        path = render(graph)
        with Image.open(work / "source.png") as canvas, Image.open(path) as result:
            if result.size not in (canvas.size, image.size):
                raise ValueError(f"Unexpected inpaint dimensions {result.size} for layer {i}")
            if not result.convert("RGB").getbbox():
                raise ValueError(f"Black inpaint result for layer {i}")
        return path

    # The whole mask is new paint: a feathered paste would bring back the object that hides it.
    with Image.open(repaint.run_legacy_repair(step, work, Path, checked_render)) as painted:
        fill = painted.convert("RGB")
    if j["feather"]:
        # Suppress invented contours right along a moving edge.
        blend = mask.filter(ImageFilter.GaussianBlur(j["feather"]))
        fill = Image.composite(fill, extension, blend.point(lambda x: (x - 170) * 3))
    return fill


def _separate(source, masks, folder):
    """Visible pixels are copied exactly. Only nearer masks can hide this layer."""
    import numpy as np
    from PIL import Image

    files, metadata = [], []
    paint = np.asarray(source)
    occupied = np.zeros(paint.shape[:2], bool)
    for i in reversed(range(len(masks)+1)):
        region = masks[i-1] if i else np.ones_like(occupied)
        visible = region & ~occupied
        if not visible.any():
            raise ValueError(f"Layer {i} needs some visible pixels for color interpolation")
        hidden = region & occupied
        layer = np.zeros_like(paint)
        layer[visible] = paint[visible]
        if hidden.any():
            # Never sample the covering object or another background band.
            fill = _cpu_fill(source.convert("RGB"), Image.fromarray(~visible).convert("L"))
            layer[hidden, :3] = np.asarray(fill)[hidden]
            layer[hidden, 3] = 255
        occupied |= region
        path = folder / f"{i:02d}.png"
        im = Image.fromarray(layer)
        im.save(path)
        files.append(path)
        metadata.append(dict(file="layers/"+path.name, visible_pixels=int(visible.sum()),
                             filled_pixels=int(hidden.sum()), bbox=im.getbbox()))
    return files[::-1], metadata[::-1]


def _masked_cards(j, dest, image, resolve):
    import numpy as np
    from PIL import Image
    from spatial import card_layout

    if image.getchannel("A").getextrema()[0] != 255:
        raise ValueError("Masked cards require an opaque painting")
    masks = []
    for ref in j["masks"]:
        with Image.open(resolve(ref)) as mask:
            if mask.size != image.size:
                raise ValueError("Masks must match the painting")
            alpha = mask.convert("RGBA").getchannel("A")
            channel = alpha if alpha.getextrema()[0] < 255 else depth_map.eight_bit(mask).convert("L")
            masks.append(np.asarray(channel) >= j.get("threshold", 128))
    folder = dest / "layers"
    folder.mkdir()
    files, rows = _separate(image, masks, folder)
    near = j["near"]
    distances = np.linspace(j["far"], near, len(files)).tolist()
    layout = dict(height=2 * near * math.tan(math.radians(j["fov"]) / 2),
                  depths=[d - near for d in distances])
    parts, scene = card_layout(layout, files, eye=near)
    for row, fields, distance in zip(scene["layers"], rows, distances):
        row.update(fields, distance=distance)
    _coverage(files, distances, j["dolly"])
    scene.update(fill="cpu", coverage={"exposed_edges": "covered", "threshold": j.get("threshold", 128)})
    return parts, scene


def _coverage(files, distances, travel):
    """Check both exposed edges of the cropped lateral review at source resolution."""
    from PIL import Image

    with Image.open(files[0]) as base:
        w, h = base.size
    margin = abs(travel) * w / 2
    for sign in (-1, 1):
        composite = Image.new("RGBA", (w, h))
        for path, distance in zip(files, distances):
            offset = sign * margin * distances[-1] / distance
            box = (max(0, margin + offset), 0, min(w, w - margin + offset), h)
            with Image.open(path) as card:
                composite.alpha_composite(card.resize((w, h), Image.Resampling.BILINEAR, box))
        if composite.getchannel("A").getextrema()[0] != 255:
            raise ValueError("Uncovered pixels at exposed card edge")


def _best_cuts(depth, count):
    """Depth thresholds that run along edges in the depth map and split as few connected surfaces as possible.

    A threshold is good where neighbouring pixels jump across it, and bad where a surface slides through it.
    """
    import numpy as np

    bins, equal = 100, [i / count for i in range(1, count)]
    step = max(1, max(depth.shape) // 640)
    small = np.asarray(depth, dtype=np.float64)[::step, ::step]
    slides, jumps = np.zeros(bins + 2), np.zeros((bins + 2, bins + 2))
    for a, b in ((small[:, 1:], small[:, :-1]), (small[1:], small[:-1])):
        low, high = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
        first, last = np.ceil(low * bins).astype(int), np.ceil(high * bins).astype(int)
        jump, slide = high - low > 0.03, last > first
        np.add.at(jumps, (first[jump & slide], last[jump & slide]), 1)
        np.add.at(slides, first[slide & ~jump], 1)
        np.add.at(slides, last[slide & ~jump], -1)
    slid = np.cumsum(slides)
    # wide[f, t]: jumps that start at f or lower and end above t.
    wide = np.cumsum(np.cumsum(jumps[:, ::-1], axis=1)[:, ::-1], axis=0)

    def cost(last, at):
        """An edge counts once, for the first cut that crosses it."""
        return slid[at] - (wide[at, at + 1] - (wide[last, at + 1] if last else 0))

    # Pixels below each threshold. Every card needs its share, or a cut would only shave off a corner.
    below = np.searchsorted(np.sort(small.ravel()), np.arange(bins + 1) / bins) / small.size
    share, gap = 0.4 / count / 2, max(2, bins // (4 * count))
    best = {0: (0.0, ())}
    for _ in range(count - 1):
        reached = {}
        for at in range(1, bins):
            options = [(value + cost(last, at), (*path, at)) for last, (value, path) in best.items()
                       if at - last >= gap and below[at] - below[last] >= share]
            if options:
                reached[at] = min(options)
        best = reached
    ends = [found for at, found in best.items() if bins - at >= gap and 1 - below[at] >= share]
    return [at / bins for at in min(ends)[1]] if ends else equal


def _whole(values, cut):
    """Pixels in front of a cut, with an object that lies right at the cut kept whole.

    One threshold for the whole picture also runs through the middle of objects at that depth, and their halves then
    slide over each other. The cheapest border is sought instead: free along a jump in depth, dear through an even
    surface, while a pixel may change sides for a price that grows with its distance from the cut.
    """
    import numpy as np
    from scipy.ndimage import label, sum_labels
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow

    front = values >= cut
    step = -(-max(values.shape) // 320)
    small = values[step // 2 :: step, step // 2 :: step]
    if min(small.shape, default=0) < 2 or front.all() or not front.any():
        return front
    h, w = small.shape
    ids, away = np.arange(h * w).reshape(h, w), small - cut
    source, sink = h * w, h * w + 1
    links = []
    for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
        hold = np.where(np.abs(small[a] - small[b]) < 0.03, 400, 4)
        links += [(ids[a], ids[b], hold), (ids[b], ids[a], hold)]
    price = np.rint(np.where(np.abs(away) < 0.1, np.abs(away) * 100, 10000)).astype(int)
    links += [(np.full_like(ids, source), ids, np.where(away >= 0, price, 0)),
              (ids, np.full_like(ids, sink), np.where(away < 0, price, 0))]
    rows, cols, weights = (np.concatenate([np.ravel(link[k]) for link in links]) for k in range(3))
    graph = coo_array((weights.astype(np.int32), (rows, cols)), shape=(h * w + 2,) * 2).tocsr()
    rest = graph - maximum_flow(graph, source, sink).flow
    rest.eliminate_zeros()
    side = np.zeros(h * w + 2, dtype=bool)
    side[breadth_first_order(rest, source, return_predecessors=False)] = True
    changed = side[:-2].reshape(h, w) != (away >= 0)
    # Only an object that becomes whole changes sides. A border that merely moves within a sky or a floor stays.
    parts, count = label(changed)
    torn = []
    for sides in (away >= 0, (away >= 0) ^ changed):
        edge = np.zeros((h, w))
        for a, b in ((np.s_[:, 1:], np.s_[:, :-1]), (np.s_[1:], np.s_[:-1])):
            cut_through = (sides[a] != sides[b]) & (np.abs(small[a] - small[b]) < 0.03)
            edge[a] += cut_through
            edge[b] += cut_through
        torn.append(sum_labels(edge, parts, np.arange(count + 1)))
    changed &= (torn[1] <= 0.25 * torn[0])[parts]
    # Back to full size: a pixel follows a changed neighbour of its own depth, so outlines stay sharp.
    ahead = away >= 0
    y, x = (np.minimum(np.arange(n) // step, m - 1) for n, m in zip(values.shape, small.shape))
    near, back, forth = np.pad(small, 1, mode="edge"), np.pad(changed & ahead, 1), np.pad(changed & ~ahead, 1)
    for dy in range(3):
        for dx in range(3):
            at = np.ix_(y + dy, x + dx)
            alike = np.abs(near[at] - values) < 0.03
            front = (front | (forth[at] & alike)) & ~(back[at] & alike)
    return front


def _bands(depth, cuts):
    """Card number of every pixel, and the same without the rims: (bands, core).

    A depth map fades over a few pixels at an outline. Cut there, the rim stays behind as ghost lines when the card
    moves, so an object takes a narrow strip around it along. The core tells where the strip shows what lies behind.
    """
    import numpy as np
    from scipy.ndimage import binary_dilation, binary_erosion, maximum_filter, minimum_filter

    reach = round(max(depth.shape) / 240)
    if not reach:
        bands = np.searchsorted(cuts, depth, side="right")
        return bands, bands
    size, values = 2 * reach + 1, np.asarray(depth, dtype=np.float32)
    for _ in range(2):
        # No halfway depths at a jump: near side or far side.
        low, high = minimum_filter(values, size), maximum_filter(values, size)
        side = np.where(values - low > 0.3 * (high - low), high, low)
        values = np.where(high - low > 0.06, side, values)
    core = np.zeros(values.shape, dtype=np.int64)
    front = np.ones(values.shape, dtype=bool)
    for cut in cuts:
        front = front & _whole(values, cut)
        core += front
    # What shows through a narrow gap in an object, or a scrap of it, would stay behind: it goes with the object.
    pad = 4 * reach
    lines = np.ones((1, pad + 1), bool), np.ones((pad + 1, 1), bool)
    for i in range(len(cuts), 0, -1):
        front = np.pad(core >= i, pad, mode="edge")
        for change in (binary_dilation, binary_erosion):
            for line in lines:
                front = change(front, line)
        core = np.where(front[pad:-pad, pad:-pad] & (core < i), i, core)
    jump = maximum_filter(values, size) - values > 0.06
    return np.where(jump, maximum_filter(core, size), core), core


def _same_surface(depth, rgb, visible, hidden, cut, reach):
    """Hidden pixels where the visible surface runs on under the nearer card: no jump in depth, no outline in the picture."""
    import numpy as np
    from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter, minimum_filter

    size = 2 * round(max(depth.shape) / 240) + 1
    even = maximum_filter(depth, size) - minimum_filter(depth, size) <= 0.06
    soft = gaussian_filter(rgb.astype(np.float32), (1, 1, 0))
    steps = maximum_filter(soft, (3, 3, 1)) - minimum_filter(soft, (3, 3, 1))
    even &= steps.max(-1) <= 24
    there = hidden & even & (depth < cut + 0.08)
    if not there.any():
        return np.zeros_like(hidden)
    return binary_dilation(visible & even, mask=there | (visible & even), iterations=reach) & there


def _tips(rgb, bands, core):
    """Leaves, hair and ropes reach out past the outline of the depth map: (bands with them, where they are).

    In and next to the rim of an object, thin things in its colour rather than that of the background go with it.
    Left behind, they would hang in the air as a trail of specks when the card moves.
    """
    import numpy as np
    from scipy.ndimage import binary_opening, gaussian_filter, maximum_filter

    reach = round(max(core.shape) / 240)
    found = np.zeros(core.shape, bool)
    if not reach:
        return bands, found
    colours, spread, grown = rgb.astype(np.float32), 2.0 * reach, bands
    for i in range(1, int(core.max()) + 1):
        front, rim = core >= i, (bands >= i) & (core < i)
        zone = maximum_filter(rim, 2 * reach + 1) & ~front
        behind = ~front & ~maximum_filter(rim, 2 * reach + 1)
        if not rim.any() or not behind.any():
            continue

        def off(mask):
            """How far each pixel is from the mean colour of the nearby part of `mask`."""
            weight = gaussian_filter(mask.astype(np.float32), spread)
            mean = np.stack([gaussian_filter(colours[..., k] * mask, spread) for k in range(3)], -1)
            gap = np.abs(colours - mean / np.maximum(weight, 1e-6)[..., None]).max(-1)
            return np.where(weight > 1e-4, gap, np.inf)

        alike = off(front) < 0.7 * off(behind)
        tips = zone & alike & ~binary_opening(alike & ~front, np.ones((2 * reach + 1,) * 2, bool))
        # The blended pixels around a tip are neither one nor the other.
        tips = maximum_filter(tips, 3) & ~front
        grown = np.where(tips & (grown < i), i, grown)
        found |= tips
    return grown, found


def _layers(j, dest, source, image, depth, render):
    import numpy as np
    from PIL import Image, ImageFilter
    from scipy.ndimage import maximum_filter
    from spatial import card_layout

    count = j["count"]
    boundaries = [0.0, *(j.get("cuts") or _best_cuts(depth, count)), 1.0]
    bands, core = _bands(depth, boundaries[1:-1])
    rgba = np.asarray(image)
    bands, tips = _tips(rgba[:, :, :3], bands, core)
    core = maximum_filter(core, 3)
    distances = np.linspace(j["far"], j["near"], count).tolist()
    folder = dest / "layers"
    folder.mkdir()
    files, info = [], []
    alpha = rgba[:, :, 3]
    for i, distance in enumerate(distances):
        path = folder / f"{i:02d}.png"
        files.append(path)
        visible = bands == i
        # Never put fill behind a translucent source pixel. Its original alpha
        # must survive straight-alpha compositing from the reference camera.
        occluded = (bands > i) & (alpha == 255)
        radius = math.ceil(image.width * abs(j["dolly"]) / 2) + 2
        runs_on = (_same_surface(depth, rgba[:, :, :3], visible, occluded, boundaries[i + 1], 2 * radius)
                   if visible.any() and occluded.any() else np.zeros_like(visible))
        # Under the rim of a nearer object the picture shows this card or one behind it.
        rim = occluded & (core <= i)
        known = runs_on | (rim & ~tips)
        hidden = occluded
        if i > bands.min():
            # Extend a middle band only where it could be revealed by the
            # horizontal move, not under unrelated silhouettes across the frame.
            sums = np.pad(visible, ((0, 0), (radius + 1, radius))).cumsum(1, dtype=np.int32)
            hidden = occluded & (sums[:, 2 * radius + 1 :] > sums[:, : -2 * radius - 1])
        layer = np.zeros((*depth.shape, 4), dtype=np.uint8)
        layer[visible] = rgba[visible]
        row = {
            "file": f"layers/{path.name}",
            "distance": distance,
            "depth_range": boundaries[i : i + 2],
            "visible_pixels": int(visible.sum()),
            "filled_pixels": 0,
        }
        behind = rgba[:, :, :3]
        if visible.any() and hidden.any():
            fill = _repair(j, dest, source, image, occluded & ~known, row, i, render)
            # What hides this card must not bleed into the edge of its fill.
            behind = np.where((occluded & ~known)[:, :, None], np.asarray(fill), behind)
            layer[hidden, :3] = behind[hidden]
            layer[hidden, 3] = 255
            row["filled_pixels"] = int(hidden.sum())
        # Straight-alpha bilinear sampling also reads the transparent neighbor.
        border = np.asarray(Image.fromarray(layer[:, :, 3]).filter(ImageFilter.MaxFilter(3))) > 0
        border &= layer[:, :, 3] == 0
        layer[border, :3] = behind[border]
        Image.fromarray(layer).save(path)
        info.append(row)
    near = j["near"]
    layout = {
        "height": 2 * near * math.tan(math.radians(j["fov"]) / 2),
        "depths": [d - near for d in distances],
    }
    parts, scene = card_layout(layout, files, eye=near)
    for row, details in zip(scene["layers"], info):
        row.update(details)
    scene["fill"] = j["fill"]
    if j["fill"] == "inpaint":
        scene["repair"] = {k: j[k] for k in ("engine", "prompt", "steps", "strength", "feather")}
    else:
        scene["warnings"] = ["CPU hole fill interpolates surrounding colors. Inspect disocclusions."]
    return parts, scene


def _grid(u, v, distance, half):
    """Unproject normalized screen samples into a Y-up mesh looking down -Z."""
    import numpy as np

    d = np.broadcast_to(distance, u.shape)
    xyz = np.stack(((2 * u - 1) * d * half[0], (1 - 2 * v) * d * half[1], -d), axis=-1)
    a = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()[:, None]
    stride = u.shape[1]
    faces = a + [0, stride, 1, 1, stride, stride + 1]
    return xyz.reshape(-1, 3), np.column_stack((u.ravel(), v.ravel())), faces.reshape(-1, 3)


def _split_grid(depth, rows, cols, j, half):
    """Give each cell its own corner samples at cliffs and share smooth corners."""
    import numpy as np
    from PIL import Image

    if j["solid"]:
        # Leave room for thin return walls between the two banks of each cut.
        rows, cols = (rows + 1) // 2, (cols + 1) // 2
    cells = np.asarray(Image.fromarray(depth).resize((cols, rows), Image.Resampling.NEAREST))
    adjacent = np.lib.stride_tricks.sliding_window_view(np.pad(cells, 1, mode="edge"), (2, 2))
    mean = adjacent.mean(axis=(-1, -2))
    # Each adjacent corner may move up to half the permitted triangle span.
    smooth = np.ptp(adjacent, axis=(-1, -2)) <= j["split"] / 2
    samples = np.repeat(np.repeat(cells, 2, axis=0), 2, axis=1)
    for y in range(2):
        for x in range(2):
            sl = np.s_[y : y + rows, x : x + cols]
            samples[y::2, x::2] = np.where(smooth[sl], mean[sl], cells)

    def axis(n):
        values = np.repeat(np.linspace(0, 1, n + 1), 2)[1:-1]
        if j["solid"]:
            values[1:-1:2] -= 0.01 / n
            values[2:-1:2] += 0.01 / n
        return values

    u, v = np.meshgrid(axis(cols), axis(rows))
    xyz, uv, faces = _grid(u, v, j["far"] - samples * (j["far"] - j["near"]), half)
    if not j["solid"]:
        # The duplicated lines project onto the same pixels. Omit the walls
        # between them, then weld only vertices that also coincide in depth.
        faces = faces.reshape(len(v) - 1, len(u[0]) - 1, 2, 3)[::2, ::2].reshape(-1, 3)
        xyz, keep, remap = np.unique(xyz, axis=0, return_index=True, return_inverse=True)
        uv, faces = uv[keep], remap.ravel()[faces]
    return xyz, uv, faces, u.shape


def _relief(j, depth, half):
    import numpy as np
    from PIL import Image

    # Decimate in image space, retaining the silhouette and full-resolution UVs.
    # A solid needs 2 triangles per cell plus 3 per boundary edge.
    h, w = depth.shape
    ratio = w / h
    extra = 3 if j["solid"] else 0
    # A rear projection covers disocclusions through split edges. Charge its
    # two triangles to the same budget and keep it clear of the farthest sample.
    backstop = not j["solid"] and j["split"] < 1 and j["max_triangles"] >= 4
    target = j["max_triangles"] // 2 - int(backstop)
    b = extra * (1 + ratio)
    rows = round((math.sqrt(b * b + 4 * ratio * target) - b) / (2 * ratio))
    rows = min(h, max(1, rows), (target - extra) // (1 + extra))
    cols = min(w, (target - extra * rows) // (rows + extra))
    if j["split"] < 1:
        xyz, uv, faces, shape = _split_grid(depth, rows, cols, j, half)
    else:
        u, v = np.meshgrid(np.linspace(0, 1, cols + 1), np.linspace(0, 1, rows + 1))
        samples = np.asarray(Image.fromarray(depth).resize((cols + 1, rows + 1), Image.Resampling.BILINEAR))
        d = j["far"] - samples * (j["far"] - j["near"])
        xyz, uv, faces = _grid(u, v, d, half)
        shape = u.shape
    if j["solid"]:
        # Follow the frustum out to a flat back, so sides stay edge-on at the source view.
        ids = np.arange(len(xyz)).reshape(shape)
        ring = np.concatenate((ids[:-1, 0], ids[-1, :-1], ids[:0:-1, -1], ids[0, :0:-1]))
        a, b = ring, np.roll(ring, -1)
        c = len(xyz) + np.arange(len(ring))
        e = np.roll(c, -1)
        back = 1.02 * j["far"]
        rim = xyz[ring] * (-back / xyz[ring, 2:3])
        xyz = np.vstack((xyz, rim, [0, 0, -back]))
        uv = np.vstack((uv, uv[ring], [0.5, 0.5]))
        sides = np.column_stack((b, a, c, b, c, e, e, c, np.full_like(c, len(xyz) - 1)))
        faces = np.vstack((faces, sides.reshape(-1, 3)))
    elif backstop:
        rear, coords, tris = _grid(*np.meshgrid([0, 1], [0, 1]), j["far"] * 1.01, half)
        faces = np.vstack((faces, tris + len(xyz)))
        xyz, uv = np.vstack((xyz, rear)), np.vstack((uv, coords))
    return xyz, uv, faces


def _project(proxy, half, size):
    import numpy as np

    if proxy["type"] == "card":
        left, top, right, bottom = proxy.get("rect", [0, 0, 1, 1])
        return _grid(*np.meshgrid([left, right], [top, bottom]), proxy["distance"], half)

    # UVs are ordinary glTF varyings, not homogeneous projector coordinates.
    # Subdivide in log distance to bound perspective interpolation error.
    ground = proxy["type"] == "ground"
    offset = proxy["y"] / half[1] if ground else proxy["x"] / half[0]
    near, far = max(proxy["near"], abs(offset)), proxy["far"]
    if near >= far:
        raise ValueError(f"{proxy['type']} lies outside the source camera")
    n = min(128, math.ceil(math.sqrt(max(size))))
    across = np.linspace(0, 1, n + 1)
    d = np.geomspace(near, far, min(256, math.ceil(n * math.log(far / near))) + 1)
    if ground:
        d = d[::-1, None]
        u, v = np.meshgrid(across, (1 - offset / d) / 2)
    else:
        if offset > 0:
            d = d[::-1]
        u, v = np.meshgrid((1 + offset / d) / 2, across)
    return _grid(u, v, d, half)


def _surfaces(j, dest, image, depth):
    from spatial import Surface

    folder = dest / "layers"
    folder.mkdir()
    path = folder / "00.png"
    image.save(path)
    aspect = image.width / image.height
    yfov = math.radians(j["fov"])
    half = math.tan(yfov / 2)
    span = (half * aspect, half)
    if j["mode"] == "relief":
        parts = [Surface("Relief", path, _relief(j, depth, span))]
    else:
        parts = [
            Surface(f"{i + 1:02} {p['type']}", path, _project(p, span, image.size))
            for i, p in enumerate(j["proxies"])
        ]
    ranges = [[float(-s.geometry[0][:, 2].max()), float(-s.geometry[0][:, 2].min())] for s in parts]
    near, far = min(a for a, b in ranges), max(b for a, b in ranges)
    scene = {
        "camera_translation": [0, 0, 0],
        "source_pixels": list(image.size),
        "camera": dict(yfov=yfov, aspectRatio=aspect, znear=near * 0.1, zfar=far * 2),
        "layers": [
            {"name": p.name, "file": "layers/00.png", "distances": d, "triangles": len(p.geometry[2])}
            for p, d in zip(parts, ranges)
        ],
    }
    if j["mode"] == "projection":
        scene["proxies"] = j["proxies"]
    else:
        scene.update(max_triangles=j["max_triangles"], split=j["split"], solid=j["solid"])
    return parts, scene, near


def _preview(dest, spec):
    from PIL import Image
    from spatial import run_blender

    run_blender(dest, "diorama_scene.py")
    frames = []
    for i in range(spec["frames"]):
        with Image.open(dest / "frames" / f"{i:04d}.png") as im:
            if im.mode != "RGBA" or not im.getbbox():
                raise ValueError(f"Empty Blender frame {i}, inspect camera and proxies")
            frames.append(im.copy())
    frames[0].save(
        dest / "preview.webp",
        save_all=True,
        append_images=frames[1:],
        duration=round(1000 / spec["fps"]),
        loop=0,
        lossless=True,
    )


def diorama(job, dest, resolve, render):
    from PIL import Image
    import capacity
    from spatial import write_scene

    j = {**DEFAULTS, **job}
    source = resolve(j["input"])
    with Image.open(source) as im:
        image = depth_map.eight_bit(im).convert("RGBA")
    if not image.getbbox():
        raise ValueError("Empty backdrop")
    depth = None
    if j["mode"] != "projection" and "masks" not in j:
        depth = _depth(j, dest, resolve, render, image.size)
    if "masks" in j:
        parts, scene = _masked_cards(j, dest, image, resolve)
        near = j["near"]
    elif j["mode"] == "layers":
        resolve_fill(j)
        parts, scene = _layers(j, dest, source, image, depth, render)
        near = j["near"]
    else:
        parts, scene, near = _surfaces(j, dest, image, depth)
    scene.update(mode=j["mode"], lit=j["lit"], fov_degrees=j["fov"])
    if depth is not None:
        scene["depth_map"] = dict(
            file="depth.png",
            white="near",
            source="supplied" if "depth" in j else "depth",
            range=[float(depth.min()), float(depth.max())],
        )
    if j["preview"]:
        # Crop only the review camera, reserving equal margins for a lateral dolly. One pixel more on each side, or the
        # last column looks past the edge of the nearest card.
        width = 2 * near * math.tan(scene["camera"]["yfov"] / 2) * scene["camera"]["aspectRatio"]
        scene["preview"] = dict(
            frames=j["frames"],
            fps=j["fps"],
            travel_x=width * j["dolly"],
            crop=max(1 - abs(j["dolly"]) - 2 / image.width, (1 - abs(j["dolly"])) / 2),
            threads=capacity.threads(12),
        )
    out = write_scene(dest, parts, scene, lit=j["lit"])
    if j["preview"]:
        _preview(dest, scene["preview"])
    return out
