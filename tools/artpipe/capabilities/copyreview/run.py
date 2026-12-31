"""CPU screening with one result per candidate/reference pair."""
import json
import cv2
import numpy as np
from PIL import Image, ImageOps

from .plan import MARKS


def read(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", image.size, "gray"), image).convert("L")
    return np.asarray(gray)


def phash(image):
    small = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    ac = cv2.dct(small.astype(np.float32))[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(ac > np.median(ac)), "big") >> 1


def windows(image):
    """The whole picture, then parts of it down to 70 percent, close enough together that any crop lies near one."""
    h, w = image.shape
    yield image
    for part in (.95, .9, .85, .8, .75, .7):
        high, wide = round(h * part), round(w * part)
        stops = np.linspace(0, 1, max(2, round((1 - part) / .05) + 1))
        for fy in stops:
            for fx in stops:
                y, x = round((h - high) * fy), round((w - wide) * fx)
                yield image[y:y + high, x:x + wide]


def prints(image):
    """Hashes of the picture and its parts, as drawn and mirrored. The first of each row is the whole picture."""
    scale = 256 / max(image.shape)
    if scale < 1:
        size = [max(1, round(n * scale)) for n in image.shape[::-1]]
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return [[phash(np.ascontiguousarray(part)) for part in windows(side)] for side in (image, image[:, ::-1])]


def nearest(take, work):
    """Fewest different bits, and how the two then lie: a crop or a copy with a border still matches in part."""
    best = None
    whole = take[0][0]
    for i, side in enumerate(work):
        name = "mirrored" if i else ""
        found = [((whole ^ side[0]).bit_count(), name or "whole"),
                 (min((whole ^ part).bit_count() for part in side), f"{name} crop".strip()),
                 (min((part ^ side[0]).bit_count() for part in take[0]), f"{name} part of the take".strip())]
        for row in found:
            if best is None or row[0] < best[0]:
                best = row
    return best


def edges(image):
    dx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    return cv2.convertScaleAbs(cv2.magnitude(dx, dy), alpha=0.25)


def best_match(candidate, template, scales):
    best = None
    # FFT rounding can produce perfect correlations on empty windows. Count
    # nonzero edges exactly so such windows cannot win against real matches.
    counts = cv2.integral((candidate != 0).astype(np.uint8))
    for scale in scales:
        w, h = (round(d * scale) for d in template.shape[::-1])
        if min(w, h) < 3 or w > candidate.shape[1] or h > candidate.shape[0]:
            continue
        patch = edges(cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA))
        if np.ptp(patch) == 0:
            continue
        scores = cv2.matchTemplate(candidate, patch, cv2.TM_CCOEFF_NORMED)
        occupied = counts[h:, w:] - counts[:-h, w:] - counts[h:, :-w] + counts[:-h, :-w]
        scores[occupied == 0] = -1
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if best is None or score > best["score"]:
            best = {"rect": [x, y, w, h], "score": score, "scale": scale}
    if best is None:
        raise ValueError("No usable template scale. Check size and contrast")
    return best


def run(step, dest, resolve, render):
    selected = {}
    if "shortlist" in step:
        from .search import shortlist
        selected = shortlist(step, step["works"], resolve)
    works = [(name, None) for name in step.get("works", [])]
    hashes = {}
    marks = [(role, name, read(resolve(name))) for role in MARKS for name in step.get(role, [])]
    rows = []
    for source in step["takes"]:
        pixels = read(resolve(source))
        digest = prints(pixels) if works or selected else [[phash(pixels)]]
        comparisons = []
        for name, cosine in selected.get(source, works):
            if name not in hashes:
                hashes[name] = prints(read(resolve(name)))
            distance, how = nearest(digest, hashes[name])
            comparisons.append({"collection": "works", "reference": name, "distance": distance, "match": how,
                                **({"cosine": cosine} if cosine is not None else {}),
                                "flag": distance <= step["max_distance"]})
        if marks:
            candidate = edges(pixels)
            for role, name, template in marks:
                try:
                    match = best_match(candidate, template, step["scales"])
                except ValueError as exc:
                    raise ValueError(f"{source} vs {name}: {exc}") from exc
                comparisons.append({"collection": role, "reference": name, **match,
                                    "flag": match["score"] >= step["min_match"]})
        rows.append({"input": source, "phash": f"{digest[0][0]:016x}", "comparisons": comparisons})
    flags = sum(c["flag"] for row in rows for c in row["comparisons"])
    path = dest / "copyreview.json"
    path.write_text(json.dumps({"flags": flags, "takes": rows}, indent=2) + "\n", encoding="utf-8")
    return path


def measure(step, path):
    return {"flags": json.loads(path.read_text(encoding="utf-8"))["flags"]}
