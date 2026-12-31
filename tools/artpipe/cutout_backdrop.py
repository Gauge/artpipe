"""Transfer an aligned flat-background draft's silhouette to the original paint."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, PngImagePlugin


COLOURS = {
    "magenta": (255, 0, 255), "cyan": (0, 255, 255), "lime green": (0, 255, 0),
    "ultramarine blue": (0, 0, 255), "red": (255, 0, 0), "yellow": (255, 255, 0),
}


def read(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


SOURCE_TAG = "artpipe.backdrop.source"


def read_rgba(path):
    with Image.open(path) as image:
        rgba = np.array(ImageOps.exif_transpose(image).convert("RGBA"))
    rgba[rgba[..., 3] == 0, :3] = 0
    return rgba


def source_tag(source):
    h, w = source.shape[:2]
    digest = hashlib.sha256(source.tobytes()).hexdigest()
    return f"{w}x{h}:{digest}"


def check_draft(path, tag):
    with Image.open(path) as im:
        known = im.info.get(SOURCE_TAG)
    if known is not None and known != tag:
        raise ValueError("The saved backdrop draft was made from a different source picture.")
    return known is not None


def write_draft(path, draft, tag):
    info = PngImagePlugin.PngInfo()
    info.add_text(SOURCE_TAG, tag)
    Image.fromarray(draft).save(path, pnginfo=info)


def colour_for(source, exclude=()):
    """Choose the largest minimum distance in Lab to the source's occupied RGB bins."""
    visible = source[..., :3] if source.shape[2] == 3 else source[source[..., 3] > 0, :3]
    if visible.size == 0:
        visible = np.zeros((1, 3), dtype=np.uint8)
    pixels = np.unique((visible >> 3).reshape(-1, 3).view("V3")).view("uint8").reshape(-1, 3)
    candidates = [name for name in COLOURS if name not in exclude]
    rgb = np.array([COLOURS[name] for name in candidates], np.float32)
    lab = cv2.cvtColor(rgb[None, ...] / 255, cv2.COLOR_RGB2LAB)[0]
    occupied = cv2.cvtColor((pixels.astype(np.float32) * 8 + 3.5)[None, ...] / 255, cv2.COLOR_RGB2LAB)[0]
    return candidates[int(np.argmax(np.min(np.linalg.norm(lab[:, None] - occupied, axis=2), axis=1)))]


def draft_step(source, subject, omit, colour, seed):
    hex_rgb = "#%02x%02x%02x" % COLOURS[colour]
    prompt = (f"Keep only {subject} exactly as in the original, in the same position and shape. "
              f"Replace everything around and behind it, including through openings, with flat solid "
              f"{colour} ({hex_rgb}), with no shadows on the backdrop.")
    if omit:
        prompt += f" Remove {omit}."
    return {"kind": "edit", "engine": "klein", "input": str(source), "steps": 4,
            "seed": seed, "sampler": "euler", "scheduler": "flux2", "prompt": prompt}


def key(draft, colour=None):
    """Prefer the flat engine; use a known key to handle enclosed coloured areas and backdrop shadows."""
    if colour is None:
        from cutout import cpu_raw_alpha

        return cpu_raw_alpha(draft, engine="flat")[0]
    rgb = draft.astype(np.float32)
    target = np.array(COLOURS[colour], np.float32)
    near = np.linalg.norm(rgb - target, axis=2) <= 100
    if not near.any():
        return key(draft)
    backing = np.median(rgb[near], axis=0)
    # A shadow on a flat saturated field largely changes luminance, not hue.
    projected = np.clip((rgb @ backing) / (backing @ backing), 0.45, 1.3)
    distance = np.linalg.norm(rgb - projected[..., None] * backing, axis=2)
    spread = np.percentile(distance[near], 50)
    lo = max(12, 3 * spread)
    return np.clip((distance - lo) / max(20, lo), 0, 1).astype(np.float32)


def fitted_canvas(array, size):
    """Resize uniformly and letterbox legacy drafts whose aspect differs."""
    w, h = size
    iw, ih = array.shape[1::-1]
    ratio = min(w / iw, h / ih)
    rw, rh = max(1, round(iw * ratio)), max(1, round(ih * ratio))
    scaled = cv2.resize(array, (rw, rh), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(scaled, 0, h - rh, 0, w - rw, cv2.BORDER_CONSTANT)


def review_places(source, draft, alpha, note, first=None):
    """Propose changes from aligned evidence without changing the selected matte."""
    from scipy import ndimage as ndi
    from cutout_opinion import COVERED, REPAINTED

    size = source.shape[1::-1]
    observed = fitted_canvas(draft, size) if draft.shape[:2] != source.shape[:2] else draft
    if matrix := note.get("matrix"):
        observed = cv2.warpAffine(observed, np.asarray(matrix), size,
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    src, drawn = (cv2.cvtColor(x.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for x in (source, observed))
    def local(values):
        return cv2.boxFilter(values, cv2.CV_32F, (15, 15))

    # Local luminance structure gives tone anchors even when Klein has shifted the palette.
    light_src, light_draft = (cv2.GaussianBlur(p[..., 0], (0, 0), 1) for p in (src, drawn))
    mean_src, mean_draft = local(light_src), local(light_draft)
    var_src = np.maximum(local(light_src ** 2) - mean_src ** 2, 0)
    var_draft = np.maximum(local(light_draft ** 2) - mean_draft ** 2, 0)
    cov = local(light_src * light_draft) - mean_src * mean_draft
    structure = (cov > .7 * np.sqrt(var_src * var_draft)) & (np.minimum(var_src, var_draft) > 2)
    solid = alpha >= .9
    diff = drawn - src
    candidates = diff[solid]
    if len(candidates):
        anchor = structure & solid
        if anchor.sum() >= len(candidates) / 20:
            x, y = src[anchor][::4], drawn[anchor][::4]
            centre_x, centre_y = np.median(x, axis=0), np.median(y, axis=0)
            spread_x = np.quantile(np.abs(x - centre_x), .75, axis=0)
            spread_y = np.quantile(np.abs(y - centre_y), .75, axis=0)
            gain = np.clip(np.divide(spread_y, spread_x, out=np.ones(3), where=spread_x > 2), .65, 1.5)
            offset = centre_y - gain * centre_x
        else:
            raw_distance = np.linalg.norm(candidates, axis=1)
            close = candidates[raw_distance <= np.quantile(raw_distance, .25)]
            gain, offset = 1, np.median(close, axis=0)
        corrected = np.linalg.norm(drawn - (gain * src + offset), axis=2)
        scatter = corrected[anchor] if anchor.any() else corrected[solid]
        typical = np.quantile(scatter, .25)
        noise = max(10, 2.5 * typical + 4)
    else:
        corrected, noise = np.linalg.norm(diff, axis=2), 10
    raw_error = np.linalg.norm(diff, axis=2)
    residual = np.minimum(raw_error, corrected)
    # Match local tone only where unchanged structure supplies actual paint samples.
    anchors = (structure & solid).astype(np.float32)
    support = cv2.boxFilter(anchors, cv2.CV_32F, (41, 41), normalize=False)
    shift = cv2.boxFilter(diff * anchors[..., None], cv2.CV_32F, (41, 41), normalize=False)
    shift /= np.maximum(support[..., None], 1)
    local_error = np.linalg.norm(diff - shift, axis=2)
    residual = np.where(support >= 16, np.minimum(residual, local_error), residual)
    contrast = np.linalg.norm(cv2.Laplacian(src, cv2.CV_32F), axis=2)
    departure = (residual > noise + contrast) & ~structure
    # Region width follows subject scale and the residual registration error, not image resolution.
    width = max(1., np.sqrt(solid.sum()) / 140, 2 * note.get("residual_p90_px", 0))
    changed = coherent_places(departure & solid, width, COVERED,
                              "covered in the source or changed by the draft")
    changed = join_similar(changed, src)
    if first is not None:
        # A repaint can retain folds and brushwork even as the new colour weakens the key.
        chroma_error = np.linalg.norm(diff[..., 1:], axis=2)
        repainted = (alpha < .9) & (first >= 224) & (chroma_error > noise)
        restored = coherent_places(repainted, width, REPAINTED,
                                   "in the subject by the first cutout, repainted by the draft")
        changed += join_similar(restored, src)
    elif solid.any():
        near = ndi.distance_transform_edt(~solid) <= 4 * width
        agrees = (alpha < .5) & near & (residual < noise)
        note["subject_matches_backdrop"] = bool((ndi.distance_transform_edt(agrees) > width).any())
    return sorted(changed, key=lambda place: place["pixels"], reverse=True)[:3]


def join_similar(offers, source):
    """Offer nearby disjoint patches of the same source material as one answer."""
    combined = []
    for offer in sorted(offers, key=lambda row: row["pixels"], reverse=True):
        x0, y0, x1, y1 = offer["box"]
        tone = np.median(source[offer["mask"], 1:], axis=0)
        for existing, anchor in combined:
            a, b, c, d = existing["box"]
            overlap = min(y1, d) - max(y0, b)
            gap = max(x0 - c, a - x1)
            if overlap >= min(y1 - y0, d - b) / 2 and gap <= max(x1 - x0, c - a) and np.linalg.norm(tone - anchor) < 12:
                existing["mask"] |= offer["mask"]
                existing.update(box=[min(x0, a), min(y0, b), max(x1, c), max(y1, d)],
                                pixels=existing["pixels"] + offer["pixels"])
                break
        else:
            combined.append((offer, tone))
    return [offer for offer, _ in combined]


def coherent_places(mask, width, kind, reason):
    from scipy import ndimage as ndi

    # Group neighbouring evidence, but reject strips without a body before growing a place.
    core = ndi.distance_transform_edt(mask) > width
    if not core.any():
        return []
    linked = ndi.distance_transform_edt(~core) <= 4 * width
    labels, _ = ndi.label(linked, np.ones((3, 3)))
    offers = []
    reach = ndi.distance_transform_edt(~core) <= 2 * width
    for i, rect in enumerate(ndi.find_objects(labels), 1):
        part = labels[rect] == i
        if (part & core[rect]).sum() < width ** 2:
            continue
        found = part & reach[rect]
        label = np.zeros_like(mask)
        label[rect] = found
        ys, xs = np.nonzero(label)
        offers.append({"kind": kind, "reason": reason, "mask": label, "pixels": len(xs),
                       "box": [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]})
    return offers


def review_offers(primary, places, *, hard):
    from cutout_opinion import detached, with_detached

    pieces = detached(primary)
    offers = with_detached(primary, places, pieces=pieces)
    return offers if hard else offers[:max(3, len(pieces))]


def align(source, draft, alpha):
    """Estimate the source-to-draft transform from matched subject detail."""
    size = source.shape[1], source.shape[0]
    native = draft.shape[1], draft.shape[0]
    if native != size:
        draft = fitted_canvas(draft, size)
        alpha = fitted_canvas(alpha, size)
    sift = cv2.SIFT_create(2500)
    a, da = sift.detectAndCompute(cv2.cvtColor(source, cv2.COLOR_RGB2GRAY), None)
    b, db = sift.detectAndCompute(cv2.cvtColor(draft, cv2.COLOR_RGB2GRAY), (alpha > .9).astype(np.uint8) * 255)
    note = {"draft_size": list(native), "source_size": list(size), "alignment": "unverified"}
    if da is None or db is None or min(len(a), len(b)) < 4:
        return alpha, note
    matches = [m for pair in cv2.BFMatcher().knnMatch(db, da, k=2) if len(pair) == 2
               for m, n in [pair] if m.distance < .72 * n.distance]
    if len(matches) < 8:
        return alpha, note
    pts = np.array([a[m.trainIdx].pt for m in matches])
    target = np.array([b[m.queryIdx].pt for m in matches])
    affine, inliers = cv2.estimateAffinePartial2D(pts, target, method=cv2.RANSAC, ransacReprojThreshold=3)
    if affine is None or inliers.sum() < 8:
        return alpha, note
    good = inliers.ravel().astype(bool)
    points = pts[good]
    delta = points @ affine[:, :2].T + affine[:, 2] - points
    residual = np.linalg.norm(points + delta - target[good], axis=1)
    note.update(alignment="measured", inliers=int(good.sum()), shift_px=float(np.linalg.norm(delta.mean(axis=0))),
                residual_p90_px=float(np.percentile(residual, 90)), matrix=affine.tolist())
    return cv2.warpAffine(alpha, affine, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), note


def finish(source, alpha, hard, note, style=None, *, despill=True, source_alpha=None):
    from cutout import finish_alpha, hard_mask

    if hard:
        alpha = hard_mask(source, alpha, style=style, report=note)
    alpha_u8 = np.rint(alpha * 255).astype(np.uint8)
    if source_alpha is not None:
        ceiling = (source_alpha >= 128).astype(np.uint8) * 255 if hard else source_alpha
        alpha_u8 = np.minimum(alpha_u8, ceiling)
    colour_source = np.dstack((source, source_alpha)) if source_alpha is not None and isinstance(despill, str) else source
    out = finish_alpha(colour_source, alpha_u8, despill=despill, style=style)
    if despill == "strands":
        soft = (alpha_u8 > 0) & (alpha_u8 < 255)
        note["despill_changed_pixels"] = int((soft & np.any(out[..., :3] != source, axis=2)).sum())
    return out


def source_mattes(items, work, device="auto"):
    """Refit within each draft's requested source-pixel band in one model load."""
    from layer_matte import make_trimap, vitmatte

    work = Path(work)
    jobs = []
    for i, (source, alpha, *radius) in enumerate(items):
        tri = make_trimap(alpha >= .5, radius[0] if radius else 2)
        if not (np.any(tri == 255) and np.any(tri == 0)):
            continue
        input_path, trimap, result = (work / f"{i}-{name}.png" for name in ("source", "trimap", "matte"))
        Image.fromarray(source).save(input_path)
        Image.fromarray(tri).save(trimap)
        jobs.append({"input": str(input_path), "trimap": str(trimap), "out_mask": str(result)})
    if jobs:
        vitmatte(jobs, device=device)
    results = []
    for i, item in enumerate(items):
        path = work / f"{i}-matte.png"
        if path.is_file():
            with Image.open(path) as mask:
                results.append(np.asarray(mask, dtype=np.float32) / 255)
        else:
            results.append(item[1])
    return results


def klein_canvas(source, colour):
    """Fit the pixel budget uniformly, then pad on the right and bottom to Klein's grid."""
    h, w = source.shape[:2]
    scale = min(1.0, (1_210_000 / (w * h)) ** .5)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = source[..., :3]
    if source.shape[2] == 4:
        a = source[..., 3:] / 255
        rgb = np.rint(rgb * a + np.asarray(COLOURS[colour]) * (1 - a)).astype(np.uint8)
    small = Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)
    padded = Image.new("RGB", tuple(max(64, (v + 15) // 16 * 16) for v in size), COLOURS[colour])
    padded.paste(small)
    return padded, size


def drafts(step, source, resolve, work):
    """Return successful numbered drafts and record misses separately."""
    colour = step.get("backdrop_colour")
    tag = source_tag(source)
    if saved := step.get("backdrop_drafts"):
        rows = []
        for i, value in enumerate(saved, 1):
            path = resolve(value)
            checked = check_draft(path, tag)
            rows.append((i, read(path), None, checked))
        return rows, colour, []
    from layer_fill_shared import _default_runner

    if colour is None:
        colour = colour_for(source)
    prepared, content_size = klein_canvas(source, colour)
    input_file = work / "klein-input.png"
    prepared.save(input_file)
    seed = step.get("seed", 42)
    seeds = (seed, (seed + 1) % (2**64))
    jobs = [{"id": f"draft-{i}", **draft_step(input_file, step["subject"], step.get("omit"), colour, n),
             "width": prepared.width, "height": prepared.height}
            for i, n in enumerate(seeds, 1)]
    reports, folders = _default_runner(jobs, seed)
    results, failures = [], []
    for i, job in enumerate(jobs, 1):
        sid = job["id"]
        file = folders[sid] / "pass-01.png" if sid in folders else None
        if reports.get(sid, {}).get("state") != "ok" or file is None or not file.is_file():
            failures.append({"draft": i, "seed": job["seed"], "reason": reports.get(sid, {}).get("error") or "did not finish"})
            continue
        png = read(file)
        w, h = content_size
        results.append((i, png[:h, :w], job["seed"], True))
    if not results:
        raise RuntimeError("Neither backdrop draft finished: " + "; ".join(item["reason"] for item in failures))
    return results, colour, failures


def review_sheet(source, previews, dest, failures=()):
    from PIL import ImageDraw

    width, height = 340, 292
    sheet = Image.new("RGB", (3 * width, (1 + len(previews)) * height + 22 * len(failures)), "#262626")
    draw = ImageDraw.Draw(sheet)

    def panel(image, label, col, row):
        thumb = image.copy()
        thumb.thumbnail((width - 8, height - 27))
        sheet.paste(thumb, (col * width + 4, row * height + 23))
        draw.text((col * width + 5, row * height + 4), label, fill="white")

    panel(Image.fromarray(source), "Original source", 0, 0)
    for row, (i, draft, rgba, record) in enumerate(previews, 1):
        image = Image.fromarray(rgba)
        seed = record["seed"]
        label = f"Draft {i}" + (f" · seed {seed}" if seed is not None else "")
        if record["alignment"] != "measured":
            label += " · alignment unverified"
        panel(Image.fromarray(draft), label, 0, row)
        for col, (colour, label) in enumerate((("#ff00ff", "magenta"), ("#242424", "dark")), 1):
            composite = Image.new("RGBA", image.size, colour)
            composite.alpha_composite(image)
            panel(composite.convert("RGB"), f"Cutout {i} · {label}", col, row)
    for row, failure in enumerate(failures):
        draw.text((5, (len(previews) + 1) * height + 22 * row),
                  f"Draft {failure['draft']} (seed {failure['seed']}) failed: {failure['reason']}", fill="white")
    sheet.save(dest)
