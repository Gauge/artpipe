"""Measure in the source frame first, then register the alpha silhouette."""

import cv2
import numpy as np
from PIL import Image

SIZE = (832, 1216)


def disc(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def silhouette(image, alpha=None):
    """The figure as it was cut, the unrest of its ground and the light of that ground."""
    rgba = np.asarray(image.convert("RGBA")).copy()
    if (rgba[:, :, 3] < 128).any():
        return Image.fromarray(rgba), 0.0, 200.0
    if alpha is None:
        raise ValueError("The drawing has no cut-out")
    rgb = rgba[:, :, :3]
    rim = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    ground = np.median(rim, axis=0)
    alpha = np.asarray(alpha.convert("RGBA").getchannel("A")).copy()
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("The cut-out has another size than the drawing")
    _, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype("uint8"))
    if len(stats) < 2:
        raise ValueError("No foreground found")
    # Specks beside the figure would shift its bounds.
    specks = 1 + np.flatnonzero(stats[1:, 4] < 0.002 * stats[1:, 4].max())
    alpha[np.isin(labels, specks)] = 0
    return (
        Image.fromarray(np.dstack([rgb, alpha])),
        float(np.percentile(abs(rim - ground), 90)),
        float(ground.mean()),
    )


def fringe(cut, tone=6):
    """Share of the outline where ground hangs on inside it, scaled from REF_SIDE=1024, and where most of it is.

    The hair on the head is left out."""
    from checks import scale

    rgba = np.asarray(cut)
    rgb, mask = rgba[:, :, :3].astype("float32"), rgba[:, :, 3] > 127
    rows = np.flatnonzero(mask.any(1))
    if not len(rows):
        return 0.0, (0, 0)
    fig_h = max(1, int(rows[-1] - rows[0] + 1))
    solid = mask.astype("uint8")
    out = (cv2.dilate(solid, disc(scale.odd_px(7, fig_h, floor=3))) == 0).astype("float32")
    s9 = scale.sigma(9.0, fig_h, floor=2.0)
    weight = cv2.GaussianBlur(out, (0, 0), s9)
    field = cv2.GaussianBlur(rgb * out[..., None], (0, 0), s9)
    field /= np.maximum(weight, 1e-4)[..., None]
    off = abs(cv2.GaussianBlur(rgb, (0, 0), scale.sigma(0.6, fig_h, floor=0.2)) - field).max(2)
    # Pale cloth on pale ground differs little from it, so the figure close by sets the measure.
    d13 = scale.odd_px(13, fig_h, floor=3)
    near = cv2.dilate(np.where(mask, off, 0).astype("float32"), disc(d13))
    like = mask & (weight > 1e-3) & (off < np.minimum(tone, 0.4 * near))
    # A broad patch in the tone of the ground is the figure's own colour.
    broad = cv2.morphologyEx(like.astype("uint8"), cv2.MORPH_OPEN, disc(d13))
    like &= cv2.dilate(broad, disc(scale.odd_px(3, fig_h, floor=3))) == 0
    depth = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    deep_d = 1.5 * scale.factor(fig_h)
    edge = mask & (depth < max(1.5, deep_d))
    _, labels = cv2.connectedComponents(like.astype("uint8"))
    deep = like & (depth > deep_d) & np.isin(labels, np.unique(labels[edge & like]))
    bad = edge & like & (cv2.dilate(deep.astype("uint8"), np.ones((3, 3), np.uint8)) > 0)
    bad[: rows[0] + (rows[-1] - rows[0]) // 6] = False
    b61 = scale.odd_px(61, fig_h, floor=15)
    y, x = np.unravel_index(cv2.blur(bad.astype("float32"), (b61, b61)).argmax(), bad.shape)
    return float(bad.sum() / max(1, edge.sum())), (int(x), int(y))


def bounds(cut):
    box = cut.getchannel("A").point(lambda n: 255 if n > 127 else 0).getbbox()
    if not box:
        raise ValueError("Empty cut-out")
    return box


def register(image, angle, front=None, alpha=None):
    cut, noise, ground = silhouette(image, alpha)
    x, y, r, b = bounds(cut)
    h = b - y
    checks = {}

    def test(name, value, limit):
        checks[name] = dict(value=round(float(value), 4), limit=limit)

    from checks import scale as _scale
    margin = _scale.px(10, (image.height, image.width), floor=2)
    test(
        "missing margin px",
        max(0, margin - min(x, y, image.width - r, image.height - b)),
        0,
    )
    test("uneven background", noise, 36)
    if noise or ground != 200.0:
        # Another drawing seldom cures it. The best try stays, and a person looks at the place.
        share, (across, down) = fringe(cut)
        test("ground left on the rim fraction", share, 0.01)
        checks["ground left on the rim fraction"].update(
            review=True,
            place=f"{(down - y) / h:.0%} below the crown, {(across - x) / (r - x):.0%} from the left edge of the figure",
        )
    test("short crop fraction", 1 - h / image.height, 0.32)
    scale = min(1100 / h, 780 / (r - x))
    fg = cut.crop((x, y, r, b)).resize(
        (round((r - x) * scale), round(h * scale)), Image.Resampling.LANCZOS
    )
    placed = Image.new("RGBA", SIZE)
    placed.paste(fg, ((832 - fg.width) // 2, 1158 - fg.height))
    mask = np.asarray(fg.getchannel("A")) > 127
    light = float(np.median(np.asarray(fg)[:, :, :3][mask].mean(1)))
    feet = mask[int(0.93 * fg.height) :]
    cols = np.where(feet.any(0))[0]
    if not len(cols):
        raise ValueError("Cannot locate the soles")
    if angle in (90, 270):
        # A second heel often hides behind the toe. Measure shin span as well as looking for daylight between shoes.
        shins = mask[int(0.73 * fg.height) : int(0.88 * fg.height)]
        widths = [np.ptp(row.nonzero()[0]) for row in shins if row.any()]
        if widths:
            test("profile shin span fraction", np.median(widths) / fg.height, 0.135)
        if front:
            test("profile arm spread", fg.width / front["width"], 0.86)
        test(
            "profile foot gap fraction", np.diff(cols).max(initial=0) / fg.height, 0.015
        )
        test("profile foot span fraction", np.ptp(cols) / fg.height, 0.215)
    if angle in (0, 180):
        soles = [np.where(half.any(1))[0] for half in np.array_split(feet, 2, axis=1)]
        test(
            "uneven soles fraction",
            abs(soles[0][-1] - soles[1][-1]) / fg.height
            if all(len(a) for a in soles)
            else 1,
            0.015,
        )
        test("arms too close", 1 - fg.width / fg.height, 0.67)
        test("feet together", int(np.diff(cols).max(initial=0) < 4), 0)
    if front:
        test("light difference", abs(light - front["light"]), 46)
        test("ground difference", abs(ground - front["ground"]), 45)
        test("scale difference", abs(h / image.height - front["scale"]), 0.15)
        if angle == 180:
            test("arm span difference", abs(fg.width / front["width"] - 1), 0.18)
    view = Image.new("RGB", SIZE, (192, 192, 192))
    view.paste(placed, mask=placed.getchannel("A"))
    return (
        placed,
        view,
        dict(light=light, ground=ground, scale=h / image.height, width=fg.width),
        checks,
    )


def accents(cut, angle, front=None):
    """Independent evidence for asymmetric patches, away from hair and hands.

    Count a hue only where a contiguous patch dominates one half of the front.
    Ignore low saturation and dark pixels, whose hue is unstable.
    """
    rgb = np.asarray(cut)[:, :, :3]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    _, top, _, sole = bounds(cut)
    h = sole - top
    found = []
    checks = {}
    for name, start, end in [("sleeve", 0.20, 0.35), ("hip", 0.38, 0.54)]:
        region = hsv[top + round(start * h) : top + round(end * h)]
        hue, sat, light = cv2.split(region)
        valid = (sat > 92) & (light > 78)
        split = region.shape[1] // 2

        def counts(center):
            gap = abs(hue.astype(int) - center)
            m = valid & (np.minimum(gap, 180 - gap) < 10)
            return int(m[:, :split].sum()), int(m[:, split:].sum())

        if front is None:
            best = None
            for center in range(0, 180, 5):
                left, right = counts(center)
                area = max(left, right)
                if (
                    area >= 0.00085 * h * h
                    and min(left, right) < 0.04 * area
                    and (best is None or area > best["area"])
                ):
                    best = dict(name=name, hue=center, right=right > left, area=area)
            if best:
                found.append(best)
        else:
            for patch in front:
                if patch["name"] != name:
                    continue
                left, right = counts(patch["hue"])
                area = patch["area"]
                if angle in (90, 270):
                    visible = patch["right"] == (angle == 90)
                    if visible:
                        checks[name + " colour missing on near side"] = dict(
                            value=int(left + right < area * 0.2), limit=0, review=True
                        )
                    else:
                        checks[name + " colour on wrong side"] = dict(
                            value=round((left + right) / area, 3), limit=0.4
                        )
                elif angle:
                    # Projected screen side flips across the profiles, even when a
                    # sliver of the far arm remains visible in a three-quarter view.
                    expect_right = patch["right"] == (angle in (45, 315))
                    wrong = left if expect_right else right
                    if left + right > area * 0.25:
                        checks[name + " colour on reversed side"] = dict(
                            value=round(wrong / (left + right), 3), limit=0.75
                        )
                        checks[name + " colour on both sides"] = dict(
                            value=round(min(left, right) / area, 3), limit=0.22
                        )
                    else:
                        checks[name + " colour hidden or missing"] = dict(
                            value=1, limit=0, review=True
                        )
    return found, checks
