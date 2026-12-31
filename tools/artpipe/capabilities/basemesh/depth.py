"""How deep the body is inside its clothes. The drawing of the bare base from the side gives form and posture, the clothes give the depth."""
import numpy as np
from scipy import ndimage

ROOM, MOST, LEAST = .03, .045, .003  # metres between body and garment: wanted, most and least
SPARE = .004                        # the model follows the corrected drawing only this closely
FAR = .12                          # no side of the body goes further than this


def edges(mask, camera):
    """Depth (z) of the front and the back edge of a side drawing by row, nan where it is empty."""
    out = np.full((2, len(mask)), np.nan)
    rows = np.flatnonzero(mask.any(1))
    left, right = mask.argmax(1)[rows], mask.shape[1] - mask[:, ::-1].argmax(1)[rows]
    way = np.sin(camera.turn)  # over 0: the figure looks to the left edge
    z = -(np.stack([left, right]) - camera.column) * camera.distance / camera.focal * way
    out[:, rows] = z if way > 0 else z[::-1]
    return out


def garment(body, items, camera, heights):
    """The innermost garment around the body by height. One that is thinner than the drawn body says nothing, nor does hair or a band."""
    wide, best = body[0] - body[1], np.full_like(body, np.nan)
    rows = np.clip(camera.row_at(heights).round().astype(int), 0, camera.size[1] - 1)
    for item in items:
        own = edges(item, camera)[:, rows]
        whole = item.sum(1)[rows] * camera.distance / camera.focal > .85 * (own[0] - own[1])  # straps leave gaps
        whole = ndimage.binary_opening(whole, np.ones(max(3, round(.06 / (heights[1] - heights[0])))))  # a belt is a band
        deep = np.nan_to_num(own[0] - own[1])
        whole &= deep > .85 * ndimage.maximum_filter1d(deep, round(.12 / (heights[1] - heights[0])))  # not where a hem runs out to one side
        near = (own[0] > body[0] - .015) & (own[1] < body[1] + .015)
        near |= (own[0] - own[1] > 1.05 * wide) & (np.abs(own.sum(0) - body.sum(0)) < .14)  # deep enough, only drawn further back or ahead
        good = whole & near & (own[0] - own[1] > .7 * wide)
        best[0] = np.where(good, np.fmin(best[0], own[0]), best[0])
        best[1] = np.where(good, np.fmax(best[1], own[1]), best[1])
    return best


def filled(rows, value, ends, soft):
    """A calm line through what is known, running out to nothing at both ends."""
    known = np.isfinite(value)
    if known.sum() < 5:
        return np.zeros(len(rows))
    low, high = np.flatnonzero(known)[[0, -1]]
    line = np.interp(rows, rows[known], ndimage.median_filter(value[known], min(41, known.sum() // 2 * 2 - 1), mode="nearest"))
    line = ndimage.gaussian_filter1d(line, soft, mode="nearest")
    fade = np.interp(rows, [ends[0], max(ends[0] + 1, low + soft), max(ends[0] + 2, high - soft), ends[1]], [0, 1, 1, 0])
    return line * fade * fade * (3 - 2 * fade)


def rooms(masks, cameras, clothes, heights):
    """Front and back edge of the body by height and the room to the garment there, mean of both sides. nan: no close garment."""
    sides = [y for y in (90, 270) if y in masks and clothes.get(y)]
    body = np.array([[np.interp(cameras[y].row_at(heights), np.arange(len(v)), v)
                      for v in edges(masks[y], cameras[y])] for y in sides])
    # Both sides show one trunk. Where they differ, a hand hangs in front of it or behind it in one of them.
    hand = np.ptp(body, axis=0) > .015
    body = np.where(hand, np.stack([body[:, 0].min(0), body[:, 1].max(0)]), body.mean(0))
    cloth = np.array([garment(body, clothes[y], cameras[y], heights) for y in sides])
    known = np.isfinite(cloth).all(0)
    cloth = np.where(known, cloth.mean(0), np.nan)
    return body, np.stack([cloth[0] - body[0], body[1] - cloth[1]])


def left(masks, cameras, clothes, neck, crotch):
    """What the finished model leaves between chest or belly and close garments, and at the back: least and most, in metres. None: no such garment."""
    heights = np.arange(crotch + .02, neck, .004)
    _, room = rooms(masks, cameras, clothes, heights)
    known = np.isfinite(room)
    calm = [ndimage.median_filter(v[k], 5) for v, k in zip(room, known)]
    skirt = [heights[k] < low for k, low in zip(known, (crotch + .38 * (neck - crotch), 0))]
    return [(float(v.min()), float(v[~off].max())) if (~off).sum() > 5 else None for v, off in zip(calm, skirt)]


def corrected(drawings, masks, cameras, clothes, neck, crotch, knee):
    """Side drawings whose front and back lie as far inside the clothes as cloth is thick.

    clothes: angle -> the garments alone from that side. neck, crotch, knee: heights in metres. Returns drawings, masks and a table by height."""
    if not any(y in masks and clothes.get(y) for y in (90, 270)):
        return drawings, masks, []
    heights = np.arange(knee, neck, .004)
    body, room = rooms(masks, cameras, clothes, heights)
    waist, chest = (np.abs(heights - (crotch + share * (neck - crotch))).argmin() for share in (.38, .75))
    # Cloth hangs straight down from the chest, the belly under it lies a little further in.
    wish = np.interp(np.arange(len(heights)), [waist, chest], [MOST - .003, ROOM])
    want = np.where(room > MOST, np.maximum(wish, 2 * MOST - room), np.where(room < LEAST, LEAST, room))
    step = .004
    move = np.array([filled(np.arange(len(heights)), np.clip(r - w, -FAR, FAR), (0, len(heights) - 1), .035 / step) for r, w in zip(room, want)])
    # Below the waist a skirt stands off and says nothing. There the front runs out into the thighs.
    end = np.abs(heights - (crotch - .16)).argmin()
    share = np.clip((np.arange(waist) - end) / max(1, waist - end), 0, 1)
    move[0, :waist] = move[0, waist] * share ** 1.3
    # A short place where the body stands out of the cloth is lost in a calm line. It goes back in, and what is around it a little.
    out = np.nan_to_num(np.clip(LEAST + SPARE - (room - move), 0, FAR))
    out *= np.clip((heights - crotch + .08) / .06, 0, 1)  # trousers hold the belly too. The legs may be drawn in another step
    move -= ndimage.gaussian_filter1d(ndimage.maximum_filter1d(out, round(.05 / step), axis=1), .012 / step, axis=1)
    room[0, :waist] = np.nan
    table = [dict(height=round(float(heights[k]), 2), room_front_mm=[None if np.isnan(v) else round(float(v) * 1000) for v in (room[0, k], room[0, k] - move[0, k])],
                  room_back_mm=[None if np.isnan(v) else round(float(v) * 1000) for v in (room[1, k], room[1, k] - move[1, k])],
                  depth_mm=[round(float(d) * 1000) for d in (body[0, k] - body[1, k], body[0, k] - body[1, k] + move[:, k].sum())])
             for k in range(0, len(heights), round(.08 / step))]
    if np.abs(move).max() < .003:
        return drawings, masks, table
    drawings, masks = dict(drawings), dict(masks)
    for y in (90, 270):
        if y not in masks:
            continue
        camera = cameras[y]
        z = edges(masks[y], camera)
        height = camera.height_at(np.arange(len(masks[y])) + .5)
        front, back = (np.interp(height, heights, m, 0, 0) * s for m, s in zip(move, (1, -1)))
        # Every row is stretched between its two edges and only shifted beyond them.
        column = np.arange(masks[y].shape[1]) + .5
        way, scale = np.sin(camera.turn), camera.distance / camera.focal
        at = -(column - camera.column) * scale * way
        ahead, behind = np.nan_to_num(z[0] + front), np.nan_to_num(z[1] + back)
        share = np.clip((at[None] - behind[:, None]) / np.maximum(ahead - behind, 1e-6)[:, None], 0, 1)
        source = at[None] - (back[:, None] + share * (front - back)[:, None])
        columns = camera.column - source / scale / way - .5
        rows = np.broadcast_to(np.arange(len(height))[:, None], columns.shape)

        def drawn(layer):
            return ndimage.map_coordinates(layer.astype(float), [rows, columns], order=1, mode="nearest")
        drawings[y] = np.stack([drawn(drawings[y][..., i]) for i in range(3)], -1).round().astype(np.uint8)
        masks[y] = drawn(masks[y]) > .5
    return drawings, masks, table
