"""The colours of the drawings without their light, seen through the cameras charpaint uses."""
import numpy as np
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from capabilities.charbase import raster as plain
from capabilities.retexture.raster import fill, sample

from . import marks
from .common import BROWS, LIDS, LIPS, OVAL, inside
from .face import EYE, head_box, jaw_drawn, opening
from .gltf import Writer, png_bytes
from .view import unit

SIZE = 2048     # charpaint takes no larger texture
THROAT = (96, 34, 34)
EDGE = .05      # how sharp a drawn mark is, as a difference to what lies two pixels around
AWAY = .42, .3  # a surface turned away more than 65 degrees gives no colour, for the front 72
CAST = 12.              # a half of the face darker by so many L than the other lies in the shadow of one lamp and does not show the skin
LAMP = 5.               # so much less b* on one half of the face is a bluer lamp and no skin
BEHIND = .4           # most the neck is darker right behind the edge of the jaw
SHADE, LINE = 1., .9  # how much of the drawn shading of the face stays in its colour: broad, and fine lines such as folds
MARK = .12, .25  # what differs this much from the skin around it is drawn on it: in the front, in the other drawings


def seen(points, normals, tris, camera, box, size):
    """What a picture shows: which triangle, where in it, and the direction of the surface there."""
    k = size[0] / (box[2] - box[0])
    at, depth = camera(points)
    face, bary, _, _ = fill(((at - box[:2]) * k)[tris], size, depth[tris])
    hit = face >= 0
    corner, share = tris[face[hit]], bary[hit][..., None]
    return hit, (points[corner] * share).sum(1), unit((normals[corner] * share).sum(1)), face, bary


def even(log, own, tone, size):
    """The broad part of light and colour on the skin, against its tone. own: skin pixels. Marks count the less the more they differ.

    There is no border between skin and mark here, so none can show later."""
    k = max(1, round(size / 8))  # on a coarser grid, a wide filter is slow
    off, own = (log - tone)[k // 2::k, k // 2::k], own[k // 2::k, k // 2::k].astype(float)
    low = np.zeros_like(off)
    for width in (.8, .5, .35, .35):
        w = own * (np.exp(-(np.linalg.norm(off - low, axis=2) / width) ** 2) + 1e-3) + 1e-9
        low = ndimage.gaussian_filter(off * w[..., None], (size / k, size / k, 0)) / ndimage.gaussian_filter(w, size / k)[..., None]
    row, column = np.mgrid[:log.shape[0], :log.shape[1]]
    return sample(low, (column + .5) / k, (row + .5) / k)


def ink(picture, k):
    """The figure of a drawing without the dark line around it. The line is measured. k is pixels per pixel of the sheet."""
    figure = np.abs(picture.astype(float) - 235).max(2) > 9
    figure = ndimage.binary_opening(ndimage.binary_fill_holes(figure), iterations=max(1, round(.5 * k)))
    deep, grey = ndimage.distance_transform_edt(figure), picture.astype(float).mean(2)
    steps = np.arange(0, 7 * k, .5 * k)
    light = np.array([np.median(grey[(deep > a) & (deep <= a + .5 * k)]) for a in steps])
    usual = np.median(light[len(light) // 2:])
    dark = np.flatnonzero(light < .93 * usual)
    wide = steps[dark[-1]] + k if len(dark) and dark[-1] < len(steps) - 1 else 2.5 * k
    return deep > np.clip(wide, 1.5 * k, 5 * k)


class Drawing:
    """One drawing without its light, through the camera it was fitted with. box is the part of the sheet's picture it shows.
    sure: how certain each pixel lies on a drawn line."""

    def __init__(self, common, points, normals, balls, camera, picture, box, away, found=None, jaw=None, sure=None):
        self.away = away
        self.camera, self.box, self.k = camera, box, picture.shape[1] / (box[2] - box[0])
        solid = np.concatenate([points] + [centre + EYE.points * radius for centre, radius in balls])
        n, step = len(points), len(EYE.points)
        tris = np.concatenate([common.tris, EYE.tris + n, EYE.tris + n + step])
        turned = np.concatenate([normals, np.zeros((2 * step, 3))])
        hit, place, normal, face, bary = seen(solid, turned, tris, camera, box, picture.shape[1::-1])
        skin = face[hit] < len(common.tris)
        part = np.zeros(len(skin), int)
        part[skin] = common.head[common.tris[face[hit][skin]]].mean(1) > .3
        part[~skin] = 2
        self.face = np.zeros(len(skin))
        self.face[skin] = (face_points(common)[common.tris[face[hit][skin]]] * bary[hit][skin]).sum(1)
        self.nose = np.zeros(hit.shape)
        self.nose[tuple(i[skin] for i in np.nonzero(hit))] = (nose_points(common)[common.tris[face[hit][skin]]] * bary[hit][skin]).sum(1)
        self.nose = ndimage.gaussian_filter(self.nose, self.k)
        calm = np.zeros(len(skin), int)
        calm[skin] = np.isin(common.regions, ("lip_up", "lip_low"))[common.tris[face[hit][skin]]].all(1)
        self.lips = np.zeros(hit.shape)
        self.lips[hit] = calm > 0
        self.lips = ndimage.gaussian_filter(self.lips, .7 * self.k)
        self.floor = common.spots(points)[[13, 14], 1].mean()
        self.depth = np.full(hit.shape, np.inf)
        self.depth[hit] = camera(place)[1]
        self.hit, self.picture, self.middle = hit, picture.astype(float), None
        self.facing = np.zeros(hit.shape)
        self.facing[hit] = (normal * unit(camera.place() - place)).sum(1)
        self.skin = np.zeros(hit.shape, bool)
        self.skin[hit] = part == 1
        # What the eyeballs show is not paint for the lids around them.
        ball = np.zeros(hit.shape, bool)
        ball[hit] = ~skin
        self.good = hit & ~ndimage.binary_dilation(ball, iterations=max(1, round(1.6 * self.k)))
        inner = ink(picture, self.k)
        self.good &= inner
        self.within = hit & inner  # the same with the eyes in it
        self.open = hit & inner  # the rim of the lids takes the colour next to it
        self.eyes, self.corners = [], np.zeros(hit.shape)
        self.sure, self.above = 0. if sure is None else sure, 99.  # pixels of the sheet above the edge of the jaw
        if found is not None:
            # The drawn eyes are never quite as large as the openings of the model. No white or iris may land on the skin.
            y, x = np.mgrid[:hit.shape[0], :hit.shape[1]] + .5
            at = (found - box[:2]) * self.k
            self.middle = at[[10, 168, 1, 152], 0].mean()
            self.lashes = [[self.lash(at[line], way) for line, way in ((upper, -1), (lower, 1))] for upper, lower in ((LIDS[1:8], LIDS[9:16]), (LIDS[17:24], LIDS[25:32]))]
            for line in (LIDS[:16], LIDS[16:32]):
                eye = np.zeros(hit.shape, bool)
                low, high = np.floor(at[line].min(0)).astype(int).clip(0), np.ceil(at[line].max(0)).astype(int) + 1
                part_ = slice(low[1], high[1]), slice(low[0], high[0])
                eye[part_] = inside(at[line], np.stack([x[part_], y[part_]], -1).reshape(-1, 2)).reshape(x[part_].shape)
                far = ndimage.distance_transform_edt(~(eye | (ball & (np.hypot(*(np.stack([x, y], -1) - at[line].mean(0)).transpose(2, 0, 1)) < 30 * self.k)))) / self.k
                self.good &= far > 1.6
                self.eyes.append((at[line].mean(0), far))
            # Between brow and eye lies the shadow of the brow. It is not paint, from the side it would be a dark patch.
            self.brow, self.under = np.zeros(hit.shape), np.zeros(hit.shape)
            for line, eye, (_, far) in zip((BROWS[:10], BROWS[10:]), (LIDS[:16], LIDS[16:32]), self.eyes):
                hair = ~inside(at[line], np.stack([x, y], -1).reshape(-1, 2)).reshape(x.shape)
                self.brow = np.maximum(self.brow, np.clip(2 - ndimage.distance_transform_edt(hair) / (1.7 * self.k), 0, 1))
                upper = at[sorted(line[:5], key=lambda i: at[i, 0])]
                top = np.interp(x, *upper.T)
                floor = at[eye][[0, 8], 1].max() + 2 * self.k
                self.under = np.maximum(self.under, np.clip(3 - far / 5, 0, 1) * np.clip((floor - y) / self.k, 0, 1) * np.clip((y - top) / self.k, 0, 1))
            # What the drawing shows below the edge of the jaw is neck and its shadow, never face.
            if jaw is not None:
                spot = np.stack([x, y], -1) / self.k + box[:2] - found[13]
                turn = (np.degrees(np.arctan2(spot[..., 1], spot[..., 0])) + 90) % 360 - 90
                face_ = (turn < -12) | (turn > 192) | (np.hypot(*spot.transpose(2, 0, 1)) < np.interp(turn, *jaw) - 1.5)
                self.above = np.where(face_, np.where((turn < -12) | (turn > 192), 99., np.interp(turn, *jaw) - np.hypot(*spot.transpose(2, 0, 1))), 0)
                self.good &= face_
                self.within &= face_
            # Nor may the end of the drawn mouth lie as a dot beside the model's.
            lips = np.zeros(hit.shape, bool)
            lips[hit] = calm > 0
            lips = ndimage.binary_dilation(lips, iterations=max(1, round(.5 * self.k)))
            for corner in at[[61, 291]]:
                self.corners = np.maximum(self.corners, np.clip(2 - np.hypot(x - corner[0], y - corner[1]) / (3.5 * self.k), 0, 1) * ~lips)

    def lash(self, line, way):
        """The darkest the drawing gets across the rim of a lid, against the skin around."""
        grey = ndimage.gaussian_filter(self.picture.mean(2), .5 * self.k)
        rows = line[:, 1, None] + way * np.arange(0, 2.6, .5) * self.k  # away from the eye
        return float(np.median(ndimage.map_coordinates(grey, [rows, np.broadcast_to(line[:, :1], rows.shape)], order=1, mode="nearest").min(1)))

    def lid(self, centre, tone):
        """The tone of the skin above and below one eye, and how dark the drawn lashes are above and below.

        Above, lashes, shadow and brow lie close: the paler part between them is the skin of the lid."""
        at = (self.camera(centre[None])[0][0] - self.box[:2]) * self.k
        k = min((0, 1), key=lambda e: np.linalg.norm(self.eyes[e][0] - at))
        far = self.eyes[k][1]
        own, column = [], np.abs(np.arange(self.good.shape[1]) + .5 - self.eyes[k][0][0])
        above = np.arange(len(self.good))[:, None] < self.eyes[k][0][1]
        under = self.good & (far > 2) & (far < 5) & ~above  # past the lashes
        over = self.good & (far > 1.8) & (far < 12) & above & (column < 9 * self.k)
        shade = self.good & (far > 1.8) & (far < 4) & above
        if over.any():
            light = self.picture.sum(2)
            over &= (light >= np.quantile(light[over], .5)) & (light <= np.quantile(light[over], .85))
        for part in (over, under):
            own.append(np.median(self.picture[part], 0) if part.any() else np.asarray(tone, float))
        if shade.any():  # but in a deep socket the lid lies in the shade
            own[0] = np.maximum(own[0], 1) ** .65 * np.maximum(np.median(self.picture[shade], 0), 1) ** .35
        return own, [float(np.clip(v / np.mean(tone), .15, .8)) for v in self.lashes[k]]

    def beside(self, place, normal):
        """How much the drawing shows of a place, for the upper and for the lower lid. Inside the drawn eye finish() has put the colour of
        its rim, which are the lashes. The lower lid leaves that out."""
        at = (self.camera(place)[0] - self.box[:2]) * self.k
        far = np.minimum(*(ndimage.map_coordinates(f, [at[:, 1] - .5, at[:, 0] - .5], order=1, mode="nearest") for _, f in self.eyes))
        shown = np.clip(self.look(place, normal)[1] / .15, 0, 1)
        return shown, shown * np.clip((far - 1.6) / 1.5, 0, 1)

    def tone(self):
        """The skin of the head as bright as the drawing shows it."""
        own, face = self.skin & self.good, np.zeros(self.hit.shape)
        face[self.hit] = self.face
        # Of the front the strip from the forehead over the nose to the chin counts: the rim has other light, cheeks may be red.
        middle = own & (face > .5) & (self.away == AWAY[1])
        if middle.any() and self.middle is not None:
            column = np.arange(own.shape[1]) + .5
            middle &= np.abs(column - self.middle) < .22 * np.ptp(np.flatnonzero(middle.any(0)))
        return drawn_tone(self.picture[middle if middle.sum() > 500 else own])

    def finish(self, tone, front):
        """One tone for the skin, except for what is drawn on it: scars, brows and the like stay.

        The front keeps all of the face. The other sides give nothing there, their marks never lie where the front has them."""
        self.raw, self.raw_tone = self.picture, self.tone()
        near = tuple(ndimage.distance_transform_edt(~self.good, return_distances=False, return_indices=True))
        log, own = np.log(np.maximum(self.picture[near], 4)), np.log(self.tone())
        # The nearest colours alone would fill the drawn eye with streaks.
        soft = ndimage.gaussian_filter(log, (1.5 * self.k, 1.5 * self.k, 0))
        far = np.clip(ndimage.distance_transform_edt(~self.good) / self.k, 0, 1)[..., None]
        log = log * (1 - far) + soft * far
        low = even(log, self.skin & self.good, own, 8 * self.k)
        red = np.zeros_like(low)
        if front:  # a blush is smaller than the light and red. Light from the side is violet
            red = even(log - low, self.skin & self.good, own, 3.5 * self.k)
            red -= red.mean(2, keepdims=True)
            red *= np.clip(1 - 20 * red[..., 2:], 0, 1) * np.clip(20 * red[..., :1], 0, 1)
            red *= np.clip(ndimage.distance_transform_edt(self.within) / (10 * self.k), 0, 1)[..., None]  # it runs out before the side of the head
            low = low + red
        mark = log - own - low
        line_ = self.lines(log) if front and self.middle is not None else 0
        # A drawn mark is darker than the skin or has another colour. Paler skin is light, most of all beside a dark mark.
        grey = mark.mean(2)
        dark = ndimage.gaussian_filter((grey < -.25).astype(float), 4 * self.k)
        pale = np.clip(grey, 0, None)
        light = pale < .4 + .3 * np.clip(8 * dark, 0, 1)
        if front and self.eyes:  # pale beside an eye is the white of the eye
            beside = np.minimum(*(far for _, far in self.eyes)) < 7
            light |= beside
            mark = np.where(beside[..., None], mark * np.clip(-grey / .3, 0, 1)[..., None], mark)
        mark -= (pale * light)[..., None]
        if front and self.eyes:  # the brow has one colour, also where shadow lies on it
            hair = (self.brow == 1) & (grey < -.25)
            if hair.any():
                hue = mark - mark.mean(2, keepdims=True)
                mark += (np.median(hue[hair], 0) - hue) * (self.brow * self.under)[..., None]
        cool = mark[..., 2] - mark[..., 0]
        if front and (self.lips > .5).any():  # a highlight on the lips lacks their colour
            over = np.clip(cool - np.median(cool[self.lips > .5]) - .05, 0, None) * self.lips
            mark[..., 2] -= over
            mark[..., 1] -= over / 2
        # A blush is red and hardly darker, also where it ends at an edge.
        warm = np.abs(cool + red[..., 2] - red[..., 0])
        blush = ndimage.gaussian_filter(np.clip(2 + mark.mean(2) / np.maximum(warm, .02), 0, 1), self.k)
        # What is drawn on the skin has an edge. A shadow, a blush and a highlight run out softly.
        edge = np.linalg.norm(log - ndimage.gaussian_filter(log, (2 * self.k, 2 * self.k, 0)), axis=2)
        edge = np.sqrt(ndimage.gaussian_filter(edge ** 2, 1.5 * self.k))
        much = np.linalg.norm(mark, axis=2)
        much = ndimage.gaussian_filter(ndimage.maximum_filter(much, max(1, round(self.k))), .5 * self.k)
        sharp = np.clip(edge / EDGE - 1, 0, 1) * (1 - blush)
        strong, count = ndimage.label(mark.mean(2) < -.6)  # a strong mark counts whole, not only along its edge
        if count:
            whole = np.r_[0, ndimage.mean(sharp > .5, strong, np.arange(1, count + 1))][strong]
            sharp = np.maximum(sharp, np.clip(4 * whole - .4, 0, 1))
        if front and self.eyes:  # around the eyes shadow, lashes and folds of the lids are drawn softly too
            sharp = np.maximum(sharp, np.clip(2 - np.minimum(*(far for _, far in self.eyes)) / 4, 0, 1))
        much = np.clip(much / MARK[not front] - 1, 0, 1) * sharp * (1 - np.clip(1.5 * self.nose, 0, .9))
        patch, count = ndimage.label(much > .02)
        if count:  # a drawn mark has a clear edge somewhere, the side of a shaded cheek nowhere
            much *= np.r_[0, np.clip(5 * ndimage.maximum(sharp, patch, np.arange(1, count + 1)) - 4, 0, 1)][patch]
        # A thin mark is a line with paler skin on both sides. Where a light ends there is paler skin on one side only.
        wide = 2 * round(4 * self.k) + 1
        soft = ndimage.gaussian_filter(log, (.5 * self.k, .5 * self.k, 0))
        line = (ndimage.grey_closing(soft, (wide, wide, 1)) - soft).max(2) / np.maximum(-mark.min(2), .05)
        line = ndimage.gaussian_filter(ndimage.maximum_filter(line, max(1, round(self.k))), .5 * self.k)
        thick = ndimage.binary_opening(much > .1, iterations=max(1, round(2.5 * self.k)))
        thick = np.clip(2 - ndimage.distance_transform_edt(~thick) / (2.5 * self.k), 0, 1) if thick.any() else 0
        hair = np.maximum(self.brow, np.clip(3 - np.minimum(*(far for _, far in self.eyes)) / 4, 0, 1)) if front and self.eyes else 0
        # Nor is a mark where a bluer lamp ends.
        cool = soft[..., 2] - soft[..., 0] - (own[2] - own[0])
        lamp = ndimage.maximum_filter(ndimage.gaussian_filter(np.clip(8 * cool - 1, 0, 1) * np.clip(1 + 5 * grey, 0, 1), self.k), 2 * round(5 * self.k) + 1)
        # And a bluish spot that is hardly darker than the skin is dirt or light.
        much *= 1 - (1 - hair) * np.clip(10 * cool - .3, 0, 1) * np.clip(2 + grey / .2, 0, 1)
        # Only the front has thin marks: a line at the side of the head is the edge of the hair, an ear or the jaw.
        much *= np.maximum(hair, np.maximum(thick, np.clip(3 * line - .8, 0, 1) if front else 0) * (1 - lamp))
        much *= np.maximum(hair, np.clip((self.facing - .4) / .2, 0, 1))  # where the skin turns away a mark would be drawn out to a patch
        rim = min(4., np.ptp(np.flatnonzero(self.skin.any(0))) / self.k / 35) * self.k  # smaller on a small head
        much *= np.clip(ndimage.distance_transform_edt(self.within) / rim - 1, 0, 1)  # at the rim it is light or the next material
        much *= np.clip((self.above * self.k / rim - 3) / 2, 0, 1)  # along the jaw lies its shadow
        if front and self.eyes:
            # Drawn lashes stay: close to the eye, dark and, over the whole rim, without a colour of their own. A shadow is brown or red.
            lash, black = np.zeros(self.hit.shape), np.clip(-2 * mark.mean(2) - 1, 0, 1)
            for _, off in self.eyes:
                rim = (off < 2.5) & (self.under > .5) & (black > .5)
                if rim.any():
                    hue = float(np.median(np.abs(mark[..., 0] - mark[..., 2])[rim]))
                    lash = np.maximum(lash, np.clip(2.5 - off / 2, 0, 1) * black * np.clip(2.5 - 2.5 * hue, 0, 1))
            much *= 1 - .2 * self.under * (1 - self.brow) * (1 - lash)
        much = np.maximum(much, self.sure)
        keep = np.zeros(self.hit.shape)
        keep[self.hit] = self.face
        if front:
            much = np.maximum(much * (1 - self.corners), self.lips)
            if self.middle is not None:  # light falls from one side, colour such as a blush lies on both
                row, column = np.mgrid[:low.shape[0], :low.shape[1]] + .5
                other = sample(low, 2 * self.middle - column, row)
                # A second lamp of a bluer colour is no skin: there the other half counts alone.
                lamp = [np.clip(8 * (v[..., 2] - v[..., 0]) - .6, 0, .98)[..., None] for v in (low, other)]
                # Nor is the shadow of one lamp: where one half is much darker, the other counts.
                step = (low - other).mean(2, keepdims=True)
                lamp = [np.maximum(v, np.clip((d - .1) / .12, 0, .98)) for v, d in zip(lamp, (-step, step))]
                low = (low * (1 - lamp[0]) + other * (1 - lamp[1])) / (2 - lamp[0] - lamp[1])
            broad = low.mean(2, keepdims=True)
            hue = low - broad
            hue *= np.clip(1 - 8 * hue[..., 2:], .3, 1)
            self.shade = hue + SHADE * broad
        else:
            much = much * np.clip(1 - 2 * keep, 0, 1) * np.clip(2 - np.linalg.norm(low, axis=2) / .15, 0, 1)
            self.shade = SHADE * low.mean(2, keepdims=True).repeat(3, 2)
        mark = mark * much[..., None] + LINE * line_ * (1 - much)[..., None]
        if front:  # a shadow on skin is never bluer than the skin, whatever lamp shines into it
            blue = np.clip(mark[..., 2] - mark[..., 0], 0, None) * (1 - hair)
            mark = mark - blue[..., None] * [0, .5, 1]
        self.picture = np.exp(np.log(tone) + mark)

    def seam(self, found):
        """How dark the line between the closed lips is drawn, against the lips."""
        at = (found[[82, 13, 312, 87, 14, 317, 81, 311]] - self.box[:2]) * self.k
        rows = at[:, 1, None] + np.arange(-3, 3.1, .5) * self.k
        grey = ndimage.map_coordinates(np.log(np.maximum(self.raw.mean(2), 4)), [rows - .5, np.broadcast_to(at[:, :1], rows.shape) - .5], order=1, mode="nearest")
        return float(np.clip(np.median(np.median(grey, 1) - grey.min(1)), 0, 1.2))

    def lines(self, log):
        """Creases, frown lines, the folds beside the mouth, the edges of the nose, the shadow below the lower lip: what is darker than the skin
        a little around it, on both halves of the face. A line of light or of a lamp is on one half alone."""
        own = self.skin & self.within
        near = tuple(ndimage.distance_transform_edt(~own, return_distances=False, return_indices=True))
        log = ndimage.gaussian_filter(log[near], (.4 * self.k, .4 * self.k, 0))
        fine = log - ndimage.gaussian_filter(log, (5 * self.k, 5 * self.k, 0))
        dark = np.clip(-fine.mean(2), 0, 1.2)
        row, column = np.mgrid[:log.shape[0], :log.shape[1]] + .5
        other = ndimage.maximum_filter(sample(dark[..., None], 2 * self.middle - column, row)[..., 0], 2 * round(3.5 * self.k) + 1)
        both = np.minimum(dark, 1.3 * other)
        both = np.where(both > .015, both, 0) * np.clip(ndimage.distance_transform_edt(own) / self.k - 2, 0, 1) * np.clip(self.above / 4 - .5, 0, 1)
        if self.eyes:  # around the eyes the marks have it
            both *= np.clip(np.minimum(*(far for _, far in self.eyes)) / 4 - .5, 0, 1) * (1 - self.brow)
        face = np.zeros(self.hit.shape)
        face[self.hit] = self.face
        both *= np.maximum(np.clip((self.facing - .35) / .2, 0, 1), np.clip(2 * self.nose, 0, 1))
        both *= np.clip(4 * ndimage.gaussian_filter(face, self.k) - 2, 0, 1)  # not beside the ear, whose edge is dark on both sides
        return fine * (both / np.maximum(dark, 1e-6))[..., None]

    def shading(self, place, normal):
        """The soft light and shade of the drawing at places on the figure, against the tone of the skin, and how directly it shows them."""
        at = (self.camera(place)[0] - self.box[:2]) * self.k
        return sample(self.shade, *at.T), self.look(place, normal)[1]

    def look(self, place, normal):
        """Colour of places on the figure and how directly the drawing shows them."""
        at, depth = self.camera(place)
        at = (at - self.box[:2]) * self.k
        column, row = np.clip(at.astype(int), 0, np.array(self.hit.shape)[::-1] - 1).T
        facing = (normal * unit(self.camera.place() - place)).sum(1)
        open_ = (depth < self.depth[row, column] + .006 / np.clip(facing, .2, 1)) & self.open[row, column]
        if self.away == AWAY[0]:  # around the jaw the other sides show collars and shadows
            open_ &= place[:, 1] > self.floor
        return sample(self.picture, *at.T), np.where(open_, np.clip((facing - self.away) / (1 - self.away), 0, 1), 0)


def drawn_tone(pixels):
    """The tone a drawing gives a material: neither its shadows nor its highlights."""
    light = pixels.sum(1)
    return np.median(pixels[(light >= np.quantile(light, .45)) & (light <= np.quantile(light, .8))], 0)


def level(drawings):
    """The front's own tone for the skin of all drawings. Returns it and the largest step to it after evening the brightness (of 255)."""
    want, steps = drawings[0].tone(), [0.]
    for y, d in drawings.items():
        own = d.tone()
        steps.append(float(np.abs(own * want.mean() / own.mean() - want).max()) if y else 0.)
        d.finish(want, y == 0)
    return want, max(steps)


def plain_places(common):
    """How much a point is painted in the plain tone: ears, neck and the underside of the jaw.

    Their folds and shadows are shape. A drawing shows them as lines, and never where the model has them."""
    ear = np.char.startswith(common.regions, "ear")
    around = ear.astype(float)
    for _ in range(14):
        around = np.maximum(ear, common.mean @ around)
    # The shadow behind and below the ear too.
    near = cKDTree(common.rest[ear]).query(common.rest)[0]
    behind = np.clip(2 - near / .35, 0, 1) * np.clip((common.rest[ear, 2].mean() + .1 - common.rest[:, 2]) / .1, 0, 1)
    chin = common.marks[152]
    under = np.clip((chin[1] + .1 - common.rest[:, 1]) / .15, 0, 1) * np.clip((chin[2] - .12 - common.rest[:, 2]) / .15, 0, 1)
    return np.max([np.clip(3 * around, 0, 1), behind, under, np.clip((.97 - common.head) * 6, 0, 1)], 0)


def lid_line(common):
    """How much a point lies on the edge of a lid, and whether it is the upper one."""
    parts = []
    for line in (LIDS[:9], LIDS[8:16] + LIDS[:1], LIDS[16:25], LIDS[24:32] + LIDS[16:17]):
        line = common.marks[line]
        parts.append(np.array([a + (b - a) * t for a, b in zip(line, line[1:]) for t in np.linspace(0, 1, 7)]))
    far = np.array([cKDTree(p).query(common.rest)[0] for p in parts])
    return np.exp(-(far.min(0) / .018) ** 2), far.argmin(0) % 2 == 0


def near_eyes(common):
    """1 around the eyes up to the brow and to the side of the nose, running out."""
    lids = common.marks[LIDS]
    fine = np.concatenate([lids, (lids + np.roll(lids, 1, 0))[1:16] / 2, (lids + np.roll(lids, 1, 0))[17:32] / 2])
    return np.clip(2.2 - cKDTree(fine).query(common.rest)[0] / .14, 0, 1)


def lip_seam(common):
    """The line where closed lips meet, as close places in the common base."""
    line = common.marks[[78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]] / 2 + common.marks[[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]] / 2
    return np.concatenate([np.linspace(a, b, 9) for a, b in zip(line, line[1:])])


def ear_dents(common, points, drawings):
    """How dark the inside of the ears is at each point, by how deep it lies in them and by what the side drawings show there."""
    out, tall = np.zeros((len(points), 3)), np.ptp(points[common.head > .95][:, 1])
    darkest = []
    for y in (90, 270):
        ear = np.flatnonzero(np.char.startswith(common.regions, "ear") & (points[:, 0] * (1 if y == 90 else -1) > 0))
        # An ear stands off at a slant, so its hollow is what lies behind the plane through it.
        slab = np.c_[points[ear][:, 1:], np.ones(len(ear))]
        out_ = np.abs(points[ear, 0])
        level_ = slab @ np.linalg.lstsq(slab, out_, rcond=None)[0]
        deep = np.clip((level_ - out_) / (.009 * tall) + .1, 0, 1)
        open_ = np.clip(3 * plain.normals(points, common.tris)[ear, 0] * np.sign(points[ear, 0]), 0, 1)
        inner = np.char.startswith(common.regions, "ear").astype(float)
        for _ in range(4):  # it ends before the ear does
            inner = np.minimum(inner, common.mean @ inner)
        out[ear] = (deep * open_ * np.clip(2 * inner[ear] - .8, 0, 1))[:, None]
        if y in drawings:
            d = drawings[y]
            at = ((d.camera(points[ear])[0] - d.box[:2]) * d.k).astype(int).clip(0, np.array(d.hit.shape)[::-1] - 1)
            own = np.log(np.maximum(d.raw[at[:, 1], at[:, 0]], 4)) - np.log(d.raw_tone)
            darkest.append(own[own.mean(1) <= np.quantile(own.mean(1), .1)].mean(0))
    dark = np.clip(np.mean(darkest, 0), -1.4, 0) if darkest else np.zeros(3)
    out = (out + out[common.mirror]) / 2
    for _ in range(2):
        out = np.where(np.char.startswith(common.regions, "ear")[:, None], .5 * out + .5 * (common.mean @ out), 0)
    return out * dark


def upper_rim(common, places):
    """1 on the very edge of an upper lid, 0 a hair above it: a lid that closes stretches its lowest skin the most."""
    far = np.full(len(places), 1.)
    for line in (LIDS[:9], LIDS[16:25]):
        line = common.marks[line]
        line = line[np.argsort(line[:, 0])]
        fine = np.concatenate([np.linspace(a, b, 8)[:-1] for a, b in zip(line, line[1:])] + [line[-1:]])
        own = cKDTree(fine).query(places)[0] * np.where(places[:, 1] < np.interp(places[:, 0], fine[:, 0], fine[:, 1]), -1, 1)
        far = np.where(np.abs(own) < np.abs(far), own, far)
    return np.clip((.0075 - far) / .009, 0, 1)


def orthographic(surface, points, normals, clean, tone, deep, face_, angle, drawings, dest):
    """What charpaint's own camera would see: each spot from the drawing that shows it most directly, the front first."""
    _, hit, face, bary = surface.project(angle)
    corner, share = surface.part.tris[face[hit]], bary[hit][..., None]
    place, normal = (points[corner] * share).sum(1), unit((normals[corner] * share).sum(1))
    own_face = (face_[corner] * share[..., 0]).sum(1)
    total, colour, front = np.zeros((len(place), 1)), np.zeros((len(place), 3)), None
    for y, d in drawings.items():
        rgb, direct = d.look(place, normal)
        if y == 0:  # what the front sees it decides alone
            front = rgb, np.clip(direct[:, None] / .15, 0, 1)
        else:
            direct = direct * (1 - own_face)  # in the face the front decides also about what it does not see
            colour += rgb * direct[:, None] ** 6
            total += direct[:, None] ** 6
    colour = colour / np.maximum(total, 1e-12)
    seen_ = np.maximum(front[1], np.clip(total ** (1 / 6) / .15, 0, 1))
    colour = np.where(total > 1e-12, colour, front[0]) * (1 - front[1]) + front[0] * front[1]
    # What no drawing shows from the front of it, such as the crown, is plain too.
    plain_ = np.maximum((clean[corner] * share[..., 0]).sum(1), 1 - seen_[:, 0])[:, None]
    out = np.zeros((*hit.shape, 4), np.uint8)
    own = (tone[corner] * share).sum(1)
    # A narrow fold that no drawing looks into takes the colour of its rim, or it would show as a pale line.
    clear, narrow, inner = np.zeros(hit.shape, bool), max(1, round(.008 * len(hit))), np.zeros(hit.shape, bool)
    clear[hit] = seen_[:, 0] > .7
    inner[hit] = (deep[corner] * share[..., 0]).sum(1) > .5
    fold = ndimage.binary_closing(clear | inner, iterations=narrow) & ~clear & ~inner & hit
    rim = np.zeros((*hit.shape, 4))
    rim[hit] = np.c_[colour, plain_]
    rim[fold] = rim[tuple(ndimage.distance_transform_edt(~clear, return_distances=False, return_indices=True))][fold]
    colour, plain_ = rim[hit][:, :3], rim[hit][:, 3:]
    out[hit] = np.c_[np.clip(colour * (1 - plain_) + own * plain_, 0, 255), np.full(len(place), 255)]
    Image.fromarray(out).save(dest)


def face_points(common):
    """1 inside the oval of the face, running out softly."""
    share = (inside(common.marks[OVAL][:, :2], common.rest[:, :2]) & (common.rest[:, 2] > common.marks[[234, 454], 2].mean())).astype(float)
    for _ in range(6):
        share = common.mean @ share
    return share


def nose_points(common):
    names, moves = common.sliders
    far = sum(np.linalg.norm(m, axis=1) for n, m in zip(names, moves) if n.startswith("nose/"))
    return far > .15 * far.max()


def ends(common, names):
    """How much each point belongs to the hands or the feet."""
    return common.weights[:, [j for j, n in enumerate(common.base.joint_names) if n.startswith(names)]].sum(1)


HANDS, FEET = ("hand", "thumb", "index", "middle", "ring", "pinky"), ("foot", "ball")


def tones_of(common, points, camera, picture, skin):
    """Tone of the body, the hands and the feet in the front drawing. Bare hands have the skin of the head, in gloves or shoes of the
    dummy they are as the body."""
    hit, _, _, face, bary = seen(points, plain.normals(points, common.tris), common.tris, camera, (0, 0, *camera.size), camera.size)
    hit &= ndimage.binary_erosion(hit, iterations=3)
    pixels, corner, place = picture[hit].astype(float), common.tris[face[hit]], bary[hit]

    def share(value):
        return (value[corner] * place).sum(1)
    limbs = [share(ends(common, names)) for names in (HANDS, FEET)]
    body = drawn_tone(pixels[(share(common.head) < .02) & (limbs[0] < .02) & (limbs[1] < .02)])

    def hue(tone):
        return np.log(np.maximum(tone, 2)) - np.log(np.maximum(tone, 2)).mean(-1, keepdims=True)
    out = [body]
    for limb in limbs:
        own = pixels[limb > .8]
        like = np.linalg.norm(hue(own) - hue(skin), axis=1) < np.linalg.norm(hue(own) - hue(body), axis=1)
        uncovered_ = like.mean() > .5 and np.linalg.norm(hue(skin) - hue(body)) > .05
        # A bare hand has the colour it is drawn in, as bright as the head: it hangs in other light.
        out.append(np.exp(hue(drawn_tone(own[like]))) * np.exp(np.log(np.maximum(skin, 2)).mean()) if uncovered_ else body)
    return out


def bare(common, points, normals, tone, path):
    """Head and neck alone in the shared texture layout, in one tone. Returns their points."""
    corner = common.base.faces["body"].reshape(-1, 2)
    pairs, back = np.unique(corner, axis=0, return_inverse=True)
    tris = plain.triangles(back.reshape(-1, 4))
    tris = tris[common.head[pairs[:, 0]][tris].max(1) > .02]
    ids, tris = np.unique(tris, return_inverse=True)
    who, uv = pairs[ids, 0], common.base.uvs[pairs[ids, 1]] * [1, -1] + [0, 1]
    g = Writer()
    g.joints(["root"], np.zeros((1, 3)), [-1])
    picture = Image.new("RGB", (SIZE, SIZE), tuple(int(v) for v in tone))
    n = len(who)
    g.mesh(dict(name="skin", material=g.material("skin", texture=g.image(png_bytes(picture))),
                positions=points[who].astype(np.float32), normals=normals[who].astype(np.float32), uvs=uv.astype(np.float32),
                indices=tris.reshape(-1, 3).astype(np.uint32), joints=np.zeros((n, 4), np.uint16),
                weights=np.tile(np.float32([1, 0, 0, 0]), (n, 1))))
    g.write(path)
    return who


def paint(common, points, balls, cameras, pictures, heads, dest, found=None, more=None, free=None):
    """Texture of the skin from the drawings. found: the face points of the front drawing. heads: angle -> (enlarged picture, box of the sheet's picture it shows).
    more: lines the front lacks, as marks.missing gives them. free: skin outside the clothes, as marks.uncovered gives it."""
    from capabilities.charpaint import run as charpaint
    from capabilities.charpaint.projection import Surface
    from capabilities.retexture import mesh

    normals, drawings, jaw, eyes, near = plain.normals(points, common.tris), {}, None, None, {}
    if found is not None:
        eyes = opening(found, pictures[0])  # corners in deep shadow are skin
        turn = np.arange(6., 175., 2.)
        far = jaw_drawn(found, pictures[0], found[13], turn)
        oval = found[OVAL] - found[13]
        about = np.degrees(np.arctan2(oval[:, 1], oval[:, 0]))
        about = np.interp(turn, np.sort(about), np.hypot(*oval.T)[about.argsort()])
        clear = np.isfinite(far)  # where the edge is drawn too softly, the oval of the face stands for it
        if clear.any():
            about += np.median((far - about)[clear])
        jaw = turn, ndimage.median_filter(np.interp(turn, turn[clear], far[clear]) if clear.sum() > 20 else np.where(clear, far, about), 5)
    dest.mkdir(parents=True, exist_ok=True)
    for y, picture in pictures.items():
        picture, box = heads.get(y) or enlarged(picture, head_box(common, points, cameras[y], .12))
        near[y] = picture, box
        picture, sure = marks.added(picture, box, more if y == 0 else None)
        drawings[y] = Drawing(common, points, normals, balls, cameras[y], picture, box, AWAY[y == 0], eyes if y == 0 else None, jaw, sure)
    tone, step = level(drawings)
    who = bare(common, points, normals, tone, dest / "bare.glb")
    surface, clean = Surface(mesh.load(dest / "bare.glb").parts[0]), plain_places(common)
    tones = np.tile(np.asarray(tone, float), (len(points), 1))
    folded = np.zeros(len(points)), tones.copy(), np.ones(len(points))
    if found is not None:  # closed lids show skin, a little darker at their edge
        # What a fold of the face hides has the colour the drawing shows there.
        around = (face_points(common) > .5) & ~np.char.startswith(common.regions, "lid") & (common.regions != "mouth_bag")
        tones[around] = drawings[0].look(points[around], normals[around])[0]
        for side, (centre, _) in zip("lr", balls):
            own = (common.regions == "lid_" + side).astype(float)
            colour, dark = drawings[0].lid(centre, tone)
            colour[0] = colour[0] * .2 + np.asarray(tone, float) * .8  # the shadow under the brow does not lie on a closed lid
            colour[1] = (colour[1] + np.asarray(tone, float)) / 2
            line, upper = lid_line(common)
            colour = np.where(upper[:, None], *colour)
            edge = np.where(upper[:, None], dark[0], (1.02, .96, .95))  # lashes above, a moist rim below
            tones[own > 0] = (colour * (1 - line[:, None] * (1 - edge)))[own > 0]
            shown = drawings[0].beside(points, normals)
            hidden = own * (1 - np.where(upper, shown[0], shown[1]))
            hidden = np.where(own > 0, .5 * hidden + .5 * (common.mean @ hidden), 0)
            clean = np.maximum(clean, np.maximum(hidden, own * line))
            over = own * upper > 0
            # What the open eye shows of the lid keeps half of the drawn shadow.
            folded[0][over] = np.clip(1.6 * (common.mean @ (own * upper))[over] - .4, 0, 1) * (1 - .5 * shown[0][over])
            folded[1][over], folded[2][over] = colour[over], dark[0]
        # Beside and above the eye the skin runs back so steeply that the front view shows it as a line. Stretched, its shadow
        # would become a dark patch from the side.
        steep = near_eyes(common) * np.clip((.62 - normals @ cameras[0].axes()[2]) / .22, 0, 1) * (common.regions == "skin")
        steep = np.clip(1.4 * (common.mean @ steep), 0, 1)
        for side, (centre, _) in zip((1, -1), balls):
            calm = (common.rest[:, 0] * side > 0) & (steep > 0)
            tones[calm] += steep[calm, None] * (drawings[0].lid(centre, tone)[0][0] * .55 + np.asarray(tone, float) * .45 - tones[calm])
        clean = np.maximum(clean, steep)
    oval = np.clip(2 * face_points(common), 0, 1) if found is not None else np.zeros(len(points))
    hollow = (np.char.startswith(common.regions, "lid") | (common.regions == "mouth_bag")).astype(float)
    job = dict(input="bare.glb", head="only")
    for k, name in enumerate(("front", "left", "back", "right")):
        job[name] = name + ".png"
        orthographic(surface, points[who], normals[who], clean[who], tones[who], hollow[who], oval[who], 90 * k, drawings, dest / job[name])
    charpaint.run(job, dest, lambda name: dest / name, None)
    model = mesh.load(dest / "painted.glb")
    head = mesh.picture(model, model.parts[0].material)[0][..., :3].astype(float)
    return joined(common, head, *tones_of(common, points, cameras[0], pictures[0], tone), folded,
                  shading(common, points, normals, drawings, plain_places(common)) if found is not None else None,
                  points, under_jaw(common, points, cameras, near), None if free is None else (free, tone),
                  ear_dents(common, points, drawings), drawings[0].seam(found) if found is not None else 0.), step


def under_jaw(common, points, cameras, heads):
    """The edge of the jaw as the side drawings show it, heights and depths, and how dark the neck is right behind it. None if no side has it."""
    from .shade import jaw_line
    drawn = [e for e in (jaw_line(common, points, cameras[y], *heads[y]) for y in (90, 270) if y in heads and y in cameras) if e]
    if not drawn:
        return None
    line = ndimage.gaussian_filter1d(np.mean([e[0] for e in drawn], 0), 1.5, axis=0, mode="nearest")
    return line[line[:, 0].argmin():], float(np.median(np.mean([e[1] for e in drawn], 0)) * BEHIND)


def shading(common, points, normals, drawings, plain_):
    """The drawn light and shade of the face at every point, from the front, running out evenly behind it.

    On the points it has no border. Seen from the side a cut-out of the front would show as a patch. What the other sides show is
    light on a smooth skull, and no paint."""
    total, want = np.zeros(len(points)), np.zeros((len(points), 3))
    skin, ear = common.head > .1, np.char.startswith(common.regions, "ear")
    for y, d in sorted(drawings.items()):
        if y == 0:
            own, direct = d.shading(points, normals)
            part = 4 * np.clip(2.5 * direct - .1, 0, 1) * skin * (1 - plain_)
            total, want = total + part, want + own * part[:, None]
    total = total + .15 * np.maximum(ear, common.head < .1) + .01  # ears, neck and what no drawing shows have the plain tone
    lap = sparse.eye(len(points)) - common.mean
    out = splu((sparse.diags(total) + 1.5 * lap.T @ lap).tocsc()).solve(want)
    return (out + out[common.mirror]) / 2  # no lamp from one side on the skin


def unlit(common, points, normals, camera, box, size, skin):
    """The painted model through a camera without any light, and where it is seen."""
    hit, _, _, face, bary = seen(points, normals, common.tris, camera, box, size)
    uv = common.base.uvs[plain.triangles(common.base.faces["body"][:, :, 1])] * [1, -1] + [0, 1]
    own = np.zeros((*hit.shape, 3))
    own[hit] = sample(skin.astype(float), *((uv[face[hit]] * bary[hit][..., None]).sum(1) * len(skin)).T)
    return own, hit


def grid(common, points, normals, camera, picture, box, skin, found):
    """The painted face against the front drawing in 6 by 5 fields: L, a and b, medians of what is skin in both. No light is on the model.

    A field counts as the mean with the one across the face: the drawn light comes from one side, the painted does not."""
    import cv2

    k = picture.shape[1] / (box[2] - box[0])
    own, hit = unlit(common, points, normals, camera, box, picture.shape[1::-1], skin)
    at = (found - box[:2]) * k
    y, x = np.mgrid[:hit.shape[0], :hit.shape[1]] + .5
    spots = np.stack([x, y], -1).reshape(-1, 2)
    area = hit & inside(at[OVAL], spots).reshape(hit.shape)
    for line, wide in ((LIDS[:16], 4), (LIDS[16:32], 4), (BROWS[:10], 2), (BROWS[10:], 2), (LIPS, 2)):
        area &= ~ndimage.binary_dilation(inside(at[line], spots).reshape(hit.shape), iterations=round(wide * k))
    area = ndimage.binary_erosion(area, iterations=round(1.5 * k))
    a, b = (cv2.cvtColor((v / 255).astype(np.float32), cv2.COLOR_RGB2LAB) for v in (picture.astype(float), own))
    middle = at[[10, 168, 1, 152], 0].mean()
    if abs(middle / hit.shape[1] - .5) < .4:  # the field in the middle holds both halves, one of them in the shadow of the nose
        near = np.abs(x - middle) < .1 * np.ptp(np.flatnonzero(area.any(0)))
        turned = [sample(v.astype(float), 2 * middle - x, y) for v in (a, b)]
        step = ndimage.gaussian_filter((a - turned[0])[..., 0], 3 * k)  # a shadow is broad, a spot of light is not
        for v, other in zip((a, b), turned):
            v[near] = np.where((np.abs(step) < CAST)[..., None], (v + other) / 2, np.where((step > 0)[..., None], v, other))[near]
    rows, columns = np.flatnonzero(area.any(1)), np.flatnonzero(area.any(0))
    cool = a[..., 2] - a[..., 1]  # where a bluer lamp shines on the drawing it does not show the skin
    area &= cool > np.median(cool[area]) - 8
    def both(one, other):
        """The mean of two fields across the face. One in clearly bluer light than the other does not show the skin."""
        if one is None or other is None:
            return (one or other)[0]
        blue = 65 * (one[1][2] / max(one[1][0], 1.) - other[1][2] / max(other[1][0], 1.))  # a darker half has less colour, not another one
        if abs(one[1][0] - other[1][0]) > CAST:
            return one[0] if one[1][0] > other[1][0] else other[0]
        return (one[0] + other[0]) / 2 if abs(blue) < LAMP else one[0] if blue > 0 else other[0]
    out = []
    for down in np.array_split(np.arange(rows[0], rows[-1] + 1), 6):
        line = []
        for across in np.array_split(np.arange(columns[0], columns[-1] + 1), 5):
            part = np.ix_(down, across)
            use = area[part]
            drawn = np.median(a[part][use], 0) if use.any() else None
            line.append((np.median(b[part][use], 0) - drawn, drawn) if use.sum() > .1 * use.size else None)
        out += [None if u is None else np.asarray(both(u, w)).round(1).tolist() for u, w in zip(line, line[::-1])]
    return out


def located(head, picture, box):
    """Where in the sheet's picture an enlarged drawing of the head lies, looked for in a box, and how alike both are (0 to 1)."""
    import cv2

    wide, (h, w) = box[2] - box[0], head.shape[:2]
    low = np.floor(np.array(box[:2]) - wide).astype(int)
    size = int(np.ceil(3 * wide))
    im = Image.fromarray(picture).convert("L")
    ground = Image.new("L", (size, size), 235)
    ground.paste(im, tuple(int(-v) for v in low))
    k = min(3., 1000 / size)  # look at a part of a pixel
    ground = cv2.GaussianBlur(cv2.resize(np.asarray(ground), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (0, 0), 1.5)
    full = ground.astype(float)
    grey, best = np.asarray(Image.fromarray(head).convert("L")), (-1., 0, (0, 0))
    scales = np.geomspace(.6, 2.6, 60) * wide * k / w
    for step in (.004, .0008, None):
        for scale in scales:
            small = cv2.resize(grey, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            if min(small.shape) < 20 or small.shape[0] > ground.shape[0] or small.shape[1] > ground.shape[1]:
                continue
            score = cv2.matchTemplate(ground, cv2.GaussianBlur(small, (0, 0), 1.5), cv2.TM_CCOEFF_NORMED)
            mean, square = (cv2.boxFilter(g, -1, small.shape[::-1], anchor=(0, 0))[:score.shape[0], :score.shape[1]] for g in (full, full ** 2))
            score[square - mean ** 2 < 64] = 0  # on empty ground anything matches
            _, value, _, place = cv2.minMaxLoc(score)
            if value > best[0]:
                best = value, small.shape[1] / w, place
        if step:
            scales = best[1] * (1 + step * np.arange(-8, 9))
    value, scale, place = best
    start = low + np.array(place) / k
    return (*start, *(start + np.array([w, h]) * scale / k)), value


def enlarged(picture, box, size=1024):
    box = tuple(round(v) for v in box)
    return np.asarray(Image.fromarray(picture).crop(box).resize((size, size), Image.LANCZOS)), box


def joined(common, head, body, hands, feet, folded=None, shade=None, points=None, jaw=None, shown=None, dents=None, seam=0.):
    """The painted head on the plain body, hands and feet in their own plain tone. folded: how much each point is skin of an
    upper lid, its tone, and how dark the lashes are. An open eye squeezes the lid to a line, which the drawing fills with lashes:
    painted so the closed lid would be black. So it is written here, with the lashes on its rim alone."""
    corner = common.base.uvs[plain.triangles(common.base.faces["body"][:, :, 1])] * [1, -1] + [0, 1]
    face, bary, _ = fill(corner * SIZE, (SIZE, SIZE))
    hit = face >= 0

    def share(value, low, high):
        return np.clip(((value[common.tris[face[hit]]] * bary[hit]).sum(1)[:, None] - low) / (high - low), 0, 1)
    out, up = np.zeros((SIZE, SIZE, 3)), share(common.head, .02, .3)
    hand, foot = (share(ends(common, names), .4, .7) for names in (HANDS, FEET))
    if shown is not None:
        much = share(shown[0], 0, 1)
        body = body * (1 - much) + shown[1] * much
    out[hit] = (body * (1 - hand - foot) + hands * hand + feet * foot) * (1 - up) + head[hit] * up
    calm = np.ones(hit.sum())  # nor does any other drawn shadow
    if folded is not None:
        much, tone, dark = folded
        own = np.flatnonzero((much[common.tris[face[hit]]] > 0).any(1))
        corner, b = common.tris[face[hit]][own], bary[hit][own][..., None]
        much = (much[corner][..., None] * b).sum(1)
        edge = upper_rim(common, (common.rest[corner] * b).sum(1))[:, None]
        row, column = (i[own] for i in np.nonzero(hit))
        calm[own] = 1 - much[:, 0]
        out[row, column] = out[row, column] * (1 - much) + (tone[corner] * b).sum(1) * (1 - edge * (1 - (dark[corner][..., None] * b).sum(1))) * much
    if shade is not None:
        out[hit] *= np.exp((shade[common.tris[face[hit]]] * bary[hit][..., None]).sum(1) * up * calm[:, None])
    if dents is not None:
        out[hit] *= np.exp((dents[common.tris[face[hit]]] * bary[hit][..., None]).sum(1))
        # The line between closed lips, each dot by its own place.
        corner = common.tris[face[hit]]
        own = np.flatnonzero(np.isin(common.regions[corner], ("lip_up", "lip_low")).any(1))
        at = (common.rest[corner[own]] * bary[hit][own][..., None]).sum(1)
        row, column = (i[own] for i in np.nonzero(hit))
        out[row, column] *= np.exp(-seam * np.exp(-(cKDTree(lip_seam(common)).query(at)[0] / .028) ** 2))[:, None] ** [.85, 1, 1]
    if jaw is not None:  # each dot by its own place, for a clear edge
        line, dark = jaw
        tall = np.ptp(points[common.head > .95][:, 1])
        corner = common.tris[face[hit]]
        own = np.flatnonzero((common.head[corner] > .02).all(1) & (common.regions[corner] == "skin").all(1))
        at = (points[corner[own]] * bary[hit][own][..., None]).sum(1)
        chin = common.spots(points)[152, 1:] - [0, .04 * tall]
        way = np.r_[chin[None], line] if chin[1] > line[0, 1] else line  # and on below the chin
        fine = np.concatenate([np.linspace(a, b, 30)[:-1] for a, b in zip(way, way[1:])])
        far = cKDTree(fine).query(at[:, 1:])[0] / tall
        front = np.r_[line, [[line[-1, 0] + .4 * tall, line[-1, 1]], [line[-1, 0] + .4 * tall, line[0, 1] + .4 * tall], [way[0, 0], line[0, 1] + .4 * tall], way[0]]]
        off = np.clip(.5 + np.where(inside(front, at[:, 1:]), -far, far) / .012, 0, 1) * np.clip((line[-1, 0] + .03 * tall - at[:, 1]) / (.15 * tall), 0, 1)
        row, column = (i[own] for i in np.nonzero(hit))
        # The underside of the chin faces the ground and lies in the same shadow.
        low = np.clip((-plain.normals(points, common.tris)[:, 1] - .55) / .3, 0, 1)
        for _ in range(3):  # without an edge
            low = .3 * low + .7 * (common.mean @ low)
        # In front of the neck the chin stands out far, and its shadow falls deeper.
        reach = .05 + .09 * np.clip(2 * (plain.normals(points, common.tris)[corner[own], 2] * bary[hit][own]).sum(1) - .6, 0, 1)
        below = (low[corner[own]] * bary[hit][own]).sum(1) * np.clip(2 - np.abs(at[:, 1] - common.spots(points)[152, 1]) / (.06 * tall), 0, 1)
        out[row, column] *= np.exp(-dark * up[own, 0] * np.maximum(off * np.exp(-(far / reach) ** 1.5), below))[:, None] ** [.85, 1, 1.05]
    within = share(common.lining, .5, .9)
    out[hit] = out[hit] * (1 - within) + np.array(THROAT) * within
    near = ndimage.distance_transform_edt(~hit, return_distances=False, return_indices=True)
    return np.clip(out[tuple(near)], 0, 255).astype(np.uint8)
