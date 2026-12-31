"""Move the parts of a split picture and draw what comes into view.

Reads `layerset.json` with its `tree.json` (docs/dev/design/LAYERS-FORMAT.md). Joints a file lacks come from a small
json: {"joints": {NAME: {"x", "y", "kind", "range", "parent", "half", "plane", "size", "to", "line"}}, "of": {NAME: GROUP}}.
All joint motion comes from `layer_motion`. Casts and reflections record their caster and receiving surface.
Heavy imports stay inside functions.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import json
from pathlib import Path

import layer_motion
import layerset

FREE = 0.08  # a thing without a joint counts as moved by this share of the picture's width
STILL = ("scene", "background")


class _Pixels(Mapping):
    """Premultiply on demand, retaining at most 128 MiB of decoded crops."""

    def __init__(self, by, box):
        self.by, self.box = by, box
        self.cache, self.size = OrderedDict(), 0

    def __len__(self):
        return len(self.box)

    def __iter__(self):
        return iter(self.box)

    def __getitem__(self, name):
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        pix = self.crop(name, self.box[name])
        cap = 128 * 1024**2
        if pix.nbytes <= cap:
            while self.size + pix.nbytes > cap:
                self.size -= self.cache.popitem(last=False)[1].nbytes
            self.cache[name] = pix
            self.size += pix.nbytes
        return pix


    def crop(self, name, box):
        import numpy as np

        x0, y0, x1, y1 = box
        layer = self.by[name]
        pix = layer.rgba[y0:y1, x0:x1].astype(np.float32)
        pix *= 1 / 255
        pix[..., 3] *= layer.opacity
        pix[..., :3] *= pix[..., 3:]
        return pix


class Stack:
    """Layers as premultiplied floats in their own boxes, with their rows."""

    def __init__(self, layers, tree=None, source=None):
        import numpy as np

        self.w, self.h = layers.width, layers.height
        self.layerset = layers
        self.background = None
        if layers.background not in (None, "transparent"):
            import transform

            seed = transform.Raster(np.zeros((1, 1, 4), np.uint8), "RGBA")
            _, canvas = transform.canvas_of(seed, (1, 1), layers.background, [])
            self.background = canvas.px[0, 0].astype(np.float32) / 255
            self.background[:3] *= self.background[3]
        self.layers = layers.ordered()
        tree = tree or layers.tree or {}
        self.rows = {r["name"]: dict(r) for r in tree.get("parts", [])}
        for l in self.layers:
            r = self.rows.setdefault(l.name, {"name": l.name})
            r.setdefault("role", {"background": "scene", "shadow": "shadow", "effect": "effect"}.get(l.role, "object"))
            r.setdefault("parent", None)
            r.setdefault("of", l.group[-1] if l.group else None)
            r.setdefault("side", l.side)
            if layers.rest_shadow(l):
                r["rest_only"] = True
            if carrier := layers.rest_patch_carrier(l):
                r["seen_of"] = carrier
            if layers.moved_shadow(l):
                r["moved_only"] = True
        for l in self.layers:  # folders that no tree knows
            for i, g in enumerate(l.group):
                self.rows.setdefault(g, {"name": g, "role": "object", "of": l.group[i - 1] if i else None, "parent": None})
        self.tree = {"width": self.w, "height": self.h, **tree, "parts": list(self.rows.values())}
        self.clip_targets = {r["clip_to"] for r in self.rows.values() if isinstance(r.get("clip_to"), str)}
        self.box = {}
        self.by = {l.name: l for l in self.layers}
        for l in self.layers:
            b = l.bbox()
            active = (l.visible or self.rows[l.name].get("moved_only")) and l.opacity > 0
            if b is not None and (active or l.name in self.clip_targets):
                self.box[l.name] = b
        self.pix = _Pixels(self.by, self.box)
        self.names = [l.name for l in self.layers
                      if l.name in self.box and (l.visible or self.rows[l.name].get("moved_only")) and l.opacity > 0]
        self.blend = {l.name: l.blend for l in self.layers}
        self.residuals = {l.name: l.extra["carry"] for l in self.layers
                          if l.extra.get("carry", {}).get("residual") is not None}
        self.source = None if source is None else np.asarray(source)
        if self.source is not None and (self.source.ndim != 3 or self.source.shape[:2] != (self.h, self.w)
                                        or self.source.shape[2] not in (3, 4)):
            raise ValueError("source must be RGB or RGBA and match the layer canvas")
        self._rest = self._floor = self._fits = None
        self.shadow_errors = {}
        self._cells = None
        self._pose = (None, {})
        self._seen = None
        self._cache_seen = sum((x1-x0)*(y1-y0)*4 for x0, y0, x1, y1 in self.box.values()) <= 192 * 1024**2

    def rest(self):
        if self._rest is None:
            if self.layerset.space == "linear":
                import numpy as np

                self._rest = self.layerset.composite().astype(np.float32) / 255
                self._rest[..., :3] *= self._rest[..., 3:]
            else:
                self._rest = self.stack({}, [0, 0, self.w, self.h])
        return self._rest

    def cells(self):
        """`pixel_layers.Moves` where the picture is pixel art, else None. Measured once for a set, when something in it first moves."""
        if self._cells is None:
            import numpy as np
            import pixel_layers

            known = getattr(self.layerset, "_pixel_moves", None)
            if known is None or known[0] != (self.w, self.h):
                rest = self.source if self.source is not None else np.rint(np.clip(self.rest(), 0, 1) * 255).astype(np.uint8)
                style = pixel_layers.measured(rest[..., :3], (self.layerset.source or {}).get("pixel_art"))
                known = (self.w, self.h), pixel_layers.Moves(style, (self.h, self.w)) if style else False
                self.layerset._pixel_moves = known
            self._cells = known[1]
        return self._cells or None

    def rest_alpha(self, name):
        if self.rows[name].get("clip_to"):
            return self.moved(name, {})[0][..., 3]
        return self.pix[name][..., 3]

    def seen(self, name):
        """Visible share of each pixel of a layer in its box, 0..1."""
        import numpy as np

        if not self._cache_seen:
            x0, y0, x1, y1 = self.box[name]
            trans = np.ones((y1-y0, x1-x0), np.float32)
            if self.blend[name] != "normal" or self.rows[name].get("moved_only"):
                return trans * 0
            for n in reversed(self.names[self.names.index(name)+1:]):
                a, b, c, d = self.box[n]
                u0, v0, u1, v1 = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
                if u0 >= u1 or v0 >= v1 or self.blend[n] != "normal" or self.rows[n].get("moved_only"):
                    continue
                if self.rows[n].get("clip_to"):
                    a_crop = self.rest_alpha(n)[v0-b:v1-b, u0-a:u1-a]
                else:
                    front = self.by[n]
                    a_crop = front.alpha[v0:v1, u0:u1].astype(np.float32) * (front.opacity / 255)
                trans[v0-y0:v1-y0, u0-x0:u1-x0] *= 1 - a_crop
                if not trans.any():
                    return trans
            if self.rows[name].get("clip_to"):
                trans *= self.rest_alpha(name)
            else:
                layer = self.by[name]
                trans *= layer.alpha[y0:y1, x0:x1].astype(np.float32) * (layer.opacity / 255)
            return trans
        if self._seen is None:
            self._seen = {}
            over = np.zeros((self.h, self.w), np.float32)
            for n in reversed(self.names):
                x0, y0, x1, y1 = self.box[n]
                a = self.rest_alpha(n)
                if self.blend[n] != "normal" or self.rows[n].get("moved_only"):
                    self._seen[n] = a * 0
                    continue
                o = over[y0:y1, x0:x1]
                self._seen[n] = a * (1 - o)
                o += self._seen[n]
        return self._seen[name]

    def made(self, name):
        """Pixels of the layer that the picture never showed (own alpha there, less than half seen)."""
        l, (x0, y0, x1, y1) = self.by[name], self.box[name]
        a = self.pix[name][..., 3]
        if l.completed is not None:
            return l.completed[y0:y1, x0:x1] & (a > .5) & (self.seen(name) < a * .5)
        return (a > .5) & (self.seen(name) < a * .5)

    def top(self, name):
        """The outermost thing a row belongs to: up its carriers, then up its groups. A shadow belongs to its caster."""
        if self.rows.get(name, {}).get("role") in ("shadow", "reflection"):
            name = self.rows[name].get("of") or name
        return self._top(name)

    @staticmethod
    def _carrier(row):
        mw = row.get("moves_with")
        to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
        return to or row.get("parent")

    def _top(self, name):
        n, been = name, set()
        while n not in been:
            been.add(n)
            r = self.rows.get(n, {})
            up = self._carrier(r) or r.get("of")
            if not up or up not in self.rows or up in self._ground():
                break
            n = up
        return n

    def _ground(self):
        """Scenery, and every folder that holds some: a thing on it is a thing of its own."""
        if self._floor is None:
            still = {n for n, r in self.rows.items() if r.get("role") in STILL}
            self._floor = still | {self.rows[n].get("of") for n in still}
        return self._floor

    def chain(self, name):
        out, n = [], name
        while n and n not in out:
            out.append(n)
            n = self._carrier(self.rows.get(n, {}))
        return out[::-1]

    def reached(self, name):
        """{row: kind} of every motion that reaches a layer. A limb's shared bend also reaches its upper half."""
        if not self.tree.get("bend_groups"):
            return {n: self.rows[n]["motion"]["kind"] for n in self.chain(name) if (self.rows.get(n) or {}).get("motion")}
        out = {}
        for r in layer_motion.motion_chain(self.tree, name, self.rows):
            if r.get("motion"):
                out[r["name"]] = r["motion"]["kind"]
        return out

    def gone(self, members):
        """These layers and every shadow they throw or carry: what leaves the picture when a thing is lifted."""
        m = set(members)
        return m | {n for n in self.names if self.rows[n].get("role") in ("shadow", "reflection")
                    and m.intersection(self.rows[n].get(k) for k in ("of", "on", "parent"))}

    def movers(self):
        return [n for n in self.rows if self.rows[n].get("motion")]

    def joints(self, members):
        """The joints these layers hang on; a shadow lies on somebody else's part and brings none."""
        up = {k for m in members if self.rows[m].get("role") not in ("shadow", "reflection") for k in self.chain(m)}
        return [n for n in self.movers() if n in up]

    def carried(self, name):
        """Layers that go with this row."""
        return [n for n in self.names if name in self.chain(n)]

    def things(self):
        """{thing: [layers]} back to front, scenery last."""
        out = {}
        for n in self.names:
            out.setdefault(self.top(n), []).append(n)
        return out

    def still(self, thing, members):
        return all(self.rows[n].get("role") in STILL for n in members)

    # -- drawing ---------------------------------------------------------------------------------
    def moved(self, name, values, shift=None):
        """Premultiplied pixels clipped in the independently posed opening's coordinates."""
        p, b = self._moved(name, values, shift)
        clip = self.rows[name].get("clip_to")
        if clip is not None:
            if clip not in self.by:
                raise ValueError(f"clip_to {clip!r} has no raster")
            if clip not in self.box or not p.size:
                return p * 0, b
            return self.on(p, b, clip, values, shift, raw=True), b
        return p, b

    def _moved(self, name, values, shift=None):
        import cv2
        import numpy as np

        b, p = self.box[name], self.pix[name]
        if any(v and n in self.chain(name) and self.rows[n]["motion"]["kind"] == "hinge" for n, v in values.items()):
            if layer_motion.facing(self.tree, name, {n: v for n, v in values.items() if n in self.chain(name)}) == "back":
                p, b = self.behind(name)
        shift = shift or {}
        if carrier := self.rows[name].get("seen_of"):
            moving = (carrier in self.by and not self.by[carrier].visible) or any(values.get(n) for n in self.reached(carrier)) or any(shift.get(self.top(carrier), ()))
            return (p * 0 if moving else p), b
        role = self.rows[name].get("role")
        linked = role in ("shadow", "reflection")
        rest_only = role == "shadow" and (bool(self.rows[name].get("rest_only")) or self.rows[name].get("shadow_move") == "rest_only")
        moved_only = role == "shadow" and bool(self.rows[name].get("moved_only"))
        go = {self.top(name)} | ({self._top(name)} if linked else set())
        shifted = any(shift.get(g) and any(shift[g]) for g in go)
        if rest_only:
            # A rest-only shadow from rounds never moves with its caster and switches off whenever the caster moves.
            if values and (cast := self.cast(name, values)):
                return cast
            if shifted:
                return p * 0, b
            return p, b
        if moved_only:
            # A movable shadow beside a rest-only one stays hidden at rest and shows only while its caster moves.
            if not shifted and values and (cast := self.cast(name, values)):
                return cast
            if not shifted:
                return p * 0, b
        if role == "shadow" and self.rows[name].get("shadow_move") == "stay":
            go.discard(self.top(name))
        dx, dy = (sum(shift[g][i] for g in go if g in shift) for i in (0, 1))
        if role == "reflection":
            dy = -dy
        if (dx or dy) and (cells := self.cells()):
            dx, dy = cells.whole(dx, dy)
        if values and linked and not moved_only and (cast := self.cast(name, values)):
            return cast
        kinds = self.reached(name)
        if not any(values.get(n) for n in kinds) and not (dx or dy):
            return p, b
        values = {n: v for n, v in values.items() if v and n in kinds}
        bends = any(kinds[n] in ("bend", "flow") for n in values)
        m = None
        if bends:
            q = layer_motion.points(self.tree, name, values, edge(b)) + [dx, dy]
        else:
            m = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]) @ layer_motion.matrix(self.tree, name, values)
            if abs(np.linalg.det(m)) < 1e-10:
                return p[:0, :0], [0, 0, 0, 0]
            c = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float)
            q = np.c_[c, np.ones(len(c))] @ m.T
            q = q[:, :2] / np.maximum(q[:, 2:], .02)
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 2, [-self.w, -self.h])
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 3, [2 * self.w, 2 * self.h])
        if x1 <= x0 or y1 <= y0:
            return p[:0, :0], [0, 0, 0, 0]
        to = [int(x0), int(y0), int(x1), int(y1)]
        if cells := self.cells():
            if m is not None:
                turn = np.linalg.inv(m)
                return cells.sample(p, b, to, lambda x, y: np.stack([x, y, np.ones_like(x)], -1) @ turn.T), to
            r = back(lambda xy: layer_motion.points(self.tree, name, values, xy) + [dx, dy], b, to)
            return cells.sample(p, b, to, lambda x, y: r[np.clip(np.rint(y).astype(int) - y0, 0, len(r) - 1),
                                                         np.clip(np.rint(x).astype(int) - x0, 0, r.shape[1] - 1)]), to
        pad = cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        if m is not None:
            t = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ m @ np.array([[1, 0, b[0] - 2], [0, 1, b[1] - 2], [0, 0, 1.0]])
            out = cv2.warpPerspective(pad, t, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR)
        else:
            # a bend has no closed way back: carry a grid of small cells over and draw them as triangles
            r = back(lambda xy: layer_motion.points(self.tree, name, values, xy) + [dx, dy], b, (x0, y0, x1, y1),
                     p[..., 3] > 0 if any((self.rows[n].get("motion") or {}).get("beyond") for n in values if n in self.rows) else None)
            out = cv2.remap(pad, r[..., 0] - b[0] + 2, r[..., 1] - b[1] + 2, cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        return out, to

    def cast(self, name, values):
        """Render a cast or reflection according to its recorded motion and receiver."""
        import cv2
        import numpy as np

        run = {n: v for n, v in values.items() if v}
        if not run or not layer_motion.caster_drivers(self.tree, name, run):
            return None
        if self._fits is None:
            self._fits = layer_motion.shadow_fits(self.tree, [l for l in self.by.values() if l.visible], self.movers())
        q = layer_motion.shadow_motion(self.tree, name, run, box=self.box[name], fit=self._fits.get(name))
        if error := q.get("error"):
            self.shadow_errors[name] = error
        if q["mode"] in ("rest", "left") and q["opacity"] == 1:
            return (self.pix[name], self.box[name]) if self.rows[name].get("moved_only") else None
        if q["opacity"] <= 0:
            return self.pix[name] * 0, self.box[name]
        b, p = self.box[name], self.pix[name] * q["opacity"]
        x0, y0, x1, y1 = 0, 0, self.w, self.h
        pad = cv2.copyMakeBorder(p, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
        m = q["matrix"] @ [[1, 0, b[0] - 2], [0, 1, b[1] - 2], [0, 0, 1.0]]
        k = np.array([[0, 0, 1], [b[2] - b[0] + 4, 0, 1], [b[2] - b[0] + 4, b[3] - b[1] + 4, 1], [0, b[3] - b[1] + 4, 1]], float) @ np.asarray(m).T
        if (k[:, 2] > .02).all():  # only the part of the canvas it can reach
            k = k[:, :2] / k[:, 2:]
            x0, y0 = np.clip(np.floor(k.min(0)).astype(int), 0, [self.w - 1, self.h - 1]).tolist()
            x1, y1 = np.maximum(np.clip(np.ceil(k.max(0)).astype(int) + 3, 0, [self.w, self.h]), [x0 + 1, y0 + 1]).tolist()
        out = cv2.warpPerspective(pad, np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        r = q.get("on") or self.rows[name].get("on") or self.rows[name].get("parent")
        if r in self.box and self.rows[r].get("role") not in ("shadow", "reflection"):
            out = self.on(out, [x0, y0, x1, y1], r, values, None)
        return out, [x0, y0, x1, y1]

    def on(self, p, b, receiver, values, shift, *, raw=False):
        """A shadow that has moved lies only where the thing it falls on is."""
        import numpy as np

        pose = (tuple(sorted(values.items())), tuple(sorted((shift or {}).items())))
        if self._pose[0] != pose:
            self._pose = (pose, {})
        key = receiver, raw
        if key not in self._pose[1]:
            render = self._moved if raw else self.moved
            self._pose[1][key] = render(receiver, values, shift)
        r, c = self._pose[1][key]
        m = np.zeros((b[3] - b[1], b[2] - b[0], 1), np.float32)
        x0, y0, x1, y1 = max(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), min(b[3], c[3])
        if x0 < x1 and y0 < y1:
            m[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]] = r[y0 - c[1]:y1 - c[1], x0 - c[0]:x1 - c[0], 3:]
        return p * m

    def behind(self, name):
        """The drawn back of a leaf; what has none is not seen from behind."""
        import numpy as np

        l = self.by.get((self.rows[name].get("faces") or {}).get("back"))
        b = l.bbox() if l is not None else None
        if b is None:
            return np.zeros((1, 1, 4), np.float32), [0, 0, 1, 1]
        c = l.rgba[b[1]:b[3], b[0]:b[2]].astype(np.float32) / 255
        return np.dstack([c[..., :3] * c[..., 3:], c[..., 3]]), b

    def stack(self, values, crop, shift=None, names=None, drop=(), base=None):
        """Premultiplied RGBA of the layers laid over each other inside `crop`, on `base` when given."""
        import numpy as np

        values = layer_motion.tied_values(self.tree, values)
        out = np.zeros((crop[3] - crop[1], crop[2] - crop[0], 4), np.float32) if base is None else base.copy()
        if base is None and self.background is not None:
            out[:] = self.background
        swept = None
        if (values or shift) and any(layer.extra.get("rest_delta") for layer in self.by.values()):
            swept = np.zeros(out.shape[:2], np.float32)
        for n in self.names if names is None else names:
            if n in drop:
                continue
            b = self.box[n]
            linked = self.rows[n].get("role") in ("shadow", "reflection")
            fixed = (n not in self.residuals and not linked and not self.rows[n].get("clip_to")
                     and not self.rows[n].get("seen_of")
                     and not any(values.get(k) for k in self.reached(n)) and self.top(n) not in (shift or {}))
            if fixed:
                roi = [max(crop[0], b[0]), max(crop[1], b[1]), min(crop[2], b[2]), min(crop[3], b[3])]
                if roi[0] >= roi[2] or roi[1] >= roi[3]:
                    continue
                if isinstance(self.pix, _Pixels) and roi != b and n not in self.pix.cache:
                    lay(out, self.pix.crop(n, roi), roi, crop, self.blend[n])
                    continue
            p, b = self.moved(n, values, shift)
            receiver = self.rows[n].get("on") or self.rows[n].get("parent")
            if shift and linked and receiver in self.box:
                p = self.on(p, b, receiver, values, shift)
            if delta := self.by[n].extra.get("rest_delta"):
                x0, y0, x1, y1 = delta["box"]
                u0, v0, u1, v1 = max(x0, crop[0]), max(y0, crop[1]), min(x1, crop[2]), min(y1, crop[3])
                if u1 > u0 and v1 > v0:
                    patch = out[v0-crop[1]:v1-crop[1], u0-crop[0]:u1-crop[0]]
                    active = p[v0-b[1]:v1-b[1], u0-b[0]:u1-b[0], 3] > 0
                    change = delta["pixels"][v0-y0:v1-y0, u0-x0:u1-x0][active] / 255
                    candidate = patch[active, :3] + change
                    expected = p[v0-b[1]:v1-b[1], u0-b[0]:u1-b[0], :3][active]
                    exact = np.abs(candidate - expected).max(axis=1) <= 1 / 255
                    if swept is not None:       # the correction belongs to the still paint, not to what now lies over it
                        over = swept[v0-crop[1]:v1-crop[1], u0-crop[0]:u1-crop[0]][active]
                        candidate = patch[active, :3] + change * (1 - over)[:, None]
                        exact &= over == 0
                    patch[active, :3] = np.where(exact[:, None], expected, np.clip(candidate, 0, patch[active, 3:4]))
                continue
            lay(out, p, b, crop, self.blend[n])
            if swept is not None and not linked and not self.rows[n].get("seen_of"):
                x0, y0, x1, y1 = max(b[0], crop[0]), max(b[1], crop[1]), min(b[2], crop[2]), min(b[3], crop[3])
                if x0 < x1 and y0 < y1:
                    alpha = p[y0-b[1]:y1-b[1], x0-b[0]:x1-b[0], 3]
                    there = swept[y0-crop[1]:y1-crop[1], x0-crop[0]:x1-crop[0]]
                    there[:] = alpha + there * (1 - alpha) if not fixed else there * (1 - alpha)
            if n in self.residuals:
                data = self.residuals[n]
                delta = data["residual"]
                weight = layer_motion.carried_fade(self.tree, n, self.box[n], values, data.get("fade_over"),
                                                    (shift or {}).get(self.top(n), (0, 0)))
                x0, y0, x1, y1 = crop
                u0, v0, u1, v1 = max(0, x0), max(0, y0), min(self.w, x1), min(self.h, y1)
                if weight and u1 > u0 and v1 > v0:
                    patch = out[v0-y0:v1-y0, u0-x0:u1-x0]
                    a = patch[..., 3:]
                    correction = delta[v0:v1, u0:u1] * (weight * self.by[n].opacity / 255)
                    patch[..., :3] = np.clip(patch[..., :3] + a * correction, 0, a)
        return out


def lay(out, p, b, crop, blend="normal"):
    x0, y0, x1, y1 = max(b[0], crop[0]), max(b[1], crop[1]), min(b[2], crop[2]), min(b[3], crop[3])
    if x0 >= x1 or y0 >= y1:
        return
    s = p[y0 - b[1]:y1 - b[1], x0 - b[0]:x1 - b[0]]
    d = out[y0 - crop[1]:y1 - crop[1], x0 - crop[0]:x1 - crop[0]]
    a = s[..., 3:]
    if blend == "multiply":
        d[..., :3] = d[..., :3] * (1 - a) + s[..., :3] * (1 - d[..., 3:]) + d[..., :3] * s[..., :3]
        d[..., 3:] += a * (1 - d[..., 3:])
    elif blend == "add":
        d[:] = (d + s).clip(0, 1)
    elif blend == "screen":
        d += s * (1 - d)
    else:
        d *= 1 - a
        d += s


def edge(b, n=12):
    import numpy as np

    x, y = np.linspace(b[0], b[2], n), np.linspace(b[1], b[3], n)
    return np.concatenate([np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)])


def back(forward, b, to, paint=None):
    """Map of the picture part `to` back to rest coordinates (x, y), far outside where nothing lands. `paint` (bool, the
    box `b`) is of a part whose far end turns apart from what lies beside it: cells without paint, and those pulled apart, lie undermost."""
    import cv2
    import numpy as np

    x0, y0, x1, y1 = to
    cell = max(6, (max(b[2] - b[0], b[3] - b[1])) // 50)
    nx, ny = max(2, (b[2] - b[0]) // cell + 1), max(2, (b[3] - b[1]) // cell + 1)
    g = np.stack(np.meshgrid(np.linspace(b[0] - 1, b[2] + 1, nx), np.linspace(b[1] - 1, b[3] + 1, ny)), -1)
    f = forward(g.reshape(-1, 2)).reshape(g.shape)
    out = np.full((y1 - y0, x1 - x0, 2), -1e4, np.float32)
    cells = [tri for j in range(ny - 1) for i in range(nx - 1)
             for tri in (((j, i), (j, i + 1), (j + 1, i)), ((j + 1, i + 1), (j + 1, i), (j, i + 1)))]
    if paint is not None:
        def rank(tri):
            xs, ys = (g[[k[0] for k in tri], [k[1] for k in tri], n] - b[n] for n in (0, 1))
            held = paint[max(0, int(ys.min())):int(ys.max()) + 2, max(0, int(xs.min())):int(xs.max()) + 2].any()
            pulled = [np.linalg.norm(f[p] - f[q]) / np.linalg.norm(g[p] - g[q]) for p, q in zip(tri, (*tri[1:], tri[0]))]
            return held and .6 <= min(pulled) and max(pulled) <= 1.6

        cells.sort(key=rank)
    for tri in cells:
        d = np.float32([f[k] for k in tri]) - np.float32([x0, y0])
        s = np.float32([g[k] for k in tri])
        u0, v0 = np.maximum(np.floor(d.min(0)).astype(int), 0)
        u1, v1 = np.minimum(np.ceil(d.max(0)).astype(int) + 1, [x1 - x0, y1 - y0])
        e, h = d[1] - d[0], d[2] - d[0]
        if u0 >= u1 or v0 >= v1 or abs(e[0] * h[1] - e[1] * h[0]) < 1e-3:
            continue
        m = cv2.getAffineTransform(d, s)
        vv, uu = np.mgrid[v0:v1, u0:u1]
        q = np.stack([uu, vv, np.ones_like(uu)], -1) @ m.T
        w = np.zeros((v1 - v0, u1 - u0), np.uint8)
        cv2.fillConvexPoly(w, np.rint((d - [u0, v0]) * 16).astype(np.int32), 1, shift=4)
        out[v0:v1, u0:u1][w > 0] = q[w > 0]
    return out


def supply(stack, doc):
    """Add joints and groups from the caller's small json to rows that lack them."""
    for n, j in (doc.get("joints") or {}).items():
        r = stack.rows.get(n)
        if r is None:
            raise ValueError(f"the joints name {n!r}, but the layers are {', '.join(stack.rows)}")
        if r.get("motion"):
            continue
        if j.get("parent"):
            r["parent"] = j["parent"]
        r["joint"] = {"x": j["x"], "y": j["y"], "half": j.get("half", 0), "by": "caller", "sure": 1.0}
        r["motion"] = {"kind": j.get("kind", "turn"), "range": j["range"],
                       **{k: j[k] for k in ("plane", "size", "to", "line") if k in j}}
    for n, g in (doc.get("of") or {}).items():
        stack.rows[n]["of"] = g
        stack.rows.setdefault(g, {"name": g, "role": "object", "of": None, "parent": None})
    return stack


def read(path, joints=None, source=None):
    import numpy as np
    from PIL import Image

    path = Path(path)
    if path.is_dir():
        path = path / "layerset.json"
    ls = layerset.load(path)
    if source is None:
        for n in ("picture.png", "source.png"):
            if (path.parent / n).is_file():
                source = path.parent / n
    if source is not None:
        with Image.open(source) as im:
            source = np.asarray(im.convert("RGBA" if "A" in im.getbands() or "transparency" in im.info else "RGB"))
        if source.shape[:2] != (ls.height, ls.width):
            raise ValueError(f"the source is {source.shape[1]} x {source.shape[0]}, the layers are {ls.width} x {ls.height}")
    s = Stack(ls, None, source)
    return supply(s, json.loads(Path(joints).read_text(encoding="utf-8"))) if joints else s


# -- poses ---------------------------------------------------------------------------------------
def ends(stack, thing, members):
    """[(few words, values, shift)] for one thing: at rest, both ends, more angles for whatever turns right round."""
    mine = stack.joints(members)
    out = [("As in the picture", {}, {})]
    if mine:
        rows = {n: stack.rows[n]["motion"] for n in mine}
        for word, k in (("One end", 0), ("Other end", 1)):
            v = {}
            for n, m in rows.items():
                x = m["range"][k]
                round_ = m["kind"] in ("turn", "swing") and m["range"][1] - m["range"][0] >= 300
                v[n] = min(m["range"][1], max(m["range"][0], 45.0 if k else -30.0)) if round_ else x
            out.append((word, v, {}))
        if any(m["kind"] == "turn" and m["range"][1] - m["range"][0] >= 300 for m in rows.values()):
            out.append(("Turned on", {n: min(m["range"][1], max(m["range"][0], 160.0 if m["kind"] == "turn" and m["range"][1] - m["range"][0] >= 300 else 0.0))
                                  for n, m in rows.items()}, {}))
    else:
        d = FREE * stack.w
        out += [("Moved left", {}, {thing: (-d, 0)}), ("Moved right", {}, {thing: (d, 0)})]
    return out


def around(stack, members, poses, margin=.12, least=220):
    """A crop that holds the thing in all its poses."""
    import numpy as np

    lo, hi = np.array([stack.w, stack.h]), np.zeros(2, int)
    for _, v, s in poses:
        for n in members:
            b = stack.moved(n, v, s)[1]
            if b[2] > b[0]:
                lo, hi = np.minimum(lo, b[:2]), np.maximum(hi, b[2:])
    d = np.maximum((hi - lo) * margin, 12)
    c, r = (lo + hi) / 2, np.maximum((hi - lo) / 2 + d, least / 2)
    lo, hi = np.maximum(c - r, 0).astype(int), np.minimum(c + r, [stack.w, stack.h]).astype(int)
    return [int(lo[0]), int(lo[1]), int(max(hi[0], lo[0] + 8)), int(max(hi[1], lo[1] + 8))]
