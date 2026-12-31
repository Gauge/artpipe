"""Plant one fault at a time in the true layers of a known scene and see whether `layer_check` finds it.

plant.py SCENE_DIR [--picks 3] [--seed 1] [--json OUT]

Also counts how many findings the untouched layers give. A fault counts as caught when the check it is meant for
names the layer it was planted in (or, for whole-picture checks, points at the place).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "tools/artpipe")]
import layer_check as lc  # noqa: E402
import layer_move as lm  # noqa: E402


class Bench:
    def __init__(self, folder, seed=1):
        self.s = lm.read(folder)
        self.rng = np.random.default_rng(seed)
        self.solid = [n for n in self.s.names if self.s.blend[n] == "normal"]
        self.loose = [n for n in self.solid if self.s.rows[n].get("role") != "scene"]

    def fresh(self, name, rgba=None, rows=None, order=None):
        """A copy of the stack with one layer, some rows or the order changed."""
        s = copy.copy(self.s)
        s.pix, s.box, s.by, s.rows, s.names = dict(s.pix), dict(s.box), dict(s.by), copy.deepcopy(s.rows), list(order or s.names)
        s._rest = s._seen = None
        if rgba is not None:
            l = s.by[name].copy(rgba=rgba)
            s.by[name] = l
            b = l.bbox()
            c = rgba[b[1]:b[3], b[0]:b[2]].astype(np.float32) / 255
            s.box[name], s.pix[name] = b, np.dstack([c[..., :3] * c[..., 3:], c[..., 3:]])
        for n, v in (rows or {}).items():
            s.rows[n].update(v)
        s.tree = {**s.tree, "parts": list(s.rows.values())}
        return s

    def rgba(self, n):
        return self.s.by[n].rgba.copy()

    def made(self, n):
        m = np.zeros((self.s.h, self.s.w), bool)
        x0, y0, x1, y1 = self.s.box[n]
        m[y0:y1, x0:x1] = self.s.made(n)
        return m

    def seen(self, n):
        m = np.zeros((self.s.h, self.s.w), np.float32)
        x0, y0, x1, y1 = self.s.box[n]
        m[y0:y1, x0:x1] = self.s.seen(n)
        return m

    # each returns [(layer, changed stack)] candidates, best first
    def hidden_parts(self, least=1500):  # the built-in dark backdrop shows next to nothing
        # a part of which the picture shows next to nothing has no cut to look at
        r = [(int(self.made(n).sum()), n) for n in self.solid if (self.seen(n) > .9).sum() > 600]
        return [n for k, n in sorted(r, reverse=True) if k > least]

    def rest(self):
        for n in self.loose:
            if self.seen(n).sum() > 1500:
                yield n, self.fresh(n, np.roll(self.rgba(n), 1, 1))

    def owners(self):
        """A piece of the picture that nobody has: cut through every layer."""
        for n in self.loose:
            m = self.seen(n) > .9
            if m.sum() < 1500:
                continue
            s = self.fresh(n)
            for k in s.names:
                x0, y0, x1, y1 = s.box[k]
                s.pix[k] = s.pix[k] * (~m[y0:y1, x0:x1])[..., None]
            yield n, s

    def left(self):
        """The cover painted into what was hidden behind it."""
        for n in self.hidden_parts():
            m = self.made(n)
            c = self.rgba(n)
            pic = np.rint(self.s.rest()[..., :3] * 255).astype(np.uint8)
            k = m & (ndimage.uniform_filter(m.astype(np.float32), 15) > .8)
            if k.sum() < 800:
                continue
            c[k, :3] = pic[k]
            yield n, self.fresh(n, c)

    def rim(self):
        for n in self.loose:
            c = self.rgba(n)
            a = c[..., 3] > 127
            d = ndimage.distance_transform_edt(~a)
            ring = (d > 0) & (d <= 2)
            if (self.seen(n) > .9).sum() < 2500 or ring.sum() < 200:
                continue
            behind = self.s.stack({}, [0, 0, self.s.w, self.s.h], names=self.s.names[:self.s.names.index(n)])
            c[ring] = np.dstack([np.rint(behind[..., :3] * 255), np.full(ring.shape, 255)])[ring]
            yield n, self.fresh(n, c)

    def scraps(self):
        for n in self.loose:
            c = self.rgba(n)
            a = c[..., 3] > 0
            d = ndimage.distance_transform_edt(~a)
            spots = np.argwhere((d > 14) & (d < 60) & (self.s.rest()[..., 3] > .9))
            if len(spots) < 50 or (self.seen(n) > .9).sum() < 1500:
                continue
            pic = self.s.rest()
            for y, x in spots[self.rng.choice(len(spots), 6, False)]:
                q = (slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 3))
                c[q] = np.dstack([np.rint(pic[q][..., :3] * 255), np.full(pic[q].shape[:2], 255)])
            yield n, self.fresh(n, c)

    def hollow(self):
        """Only the lines stay in the layer; the filling goes to the one behind."""
        for n in self.loose:
            c = self.rgba(n)
            a = c[..., 3] > 127
            i = self.s.names.index(n)
            if (self.seen(n) > .9).sum() < 4000 or not i:
                continue
            d = ndimage.distance_transform_edt(np.pad(a, 1))[1:-1, 1:-1]
            fill = d > 3
            if fill.sum() < .5 * a.sum():
                continue
            k = next(m for m in self.s.names[:i][::-1] if self.s.blend[m] == "normal")
            b = self.rgba(k)
            b[fill] = c[fill]
            z = self.s.by[k].depth.copy()
            z[fill] = self.s.by[n].depth[fill]
            c[fill] = 0
            s = self.fresh(n, c)
            t = self.fresh(k, b)
            s.by[k], s.box[k], s.pix[k] = t.by[k], t.box[k], t.pix[k]
            s.by[k].depth = z
            yield n, s

    def order(self):
        for i, n in enumerate(self.s.names):
            if n not in self.loose:
                continue
            for m in self.s.names[:i]:
                if self.s.blend[m] != "normal":
                    continue
                a, b = self.s.box[n], self.s.box[m]
                u = [max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]
                if u[0] >= u[2] or u[1] >= u[3]:
                    continue
                pa = self.s.pix[n][u[1] - a[1]:u[3] - a[1], u[0] - a[0]:u[2] - a[0], 3] > .5
                pb = self.s.pix[m][u[1] - b[1]:u[3] - b[1], u[0] - b[0]:u[2] - b[0], 3] > .5
                if (pa & pb).sum() < 800 or self.s.rows[m].get("role") == "scene":
                    continue
                o = [k for k in self.s.names if k != m]
                o.insert(o.index(n) + 1, m)
                yield m, self.fresh(m, order=o)
                break

    def seam(self):
        for n in self.hidden_parts():
            c = self.rgba(n)
            k = self.made(n)
            c[k, :3] = np.clip(c[k, :3] * .82 + 6, 0, 255)
            yield n, self.fresh(n, c)

    def cut(self):
        """No paint under the cover at all."""
        for n in self.hidden_parts():
            if n not in self.loose:
                continue
            c = self.rgba(n)
            c[self.made(n)] = 0
            yield n, self.fresh(n, c)

    def holes(self):
        """Magenta shows: the scenery behind is painted only 2 px under what covers it."""
        back = [n for n in self.solid if n not in self.loose]
        s = self.fresh(back[0])
        for n in back:
            x0, y0, x1, y1 = s.box[n]
            keep = ndimage.binary_dilation(self.s.seen(n) > .02, iterations=2)
            s.pix[n] = s.pix[n] * keep[..., None]
        s._rest = None
        for t, m in s.things().items():
            if not s.still(t, m) and sum((self.seen(k) > .9).sum() for k in m if k in self.solid) > 2500:
                yield t, s

    def gap(self):
        for n in self.loose:
            r = self.s.rows[n]
            j, p = r.get("joint"), r.get("parent")
            if not j or not r.get("motion") or r["motion"]["kind"] not in ("turn", "swing") or j.get("half", 0) < 4 or p not in self.s.box:
                continue
            # a butt joint: each piece ends at the line through the joint
            yy, xx = np.mgrid[:self.s.h, :self.s.w]
            c, q = self.rgba(n), self.rgba(p)
            a, u = c[..., 3] > 127, q[..., 3] > 127
            d = np.array([yy[a].mean() - j["y"], xx[a].mean() - j["x"]])
            side = (yy - j["y"]) * d[0] + (xx - j["x"]) * d[1] > 0
            near = np.hypot(yy - j["y"], xx - j["x"]) < 2.2 * j["half"]
            c[near & ~side & u] = 0
            q[near & side & a] = 0
            if (c[..., 3] > 127).sum() > 100 and q[..., 3].any():
                s, w = self.fresh(n, c), self.fresh(p, q)
                s.by[p], s.box[p], s.pix[p] = w.by[p], w.box[p], w.pix[p]
                yield n, s

    def axis(self):
        for n in self.loose:
            if not self.s.rows[n].get("twins"):
                continue
            k = next((q for q in reversed(self.s.chain(n)) if self.s.rows[q].get("motion")), None)
            if not k:
                continue
            j = self.s.rows[k]["joint"]
            size = max(self.s.box[n][2] - self.s.box[n][0], self.s.box[n][3] - self.s.box[n][1])
            yield n, self.fresh(n, rows={k: {"joint": {**j, "x": j["x"] + .05 * 2 * size}}})

    def tree(self):
        for n in self.loose:
            r = self.s.rows[n]
            if r.get("parent") not in self.s.box or not r.get("motion"):
                continue
            a = self.s.box[n]
            far = [k for k in self.loose if k != n and n not in self.s.chain(k) and (self.s.box[k][0] > a[2] + 12 or self.s.box[k][2] < a[0] - 12 or self.s.box[k][1] > a[3] + 12
                                                                                   or self.s.box[k][3] < a[1] - 12)]
            if far:
                yield n, self.fresh(n, rows={n: {"parent": far[self.rng.integers(len(far))]}})

    def sides(self):
        for n in self.loose:
            r = self.s.rows[n]
            if r.get("side") and any(self.s.rows[k].get("side") for k in self.s.chain(n)[:-1]):
                yield n, self.fresh(n, rows={n: {"side": {"l": "r", "r": "l"}[r["side"]]}})

    def paint(self):
        """A stranger: another part of the picture stamped into the hidden place."""
        for n in self.hidden_parts(4000):
            m = self.made(n)
            lab, k = ndimage.label(m)
            i = np.bincount(lab.ravel())[1:].argmax() + 1
            y0, x0, y1, x1 = *np.argwhere(lab == i).min(0), *np.argwhere(lab == i).max(0)
            c = self.rgba(n)
            pic = np.rint(self.s.rest()[..., :3] * 255).astype(np.uint8)
            dy, dx = self.rng.integers(self.s.h // 4, self.s.h // 2), self.rng.integers(self.s.w // 4, self.s.w // 2)
            q = np.roll(pic, (dy, dx), (0, 1))
            c[lab == i, :3] = q[lab == i]
            yield n, self.fresh(n, c)


def one(check, s, n, deep=None):
    """Value of one check for one layer."""
    if check in ("rest", "owners"):
        r = lc.whole(s)
        return next((x["value"] for x in r if x["check"] == check), 0)
    if check == "holes":
        return lc.holes(s, n, s.things()[n])[0]
    if check in ("order", "hollow"):
        return getattr(lc, check)(s, n, {k: lc.depth_of(s, k) for k in s.names if s.blend[k] == "normal"})[0]
    return getattr(lc, {"axis": "twins"}.get(check, check))(s, n)[0]


def run(folder, picks=3, seed=1, only=None):
    b = Bench(folder, seed)
    out = {"scene": Path(folder).name, "true": [], "planted": []}
    rows = lc.numbers(b.s)
    for r in rows:
        out["true"].append({k: r[k] for k in ("check", "name", "value", "limit")})
    for check in [c for c in lc.LIMITS if hasattr(b, c) and (not only or c in only)]:
        got = []
        for n, s in getattr(b, check)():
            got.append({"check": check, "name": n, "value": round(float(one(check, s, n)), 4), "before": next((r["value"] for r in rows if r["check"] == check and r["name"] in (n, None)), None)})
            if len(got) == picks:
                break
        out["planted"] += got
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("scene")
    a.add_argument("--picks", type=int, default=3)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--only", default="")
    a.add_argument("--json")
    a = a.parse_args()
    got = run(a.scene, a.picks, a.seed, set(filter(None, a.only.split(","))))
    if a.json:
        Path(a.json).write_text(json.dumps(got, indent=1) + "\n")
    for c, lim in lc.LIMITS.items():
        t = sorted((r["value"] for r in got["true"] if r["check"] == c), reverse=True)
        p = [(r["name"], r["value"]) for r in got["planted"] if r["check"] == c]
        print(f"{c:7} limit {lim:<7} true over {sum(v > lim for v in t)}/{len(t)} top {t[:4]}   planted caught {sum(v > lim for _, v in p)}/{len(p)} {p}")


if __name__ == "__main__":
    main()
