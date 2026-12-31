"""Procedural ground-truth reference sets: an ellipsoid figure rendered orthographically.

Every view, element mask and removal image is exact, so a set is consistent by construction.
The figure has paired tails and sleeves, a front tie, a two-loop back bow, a skirt and boots,
in flat two-tone shading with the light fixed to the camera. Proportions are options.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

VIEWS = (("front", 0), ("three_quarter", 45), ("side", 90), ("back_three_quarter", 135), ("back", 180))
BG = (200, 200, 200)


def _rot(axis):
    """Rotation whose third column is the unit vector `axis`."""
    z = np.asarray(axis, float)
    z /= np.linalg.norm(z)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(t, z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def capsule(a, b, r, r2=None):
    """An ellipsoid spanning a..b with radius r (second radius r2 across)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return dict(c=(a + b) / 2, radii=(r, r2 or r, np.linalg.norm(b - a) / 2 + r * 0.3), R=_rot(b - a))


def blob(c, radii):
    return dict(c=np.asarray(c, float), radii=radii, R=np.eye(3))


def figure(height=1.6, tail=1.0, sleeve=1.0, skirt=1.0, head=1.0, hue=0):
    """Element name -> (colour, primitives). Sizes scale with height; options stretch parts."""
    k = height / 1.6
    hz = 1.38 * k
    hr = 0.12 * k * head
    palettes = [((70, 190, 190), (40, 40, 50), (200, 40, 70), (230, 230, 235)),
                ((200, 120, 60), (60, 70, 130), (40, 140, 70), (245, 240, 220)),
                ((150, 90, 200), (30, 30, 30), (230, 190, 40), (220, 230, 240))]
    hair, dark, accent, cloth = palettes[hue % len(palettes)]
    skin = (245, 214, 190)
    tails = {}
    for side, sx in (("left", 1), ("right", -1)):
        pts = [(0.13 * sx * k, 0.04 * k, hz + 0.07 * k)]
        for i in range(1, 5):
            f = i / 4
            pts.append(((0.13 + 0.09 * f) * sx * k, (0.04 + 0.03 * f) * k, hz + 0.07 * k - 0.68 * k * tail * f))
        tails[side] = [capsule(pts[i], pts[i + 1], 0.055 * k * (1 - 0.12 * i)) for i in range(4)]
    sleeves, hands = {}, []
    for side, sx in (("left", 1), ("right", -1)):
        sh = np.array([0.17 * sx, 0, 1.12]) * k
        end = sh + np.array([0.15 * sx, 0, -0.30]) * k * sleeve
        sleeves[side] = [capsule(sh, end, 0.05 * k)]
        hands.append(blob(end + np.array([0.03 * sx, 0, -0.06]) * k, (0.035 * k, 0.03 * k, 0.05 * k)))
    els = {
        "body": (skin, [blob((0, 0, hz), (hr, hr, hr * 1.05)),
                        capsule((0.09 * k, 0, 0.62 * k), (0.09 * k, 0, 0.12 * k), 0.05 * k),
                        capsule((-0.09 * k, 0, 0.62 * k), (-0.09 * k, 0, 0.12 * k), 0.05 * k),
                        blob((0, 0, 1.2 * k), (0.05 * k, 0.05 * k, 0.07 * k))] + hands),
        "boot_left": (dark, [blob((0.09 * k, -0.02 * k, 0.07 * k), (0.055 * k, 0.09 * k, 0.075 * k))]),
        "boot_right": (dark, [blob((-0.09 * k, -0.02 * k, 0.07 * k), (0.055 * k, 0.09 * k, 0.075 * k))]),
        "skirt": (dark, [blob((0, 0, 0.74 * k), (0.21 * k * skirt, 0.17 * k * skirt, 0.13 * k * skirt))]),
        "top": (cloth, [blob((0, 0, 0.95 * k), (0.15 * k, 0.1 * k, 0.22 * k))]),
        "tie": (accent, [blob((0, -0.1 * k, 0.97 * k), (0.026 * k, 0.014 * k, 0.1 * k))]),
        "bow": (accent, [blob((0.055 * k, 0.105 * k, 1.03 * k), (0.05 * k, 0.016 * k, 0.034 * k)),
                         blob((-0.055 * k, 0.105 * k, 1.03 * k), (0.05 * k, 0.016 * k, 0.034 * k))]),
        "hair": (hair, [blob((0, 0.035 * k, hz + 0.04 * k), (hr * 1.1, hr * 1.12, hr * 1.02))]),
        "tail_left": (hair, tails["left"]),
        "tail_right": (hair, tails["right"]),
        "sleeve_left": (cloth, sleeves["left"]),
        "sleeve_right": (cloth, sleeves["right"]),
    }
    return els


def render(els, yaw, size=(832, 1216), height_px=1046, ground=1155, height=1.6, ss=2, skip=()):
    """Return (rgb uint8, labels int) for one view. Labels index sorted element names + 1."""
    w, h = size
    W, H = w * ss, h * ss
    scale = height_px / height * ss
    t = math.radians(yaw)
    right = np.array([math.cos(t), math.sin(t), 0])
    cam = np.array([math.sin(t), -math.cos(t), 0])
    up = np.array([0, 0, 1.0])
    u = (np.arange(W) + 0.5 - W / 2) / scale
    z = (ground * ss - (np.arange(H) + 0.5)) / scale
    U, Z = np.meshgrid(u, z)
    origin = U[..., None] * right + Z[..., None] * up + cam * 10
    d = -cam
    names = sorted(els)
    best = np.full((H, W), np.inf)
    lab = np.zeros((H, W), np.int16)
    normal = np.zeros((H, W, 3))
    for k, name in enumerate(names):
        if name in skip:
            continue
        for p in els[name][1]:
            # Only the pixels inside the primitive's projected bounding box.
            reach = max(p["radii"])
            cu, cz = p["c"] @ right, p["c"][2]
            c0 = max(0, int((cu - reach) * scale + W / 2) - 1)
            c1 = min(W, int((cu + reach) * scale + W / 2) + 2)
            r0 = max(0, int(ground * ss - (cz + reach) * scale) - 1)
            r1 = min(H, int(ground * ss - (cz - reach) * scale) + 2)
            if c0 >= c1 or r0 >= r1:
                continue
            win = (slice(r0, r1), slice(c0, c1))
            A = p["R"] @ np.diag(1 / np.asarray(p["radii"], float) ** 2) @ p["R"].T
            o = origin[win] - p["c"]
            oA = o @ A
            a = d @ A @ d
            b = 2 * (oA @ d)
            c = (oA * o).sum(-1) - 1
            disc = b * b - 4 * a * c
            hit = disc >= 0
            tt = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
            closer = hit & (tt < best[win])
            best[win] = np.where(closer, tt, best[win])
            lab[win] = np.where(closer, k + 1, lab[win])
            pt = o + np.where(closer, tt, 0)[..., None] * d
            normal[win] = np.where(closer[..., None], pt @ A, normal[win])
    nn = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    light = -0.45 * right + 0.6 * up + 0.66 * cam
    light /= np.linalg.norm(light)
    shade = np.where((nn @ light) > 0.15, 1.0, 0.72)
    cols = np.array([BG] + [els[n][0] for n in names], float)
    rgb = cols[lab] * np.where(lab[..., None] > 0, shade[..., None], 1.0)
    rgb = rgb.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    # Majority label per output pixel.
    blocks = lab.reshape(h, ss, w, ss).transpose(0, 2, 1, 3).reshape(h, w, ss * ss)
    counts = np.stack([(blocks == i).sum(-1) for i in range(len(names) + 1)], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), counts.argmax(-1).astype(np.int16), names


def write_set(out, size=(832, 1216), views=VIEWS, removals=True, **shape):
    """Render a set and write views/, masks/, removed/ and inventory.json.

    `removals` is True for every element, False for none, or a list of element names."""
    out = Path(out)
    els = figure(**shape)
    names = sorted(els)
    hpx = round(size[1] * 1046 / 1216)
    ground = round(size[1] * 1155 / 1216)
    layer = {"body": 0, "boot_left": 1, "boot_right": 1, "skirt": 2, "top": 3, "tie": 4, "sleeve_left": 4,
             "sleeve_right": 4, "bow": 5, "tail_left": 6, "tail_right": 6, "hair": 7}
    elements = {n: {"id": n, "type": "hair" if "tail" in n or n == "hair" else ("body" if n == "body" else "garment"),
                    "side": "left" if n.endswith("_left") else ("right" if n.endswith("_right") else "center"),
                    "layer": layer.get(n, 3), "canonical": f"{n.replace('_', ' ')}", "views": {}} for n in names}
    elements["bow"]["canonical"] = "two-loop bow at the middle of the back"
    vlist = []
    for name, yaw in views:
        rgb, lab, _ = render(els, yaw, size, hpx, ground, shape.get("height", 1.6))
        p = out / "views" / f"{name}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(p)
        vlist.append({"id": name, "image": f"views/{name}.png", "yaw": yaw})
        for k, n in enumerate(names):
            m = lab == k + 1
            mp = out / "masks" / name / f"{n}.png"
            mp.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.astype(np.uint8) * 255).save(mp)
            entry = {"visible": bool(m.any()), "mask": f"masks/{name}/{n}.png"}
            if n != "body" and (removals is True or (removals and n in removals)):
                rr, _, _ = render(els, yaw, size, hpx, ground, shape.get("height", 1.6), skip=(n,))
                rp = out / "removed" / name / f"{n}_removed.png"
                rp.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rr).save(rp)
                entry["removed"] = f"removed/{name}/{n}_removed.png"
            elements[n]["views"][name] = entry
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        for base in ("tail", "sleeve", "boot"):
            elements[f"{base}_{side}"]["pair"] = f"{base}_{other}"
            elements[f"{base}_{side}"]["pair_differs"] = None
    doc = {"schema": "artpipe.char3d.inventory/1", "character": out.name, "views": vlist,
           "elements": list(elements.values()), "shape": shape}
    (out / "inventory.json").write_text(json.dumps(doc, indent=1) + "\n")
    return out / "inventory.json"


SHAPES = {
    "doll-a": dict(),
    "doll-b": dict(height=1.45, tail=1.15, sleeve=0.9, skirt=1.2, head=1.25, hue=1),
    "doll-c": dict(height=1.7, tail=0.8, sleeve=1.1, skirt=0.9, head=0.9, hue=2),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="folder; one subfolder per shape")
    ap.add_argument("--size", default="832x1216")
    ap.add_argument("--no-removals", action="store_true")
    args = ap.parse_args(argv)
    size = tuple(int(x) for x in args.size.split("x"))
    for name, shape in SHAPES.items():
        print(write_set(Path(args.out) / name, size, removals=not args.no_removals, **shape))


if __name__ == "__main__":
    main()
