"""Build thin hard fittings in the shape folder directly from their drawings."""
import argparse
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from item_profile import front_fitting


def read(path):
    image = cv.imread(str(path), cv.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f"Need an RGBA drawing at {path}")
    return image if image.dtype == np.uint8 else (image//257).astype(np.uint8)


def crop(image, pair=False):
    mask = (image[..., 3] >= 128).astype(np.uint8)
    if not mask.any():
        raise ValueError("No visible silhouette")
    x, y, w, h = cv.boundingRect(mask)
    if pair:
        _, _, stats, _ = cv.connectedComponentsWithStats(mask)
        x, y, w, h, _ = max(stats[1:], key=lambda s: s[4])
    return image[y:y+h, x:x+w]


def measure(folder, row, fitting=False):
    if not fitting and row.get("kind") != "hard":
        return None
    straight = (folder/"_straight/000.png").is_file()
    pair = bool(row.get("pair")) and not straight and not fitting
    def path(a):
        if fitting:
            return folder/f"fitting_{a}.png"
        return folder/"_straight"/f"{a}.png" if straight else folder/f"object_{a}.png"
    if not path("000").exists():
        return None
    front = crop(read(path("000")), pair)
    if not fitting and front_fitting(row):
        return dict(front_px=front.shape[1], side_px=None, plate=True, profile="front-only bevel")
    sides = [crop(read(path(a))) for a in ("090", "270") if path(a).exists()]
    if not sides:
        return None
    # Normalise only for separate canvases. Use the wider side to avoid
    # mistaking a partially occluded profile for a plate.
    w = front.shape[1]
    depth = max(s.shape[1]*front.shape[0]/s.shape[0] if fitting else s.shape[1] for s in sides)
    return dict(front_px=int(w), side_px=float(depth), plate=bool(5*depth < w))


def mesh(front, back, width_mm, relief):
    """Sample a solid with a shallow crown, two bevels and raised enamel."""
    from skimage.measure import marching_cubes
    import trimesh
    from scipy.ndimage import distance_transform_edt
    if not 0 < width_mm < 2000:
        raise ValueError("Expected a positive fitting width under two metres")
    pitch = max(width_mm/224, front.shape[0]/front.shape[1]*width_mm/320, .12)
    size = np.maximum(2, np.rint(np.array(front.shape[1::-1])*width_mm/front.shape[1]/pitch)).astype(int)
    def resize(im):
        return np.pad(cv.resize(im, tuple(size), interpolation=cv.INTER_AREA), ((3,3),(3,3),(0,0)))
    a = resize(front)
    b = resize(back)[:, ::-1]
    mask = cv.GaussianBlur(a[..., 3], (5, 5), .8) >= 128
    distance = (distance_transform_edt(mask)-distance_transform_edt(~mask))*pitch
    y, x = np.indices(mask.shape)
    radius = ((x-x.mean())/size[0])**2 + ((y-y.mean())/size[1])**2
    rise = .45*np.clip(1-4*radius, 0, 1)
    inset = np.clip(.7-distance+.5*pitch, 0, .55)
    top = 2.25 + rise - inset
    if relief is not None:
        paint = np.pad(cv.resize(relief.astype(np.float32), tuple(size), interpolation=cv.INTER_AREA), 3)
        top += cv.GaussianBlur(paint, (0, 0), .6)
    z = np.arange(-3, 4.5+pitch, pitch, dtype=np.float32)[:, None, None]
    field = np.minimum(distance, np.minimum(z+2.25-inset, top-z))
    points, faces, _, _ = marching_cubes(field.astype(np.float32), 0., allow_degenerate=False)
    zz, yy, xx = points.T
    ix = np.rint(xx).astype(int)
    iy = np.rint(yy).astype(int)
    height = zz*pitch-3
    colors = []
    for image in (a, b):
        nearest = distance_transform_edt(image[..., 3]<128, return_distances=False, return_indices=True)
        colors.append(image[tuple(nearest[:, iy, ix])][:, 2::-1])
    rgb = np.where((height > 1.5)[:, None], colors[0], colors[1])
    xyz = np.column_stack(((xx-x.mean())*pitch, (y.mean()-yy)*pitch, height))
    # glTF vertex colours are linear, while PNG drawings are sRGB.
    rgb = np.rint(255*(rgb.astype(float)/255)**2.2).astype(np.uint8)
    result = trimesh.Trimesh(xyz/1000, faces, vertex_colors=rgb, process=False)
    if result.volume < 0:
        result.invert()
    if not result.is_volume:
        raise ValueError("The plate has an open edge")
    return result


def build(root, row, dest, fitting=False, width_mm=None):
    folder = root/"2-layers"/row["id"]
    info = measure(folder, row, fitting)
    if not info or not info["plate"]:
        return None
    if width_mm is None:
        if fitting:
            width_mm = json.loads((folder/"line.json").read_text())["fitting"]["width_mm"]
        else:
            camera = json.loads((root/"1-sheet/camera.json").read_text())
            placed = crop(read(folder/"object_000.png"), bool(row.get("pair")))
            width_mm = placed.shape[1]*1000*camera["distance_m"]/camera["views"]["0"]["focal_pixels"]
    def drawing(angle):
        path = folder/"_large"/f"{angle}.png"
        if fitting:
            path = folder/f"fitting_{angle}.png"
        elif (folder/"_straight/000.png").is_file():
            path = folder/"_straight"/f"{angle}.png"
        elif not path.exists():
            path = folder/f"object_{angle}.png"
        return crop(read(path), bool(row.get("pair")) and path.parent == folder and not fitting)
    front = drawing("000")
    if not fitting and not front_fitting(row) and (folder/"object_180.png").exists():
        back = drawing("180")
    else:
        back = front[:, ::-1].copy()
        back[..., :3] = np.median(front[front[..., 3]>=128, :3], axis=0)
    relief = None
    if not fitting and (folder/"material_enamel_000.png").is_file():
        from item_materials import split
        relief = split(front, ["metal", "enamel"])["enamel"]
    parts = json.loads((folder/"line.json").read_text())["fitting"].get("plates") if fitting else None
    if parts:
        import trimesh
        combined = []
        reference = read(folder/"fitting_000.png")
        x, y, w, h = cv.boundingRect((reference[..., 3]>=128).astype("uint8"))
        mm = width_mm/w
        for part in parts:
            material = part["material"]
            if not material.isidentifier():
                raise ValueError("Expected a material name")
            image = read(folder/f"fitting_{material}.png")
            if image.shape != reference.shape:
                raise ValueError("Fitting plates must share a canvas")
            i, j, u, v = cv.boundingRect((image[..., 3]>=128).astype("uint8"))
            patch = crop(image)
            plain = patch[:, ::-1].copy()
            plain[..., :3] = np.median(patch[patch[..., 3]>=128, :3], axis=0)
            solid = mesh(patch, plain, u*mm, None)
            solid.apply_translation(np.array([(i-x+(u-w)/2)*mm, (y-j+(h-v)/2)*mm,
                                              float(part.get("offset_mm", 0))])/1000)
            combined.append(solid)
        plate = trimesh.util.concatenate(combined)
        info["plates"] = parts
    else:
        plate = mesh(front, back, width_mm, relief)
    dest.mkdir(exist_ok=True, parents=True)
    info.update(method="plate", width_mm=width_mm, thickness_mm=4.5, frame="metres, +Y up, +Z front",
                faces=len(plate.faces), bounds=plate.bounds.tolist())
    glb = plate.export(file_type="glb")
    for name in ("color.glb", "surface.glb", "painted.glb"):
        (dest/name).write_bytes(glb)
    (dest/"shape.json").write_text(json.dumps(info, indent=2)+"\n")
    return info


if __name__ == "__main__":
    from item_materials import inventory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("layer")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--fitting", action="store_true")
    args = parser.parse_args()
    output = args.dest or args.root/"6-objects"/args.layer/("_fitting" if args.fitting else "_shape")
    from owned_paths import component, unused
    component(args.layer)
    unused(*(output / name for name in ("color.glb", "surface.glb", "painted.glb", "shape.json")))
    print(json.dumps(build(args.root, inventory(args.root, args.layer), output,
                           args.fitting)))
