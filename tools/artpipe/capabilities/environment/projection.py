"""Equirectangular arrays are top-down with center looking down -Z."""
import numpy as np

FACES = ("px", "nx", "py", "ny", "pz", "nz")


def linear_srgb(rgb):
    """Decode normalized sRGB bytes before changing exposure or integrating light."""
    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)


def cube_faces(image, size):
    h, w = image.shape[:2]
    t = (np.arange(size, dtype=np.float32) + .5) * (2 / size) - 1
    u, v = np.meshgrid(t, t)
    one = np.ones_like(u)
    for name, (x, y, z) in zip(FACES, (
            (one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v),
            (u, -v, one), (-u, -v, -one))):
        # Longitude wraps, latitude clamps at the poles.
        col = (np.arctan2(x, -z) / (2*np.pi) + .5) * w - .5
        row = np.clip((.5 - np.arctan2(y, np.hypot(x, z)) / np.pi) * h - .5, 0, h-1)
        i, j = np.floor(col).astype(int), np.floor(row).astype(int)
        a, b = (col-i)[..., None], (row-j)[..., None]
        top = image[j, i % w] * (1-a) + image[j, (i+1) % w] * a
        j = np.minimum(j+1, h-1)
        bottom = image[j, i % w] * (1-a) + image[j, (i+1) % w] * a
        yield name, top * (1-b) + bottom * b


def directions(width):
    lon = ((np.arange(width) + .5) / width - .5) * (2*np.pi)
    lat = (.5 - (np.arange(width//2)[:, None] + .5) / (width//2)) * np.pi
    y = np.broadcast_to(np.sin(lat), (width//2, width))
    xyz = np.stack([np.sin(lon)*np.cos(lat), y, -np.cos(lon)*np.cos(lat)], axis=-1)
    return xyz.reshape(-1, 3), np.broadcast_to(np.cos(lat), y.shape).ravel()


def references(sky, irradiance_over_pi):
    """Sample what is visible and what a diffuse white surface receives on each axis."""
    axes = {}
    for name, face in cube_faces(sky, 1):
        axes[name] = {"sky": face[0, 0].tolist()}
    for name, face in cube_faces(irradiance_over_pi, 1):
        axes[name]["diffuse"] = face[0, 0].tolist()
    h, w = sky.shape[:2]
    luma = sky @ np.array([.2126, .7152, .0722], dtype=np.float32)
    peak = int(luma.argmax())
    y, x = divmod(peak, w)
    lon = ((x + .5) / w - .5) * 2 * np.pi
    lat = (.5 - (y + .5) / h) * np.pi
    direction = [np.sin(lon)*np.cos(lat), np.sin(lat), -np.cos(lon)*np.cos(lat)]
    return {"color_space": "linear Rec.709", "up": "+Y", "center": "-Z", "axes": axes,
            "sky": "environment.exr", "diffuse": "diffuse.exr",
            "peak_luminance": {"pixel_xy": [x, y], "toward": direction, "rgb": sky[y, x].tolist()},
            "bands": bands(sky)}


BANDS = ((-90, -10), (-10, 0), (0, 10), (10, 30), (30, 90))


def bands(sky):
    """Solid-angle weighted mean sky RGB per elevation range, e.g. a haze color at the horizon."""
    h = sky.shape[0]
    rows = sky.mean(axis=1)
    edge = np.degrees((.5 - np.arange(h + 1) / h) * np.pi)
    out = []
    for low, high in BANDS:
        # Exact solid angle of each row inside the band, so coarse panoramas with
        # no row centre in a 10 degree band still get a value.
        top, bottom = np.clip(edge[:-1], low, high), np.clip(edge[1:], low, high)
        weight = np.sin(np.radians(top)) - np.sin(np.radians(bottom))
        out.append({"degrees": [low, high], "rgb": (rows.T @ weight / weight.sum()).tolist()})
    return out


def twilight(image, elevation):
    """Light the part of an evening sky that the sky model leaves black.

    It counts sunlight that reaches the air directly. With the sun below the horizon the earth's shadow then looks like
    a black hill opposite the sun, while real air there glows from the rest of the sky. On that side no colour channel
    gets darker on the way down from the zenith. Towards the sun, where a column is brighter, this fades out and the
    orange strip stays. Fades in over the first degree below the horizon, where the sun's disc sets."""
    amount = np.clip(-elevation, 0, 1)
    sky = image[:len(image) // 2]
    held = np.maximum.accumulate(sky, axis=0)
    glow = held[-1].sum(axis=1)
    spread = glow.max() - glow.min()
    if not amount or spread <= 0:
        return image
    away = (glow.max() - glow) / spread
    out = image.copy()
    out[:len(sky)] += (amount * away)[None, :, None] * (held - sky)
    return out


def grounded(image, albedo):
    """Fill the lower half with the light a plain matt ground of this reflectance sends back from the sky."""
    rays, weights = directions(image.shape[1])
    above = np.maximum(rays[:, 1], 0) * weights
    light = above @ image.reshape(-1, 3) / above.sum()  # irradiance / pi
    out = image.copy()
    out[len(image) // 2:] = light * albedo
    return out


def diffuse(image, width):
    # Project onto the first three real SH bands. Convolution with clamped
    # cosine divided by pi scales each band by 1, 2/3 and 1/4 respectively.
    def basis(xyz):
        x, y, z = xyz.T
        return np.stack([np.ones_like(x), np.sqrt(3)*x, np.sqrt(3)*y, np.sqrt(3)*z,
                         np.sqrt(15)*x*y, np.sqrt(15)*y*z, np.sqrt(15)*z*x,
                         np.sqrt(15)/2*(x*x-y*y), np.sqrt(5)/2*(3*z*z-1)], axis=1)
    rays, weights = directions(image.shape[1])
    # Least squares preserves constants even on small sampling grids.
    design = basis(rays)
    weighted = design.T * weights
    coeff = np.linalg.solve(weighted @ design, weighted @ image.reshape(-1, 3))
    coeff[1:4] *= 2/3
    coeff[4:] *= .25
    result = basis(directions(width)[0]) @ coeff
    return np.maximum(0, result.reshape(width//2, width, 3))
