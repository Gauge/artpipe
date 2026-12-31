"""One laced boot of a pair from four sides, and a cuff whose ends are closed by mistake."""

import numpy as np
import trimesh
from PIL import Image, ImageDraw


def boot_view(options, r, out):
    """The same boots for every side, because the colours come from the report's own seed word."""
    side = options["side"]
    leather, sole = options.get("leather", "#6b4630"), "#2b2420"
    im = Image.new("RGBA", (1000, 1000))
    d = ImageDraw.Draw(im)

    def boot(x, toe):
        """toe: -1 left, 1 right, 0 seen along the foot."""
        d.rounded_rectangle((x - 85, 120, x + 85, 820), 30, fill=leather)
        if toe:
            d.rounded_rectangle(
                (
                    min(x - 85 * toe, x + 250 * toe),
                    660,
                    max(x - 85 * toe, x + 250 * toe),
                    820,
                ),
                60,
                fill=leather,
            )
            d.rectangle(
                (
                    min(x - 85 * toe, x + 250 * toe),
                    800,
                    max(x - 85 * toe, x + 250 * toe),
                    850,
                ),
                fill=sole,
            )
        else:
            d.rectangle((x - 95, 800, x + 95, 850), fill=sole)
        d.rectangle((x - 85, 120, x + 85, 170), fill="#a98159")

    if side in ("front", "back"):
        for x in (330, 670):
            boot(x, 0)
            if side == "front":
                for y in range(230, 640, 70):
                    d.line((x - 40, y, x + 40, y + 45), fill="#e6d6b8", width=9)
                    d.line((x + 40, y, x - 40, y + 45), fill="#e6d6b8", width=9)
    else:
        boot(500, -1 if side == "left" else 1)
    path = out / f"{side}.png"
    im.save(path)
    return path


def closed_cuff(options, r, out):
    """A cuff in metres that a shape model has filled: a solid block, narrower at the wrist."""
    rows, around, high = 14, 48, r.uniform(0.12, 0.2)
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    points = [[0, 0, 0], [0, high, 0]]
    for k in range(rows + 1):
        radius = 0.034 + 0.012 * k / rows + 0.002 * (k in (0, rows))
        points += [
            [radius * np.cos(a), high * k / rows, radius * 0.85 * np.sin(a)]
            for a in turn
        ]
    faces = []
    for k in range(rows):
        for i in range(around):
            a, b = 2 + k * around + i, 2 + k * around + (i + 1) % around
            faces += [[a, a + around, b], [b, a + around, b + around]]
    for i in range(around):
        j = (i + 1) % around
        faces += [[0, 2 + i, 2 + j], [1, 2 + rows * around + j, 2 + rows * around + i]]
    mesh = trimesh.Trimesh(points, faces, process=False)
    uv = np.c_[
        (np.arctan2(mesh.vertices[:, 2], mesh.vertices[:, 0]) / 2 / np.pi) % 1,
        mesh.vertices[:, 1] / high,
    ]
    skin = Image.new("RGB", (256, 128), tuple(r.randint(70, 190) for _ in range(3)))
    for y in (10, 116):
        ImageDraw.Draw(skin).line((0, y, 256, y), fill=(225, 200, 150), width=4)
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=skin)
    )
    path = out / "cuff.glb"
    mesh.export(path)
    return path
