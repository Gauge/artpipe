"""A block toy with one UV atlas and four transparent views of a second colour scheme."""

import numpy as np
from PIL import Image
import trimesh


def toy_figure(options, r, out):
    from trimesh.visual.material import PBRMaterial

    # Each box has six separate UV islands, one per face.
    arm = r.uniform(.18, .28)
    blocks = [((0, .86, 0), (.42, .36, .38)), ((0, .33, 0), (.55, .7, .32))]
    for side in (-1, 1):
        blocks.extend([((side * (.275 + arm / 2), .36, 0), (arm, .61, .23)),
                       ((side * .15, -.42, 0), (.24, .8, .29))])
    vertices, charts = [], []
    atlas = np.zeros((384, 384, 3), np.uint8)
    for row, (center, size) in enumerate(blocks):
        box = trimesh.creation.box(size)
        vertices.extend(box.triangles + center)
        for col, pair in enumerate(box.facets):
            points = box.triangles[pair]
            axis = np.ptp(points.reshape(-1, 3), axis=0) > 0
            uv = (points / size)[..., axis] * .88 + .5
            charts.extend((12 * row + face, (chart + [col, row]) / 6) for face, chart in zip(pair, uv))
        atlas[row * 64:(row + 1) * 64] = [r.randint(55, 215) for _ in range(3)]
    toy = trimesh.Trimesh(np.vstack(vertices), np.arange(len(vertices) * 3).reshape(-1, 3), process=False)
    uv = np.vstack([chart for _, chart in sorted(charts, key=lambda x: x[0])])
    toy.visual = trimesh.visual.TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=Image.fromarray(atlas)))
    path = out / "figure.glb"
    toy.export(path)
    return path


def toy_view(options, r, out):
    from capabilities.charpaint.projection import Surface
    from capabilities.retexture import mesh

    model = mesh.load(options["on"])
    part, = model.parts
    picture = mesh.picture(model, part.material)[0]
    view = Surface(part)
    _, mask, face, bary = view.project(options["angle"], 512)
    image = np.zeros((512, 512, 4), np.uint8)
    view.draw(picture[:, :, [1, 2, 0, 3]], image, mask, face, bary)
    path = out / "view.png"
    Image.fromarray(image).save(path)
    return path
