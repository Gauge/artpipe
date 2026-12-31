"""A plain grey adult in the shared base layout: skin, eyeballs, teeth and tongue with bones and weights."""

import numpy as np


def plain_figure(options, r, out):
    from capabilities.charbase import body as posed, dummy
    from capabilities.charrig import export, figure
    from capabilities.charrig.skeleton import Body

    shared = figure.base()
    shape = {
        k: r.uniform(low, high)
        for k, low, high in (
            ("gender", 0, 1),
            ("muscle", 0.4, 0.7),
            ("weight", 0.4, 0.6),
            ("proportions", 0.5, 0.8),
        )
    }
    figure_ = posed.Body(
        shared, {**shape, "age": r.uniform(0.5, 0.7)}, {}, r.uniform(1.62, 1.85)
    )
    whole, heads = figure_.a_verts, figure_.a_heads
    whole = dummy.smoother(shared, dummy.PLAIN)(whole)
    points, faces, uv, uv_faces, weights, piece = [], [], [], [], [], []
    head = np.eye(len(heads))[figure_.names.index("head")]
    count = coords = 0
    for k, name in enumerate(figure.PIECES):
        if name in figure.GROUPS:
            corner = shared.faces[figure.GROUPS[name]]
            ids, back = np.unique(corner[:, :, 0], return_inverse=True)
            x, q, st, sq = whole[ids], back.reshape(-1, 4), shared.uvs, corner[:, :, 1]
            w = figure_.weights[ids] if name == "skin" else np.tile(head, (len(ids), 1))
        else:
            old = whole[np.unique(shared.faces[f"helper-{name[-1]}-eye"][:, :, 0])]
            x, q, st = ball((old.min(0) + old.max(0)) / 2, np.ptp(old[:, 1]) / 2)
            sq, w = q, np.tile(head, (len(x), 1))
        points.append(x)
        faces.append(q + count)
        uv.append(np.c_[st[:, 0], 1 - st[:, 1]])
        uv_faces.append(sq + coords)
        weights.append(w)
        piece.append(np.full(len(x), k))
        count, coords = count + len(x), coords + len(st)
    body = Body(
        np.concatenate(points),
        np.concatenate(faces),
        np.concatenate(weights),
        figure_.names,
        heads,
        figure_.parents,
    )
    path = out / "figure.glb"
    export.write(
        path,
        body,
        None,
        None,
        np.concatenate(piece),
        list(figure.PIECES),
        None,
        np.concatenate(uv),
        np.concatenate(uv_faces),
        rename=False,
    )
    return path


def ball(centre, radius, around=24, rows=16):
    """A sphere whose poles look ahead and back."""
    down, turn = np.meshgrid(
        np.linspace(0, np.pi, rows + 1),
        np.arange(around + 1) * 2 * np.pi / around,
        indexing="ij",
    )
    x = np.stack(
        [np.sin(down) * np.cos(turn), np.sin(down) * np.sin(turn), np.cos(down)], 2
    )
    x[:, -1] = x[:, 0]
    at = np.arange((rows + 1) * (around + 1)).reshape(rows + 1, -1)
    quads = np.stack([at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]], 2).reshape(
        -1, 4
    )
    return (
        centre + radius * x.reshape(-1, 3),
        quads,
        np.stack([turn / 2 / np.pi, down / np.pi], 2).reshape(-1, 2),
    )
