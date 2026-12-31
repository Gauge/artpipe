"""Proportions the shape sliders do not reach: length and thickness of each section of the skeleton."""
import numpy as np

from . import dummy

# Section: (joints, kind). "limb" has length and girth along its bone, "trunk" width and depth, "ball" one size.
SECTIONS = {"head": (("head",), "box"), "neck": (("neck_01",), "limb"), "shoulders": (("clavicle",), "bar"),
            "chest": (("spine_02", "spine_03"), "trunk"), "belly": (("spine_01",), "trunk"), "hips": (("pelvis",), "trunk"),
            "upper arms": (("upperarm",), "limb"), "lower arms": (("lowerarm",), "limb"), "hands": (("hand",), "ball"),
            "thighs": (("thigh",), "limb"), "lower legs": (("calf",), "limb"), "feet": (("foot",), "sole")}
WORDS = {"box": ("height", "width", "depth"), "limb": ("length", "girth"), "bar": ("length",),
         "trunk": ("length", "width", "depth"), "ball": ("size",), "sole": ("length", "width")}
NAMES = [f"{s} {w}" for s, (_, kind) in SECTIONS.items() for w in WORDS[kind]]


def soft(body, rounds=12):
    """Skin weights with wider seams, so that a thick section runs into a thin one without a step."""
    base = body.base
    if not hasattr(base, "soft_weights"):
        quads = np.concatenate([f[:, :, 0] for f in base.faces.values() if f.shape[1] == 4])
        lap, _ = dummy.laplacian(len(base.rest), dummy.edges(quads))
        w = body.weights.astype(float)
        for _ in range(rounds):
            w = w + .5 * (lap @ w)
        w[body.weights.sum(1) == 0] = 0
        base.soft_weights = np.where(w > 1e-4, w, 0) / np.maximum(np.where(w > 1e-4, w, 0).sum(1, keepdims=True), 1e-9)
    return base.soft_weights


def proportions(body, scales):
    """Scale the sections of a body in its T rest. scales: name -> factor, 1 is unchanged. Joints move along."""
    unknown = set(scales) - set(NAMES)
    if unknown:
        raise ValueError(f"Unknown proportion {sorted(unknown)[0]}")
    n = len(body.names)
    size = np.tile(np.eye(3), (n, 1, 1))
    set_by = {}
    for section, (joints, kind) in SECTIONS.items():
        k = [float(scales.get(f"{section} {w}", 1)) for w in WORDS[kind]]
        for j, name in enumerate(body.names):
            if not name.startswith(joints):
                continue
            set_by[j] = True
            if kind == "box":
                size[j] = np.diag([k[1], k[0], k[2]])
            elif kind == "trunk":
                size[j] = np.diag([k[1], k[0], k[2]])
            elif kind == "sole":
                size[j] = np.diag([k[1], k[1], k[0]])
            elif kind == "ball":
                size[j] = np.eye(3) * k[0]
            else:
                a = body.tails[j] - body.heads[j]
                a = a / np.linalg.norm(a)
                girth = k[1] if kind == "limb" else 1.
                size[j] = np.eye(3) * girth + (k[0] - girth) * np.outer(a, a)
    heads = body.heads.copy()
    for j, p in enumerate(body.parents):
        if p >= 0:
            if j not in set_by:
                size[j] = size[p]  # fingers follow the hand, toes the foot
            heads[j] = heads[p] + size[p] @ (body.heads[j] - body.heads[p])
    out = np.zeros_like(body.verts)
    weights = soft(body)
    for j in np.flatnonzero(weights.sum(0) > 0):
        w = weights[:, j]
        sel = w > 0
        out[sel] += w[sel, None] * ((body.verts[sel] - body.heads[j]) @ size[j].T + heads[j])
    loose = body.weights.sum(1) == 0
    out[loose] = body.verts[loose]
    tails = np.array([heads[j] + size[j] @ (body.tails[j] - body.heads[j]) for j in range(n)])
    low = out[np.unique(body.group("body")[:, :, 0]), 1].min()
    top = out[np.unique(body.group("body")[:, :, 0]), 1].max()
    was = body.verts[np.unique(body.group("body")[:, :, 0]), 1]
    s = np.ptp(was) / (top - low)  # the body keeps its height
    move = np.array([0, low, 0])
    body.verts, body.heads, body.tails = ((x - move) * s for x in (out, heads, tails))
    return body
