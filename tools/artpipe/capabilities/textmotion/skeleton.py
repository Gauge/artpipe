"""The figure the motion model speaks about: joints, model features to a pose, BVH file and stick figure pictures."""
import numpy as np

FPS = 30
# Name in the BVH, parent, rest place in metres (T-pose, hips at 0, facing +Z). Order and measures are those of the
# model's 30 joint skeleton (Kimodo, Apache-2.0). Names follow Mixamo, which game tools and `retarget` know.
JOINTS = [
    ("Hips", -1, (0, 0, 0)), ("Spine", 0, (-.0001, .05, -.0005)), ("Spine1", 1, (-.0001, .1213, -.0008)),
    ("Spine2", 2, (-.0001, .1968, -.009)), ("Neck", 3, (-.002, .4599, -.0145)), ("Neck1", 4, (-.002, .537, .0085)),
    ("Head", 5, (-.002, .5983, .028)), (None, 6, (-.0019, .603, .059)), (None, 6, (.0301, .6521, .1039)),
    (None, 6, (-.0342, .6519, .1036)),
    ("LeftShoulder", 3, (.0161, .4292, .0421)), ("LeftArm", 10, (.1653, .4292, -.0129)),
    ("LeftForeArm", 11, (.4527, .4292, -.0129)), ("LeftHand", 12, (.7236, .4292, -.0129)),
    (None, 13, (.8463, .397, .0354)), (None, 13, (.9137, .426, -.0132)),
    ("RightShoulder", 3, (-.0139, .4286, .0431)), ("RightArm", 16, (-.1643, .4286, -.0123)),
    ("RightForeArm", 17, (-.4517, .4286, -.0123)), ("RightHand", 18, (-.723, .4286, -.0123)),
    (None, 19, (-.8457, .3965, .0357)), (None, 19, (-.913, .4255, -.0126)),
    ("LeftUpLeg", 0, (.1004, -.0843, .026)), ("LeftLeg", 22, (.1004, -.5166, .0179)),
    ("LeftFoot", 23, (.1004, -.9381, -.0169)), ("LeftToeBase", 24, (.1004, -.9887, .1154)),
    ("RightUpLeg", 0, (-.1005, -.083, .0262)), ("RightLeg", 26, (-.1005, -.5166, .0181)),
    ("RightFoot", 27, (-.1005, -.9377, -.0166)), ("RightToeBase", 28, (-.1005, -.9885, .1162)),
]
PARENTS = [p for _, p, _ in JOINTS]
REST = np.array([at for _, _, at in JOINTS], float)
HIPS = 1.0  # height of the hips above the floor when standing
FEET = (24, 25, 28, 29)  # left heel, left toe, right heel, right toe, as in the model's contact values
TIPS = {6: (0, .16, 0), 13: (.19, 0, 0), 19: (-.19, 0, 0), 25: (0, 0, .07), 29: (0, 0, .07)}


def decode(x):
    """Model features [frames, 369] in metres to hips [T, 3], world turns [T, 30, 3, 3] and foot contacts [T, 4]."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 369 or not np.isfinite(x).all():
        raise ValueError("The motion model gave unusable values")
    hips = x[:, 5:8] + x[:, :3] * (1, 0, 1)
    a, b = np.moveaxis(x[:, 95:275].reshape(-1, 30, 2, 3), 2, 0)
    with np.errstate(invalid="raise", divide="raise"):
        try:
            a = a / np.linalg.norm(a, axis=-1, keepdims=True)
            c = np.cross(a, b)
            c /= np.linalg.norm(c, axis=-1, keepdims=True)
        except FloatingPointError as error:
            raise ValueError("The motion model gave a degenerate joint rotation") from error
    return hips, np.stack((a, np.cross(c, a), c), -1), x[:, 365:] > .5


def places(hips, turns):
    """Joint places [T, 30, 3]."""
    out = np.empty((len(hips), len(JOINTS), 3))
    out[:, 0] = hips
    for i, p in enumerate(PARENTS[1:], 1):
        out[:, i] = out[:, p] + turns[:, p] @ (REST[i] - REST[p])
    return out


def slip(at, contacts, fps):
    """Mean speed along the floor, in m/s, of the feet while the model says they stand."""
    step = np.linalg.norm(np.diff(at[:, FEET][..., [0, 2]], axis=0), axis=-1) * fps
    held = contacts[1:] & contacts[:-1]
    return float(step[held].mean()) if held.any() else None


def write_bvh(path, hips, turns, fps):
    from scipy.spatial.transform import Rotation

    lines, order = ["HIERARCHY"], []

    def joint(i, depth):
        pad = "  " * depth
        name, parent, _ = JOINTS[i]
        offset = REST[i] - REST[parent] if i else REST[0]
        lines.extend((f"{pad}{'JOINT' if i else 'ROOT'} {name}", pad + "{",
                      pad + "  OFFSET " + " ".join(f"{v:.4f}" for v in offset)))
        lines.append(pad + ("  CHANNELS 3 " if i else "  CHANNELS 6 Xposition Yposition Zposition ")
                     + "Zrotation Xrotation Yrotation")
        order.append(i)
        for k, (child, p, _) in enumerate(JOINTS):
            if p == i and child:
                joint(k, depth + 1)
        if i in TIPS:
            lines.extend((pad + "  End Site", pad + "  {", pad + "    OFFSET " + " ".join(map(str, TIPS[i])), pad + "  }"))
        lines.append(pad + "}")

    joint(0, 0)
    columns = [hips]
    for i in order:
        local = turns[:, i] if i == 0 else np.swapaxes(turns[:, PARENTS[i]], 1, 2) @ turns[:, i]
        # Unwrapped angles keep a tool that blends the numbers from spinning a joint.
        columns.append(np.degrees(np.unwrap(Rotation.from_matrix(local).as_euler("ZXY"), axis=0)))
    lines.extend(("MOTION", f"Frames: {len(hips)}", f"Frame Time: {1 / fps:.8f}"))
    lines.extend(" ".join(f"{v:.5f}" for v in row) for row in np.concatenate(columns, 1))
    path.write_text("\n".join(lines) + "\n")


def draw(at, size):
    """One pose from the front left. Left limbs blue, right limbs orange, floor lines every half metre."""
    from PIL import Image, ImageDraw

    yaw = np.radians(35)
    right, near = np.array((np.cos(yaw), 0, -np.sin(yaw))), np.array((np.sin(yaw), 0, np.cos(yaw)))
    middle = at[0] * (1, 0, 1)
    zoom = size * 2 / 2.3

    def flat(points):
        p = np.asarray(points, float) - middle
        return [tuple(v) for v in np.stack((size + zoom * (p @ right),
                                            1.75 * size - zoom * (p[..., 1] - .25 * (p @ near))), -1)]

    im = Image.new("RGB", (2 * size, 2 * size), "#f4f4f2")
    pen = ImageDraw.Draw(im)
    x, z = np.round(middle[[0, 2]] * 2) / 2
    for k in np.arange(-2, 2.01, .5):
        pen.line(flat([(x + k, 0, z - 2), (x + k, 0, z + 2)]), "#d4d4d0", 2)
        pen.line(flat([(x - 2, 0, z + k), (x + 2, 0, z + k)]), "#d4d4d0", 2)
    wide = max(3, size // 28)
    for i in sorted(range(1, len(JOINTS)), key=lambda i: at[i] @ near):
        if i in (7, 8, 9):
            continue
        side = JOINTS[i][0] or JOINTS[PARENTS[i]][0]
        ink = "#2b6cb0" if side.startswith("Left") else "#d9730d" if side.startswith("Right") else "#333333"
        a, b = flat(at[[PARENTS[i], i]])
        pen.line((a, b), ink, wide)
        pen.ellipse((b[0] - wide / 2, b[1] - wide / 2, b[0] + wide / 2, b[1] + wide / 2), ink)
    (cx, cy), r = flat([at[6] + (at[6] - at[5]) * .9])[0], .11 * zoom
    pen.ellipse((cx - r, cy - r, cx + r, cy + r), "#333333")
    return im.resize((size, size), Image.LANCZOS)


def sheet(at, path, size=256, columns=4, rows=2):
    """Poses spread evenly over the clip, first to last."""
    from PIL import Image

    im = Image.new("RGB", (columns * size, rows * size))
    for k, i in enumerate(np.linspace(0, len(at) - 1, columns * rows).round().astype(int)):
        im.paste(draw(at[i], size), (k % columns * size, k // columns * size))
    im.save(path)


def film(at, fps, path, size=256):
    """The clip at half the frames, at its real speed."""
    frames = [draw(p, size) for p in at[::2]]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=round(2000 / fps), loop=0, quality=80)
