"""Give a bare figure in the shared layout its whole rig, prove it in poses and film it."""

import ctypes
import json
import os
import signal
import subprocess
import sys
from contextlib import suppress
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

import cv2
import numpy as np

import film_encode
import spatial
from paths import runtime_home
from step_measure import environment

from . import figure as reader, fold
from .export import track, vrm, write
from .face import Face, join, mouth_fix
from .hip_limit import hip_limit
from .picture import fit, picture, through
from .skeleton import FULL, Body, fit_curl, fit_reach, poses, turn, walk
from .skin import (
    Flesh,
    add_twist,
    cuts,
    move,
    refit,
    shapes,
    study,
    toes,
    volume,
)

FPS = 24
SIZE = (832, 1216)
# Pictures the six steps ask for, and the pose behind each.
NAMED = {
    "rest": "rest",
    "arms_up": "arms up",
    "squat": "squat",
    "walk": "walk",
    "fist": "fist",
    "mouth_open": "mouth open",
    "blink": "blink",
}
FACES = (
    "mouth open",
    "blink",
    "smile",
    "frown",
    "look left",
    "look right",
    "brows up",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
)
W = {}  # what the worker processes share, filled before they start


def study_one(name):
    y, m = fold.wanted(W["flesh"], name, W["study"][name])
    return name, (m, y)


def fold_one(job):
    return getattr(W["fold"], job[0])(*job[1:])


def quiet():
    """A helper process ends together with the one that started it."""
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def helper(work, rows, line):
    """Works on the row numbers that come over its own line until the other end is closed."""
    quiet()
    while True:
        try:
            k = line.recv()
        except EOFError:
            return
        try:
            answer = (k, True, work(rows[k]))
        except Exception as fault:
            answer = (k, False, f"{type(fault).__name__}: {fault}")
        line.send(answer)


def pool(work, rows, limit=300):
    """At most three processes. They inherit W, so nothing large is sent.

    Only a process without other threads may start them (see alone): a lock that another thread
    holds at that moment stays shut in the helper for ever. Every helper has a line of its own and
    there is no common lock, so one that dies cannot stop the others or the end of the step.
    limit: seconds without any result."""
    rows, done, team = list(rows), {}, {}
    context = get_context("fork")
    waiting = iter(range(len(rows)))
    try:
        for _ in range(min(3, len(rows))):
            here, there = context.Pipe()
            one = context.Process(target=helper, args=(work, rows, there), daemon=True)
            one.start()
            there.close()
            team[here] = one
            here.send(next(waiting))
        while len(done) < len(rows):
            ready = wait(list(team), limit)
            if not ready:
                raise RuntimeError(
                    f"The helper processes of the rig brought no result for {limit} seconds and were ended. Start the step again."
                )
            for here in ready:
                try:
                    k, good, value = here.recv()
                except (EOFError, ConnectionResetError):
                    team[here].join()
                    raise RuntimeError(
                        f"A helper process of the rig ended without a result (code {team[here].exitcode}). Start the step again."
                    ) from None
                if not good:
                    raise RuntimeError(f"A helper process of the rig failed: {value}")
                done[k] = value
                k = next(waiting, None)
                if k is not None:
                    with suppress(OSError):  # it just died; the next look finds that
                        here.send(k)
        return [done[k] for k in range(len(rows))]
    finally:
        for here, one in team.items():
            here.close()
            one.kill()
            one.join()


def two(name):
    return {name + "Left": 1.0, name + "Right": 1.0}


def look(aside):
    return {f"eye_{s}": turn([0, 1, 0], aside) for s in "lr"}


def build(fig, shared):
    """Repaired weights, helper joints, correcting shapes and the face. Returns what the pictures and the file need."""
    n = int((fig.piece == 0).sum())
    skin = Body(
        fig.points[:n],
        fig.faces[(fig.faces < n).all(1)],
        fig.weights[:n],
        fig.names,
        fig.heads,
        fig.parents,
    )
    add_twist(skin)
    fit_curl(skin)
    fit_reach(skin)
    first = skin.weights.copy()
    toes(skin)
    skin.weights = fold.ease_belly(skin)
    F = Flesh(skin)
    W.update(flesh=F, study=study(skin))
    seen = dict(pool(study_one, list(W["study"])))
    skin.weights = refit(skin, seen)
    # the shapes are made for the squat this figure can do, not for thighs inside its belly
    skin.hip = hip_limit(skin, poses(skin)["squat"])
    f = W["fold"] = fold.Fold(
        skin, F, first, shapes(skin, seen, W["study"]), poses(skin)
    )
    for strength in pool(fold_one, [("tune", "legs"), ("tune", "arms")]):
        f.weaken(strength)
    f.bow()
    f.choose(pool(fold_one, [("squat", spared) for spared in (1.0, 0.5, 0.0)]))
    fixes = f.fixes
    whole = np.zeros((len(fig.points), len(skin.names)))
    whole[:n], whole[n:, skin.at["head"]] = skin.weights, 1
    b = Body(fig.points, fig.faces, whole, skin.names, skin.heads, skin.parents)
    b.curl, b.open = skin.curl, skin.open
    head = Face(fig, reader.units(shared))
    fig.lining = head.lining
    faces = head.shapes()
    jaw = join(b, head)
    extra, keys = mouth_fix(b, head, faces)
    fixes[0].update(extra)
    fixes[1]["jaw"] = keys
    b.hip = hip_limit(b, poses(b)["squat"], fixes)
    before = Body(
        fig.points[:n], skin.faces, first, skin.names, skin.heads, skin.parents
    )
    before.curl, before.open = skin.curl, skin.open
    return b, before, fixes, faces, jaw


def stops(b, jaw):
    """The check clip: a walk, then every pose from rest and back."""
    known = poses(b)
    rows = [("walk", lambda t: walk(b, (3 * t) % 1), {}, 3.3)]
    rows += [
        (n, known[n], {}, 0)
        for n in (
            "arms side",
            "arms up",
            "arms forward",
            "arms crossed over",
            "elbows bent",
            "squat",
            "long step",
            "twist",
            "bend side",
            "bow",
            "head turned",
            "head bowed",
            "fist",
            "fingers spread",
            "palms turned",
        )
    ]
    rows += [
        ("mouth open", {"jaw": turn([1, 0, 0], jaw * 0.8)}, {}, 0),
        ("blink", {}, two("blink"), 0.1),
        (
            "smile",
            {},
            {**two("mouthSmile"), "eyeSquintLeft": 0.4, "eyeSquintRight": 0.4},
            0,
        ),
        ("frown", {}, {**two("mouthFrown"), "browDown": 1.0}, 0),
        ("look left", look(28), {}, 0),
        ("look right", look(-28), {}, 0),
        ("brows up", {}, {"browUp": 1.0, **two("eyeWide")}, 0),
    ]
    return rows + [(k, {}, {k: 1.0}, 0) for k in ("aa", "ih", "ou", "ee", "oh")]


def light(fig):
    """How much light reaches a point of teeth and tongue: full at the front teeth, little at the back."""
    row = fig.points[fig.piece == fig.pieces.index("teeth_up"), 2]
    share = (fig.points[:, 2] - row.min()) / np.ptp(row)
    return np.where(fig.piece > 2, 0.25 + 0.75 * np.clip(share, 0, 1) ** 1.5, 1.0)


def colours(fig):
    c = np.full((len(fig.points), 3), 176.0)
    c[fig.lining] = (70, 60, 95)  # dark, so that teeth stand out
    for name, tone in (
        ("eye_l", 232),
        ("eye_r", 232),
        ("teeth_up", 222),
        ("teeth_low", 222),
        ("tongue", (90, 90, 160)),
    ):
        i = fig.piece == fig.pieces.index(name)
        c[i] = np.asarray(tone) * light(fig)[i, None]
    for name, centre in zip(("eye_l", "eye_r"), fig.eyes):
        i = np.flatnonzero(fig.piece == fig.pieces.index(name))
        v = fig.points[i] - centre
        ahead = v[:, 2] / np.linalg.norm(v, axis=1)
        c[i[ahead > np.cos(0.42)]], c[i[ahead > np.cos(0.2)]] = (70, 95, 120), 30
    return c


def paint(fig, tris):
    """What the painted pieces look like in the pictures; the mouth lining stays dark, so that teeth stand out."""
    corner = np.concatenate([fig.uv_faces[:, [0, 1, 2]], fig.uv_faces[:, [0, 2, 3]]])
    which, charts = np.full(len(tris), -1), []
    for name, look in fig.looks.items():
        chart = cv2.imdecode(np.frombuffer(look.image, np.uint8), cv2.IMREAD_COLOR)
        if chart is None or min(chart.shape[:2]) < 2:
            continue
        which[(fig.piece[tris] == fig.pieces.index(name)).all(1)] = len(charts)
        charts.append(chart.astype(np.float32))
    which[np.isin(tris, fig.lining).all(1)] = -1
    return which, fig.uv[corner], charts


def skin_at(i):
    _, joints, face, high = W["frames"][i]
    b = W["body"]
    return move(
        b,
        joints,
        W["fixes"],
        [(*W["faces"][k], share) for k, share in face.items()],
        [0, high, 0],
    )[0]


def shot(row):
    i, yaw, centre, span, word, path = row
    b = W["body"]
    im = picture(
        skin_at(i),
        b.tris,
        (608, 720),
        np.array(centre),
        span,
        yaw,
        colour=W["colour"],
        paint=W["paint"],
        ss=1,
        both=W["both"],
    )
    cv2.putText(im, word, (12, 26), 0, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), im)


def pose_picture(row):
    name, i, angle, path = row
    b, h = W["body"], W["height"]
    if W["camera"]:
        x = skin_at(i)
        im = picture(
            x,
            b.tris,
            SIZE,
            colour=W["colour"],
            paint=W["paint"],
            both=W["both"],
            camera=fit(x, through(W["camera"], angle), SIZE),
        )
    else:
        im = picture(
            skin_at(i),
            b.tris,
            SIZE,
            np.array([0, h * 0.56, 0]),
            h * 1.3,
            angle,
            colour=W["colour"],
            paint=W["paint"],
            both=W["both"],
        )
    cv2.imwrite(str(path), im)


def face_picture(row):
    name, i, yaw = row
    eyes = W["eyes"]
    im = picture(
        skin_at(i),
        W["body"].tris,
        (300, 360),
        eyes - [0, 0.028 * W["height"], 0],
        0.17 * W["height"],
        yaw,
        colour=W["colour"],
        paint=W["paint"],
        both=W["both"],
    )
    return cv2.putText(im, name, (8, 20), 0, 0.5, (60, 60, 60), 1, cv2.LINE_AA)


def seen(x, pieces, centre, wide, yaw=0, fig=None):
    """How many dots of these pieces the skin leaves open, looked at from the front or turned by yaw."""
    if fig is None:
        piece, tris = W["piece"], W["body"].tris
    else:
        piece, f = fig.piece, fig.faces
        tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]])
    near = np.abs(x[tris] - centre).max(2).min(1) < 2 * wide  # the rest of the figure is out of the picture
    tris = tris[near]
    colour = np.zeros((len(x), 3))
    colour[np.isin(piece, pieces), 1] = 255
    im = picture(
        x, tris, (400, 300), centre, wide, yaw, colour=colour, ss=1, both=piece > 2
    )[:, 10:-10]
    return int(((im[..., 1] > 25) & (im[..., 0] < 20)).sum())


def mouth(fig):
    """Where to look for teeth between the lips: the middle of both rows and the height of the picture."""
    rows = fig.points[np.isin(fig.piece, (3, 4))]
    return (rows.min(0) + rows.max(0)) / 2, 1.6 * np.ptp(rows[:, 0])


def lips(fig, x, alone=None):
    """Dots of teeth and tongue between the closed lips, from the front and from both sides of it.
    alone: the figure as it was read, before there is a body."""
    return [seen(x, [3, 4, 5], *mouth(fig), yaw, alone) for yaw in (0, 45, 315)]


def seat_teeth(fig, most=15):
    """Teeth that show between the closed lips, mostly the outer ones at the corners, are set closer to the middle, just as
    far as it takes. Returns the percent. Further back does not hide them: the eye looks through the gap along that line."""
    inner = np.isin(fig.piece, (3, 4, 5))
    centre = mouth(fig)[0][0]
    for percent in range(most + 1):
        x = fig.points.copy()
        x[inner, 0] += (centre - x[inner, 0]) * percent / 100
        if not any(lips(fig, x, fig)):
            fig.points = x
            return percent
    return 0


def face_numbers(fig, faces):
    """Share of the eye still open at a full blink, and of the mouth's rest gap in movements that keep it shut."""

    def moved(*names):
        x = W["body"].points.copy()
        for name in names:
            x[faces[name][0]] += faces[name][1]
        return x

    rest, out = moved(), {}
    for side, eye, k in zip(("Left", "Right"), fig.eyes, (1, 2)):
        wide = 3 * np.ptp(fig.points[fig.piece == k][:, 1])
        open_, left = (seen(x, [k], eye, wide) for x in (rest, moved("blink" + side)))
        out["blink" + side] = round(left / max(open_, 1), 3)
    centre, wide = mouth(fig)
    before, *beside = lips(fig, rest)
    out["rest"] = before + sum(beside)
    for name, pair in (
        ("smile", ("mouthSmileLeft", "mouthSmileRight")),
        ("frown", ("mouthFrownLeft", "mouthFrownRight")),
        ("browUp", ("browUp",)),
        ("browDown", ("browDown",)),
    ):
        out[name] = [before, seen(moved(*pair), [3, 4, 5], centre, wide)]
    return out


def face_faults(numbers):
    """What a person must know before this face is passed."""
    found = [
        f"{n}: {numbers[n]:.1%} of the eye stays open, at most 3 % may"
        for n in ("blinkLeft", "blinkRight")
        if numbers[n] > 0.03
    ]
    if numbers["rest"]:
        found.append(
            f"teeth or tongue show between the lips at rest ({numbers['rest']} dots, 0 allowed): the lips of the model do not meet"
        )
    return found + [
        f"{n}: the lips open wider than at rest"
        for n in ("smile", "frown", "browUp", "browDown")
        if numbers[n][1] > 1.1 * numbers[n][0] + 40
    ]


def compare(name):
    """One pose with the weights as they came and as they are now: picture and numbers."""
    b, old, q = W["body"], W["before"], W["poses"][name]
    n = len(old.points)
    now = move(b, q, W["fixes"])[0][:n]
    was = old.skin(old.matrices(q))
    whole = volume(old.points, old.tris)
    row = {
        "cuts": [len(cuts(x, old.tris, old.points)) for x in (was, now)],
        "volume": [round(float(volume(x, old.tris) / whole), 3) for x in (was, now)],
    }
    yaw = W["views"].get(name, 0)
    tiles = []
    for x, word in ((was, "before"), (now, "after")):
        mid = (x.min(0) + x.max(0)) / 2
        a = np.radians(yaw)
        across = (x - mid) @ [np.cos(a), 0, -np.sin(a)]
        im = picture(
            x,
            old.tris,
            (300, 420),
            mid,
            max(
                np.ptp(x[:, 1]) * 1.1,
                0.8 * W["height"],
                2.1 * np.abs(across).max() * 1.4,
            ),
            yaw,
        )
        tiles.append(
            cv2.putText(
                im, f"{name} {word}", (6, 16), 0, 0.42, (20, 20, 20), 1, cv2.LINE_AA
            )
        )
    return name, row, np.vstack(tiles)


def film(b, fig, at, frames, dest):
    h, clip = W["height"], dest / "_film"
    clip.mkdir(exist_ok=True)
    middle, face, hand = (
        [0, h * 0.53, 0],
        [0, fig.eyes[:, 1].mean() - 0.022 * h, 0.05],
        b.head("middle_01_l").tolist(),
    )

    def part(name, seconds):
        first = int((at[name] - 0.625) * FPS)
        return [
            min(first + k, len(frames) - 1) for k in range(0, int(seconds * FPS), 2)
        ]

    rows = [
        (i, 25 + 1.3 * k, middle, h * 1.28, "walk")
        for k, i in enumerate(part("walk", 4.2))
    ]
    for name, yaw, wide in (
        ("arms side", 0, 1.56),
        ("arms up", 20, 1.56),
        ("squat", 50, 1.28),
        ("long step", 60, 1.28),
    ):
        rows += [
            (i, yaw, middle if wide < 1.5 else [0, h * 0.62, 0], h * wide, name)
            for i in part(name, 1.25)
        ]
    rows += [(0, a, middle, h * 1.28, "turn") for a in range(0, 360, 10)]
    for name in ("fist", "fingers spread"):
        rows += [(i, 60, hand, h * 0.2, name) for i in part(name, 1.25)]
    for name in FACES:
        rows += [(i, 18, face, h * 0.16, name) for i in part(name, 1.25)]
    pool(shot, [(*r, clip / f"{k:04d}.png") for k, r in enumerate(rows)])
    codec, quality = film_encode.mp4((608, 720))
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(FPS // 2),
        "-i",
        str(clip / "%04d.png"),
        "-r",
        str(FPS),
        "-threads",
        "3",
        "-c:v",
        codec,
        *quality,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest / "film.mp4"),
    ]
    subprocess.run(command, check=True, capture_output=True)
    for p in clip.iterdir():
        p.unlink()
    clip.rmdir()


def alone(*args, **more):
    """Run python with args in a fresh process that has one thread and stands back behind everything else."""
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        ARTPIPE_HOME=str(runtime_home),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    command = ["nice", "-n", str(max(0, 15 - os.nice(0))), sys.executable, "-B"]
    return subprocess.run(
        [*command, *map(str, args)], env=environment(env), text=True, **more
    )


def run(step, dest, resolve, render):
    files = {k: str(resolve(step[k])) for k in ("input", "camera") if step.get(k)}
    log = dest / "charrig.log"
    with log.open("w") as stream:
        done = alone(
            "-m",
            "capabilities.charrig.worker",
            dest,
            input=json.dumps({**step, **files}),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    if done.returncode:
        raise RuntimeError(f"See {log}: " + log.read_text(errors="replace")[-650:])
    return dest / "rig.glb"


def make(step, dest):
    shared = reader.base()
    fig = reader.read(Path(step["input"]), shared)
    closer = seat_teeth(fig)
    b, before, fixes, faces, jaw = build(fig, shared)
    frames, at = track(b, stops(b, jaw), FPS)
    out = dest / "rig.glb"
    write(
        out,
        b,
        fixes,
        faces,
        fig.piece,
        fig.pieces,
        frames,
        fig.uv,
        fig.uv_faces,
        light=light(fig),
        looks=fig.looks,
    )
    known = poses(b)
    views = {
        "arms up": 20,
        "arms forward": 35,
        "arms crossed over": 30,
        "elbows bent": 40,
        "squat": 60,
        "long step": 60,
        "bow": 90,
        "walk": 60,
        "head bowed": 90,
        "fist": 60,
    }
    W.update(
        body=b,
        before=before,
        fixes=fixes,
        faces=faces,
        frames=frames,
        poses=known,
        views=views,
        colour=colours(fig),
        paint=paint(fig, b.tris),
        both=fig.piece > 2,
        eyes=fig.eyes.mean(0),
        piece=fig.piece,
        height=float(np.ptp(fig.points[fig.piece == 0][:, 1])),
        camera=json.loads(Path(step["camera"]).read_text())
        if step.get("camera")
        else None,
    )
    index = {n: 0 if n == "rest" else int(at[n] * FPS) for n in NAMED.values()}
    pool(
        pose_picture,
        [
            (n, index[p], a, dest / f"pose_{n}_{a:03d}.png")
            for n, p in NAMED.items()
            for a in (0, 90)
        ],
    )
    row = [("rest", 0)] + [(n, int(at[n] * FPS)) for n in FACES]
    tiles = pool(face_picture, [(n, i, yaw) for yaw in (0, 40) for n, i in row])
    half = len(row)
    cv2.imwrite(
        str(dest / "faces.png"),
        np.vstack([np.hstack(tiles[:half]), np.hstack(tiles[half:])]),
    )
    rows = pool(compare, [n for n in known if n != "rest"])
    tiles = [r[2] for r in rows]
    while len(tiles) % 6:
        tiles.append(np.full_like(tiles[0], 238))
    cv2.imwrite(
        str(dest / "poses.png"),
        np.vstack([np.hstack(tiles[k : k + 6]) for k in range(0, len(tiles), 6)]),
    )
    if step["film"]:
        film(b, fig, at, frames, dest)
    numbers = face_numbers(fig, faces)
    worse = [n for n, r, _ in rows if r["cuts"][1] > r["cuts"][0] + 20]
    spatial.write_json(
        dest / "rig.json",
        {
            "bones": [vrm(n) for n in b.names],
            "face_shapes": list(faces),
            "correcting_shapes": list(fixes[0]),
            "face": {
                "about": "blink: share of the eye left open, at most 0.03; rest: dots of teeth and tongue seen between the closed lips from the front and 45 degrees to both sides, at most 0; the others: the same at rest and moved",
                **numbers,
            },
            "faults": face_faults(numbers),
            "jaw_degrees": round(float(jaw), 1),
            "hip_limit_degrees": b.hip,
            "clip": {
                "name": "check",
                "seconds": round(frames[-1][0], 2),
                "at": {n: round(t, 2) for n, t in at.items()},
            },
            "finger_closing": {
                f"{f}_{s}": round(sum(k[0]) / sum(FULL), 2)
                for (f, s), k in b.curl.items()
            },
            "arms_open_degrees": b.open,
            "teeth_closer_percent": closer,
            "poses": {n: r for n, r, _ in rows},
            "poses_with_more_cuts_than_before": worse,
        },
    )
