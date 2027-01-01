"""Score one run of a building trial. The limits were fixed before the first run and are not read from the run.

    score.py TRIAL RUN_FOLDER            writes score.json into the run folder
    score.py TRIAL RUN_FOLDER --eyes     also makes the close-ups a person looks at, without the method's name

A program only rules out: what passes all numbers still waits for the eyes of a person (`eyes.json` in the run folder:
{"accepted": true, false or null while nobody has looked, "why": "..."}).
"""
import argparse
import hashlib
import json
from pathlib import Path
import secrets
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "artpipe"))
from scipy.spatial import cKDTree
from workbench import match, moves, photograph
from workbench.posed import Model

LIMITS = match.LIMITS


def load(path):
    return json.loads(Path(path).read_text())


def movement(folder):
    path = Path(folder) / "motion.json"
    return load(path) if path.is_file() else None


def extent(points, axis):
    return float(np.ptp(points @ (np.asarray(axis, float) / np.linalg.norm(axis))))


def change(before, after, want, swap, height):
    """Did the change do what it should, and nothing else? Every part is held against the agent's own first model."""
    step, faults, off = .004 * height, [], {}
    skin = lambda part: moves.sample(*part, step)
    apart = lambda a, b: 100 * max(float(np.percentile(cKDTree(a).query(b)[0], 99)), float(np.percentile(cKDTree(b).query(a)[0], 99))) / height
    name, factor = want["altered"]["part"], want["altered"]["factor"]
    sizes = {}
    if name not in before.parts or name not in after.parts:
        faults.append(f"{name} is missing")
    else:
        for axis in want["altered"]["axes"]:
            grown = extent(after.parts[name][0], axis) / max(extent(before.parts[name][0], axis), 1e-9)
            sizes[",".join(f"{v:.2f}" for v in axis)] = round(grown, 4)
            if abs(grown / factor - 1) > LIMITS["change_size_off_pct"] / 100:
                faults.append(f"{name} grew by {grown:.3f} instead of {factor}")
    new = want["swapped"]
    if new not in after.parts:
        faults.append(f"{new} is missing")
    else:
        given = [np.concatenate(p) for p in zip(*[(skin(p),) for p in swap.parts.values()])][0]
        off[new] = round(apart(given, skin(after.parts[new])), 2)
        if off[new] > LIMITS["change_elsewhere_pct"]:
            faults.append(f"{new} is not the given part in its place")
    for part in want["parts"]:
        if part in (name, new) or part not in before.parts:
            continue
        if part not in after.parts:
            faults.append(f"{part} got lost")
            continue
        off[part] = round(apart(skin(before.parts[part]), skin(after.parts[part])), 2)
        if off[part] > LIMITS["change_elsewhere_pct"]:
            faults.append(f"{part} changed too")
    return {"ok": not faults, "faults": faults, "grown": sizes, "worst_elsewhere_pct": max((v for k, v in off.items() if k != new), default=0)}


def judge(result, given, truth, poses=LIMITS["poses"]):
    """All that numbers can say about one delivery."""
    want, model = load(truth / "expected.json"), Path(result) / "model.glb"
    if not model.is_file():
        return {"delivered": False, "passed": {"delivered": False}}
    views, hidden = load(given / "views/views.json"), load(truth / "hidden/views.json")
    true = Model(truth / "build/truth.glb", want["parts"])
    motion = movement(result)
    seen = match.compare(model, views, given / "views", want, motion, true, poses=poses)
    made = Model(model, want["parts"])
    unseen = match.outlines(made, hidden, truth / "hidden")
    move, parts = seen["movement"], seen["truth"]["parts"]
    fused = sorted(n for n, r in parts.items() if not r["there"])
    wrong = {n: r["size_off_pct"] for n, r in parts.items() if r["there"] and abs(r["size_off_pct"]) > LIMITS["size_off_pct"]}
    out = {"delivered": True, "outline": {"worst_pct": seen["outline"]["worst_pct"], "worst_view": seen["outline"].get("worst_view"), "by_view": {v["view"]: v["off_pct"] for v in seen["outline"]["views"]},
                                          "hidden": {v["view"]: v["off_pct"] for v in unseen["views"]}, "moved_first": seen["outline"].get("moved_first")},
           "parts": {**seen["parts"], "not_there": {n: parts[n].get("merged_into") for n in fused}, "size_off_pct": wrong},
           "movement": move, "likeness": {k: seen["truth"][k] for k in ("surface_mean_pct", "surface_p95_pct")}}
    out["parts"]["by_part"] = parts
    changed = Path(result) / "changed.glb"
    out["change"] = change(made, Model(changed, want["parts"]), want, Model(truth / "build/swap.glb"), views["height"]) if changed.is_file() else {"ok": False, "faults": ["no changed.glb"]}
    limit = LIMITS["outline_pct"]
    out["passed"] = {"outline": out["outline"]["worst_pct"] <= limit, "hidden_outline": unseen["worst_pct"] <= limit, "parts": not (seen["parts"]["missing"] or fused),
                     "part_sizes": not wrong, "movement": move["poses"] >= poses and move["status"] == "pass", "change": out["change"]["ok"]}
    return out


def score(trial, run):
    run, record = Path(run), load(Path(run) / "run.json")
    given, truth = trial / "given" / record["object"], trial / "truth" / record["object"]
    try:
        out = judge(run / "result", given, truth)
    except (ValueError, OSError, KeyError, IndexError) as e:      # a file no program can read is a failed delivery, not a failed scorer
        out = {"delivered": True, "error": f"{type(e).__name__}: {e}", "passed": {"readable": False}}
    out["passed"]["time"] = record.get("seconds", 1e9) <= 60 * LIMITS["minutes"] + 60
    out["passed"]["no_help"] = record.get("helps", 0) <= LIMITS["hand_repairs"]
    out["cost"] = {k: record.get(k) for k in ("seconds", "peak_mib", "peak_by_program", "cards")}
    frozen = trial / "FROZEN.json"
    out["frozen"] = frozen.is_file() and record.get("frozen") == hashlib.sha256(frozen.read_bytes()).hexdigest()
    eyes = load(run / "eyes.json") if (run / "eyes.json").is_file() else None
    good = all(out["passed"].values())
    seen = eyes.get("accepted") if eyes else None
    out["verdict"] = "failed" if not good or seen is False else "passed" if seen else "waits for eyes"
    if eyes:
        out["eyes"] = eyes
    (run / "score.json").write_text(json.dumps(out, indent=1))
    return out


def spots(image, count=2, share=.22):
    """The liveliest squares of a picture, apart from each other: there faults show first. Chosen from the true pictures only."""
    import cv2
    from PIL import Image
    im = np.asarray(Image.open(image).convert("RGBA")).astype("f4")
    grey, side = im[..., :3].mean(2) * im[..., 3] / 255, int(share * im.shape[0])
    busy = cv2.blur(np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)), (side, side))
    half, out = side // 2, []
    busy[:half] = busy[-half:] = busy[:, :half] = busy[:, -half:] = 0
    for _ in range(count):
        y, x = np.unravel_index(busy.argmax(), busy.shape)
        out.append((int(x), int(y), side))
        busy[max(0, y - side):y + side, max(0, x - side):x + side] = 0
    return out


def closeups(trial, run, size=512, threads=4):
    """The same two crops per side for every run of an object, under a random name. The key stays with the truth."""
    run, record = Path(run), load(Path(run) / "run.json")
    given = trial / "given" / record["object"] / "views"
    views, rows = load(given / "views.json"), []
    for v in views["views"]:
        for k, (x, y, side) in enumerate(spots(given / v["image"])):
            zoom = size / side
            rows.append({**v, "name": f"{v['name']}_{k + 1}", "image": f"{v['name']}_{k + 1}.png", "size": size, "scale": v["scale"] * zoom,
                         "centre": [v["centre"][0] + (x - v["size"] / 2) / v["scale"], v["centre"][1] - (y - v["size"] / 2) / v["scale"]]})
    code = secrets.token_hex(4)
    folder = trial / "eyes" / record["object"] / code
    done = photograph.take(run / "result/model.glb", folder, samples=32, threads=threads, cameras={**views, "views": rows})
    keys = trial / "truth/eyes_key.json"
    keys.write_text(json.dumps({**(load(keys) if keys.is_file() else {}), code: str(run)}, indent=1))
    return {"folder": str(folder), "pictures": len(rows), "seconds": done["seconds"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trial", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--eyes", action="store_true")
    args = parser.parse_args(argv)
    out = score(args.trial.resolve(), args.run.resolve())
    line = {k: out.get(k) for k in ("verdict", "passed", "likeness", "error") if out.get(k) is not None}
    if args.eyes and out.get("delivered"):
        line["eyes"] = closeups(args.trial.resolve(), args.run.resolve())
    print(json.dumps(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
