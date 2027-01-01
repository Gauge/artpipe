"""Select one named or marked subject across photos with SAM 3."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if __name__ == "__main__":
    from startup_env import disable_reporting
    disable_reporting()

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from workbench.output_paths import empty_folder
import segment
from workbench import photo_features
from workbench.photostart import open_photo


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) >= 128


def choices(folder, report, name):
    row = next((r for r in report["parts"] if r["name"] == name and r.get("found")), None)
    if row is None:
        return []
    instances = row.get("instances") or [row]
    result = []
    for obj in instances:
        found = mask(folder / obj["mask"])
        if found.sum() >= 24 and not any(
                np.logical_and(found, p).sum() >= .90 * np.logical_or(found, p).sum() for p in result):
            result.append(found)
    return result


def infer(entries, *, device="auto"):
    return segment.segment_batch(entries, engine="sam3", clip_foreground="none",
                                 overlap="allow", instances=True, device=device)


def identify(picture, point, named, marked, number):
    if point:
        x, y = map(int, point)
        if not (0 <= x < picture.width and 0 <= y < picture.height):
            raise ValueError("the point needs to be inside the first upright photo")
        containing = [m for m in named if m[y, x]]
        if len(containing) == 1:
            return containing[0], "name and point"
        if not containing and marked and marked[0][y, x]:
            return marked[0], "point"
        named = containing
    if number is not None:
        if not 1 <= number <= len(named):
            raise ValueError("choose a number from the candidates in the first photo")
        return named[number - 1], "caller choice"
    if len(named) == 1:
        return named[0], "one named instance"
    return None, "choice needed" if len(named) else "subject missing"


def numbered(image, masks, dest):
    tiles = 240
    per = min(4, len(masks))
    board = Image.new("RGB", (per * tiles, ((len(masks) + per - 1) // per) * tiles), "#ededed")
    draw = ImageDraw.Draw(board)
    for i, region in enumerate(masks):
        source = np.array(image.convert("RGB"))
        faded = (.28 * source + .72 * 238).astype(np.uint8)
        faded[region] = source[region]
        edge = region ^ ndimage.binary_erosion(region, iterations=2)
        faded[edge] = [220, 55, 40]
        tile = Image.fromarray(faded)
        tile.thumbnail((tiles - 6, tiles - 22), Image.Resampling.LANCZOS)
        x, y = i % per * tiles, i // per * tiles
        board.paste(tile, (x + 3, y + 18))
        draw.text((x + 6, y + 3), str(i + 1), fill="#111111")
    board.save(dest, quality=91)


def track_to(previous, current, candidates):
    """Use identity matches in accepted views before falling back to the query."""
    xy, desc = current
    tracks = []
    for (old_xy, old_desc), old_mask in previous:
        links = photo_features.matches(old_desc, desc)
        old = old_xy[links[:, 0]]
        new = xy[links[:, 1]]
        tracks.append(new[photo_features.within(old_mask, old)])
    across = np.concatenate(tracks) if tracks else np.empty((0, 2))
    votes = [int(photo_features.within(m, across).sum()) for m in candidates]
    if not votes:
        return None, across, 0
    winning = int(np.argmax(votes))
    other = max((v for i, v in enumerate(votes) if i != winning), default=0)
    if votes[winning] >= 5 and votes[winning] >= other + 3:
        return candidates[winning], across, votes[winning]
    if len(candidates) == 1:
        return candidates[0], across, votes[0]
    return None, across, votes[winning]


def evidence(selected, occluders):
    """Mark the extant silhouette and the boundary next to a named occluder."""
    blocked = np.logical_or.reduce(occluders) if occluders else np.zeros_like(selected)
    adjacent = ndimage.binary_dilation(selected, iterations=4) & blocked
    fringe = ndimage.binary_dilation(adjacent, iterations=3)
    return selected & ~blocked, (blocked & ndimage.binary_dilation(selected, iterations=3)) | fringe


def run(paths, out, *, name=None, point=None, choose=None, occluders=(), device="auto", predict=infer):
    if not paths or not (name or point):
        raise ValueError("give a subject name or a pixel point on the first upright photo")
    cv2.setNumThreads(1)
    empty_folder(out)
    out = Path(out).resolve()
    pictures = [open_photo(p).convert("RGB") for p in paths]
    names = [Path(p).stem for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("photo filenames need distinct stems")
    if point and not (0 <= point[0] < pictures[0].width and 0 <= point[1] < pictures[0].height):
        raise ValueError("the point needs to be inside the first upright photo")
    entries = []
    for i, (stem, picture) in enumerate(zip(names, pictures)):
        image = out / f"{stem}.source.png"
        picture.save(image)
        parts = {f"occluder-{j}": {"prompt": word, "expand_phrases": False} for j, word in enumerate(occluders)}
        if name:
            parts["subject"] = {"prompt": name, "expand_phrases": False}
        if i == 0 and point:
            parts["marked"] = {"points": [list(point)]}
        entries.append({"image": str(image), "out": str(out / "detections" / stem), "parts": parts})
    active = [entry for entry in entries if entry["parts"]]
    reports = dict(zip([entry["out"] for entry in active], predict(active, device=device)))
    by_frame = []
    for entry in entries:
        folder = Path(entry["out"])
        report = reports.get(entry["out"], {"parts": []})
        by_frame.append((choices(folder, report, "subject"), choices(folder, report, "marked"),
                         [m for j in range(len(occluders)) for m in choices(folder, report, f"occluder-{j}")]))
    found, why = identify(pictures[0], point, *by_frame[0][:2], choose)
    answer = {"subject": name, "status": why, "views": {}}
    if found is None:
        named = by_frame[0][0]
        if point:
            named = [m for m in named if m[int(point[1]), int(point[0])]]
        if len(named) > 1:
            numbered(pictures[0], named, out / "choose.jpg")
            answer.update(picture=str(out / "choose.jpg"), candidates=len(named))
        write(out / "subjects.json", answer)
        return answer

    descriptions = [photo_features.features(np.asarray(im)) for im in pictures]
    followed = []
    for i, ((items, _, blockers), desc) in enumerate(zip(by_frame, descriptions)):
        stem, picture = names[i], pictures[i]
        if i == 0:
            selected, votes = found, 0
        else:
            selected, points, votes = track_to(followed, desc, items)
            if selected is None and len(points) >= 5 and not items:
                centre = np.median(points, axis=0)
                nearest = points[np.argsort(np.linalg.norm(points - centre, axis=1))[:3]]
                entry = {**entries[i], "parts": {"marked": {"points": nearest.tolist()}}, "out": str(out / "track" / stem)}
                [reported] = predict([entry], device=device)
                carried = choices(Path(entry["out"]), reported, "marked")
                if carried:
                    selected = carried[0]
                    votes = int(photo_features.within(selected, points).sum())
                    if votes < 5:
                        selected = None
        if selected is None:
            answer["views"][stem] = {"status": "identity unresolved", "identity_matches": votes}
            continue
        visible, hidden = evidence(selected, blockers)
        if not visible.any():
            answer["views"][stem] = {"status": "occluded", "identity_matches": votes}
            continue
        confident = i == 0 or votes >= 5
        if confident:
            followed.append((desc, visible))
        rgba = picture.copy()
        rgba.putalpha(Image.fromarray(visible.astype("u1") * 255))
        rgba.save(out / f"{stem}.png")
        Image.fromarray(hidden.astype("u1") * 255).save(out / f"{stem}.hidden.png")
        answer["views"][stem] = {"status": "selected" if confident else "name only",
                                 "identity_matches": votes, "cutout": f"{stem}.png",
                                 "hidden": f"{stem}.hidden.png", "hidden_px": int(hidden.sum())}
    write(out / "subjects.json", answer)
    return answer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--subject")
    parser.add_argument("--point", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--choose", type=int)
    parser.add_argument("--occluder", action="append", default=[])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        result = run(args.photos, args.out, name=args.subject, point=args.point, choose=args.choose,
                     occluders=args.occluder, device=args.device)
    except (OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1
    print(json.dumps(result))
    return 0 if result["views"] else 2


if __name__ == "__main__":
    sys.exit(main())
