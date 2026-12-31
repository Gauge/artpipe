"""The drafts of `layerwork` do=hidden and do=under, kept so that another one can be taken without a card.

`peel_state.json` holds what was asked and which drawings came back, `standing.json` what they were made for (also for do=whole), so
that several parts drafted from one set can be finished one after another. Taking another one runs the same work again with the kept
drawings in place of the model, so the join, the shade and the notes are the same as in a fresh run."""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

STATE = "peel_state.json"
STANDING = "standing.json"
REST = 2                 # levels of 255: work on one layer may move the resting picture by one


def keeping(runner, folder):
    """`runner`, with every drawing it brings kept in `folder`."""
    def run(steps, seed):
        reports, dirs = runner(steps, seed)
        for step in steps:
            if reports.get(step["id"], {}).get("state") == "ok" and (where := dirs.get(step["id"])) and (picture := Path(where) / "pass-01.png").is_file():
                target = Path(folder) / "drawings" / step["id"]
                target.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(picture, target / "pass-01.png")
        return reports, dirs
    return run


def _digest(pixels):
    import hashlib
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(pixels).tobytes()).hexdigest()


def _read(ref, leaf, lacks):
    """The JSON file `leaf` of a folder of drafts, or a sentence that says why these drafts cannot be taken."""
    path = Path(ref)
    path = path / leaf if path.is_dir() else path.with_name(leaf) if leaf != STATE else path
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(f"{path} {lacks}. Draw the drafts again with stop_at=drafts.") from None


def stand(folder, layers, name, picture, covers, marks=None):
    """Keep what the drafts depend on: the source picture, the outlines of `covers` [(name, bool mask)] and of the target, and the
    picture around the covers. `marks`: other masks of the call, {name: bool mask}."""
    import numpy as np
    import layer_paint

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    area = np.any([m for _, m in covers], axis=0)
    area = layer_paint.grown(area, layer_paint.MARGIN) if area.any() else area
    np.savez_compressed(folder / "standing.npz", area=area, target=layers.get(name).alpha > 127, picture=layers.composite()[area],
                        **{f"cover_{i}": m for i, (_, m) in enumerate(covers)}, **{f"mark_{k}": m for k, m in (marks or {}).items()})
    facts = {"source": _digest(picture[..., :3]), "target": name, "covers": [n for n, _ in covers],
             "layers": {la.name: _digest(la.rgba[area]) for la in layers.layers if (la.alpha[area] > 0).any()}}
    (folder / STANDING).write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")


def kept_standing(ref):
    if isinstance(ref, dict):
        return False
    path = Path(ref)
    return ((path if path.is_dir() else path.parent) / STANDING).is_file()


def outlines(ref):
    """([(cover, bool mask)], {mark: bool mask}) as they were when the drafts were drawn. Crops of the drafts follow these."""
    import numpy as np

    path, facts = _read(ref, STANDING, "is missing or broken: these drafts were kept by an older version")
    with np.load(path.with_name("standing.npz")) as kept:
        return ([(n, kept[f"cover_{i}"]) for i, n in enumerate(facts["covers"])],
                {k.removeprefix("mark_"): kept[k] for k in kept.files if k.startswith("mark_")})


def since(ref, layers, picture, target, now=None):
    """Sentences on what changed where the drafts were drawn, by the names of the layers. Only another source picture and another
    `target` than the one they were drawn for are refused. `now`: outlines that are not simply those of a layer, {cover: bool mask}."""
    import numpy as np

    path, facts = _read(ref, STANDING, "is missing or broken: these drafts were kept by an older version")
    if facts["target"] != target:
        raise ValueError(f"these drafts were made for {facts['target']}, not for {target}.")
    with np.load(path.with_name("standing.npz")) as kept:
        area, was, stood = kept["area"], kept["picture"], kept["target"]
        covers = [kept[f"cover_{i}"] for i in range(len(facts["covers"]))]
    if area.shape != picture.shape[:2] or facts["source"] != _digest(picture[..., :3]):
        raise ValueError("the kept drafts were drawn for another source picture.")
    said = []
    for name, before in ((target, stood), *zip(facts["covers"], covers)):
        after = (now or {}).get(name)
        if after is None:
            after = layers.get(name).alpha > 127 if name in layers.names() else None
        if after is None:
            said.append(f"{name} is no longer a layer of its own")
        elif count := int(((after ^ before) & area).sum()):
            said.append(f"the outline of {name} changed there by {count} pixels")
    if count := int((np.abs(layers.composite()[area].astype(np.int16) - was) > REST).any(axis=1).sum()):
        there = {la.name: la for la in layers.layers if (la.alpha[area] > 0).any()}
        names = sorted({layers.rest_patch_carrier(la) or n for n, la in there.items() if facts["layers"].get(n) != _digest(la.rgba[area])}
                       | (set(facts["layers"]) - set(there)))
        said.append(f"the picture changed there on {count} pixels" + (f", from {', '.join(names)}" if names else ""))
    return [f"Since the drafts were drawn, {'; '.join(dict.fromkeys(said))}. Draw them again if the chosen one no longer fits"] if said else []


def note(folder, name, *, work="hidden", asked=None):
    """Write what was asked, and return the file that `load` takes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STATE).write_text(json.dumps({work: name, **(asked or {})}, indent=1) + "\n", encoding="utf-8")
    return folder / STATE


def load(ref, name, *, work="hidden", again=None):
    """(what was asked, the folder of the kept drawings, a runner that hands them out). `again`: the runner that draws what is not there."""
    path, state = _read(ref, STATE, "is missing or broken")
    if state.get(work) != name:
        raise ValueError(f"these drafts were made for {state.get(work) or 'other work'}, not for do={work} of {name}.")
    if not {"ask", "drafts"} <= state.keys():
        raise ValueError(f"{path} was kept by an older version. Draw the drafts again with stop_at=drafts.")
    folder = path.parent / "drawings"
    errors = {row["id"]: row["error"] for row in state.get("failed_drafts") or ()}

    def run(steps, seed):
        found = {step["id"]: folder / step["id"] for step in steps if (folder / step["id"] / "pass-01.png").is_file()}
        reports = {step["id"]: {"state": "ok"} if step["id"] in found else {"state": "error", "error": errors.get(step["id"], "this drawing was not kept")}
                   for step in steps}
        if again and (missing := [step for step in steps if step["id"] not in found]):
            drawn, dirs = again(missing, seed)
            return {**reports, **drawn}, {**found, **dirs}
        return reports, found
    return state, path.parent, run


def carry(source, folder):
    """Copy kept drawings with what they were made for, so that the new folder stands on its own."""
    source, folder = Path(source), Path(folder)
    if source.resolve() == folder.resolve():
        return
    folder.mkdir(parents=True, exist_ok=True)
    if (source / "drawings").is_dir():
        shutil.copytree(source / "drawings", folder / "drawings", dirs_exist_ok=True)
    for leaf in (STANDING, "standing.npz"):
        shutil.copyfile(source / leaf, folder / leaf)


def save(folder, name, asked, tries, shown):
    """Write `candidates.png` and `peel_state.json`. `shown`: {(cover, drawing): RGB}. Returns the report."""
    from PIL import Image, ImageDraw
    import removal_drafts

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{**t, "cover": t["file"].rpartition("/")[0]} for t in tries if t.get("drawing")]
    failed = [t["failed"] for t in tries if t.get("failed")]
    several = len({t["cover"] for t in rows}) > 1
    for t in rows:
        t["id"] = (f"{t['cover']}: " if several else "") + t["drawing"]
    cols, gap, bar = min(3, max(1, len(rows))), 8, 40
    pictures = []
    for t in rows:
        picture = Image.fromarray(shown[t["cover"], t["drawing"]])
        picture.thumbnail((720, 720))
        pictures.append(picture)
    if pictures:
        cw, ch = max(200, *(p.width for p in pictures)), max(p.height for p in pictures) + bar
        sheet = Image.new("RGB", (cols * (cw + gap) + gap, math.ceil(len(rows) / cols) * (ch + gap) + gap), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        for i, (t, picture) in enumerate(zip(rows, pictures)):
            x, y = gap + i % cols * (cw + gap), gap + i // cols * (ch + gap)
            draw.text((x, y + 2), f"{t['id']} | {t['engine']} | s{t['seed']}{' | taken' if t['taken'] else ''}", fill=(240, 240, 240))
            draw.text((x, y + 18), (", ".join(t["notes"]) or "no notes")[:110], fill=(255, 210, 120))
            sheet.paste(picture, (x, y + bar))
        removal_drafts.with_legend(sheet, rows).save(folder / "candidates.png")
    note(folder, name, asked={**asked, **({"failed_drafts": failed} if failed else {})})
    keys = ("cover", "drawing", "engine", "prompt", "seed", "taken", "notes")
    return {"candidates_sheet": str(folder / "candidates.png") if pictures else None, "peel_state": str(folder / STATE),
            "candidates": [{k: t[k] for k in keys if k in t} for t in rows], **({"failed_drafts": failed} if failed else {})}
