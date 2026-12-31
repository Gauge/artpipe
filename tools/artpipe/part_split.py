"""Fine part split: find small named sub-parts of elements that are already found, for any subject.

`layer_discover` asks for every name on the whole canvas and drops small masks, so a wheel, a handle or an eye
is easily lost. Here each chosen element is cropped with a margin, the crop is enlarged to the segmenter's working
size, and only the caller's part names are asked for there. Masks are mapped back to the canvas, separated into
instances and clipped to the parent element.

`split_parts` handles one picture, `split_many` several under one model load. Rows have the shape
`layer_discover.save_elements` writes (`artpipe.layerelements/1`) plus:
- `parent`: name of the element the part was looked for in. A returned row can be the parent of a later call.
- `instance`: 1, 2, ... from image left to right, or None when the name was found once.
- `clipped`: {"px", "share"}: how much of the segmenter's mask lay outside the parent's mask and was cut off.
  A high share means the parent mask was too tight, or the part belongs to something else.
- `instance_score`: the segmenter's own score for this one instance, None for a piece it did not claim. `score` is the
  calibrated confidence of the part name and is the same on all its rows. A row far below its siblings is suspect.
- `area`: canvas pixels of the part's own mask. `source` is "part_split".
Mask, box, area and score are always the part's own; only `figure` comes from the parent.

Instances are separated by gaps. A piece without gaps that holds several of the segmenter's own instances
(`segment` option `instances`) is split into those. The report's `joined` lists names where the segmenter saw more
instances than came back as rows. Names not found are listed in the report; no vocabulary is guessed.
"""

from __future__ import annotations

from pathlib import Path

import shapes

ENGINES = ("sam3",)
MARGIN = 1.5         # crop margin, share of the element's longer side: the segmenter needs the surroundings
WORK_SIDE = 1008     # crops with a shorter long side are enlarged to this (the SAM 3 input size)
MIN_INSIDE = 0.5     # share of an instance that must lie in the parent; below it the instance goes to `outside`
MIN_PX = 6           # canvas pixels; smaller pieces are specks
MIN_PIECE = 0.05     # pieces under this share of the name's largest piece are specks
LEFTOVER = 0.25      # share of the smallest instance above which an unowned rest of a split piece is a piece itself
JOIN = 0.006         # pieces closer than this share of the crop diagonal are one instance


def part_specs(parts):
    """{name: [phrases]} from a list of names or a map of name to phrase or phrases."""
    if isinstance(parts, (list, tuple)):
        parts = {p: [p] for p in parts}
    if not isinstance(parts, dict) or not parts:
        raise ValueError("parts must be a nonempty list of names or a map of name to phrases")
    out = {}
    for name, phrases in parts.items():
        if phrases is None:
            phrases = [name]
        elif isinstance(phrases, str):
            phrases = [phrases]
        elif isinstance(phrases, (list, tuple)) and phrases:
            phrases = list(phrases)
        else:
            raise ValueError("part names and phrases must be nonempty text")
        if not isinstance(name, str) or not name.strip() or not all(isinstance(p, str) and p.strip() for p in phrases):
            raise ValueError("part names and phrases must be nonempty text")
        key = _slug(name)
        if not key or key in out:
            raise ValueError(f"part name {name!r} is empty or repeated")
        out[key] = [p.strip().replace("_", " ") for p in phrases]
    return out


def _slug(text):
    from paths import layer_label

    return layer_label(str(text).casefold())


def crop_box(mask, margin=MARGIN):
    """Half-open canvas box around `mask` > 0.5 with a margin, or None for an empty mask."""
    import numpy as np

    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        return None
    h, w = mask.shape
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    m = max(4, round(margin * max(x1 - x0, y1 - y0)))
    return max(0, x0 - m), max(0, y0 - m), min(w, x1 + m), min(h, y1 + m)


def instances(mask, join=0):
    """Boolean masks of the separate pieces of `mask` > 0.5, left to right, without specks. Pieces at most
    2 x `join` px apart count as one."""
    import numpy as np
    from scipy import ndimage

    full = mask > 0.5
    ys, xs = np.flatnonzero(full.any(1)), np.flatnonzero(full.any(0))
    if not len(ys):
        return []
    pad = int(join) + 1          # work only where the mask is; most parts are small
    window = (slice(max(0, ys[0] - pad), ys[-1] + pad + 1), slice(max(0, xs[0] - pad), xs[-1] + pad + 1))
    hard = full[window]
    grown = ndimage.binary_dilation(hard, iterations=int(join)) if join else hard
    labels, n = ndimage.label(grown, structure=np.ones((3, 3), bool))
    labels = labels * hard
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    if not n or not sizes.max():
        return []
    floor = max(MIN_PX, MIN_PIECE * sizes.max())
    keep = [i + 1 for i in range(n) if sizes[i] >= floor]
    centres = ndimage.center_of_mass(hard, labels, keep) if keep else []
    out = []
    for _, i in sorted(zip([c[1] for c in centres], keep)):
        out.append(np.zeros(full.shape, bool))
        out[-1][window] = labels == i
    return out


def split_touching(mask, pieces, singles):
    """[(piece, soft mask, score)]: `singles` are (soft mask, detection score) pairs. A gap-separated piece that holds two or more of the segmenter's instances becomes those
    instances; every other piece stays as it is. What no instance owns is kept as further pieces when it is at least
    `LEFTOVER` of the smallest instance held, so a missed neighbour is not lost; thinner seams are left out."""
    import numpy as np
    from scipy import ndimage

    singles = [(s > 0.5, s, score) for s, score in singles]
    floor = max([MIN_PX] + [MIN_PIECE * int(h.sum()) for h, _, _ in singles])
    singles = [row for row in singles if row[0].sum() >= floor]
    out = []
    for piece in pieces:
        held = [(h & piece, s, score) for h, s, score in singles if 2 * int((h & piece).sum()) > int(h.sum())]
        if len(held) < 2:
            # One instance may also be cut into several pieces: each then gets the score of the instance covering it.
            cover = max(singles, key=lambda t: int((t[0] & piece).sum()), default=None)
            out.append((piece, mask, cover[2] if cover and (cover[0] & piece).any() else None))
            continue
        out += held
        rest = piece & ~np.any([t[0] for t in held], axis=0)
        core = ndimage.binary_opening(rest, iterations=2)
        need = LEFTOVER * min(int(t[0].sum()) for t in held)
        out += [(p, mask * p, None) for p in instances(core.astype(np.float32)) if p.sum() >= need]
    return sorted(out, key=lambda t: float(np.flatnonzero(t[0].any(0)).mean()))      # rows count from image left


def rows_from_mask(mask, parent, name, *, score=0.0, layer=None, join=0, singles=None, loose=False):
    """Rows for one part name from its canvas-sized soft mask, clipped to the parent row. Returns (rows, outside).
    `singles`: (canvas-sized soft mask, detection score) of the segmenter's separate instances, used by `split_touching`.
    `loose`: the part may stick out of the parent (whiskers, fly-away hair) and is not clipped; it only has to touch it."""
    import numpy as np
    from scipy import ndimage
    import layerset

    inside_soft = np.clip(parent["mask"] * 1.5, 0, 1)
    inside = parent["mask"] > 0.5
    reach = ndimage.binary_dilation(inside, iterations=max(8, max(inside.shape) // 50)) if loose else inside
    kept, outside = [], []
    for piece, mask, found_at in split_touching(mask, instances(mask, join), singles or []):
        area = int(piece.sum())
        cut = int((piece & ~inside).sum())
        if not (piece & reach).any():
            continue                      # a neighbour's part that the crop also shows
        clipped = {"px": cut, "share": round(cut / area, 4)}
        ys, xs = np.nonzero(piece)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        if not loose and 1 - cut / area < MIN_INSIDE:
            outside.append({"part": name, "parent": parent["name"], "box": box, "clipped": clipped})
            continue
        zone = ndimage.binary_dilation(piece, iterations=3)      # keeps the soft edge, not a neighbour's
        soft = np.where(zone, mask if loose else np.minimum(mask, inside_soft), 0).astype(np.float32)
        ys, xs = np.nonzero(soft > 0.5)
        if len(xs) < MIN_PX:
            outside.append({"part": name, "parent": parent["name"], "box": box, "clipped": clipped})
            continue
        kept.append({"mask": soft, "clipped": clipped, "area": len(xs), "instance_score": found_at,
                     "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]})
    rows = []
    for i, k in enumerate(kept, 1):
        n = i if len(kept) > 1 else None
        rows.append({"key": f"p.{name}", "kind": "part", "role": "part",
                     "name": f"{parent['name']}_{name}" + (f"_{n}" if n else ""),
                     "part": layerset.schema_part(name), "side": None,
                     "figure": parent.get("figure") or (parent["name"] if parent.get("role") == "figure" else None),
                     "score": float(score), "segment_layer": layer, "source": "part_split",
                     "parent": parent["name"], "stratum": "none", "instance": n, **k})
    return rows, outside


def _chosen(elements, element):
    names = [element] if isinstance(element, str) else list(element) if element else [e["name"] for e in elements]
    by_name = {e["name"]: e for e in elements}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise ValueError(f"element {unknown} not found; the elements are {sorted(by_name)}")
    return [by_name[n] for n in names]


def split_many(jobs, *, out_root, engine="sam3", margin=MARGIN, work_side=WORK_SIDE, priority=1, predictor=None, device="auto"):
    """Split several pictures under one model load. Each job is {"image", "elements", "parts", "element"?, "loose"?} and may
    set its own `margin` and `work_side`; `loose` lists part names that may stick out of the element. Returns [(rows, report)] in job order; see `split_parts`."""
    import numpy as np
    from PIL import Image
    import layerset
    import segment

    if engine not in ENGINES:
        raise ValueError(f"part split engine must be one of {ENGINES}")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    entries, places, results = [], [], []
    job_loose = [job.get("loose") for job in jobs]
    for j, job in enumerate(jobs):
        specs = part_specs(job["parts"])
        with Image.open(job["image"]) as im:
            picture = im.convert("RGBA")
        results.append(([], {"engine": engine, "elements": [], "missing": [], "outside": [], "joined": []}))
        for k, parent in enumerate(_chosen(job["elements"], job.get("element"))):
            if parent["mask"].shape != (picture.height, picture.width):
                raise ValueError(f"mask of {parent['name']} is not the picture's size")
            box = crop_box(parent["mask"], job.get("margin", margin))
            if box is None:
                raise ValueError(f"element {parent['name']} has an empty mask")
            crop = picture.crop(box)
            scale = max(1.0, job.get("work_side", work_side) / max(crop.size))
            if scale > 1:
                crop = crop.resize([max(1, round(s * scale)) for s in crop.size], Image.Resampling.LANCZOS)
            folder = out_root / f"{j:03d}_{k:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            crop.save(folder / "crop.png")
            clip = "alpha" if crop.getextrema()[3][0] < 255 else "none"
            queries = {n: {"phrases": p, "singular": False, "part": layerset.schema_part(n),
                           "parent": parent["name"], "stratum": "none"} for n, p in specs.items()}
            for name, hints in job.get("hints", {}).items():
                query = queries[name]
                if hints.get("points"):
                    query["points"] = [[(x - box[0]) * crop.width / (box[2] - box[0]),
                                        (y - box[1]) * crop.height / (box[3] - box[1])]
                                       for x, y in hints["points"]]
                if hints.get("point_only"):
                    query["phrases"] = []
                query["expand_phrases"] = False
            entries.append((clip, {"image": str(folder / "crop.png"), "out": str(folder / "segment"), "parts": queries}))
            places.append((j, parent, box, scale, list(specs)))
    docs = [None] * len(entries)
    for clip in ("none", "alpha"):       # opaque and transparent crops need different foreground handling
        idx = [i for i, e in enumerate(entries) if e[0] == clip]
        if idx:
            for i, doc in zip(idx, segment.segment_batch([entries[i][1] for i in idx], engine=engine, mask_mode="soft",
                                                         overlap="allow", clip_foreground=clip, priority=priority, instances=True,
                                                         predictor=predictor, device=device)):
                docs[i] = doc
    for (_, entry), doc, (j, parent, box, scale, names) in zip(entries, docs, places):
        rows, report = results[j]
        w, h = box[2] - box[0], box[3] - box[1]
        join = max(1, round(JOIN * float(np.hypot(w, h)) / 2))
        found = {p["name"]: p for p in doc["parts"] if p.get("found") and p.get("mask")}
        new = []
        for name in names:
            got = []
            if name in found:
                def on_canvas(rel):
                    with Image.open(Path(entry["out"]) / rel) as im:
                        piece = im.convert("L")
                    canvas = np.zeros(parent["mask"].shape, np.float32)
                    piece = piece.resize((w, h), Image.Resampling.BOX) if piece.size != (w, h) else piece
                    canvas[box[1]:box[3], box[0]:box[2]] = np.asarray(piece, np.float32) / 255.0
                    return canvas

                if jobs[j].get("raw"):
                    soft = on_canvas(found[name]["mask"])
                    inside = parent["mask"] > 0.5
                    active = soft >= 0.5
                    if (active & inside).any():
                        soft[~inside] = 0
                        new.append({"name": name, "mask": soft, "score": found[name].get("confidence")})
                        continue
                    report["missing"].append({"part": name, "parent": parent["name"]})
                    continue
                singles = [(on_canvas(i["mask"]), i["score"]) for i in found[name].get("instances") or []]
                got, out = rows_from_mask(on_canvas(found[name]["mask"]), parent, name, score=found[name].get("confidence") or 0.0,
                                          layer=found[name].get("layer"), join=join, singles=singles,
                                          loose=name in (job_loose[j] or ()))
                report["outside"] += out
                own = parent["mask"] > 0.5
                seen = sum(int(((s > 0.5) & own).sum()) >= max(1, MIN_INSIDE * int((s > 0.5).sum())) for s, _ in singles)
                if seen > len(got):
                    report["joined"].append({"part": name, "parent": parent["name"], "rows": len(got), "detections": seen})
            if not got:
                report["missing"].append({"part": name, "parent": parent["name"]})
            new += got
        rows += new
        report["elements"].append({"name": parent["name"], "crop": list(box), "scale": round(scale, 3),
                                   "parts": [r["name"] for r in new]})
    return results


def split_parts(image, elements, parts, *, element=None, out_dir, engine="sam3", margin=MARGIN, work_side=WORK_SIDE,
                priority=1, predictor=None):
    """Find named sub-parts of elements in one picture. Returns (rows, report).

    image: path of the picture the element masks belong to. elements: rows with float masks in [0, 1], as
    `layer_discover.load_elements` returns. parts: names, or {name: phrase or [phrases]}. element: a name or list of
    names; None takes every row. out_dir: work folder for crops and segment files.
    report: {"engine", "elements": [{"name", "crop", "scale", "parts"}], "missing": [{"part", "parent"}],
    "outside": [{"part", "parent", "box", "clipped"}], "joined": [{"part", "parent", "rows", "detections"}]}.
    `joined` lists names for which the segmenter detected more instances than came back as separate pieces, so
    some may still be joined. `outside` lists pieces dropped because under half of them
    lay in the parent; a piece that does not reach the parent at all belongs to something else and is not listed.
    """
    return split_many([{"image": image, "elements": elements, "parts": parts, "element": element}], out_root=out_dir,
                      engine=engine, margin=margin, work_side=work_side, priority=priority, predictor=predictor)[0]


# Asked for with a head unless the caller declines: things that move with it but that "head" and "face" masks leave out.
HEAD_THINGS = {"ear": ["ear"], "horn": ["horn"], "hair": ["hair"], "crown": ["crown"], "hat": ["hat"],
               "whisker": ["whiskers"], "face": ["face"]}      # "head" can come back as the hair alone
LOOSE = ("whisker", "hair")
THING_SCORE = 0.7    # a head thing the segmenter is less sure of is left where the other masks put it
NESTED = 0.8         # share of a row inside another row of the same part name that makes them one


def whole_parts(image, elements, element=None, parts=None, *, out_dir, engine="sam3", priority=1, predictor=None, **options):
    """`whole_many` for one figure: returns its (rows, report)."""
    return whole_many([{"image": image, "elements": elements, "element": element, "parts": parts, **options}],
                      out_root=out_dir, engine=engine, priority=priority, predictor=predictor)[0]


def whole_many(jobs, *, out_root, engine="sam3", priority=1, predictor=None, find=None):
    """Parts that can be moved without leaving a rim behind (`part_own.own_parts`), several figures per model load.

    Job: {"image", "elements", "element"?, "parts"?, "head_things"?, "phrases"?, "parents"?, "sides"?, "depth"?,
    "points"?, "others"?}.
    points: the pose of a person ({name: [x, y, confidence]}); more than two arms or legs are then joined by side.
    others: bool mask of other people. Hair and whiskers may stick out of the figure, but not onto them.
    phrases: {head thing: phrase} where the plain word finds nothing, for example {"crown": "leaf crown"}.
    element: the figure's name; needed when there are several. parts: names or {name: phrases} to find inside it; without
    them the part rows already in `elements` (`figure` or `parent` is the element) are used and nothing is segmented.
    head_things (default true): when a head is among the parts, also look for `HEAD_THINGS`; those found become
    part of the head, hair as a row of its own. parents, sides, depth: see `own_parts` (`sides_at`).
    find: a finder to use instead of `split_many` (same jobs and answers, `part_find.split_many`); a job's `body` goes with it.
    Returns [(rows, report)]: the body row first, and the ownership report with `missing` and `head_things`."""
    import numpy as np
    from PIL import Image
    import part_own
    import part_people

    plans, asked = [], []
    for job in jobs:
        elements, element = job["elements"], job.get("element")
        figure, extra, slot = _figure_row(elements, element), [], None
        element = figure["name"]
        if job.get("parts"):
            specs = part_specs(job["parts"])
            words = {part_own.base_word(n) for n in specs}
            if job.get("head_things", True) and part_own.HEAD in words:
                extra = [n for n in HEAD_THINGS if n not in words]
            slot = len(asked)
            asked.append({**({"body": job["body"]} if job.get("body") else {}), "image": job["image"], "elements": elements, "element": element, "loose": LOOSE,
                          "parts": {**specs, **{n: (job.get("phrases") or {}).get(n) or HEAD_THINGS[n] for n in extra}}})
        plans.append((job, element, figure, extra, slot))
    found = (find or split_many)(asked, out_root=out_root, engine=engine, priority=priority, predictor=predictor) if asked else []
    results = []
    for job, element, figure, extra, slot in plans:
        report = {"missing": [], "outside": []}
        if slot is not None:
            rows, seen = found[slot]
            report = {k: [m for m in seen[k] if m["part"] not in extra] for k in report}
            if "finders" in seen:
                report["finders"] = seen["finders"]
            rows = [r for r in rows if _query(r) not in extra or r["score"] >= THING_SCORE]
        else:
            rows = [e for e in job["elements"] if e.get("role") == "part" and element in (e.get("figure"), e.get("parent"))]
        if not rows:
            raise ValueError(f"no parts of {element}: name some in parts, or give part rows with the elements")
        if job.get("others") is not None:
            rows = [{**r, "mask": np.where(job["others"], 0, r["mask"]).astype(np.float32)} for r in rows]
            rows = [r for r in rows if (r["mask"] > 0.5).any()]
        rows = _join_same([{**r, "name": r["name"].removeprefix(element + "_")} for r in rows])
        if job.get("points"):
            rows = part_people.join_sides(rows, job["points"])
        head_row = next((r["name"] for r in rows if part_own.part_kind(r) == part_own.HEAD or _query(r) == "head"), None)
        head_things, fold_names = [], []
        for r in rows:
            query = _query(r)
            if head_row and (query in extra or slot is not None and query == "hair"):
                head_things.append(r["name"])
                r["parent"] = head_row
                if query == "hair":
                    r.setdefault("strands", True)  # the built-in producer requested a strand mask
                else:
                    fold_names.append(r["name"])
            elif slot is not None and r.get("parent") == element:
                r.pop("parent")  # parent of the search window, not a motion link
            elif "parent" in r:
                r["parent"] = None if r["parent"] == element else part_own._short(r["parent"], element)
        report["head_things"] = head_things
        with Image.open(job["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        out, owned = part_own.own_parts(rgb, figure["mask"], rows, name=element, parents=job.get("parents"),
                                        depth=job.get("depth"), sides_at=job.get("sides"), fold=fold_names)
        results.append((out, {**report, **owned}))
    return results


def _query(row):
    return str(row.get("key", "")).removeprefix("p.")


def _join_same(rows):
    """Join duplicate masks for the same declared part or finder query."""
    import numpy as np

    out = []
    for row in rows:
        key = row.get("key") or row.get("part")
        b = row["mask"] > 0.5
        for big in out:
            if not key or (big.get("key") or big.get("part")) != key:
                continue
            a = big["mask"] > 0.5
            if min(a.sum(), b.sum()) and (a & b).sum() >= NESTED * min(a.sum(), b.sum()):
                big["mask"] = np.maximum(big["mask"], row["mask"])
                break
        else:
            out.append(dict(row))
    return out


TREE_SCHEMA = "artpipe.parttree/1"


def run_step(step, dest, resolve):
    """The `partsplit` step: whole parts of one figure, or of the `figures` main ones of a group, as `elements.json`, and
    `tree.json` with what moves with what. `tree.json` describes the main figure; `others` holds the reports of the rest."""
    import json

    import numpy as np
    from PIL import Image
    import layer_depth
    import layer_discover
    import layer_steps
    import part_held
    import part_mend
    import part_own
    import part_people
    import part_short
    import part_trees

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    source = layer_steps.load_source(resolve(step["input"]))
    path = dest / "source.png"                              # upright copy: the masks are on this canvas
    Image.fromarray(source).save(path)
    height, width = source.shape[:2]
    pose_doc = None
    if step.get("keypoints"):
        import keypoints

        pose_doc = json.loads(Path(resolve(step["keypoints"])).read_text(encoding="utf-8-sig"))
        if pose_doc.get("schema") != keypoints.SCHEMA or pose_doc.get("size") != [width, height]:
            raise ValueError("Register the keypoints and source on the same canvas")
    if step.get("elements"):
        elements, _ = layer_discover.load_elements(resolve(step["elements"]), size=(width, height))
        element = step.get("element")
    else:
        with Image.open(resolve(step["mask"])) as im:
            mask = np.asarray(im.getchannel("A") if im.mode == "RGBA" else im.convert("L"), np.float32) / 255
        if mask.shape != (height, width):
            raise ValueError(f"mask must have the picture's size {width}x{height}")
        element = step.get("element") or "figure"
        elements = [{"name": element, "role": "figure", "kind": "figure", "figure": None, "mask": mask, "score": 1.0,
                     "box": part_own._box(mask > 0.5), "source": "caller"}]
    depth = layer_depth.estimate([str(path)])[0] if step.get("depth") else None
    work, pose = dest / "part_split", part_people.Pose()
    options = {"engine": step.get("engine", "sam3")}
    figures, crowd = [], {}
    if step.get("parts") or step.get("body"):
        row = _figure_row(elements, element)
        if step.get("body") in (None, "person"):
            figures, crowd = part_people.split_figures(path, row, step.get("figures") or 1, pose=pose,
                                                       find=part_people.segmented(work / "people", **options))
            elements = [f for e in elements for f in (figures if e is row else [e])]
        else:
            figures = [row]
    mended = {}
    for f in figures:                                       # a segmenter tears thin cloth, and leaves crumbs beside it
        had = f["mask"] > 0.5
        whole, facts = part_mend.mend(source[..., :3], had, others=crowd["all"] & ~had if "all" in crowd else None,
                                      alpha=source[..., 3] if source.shape[2] > 3 else None)
        if any(facts.values()):
            f["mask"], mended[f["name"]] = np.where(whole != had, whole, f["mask"]).astype(np.float32), facts
    names = [f["name"] for f in figures] or [element]
    near = {}
    if step.get("parts") and not step.get("body"):
        for f in figures:
            own = f["mask"] > 0.5
            near[f["name"]] = {"points": pose.points(source[..., :3], own), "others": crowd["all"] & ~own if "all" in crowd else None}
    crowd.pop("all", None)
    saved = {}
    if step.get("body"):
        import part_levels
        used = set()

        def supplied_pose(rgba, mask, body):
            trusted, facts = part_people.saved_pose(pose_doc, mask)
            if facts is None or facts["subject"] in used:
                raise ValueError("Cannot match a unique saved keypoints person to each figure")
            used.add(facts["subject"])
            saved[names[len(saved)]] = facts
            return trusted

        results = part_levels.split_figures(
            [{"image": path, "elements": elements, "element": n, "body": step["body"], "detail": step.get("detail"),
              "parts": step.get("parts"), "phrases": step.get("phrases"), "sides": step.get("sides"), "depth": depth} for n in names],
            out_root=work, pose=supplied_pose if pose_doc is not None else None, **options)
    else:
        results = whole_many([{"image": path, "elements": elements, "element": n, "parts": _asked(step), "depth": depth,
                               "sides": step.get("sides"), "parents": step.get("parents"),
                               "head_things": step.get("head_things", True), "phrases": step.get("phrases"), **near.get(n, {})} for n in names],
                             out_root=work, **options)
    out, tree, points, reports = list(elements), [], {}, {}
    hold = step.get("held", True) and figures and step.get("body") in (None, "person")
    for k, (rows, report) in enumerate(results):
        figure = rows[0]["name"][:-len(part_own.BODY) - 1]
        whole = np.any([r["mask"] for r in rows], axis=0)
        if figure in mended:
            report["mended"] = mended[figure]
        if pose_doc is not None:
            report["keypoints"] = saved[figure]
        lacking, missing = [], []
        if figures and step.get("body") in (None, "person"):
            seen = {n: tuple(v) for n, v in report["points"].items()} if step.get("body") else pose.points(source[..., :3], whole)
            lacking = part_short.short(rows, seen) if seen else []
            missing = part_short.absent(rows, seen) if seen else []
            words = (*((part_held.HAND, *part_held.HELD, *part_held.WORN) if hold and seen else ()), *(part_short.WORDS if lacking or missing else ()))
            found, lost = {}, None
            if words:                                           # one load of the model answers for things and clothes
                try:
                    found = part_held.finder(work / "held" / figure, words=words, **options)(path, whole)
                except FileNotFoundError as exc:                # the cut itself is done: say what is not in it
                    lost = exc
            asked = [t["name"] for t in part_trees.tree("person", "fine", step.get("parts")) if t["level"] == "limbs"] if step.get("body") else list(part_specs(step["parts"]))
            lines, report["findings"] = part_people.check(rows, whole, seen, asked, told={f["side"] + f.get("word", "arm") for f in lacking + missing})
            report.setdefault("parts", lines)
            report.setdefault("points", {n: [round(float(v), 3) for v in p] for n, p in seen.items() if not n[-1].isdigit()})
            if pose.missing:
                report["pose_missing"] = pose.missing
        if hold and seen:
            clear = source[..., 3] < 128 if source.shape[2] > 3 else np.zeros((height, width), bool)
            taken = np.any([clear, *(r["mask"] for other, _ in results if other is not results[k][0] for r in other)], axis=0)
            if lost:
                report["findings"].append(f"held: not looked for, because the model's files are missing ({lost}). What the hands hold is in no part")
            things, doubts = part_held.pick(source[..., :3], found, rows, seen, others=taken)
            if things:
                rows = part_held.add(rows, things, taken, source[..., :3])
                whole = np.any([r["mask"] for r in rows], axis=0)
                results[k] = rows, report
                report["held"] = [{"name": r["name"], "score": r["score"], "held_by": r["held_by"], "moves_with": r["parent"]} for r in rows if r.get("held_by") is not None]
            report["findings"] += doubts
        elif hold and pose.missing:
            report["findings"].append(f"held: not looked for, because the pose model does not run ({pose.missing}). What the hands hold is in no part")
        if lacking or missing:                                  # after the held things: one of them can hide a limb
            rows, made, lost_arms = part_short.restore(rows, found, part_short.absent(rows, seen), seen)
            rows, report["short"], short = part_short.repair(source[..., :3], rows, found, part_short.short(rows, seen))
            report["short"].update(made)
            results[k] = rows, report
            report["findings"] += lost_arms + short
        out = _with_parts(out, figure, rows, whole)
        tree += _tree(figure, rows)
        points[figure], reports[figure] = report.pop("points", {}), report
    layer_discover.save_elements(out, dest, size=(width, height), source=Path(str(step["input"])).name)
    pivots = {t["name"]: {"x": t["joint"]["x"], "y": t["joint"]["y"], "source": "part_own", "parent": t["parent"]}
              for t in tree if t["joint"]}
    main = next(iter(reports))
    doc = {"schema": TREE_SCHEMA, "width": width, "height": height, "figure": main, "parts": tree, "pivots": pivots,
           "points": points[main], "report": {**reports[main], **({"crowd": crowd} if crowd.get("people", 0) > 1 else {})}}
    if len(reports) > 1:
        doc["others"] = {n: {"points": points[n], "report": reports[n]} for n in reports if n != main}
    (dest / "tree.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    layer_steps._preview(source, [r for rows, _ in results for r in rows], dest / "preview.png")
    path.unlink()
    return dest / "elements.json"


def _figure_row(elements, element):
    """The row of `elements` that is the figure: by name, or the only one there is."""
    if element is not None:
        return _chosen(elements, element)[0]
    figures = [e for e in elements if e.get("role") == "figure"] or [e for e in elements if e.get("role") != "part"]
    if len(figures) != 1:
        raise ValueError(f"element is needed: one of {sorted(e['name'] for e in figures)}")
    return figures[0]


def _full(figure, rows):
    """{row name: its name with the figure in front}; the body has it already."""
    return {r["name"]: r["name"] if r is rows[0] else f"{figure}_{r['name']}" for r in rows}


def _with_parts(elements, figure, rows, whole):
    """`elements` with this figure's whole mask and its new part rows in place of older ones."""
    import numpy as np
    import part_own

    full, out = _full(figure, rows), []
    for e in elements:
        if e["name"] == figure:
            out.append({**e, "mask": whole.astype(np.float32), "alpha": None, "matte": None, "box": part_own._box(whole)})
            out += [{**r, "name": full[r["name"]], "role": "part", "kind": "part", "figure": figure, "parent": full[r["parent"]],
                     "mask": r["mask"].astype(np.float32), "source": r.get("source") or "caller",
                     "stratum": r.get("stratum") or "none"} for r in rows[1:]]
        elif not (e.get("role") == "part" and figure in (e.get("figure"), e.get("parent"))):
            # What the figure gained at its border leaves the scene element behind it.
            out.append({**e, "mask": np.where(whole & (e["mask"] < 1), 0, e["mask"]).astype(np.float32)}
                       if e.get("role") == "background" else e)
    return out


def _tree(figure, rows):
    full = _full(figure, rows)
    return [{"name": full[r["name"]], "parent": full.get(r["parent"]), "joint": r["joint"], "stratum": r["stratum"] or "none",
             "stratum_of": f"{figure}_{r['stratum_of']}" if r.get("stratum_of") else None,
             "moves": [full[m] for m in r["moves"]], "box": r["box"], "area": r["area"],
             **({"part": r["part"]} if r.get("part") else {}),
             **({"held_by": [full[n] for n in r["held_by"]]} if r.get("held_by") is not None else {})} for r in rows]


def warnings(dest):
    """What looks wrong in the finished step, for whoever ran it."""
    import json
    import part_find
    doc = json.loads((Path(dest) / "tree.json").read_text(encoding="utf-8"))
    out = []
    for figure, report in {doc["figure"]: doc["report"], **{n: o["report"] for n, o in doc.get("others", {}).items()}}.items():
        out += [f"{figure}: {text}" for text in report.get("findings", [])]
        if left := part_find.note(report.get("finders", {}).get("missing")):
            out.append(f"{figure}: {left}")
    return out


def _asked(step):
    """{part name: phrase} from the step's `parts` and `phrases`, or None."""
    if not step.get("parts"):
        return None
    shapes.check(step["parts"], ["str", 1], "parts")
    phrases = step.get("phrases") or {}
    extra = sorted(set(phrases) - set(step["parts"]) - set(HEAD_THINGS))
    if extra:
        raise ValueError(f"phrases names {extra}, which are not in parts")
    return {p: phrases.get(p, p) for p in step["parts"]}         # phrases of head things go to `whole_many`


def check_step(step):
    """Raise ValueError when a `partsplit` step cannot run."""
    if step.get("keypoints") and step.get("body") != "person":
        raise ValueError("supplied keypoints require body=person")
    if bool(step.get("elements")) == bool(step.get("mask")):
        raise ValueError("give elements (elements.json) or mask (the figure's mask), not both")
    if step.get("mask") and not (step.get("parts") or step.get("body")):
        raise ValueError("mask needs parts (the part names to find inside the figure) or body (a ready part tree)")
    if (step.get("figures") or 1) > 1 and not (step.get("parts") or step.get("body")):
        raise ValueError("figures needs parts or body: rows that are already in elements belong to one figure")
    if (step.get("figures") or 1) > 1 and step.get("sides"):
        raise ValueError("sides holds points of one figure: split the others in steps of their own")
    if step.get("body"):
        import part_trees
        part_trees.tree(step["body"], step.get("detail") or "limbs", step.get("parts"))
        known = {r["name"] for r in part_trees.tree(step["body"], "fine")} | set(HEAD_THINGS)
        if set(step.get("phrases") or {}) - known:
            raise ValueError(f"phrases names {sorted(set(step['phrases']) - known)}; the {step['body']} tree has {', '.join(sorted(known))}")
        if step.get("parents") or step.get("head_things") is False:
            raise ValueError("parents and head_things cannot be set with body: the part tree has them")
    elif step.get("detail"):
        raise ValueError("detail needs body: person, quadruped, bird, robot or generic")
    if step.get("phrases") is not None:
        if not isinstance(step["phrases"], dict) or not step["phrases"]:
            raise ValueError("phrases must be a nonempty map")
        part_specs(step["phrases"])
    if step.get("parts") is not None:
        part_specs(_asked(step))
    elif step.get("phrases") and not step.get("body"):
        raise ValueError("phrases needs parts or body")
    for key in ("parents", "sides"):
        if step.get(key) is not None and not isinstance(step[key], dict):
            raise ValueError(f"{key} must be a map")
    for name, value in (step.get("parents") or {}).items():
        if value is not None and not isinstance(value, str):
            raise ValueError(f"parents.{name} must be a part name, or null for the body")
    for name, value in (step.get("sides") or {}).items():
        points = [p for side in ("front", "back") for p in (value.get(side) or ())] if isinstance(value, dict) else None
        if not points or set(value) - {"front", "back"} or not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) for p in points):
            raise ValueError(f'sides.{name} must be {{"front": [[x, y]], "back": [[x, y]]}}')
