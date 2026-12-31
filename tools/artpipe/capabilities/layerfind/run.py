"""Runtime for `layerfind`: the proposal (`layer_discover.propose`), the parts of a thing (`apart`), or named parts and the rig schema (`layer_steps`)."""
import json
from pathlib import Path

LEGACY = {"character": "figure", "shadow": "shadow", "reflection": "reflection", "scene": "scene"}

OFFERED = ("white", "yellow", "cyan", "magenta", "lime", "orange", "red", "deepskyblue")


def _proposal(path):
    """The proposal a caller means who gives its tree.json, as the rounds take it, instead of the elements.json beside it."""
    beside = Path(path).with_name("elements.json")
    return beside if Path(path).name == "tree.json" and beside.is_file() else path


def run(step, dest, resolve, render):
    import layer_steps

    if step.get("parts") or step.get("profile"):
        return layer_steps.run_find(step, dest, resolve)
    from capabilities.layerfind.plan import inputs

    if step.get("give_to"):
        import copy

        step = copy.deepcopy(step)
        for move, key, _ in inputs(step):
            move[key] = resolve(move[key])
    if step.get("engine") == "ming":
        import layer_ming

        return layer_ming.run(step, dest, resolve(step["input"]),
                              previous=resolve(step["within"]) if step.get("within") else None,
                              archive=resolve(step["takes_from"]) if step.get("takes_from") else None,
                              subject=resolve(step["subject"]) if step.get("subject") else None)
    return _propose(step, dest, resolve(step["input"]), _proposal(resolve(step["within"])) if step.get("within") else None)


def warnings(step, dest):
    return json.loads((dest / "find.json").read_text(encoding="utf-8")).get("warnings", [])


def _file_sha256(path: Path) -> str | None:
    import hashlib

    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _read_depth_file(path: Path):
    """Decode a depth image strictly by its file format / sample dtype, never by observed maximum value."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as im:
        mode = im.mode
        arr = np.asarray(im)
    if mode in ("I;16", "I;16B", "I;16L", "I") or arr.dtype == np.uint16 or np.issubdtype(arr.dtype, np.integer) and arr.dtype.itemsize >= 2:
        return arr.astype(np.float32) / 65535.0
    if mode == "L" or arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return arr.astype(np.float32)


def _load_saved_depth(elements_path: Path, *, source_sha256: str | None = None):
    """Read a previously saved depth map beside `elements.json` if it matches the source picture's content hash."""
    try:
        doc = json.loads(Path(elements_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if source_sha256 is not None:
        want = doc.get("source_sha256")
        if want is None and isinstance(doc.get("source"), str):
            want = _file_sha256(Path(elements_path).parent / doc["source"])
        if want is None or want != source_sha256:
            return None
    rel = doc.get("depth")
    if not isinstance(rel, str) or not rel:
        return None
    dpath = Path(elements_path).parent / rel
    if not dpath.is_file():
        return None
    return _read_depth_file(dpath)


def _assign_stable_ids(rows: list[dict], tree: dict, prior_ids: dict[str, str] | None = None,
                       reserved_ids: set[str] | list[str] | None = None) -> dict[str, str]:
    """Give every row and non-raster tree group node a strictly unique stable ID (L1, L2, ...).

    What was there before (`prior_ids`, plus tree groups and `reserved_ids`) is reserved first and keeps its
    ID; incoming rows carrying a taken or reserved ID receive a fresh ID instead of preempting an existing one.
    """
    prior = {k: str(v) for k, v in (prior_ids or {}).items() if isinstance(v, str) and v}
    prior_owner: dict[str, str] = {v: k for k, v in prior.items()}
    reserved: set[str] = set(prior.values()) | {str(v) for v in (reserved_ids or ()) if v}
    for rid in (tree.get("reserved_ids") or ()):
        if rid:
            reserved.add(str(rid))
    # Existing tree parts keep their own IDs unless another prior entity already owns that ID.
    for p in tree.get("parts") or ():
        if isinstance(p, dict) and p.get("id") and isinstance(p.get("name"), str):
            pname, pid = p["name"], str(p["id"])
            if pname not in prior and pid not in prior_owner:
                prior[pname] = pid
                prior_owner[pid] = pname
            reserved.add(pid)
    used: set[str] = set(reserved)
    counter = 1
    claimed_row_ids: set[str] = set()

    def fresh_id() -> str:
        nonlocal counter
        while f"L{counter}" in used or f"L{counter}" in claimed_row_ids:
            counter += 1
        lid = f"L{counter}"
        used.add(lid)
        claimed_row_ids.add(lid)
        return lid

    def alloc_unique(name: str, *, allow_existing: str | None = None) -> str:
        # 1. Existing prior identity for this exact name wins first.
        if name in prior and prior[name] not in claimed_row_ids:
            lid = prior[name]
            used.add(lid)
            claimed_row_ids.add(lid)
            return lid
        # 2. Incoming explicit ID on a brand-new entity is allowed ONLY if not reserved/owned by another entity.
        if allow_existing and allow_existing not in used and allow_existing not in claimed_row_ids:
            used.add(allow_existing)
            claimed_row_ids.add(allow_existing)
            prior.setdefault(name, allow_existing)
            return allow_existing
        # 3. Otherwise allocate a brand-new ID.
        lid = fresh_id()
        prior.setdefault(name, lid)
        return lid

    id_to_name: dict[str, str] = {}
    row_id_by_name: dict[str, str] = {}
    for r in rows:
        lid = alloc_unique(r["name"], allow_existing=str(r["id"]) if r.get("id") else None)
        r["id"] = lid
        id_to_name[lid] = r["name"]
        row_id_by_name.setdefault(r["name"], lid)
    seen_part_names: set[str] = set()
    for p in tree.get("parts") or ():
        if isinstance(p, dict) and isinstance(p.get("name"), str):
            pname = p["name"]
            if pname in row_id_by_name and pname not in seen_part_names:
                lid = row_id_by_name[pname]
            else:
                lid = alloc_unique(pname, allow_existing=str(p["id"]) if p.get("id") else None)
            p["id"] = lid
            seen_part_names.add(pname)
            id_to_name.setdefault(lid, pname)
    return id_to_name


def _propose(step, dest, picture, found=None):
    import layer_discover
    import layer_leftovers
    import layer_order
    import layer_stops
    import layer_signs
    import numpy as np
    from PIL import Image
    import source_recipe
    from layer_steps import load_source

    picture = Path(picture)
    source = load_source(picture)
    pic_sha = _file_sha256(picture)
    # Read picture's own generation recipe ONCE (only reuse from `found` if source content hash matches).
    recipe = None
    prior_ids: dict[str, str] = {}
    reserved_ids: set[str] = set()
    if found:
        want_sha = None
        try:
            fdoc = json.loads(Path(found).read_text(encoding="utf-8-sig"))
            want_sha = fdoc.get("source_sha256")
            if want_sha is None and isinstance(fdoc.get("source"), str):
                want_sha = _file_sha256(Path(found).parent / fdoc["source"])
            if want_sha is not None and pic_sha is not None and want_sha == pic_sha:
                recipe = fdoc.get("recipe")
            for e in (fdoc.get("elements") or ()):
                if isinstance(e, dict) and e.get("id"):
                    prior_ids[e["name"]] = str(e["id"])
                    reserved_ids.add(str(e["id"]))
            for rid in (fdoc.get("reserved_ids") or ()):
                if rid:
                    reserved_ids.add(str(rid))
            if isinstance(fdoc.get("tree"), str) and (Path(found).parent / fdoc["tree"]).is_file():
                tdoc = json.loads((Path(found).parent / fdoc["tree"]).read_text(encoding="utf-8-sig"))
                for rid in (tdoc.get("reserved_ids") or ()):
                    if rid:
                        reserved_ids.add(str(rid))
                for p in (tdoc.get("parts") or ()):
                    if isinstance(p, dict) and p.get("id"):
                        prior_ids.setdefault(p["name"], str(p["id"]))
                        reserved_ids.add(str(p["id"]))
        except (OSError, ValueError):
            pass
        if want_sha is not None and pic_sha is not None and want_sha != pic_sha:
            raise ValueError("Earlier proposal is from a different picture. Give a proposal made from this input.")
    # Estimate depth ONCE here (or reuse from `within` elements only if source content hash matches).
    depth_map = _load_saved_depth(found, source_sha256=pic_sha) if found else None
    rest_review = found and not (step.get("apart") or step.get("take")) and any(
        step.get(k) for k in ("review_rest", "give_to", "name_pieces"))
    if not rest_review and (depth_map is None or depth_map.shape != source.shape[:2]) and picture.is_file():
        depth_map = layer_discover.depth_of(picture)
    if recipe is None and picture.is_file():
        try:
            recipe = source_recipe.from_image(picture, online=False)
        except (OSError, ValueError):
            recipe = None

    vision, fact = layer_discover.vision_nouns([picture])[0] if step.get("vision") else ((), None)
    rows, tree = layer_discover.propose(picture, words=step.get("elements"), vision=vision, prompt=step.get("source_prompt"),
                                        workdir=dest, apart=step.get("apart"), found=found, depth=depth_map,
                                        priority=int(step.get("priority", 1)),
                                        only=bool(step.get("only")), tiles=bool(step.get("tiles")), take=step.get("take") or (),
                                        give_to=step.get("give_to"), review_rest=step.get("review_rest", False),
                                        name_pieces=step.get("name_pieces") or (),
                                        **{k: step[k] for k in ("small_size", "small_count") if step.get(k) is not None})
    if step.get("only") and found is None and any(r.get("role") == "scene" for r in rows):
        try:
            foreground = layer_discover._salient([picture], dest / "foreground", priority=int(step.get("priority", 1)))[0]
            named_masks = [r["mask"] > .5 for r in rows if r.get("role") not in ("scene", "shadow", "reflection")]
            cast_masks = [r["mask"] > .5 for r in rows if r.get("role") in ("shadow", "reflection")]
            if named_masks:
                from layer_own import grow
                explained = np.any(named_masks, axis=0)
                cand = (foreground > .55) & ~grow(explained, 2)
                kept, _ = layer_leftovers.keep_relevant(cand, named_masks, cast_masks, gap=3)
                rows, _ = layer_leftovers.scene_paint(rows, tree, kept, depth_map)
        except (OSError, RuntimeError) as exc:
            tree["unowned_scan"] = f"Salient foreground could not be measured: {str(exc)[:180]}"
    id_to_name = _assign_stable_ids(rows, tree, prior_ids=prior_ids, reserved_ids=reserved_ids)
    all_reserved = sorted(reserved_ids | set(id_to_name.keys()))
    if all_reserved:
        tree["reserved_ids"] = all_reserved
    if recipe is not None:
        tree["recipe"] = recipe
    if depth_map is not None:
        tree["depth"] = "depth.png"
    if pic_sha is not None:
        tree["source_sha256"] = pic_sha
    masks = ({**{k: v for k, v in r.items() if k not in ("soft", "whole")},
              "role": LEGACY.get(r["role"], "element"), "order": idx,
              "kind": "scene", "mask": _soft(r)} for idx, r in enumerate(rows))
    # Do not publish element references until the tree and previews have all been produced.
    import tempfile

    with tempfile.TemporaryDirectory(prefix="proposal-", dir=dest) as tmp:
        staging = Path(tmp)
        extra_doc = {"profile": "coarse", "tree": "tree.json"}
        if all_reserved:
            extra_doc["reserved_ids"] = all_reserved
        if pic_sha is not None:
            extra_doc["source_sha256"] = pic_sha
        if depth_map is not None:
            depth_u16 = np.clip(np.rint(np.clip(depth_map, 0.0, 1.0) * 65535.0), 0, 65535).astype(np.uint16)
            Image.fromarray(depth_u16).save(staging / "depth.png")
            extra_doc["depth"] = "depth.png"
        if recipe is not None:
            extra_doc["recipe"] = recipe
        layer_discover.save_elements(masks, staging, size=source.shape[1::-1], source=picture.name, extra=extra_doc)
        offered = tree.get("offers") or ()
        numbers = _sheet(source, rows, staging / "preview.png", offered, more_joins=int(tree.get("more_joins") or 0))
        for offer in offered:
            if "label" in offer:
                (staging / "offers").mkdir(exist_ok=True)
                Image.fromarray(offer["label"]).save(staging / "offers" / f"{offer['id']}.png")
                offer["label"] = f"offers/{offer['id']}.png"
        tree = layer_order.ask_open(rows, tree)
        _crops(source, rows, tree, staging / "questions")
        order_q = layer_order.render_unsure_sheet(source, rows, tree.get("unsure_orders") or (), staging / "questions")
        if order_q is not None:
            order_q = {**order_q, "sheet": f"questions/{order_q['sheet']}", "json": f"questions/{order_q['json']}"}
            tree["order_questions"] = order_q
        missing = []
        if gone := layer_stops.unfound(tree):           # a named thing without an outline is a question, not a gap
            layer_stops.missing_sheet(source, rows, gone, staging / "questions" / "missing.png")
            missing = [{k: v for k, v in q.items() if k not in ("weight", "key")} for q in layer_stops.missing_questions(gone, step["input"], "questions/missing.png", rounds=False)]
        tree["leftovers"] = layer_leftovers.sheets(source, rows, tree, staging / "questions" / "rest")
        if tree.get("unowned_scan"):
            tree["leftovers"]["scan"] = tree["unowned_scan"]
        (staging / "tree.json").write_text(json.dumps(tree, indent=1) + "\n", encoding="utf-8")
        seen = {"nouns": [p["name"] for p in vision], "parts": list(vision), **fact} if fact else None
        taken, assumed = layer_order.words(tree)
        told = layer_signs.words(rows, tree)
        report = {"engine": "sam3", "elements": len(rows), "names": [r["name"] for r in rows],
                  **({"order": {"taken": taken, "assumed": assumed}} if taken else {}),
                  **({"warnings": [*layer_stops.in_words(missing, ()), *told, *filter(None, [layer_order.to_check(assumed)])]} if assumed or told or missing else {}),
                  "ids": id_to_name, "numbers": numbers, **layer_discover.role_report(rows, tree["words"]),
                  "say": {r["name"]: r["say"] for r in rows}, "round": tree["round"], "questions": len(tree["questions"]),
                  **({"order_questions": order_q} if order_q is not None else {}), **({"missing": missing} if missing else {}),
                  "words": tree["words"], "not_found": [w["word"] for w in tree["words"] if not w["rows"]],
                  "leftovers": tree["leftovers"],
                  **({"named_pieces": tree["named_pieces"]} if "named_pieces" in tree else {}),
                  **({"apart": tree["apart"]} if tree.get("apart") else {}),
                  **({"give_to": tree["give_to"]} if tree.get("give_to") else {}),
                  **({"moves_with": {r["name"]: r["moves_with"] for r in rows if r.get("moves_with")}} if any(r.get("moves_with") for r in rows) else {}),
                  "look_again": tree.get("look_again") or [], "offers": [{k: o[k] for k in ("id", "kind", "about", "word", "count", "why") if k in o} for o in offered],
                  **({"more_joins": int(tree["more_joins"])} if tree.get("more_joins") else {}),
                  "sources": {r["name"]: r["source"] for r in rows}, **({"vision": seen} if seen else {})}
        (staging / "find.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        files = sorted((p for p in staging.rglob("*") if p.is_file()), key=lambda p: p.name == "elements.json")
        for path in files:
            target = dest / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
    return dest / "elements.json"


def _soft(row):
    """The finder's soft edge inside the row's own pixels and one pixel round them."""
    import numpy as np
    from layer_own import grow, place, window

    win = window(row["mask"], row["mask"].shape, 2)
    mask, soft = row["mask"][win], row["soft"][win]
    out = np.where(mask, np.maximum(soft, .51), np.where(grow(mask, 1), np.minimum(soft, .49), 0))
    return place(out.astype(np.float32), row["mask"].shape, win)


def _sheet(source, rows, path, offers=(), more_joins=0):
    """The picture, its things each in one colour with all they carry, and its numbered rows with offered splits, joins and
    groups marked by matching coloured outlines and labels (no crossing lines), plus a legend below the picture listing which
    numbers belong together. Returns {number: name}."""
    import cv2 as cv
    import numpy as np
    from PIL import Image, ImageColor, ImageDraw, ImageFont
    from scipy import ndimage

    rgb = source[..., :3]
    h, w = rgb.shape[:2]
    tint, whole, rng = np.zeros(rgb.shape), np.zeros(rgb.shape), np.random.default_rng(3)
    def _up_of(r):
        mw = r.get("moves_with")
        to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
        return to or r.get("parent") or r.get("of") or r.get("stratum_of")

    up, colour_map = {r["name"]: _up_of(r) for r in rows}, {}

    def root(name):
        seen = set()
        while up.get(name) and name not in seen:
            seen.add(name)
            name = up[name]
        return name

    def peak_of(mask, box=None):
        if box is not None:
            x0, y0, x1, y1 = (int(v) for v in box)
        else:
            ys = np.flatnonzero(mask.any(axis=1))
            if not ys.size:
                return 0, 0
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            xs = np.flatnonzero(mask[y0:y1].any(axis=0))
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
        if x1 <= x0 or y1 <= y0:
            return 0, 0
        sub = mask[y0:y1, x0:x1]
        if not sub.any():
            return (x0 + x1) // 2, (y0 + y1) // 2
        deep = ndimage.distance_transform_edt(np.pad(sub, 1))[1:-1, 1:-1]
        py, px = np.unravel_index(int(deep.argmax()), deep.shape)
        return x0 + int(px), y0 + int(py)

    def paint_outline(canvas, mask, col_rgb, width=3, box=None):
        if box is not None:
            x0, y0, x1, y1 = (int(v) for v in box)
        else:
            ys = np.flatnonzero(mask.any(axis=1))
            if not ys.size:
                return
            y0, y1 = int(ys[0]), int(ys[-1]) + 1
            xs = np.flatnonzero(mask[y0:y1].any(axis=0))
            x0, x1 = int(xs[0]), int(xs[-1]) + 1
        if x1 <= x0 or y1 <= y0:
            return
        pad = width + 1
        ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
        rx0, rx1 = max(0, x0 - pad), min(w, x1 + pad)
        sub = mask[ry0:ry1, rx0:rx1].astype(np.uint8)
        if not sub.any():
            return
        k_out = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
        k_in = cv.getStructuringElement(cv.MORPH_ELLIPSE, (3, 3))
        rim = (cv.dilate(sub, k_out) > 0) & ~(cv.erode(sub, k_in, borderType=cv.BORDER_CONSTANT, borderValue=0) > 0)
        canvas[ry0:ry1, rx0:rx1][rim] = col_rgb

    owner = np.full((h, w), -1)
    by_name, id_of, row_tint = {}, {}, {}
    for n, r in enumerate(rows):
        by_name[r["name"]] = r
        id_of[r["name"]] = str(r.get("id") or n)
        if r["role"] not in ("shadow", "reflection"):
            col_t = rng.integers(50, 256, 3)
            row_tint[r["name"]] = tuple(int(c) for c in col_t)
            tint[r["mask"]], owner[r["mask"]] = col_t, n
            whole[r["mask"]] = colour_map.setdefault(root(r["name"]), col_t)
    edge = np.zeros(owner.shape, bool)
    edge[1:] |= owner[1:] != owner[:-1]
    edge[:, 1:] |= owner[:, 1:] != owner[:, :-1]
    drawn_arr = np.where(edge[..., None], 0, .4 * rgb + .6 * tint).astype(np.uint8)

    # First paint crisp mask-hugging coloured outlines for every offer piece (no crossing lines).
    offer_tags = []   # (x, y, text, colour)
    fallback_rects = []  # (box, colour, width)
    legend = []       # (colour, id_text, detail_text)
    spots = {r["name"]: peak_of(r["mask"], r.get("box")) for r in rows}
    row_badge_count = {}

    def font_of(px):
        try:
            return ImageFont.load_default(size=px)
        except TypeError:
            return ImageFont.load_default()

    row_font_px = max(12, min(20, h // 60))
    tag_font_px = max(14, min(24, h // 48))
    leg_font_px = max(16, min(26, h // 44))
    row_font = font_of(row_font_px)
    tag_font = font_of(tag_font_px)
    leg_font = font_of(leg_font_px)

    def place_on_row(name, oid, col):
        if name not in spots:
            return
        x, y = spots[name]
        idx = row_badge_count.get(name, 0)
        row_badge_count[name] = idx + 1
        dy = row_font_px + 2 + idx * (tag_font_px + 2)
        offer_tags.append((max(2, min(w - 36, x - 6)), max(2, min(h - tag_font_px - 4, y + dy - 6)), oid, col))

    for k, o in enumerate(offers):
        col = OFFERED[k % len(OFFERED)]
        col_rgb = ImageColor.getrgb(col)
        oid = o["id"]
        kind = o.get("kind")
        lbl_arr = o.get("label") if isinstance(o.get("label"), np.ndarray) else None
        if kind == "join":
            about = [n for n in o.get("about", ()) if n in by_name]
            for name in about:
                paint_outline(drawn_arr, by_name[name]["mask"], col_rgb, width=2, box=by_name[name].get("box"))
                place_on_row(name, oid, col)
            joined = " + ".join(f"{id_of[n]} ({n})" for n in about)
            legend.append((col, oid, f"join: {joined}"))
        elif kind == "split":
            about = [n for n in o.get("about", ()) if n in by_name]
            n_pieces = len(o.get("pieces", ()))
            if lbl_arr is not None and lbl_arr.shape == (h, w) and int(lbl_arr.max()) > 0:
                piece_ids = [p for p in range(1, int(lbl_arr.max()) + 1) if (lbl_arr == p).any()]
                n_pieces = len(piece_ids)
                for p in piece_ids:
                    pm = lbl_arr == p
                    paint_outline(drawn_arr, pm, col_rgb, width=2)
                    px, py = peak_of(pm)
                    offer_tags.append((max(2, min(w - 36, px - 6)), max(2, min(h - tag_font_px - 4, py + row_font_px // 2)), oid, col))
            else:
                for at in o.get("pieces", ()):
                    fallback_rects.append(([int(v) for v in at], col, 3))
                    cx, cy = (int(at[0]) + int(at[2])) // 2, (int(at[1]) + int(at[3])) // 2
                    offer_tags.append((max(2, min(w - 36, cx - 6)), max(2, min(h - tag_font_px - 4, cy - 6)), oid, col))
            who = ", ".join(f"{id_of[n]} ({n})" for n in about)
            legend.append((col, oid, f"split: {who} ({n_pieces} pieces)"))
        elif kind == "group":
            about = [n for n in o.get("about", ()) if n in by_name]
            if lbl_arr is not None and lbl_arr.shape == (h, w) and (lbl_arr > 0).any():
                paint_outline(drawn_arr, lbl_arr > 0, col_rgb, width=2)
                px, py = peak_of(lbl_arr > 0)
                offer_tags.append((max(2, min(w - 36, px - 6)), max(2, min(h - tag_font_px - 4, py - 6)), oid, col))
            else:
                pieces = list(o.get("pieces", ()))
                for at in pieces:
                    fallback_rects.append(([int(v) for v in at], col, 2))
                if pieces:
                    at = max(pieces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                    cx, cy = (int(at[0]) + int(at[2])) // 2, (int(at[1]) + int(at[3])) // 2
                    offer_tags.append((max(2, min(w - 36, cx - 6)), max(2, min(h - tag_font_px - 4, cy - 6)), oid, col))
            who = ", ".join(f"{id_of[n]} ({n})" for n in about)
            cnt = o.get("count") or len(o.get("pieces", ()))
            word = o.get("word") or "items"
            legend.append((col, oid, f"group: {cnt} {word} on {who}"))

    drawn = Image.fromarray(drawn_arr)
    pen = ImageDraw.Draw(drawn)
    for rect, col, width in fallback_rects:
        pen.rectangle(rect, outline=col, width=width)
    for n, r in enumerate(rows):
        x, y = spots[r["name"]]
        if r["role"] in ("shadow", "reflection"):
            pen.rectangle([int(v) for v in r["box"]], outline="white")
        label = id_of[r["name"]]
        pen.text((int(x) - 6, int(y) - 6), label, fill="white", font=row_font, stroke_width=2, stroke_fill="black")
    for tx, ty, text, col in offer_tags:
        pen.text((int(tx), int(ty)), text, fill=col, font=tag_font, stroke_width=3, stroke_fill="black")

    if any(r.get("rest_of") for r in rows):
        legend.append(("#ffe815", "Rest", "Numbered pieces and crops are in questions/rest/ and find.json."))
    if more_joins > 0:
        legend.append(("#cccccc", "...", f"{more_joins} more join offer{'s' if more_joins != 1 else ''} not shown"))

    # Compact summary of linked pieces (`moves_with`), grouping multiple pieces of one part into a single line.
    linked_by_target: dict[str, list[dict]] = {}
    for r in rows:
        mw = r.get("moves_with")
        to = mw.get("to") if isinstance(mw, dict) else mw if isinstance(mw, str) else None
        if to:
            linked_by_target.setdefault(to, []).append(r)
    for target, items in linked_by_target.items():
        items_sorted = sorted(items, key=lambda r: -int(r.get("area") or r["mask"].sum()))
        t_lbl = f"{id_of[target]} ({target})" if target in id_of else target
        col_t = row_tint.get(target, (126, 200, 227))
        col_hex = f"#{col_t[0]:02x}{col_t[1]:02x}{col_t[2]:02x}"
        if len(items_sorted) == 1:
            r0 = items_sorted[0]
            mw0 = r0["moves_with"]
            why = f", {mw0['why']}" if isinstance(mw0, dict) and mw0.get("why") else ""
            legend.append((col_hex, id_of[r0["name"]], f"moves with {t_lbl}{why}"))
        else:
            ids = [id_of[r["name"]] for r in items_sorted]
            head = ", ".join(ids[:4])
            extra = f" +{len(ids) - 4}" if len(ids) > 4 else ""
            legend.append((col_hex, f"{head}{extra}", f"move with {t_lbl} ({len(ids)} pieces)"))

    total_w = 3 * w + 16
    cols, row_h, footer_h = 1, leg_font_px + 12, 0
    if legend:
        cols = 3 if total_w >= 2400 and len(legend) >= 4 else (2 if total_w >= 1200 and len(legend) >= 2 else 1)
        n_rows = (len(legend) + cols - 1) // cols
        footer_h = 20 + n_rows * row_h + 12
    out = Image.new("RGB", (total_w, h + footer_h), (24, 26, 30) if footer_h else "white")
    out.paste(Image.fromarray(rgb), (0, 0))
    out.paste(Image.fromarray((.3 * rgb + .7 * whole).astype(np.uint8)), (w + 8, 0))
    out.paste(drawn, (2 * w + 16, 0))
    if legend:
        fpen = ImageDraw.Draw(out)
        fpen.line([(0, h), (total_w, h)], fill=(80, 84, 92), width=2)
        col_w = (total_w - 32) // cols
        sw = max(14, leg_font_px - 2)
        for idx, (col, oid, detail) in enumerate(legend):
            r_idx, c_idx = divmod(idx, cols)
            x0 = 16 + c_idx * col_w
            y0 = h + 14 + r_idx * row_h
            fpen.rectangle([x0, y0 + 2, x0 + sw, y0 + 2 + sw], fill=col, outline="black")
            fpen.text((x0 + sw + 10, y0), f"{oid}: {detail}", fill="white", font=leg_font)
    out.save(path)
    return {id_of[r["name"]]: r["name"] for r in rows}


def _crops(source, rows, tree, folder):
    """One small picture per question: the place with the things it is about outlined. Adds `crop` to the question."""
    import numpy as np
    from PIL import Image
    from layer_own import grow

    names = {r["name"]: r for r in rows}
    for n, q in enumerate(tree["questions"], 1):
        folder.mkdir(exist_ok=True)
        x0, y0, x1, y1 = q["at"]
        pad = max(40, (max(x1 - x0, y1 - y0)) // 3)
        win = np.s_[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        shown = source[win][..., :3].copy()
        for name, colour in zip(q["about"], ((255, 40, 40), (40, 200, 255))):
            if name in names:
                mask = names[name]["mask"][win]
                shown[grow(mask, 2) & ~mask] = colour
        q["crop"] = f"questions/{n:02d}.png"
        Image.fromarray(shown).save(folder / f"{n:02d}.png")
