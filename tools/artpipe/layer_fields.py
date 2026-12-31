"""Shared exchange fields for part builders and the finished layer stack."""
from __future__ import annotations

from hashlib import sha256
import numpy as np

TREE = frozenset("""id say word of on parent side over stratum stratum_of depth joint joints material binding twins faces
                    motion opening plane size open box area moves held_by order clip_to strands hub shadow_move rest_only moved_only moves_with piece_of""".split())
RASTER = frozenset("completed made ways blend opacity visible group part provenance".split())
INPUT = frozenset("""name role order z score source extra mask alpha soft rgba front behind ming_rgba
                     depth_map carrier carried_mask figure _body _stratum _front segment_layer edge back""".split())
KNOWN = TREE | RASTER | INPUT | frozenset("""whole facts meta by word sure findings residual fade_over
                crease_y lid_skin_rgb sclera_rgb steps engine seed way report attempts paint_offer behind_layer caster receiver thick passes_edge_on
                occluder occluder_of residual_name""".split())
MOTION = frozenset("motion joint joints parent of on binding faces twins plane size opening held_by clip_to".split())
TREE_LISTS = ("bend_groups", "questions")


def strata(rows, pairs):
    """Carry a part's declared stratum or the direction of its measured relationships."""
    front, back = set(), set()
    for a, b in pairs:
        front.add(a)
        back.add(b)
    fronts, backs = front - back, back - front
    result = []
    for row in rows:
        name = row["name"]
        declared = row.get("stratum")
        result.append({**row, "stratum": declared if declared in ("front", "back") else
                       "front" if name in fronts else "back" if name in backs else "none"})
    return result


def write(value, dest, stem, folder="fields"):
    """Keep typed arrays outside JSON, including arrays in unknown fields."""
    count = 0  # Masks and corrections are mostly empty, so they are packed.

    def encode(item):
        nonlocal count
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("a carried raster cannot have object dtype")
            count += 1
            rel = f"{folder}/{stem}-{count}.npz"
            path = dest / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, a=item)
            return {"$raster": rel, "sha256": sha256(path.read_bytes()).hexdigest()}
        if isinstance(item, dict):
            return {k: encode(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [encode(v) for v in item]
        return item.item() if isinstance(item, np.generic) else item

    return encode(value)


def read(value, folder):
    if isinstance(value, dict):
        if set(value) == {"$raster", "sha256"}:
            from layerset import _doc_file

            path = _doc_file(folder, value["$raster"], "carried raster")
            if sha256(path.read_bytes()).hexdigest() != value["sha256"]:
                raise ValueError(f"{path.name} does not match its recorded digest")
            found = np.load(path, allow_pickle=False)
            return found if path.suffix == ".npy" else found["a"]
        return {k: read(v, folder) for k, v in value.items()}
    if isinstance(value, list):
        return [read(v, folder) for v in value]
    return value


def raster(value, row, shape, channels):
    """Place full-canvas or boxed producer pixels on the shared canvas."""
    a = np.asarray(value)
    if a.shape == (*shape, channels):
        return a.copy()
    box = row.get("box")
    if box is not None and len(box) == 4:
        x0, y0, x1, y1 = box
        if 0 <= x0 < x1 <= shape[1] and 0 <= y0 < y1 <= shape[0] and a.shape == (y1-y0, x1-x0, channels):
            full = np.zeros((*shape, channels), a.dtype)
            full[y0:y1, x0:x1] = a
            return full
    raise ValueError(f"raster of {row['name']!r} has shape {a.shape}; expected the canvas or its box")


def mask_alpha(mask, *, byte_alpha=False):
    a = np.asarray(mask)
    if a.dtype == np.uint8 and (byte_alpha or a.max(initial=0) > 1):
        return a.astype(np.float32) / 255
    return np.clip(a.astype(np.float32), 0, 1)


def _solved(row):
    return any(row.get(k) is not None for k in ("front", "rgba", "ming_rgba"))


def fold(rows):
    """A correction given as a row of its own, `of` a front, becomes a field of that front: it lies at the front's place."""
    names = {r.get("name") for r in rows}
    alone = [r for r in rows if r.get("residual") is not None and not _solved(r) and r.get("of") in names]
    given = {r["of"]: r for r in alone}
    if len(given) < len(alone):
        raise ValueError("a front can have one rest correction only")
    out = []
    for row in rows:
        more = given.get(row.get("name"))
        if any(row is r for r in alone):
            continue
        if more is not None:
            if row.get("residual") is not None:
                raise ValueError(f"{row['name']!r} has two rest corrections")
            row = {**row, "residual": more["residual"], "residual_name": more.get("name")}
            if more.get("fade_over") is not None:
                row["fade_over"] = more["fade_over"]
        out.append(row)
    return out


def checks(facts):
    """What the builder's own checks came to: `checked`, `not checked` or `failed` for each. Silence is `not checked`."""
    if not isinstance(facts, dict):
        return {}
    out = {}
    for name, got in (facts.get("checks") or {}).items():
        if isinstance(got, dict):
            passed = got.get("passed")
            out[name] = "failed" if passed is False else "checked" if passed and got.get("status", "checked") == "checked" else "not checked"
        else:
            out[name] = "not checked" if got is None else "checked" if got else "failed"
    return out


def resolved(rows):
    """Rows with finished paint, the finder's, or parts that stand alone: older segment rows take the older way."""
    carriers = {r.get("name") for r in rows if r.get("role") not in ("part", "shadow")}
    return any(any(r.get(k) is not None for k in ("front", "rgba", "ming_rgba", "clip_to"))
               or r.get("soft") is not None
               or (r.get("role") == "part" and r.get("figure") not in carriers
                   and any(r.get(k) is not None for k in ("alpha", "soft", "opacity", "order", "parent")))
               for r in rows)


def metadata(layer, row):
    """Bind discovery and resolved rows through the same field vocabulary."""
    notes = {k: v for k, v in row.items() if k not in TREE | RASTER | INPUT and v is not None}
    depth = row.get("depth")
    if depth is not None and np.ndim(depth) == 2:
        layer.depth = depth
    elif row.get("depth_map") is not None:
        layer.depth = row["depth_map"]
    for key in RASTER:
        if row.get(key) is not None:
            value = row[key]
            if key == "made" and np.asarray(value).dtype == bool:
                value = np.asarray(value, dtype=np.uint8)
            setattr(layer, key, value)
    if layer.made is not None and row.get("completed") is None:
        layer.completed = layer.made > 0
    source = row.get("source")
    if source is not None:
        layer.source = source if isinstance(source, dict) else {**layer.source, "step": source}
    if notes or row.get("extra"):
        layer.extra = {**layer.extra, **(row.get("extra") or {})}
        if notes:
            layer.extra["carry"] = {**layer.extra.get("carry", {}), **notes}
    fields = {k: v for k, v in row.items() if k in TREE and v is not None and not (k == "depth" and np.ndim(v) == 2)}
    if layer.role == "shadow":
        for key, alias in (("of", "caster"), ("on", "receiver")):
            candidate = row.get(alias, layer.source.get(alias))
            if key not in fields and isinstance(candidate, str):
                fields[key] = candidate
    return fields



def tree_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: tree_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [tree_value(v) for v in value]
    return value

def attach_tree(out, entries, tree=None):
    import layer_tree

    if tree is None and not any(set(fields) & (MOTION | {"say", "material", "over", "order"})
                                or any(row.get(k) for k in TREE_LISTS) for _, row, fields in entries):
        return
    enriched = tree_value(tree or {})
    for key in TREE_LISTS:
        items = list(enriched.get(key) or ())
        for _, row, _ in entries:
            for item in tree_value(row.get(key) or ()):
                if item not in items:
                    items.append(item)
        if items or key in enriched or any(key in row for _, row, _ in entries):
            enriched[key] = items
    prior = layer_tree.row_map(enriched)
    parts = dict(prior)
    raster_rows = {la.name for la, _, _ in entries}
    for la in out.layers:
        if la.role == "background" and la.name not in raster_rows:
            parts.setdefault(la.name, {"name": la.name, "role": "scene", "box": la.bbox()})
    for la, row, fields in entries:
        prior_row = prior.get(la.name, {})
        role = prior_row.get("role") or row.get("role")
        if role not in layer_tree.ROLES:
            role = {"figure": "character", "background": "scene"}.get(role, "object")
        if la.name != row["name"]:
            fields = {**fields, "box": la.bbox()}
            if row.get("_body"):
                parts.setdefault(row["name"], {"name": row["name"], "role": role})
        merged = {"name": la.name, **tree_value(fields), **prior_row, "role": role}
        if la.id and not merged.get("id"):
            merged["id"] = la.id
        elif merged.get("id") and not la.id:
            la.id = str(merged["id"])
        parts[la.name] = merged
        if "box" not in parts[la.name] and la.bbox() is not None:
            parts[la.name]["box"] = la.bbox()
    # Ensure no child row lacks its parent group in tree["parts"].
    changed = True
    while changed:
        changed = False
        for prow in list(parts.values()):
            parent_ref = prow.get("parent")
            if isinstance(parent_ref, str) and parent_ref and parent_ref not in parts:
                parts[parent_ref] = {"name": parent_ref, "role": "object", "parent": None}
                changed = True
    out.tree = {"schema": layer_tree.SCHEMA, "width": out.width, "height": out.height, **enriched,
                "parts": list(parts.values())}


def assemble(source, rows, *, profile, name, tree=None):
    """Assemble solved RGBA and disjoint ownership mattes, back to front. The caller's order stays as given."""
    import layer_cleanup
    import layer_tree
    import layerset

    h, w = source.shape[:2]
    shape = h, w
    rows = fold(rows)
    rgb = source[..., :3]
    source_alpha = source[..., 3] if source.shape[2] == 4 else np.full(shape, 255, np.uint8)
    out = layerset.LayerSet(w, h, profile="coarse" if profile == "coarse" else "rig", source={"name": name, "carried_fields": True})
    entries, prepared = [], []
    for i, row in sorted(enumerate(rows), key=lambda pair: pair[1].get("z", pair[1].get("order", pair[0]))):
        flags = row.get("facts") or {}
        row = {**row, "blend": row.get("blend", flags.get("blend", "normal"))}
        if not row.get("name"):
            candidate = flags.get("name")
            row["name"] = candidate if layerset.valid_layer_name(candidate) else f"part_{i+1}"
        colour = row.get("front")
        if colour is None:
            if row.get("soft") is not None and row.get("rgba") is not None:
                row.setdefault("ming_rgba", row["rgba"])
            else:
                colour = row.get("rgba")
        if colour is not None:
            rgba = raster(colour, row, shape, 4)
        else:
            # `alpha` is opacity. The finder's `soft` only says how sure it is; its `mask` gives each pixel one owner.
            key = next((k for k in ("alpha", "mask", "soft") if row.get(k) is not None), None)
            if key is None:
                continue
            alpha = row[key]
            authored = key != "mask"
            a = mask_alpha(alpha, byte_alpha=authored)
            if not authored:
                a = np.minimum(a, source_alpha.astype(np.float32) / 255)
            rgba = np.dstack((rgb, np.rint(a * 255).astype(np.uint8)))
        prepared.append((row, rgba, colour is None))
    above = np.zeros(shape, bool)
    for row, rgba, owned in reversed(prepared):
        if row.get("occluder") is not None:  # What stands before the front, unless a row above owns it already.
            before = raster(row["occluder"], row, shape, 4)
            before[above] = 0
            row["occluder"] = before if before[..., 3].any() else None
        if owned and row.get("ming_rgba") is not None:
            row["paint_offer"] = raster(row["ming_rgba"], row, shape, 4)
        if owned and row.get("whole") is not None:
            hidden = np.asarray(row["whole"], bool) & above & (rgba[..., 3] == 0)
            offer = row.get("paint_offer")
            flat = row.get("lid_skin_rgb", row.get("sclera_rgb"))
            if offer is not None:
                hidden &= offer[..., 3] > 0
                rgba[hidden] = offer[hidden]
            elif flat is not None:
                rgba[hidden, :3] = flat
                rgba[hidden, 3] = 255
            else:
                hidden[:] = False
            if hidden.any() and row.get("made") is None:
                row["ways"] = [*(row.get("ways") or ()), {"way": "flat" if offer is None else "offer", "engine": str(row.get("source") or "")}]
                row["made"] = hidden.astype(np.uint8) * len(row["ways"])
        if row["blend"] == "normal" and row.get("opacity", 1) == 1 and row.get("visible", True):
            above |= rgba[..., 3] == 255
    used = {r["name"] for r, _, _ in prepared}
    has_plate = "background" in used or any(r.get("behind") is not None or r.get("role") in ("scene", "background") for r, _, _ in prepared)

    def spare(label):
        while label in used:
            label += "_"
        used.add(label)
        return label

    unnamed = {}
    if prepared:
        clear = np.ones(shape, np.float32)
        prepared_by_name = {r["name"]: (r, px) for r, px, _ in prepared}
        for row, rgba, _ in prepared:
            if row.get("visible", True):
                alpha = rgba[..., 3] * (row.get("opacity", 1) / 255)
                clip = row.get("clip_to")
                if isinstance(clip, str) and clip in prepared_by_name:
                    receiver, pixels = prepared_by_name[clip]
                    alpha *= pixels[..., 3] * (receiver.get("opacity", 1) / 255)
                elif clip is not None and not isinstance(clip, str):
                    alpha *= mask_alpha(clip)
                clear = np.maximum(0, clear - alpha) if row["blend"] == "add" else clear * (1 - alpha)
            if row.get("occluder") is not None:
                clear = clear * (1 - row["occluder"][..., 3] / 255)
        missing = np.maximum(source_alpha / 255 - (1 - clear), 0)
        fill = np.divide(missing, clear, out=np.zeros_like(missing), where=clear > 0)
        if has_plate:  # Its own layers should cover the picture; one level of rounding is no hole.
            for row, _, _ in prepared:
                if row.get("behind") is not None:
                    fill = np.where(raster(row["behind"], row, shape, 4)[..., 3] > 0, 0, fill)
        fill = np.where((missing > 1.5 / 255) | ((source_alpha == 255) & (not has_plate)), fill, 0)
        if not has_plate or (fill > .5 / 255).any():
            plate = out.add(spare("unnamed" if has_plate else "background"), np.dstack((rgb, np.rint(fill * 255).astype(np.uint8))),
                            role="background")
            entries.append((plate, {"name": plate.name, "role": "scene"}, {}))
            if has_plate:
                unnamed = {plate.name: {"px": int((plate.alpha > 0).sum()), "box": plate.bbox()}}
    for row, rgba, _ in prepared:
        role = row.get("role")
        if row.get("behind") is not None:
            behind = raster(row["behind"], row, shape, 4)
            if source.shape[2] == 4 and row["blend"] in ("normal", "add") and row.get("opacity", 1) == 1:
                front_a, back_a = rgba[..., 3] / 255, behind[..., 3] / 255
                shown_back = back_a * (1 - front_a) if row["blend"] == "normal" else back_a
                coverage = np.minimum(1, front_a + shown_back)
                limit = source_alpha / 255
                factor = np.divide(limit, coverage, out=np.ones_like(coverage), where=coverage > limit)
                front_a = np.rint(front_a * factor * 255) / 255
                shown_back *= factor
                if row["blend"] == "normal":
                    shown_back = np.divide(shown_back, 1 - front_a, out=np.zeros_like(shown_back), where=front_a < 1)
                rgba[..., 3] = np.rint(front_a * 255).astype(np.uint8)
                behind[..., 3] = np.rint(np.clip(shown_back, 0, 1) * 255).astype(np.uint8)
            row["behind_layer"] = spare(row["name"] + "_behind")
            plate = out.add(row["behind_layer"], behind, role="element")
            entries.append((plate, {"name": plate.name, "role": "object"}, {"say": f"what lies behind {row['name']}"}))
        faces = dict(row.get("faces") or {})
        for side in ("back", "edge"):
            if row.get(side) is None:
                continue
            pixels = raster(row[side], row, shape, 4)
            if faces.get(side) in used:  # The caller also supplied a named face row.
                continue
            faces[side] = spare(faces.get(side, row["name"] + "_" + side))
            out.add(faces[side], pixels, role="part", visible=False)
        if faces:
            row["faces"] = faces
        clip = row.get("clip_to")
        if clip is not None and not isinstance(clip, str):
            alpha = np.asarray(clip)
            if alpha.shape != shape:
                raise ValueError(f"clip mask of {row['name']!r} must match the canvas")
            clip_name = spare(row["name"] + "_clip")
            matte = np.zeros((*shape, 4), np.uint8)
            matte[..., 3] = np.rint(mask_alpha(alpha) * 255).astype(np.uint8)
            anchor = out.add(clip_name, matte, role="effect", visible=False)
            entries.append((anchor, {"name": clip_name, "role": "effect"}, {"parent": row.get("parent")}))
            row["clip_to"] = clip_name
        if role in layer_tree.ROLES:
            role = layer_tree.layer_role(role, has_parent=bool(row.get("parent")))
        role = role if role in layerset.ROLES else "element"
        if row.get("fade_over") is None and (row.get("facts") or {}).get("fade_over") is not None:
            row["fade_over"] = row["facts"]["fade_over"]
        if row.get("residual") is not None:
            row["residual"] = raster(row["residual"], row, shape, 3)
            if not np.issubdtype(row["residual"].dtype, np.signedinteger) or np.abs(row["residual"].astype(float)).max(initial=0) > 255:
                raise ValueError("a rest residual must be signed integer RGB in -255..255")
        before = row.pop("occluder", None)
        la = out.add(row["name"], rgba, role=role, side=row.get("side"))
        entries.append((la, row, metadata(la, row)))
        if before is not None:  # Its own thing: nothing carries it, so it stays when the front moves.
            stands = out.add(spare(row["name"] + "_occluder"), before, role="element", extra={"carry": {"occluder_of": la.name}})
            entries.append((stands, {"name": stands.name, "role": "object"}, {"say": f"what stands before {la.name}"}))
    attach_tree(out, entries, tree)
    rest = layer_cleanup.rest_error(out, np.dstack((rgb, source_alpha)))
    return out, {"layers": [{"name": la.name, "role": la.role} for la in out.ordered()],
                 "order": [la.name for la in out.ordered()], "pairs": [], "strata": [], "renamed": [],
                 "mended": {}, "unnamed": unnamed, "rest": rest, "fields": inventory(out)}


def inventory(layers):
    return {la.name: {"fields": sorted(carried), "unknown": sorted(set(carried) - KNOWN),
                      **({"checks": found} if (found := checks(carried.get("facts"))) else {})}
            for la in layers.layers if (carried := la.extra.get("carry"))}


def export_notes(layers, formats):
    carried = inventory(layers)
    tree_rows = {r["name"]: r for r in (layers.tree or {}).get("parts", ())}
    has_new_motion = any(r.get("clip_to") or (r.get("motion") or {}).get("kind") == "scale_from"
                         for r in tree_rows.values())
    if not carried and not layers.source.get("carried_fields") and not has_new_motion:
        return {}
    per_layer = {la.name: sorted(set(carried.get(la.name, {}).get("fields", ())) |
                                (set(tree_rows.get(la.name, {})) & MOTION))
                 for la in layers.layers if la.name in carried or set(tree_rows.get(la.name, {})) & MOTION}
    native = {fmt: per_layer for fmt in formats if fmt not in ("png", "parts")}
    for fmt, rows in native.items():
        if fmt not in ("spine", "dragonbones"):
            native[fmt] = {name: sorted(set(fields) | ({"motion.scale_from"}
                               if (tree_rows.get(name, {}).get("motion") or {}).get("kind") == "scale_from" else set()))
                           for name, fields in rows.items()}
    if "psd" in native:
        native["live2d"] = native["psd"]
    return native


def keep_empty(row):
    return any(row.get(k) is not None for k in MOTION | RASTER) or bool(set(row) - KNOWN)


def shadow_fields(layers, report):
    """Bind generated shadow facts even when the shadow builder returns a finished stack."""
    if not isinstance(report, list):
        return
    by = {layer.name: layer for layer in layers.layers}
    entries = []
    for facts in report:
        layer = by.get(facts.get("name"))
        if layer is None or layer.role != "shadow":
            continue
        row = {"name": layer.name, "role": "shadow", "facts": facts}
        for key in ("caster", "receiver"):
            if isinstance(facts.get(key), str) and facts[key] in by:
                row[key] = facts[key]
        fields = metadata(layer, row)
        entries.append((layer, row, {k: v for k, v in fields.items() if k not in ("on", "of") or v in by}))
    if not entries:
        return
    names = {la.name for la, _, _ in entries}
    entries = [(la, {"name": la.name, "role": la.role}, {}) for la in layers.layers if la.name not in names] + entries
    attach_tree(layers, entries, layers.tree)
