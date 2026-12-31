"""One piece of work on one layer of a finished set; everything else stays as it is.

`run(layers, picture, do, name, ...)` does one of `PLACES` and returns `(LayerSet, report)`. The caller names the layer, says in
words what it is or what is missing, looks at the result, and decides what comes next: there is no fixed order. The set
that came in is never changed, so the same work can be done again with other words. `before=` does that on a later set:
the layer comes back as it was there, and what was done to other layers since then stays. `along=` first joins other layers
to it, where the thing was found in pieces that are no use.

A place only calls the module that does the work and puts the answer in, in one of three ways:
- `swap`: the layer becomes several, which together show and hide the very same pixels. Its name becomes their group.
- `lay`: the layer gets paint where others cover it.
- a set of the module's own, of which only the layers that the work concerns may differ.
Then `check` compares every other layer byte by byte and the whole with the picture. What fails is `Refused`."""
from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import layer_signs

REST = 0.4            # levels a pixel may shift where new paint lies half open under a soft edge
KEPT = 0.5            # least share of its own pixels that a thing keeps when it is made whole
COVERED = 0.05        # least cover above a pixel before paint may be laid there
# work: (module, what it does)
PLACES = {
    "apart": ("layer_apart", "take a thing apart into its parts"),
    "eyewear": ("layer_own", "open clear lenses in eyewear carried by a whole head"),
    "creature": ("part_creature", "take an animal or creature apart along its limbs"),
    "clear": ("layer_clear", "split something see-through into itself and what shows through it"),
    "give": ("layer_fields", "put a finished set, such as a garment prepared elsewhere, in the place of the layer"),
    "whole": ("layer_rounds", "peel covers off the picture and complete the thing whole through rounds lift"),
    "hidden": ("layer_rounds", "paint the hidden part of the layer again"),
    "under": ("joint_under", "paint what a moving part uncovers at its joint"),
    "gaps": ("layer_gaps", "open the gaps in the thing so that what lies behind shows through"),
    "shadow": ("layer_shadow", "lift the shadow the thing casts off the ground"),
    "give_to": ("layer_own", "reassign mis-owned pixels to another layer by point, box, piece, or mask"),
    "back": ("layer_fields", "put the layer back as it was in `before`"),
}
SPLITS = ("apart", "creature", "clear", "give")


class Refused(ValueError):
    """The work was not taken, and the set is as it was."""


def missing(do):
    """A sentence when the module for this work is not part of this version, else None."""
    if do not in PLACES:
        return f"There is no work called {do!r}. There are {', '.join(PLACES)}."
    module, says = PLACES[do]
    if importlib.util.find_spec(module) is None:
        return f"`{do}` ({says}) cannot be done yet: its module `{module}` is not in this version. The other steps work without it."
    return None


def mode_status():
    """Report which mode modules are present in this installation."""
    return {
        do: {"status": "not in this version" if missing(do) else "available",
             "module": module, "summary": says}
        for do, (module, says) in PLACES.items()
    }


# -- the set -------------------------------------------------------------------------------------------
def row(tree, name):
    return next((p for p in (tree or {}).get("parts", ()) if p["name"] == name), None)


def flat(layers, keep):
    """The composite of the layers `keep` says yes to."""
    part = layers.copy()
    part.layers = [la for la in part.layers if keep(la)]
    return part.composite()


def cover(layers, name, *, omit_roles=()):
    """How much of each pixel the solid layers above `name` hide, 0 to 1."""
    import numpy as np

    order, open_ = layers.ordered(), np.ones((layers.height, layers.width))
    clips = None
    if layers.has_clips():
        from layer_move import Stack
        clips = Stack(layers)
    for la in order[[la.name for la in order].index(name) + 1:]:
        if la.visible and la.blend == "normal" and la.role not in omit_roles and not la.extra.get("rest_only"):
            box = la.bbox()
            if clips is not None and box is not None and (row(layers.tree, la.name) or {}).get("clip_to"):
                x0, y0, x1, y1 = box
                open_[y0:y1, x0:x1] *= 1 - clips.rest_alpha(la.name)
            else:
                open_ *= 1 - la.alpha / 255 * la.opacity
    return 1 - open_


def join(layers, name, others):
    """`name` and the layers `others` as one layer called `name`, where the topmost of them lay."""
    import copy
    import numpy as np
    import layer_tree

    out, mine = layers.copy(), {name, *others}
    if unknown := sorted(set(others) - set(layers.names())):
        raise Refused(f"There is no layer {unknown[0]!r}. There are {', '.join(layers.names())}.")
    parts = [la for la in layers.ordered() if la.name in mine]
    if any(la.blend != "normal" or la.opacity != 1 or not la.visible or "residual" in la.extra.get("carry", {}) for la in parts) or \
            any(p.get("clip_to") for p in (layers.tree or {}).get("parts", ()) if p["name"] in mine):
        raise Refused(f"{', '.join(sorted(mine))} cannot be joined: one of them is hidden, half clear, a shadow or cut to another's shape.")
    made, ways = np.zeros((layers.height, layers.width), np.int32), []
    for la in parts:
        own = la.made.astype(np.int32) if la.made is not None else made * 0
        made = np.where(la.alpha > 127, np.where(own > 0, own + len(ways), 0), made)
        ways += copy.deepcopy(la.ways)
    used = np.unique(made[made > 0])
    if len(used) > 255:
        raise Refused(f"{', '.join(sorted(mine))} were painted in too many ways to be joined.")
    to = np.zeros(int(used.max(initial=0)) + 1, np.uint8)
    to[used] = np.arange(1, len(used) + 1)
    keep_id = layers.get(name).id if name in layers.names() else ((row(layers.tree, name) or {}).get("id") or parts[-1].id)
    for la in layers.layers:
        out.reserve_id(la.id)
    for p in (layers.tree or {}).get("parts", ()):
        if isinstance(p, dict) and p.get("id"):
            out.reserve_id(p["id"])
    for rid in ((layers.tree or {}).get("reserved_ids") or ()):
        out.reserve_id(rid)
    out.reserve_id(keep_id)
    joined_unassigned_pieces = []
    for la in parts:
        if isinstance(la.source, dict) and la.source.get("unassigned_pieces"):
            for piece in la.source["unassigned_pieces"]:
                joined_unassigned_pieces.append({**copy.deepcopy(piece), "status": "assigned", "assigned_to": name})
    one_source = copy.deepcopy(parts[-1].source) if isinstance(parts[-1].source, dict) else {}
    if joined_unassigned_pieces:
        one_source["unassigned_pieces"] = joined_unassigned_pieces
    one = parts[-1].copy(name=name, id=keep_id, rgba=flat(layers, lambda la: la.name in mine), made=to[made] if len(used) else None,
                         ways=[ways[k - 1] for k in used], completed=None, source=one_source)
    if any(n == "unassigned" or n.startswith("unassigned_") for n in mine) or joined_unassigned_pieces:
        existing_u = copy.deepcopy(out.source.get("unassigned") or [])
        if existing_u:
            out.source["unassigned"] = [
                {**p, "status": "assigned", "assigned_to": name} if not p.get("assigned_to") else p
                for p in existing_u
            ]
        elif joined_unassigned_pieces:
            out.source["unassigned"] = copy.deepcopy(joined_unassigned_pieces)
        out.source.setdefault("notes", []).append(
            f"Unassigned pieces ({len(out.source.get('unassigned') or ())}) joined into {name}."
        )
    out.layers = [la for la in out.layers if la.name not in mine] + [one]
    out.renumber()
    if out.tree is not None:
        def _ancestors(pmap, pname):
            anc, cur, seen = [], (pmap.get(pname) or {}).get("parent"), {pname}
            while cur and cur in pmap and cur not in seen:
                seen.add(cur)
                anc.append(cur)
                cur = (pmap.get(cur) or {}).get("parent")
            return anc

        before_parts = {p["name"]: p for p in layers.tree.get("parts", ()) if isinstance(p, dict) and p.get("name")}
        before_movers = {
            pn: [a for a in _ancestors(before_parts, pn) if (before_parts.get(a) or {}).get("motion")]
            for pn in before_parts if pn not in mine
        }
        target_row = row(out.tree, name)
        if target_row is None:
            target_row = {"name": name, "role": "object"}
            out.tree["parts"].append(target_row)
        if keep_id and not target_row.get("id"):
            target_row["id"] = keep_id
        if target_row.get("parent") in mine:
            carrier = (before_parts.get(target_row["parent"]) or {}).get("parent")
            seen = {name, target_row["parent"]}
            while carrier in mine and carrier not in seen:
                seen.add(carrier)
                carrier = (before_parts.get(carrier) or {}).get("parent")
            target_row["parent"] = None if carrier in mine else carrier
        out.tree["parts"] = [p for p in out.tree["parts"] if p["name"] not in mine - {name}]
        layer_tree._rename_refs(out.tree, {n: name for n in mine - {name}})
        layer_tree._rename_lists(out.tree, {n: name for n in mine - {name}})
        after_parts = {p["name"]: p for p in out.tree.get("parts", ()) if isinstance(p, dict) and p.get("name")}
        lost_records = []
        for pn, bm in before_movers.items():
            if not bm or pn not in after_parts:
                continue
            am = set(a for a in _ancestors(after_parts, pn) if (after_parts.get(a) or {}).get("motion"))
            lost = [a for a in bm if a not in am]
            if lost:
                kinds = {a: (before_parts[a].get("motion") or {}).get("kind") for a in lost}
                lost_records.append({"part": pn, "target": name, "lost": lost, "kinds": kinds})
        if lost_records:
            out.source.setdefault("lost_motion", []).extend(lost_records)
            notes = out.source.setdefault("notes", [])
            for rec in lost_records:
                desc = ", ".join(f"{a} ({rec['kinds'][a]})" if rec["kinds"].get(a) else a for a in rec["lost"])
                notes.append(f"Joining into {name} moved {rec['part']} and lost outer motion from {desc}.")
    return out


def swap(layers, name, sub, tree=None):
    """Put the layers of `sub` in the place of one layer. Together they must be that layer. Returns (set, their names, pixels mended)."""
    import copy
    import numpy as np
    import layer_cleanup
    import layer_tree

    out, sub, old = layers.copy(), sub.copy(), layers.get(name)
    if old.blend != "normal" or old.opacity != 1 or not old.visible or "residual" in old.extra.get("carry", {}):
        raise Refused(f"{name} is not a plain visible layer, so it cannot be divided. Divide what it lies on.")
    if any(p.get("clip_to") == name for p in (out.tree or {}).get("parts", ())):
        raise Refused(f"Another layer is cut to the shape of {name}. Work on that one first.")
    if (sub.width, sub.height) != (out.width, out.height):
        raise Refused(f"The pieces are {sub.width}x{sub.height} and the set is {out.width}x{out.height}. They must lie on the same canvas.")
    mended = layer_cleanup.restore_exact(sub, old.rgba, tolerance=0.5)
    rest = layer_cleanup.rest_error(sub, old.rgba)
    if rest["max"] > 2:                                     # two rounded opacities; the whole picture is held to one level
        raise Refused(f"Put together again, the pieces of {name} differ from it at {rest['over']} pixels, by up to {rest['max']} of 255, within {rest['at']}.")
    clips = {p.get("clip_to") for p in (tree or sub.tree or {}).get("parts", ())}
    sub.layers = [la for la in sub.ordered() if la.alpha.any() or la.name in clips]
    if len(sub.layers) < 2:
        raise Refused(f"{name} was not divided: only one piece came back.")
    new = copy.deepcopy(tree or sub.tree or {"parts": [{"name": la.name, "role": "object"} for la in sub.layers]})
    taken = {la.name for la in out.layers} | {p["name"] for p in (out.tree or {}).get("parts", ())}
    keeps = any(la.name == name for la in sub.layers)       # one piece goes on as the layer, the others lie beside it
    names = {}
    for n in dict.fromkeys([la.name for la in sub.layers] + [p["name"] for p in new["parts"]]):
        to = f"{name}_rest" if n in ("background", "unnamed") else n
        while to in taken and not (keeps and to == name) or to in names.values():
            to = f"{name}_{to}" if not to.startswith(f"{name}_") else to + "_"
        names[n] = to
    layer_tree._rename_refs(new, names)
    layer_tree._rename_lists(new, names)
    for p in new["parts"]:
        p["name"] = names[p["name"]]
        if p.get("clip_to") in names:
            p["clip_to"] = names[p["clip_to"]]
        if isinstance(p.get("faces"), dict):
            p["faces"] = {k: names.get(v, v) for k, v in p["faces"].items()}
    if out.tree is not None:
        base = out.tree
    else:
        base = {
            "schema": layer_tree.SCHEMA,
            "width": out.width,
            "height": out.height,
            "parts": [
                {"name": la.name,
                 "role": la.role if la.role in layer_tree.ROLES else {"figure": "character", "background": "scene"}.get(la.role, "object"),
                 **({"id": la.id} if la.id else {})}
                for la in out.layers
            ],
        }
    was = row(base, name) or {"name": name, "role": "object"}
    if row(base, name) is None:
        base["parts"].append(was)
    # Reserve ALL pre-existing IDs BEFORE merging incoming groups or raster pieces!
    for la in layers.layers:
        out.reserve_id(la.id)
    for p in base.get("parts", ()):
        if isinstance(p, dict) and p.get("id"):
            out.reserve_id(p["id"])
    for rid in (base.get("reserved_ids") or ()):
        out.reserve_id(rid)
    if old.id:
        out.reserve_id(old.id)
        if not was.get("id"):
            was["id"] = old.id
    used_ids = set(out.source.get("reserved_ids") or ()) | {la.id for la in out.layers if la.id} | {
        p["id"] for p in base.get("parts", ()) if isinstance(p, dict) and p.get("id")
    }
    sub_layer_names = {names[la.name] for la in sub.layers}
    for p in new["parts"]:
        if p["name"] == name:
            was.update({k: v for k, v in p.items() if k not in ("name", "parent", "of", "role", "id") and v not in (None, [], "")})
            continue
        if not p.get("parent"):
            p["parent"] = was.get("parent") if keeps else name
        # Reconcile incoming pixel-less group IDs so they never collide with existing groups/layers.
        if p["name"] not in sub_layer_names:
            pid = p.get("id")
            if not pid or str(pid) in used_ids:
                cid = out.next_id()
                while cid in used_ids:
                    out.reserve_id(cid)
                    cid = out.next_id()
                p["id"] = cid
            else:
                p["id"] = str(pid)
            used_ids.add(p["id"])
            out.reserve_id(p["id"])
        base["parts"].append(p)
    for key in ("questions", "bend_groups"):
        if new.get(key):
            base[key] = [*(base.get(key) or ()), *new[key]]
    top = {la.name: la.z for la in out.ordered()}[name]
    out.layers.remove(out.get(name))
    for i, la in enumerate(sub.layers):
        la.name, la.z, la.group = names[la.name], top + (i + 1) / (len(sub.layers) + 2), old.group
        if old.id:
            if keeps and la.name == name:
                cid = old.id
            else:
                k = i + 1
                while f"{old.id}.{k}" in used_ids:
                    k += 1
                cid = f"{old.id}.{k}"
            la.id = cid
        elif not la.id or la.id in used_ids:
            cid = out.next_id()
            while cid in used_ids:
                out.reserve_id(cid)
                cid = out.next_id()
            la.id = cid
        used_ids.add(la.id)
        out.reserve_id(la.id)
        prow = row(base, la.name)
        if prow is not None and la.id:
            prow["id"] = la.id
        if old.made is not None:                            # what was painted before is painted still
            made = la.made.astype(np.int32) if la.made is not None else np.zeros(la.alpha.shape, np.int32)
            old_paint = (made == 0) & (la.alpha > 0) & (old.made > 0)
            if old_paint.any() and len(la.ways) + len(old.ways) < 256:
                made[old_paint] = old.made[old_paint].astype(np.int32) + len(la.ways)
                la.made, la.ways = made.astype(np.uint8), la.ways + copy.deepcopy(old.ways)
                la.completed = la.made > 0
        out.layers.append(la)
    if out.source.get("reserved_ids"):
        base["reserved_ids"] = list(out.source["reserved_ids"])
    out.renumber()
    out.tree = base
    return out, [la.name for la in sub.layers], mended


def lay(layers, name, rgba, made, ways):
    """Lay paint (full canvas, straight) into one layer where `made` says so and others cover it. What shows stays.

    Under a soft edge new paint would shine through. There it goes only so far towards its colour as the picture allows."""
    import numpy as np

    out = layers.copy()
    la, above = out.get(name), cover(layers, name)
    z = {q.name: i for i, q in enumerate(layers.ordered())}
    place = (np.asarray(made) > 0) & (above >= COVERED) & (rgba[..., 3] > 0)
    shows = (la.alpha > 0) & ((la.made == 0) if la.made is not None else True)
    place &= ~(shows & (above < 0.5))                       # its own seen pixels keep their colour
    if not place.any():
        return out, 0, 0
    now = flat(layers, lambda q: z[q.name] <= z[name])[place].astype(float)
    low = flat(layers, lambda q: z[q.name] < z[name])[place].astype(float)
    now[:, :3] *= now[:, 3:] / 255
    low[:, :3] *= low[:, 3:] / 255
    paint = rgba[place].astype(float)
    a = paint[:, 3:] / 255
    new = np.hstack([paint[:, :3] * a, paint[:, 3:]]) + low * (1 - a)
    off = (1 - above[place])[:, None] * np.abs(new - now).max(axis=1, keepdims=True)
    toward = np.minimum(1, REST / np.maximum(off, 1e-9))
    mixed = now + (new - now) * toward
    a = np.maximum(a, np.divide(mixed[:, 3:] - low[:, 3:], 255 - low[:, 3:], out=np.zeros_like(a), where=low[:, 3:] < 255))
    colour = np.clip(np.rint((mixed[:, :3] - low[:, :3] * (1 - a)) / np.maximum(a, 1e-6)), 0, 255)
    got = np.hstack([colour * a, a * 255]) + low * (1 - a)
    fine = ((1 - above[place])[:, None] * np.abs(got - now)).max(axis=1) <= 1
    at = tuple(k[fine] for k in np.nonzero(place))
    la.rgba[at] = np.hstack([colour, np.rint(a * 255)])[fine].astype(np.uint8)
    ids = la.made.astype(np.int32) if la.made is not None else np.zeros(place.shape, np.int32)
    hid = above[at] >= 0.5
    at = tuple(k[hid] for k in at)
    ids[at] = np.minimum(np.asarray(made)[at].astype(np.int32), max(1, len(ways))) + len(la.ways)
    la.ways = la.ways + [dict(w) for w in (ways or [{"way": "given"}])]
    used = np.unique(ids[ids > 0])
    if len(used) > 255:
        raise Refused(f"{name} has been painted in too many ways to note one more.")
    to = np.zeros(int(used.max(initial=0)) + 1, np.uint8)
    to[used] = np.arange(1, len(used) + 1)
    la.made, la.ways = to[ids], [la.ways[k - 1] for k in used]
    la.completed = la.made > 0
    return out, int(fine.sum()), int((toward[fine] < 1).sum())


def shown_is_seen(before, after):
    """{layer: {"pixels", "at"}} of the made paint in `after` that lies open now where it was hidden in `before`. `check` holds the
    picture at rest to the source, so what shows there is seen paint: it loses its mark, its colour stays. The caller is told, since
    a model drew it."""
    import numpy as np
    import layer_cleanup

    if not any(la.made is not None and la.made.any() for la in after.layers):
        return {}
    was, now, shown = before.hidden_masks(), after.hidden_masks(), {}
    for la in after.layers:
        if la.made is None or la.name not in was:
            continue
        open_ = (la.made > 0) & (la.alpha > 0) & was[la.name] & ~now[la.name]
        if open_.any():
            layer_cleanup.writable(la).made[open_] = 0
            la.completed = la.made > 0
            y, x = np.nonzero(open_)
            shown[la.name] = {"pixels": len(x), "at": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]}
    return shown


def put_back(layers, before, name):
    """The set with `name` as it was in `before`, an earlier state of this set; other layers keep what was done to them since."""
    import copy

    known = before.provenance
    if layers.provenance[:len(known)] != known:
        raise Refused("`before` is not an earlier state of this set.")
    later = layers.provenance[len(known):]
    first = next((i for i, r in enumerate(later) if r.get("step") == "layerwork" and r["layer"] == name), None)
    if first is None:
        raise Refused(f"Nothing was done to {name} since `before`.")
    record, rest = later[first], later[first + 1:]
    gone, mine = set(record["new"]), [record]
    for r in rest:                                          # work on its pieces goes with them
        if r.get("step") == "layerwork" and (r["layer"] == name or r["layer"] in gone):
            gone |= set(r["new"])
            mine.append(r)
    old = {n for r in mine for n in (r["layer"], *r["changed"], *r.get("along", ()))} & set(before.names())
    old |= {la.name for la in before.layers if before.rest_patch_carrier(la) in old}
    for r in later:
        both = r not in mine and old & {r.get("layer"), *r.get("changed", ())}
        if both:
            raise Refused(f"{', '.join(sorted(both))} was changed by `{r['do']}` on {r['layer']} as well. Put {r['layer']} back first.")
    out = layers.copy()
    place = {la.name: la.z for la in out.layers}
    out.layers = [la for la in out.layers if la.name not in gone | old]
    before_order = before.ordered()
    for idx_b, la in enumerate(before_order):
        if la.name in old:                                  # a divided layer comes back where its pieces lie
            if la.name in place:
                z_new = place[la.name]
            elif (gone_zs := [place[q] for q in gone if q in place]):
                z_new = min(gone_zs)
            elif (carrier := before.rest_patch_carrier(la)) and carrier in place:
                above_zs = [z for n, z in place.items() if z > place[carrier]]
                next_z = min(above_zs) if above_zs else place[carrier] + 1.0
                z_new = place[carrier] + (next_z - place[carrier]) * (0.1 + 0.001 * idx_b)
            else:
                z_new = la.z
            out.layers.append(la.copy(z=z_new))
    out.renumber()
    if out.tree is not None:
        import layer_tree

        out.tree["parts"] = [copy.deepcopy(row(before.tree, p["name"]) or p) if p["name"] in old else p for p in out.tree["parts"] if p["name"] not in gone - old]
        have = {p["name"] for p in out.tree["parts"]}
        out.tree["parts"] += [copy.deepcopy(p) for p in (before.tree or {}).get("parts", ()) if p["name"] in old - have]
        layer_tree._rename_refs(out.tree, {n: name for n in gone - old})
        layer_tree._rename_lists(out.tree, {n: None for n in gone - old})
        if along := record.get("along"):                    # what others said of the joined layers holds again
            told = join(before, name, along).tree
            out.tree["parts"] = [copy.deepcopy(row(before.tree, p["name"])) if p == row(told, p["name"]) and row(before.tree, p["name"]) else p for p in out.tree["parts"]]
    out.provenance = known + [r for r in later if r not in mine]
    return out


def rest_moved(before, after, changed):
    """The rest layers that differ in `after` beside the `changed` ones. Such a layer belongs to its carrier and shows only at rest,
    where `check` holds the picture: work on what lies behind a cover may write its rest anew. It counts as changed, so it is told."""
    import numpy as np

    now = {la.name: la for la in after.layers}
    paint = lambda la: np.dstack([la.rgba, np.zeros_like(la.alpha) if la.made is None else la.made])  # noqa: E731
    differs = lambda la, q: q is None or not np.array_equal(paint(la), paint(q))  # noqa: E731
    return [la.name for la in before.layers if la.name not in changed and before.rest_patch_carrier(la) and differs(la, now.get(la.name))]


def check(before, after, changed, new, picture, notes=None):
    """Raise `Refused` unless every other layer, its row and the order are as before and the whole still is the picture.
    `notes`: the tree to hold the rows to, where joining has renamed what they refer to."""
    import numpy as np
    import layer_cleanup
    import layer_tree

    free, now = {*changed, *new}, {la.name: la for la in after.layers}
    free |= {la.name for la in before.layers if before.rest_patch_carrier(la) in free}     # a layer's own correction at rest
    for la in before.layers:
        q = now.get(la.name)
        if la.name in free:
            continue
        if q is None:
            raise Refused(f"{la.name} is gone, though it was not asked for.")
        same = np.array_equal(la.rgba, q.rgba) and (la.id, la.blend, la.opacity, la.visible, la.ways) == (q.id, q.blend, q.opacity, q.visible, q.ways)
        made = [np.zeros((1, 1)) if k.made is None else k.made for k in (la, q)]
        if not same or (made[0] != made[1]).any():
            raise Refused(f"{la.name} changed, though it was not asked for.")
        if (row(notes or before.tree, la.name) or {}) != (row(after.tree, la.name) or {}):
            raise Refused(f"What is noted about {la.name} changed, though it was not asked for.")
    kept = [[la.name for la in s.ordered() if la.name not in free] for s in (before, after)]
    if kept[0] != kept[1]:
        raise Refused("The order of the other layers changed.")
    wrong = after.validate() or (layer_tree.problems(after.tree, after) if after.tree is not None else [])
    if wrong and not (before.validate() or before.tree is not None and layer_tree.problems(before.tree, before)):
        raise Refused(f"The set would no longer be sound: {wrong[0]}")
    if picture is not None:
        rest = layer_cleanup.rest_error(after, picture)
        if not rest["ok"]:
            if not layer_cleanup.rest_error(before, picture)["ok"]:
                rest = layer_cleanup.rest_error(after, before.composite())
    else:
        rest = layer_cleanup.rest_error(after, before.composite())
    if not rest["ok"]:
        raise Refused(f"With all layers in place the picture would change at {rest['over']} pixels, by up to {rest['max']} of 255, within {rest['at']}.")
    return rest


# -- the places ----------------------------------------------------------------------------------------
def _among(w):
    """The layer's colour with the picture around it: beside a bare cut-out there is black, and that would bleed in."""
    import numpy as np

    return np.where(w.old.alpha[..., None] > 0, w.old.rgba[..., :3], w.picture[..., :3])


def _figure(w):
    module, a = w.module, w.old.alpha
    say = {k: v for k, v in (("depth", w.depth_map), ("runner", w.runner), ("say", w.say)) if v is not None}
    rows = module.split(_among(w), a, **say)
    if not rows:
        raise Refused(f"No parts were found in {w.name}. Say what it is, or use `apart`.")
    sub, tree = module.to_layers(w.old.rgba, rows)
    return ("swap", sub, tree)


def _eyewear(w):
    import numpy as np

    if not w.eyewear or w.eyewear == w.name or w.eyewear not in w.layers.names():
        raise Refused("Name the separate eyewear layer carried by the head.")
    if w.eyewear_mode == "dark":
        w.told["eyewear"] = {"layer": w.eyewear, "note": "The caller marked the lenses as dark. The eyewear stays whole."}
        return ("set", w.layers.copy(), [])
    if w.eyewear_mode != "clear" or w.lens_mask is None:
        raise Refused("Name clear or dark lenses in eyewear_mode. Clear lenses need a lens_mask.")
    frame = w.layers.get(w.eyewear)
    aperture = np.asarray(w.lens_mask) > .5
    if aperture.shape != frame.alpha.shape or not aperture.any():
        raise Refused("lens_mask needs white apertures on the same canvas as the eyewear.")
    if frame.z <= w.old.z:
        raise Refused("The eyewear layer must be in front of the head.")
    start, shaded, order = w.layers.copy(), [], w.layers.ordered()
    for la in order[order.index(w.old) + 1:order.index(frame)] if w.old in order and frame in order else ():
        if la.visible and la.blend != "normal" and la.alpha[aperture].any():      # the seen paint has this shade in it already
            start.get(la.name).rgba[aperture, 3] = 0
            shaded.append(la.name)
    out, report = give_to(start, w.picture, to=w.name, from_layer=w.eyewear, mask=aperture)
    under = _lens_under_cover(out, w.name, w.eyewear, aperture)     # hair over the lens: what is seen there is not the lens
    w.told["eyewear"] = {"layer": w.eyewear, "note": "Clear lens openings belong to the head.",
                        "moved_px": report["moved_px"] + under["px"]}
    return ("set", out, sorted({*report["changed"], *under["changed"], *shaded}))


def _lens_under_cover(layers, head, eyewear, aperture):
    """Lens paint that lies under a nearer layer goes to the head as it is, with what lies between the two. Changes `layers`."""
    import numpy as np

    order = [la for la in layers.ordered() if la.visible and la.blend == "normal"]
    names = [la.name for la in order]
    to, frame = layers.get(head), layers.get(eyewear)
    left = aperture & (frame.alpha > 0)
    if not left.any() or eyewear not in names or head not in names:
        return {"px": 0, "changed": []}
    alpha = to.alpha[left] / 255.0
    paint, changed = to.rgba[left][:, :3] * alpha[:, None], [head]
    for la in order[names.index(head) + 1:names.index(eyewear) + 1]:
        a = la.alpha[left] / 255.0 * la.opacity
        if a.any():
            paint, alpha = la.rgba[left][:, :3] * a[:, None] + paint * (1 - a[:, None]), a + alpha * (1 - a)
            changed.append(la.name)
    made = np.zeros(left.shape, np.uint16) if to.made is None else to.made.astype(np.uint16)
    made[left] = 0
    if frame.made is not None and (frame.made[left] > 0).any():
        ways = len(to.ways) if frame.ways else 0
        made[left] = np.where(frame.made[left] > 0, frame.made[left].astype(np.uint16) + ways, 0)
        to.ways += [dict(way) for way in frame.ways]
    to.rgba[left] = np.rint(np.c_[paint / np.maximum(alpha, 1e-6)[:, None], alpha * 255]).astype(np.uint8)
    if made.any() or to.made is not None:
        to.made = made if made.max() > 255 else made.astype(np.uint8)
        to.completed = to.made > 0
    for name in changed[1:]:
        la = layers.get(name)
        la.rgba[left] = 0
        if la.made is not None:
            la.made[left] = 0
            la.completed = la.made > 0
    return {"px": int(left.sum()), "changed": changed}


def _rows(w, rows, tree=None):
    import layer_fields

    sub, _ = layer_fields.assemble(w.old.rgba, rows, profile="rig", name=w.name, tree=tree)
    return ("swap", sub, sub.tree)


def _ranked(parts):
    """Parts with a stratum each: the one given, else from `over`, else from their place in the list, which goes from front to back."""
    from layer_fields import strata

    pairs = [(p["name"], n) for p in parts for n in p.get("over") or ()] or [(parts[0]["name"], parts[-1]["name"])] * (len(parts) > 1)
    return [{**r, "stratum": p.get("stratum") or r["stratum"]} for p, r in zip(parts, strata(parts, pairs))]


def _told(parts):
    """What the caller said of each part and of the parts in it, by the name its layer gets."""
    from paths import layer_label

    out = {}
    for p in parts:
        if isinstance(p, dict):
            out[layer_label(p["name"], "-.")] = {**p, "parent": layer_label(p.get("parent") or "", "-.")}
            out.update(_told(p.get("parts") or ()))
    return out


def _apart(w):
    if not w.into:
        plan = w.module.propose_tree(w.say, subject=w.say or w.name.replace("_", " "))
        names = [f"{p['name']} (stratum {p['stratum']})" for p in _ranked(plan["parts"])]
        raise Refused(f"Say in `into` which parts {w.name} should come apart into, with a stratum for each. A first idea: {', '.join(names)}. "
                      + " ".join(plan.get("questions") or ()))
    tree = w.into if isinstance(w.into, dict) else {"parts": _ranked([p if isinstance(p, dict) else {"name": p, "say": p} for p in w.into])}
    told = _told(tree.get("parts") or ())
    for name, p in told.items():
        if p["parent"] and p["parent"] not in told:
            raise Refused(f"{name} should hang on {p['parent']}, which is not among the parts in `into`.")
    result = w.module.apart(w.old.rgba, tree, kind=w.say, confirm=True, seeds=(w.seed, w.seed + 12), depth=w.depth_map,
                            runner=w.runner, name=(w.say or w.name).replace("_", " "))
    rows, tree = w.module.to_assembly_rows(result)
    hang = {r["name"]: r.get("parent") for r in tree["parts"]}
    for name, p in told.items():                            # what was said counts, not what the module took it for
        if name in hang and p["parent"] in hang:
            if hang[p["parent"]] == name:
                hang[p["parent"]] = hang[name]
            hang[name] = p["parent"]
    for r in (*rows, *tree["parts"]):
        r.update({k: told[r["name"]][k] for k in ("stratum", "part") if told.get(r["name"], {}).get(k)}, parent=hang.get(r["name"]))
    return _rows(w, rows, tree)


def _clear(w):
    result = w.module.split(_among(w), w.old.alpha > 0, w.say or w.name.replace("_", " "), w.layers.tree, runner=w.runner, seed=w.seed)
    keep = w.old.alpha[..., None] > 0
    result = {**result, **{k: result[k] * keep for k in ("front", "behind", "residual", "occluder") if result.get(k) is not None}}
    return _rows(w, [w.module.as_row(result, w.name)])


def _give(w):
    if w.piece is None:
        raise Refused("`give` needs `piece`, the layerset.json that comes in the place of the layer.")
    return ("swap", w.piece, w.piece.tree)


def _cover_alpha(layer, box, clips):
    """Effective alpha, in 8-bit levels, inside a visible normal layer's window."""
    x0, y0, x1, y1 = box
    win = (slice(y0, y1), slice(x0, x1))
    if clips is not None and clips.rows[layer.name].get("clip_to"):
        return win, clips.rest_alpha(layer.name) * 255
    alpha = layer.alpha[win]
    return win, alpha if layer.opacity == 1 else alpha * layer.opacity


def _covers_above(layers, name):
    """Visible normal layers in front, with their effective alpha windows."""
    from layer_move import Stack

    order = layers.ordered()
    clips = Stack(layers) if layers.has_clips() else None
    for la in reversed(order):
        if la.name == name:
            break
        if la.visible and la.blend == "normal" and la.opacity and not la.extra.get("rest_only") and (box := la.bbox()) is not None:
            yield la.name, *_cover_alpha(la, box, clips)


def _touching_support(w, opaque, requested=(), *, only=None):
    """Propose covers from visible paint connected to the seen edge, or named by the caller."""
    import numpy as np
    from scipy import ndimage

    edge = ndimage.binary_dilation((w.old.alpha > 0) & ~opaque, iterations=2)
    support = np.zeros_like(opaque)
    hits = []
    for name, win, alpha in _covers_above(w.layers, w.name):
        if only is not None and name not in only:
            continue
        body = alpha >= 255 * COVERED
        if name in requested:
            support[win] |= body
        if not (edge[win] & body).any():
            continue
        parts, n = ndimage.label(body)
        picked = np.zeros(n + 1, dtype=bool)
        picked[parts[edge[win]]] = True
        picked[0] = False
        support[win] |= picked[parts]
        hits.append(name)
    return support, hits


def give_to(layers, picture, to=None, *, point=None, box=None, mask=None, piece=None, from_layer=None,
            tolerance=None, moves=None, pieces=None):
    """One-line pixel ownership correction on a finished LayerSet, keeping the resting picture exact.

    Pass either `moves=[{"to": ..., "point"|"box"|"piece"|"mask": ...}, ...]` or a single move via
    `to=` plus `point=`, `box=`, `piece=`, or `mask=` (and optional `from_layer=` / `tolerance=`).
    Returns `(new_layers, report)`.
    """
    import layer_own

    if moves is None:
        if not to:
            raise Refused("`give_to` needs `to` (target layer name) or `moves`.")
        move = {"to": str(to)}
        if point is not None:
            move["point"] = point
        if box is not None:
            move["box"] = box
        if mask is not None:
            move["mask"] = mask
        if piece is not None:
            move["piece"] = piece
        if from_layer is not None:
            move["from"] = from_layer
        if tolerance is not None:
            move["tolerance"] = tolerance
        moves = [move]
    try:
        return layer_own.give_to_layers(layers, picture, moves, pieces=pieces)
    except ValueError as exc:
        raise Refused(str(exc)) from exc


def _give_to_work(w):
    if not w.give_to:
        raise Refused("`do=give_to` needs `give_to` (dict or list of dicts with `to` and `point`, `box`, `piece`, or `mask`).")
    out, rep = give_to(w.layers, w.picture, moves=w.give_to)
    w.told["give_to"] = rep
    return ("set", out, list(rep.get("changed") or [w.name]))


def whole_cover_info(layers, name, covers, leave):
    import layer_order

    requested = set()
    named_specs_by_layer: dict[str, dict | str] = {}
    extra_non_layer_specs: list = []
    for cs in covers or ():
        if isinstance(cs, str):
            requested.add(cs)
            if cs in layers.names():
                named_specs_by_layer[cs] = cs
            else:
                extra_non_layer_specs.append(cs)
        elif isinstance(cs, dict):
            layer_keys = ([str(cs["layer"])] if cs.get("layer") else []) + [str(n) for n in (cs.get("layers") or ())]
            requested.update(layer_keys)
            if len(layer_keys) == 1 and layer_keys[0] in layers.names():
                named_specs_by_layer[layer_keys[0]] = cs
            else:
                extra_non_layer_specs.append(cs)
        else:
            extra_non_layer_specs.append(cs)

    info = layer_order.covers_over(layers, name, named=requested, leave=leave)
    return info, named_specs_by_layer, extra_non_layer_specs


def _worn_stay(w, info, specs, extra):
    """The covers that stay on: those the caller leaves, and what a person wears without a garment beneath it. What covers another thing
    leaves with its whole person as one."""
    from layer_rounds import WORN, leaving

    leave = list(w.leave_covers or ())
    asked = [n for n in info["to_remove"] if n not in leave]
    asked += [n for s in extra if isinstance(s, dict) for n in s.get("layers") or () if n in w.layers.names() and n not in (*asked, *leave)]
    keep, whole, left = leaving(w.layers, w.name, asked)
    if left:
        if not keep and not whole:
            raise Refused(f"{w.name} is not completed beneath {', '.join(left)}, which is {WORN}.")
        w.told.setdefault("notes", []).append(f"{', '.join(left)}: {WORN}.")
    for person, some in whole.items():
        info["to_remove"] = [n for n in info["to_remove"] if n not in some]
        extra[:] = [s for s in extra if not (isinstance(s, dict) and set(s.get("layers") or ()) & set(some))]
        extra.append({"name": person, "layers": [n for n in some if n in w.layers.names()]})
    return [*leave, *left] or w.leave_covers


def _whole_from_draft(w, full, covers, ways, draft, dest, prepared):
    """Keep the original order and put each completed stratum behind its cover."""
    import numpy as np
    out = w.layers.copy()
    target = out.get(w.name)
    above, below = [], []
    for name in covers:
        layer = out.get(name)
        (above if layer.z > target.z else below).append(layer)
    outlines = {}
    strata = [la for la in out.ordered() if (row(out.tree, la.name) or {}).get("stratum_of") == w.name]
    keep = w.picture[..., 3] < 255 if w.picture.shape[-1] == 4 else np.zeros(full.shape[:2], bool)
    for cover_name in w.leave_covers or ():
        cover_layer = out.get(cover_name)
        if cover_layer.z > target.z:
            keep |= cover_layer.alpha > 0
    if keep.any():
        skipped = keep & np.any(full != target.rgba, axis=2)
        if skipped.any():
            w.told["whole"].setdefault("notes", []).append(
                f"Kept {int(skipped.sum())} pixels of {w.name} where the resting picture is translucent or a cover was left on.")
        full = np.where(keep[..., None], target.rgba, full)
    active = full[..., 3] > 0
    available = active & (target.alpha == 0)
    assigned = np.zeros_like(active)
    back_regions = {}
    for front in sorted(below, key=lambda la: la.z):
        mask = (front.alpha > 0) & available & ~assigned
        if not mask.any():
            continue
        back = next((la for la in strata if la.extra.get("whole_cover") == front.id), None)
        if back is None:
            back = next((la for la in strata if not la.extra.get("whole_cover") and la.z < front.z
                         and (la.alpha[mask] > 0).any()), None)
        if back is None:
            name = f"{w.name}_back"
            index = 2
            while name in out.names():
                name = f"{w.name}_back_{index}"
                index += 1
            lower = [la.z for la in out.ordered() if la.z < front.z]
            z = (max(lower, default=front.z-1) + front.z) / 2
            back = out.add(name, np.zeros_like(full), z=z, role=target.role, id=out.next_id(),
                           extra={"whole_cover": front.id})
            r = row(out.tree, w.name) or {}
            out.tree["parts"].append({"name": name, "id": back.id, "role": r.get("role", target.role),
                                      "parent": w.name, "stratum": "back", "stratum_of": w.name})
        patch = back.rgba.copy()
        patch[(front.alpha > 0) & ~mask] = 0
        patch[mask] = full[mask]
        outlines[back.name] = patch
        back_regions[back.name] = mask
        assigned |= mask
    if below and not above and not assigned.any():
        raise Refused(f"No paint of {w.name} reached behind its cover. Nothing was laid.")
    for back in strata:
        patch = outlines.get(back.name)
        if patch is None:
            old = back.alpha > 0
            stay = old & ~assigned & (target.alpha == 0)
            if not (old & active).any():
                continue
            patch = back.rgba.copy()
            patch[old & ~stay] = 0
            patch[stay & active] = full[stay & active]
            outlines[back.name] = patch
            assigned |= stay & active
        else:
            old = (patch[..., 3] > 0) & ~back_regions[back.name]
            stay = old & ~assigned & (target.alpha == 0)
            patch[old & ~stay] = 0
            patch[stay & active] = full[stay & active]
            assigned |= stay & active
    outlines[w.name] = np.where(assigned[..., None], 0, full)
    result = w.module.lay_behind(out, w.picture, draft, covers, seam=w.seam, receivers=set(outlines),
                                 outlines=outlines, ways=ways, dest=dest, prepared=prepared, pixel_art=w.pixel_art)
    if not result.get("written") and not result.get("released_old_outline"):
        raise Refused(f"No new paint of {w.name} reached its cover. Nothing was laid.")
    was = np.count_nonzero(w.old.alpha > 127)
    left = np.count_nonzero(np.any([out.get(n).alpha > 127 for n in outlines], axis=0))
    if left < KEPT * was:
        sheet = w.told["whole"].get("candidates_sheet")
        raise Refused(f"This draft took {w.name} away too: {left} of its {was} pixels were left. `pick` another draft"
                      + (f" from {sheet}" if sheet else "") + ", or say in `drafts` that it stays.")
    w.told["whole"]["draft_lift"] = {k: v for k, v in result.items() if k not in ("mask", "changed")}
    if result.get("seam_sheet"):
        w.told["whole"]["seam_sheet"] = result["seam_sheet"]
    for name in outlines:
        if part := row(out.tree, name):
            part["box"] = out.get(name).bbox()
    changed = list(dict.fromkeys([w.name, *result["changed"]]))
    return ("set", out, changed)


def _whole(w):
    import hidden_drafts
    from pathlib import Path
    import numpy as np
    import layer_order
    import removal_drafts

    kept_drafts = w.emptied is not None and not isinstance(w.emptied, dict)      # a caller in code may hand over its own drafts
    since = hidden_drafts.since(w.emptied, w.layers, w.picture, w.name) if kept_drafts else []
    requested = w.covers
    if requested is None and w.emptied:
        requested = w.module.saved_whole_covers(w.emptied, w.layers, w.name)
    cover_info, named_specs_by_layer, extra_non_layer_specs = whole_cover_info(
        w.layers, w.name, requested, w.leave_covers)
    w.leave_covers = _worn_stay(w, cover_info, named_specs_by_layer, extra_non_layer_specs)
    left_on_set = set(w.leave_covers or ())
    # Exclude explicitly left-on covers from coverage/hidden mask so they stay on untouched.
    if left_on_set:
        open_ = np.ones((w.layers.height, w.layers.width), dtype=np.float64)
        for cname, win, alpha in _covers_above(w.layers, w.name):
            if cname in left_on_set:
                continue
            open_[win] *= 1.0 - np.clip(alpha / 255.0, 0.0, 1.0)
        cov_above = 1.0 - open_
    else:
        cov_above = cover(w.layers, w.name)
    seen = np.where(cov_above >= 1, 0, w.old.alpha).astype(np.uint8)
    named = [w.layers.get(n) for n in cover_info["named_covers"]]
    if named:
        named_alpha = 1 - np.prod([1 - la.alpha.astype(float) / 255 * la.opacity for la in named], axis=0)
        cov_above = np.maximum(cov_above, named_alpha)
    hidden = cov_above >= 1

    peel_dest = Path(w.dest) / "whole" if w.dest is not None else None
    covers_sheet_path = None
    if peel_dest is not None and any(cover_info[k] for k in ("all_covers", "linked", "touching")):
        cs_p = layer_order.render_covers_sheet(w.picture[..., :3], w.layers, w.name, cover_info, peel_dest)
        if cs_p is not None:
            covers_sheet_path = str(cs_p)

    # Build effective cover list (front-to-back from shared order): ALL covers minus `leave_covers` + any extra specs.
    stack_covers = [n for n in cover_info["to_remove"] if n not in left_on_set]
    to_remove_layers = stack_covers.copy()
    extra_covers = []
    for spec in extra_non_layer_specs:
        if isinstance(spec, dict) and spec.get("layers"):
            if any(n not in w.layers.names() for n in spec["layers"]):
                raise Refused("Name existing cover layers in covers so their resting corrections can follow them.")
            if keep := [n for n in spec["layers"] if n not in left_on_set]:
                extra_covers.append({**{k: v for k, v in spec.items() if k != "layer" or v not in left_on_set},
                                     "layers": keep})
                to_remove_layers = [n for n in to_remove_layers if n not in keep]
        else:
            raise Refused("Name a cover layer in covers so its resting correction can follow it.")
    if not stack_covers and w.emptied:
        raise Refused("Name a cover layer in covers to reuse this saved draft.")
    effective_covers = [named_specs_by_layer.get(n, n) for n in to_remove_layers] + extra_covers
    behind_text = w.behind_say if w.behind_say is not None else (w.behind if isinstance(w.behind, str) else None)
    behind_img = w.behind_rgb if w.behind_rgb is not None else (w.behind if (w.behind is not None and not isinstance(w.behind, str)) else None)
    if w.emptied is None and behind_img is None:
        proposal, _ = _touching_support(w, hidden, stack_covers, only=set(cover_info["to_remove"]))
    else:
        proposal = hidden
    # Include all covers scheduled for removal in the cover support mask (excluding left-on covers).
    if left_on_set:
        for lname in left_on_set:
            if lname in w.layers.names():
                proposal = proposal & (w.layers.get(lname).alpha < 128)
    opaque_cover = proposal & hidden
    thing = {**(row(w.layers.tree, w.name) or {}), "name": w.name, "cover_mask": opaque_cover,
             "soft_cover": (cov_above > 1 / 255) & ~hidden,
             "stays": [w.layers.get(n).alpha > 0 for n in (*cover_info["left_on"], *cover_info["linked"])]}
    if w.say:
        thing.update(say=w.say, word=w.say)
    covers = effective_covers
    if len(effective_covers) == 1 and isinstance(effective_covers[0], str) and not extra_non_layer_specs and w.emptied is None:
        thing["cover_name"] = effective_covers[0]

    covers_note = None
    if cover_info["all_covers"]:
        unnamed = cover_info["unnamed_covers"]
        left_on = cover_info["left_on"]
        parts_txt = [f"Covers over {w.name} (shared order): {', '.join(cover_info['all_covers'])}"]
        if unnamed:
            parts_txt.append(f"UNNAMED (taking off by default): {', '.join(unnamed)}")
        if left_on:
            parts_txt.append(f"left on: {', '.join(left_on)}")
        covers_note = " | ".join(parts_txt)

    res = w.module.whole_thing(
        w.picture[..., :3],
        seen,
        thing,
        w.layers.tree,
        layers=w.layers,
        covers=covers,
        behind=behind_text,
        belongs=w.belongs,
        neighbours=w.neighbours,
        goes_too=w.goes_too,
        stands_on=w.stands_on,
        show_target=w.show_target,
        outline=w.mask,
        removed_layers=stack_covers,
        matte=w.matte,
        include=w.include,
        exclude=w.exclude,
        openings=w.openings,
        pixel_art=w.pixel_art,
        seam=w.seam,
        pick=w.pick,
        places=w.places,
        emptied=w.emptied,
        redraw=w.redraw,
        behind_rgb=behind_img,
        covers_note=covers_note,
        unattended=(w.pick is None),
        dest=peel_dest,
        runner=w.runner,
        seed=w.seed,
        drafts=w.drafts,
        stop_at=w.stop_at, regions=w.regions, found=w.found,
    )
    if kept_drafts and w.redraw and (res or {}).get("peel_state"):
        hidden_drafts.carry(Path(w.emptied) if Path(w.emptied).is_dir() else Path(w.emptied).parent, Path(res["peel_state"]).parent)
    if w.emptied is None and (res or {}).get("peel_state"):
        fronts = [(n, w.layers.get(n).alpha > 127) for n in stack_covers if n in w.layers.names()]
        hidden_drafts.stand(Path(res["peel_state"]).parent, w.layers, w.name, w.picture, fronts or [("cover", opaque_cover)])
    if w.stop_at and (res or {}).get("status") in STOPPED:
        w.told["whole"] = {**{k: res[k] for k in STATE_KEYS if res.get(k)}, "not_looked_at": True,
                           "covers": {"taking_off": cover_info["to_remove"], "left_on": cover_info["left_on"]}}
        return ("set", w.layers, [])
    if not res or not res.get("accepted"):
        if (res or {}).get("status") == "choose":
            sh = res.get("candidates_sheet") or res.get("sheet")
            extra_u = f" Unnamed covers from shared order: {', '.join(cover_info['unnamed_covers'])}." if cover_info["unnamed_covers"] else ""
            raise Refused(f"{w.name} needs a candidate choice from {sh} (available: {', '.join(res.get('candidates') or ())}).{extra_u} Pass `pick=` and `emptied={res.get('peel_state')}`.")
        why = (res or {}).get("reason") or "no completed layer came back"
        if w.emptied is None and behind_img is None and not extra_non_layer_specs and not opaque_cover.any() and "cover mask" in why:
            if not hidden.any():
                if left_on_set and (cover(w.layers, w.name) >= 1).any():
                    raise Refused(
                        f"Every solid cover over {w.name} was kept by leave_covers ({', '.join(sorted(left_on_set))}), "
                        f"so nothing was laid. Remove a cover from leave_covers to complete beneath it."
                    )
                above = [n for n, _, _ in _covers_above(w.layers, w.name)]
                if not above:
                    raise Refused(
                        f"Nothing lies above {w.name} in the layer stack, so do=whole has no hidden region and nothing was laid "
                        f"(another seed or words cannot help). Move a covering layer above {w.name} first if it should sit in front, "
                        f"or repair visible pixels of {w.name} directly."
                    )
                raise Refused(
                    f"No layer above {w.name} covers it solidly at rest, so do=whole has no hidden region and nothing was laid "
                    f"(another seed or words cannot help). Check layer z-order if the cover sits below {w.name}, "
                    f"or repair visible pixels of {w.name} directly."
                )
            if not to_remove_layers and cover_info["all_covers"]:
                kept = ", ".join(cover_info["all_covers"])
                raise Refused(
                    f"Every cover over {w.name} ({kept}) was kept on, so nothing is scheduled to peel and nothing was laid "
                    f"(another seed cannot help). Name a cover in covers=[...] or remove it from leave_covers."
                )
            raise Refused(
                f"No layer above {w.name} covers its visible edge at rest, so do=whole has no hidden region and nothing was laid "
                f"(another seed or words cannot help). Check layer z-order if the cover sits below {w.name}, "
                f"or name the covering layer in covers=[...]."
            )
        kept_ref = ""
        if (res or {}).get("candidates_sheet") or (res or {}).get("peel_state"):
            sh = (res or {}).get("candidates_sheet") or (res or {}).get("peel_state")
            kept_ref = f" Rendered drafts were kept at {sh}."
        if res and res.get("failed_drafts") and not res.get("candidates"):
            raise Refused(f"{w.name} could not be made whole: {why}. " + (f"What was asked is kept in {res['peel_state']}, which `emptied` takes. " if res.get("peel_state") else "")
                          + " ".join(removal_drafts.failed_notes(res["failed_drafts"])))
        raise Refused(f"{w.name} could not be made whole: {why}.{kept_ref} Try other words, covers, neighbours, or pick another candidate.")
    w.asked = res.get("asked")
    facts = res.get("facts") or {}
    whole_notes = [*since, *(facts.get("notes") or ())]
    w.told["whole"] = {
        k: v
        for k, v in {
            "candidate_id": res.get("candidate_id") or facts.get("candidate_id"),
            "candidates": res.get("candidates"),
            "drawn_by": drawn_by(facts.get("candidate_engine"), facts.get("candidate_prompt")),
            "candidate_notes": facts.get("candidate_notes"),
            "candidates_sheet": res.get("candidates_sheet") or facts.get("candidates_sheet"),
            "covers_sheet": covers_sheet_path,
            "covers": {
                "all": cover_info["all_covers"],
                "named": cover_info["named_covers"],
                "unnamed": cover_info["unnamed_covers"],
                "left_on": cover_info["left_on"],
                "linked": cover_info["linked"],
                "touching": cover_info["touching"],
                "taking_off": cover_info["to_remove"],
                **({"sheet": covers_sheet_path} if covers_sheet_path else {}),
            },
            "peel_state": res.get("peel_state") or facts.get("peel_state"),
            "places": facts.get("places"),
            "seen_compare": facts.get("seen_compare"),
            "cover_rim": facts.get("cover_rim"),
            "seam": facts.get("seam"),
            "seam_sheet": facts.get("seam_sheet"),
            "closed_interior_px": facts.get("closed_interior_px"),
            "seen_islands": facts.get("seen_islands"),
            "loose_crumbs": facts.get("loose_crumbs"),
            "matte": facts.get("matte"),
            "pixel_art_snap": facts.get("pixel_art_snap"),
            "notes": whole_notes,
            "reused_emptied": facts.get("reused_emptied"),
            "reused_ground": facts.get("reused_ground"),
            "review_state": res.get("review_state") or facts.get("review_state"),
        }.items()
        if v not in (None, [])
    }
    full = np.asarray(res["full_rgba"], dtype=np.uint8)
    ways = res.get("ways") or [{
        "way": "peel",
        "candidate": res.get("candidate_id") or facts.get("candidate_id"),
        "seed": facts.get("candidate_seed", w.seed),
        **({"engine": facts["candidate_engine"]} if facts.get("candidate_engine") else {}),
    }]
    return _whole_from_draft(w, full, stack_covers, ways, res["draft_rgb"], peel_dest, res["prepared"])


def drawn_by(engine, prompt=None):
    """The model behind the draft that was taken, its sentence and its terms, or None where a saved state does not tell."""
    if not engine:
        return None
    import removal_drafts

    try:
        terms = removal_drafts.licences([engine])[engine]
    except ValueError:                                  # an engine of the caller's own
        terms = {}
    return {"engine": engine, **({"prompt": prompt} if prompt else {}), **({"license": terms["license"]} if terms.get("license") else {})}


STOPPED = ("choose", "regions", "outline")            # a stage of the work is done and saved, and the set is as it was
STATE_KEYS = ("status", "candidates_sheet", "peel_state", "candidates", "unattended_pick", "regions", "outline", "candidate_id", "notes", "failed_drafts")


def _hidden(w):
    from pathlib import Path
    import hidden_drafts
    import removal_drafts

    folder = Path(w.dest) / "hidden" if w.dest not in (None, ".") else None      # a caller in code may keep nothing
    runner, tries, shown, changed, fronts, notes = w.runner, [], {}, {w.name}, None, []
    asked = {"ask": {"name": w.name, "seed": w.seed, **({"say": w.say} if w.say else {})}, "drafts": w.drafts}
    if w.emptied is not None:
        state, source, runner = hidden_drafts.load(w.emptied, w.name,
                                                    again=hidden_drafts.keeping(runner, folder) if w.redraw and runner and folder else None)
        asked = {k: state[k] for k in asked}
        notes, (fronts, _) = hidden_drafts.since(source, w.layers, w.picture, w.name), hidden_drafts.outlines(source)
        if folder:
            hidden_drafts.carry(source, folder)
    elif runner and folder:
        runner = hidden_drafts.keeping(runner, folder)
        hidden_drafts.stand(folder, w.layers, w.name, w.picture, w.module.redo_fronts(w.layers, w.layers.get(w.name)))

    def kept(thing, drawing, picture):
        cover_name = thing.removeprefix(f"{w.name}_")
        shown[cover_name, drawing] = picture
        return f"{cover_name}/{drawing}"

    out, tree = w.module.redo(w.layers, w.layers.tree or {"parts": []}, [{**asked["ask"], "take": w.pick}], runner=runner,
                             seed=asked["ask"]["seed"], seam=w.seam, changed=changed, drafts=asked["drafts"], tries=tries, kept=kept, fronts=fronts, pixel_art=w.pixel_art)
    drawn = {t["drawing"] for t in tries if t.get("drawing")}
    picks = set(w.pick.values() if isinstance(w.pick, dict) else [w.pick] if w.pick else ())
    if unknown := sorted(p for p in picks if p.removesuffix("_tight_join") not in drawn):
        raise Refused(f"There is no draft {', '.join(unknown)}. There are {', '.join(sorted(drawn))}"
                      + "".join(removal_drafts.not_drawn(p, [t["failed"] for t in tries if t.get("failed")]) for p in unknown) + ".")
    w.told["hidden"] = {**(hidden_drafts.save(folder, w.name, asked, tries, shown) if folder else {}), "reused_emptied": w.emptied is not None,
                        "review_state": "looked at" if picks else "not looked at", **({"notes": notes} if notes else {}),
                        "drawn_by": [drawn_by(t["engine"], t.get("prompt")) for t in tries if t.get("taken")]}
    if w.stop_at:
        kept = {k: w.told["hidden"][k] for k in ("candidates_sheet", "peel_state", "candidates", "failed_drafts", "notes") if w.told["hidden"].get(k)}
        w.told["hidden"] = {"status": "choose", **kept, "not_looked_at": True}
        return ("set", w.layers, [])
    out.tree = tree if w.layers.tree is not None else None
    return ("set", out, sorted(changed))


def _under(w):
    part = row(w.layers.tree, w.name) or {}
    parent_val = w.parent or part.get("parent")
    about_val = w.about if w.about is not None else part.get("joint")
    if not about_val or not parent_val:
        raise Refused(f"{w.name} has no {'joint' if parent_val else 'part that it hangs on'} yet, so nothing says what its movement uncovers.")
    kwargs = {
        "source_rgb": w.picture[..., :3],
        "parent_name": w.parent,
        "cover_name": w.cover,
        "about": w.about,
        "range_deg": w.range_deg,
        "joint_kind": w.joint_kind,
        "cover_say": w.cover_say,
        "behind_say": w.behind_say,
        "behind_rgb": w.behind,
        "seam": w.seam,
        "behind_parts": w.behind_parts,
        "opening_say": w.opening_say,
        "along_names": tuple(w.along or ()),
        "piece_masks": w.along_masks,
        "shadow": w.shadow,
        "pick": w.pick,
        "cutout_second_look": w.cutout_second_look,
        "seed": w.seed,
        "prompt": w.say_given,
        "runner": w.runner,
        "dest": w.dest,
        "drafts": w.drafts,
        "emptied": w.emptied,
        "stop_at": w.stop_at,
        "redraw": w.redraw,
    }
    search_warnings = []
    if w.render and w.finder != "cpu" and w.dest is not None:
        from pathlib import Path
        import layer_steps
        kwargs["search_fn"] = layer_steps._lift_search(Path(w.dest) / "work_behind_look", search_warnings)
    out, facts = w.module.run_joint(w.layers, w.layers.tree, w.name, **kwargs)
    if search_warnings:
        facts.setdefault("lift", {}).setdefault("warnings", []).extend(search_warnings)
    shape = facts.get("shape") or {}
    changed = [n for n in dict.fromkeys((w.name, shape.get("target_layer"), shape.get("parent_layer"), facts.get("background_updated"), *(facts.get("rest_updated") or ()))) if n and n in out.names()]
    changed.extend(n for n in facts.get("rest_updated") or () if n not in out.names() and n in w.layers.names()
                   and w.layers.rest_patch_carrier(w.layers.get(n)))
    if w.shadow == "layer" and facts.get("behind", {}).get("status") != "choose" and not facts.get("shadow_lifted"):
        sw = SimpleNamespace(**{**w.__dict__, "layers": out, "old": out.get(w.name)})
        try:
            _, s_out, s_changed = _shadow(sw)
            out = s_out
            changed = list(dict.fromkeys([*changed, *s_changed]))
            facts["shadow_lifted"] = True
        except Refused as exc:
            facts["shadow_lifted"] = False
            facts["shadow_note"] = str(exc)
    w.told["under"] = facts
    return ("set", out, changed)


def _kept_plate(layers, name):
    """The emptied picture a lift stored for `name` beside the layer set, as RGB, or None. Only a path inside the set's folder counts
    when it is a relative one."""
    from pathlib import Path
    import numpy as np
    from PIL import Image

    ref = ((layers.source or {}).get("behind_plates") or {}).get(name)
    if not isinstance(ref, str) or not ref:
        return None
    path = Path(ref)
    if not path.is_absolute():
        if getattr(layers, "folder", None) is None:
            return None
        base = Path(layers.folder).resolve()
        path = (base / path).resolve()
        if not path.is_relative_to(base):
            return None
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _light_above(order, start_idx, mask):
    """Cumulative multiply light factor (N, 3) from all visible multiply layers in `order[start_idx:]` at `mask`."""
    import numpy as np

    light = np.ones((int(mask.sum()), 3), dtype=np.float64)
    for la in order[start_idx:]:
        if la.visible and la.blend == "multiply":
            px = la.rgba[mask] / 255.0
            light *= 1.0 - px[:, 3:] * la.opacity * (1.0 - px[:, :3])
    return light


def _without_shade(out, name, wrote, *, include_above=False):
    """Take the shade that multiplies between a receiver and `name` (or above `name` too when `include_above=True`)
    out of the colours the receiver got from the picture: it falls on them again. `wrote`: {receiver: bool mask}."""
    import numpy as np

    order = out.ordered()
    top = next(i for i, la in enumerate(order) if la.name == name)
    for receiver, at in wrote.items():
        low = next(i for i, la in enumerate(order) if la.name == receiver)
        end = len(order) if include_above else top
        light = _light_above(order[:end], low + 1, at)
        shaded = (light < 1).any(axis=1)
        if shaded.any():
            to = tuple(k[shaded] for k in np.nonzero(at))
            la = out.get(receiver)
            la.rgba[to[0], to[1], :3] = np.clip(np.rint(la.rgba[to][:, :3] / np.maximum(light[shaded], 1e-3)), 0, 255).astype(np.uint8)


def _keep_rest(before, out, picture, changed):
    """Put the pixels of the `changed` layers back where `before` gave the picture and `out` does not. Returns how many."""
    import numpy as np

    off = lambda s: np.abs(s.composite().astype(np.int16) - picture).max(axis=2) > 1  # noqa: E731
    bad = off(out)
    if bad.any():
        bad &= ~off(before)
    for name in changed if bad.any() else ():
        la, was = out.get(name), before.get(name)
        la.rgba[bad] = was.rgba[bad]
        if la.made is not None:
            la.made[bad] = 0 if was.made is None else was.made[bad]
            la.completed = la.made > 0
    return int(bad.sum())


def _rest_layers_of(layers, carrier_name):
    return [la for la in layers.layers if layers.rest_patch_carrier(la) == carrier_name]


def _clear_rest_patches(layers, carrier_name, mask):
    import layer_cleanup

    for rp in list(_rest_layers_of(layers, carrier_name)):
        if (rp.rgba[..., 3] > 0)[mask].any():
            layer_cleanup.writable(rp).rgba[mask] = 0
            layer_cleanup._rest_patch_box(layers, rp)


def _up_to(layers, name):
    """RGBA uint8 of `name`, its own corrections at rest and all that lies behind it."""
    order = {la.name: i for i, la in enumerate(layers.ordered())}
    return flat(layers, lambda q: order[q.name] <= order[name] or layers.rest_patch_carrier(q) == name)


def _missing_at_rest(out, name, at, was):
    """((ys, xs), RGBA) of the pixels of `at` where `out` up to `name` no longer gives `was`, for the layer that shows at rest only. None without any."""
    import numpy as np

    miss = at & (was[..., 3] > 0) & (_up_to(out, name) != was).any(axis=2)
    return (np.nonzero(miss), was[miss]) if miss.any() else None


def _carrier_alpha(layers, name):
    import numpy as np

    parts = [layers.get(name).alpha, *(rp.alpha for rp in _rest_layers_of(layers, name))]
    return np.maximum.reduce(parts) if len(parts) > 1 else parts[0]


def _may_open(tree, name, check="may_open"):
    """The numbered places on `name` that may be openings and were left solid (`layer_matte.gap_places`)."""
    if check != "may_open":
        return []
    return [p for o in (row(tree, name) or {}).get("open") or () if o.get("check") == "may_open" for p in o.get("places") or () if isinstance(p, dict) and p.get("id")]


def _place_local(place, shape, layer_name):
    import layer_matte

    try:
        return layer_matte.gap_local_mask(place, shape)
    except (KeyError, ValueError, TypeError) as exc:
        raise Refused(f"{layer_name}: {exc}; it cannot be answered by number.") from exc


_WINDOW_LAYER_FIELDS = ("rgba", "made", "completed")


def _crop_set(layers, win):
    """Cropped LayerSet on `win = (slice_y, slice_x)` preserving every setting and layer field."""
    import copy
    from layerset import LayerSet

    wy, wx = win
    sub = LayerSet(
        wx.stop - wx.start, wy.stop - wy.start,
        profile=layers.profile, space=layers.space, background=layers.background,
        source=copy.deepcopy(layers.source), provenance=copy.deepcopy(layers.provenance),
        tree=layers.tree, depth=None if layers._depth is None else layers._depth[win].copy(),
    )
    sub.folder = layers.folder
    sub.layers = [
        la.copy(
            rgba=la.rgba[win].copy(),
            made=None if la.made is None else la.made[win].copy(),
            completed=None if la.completed is None else la.completed[win].copy(),
            depth=None if la._depth is None else la._depth[win].copy(),
        )
        for la in layers.layers
    ]
    return sub


def _stitch_layer_window(dst, src, win):
    """Write `src`'s fields back into `dst` inside `win` for every field in `_WINDOW_LAYER_FIELDS`, leaving outside untouched."""
    import numpy as np

    shape = dst.alpha.shape
    for field in _WINDOW_LAYER_FIELDS:
        d_val = getattr(dst, field)
        s_val = None if src is None else getattr(src, field)
        if s_val is not None:
            if d_val is None:
                d_val = np.zeros((*shape, *s_val.shape[2:]), dtype=s_val.dtype)
                setattr(dst, field, d_val)
            getattr(dst, field)[win] = s_val
        elif d_val is not None:
            d_val[win] = 0
    if src is not None:
        dst.ways = list(src.ways)


def _answered(w):
    """Parsed numbered `places` answers (`drop` and `keep` lists with decoded masks), or None for non-numbered calls."""
    from pathlib import Path
    from cutout import normalize_places, split_places_sheet
    import layer_steps

    if w.places is None or isinstance(w.places, list):
        return None
    if not isinstance(w.places, dict):
        raise Refused("`places` must be an object of numbered places or a list of place choices.")
    try:
        raw_answers, given_sheet = split_places_sheet(w.places)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if not raw_answers:
        raise Refused('`places` cannot be empty; give numbered places such as {"ALL": "drop"} or leave `places` out.')
    try:
        answers = normalize_places(raw_answers)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    if "other" in answers.values():
        raise Refused("A numbered place takes drop, so that the ground shows, or keep.")
    waiting = _may_open(w.layers.tree, w.name)
    part = row(w.layers.tree, w.name) or {}
    legacy_opened = [p["id"] for o in part.get("open") or () if o.get("check") == "opened"
                     for p in o.get("places") or () if isinstance(p, dict) and p.get("id")]
    sheet_info = part.get("openings_sheet") if isinstance(part.get("openings_sheet"), dict) else {}
    cur_sid = layer_steps.places_sheet_id(w.layers.tree, w.name)
    cur_file = sheet_info.get("file") or f"openings/{w.name}.png"
    if asked_legacy := sorted(set(answers) & set(legacy_opened)):
        raise Refused(
            f"{', '.join(asked_legacy)} on {w.name} comes from an earlier state that opened places by itself; lift {w.name} again."
        )
    if not waiting:
        if legacy_opened:
            raise Refused(f"{w.name} comes from an earlier state that opened places by itself; lift {w.name} again.")
        if given_sheet is not None:
            raise Refused(f"These answers are for an older sheet; {w.name} has no numbered places left.")
        raise Refused(f"{w.name} has no numbered places. Leave `places` out, or give boxes or masks in it.")
    if given_sheet is not None and cur_sid is not None and given_sheet != cur_sid:
        if not sheet_info.get("sheet_id"):
            if getattr(w, "dest", None) is not None and str(w.dest) != ".":
                layer_steps.openings_sheets(w.picture, w.layers, Path(w.dest), only={w.name})
            else:
                part["openings_sheet"] = {"file": cur_file, "sheet_id": cur_sid}
        raise Refused(f"These answers are for an older sheet; look at {cur_file} (sheet {cur_sid}) and answer again.")
    w_ids = [p["id"] for p in waiting]
    if unknown := sorted(set(answers) - {"ALL", *w_ids}):
        hint = f" Look at {cur_file} (sheet {cur_sid})." if cur_sid else ""
        raise Refused(f"{w.name} has no place {', '.join(unknown)}. There are {', '.join(w_ids)}.{hint}")
    shape = w.picture.shape[:2]
    drop_places, keep_places = [], []
    for p in waiting:
        act = answers.get(p["id"], answers.get("ALL"))
        if act == "drop":
            box, lm = _place_local(p, shape, w.name)
            drop_places.append((p, box, lm))
        elif act == "keep":
            box, lm = _place_local(p, shape, w.name)
            keep_places.append((p, box, lm))
    return {"drop": drop_places, "keep": keep_places}


def _open_named(w, opens, behind, *, limit=None, band=None):
    """(alpha 0..1, colour, where they count): `w.old` with `opens` (bool) open, its soft edges fitted to the picture."""
    import numpy as np
    from scipy import ndimage
    import layer_matte

    alpha = w.old.alpha.astype(np.float32) / 255
    colour = w.old.rgba[..., :3].copy()
    band = max(2, round(max(opens.shape) / 600)) if band is None else int(band)
    near = ndimage.binary_dilation(opens, iterations=band + 1)
    if limit is not None:
        near &= limit
    if not near.any():
        return alpha, colour, np.zeros(opens.shape, bool)
    y, x = np.nonzero(near)
    win = np.s_[max(0, y.min() - 4 * band):y.max() + 4 * band + 1, max(0, x.min() - 4 * band):x.max() + 4 * band + 1]
    thing, opened = ((alpha >= .5) | opens)[win], opens[win]
    seen, ground = w.picture[win][..., :3], w.picture[win][..., :3] if behind is None else behind[win][..., :3]
    ground = np.where(opened[..., None], seen, ground)               # the ground is seen there
    cov = np.where(opened, 0, alpha[win]).astype(np.float32)
    fitted, paint = layer_matte.against(
        seen, ground, thing & ~opened, band, closed=thing,
        pixel_art=layer_matte._hard_flat_or_pixel(seen, thing & ~opened, bool(w.pixel_art)),
        gaps=opened, coverage=cov,
    )
    near = near[win] & thing
    alpha[win] = np.where(near, np.where(opened, 0, fitted), alpha[win])
    colour[win][near] = paint[near]
    where = np.zeros(opens.shape, bool)
    where[win] = near
    return alpha, colour, where


def _say_painted(layers, name):
    """Mark the numbered places of `name` that lie mostly in a part a model painted under a cover. Returns their names."""
    import layer_rounds

    la, part = layers.get(name) if name in layers.names() else None, row(layers.tree, name)
    if la is None or part is None:
        return []
    hidden, ids = None, []
    for i, o in enumerate(part.get("open") or ()):
        if o.get("check") != "may_open":
            continue
        if hidden is None:
            hidden = (cover(layers, name) >= .5) & (la.made > 0) if la.made is not None else la.alpha < 0
        for p in o.get("places") or ():
            if not p.get("mask"):
                continue
            (x0, y0, x1, y1), lm = _place_local(p, hidden.shape, name)
            p.pop("painted", None)
            if hidden[y0:y1, x0:x1][lm].mean() > .5:
                p["painted"] = True
                ids.append(p["id"])
        if o.get("places"):
            part["open"][i] = {**o, "say": layer_rounds.may_open(o["places"], has_cutout=o.get("has_cutout"))["say"]}
    return ids


def _kept_places(tree, name):
    """The rows of the places of `name` that a caller said to keep, for the life of the set."""
    part = row(tree, name) or {}
    return [*(part.get("kept_places") or ()), *(p for p in part.get("rims_asked") or () if p.get("answer") == "keep")]


def _kept_mask(layers, name):
    import numpy as np

    out = np.zeros((layers.height, layers.width), bool)
    for p in _kept_places(layers.tree, name):
        (x0, y0, x1, y1), lm = _place_local(p, out.shape, name)
        out[y0:y1, x0:x1] |= lm
    return out


def _settle_places(tree, name, answered, kept=()):
    """Take the answered places out of the open points of `name`. The others keep their numbers, and those of `kept` are remembered."""
    import layer_steps

    part = row(tree, name)
    if part is None:
        return
    next_id = int(part.get("next_place_id") or 1)
    left = []
    for o in part.get("open") or ():
        if o.get("check") == "may_open":
            for p in o.get("places") or ():
                pid = str(p.get("id") or "")
                if pid.startswith("P") and pid[1:].isdigit():
                    next_id = max(next_id, int(pid[1:]) + 1)
            if held := [{key: p[key] for key in ("id", "at", "pixels", "mask") if key in p} for p in o.get("places") or () if p.get("id") in kept]:
                part["kept_places"] = [*(part.get("kept_places") or ()), *held]
            places = [p for p in o.get("places") or () if p.get("id") not in answered]
            if not places:
                continue
            import layer_rounds

            o = layer_rounds.may_open(places, has_cutout=o.get("has_cutout"))
        left.append(o)
    part["open"] = left
    part["next_place_id"] = next_id
    sid = layer_steps.places_sheet_id(tree, name)
    if sid is not None:
        part["openings_sheet"] = {"file": f"openings/{name}.png", "sheet_id": sid}
    else:
        part.pop("openings_sheet", None)


def _places_write_limit(layers, name, names, k, active_mask, keep_mask, band):
    """bool (H, W): pixels sanctioned for writing when opening `active_mask`.
    Includes `active_mask` plus a `band`-px fitting rim that never enters keep masks,
    the outer silhouette / soft outer rim of `name`, or unrelated rest corrections."""
    import numpy as np
    from scipy import ndimage

    if band <= 0 or not active_mask.any():
        return active_mask.copy()
    orig_a = layers.get(name).alpha
    filled = ndimage.binary_fill_holes(orig_a >= 128)
    outer_rim = ~ndimage.binary_erosion(filled, iterations=band, border_value=1) | (orig_a < 255)
    any_rest = np.zeros(active_mask.shape, bool)
    for n in (*names[:k], name):
        for rp in _rest_layers_of(layers, n):
            any_rest |= rp.alpha > 0
    ring = ndimage.binary_dilation(active_mask, iterations=band) & ~active_mask
    ring &= ~keep_mask & ~outer_rim & ~any_rest
    return active_mask | ring


def _check_write_limit(before, after, write_zone):
    """Raise Refused if any layer in `before` or `after` differs outside `write_zone` on any field in `_WINDOW_LAYER_FIELDS`."""
    import numpy as np

    outside = ~write_zone
    if not outside.any():
        return
    now = {la.name: la for la in after.layers}
    for la in before.layers:
        q = now.get(la.name)
        for field in _WINDOW_LAYER_FIELDS:
            v0 = getattr(la, field)
            v1 = None if q is None else getattr(q, field)
            if v0 is None and v1 is None:
                continue
            ref = v0 if v0 is not None else v1
            a0 = np.zeros(ref.shape, dtype=ref.dtype) if v0 is None else v0
            a1 = np.zeros(ref.shape, dtype=ref.dtype) if v1 is None else v1
            if not np.array_equal(a0[outside], a1[outside]):
                raise Refused(f"{la.name} {field} changed outside the write limit of the named places.")


def _stamp_places(items, shape):
    import numpy as np

    out = np.zeros(shape, bool)
    for item in items:
        (x0, y0, x1, y1), lm = item[1], item[-1]
        out[y0:y1, x0:x1] |= lm
    return out


def _apply_numbered_gaps_window(w, named, names, k, k_all, all_z, owner, cov_above, effective_behind, *, band):
    """Apply numbered `places` answers atomically per place (whole or not at all) inside the working window,
    keeping each place as `(box, local_mask)` instead of full-canvas masks."""
    from types import SimpleNamespace
    import numpy as np
    from scipy import ndimage
    import layer_cleanup

    shape = owner.shape
    h_w, w_w = shape
    before_carrier_a = _carrier_alpha(w.layers, w.name)
    off = lambda s: np.abs(s.composite().astype(np.int16) - w.picture).max(axis=2) > 1  # noqa: E731
    before_off = off(w.layers)
    before_le_k = _up_to(w.layers, w.name)

    stay_solid_ids = []
    behind_holds = []
    keep_protect = np.zeros(shape, bool)
    keep_items = []
    behind_rgb = flat(w.layers, lambda q: all_z[q.name] < k_all)[..., :3] if (k > 0 and named["keep"]) else None
    for p, box, lm in named["keep"]:
        x0, y0, x1, y1 = box
        stay_solid_ids.append(p["id"])
        keep_protect[y0:y1, x0:x1] |= lm
        keep_items.append((p["id"], box, lm))
        if behind_rgb is not None:
            diff = np.abs(w.picture[y0:y1, x0:x1][lm, :3].astype(np.int16) - behind_rgb[y0:y1, x0:x1][lm, :3]).max(axis=1)
            if diff.size and float(np.median(diff)) <= 16.0:
                behind_holds.append(p["id"])
                w.told.setdefault("notes", []).append(
                    f"{p['id']} stays part of {w.name}, and the picture behind still holds a piece of {w.name} there."
                )

    for p, (x0, y0, x1, y1), lm in w.kept:                  # said in an earlier call
        keep_protect[y0:y1, x0:x1] |= lm
        keep_items.append((p["id"], (x0, y0, x1, y1), lm))

    def _keep_owners(box, sub_mask):
        x0, y0, x1, y1 = box
        who = []
        for kid, (kx0, ky0, kx1, ky1), klm in keep_items:
            ix0, iy0 = max(x0, kx0), max(y0, ky0)
            ix1, iy1 = min(x1, kx1), min(y1, ky1)
            if ix1 > ix0 and iy1 > iy0:
                if (sub_mask[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] & klm[iy0 - ky0:iy1 - ky0, ix0 - kx0:ix1 - kx0]).any():
                    who.append(kid)
        return who

    already_open_ids = []
    to_open = []
    fully_kept_drops = []
    kept_overlap = {}
    for p, box, lm in named["drop"]:
        x0, y0, x1, y1 = box
        if not (lm & (before_carrier_a[y0:y1, x0:x1] > 0)).any():
            already_open_ids.append(p["id"])
            continue
        shared = lm & keep_protect[y0:y1, x0:x1]
        if shared.any():
            k_who = _keep_owners(box, shared)
            kept_overlap[p["id"]] = {"pixels": int(shared.sum()), "kept_by": k_who}
        lm_eff = lm & ~shared
        if not (lm_eff & (before_carrier_a[y0:y1, x0:x1] > 0)).any():
            fully_kept_drops.append((p, box, lm))
        else:
            to_open.append((p, box, lm, lm_eff))

    if already_open_ids:
        verb = "is" if len(already_open_ids) == 1 else "are"
        w.told.setdefault("notes", []).append(
            f"{', '.join(already_open_ids)} on {w.name} {verb} already open; nothing changed."
        )

    if not to_open:
        partial = []
        for p, box, lm in fully_kept_drops:
            x0, y0, x1, y1 = box
            rem = lm & (before_carrier_a[y0:y1, x0:x1] > 0)
            k_who = _keep_owners(box, rem)
            partial.append({"id": p["id"], "action": "drop", "remaining_pixels": int(rem.sum()),
                            "covered_by": [], "kept_by": k_who, "kept_pixels": int(rem.sum())})
            w.told.setdefault("notes", []).append(
                f"{p['id']} on {w.name} is only partly open ({int(rem.sum())} pixels left, kept by {', '.join(k_who)}); its number stays open."
            )
        w.told["answered"] = {
            "opened": [],
            "kept": stay_solid_ids,
            "behind_holds": behind_holds,
            "partial": partial,
            "already_open": already_open_ids,
            "pixels": 0,
            "write_limit": {"band": band, "pixels": 0, "layers": []},
            **({"kept_overlap": kept_overlap} if kept_overlap else {}),
        }
        if not stay_solid_ids:
            return w.layers.copy(), [], None
        out = w.layers.copy()
        _settle_places(out.tree, w.name, set(stay_solid_ids), kept=set(stay_solid_ids))
        return out, [w.name], None

    def _try_apply(open_list):
        out = w.layers.copy()
        changed_set = set()
        blocked_receiver = np.zeros(shape, dtype=bool)
        got = np.zeros(shape, dtype=bool)                   # where a layer behind had nothing and has the seen paint now
        translucent = np.zeros(shape, dtype=bool)
        wrote = {}
        tgt = out.get(w.name)
        orig_rgba = w.layers.get(w.name).rgba
        orig_alpha = orig_rgba[..., 3]
        opens = _stamp_places(open_list, shape)
        write_zone = _places_write_limit(w.layers, w.name, names, k, opens, keep_protect, band) if open_list else np.zeros(shape, bool)

        if open_list:
            alpha, colour, where = _open_named(w, opens, effective_behind, limit=write_zone, band=band)
            where &= write_zone
            new = owner.copy()
            at_new = where & (before_carrier_a > 0)
            new[at_new] = 0 if k > 0 else -1
            for j in range(k):
                new[at_new & (w.layers.get(names[j]).alpha > 0)] = j
            a_u8 = np.clip(np.rint(np.clip(alpha, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
            vis_open = (cov_above == 0) & (before_carrier_a > 0) & where
            recv = np.where((new >= 0) & (new < k), new, np.where((owner >= 0) & (owner < k), owner, 0 if k > 0 else -1))
            changed_set.add(w.name)

            order_now = out.ordered()
            top_now = next(i for i, la in enumerate(order_now) if la.name == w.name)

            def _lies_bare(j, at):
                """`at` where the layer has no paint, or solid paint that a model made and the picture now shows better. Its other paint stays, and the rest layer gives the picture."""
                la, thing = out.get(names[j]), w.layers.get(w.name)
                if la.made is None:
                    return at & (la.alpha == 0)
                seen = thing.made is None or thing.made == 0           # where the thing is drawn itself, nothing was seen
                return at & ((la.alpha == 0) | (la.made > 0) & (la.alpha == 255) & seen)

            def _give(j, at, rgba):
                la = out.get(names[j])
                la.rgba[at] = rgba
                _clear_rest_patches(out, names[j], at)
                for field, none in (("made", 0), ("completed", False)):
                    if getattr(la, field) is not None:
                        getattr(la, field)[at] = none
                wrote[names[j]] = wrote.get(names[j], False) | at
                got[at] = True
                changed_set.add(names[j])

            def _apply_soft(mask_soft, target_rgb, recv_idx, *, unshade_above=False):
                opaque = target_rgb[..., 3] == 255
                translucent[:] |= mask_soft & ~opaque
                mask_soft = mask_soft & opaque
                for j in np.unique(recv_idx[mask_soft]):
                    j = int(j)
                    if j < 0:
                        continue
                    at = mask_soft & (recv_idx == j)
                    mid_cov = np.zeros(at.shape, dtype=bool)
                    for mid in range(j + 1, k):
                        mid_cov |= out.get(names[mid]).alpha > 0
                    ok_at = at & (~mid_cov)
                    blocked = at & mid_cov
                    if blocked.any():
                        blocked_receiver[blocked] = True
                        tgt.rgba[blocked] = orig_rgba[blocked]
                    if not ok_at.any():
                        continue
                    has = ok_at & ~_lies_bare(j, ok_at)
                    tgt.rgba[has, :3], tgt.rgba[has, 3] = np.clip(np.rint(colour[has]), 0, 255), a_u8[has]
                    _clear_rest_patches(out, w.name, ok_at)
                    ok_at = ok_at & ~has
                    if not ok_at.any():
                        continue
                    pic_f = target_rgb[ok_at, :3].astype(np.float64)
                    if unshade_above:
                        light_ab = _light_above(order_now, top_now + 1, ok_at)
                        if (light_ab < 1.0).any():
                            pic_f = np.clip(np.rint(pic_f / np.maximum(light_ab, 1e-3)), 0, 255)
                    af = (a_u8[ok_at].astype(np.float64) / 255.0 * tgt.opacity)[:, None]
                    fg_f = colour[ok_at].astype(np.float64)
                    bg_rest = np.clip(np.rint((pic_f - af * fg_f) / np.maximum(1.0 - af, 1e-6)), 0, 255)
                    comp = np.rint(af * fg_f + (1.0 - af) * bg_rest)
                    bad_c = np.max(np.abs(comp - pic_f), axis=-1) > 1.0
                    if bad_c.any():
                        fg_f[bad_c] = np.clip(
                            np.rint((pic_f[bad_c] - (1.0 - af[bad_c]) * bg_rest[bad_c]) / np.maximum(af[bad_c], 1e-6)),
                            0, 255,
                        )
                    tgt.rgba[ok_at, :3] = fg_f.astype(np.uint8)
                    tgt.rgba[ok_at, 3] = a_u8[ok_at]
                    _give(j, ok_at, np.column_stack((bg_rest, np.full(len(bg_rest), 255))).astype(np.uint8))

            opened_m = vis_open & (a_u8 == 0) & (recv >= 0)
            if opened_m.any():
                tgt.rgba[opened_m, 3] = 0
                for j in np.unique(recv[opened_m]):
                    j = int(j)
                    at = opened_m & (recv == j)
                    mid_cov = np.zeros(at.shape, dtype=bool)
                    for mid in range(j + 1, k):
                        mid_cov |= out.get(names[mid]).alpha > 0
                    ok_at = at & (~mid_cov)
                    blocked = at & mid_cov
                    if blocked.any():
                        blocked_receiver[blocked] = True
                        tgt.rgba[blocked, 3] = orig_alpha[blocked]
                    if ok_at.any():
                        _clear_rest_patches(out, w.name, ok_at)
                        if (bare := _lies_bare(j, ok_at)).any():
                            _give(j, bare, w.picture[bare])

            soft = vis_open & (a_u8 > 0) & (a_u8 < 255) & (recv >= 0)
            if soft.any():
                _apply_soft(soft, w.picture, recv, unshade_above=True)

            partial_band = (cov_above > 0) & (cov_above < 1.0) & where
            if partial_band.any():
                part_open = partial_band & (before_carrier_a > 0) & (a_u8 == 0) & (recv >= 0)
                if part_open.any():
                    for j in np.unique(recv[part_open]):
                        j = int(j)
                        at = part_open & (recv == j)
                        mid_cov = np.zeros(at.shape, dtype=bool)
                        for mid in range(j + 1, k):
                            mid_cov |= out.get(names[mid]).alpha > 0
                        blocked_receiver |= at & mid_cov
                        ok_at = at & (~mid_cov) & ((before_le_k[..., 3] == 255) | (j == 0) | ~_lies_bare(j, at))
                        if ok_at.any():
                            tgt.rgba[ok_at, 3] = 0
                            _clear_rest_patches(out, w.name, ok_at)
                            if (bare := _lies_bare(j, ok_at)).any():
                                _give(j, bare, before_le_k[bare])
                part_soft = partial_band & (before_carrier_a > 0) & (a_u8 > 0) & (a_u8 < 255) & (recv >= 0) & ((before_le_k[..., 3] == 255) | (recv == 0))
                if part_soft.any():
                    _apply_soft(part_soft, before_le_k, recv, unshade_above=False)

            _without_shade(out, w.name, wrote, include_above=True)
            gone = write_zone & (tgt.alpha == 0)            # an opening has no paint of a model either
            for field, none in (("made", 0), ("completed", False)):
                if getattr(tgt, field) is not None:
                    getattr(tgt, field)[gone] = none

        rest = _missing_at_rest(out, w.name, write_zone & ~got, before_le_k)
        proof = out
        if rest is not None:
            proof = out.copy()
            layer_cleanup.rest_patch(proof, proof.get(w.name), *rest, plain=True)
        bad = off(proof) & ~before_off
        rim_bad_any = (bad & ~opens).any()
        rim_tr_any = (translucent & ~opens).any()
        rpad = band + 1

        def _local_rim(box, lm_eff):
            x0, y0, x1, y1 = box
            rx0, ry0 = max(0, x0 - rpad), max(0, y0 - rpad)
            rx1, ry1 = min(w_w, x1 + rpad), min(h_w, y1 + rpad)
            sub = np.zeros((ry1 - ry0, rx1 - rx0), bool)
            sub[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0] = lm_eff
            return (slice(ry0, ry1), slice(rx0, rx1)), ndimage.binary_dilation(sub, iterations=rpad)

        direct_fail, rim_fail, ok = [], [], []
        for item in open_list:
            p, box, _lm, lm_eff = item
            x0, y0, x1, y1 = box
            if (bad[y0:y1, x0:x1] & lm_eff).any():
                direct_fail.append((item, "opening it would change the picture at rest"))
            elif (blocked_receiver[y0:y1, x0:x1] & lm_eff).any():
                direct_fail.append((item, "another layer covers the layer beneath it"))
            elif (translucent[y0:y1, x0:x1] & lm_eff).any():
                direct_fail.append((item, "opening it would require repainting a translucent composite"))
            elif rim_bad_any or rim_tr_any:
                rsl, rmask = _local_rim(box, lm_eff)
                rim_only = rmask & ~opens[rsl]
                if rim_bad_any and (bad[rsl] & rim_only).any():
                    rim_fail.append((item, "opening it would change the picture at rest"))
                elif rim_tr_any and (translucent[rsl] & rim_only).any():
                    rim_fail.append((item, "opening it would require repainting a translucent composite"))
                else:
                    ok.append(item)
            else:
                ok.append(item)
        return SimpleNamespace(out=out, changed=changed_set, ok=ok, direct_fail=direct_fail, rim_fail=rim_fail, write_zone=write_zone, rest=rest)

    cur_open = list(to_open)
    failed_open = []
    rest = None
    out, changed_set, ok_open = w.layers.copy(), set(), []
    write_zone = np.zeros(shape, bool)
    while cur_open:
        trial = _try_apply(cur_open)
        out, changed_set, write_zone, rest = trial.out, trial.changed, trial.write_zone, trial.rest
        if not (trial.direct_fail or trial.rim_fail):
            ok_open = trial.ok
            break
        if trial.direct_fail:
            drop_ids = {it[0]["id"] for it, _ in trial.direct_fail}
            for it, why in trial.direct_fail:
                failed_open.append((it[0]["id"], why))
                w.told.setdefault("notes", []).append(f"{it[0]['id']} stayed shut on {w.name}: {why}.")
            cur_open = [it for it in cur_open if it[0]["id"] not in drop_ids]
        elif len(trial.rim_fail) > 1:
            kept = list(trial.ok)
            for it, why in trial.rim_fail:
                t1 = _try_apply([it])
                if t1.ok and not (t1.direct_fail or t1.rim_fail):
                    kept.append(it)
                else:
                    failed_open.append((it[0]["id"], why))
                    w.told.setdefault("notes", []).append(f"{it[0]['id']} stayed shut on {w.name}: {why}.")
            if len(kept) == len(cur_open):
                for it, why in trial.rim_fail:
                    failed_open.append((it[0]["id"], why))
                    w.told.setdefault("notes", []).append(f"{it[0]['id']} stayed shut on {w.name}: {why}.")
                cur_open = list(trial.ok)
            else:
                cur_open = kept
        else:
            for it, why in trial.rim_fail:
                failed_open.append((it[0]["id"], why))
                w.told.setdefault("notes", []).append(f"{it[0]['id']} stayed shut on {w.name}: {why}.")
            cur_open = list(trial.ok)
    else:
        out, changed_set, ok_open, write_zone, rest = w.layers.copy(), set(), [], np.zeros(shape, bool), None

    if changed_set:
        _check_write_limit(w.layers, out, write_zone)

    all_ordered = out.ordered()
    after_carrier_a = _carrier_alpha(out, w.name)
    top_idx = next((i for i, la in enumerate(all_ordered) if la.name == w.name), len(all_ordered))
    above_layers = [la for la in all_ordered[top_idx + 1:] if la.visible and not out.rest_patch_carrier(la)]

    opened_ids, partial = [], []
    ok_open_mask = np.zeros(shape, bool)
    for p, box, lm, _lm_eff in [*ok_open, *((p, b, m, m) for p, b, m in fully_kept_drops)]:
        x0, y0, x1, y1 = box
        rem = lm & (after_carrier_a[y0:y1, x0:x1] > 0)
        if rem.any():
            cov_names = [la.name for la in above_layers if (la.alpha[y0:y1, x0:x1][rem] > 0).any()]
            kept_rem = rem & keep_protect[y0:y1, x0:x1]
            kept_px = int(kept_rem.sum())
            kept_by = _keep_owners(box, kept_rem) if kept_px else []
            rec = {"id": p["id"], "action": "drop", "remaining_pixels": int(rem.sum()), "covered_by": cov_names}
            if kept_px:
                rec["kept_by"] = kept_by
                rec["kept_pixels"] = kept_px
            partial.append(rec)
            reasons = []
            if cov_names:
                reasons.append(f"covered by {', '.join(cov_names)}")
            if kept_by:
                reasons.append(f"kept by {', '.join(kept_by)}")
            why = ", ".join(reasons) if reasons else "another layer"
            w.told.setdefault("notes", []).append(
                f"{p['id']} on {w.name} is only partly open ({int(rem.sum())} pixels left, {why}); its number stays open."
            )
        else:
            opened_ids.append(p["id"])
        ok_open_mask[y0:y1, x0:x1] |= lm

    opened_px = int(((before_carrier_a > 0) & (after_carrier_a == 0) & ok_open_mask).sum()) if ok_open else 0
    settled = {*opened_ids, *stay_solid_ids}
    if settled:
        _settle_places(out.tree, w.name, settled, kept=set(stay_solid_ids))
        changed_set.add(w.name)

    changed_out = [n for n in names if n in changed_set]
    w.told["answered"] = {
        "opened": opened_ids,
        "kept": stay_solid_ids,
        "behind_holds": behind_holds,
        "stayed_shut": [pid for pid, _ in failed_open],
        "partial": partial,
        "already_open": already_open_ids,
        "pixels": opened_px,
        "write_limit": {"band": band, "pixels": int(write_zone.sum()), "layers": changed_out},
        **({"kept_overlap": kept_overlap} if kept_overlap else {}),
    }
    if not changed_set:
        return w.layers.copy(), [], None
    return out, changed_out, rest


def _apply_numbered_gaps(w, named, all_ordered, names):
    """Run numbered `places` inside a tight padded window around the active places, then stitch changed slices back."""
    import copy
    from types import SimpleNamespace
    import numpy as np
    import layer_cleanup

    full_h, full_w = w.picture.shape[:2]
    band = 0 if w.pixel_art else max(2, round(max(full_h, full_w) / 600))
    all_items = [*named["drop"], *named["keep"]]
    if not all_items:
        w.told["answered"] = {
            "opened": [], "kept": [], "behind_holds": [], "already_open": [],
            "pixels": 0,
            "write_limit": {"band": band, "pixels": 0, "layers": []},
        }
        return ("set", w.layers.copy(), [])

    ux0 = min(box[0] for _, box, _ in all_items)
    uy0 = min(box[1] for _, box, _ in all_items)
    ux1 = max(box[2] for _, box, _ in all_items)
    uy1 = max(box[3] for _, box, _ in all_items)
    pad = max(32, 6 * band + 8)
    wx0, wy0 = max(0, ux0 - pad), max(0, uy0 - pad)
    wx1, wy1 = min(full_w, ux1 + pad), min(full_h, uy1 + pad)
    win = (slice(wy0, wy1), slice(wx0, wx1))

    sub_layers = _crop_set(w.layers, win)
    sub_all_ordered = sub_layers.ordered()
    sub_all_z = {la.name: i for i, la in enumerate(sub_all_ordered)}
    sub_k_all = sub_all_z[w.name]
    sub_k = names.index(w.name)
    sub_owner = _owners(sub_layers, names)

    full_behind = w.behind if w.behind is not None else _kept_plate(w.layers, w.name)
    if full_behind is not None:
        sub_behind = full_behind[win]
    elif sub_k > 0 and any(
        (la := sub_layers.get(names[j])).made is not None and ((la.made > 0) & (sub_owner == sub_k)).any()
        for j in range(sub_k)
    ):
        sub_behind = flat(sub_layers, lambda q: sub_all_z[q.name] < sub_k_all)[..., :3]
    else:
        sub_behind = None

    local_named = {
        key: [(p, (b[0] - wx0, b[1] - wy0, b[2] - wx0, b[3] - wy0), lm) for p, b, lm in items]
        for key, items in named.items()
    }
    kept = []
    for p in _kept_places(w.layers.tree, w.name):
        (x0, y0, x1, y1), lm = _place_local(p, (full_h, full_w), w.name)
        a, b, c, d = max(x0, wx0), max(y0, wy0), min(x1, wx1), min(y1, wy1)
        if a < c and b < d:
            kept.append((p, (a - wx0, b - wy0, c - wx0, d - wy0), lm[b - y0:d - y0, a - x0:c - x0]))
    sub_w = SimpleNamespace(
        layers=sub_layers,
        kept=kept,
        old=sub_layers.get(w.name),
        name=w.name,
        picture=w.picture[win],
        behind=sub_behind,
        pixel_art=w.pixel_art,
        seed=w.seed,
        told=w.told,
    )
    sub_out, changed_out, rest = _apply_numbered_gaps_window(
        sub_w, local_named, names, sub_k, sub_k_all, sub_all_z,
        sub_owner, cover(sub_layers, w.name), sub_behind, band=band,
    )
    if not changed_out:
        return ("set", w.layers.copy(), [])

    out = w.layers.copy()
    sub_by_name = {la.name: la for la in sub_out.layers}
    touched_rest = []
    for la in list(out.layers):
        sla = sub_by_name.get(la.name)
        is_rest = bool(out.rest_patch_carrier(la))
        if sla is None:
            if is_rest:
                _stitch_layer_window(la, None, win)
                touched_rest.append(la)
            continue
        if la.name in changed_out or is_rest:
            _stitch_layer_window(la, sla, win)
            if is_rest:
                touched_rest.append(la)
    out.tree = copy.deepcopy(sub_out.tree)
    for rp in touched_rest:
        layer_cleanup._rest_patch_box(out, rp)
    if rest is not None:
        (y, x), pixels = rest
        layer_cleanup.rest_patch(out, out.get(w.name), (y + wy0, x + wx0), pixels, plain=True)
    return ("set", out, changed_out)


def _painted_under(layers, name):
    """bool: paint of `name` that a model made and that lies wholly under what stands in front, or None. A strip that only backs a seam is none."""
    import numpy as np
    from scipy import ndimage

    la = layers.get(name)
    if la.made is None or not la.made.any():
        return None
    hidden = (la.made > 0) & (la.alpha > 0) & (cover(layers, name) >= 1)
    core = ndimage.binary_erosion(hidden, iterations=max(2, round(max(hidden.shape) / 600)))
    return hidden if core.sum() >= 64 else None


def _painted_opened(layers, name):
    """Whether the painted part was opened since `name` was painted last."""
    for r in reversed(layers.provenance or ()):
        if r.get("step") == "layerwork" and r.get("do") == "gaps" and r.get("layer") == name:
            if r.get("painted_part"):
                return True
        elif name in (*(r.get("changed") or ()), *(r.get("new") or ()), r.get("layer")):
            return False
    return False


def _lay_painted(w, opened, painted):
    """`w.layers` with the painted part as `opened` has it. Nothing is added to the thing; a layer behind gets the paint of an opening only where it has none at all."""
    import numpy as np

    out = w.layers.copy()
    got, tgt = opened.get(w.name), out.get(w.name)
    at = painted & (got.alpha <= tgt.alpha) & (got.rgba != tgt.rgba).any(-1)
    tgt.rgba[at] = got.rgba[at]
    tgt.made[at & (tgt.alpha == 0)] = 0
    tgt.completed = tgt.made > 0
    changed = [w.name]
    for la in opened.layers:
        if la.name == w.name or opened.rest_patch_carrier(la):      # the cover hides it at rest
            continue
        mine = out.get(la.name)
        to = at & (mine.alpha == 0) & (la.rgba != mine.rgba).any(-1)
        if to.any() and len(mine.ways) < 255:
            mine.rgba[to] = la.rgba[to]
            mine.ways = [*mine.ways, {"way": "gaps_painted", "seed": w.seed}]
            made = mine.made if mine.made is not None else np.zeros(to.shape, np.uint8)
            made[to] = len(mine.ways)
            mine.made, mine.completed = made, made > 0
            changed.append(la.name)
    return out, changed, int((at & (tgt.alpha == 0)).sum())


def _owners(layers, names):
    """(H, W) int: which of `names` (back to front) is seen most at each pixel, -1 where none is."""
    import numpy as np

    vis = layers.visible_masks()
    for la in layers.ordered():
        carrier = layers.rest_patch_carrier(la)
        if carrier and carrier in vis and la.name in vis:
            vis[carrier] = vis[carrier] + vis.pop(la.name)
    shape = (layers.height, layers.width)
    owner, best = np.full(shape, -1, dtype=np.int32), np.zeros(shape, dtype=np.float64)
    for i, name in enumerate(names):
        share = vis.pop(name)
        better = share > best
        owner[better] = i
        np.maximum(best, share, out=best)
        del share, better
    return owner


def _spread(picture, there):
    """`picture` with the colour of the nearest pixel of `there` (bool) wherever that is not set."""
    from scipy import ndimage

    if there.all() or not there.any():
        return picture
    return picture[tuple(ndimage.distance_transform_edt(~there, return_distances=False, return_indices=True))]


def _uncovered(w):
    """`w` on the set without what lies in front of the layer, and the picture is the accepted one without it."""
    order = [la.name for la in w.layers.ordered()]
    under = set(order[:order.index(w.name) + 1])
    sub = w.layers.copy()
    sub.layers = [la for la in sub.layers if la.name in under and not la.extra.get("rest_only") and not sub.rest_patch_carrier(la)]
    sub.provenance = []
    picture = sub.composite()
    picture[..., :3] = _spread(picture[..., :3], picture[..., 3] >= 128)    # nothing was painted there, and what is nearly clear has no colour to go by
    return SimpleNamespace(**{**vars(w), "layers": sub, "old": sub.get(w.name), "picture": picture, "told": {},
                              "depth": lambda: None, "depth_map": None, "along_masks": None})


def _seen_behind(w):
    """(RGB, bool where it is known): the accepted picture behind the layer, which is the layers below it put together. The caller's
    `behind` goes before it, and the emptied picture that a lift kept fills what no layer has."""
    import numpy as np

    if w.behind is not None:
        return w.behind[..., :3], np.ones(w.behind.shape[:2], bool)
    order = [la.name for la in w.layers.ordered()]
    below = set(order[:order.index(w.name)])
    ground = flat(w.layers, lambda q: q.name in below)
    known, plate = ground[..., 3] == 255, _kept_plate(w.layers, w.name)
    if plate is not None and plate.shape[:2] == known.shape:
        return np.where(known[..., None], ground[..., :3], plate), np.ones(known.shape, bool)
    return _spread(ground[..., :3], known), known


def _cut_out(w, names, behind, known):
    """(coverage 0..1, colour, its facts, whether a hidden part was found): one cutout of the layer on the picture of `w`."""
    import inspect
    from pathlib import Path
    import numpy as np

    k = names.index(w.name)
    owner = _owners(w.layers, names)
    rows = [{**(row(w.layers.tree, n) or {}), "name": n, "z": w.layers.get(n).z, "mask": owner == i, "area": int((owner == i).sum()), "box": w.layers.get(n).bbox()} for i, n in enumerate(names)]
    sig = inspect.signature(w.module.exact).parameters
    any_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values())
    plate = w.behind if w.behind is not None else _kept_plate(w.layers, w.name)
    if plate is None and known[owner == k].any() and known[owner == k].mean() >= .98:
        plate = behind
    sources, step_root = {}, Path(w.dest).parent
    asks = {"fill_runner": w.runner,                        # draws what lies behind when no emptied picture is known; a cutout has a runner of its own
            "way": w.way, "from_candidates": w.from_candidates, "neighbours": w.neighbours, "goes_too": w.goes_too, "place_ways": w.places,
            "peeled_map": None if w.peeled is None else {w.name: w.peeled}, "behind_map": None if plate is None else {w.name: plate},
            "pixel_art": w.pixel_art, "say": w.say or None, "seed": w.seed, "source_map_out": sources,
            **({"compare": True, "candidates_dir": step_root / "candidates", "ways_sheet_path": step_root / "ways.png"} if w.compare else {})}
    new, alphas, facts = w.module.exact(w.picture[..., :3], rows, owner, w.depth_map if w.from_candidates is not None else w.depth(), only=[w.name],
                                        **{key: v for key, v in asks.items() if v is not None and (any_kw or key in sig)})
    fk = facts[k] if isinstance(facts, list) and k < len(facts) and isinstance(facts[k], dict) else {}
    for key in ("subject_guard", "align_facts", "one_draft_ground", "way_chosen", "place_overrides", "fill_behind", "pixel_grid"):
        if fk.get(key):
            w.told[key] = fk[key]
    if fk.get("notes"):
        w.told["notes"] = list(fk["notes"])
    if fk.get("candidates"):
        w.told["candidates"] = list(fk["candidates"])
        w.told["candidates_dir"] = str((step_root / "candidates").resolve())
        if (step_root / "ways.png").is_file():
            w.told["ways_sheet"] = str((step_root / "ways.png").resolve())
    if fk.get("not_looked_at"):
        w.told["not_looked_at"] = list(fk["not_looked_at"])
    w.told["watched"] = bool(fk.get("watched", False))
    if fk.get("places"):
        w.told["places"] = [
            {key: p[key] for key in ("id", "kind", "box", "pixels", "default", "alternative", "version_label", "looked_at") if key in p}
            for p in fk["places"]
        ]
    found = alphas[k] if alphas is not None and k < len(alphas) else None
    share = (new == k).astype(np.float32) if found is None else np.clip(np.asarray(found, np.float32), 0, 1)
    return share, sources.get(k), fk, bool(fk.get("whole_behind") and k in sources)


def _cores(mask, wide):
    """`mask` without what is thinner than `2 * wide + 1` pixels, and without pieces too small to be an opening."""
    import numpy as np
    from scipy import ndimage
    import layer_rounds

    square = np.ones((3, 3), bool)
    kept = ndimage.binary_opening(mask, square, iterations=wide)
    kept = ndimage.binary_dilation(kept, square, iterations=wide) & mask        # its corners come back, hairs do not
    ids, count = ndimage.label(kept, square)
    return kept & (np.bincount(ids.ravel(), minlength=count + 1) >= layer_rounds.SEE_THROUGH_MIN_PX)[ids] if count else kept


def _sorted_openings(w, picture, behind, known, share):
    """(opened in silence, asked): bool. A whole area is open where the cutout says so and the picture shows what is behind, a cast shade
    aside. Where the picture shows something else, or a part of the area has nothing known behind, or the cutout holds the thing solid, the
    caller is asked."""
    import cv2
    import numpy as np
    from scipy import ndimage
    import layer_matte
    import layer_shadow
    import pixel_layers

    shape = share.shape
    band, wide = max(2, round(max(shape) / 600)), max(1, round(max(shape) / 1000))
    thing = w.old.alpha >= 128                              # its faint outer edge is no opening
    cut = thing & (share < .5)
    seen, ground = (np.ascontiguousarray(p[..., :3]) for p in (picture, behind))
    off = cv2.absdiff(seen, ground).max(axis=2)
    if not w.pixel_art:                                     # grain does not count, nor does it at the hard edge of an opening
        off = np.minimum(off, cv2.absdiff(*(cv2.GaussianBlur(p, (0, 0), .8) for p in (seen, ground))).max(axis=2))
    same = known & (off <= layer_matte.GAP[0])
    shade = layer_shadow.shadow_evidence(seen, ground, cut & known)[0] if (cut & known & ~same).any() else np.zeros(shape, bool)
    silent = _cores(cut & (same | shade | ~known), wide)
    ids, _ = ndimage.label(silent, np.ones((3, 3)))
    unknown = np.isin(ids, np.unique(ids[_cores(cut & ~known, wide) & silent]))     # never one half of an opening alone
    silent &= ~unknown
    apart = cut & ~ndimage.binary_dilation(silent, np.ones((3, 3), bool), iterations=band)      # the mixed rim of an opening is no place of its own
    asked = unknown | _cores(apart & ~unknown, wide)
    asked |= ndimage.binary_dilation(asked, np.ones((3, 3), bool), iterations=band + 1) & cut & ~silent     # up to the opening beside it, no hair between
    holes, count = ndimage.label(ndimage.binary_fill_holes(silent) & cut & ~asked & ~silent, np.ones((3, 3)))     # grain in it is no thing,
    clear_off = known & ~shade & (cv2.absdiff(seen, ground).max(axis=2) > layer_matte.GAP[1])                     # what clearly differs is one
    silent |= (holes > 0) & ~np.isin(holes, np.unique(holes[clear_off]))
    held = layer_matte.see_through(seen, ground, thing & known) if (thing & known & ~cut).any() else np.zeros(shape, bool)
    asked |= _cores(held & ~cut & ~ndimage.binary_dilation(silent | asked, np.ones((3, 3), bool), iterations=band), wide)
    for entry in [*(w.goes_too or ()), *(p for p in (w.places or ()) if isinstance(p, dict))]:  # the caller looked there and said so
        spot = _named_region(entry, shape)
        silent |= spot & cut
        asked &= ~spot
    kept = _kept_mask(w.layers, w.name)
    if kept.any():                                          # with its rim, which the number left out
        near = ndimage.binary_dilation(kept, np.ones((3, 3), bool), iterations=band + 1)
        silent, asked = _cores(silent & ~near, wide), _cores(asked & ~near, wide)
    if w.pixel_art and (style := pixel_layers.measured(seen, w.pixel_art)):                     # a cell has one owner
        grid = pixel_layers.Cells(style, shape)
        silent, asked = grid.most(silent) & thing & ~kept, grid.most(asked) & thing & ~kept
        asked &= ~silent
    return silent, asked


def _named_region(entry, shape):
    import layer_gaps

    if isinstance(entry, dict):
        entry = next((entry[key] for key in ("mask", "box") if entry.get(key) is not None), [0, 0, 0, 0])
    return layer_gaps._load_region_mask(entry, shape)


def _ask_openings(layers, name, mask, share):
    """Number the pieces of `mask` on `name` beside the places that already wait. Returns their names."""
    import layer_matte
    import layer_rounds

    part = row(layers.tree, name)
    waiting = _may_open(layers.tree, name)
    for p in waiting:
        (x0, y0, x1, y1), lm = _place_local(p, mask.shape, name)
        mask[y0:y1, x0:x1] &= ~lm
    start = max([int(part.get("next_place_id") or 1), *(int(p["id"][1:]) + 1 for p in waiting if str(p["id"])[1:].isdigit())])
    new = layer_matte.gap_places(mask, start=start, coverage=share)
    if new:
        part["next_place_id"] = start + len(new)
        part["open"] = [*(o for o in part.get("open") or () if o.get("check") != "may_open"), layer_rounds.may_open([*waiting, *new], has_cutout=True)]
        _settle_places(layers.tree, name, set())            # the sheet gets the number of the new list
    return [p["id"] for p in new]


def _open_places(w, named, painted):
    """Open the places of `named` and nothing else: what a model painted under a cover on the picture without that cover, the rest as it is seen."""
    import numpy as np

    all_ordered = w.layers.ordered()
    names = [la.name for la in all_ordered if la.visible and la.blend == "normal" and not w.layers.rest_patch_carrier(la)]
    inside = {} if painted is None else {p["id"]: (p, box, lm) for p, box, lm in named["drop"] if (lm & painted[box[1]:box[3], box[0]:box[2]]).any()}
    changed, whole, pixels = [], set(), 0
    if inside:
        sub = _uncovered(w)
        order = sub.layers.ordered()
        got = _apply_numbered_gaps(sub, {"drop": list(inside.values()), "keep": []}, order, [la.name for la in order if la.visible and la.blend == "normal"])
        if w.name in got[2]:
            w.layers, changed, pixels = _lay_painted(w, got[1], painted)
            w.old = w.layers.get(w.name)
            w.told["painted_part"] = {"opened_px": pixels}
            whole = {i for i, (_, (x0, y0, x1, y1), lm) in inside.items() if not (lm & (w.old.alpha[y0:y1, x0:x1] > 0)).any()}
            _settle_places(w.layers.tree, w.name, whole)
    left = {way: [i for i in items if i[0]["id"] not in whole] for way, items in named.items()}
    out = w.layers
    if left["drop"] or left["keep"] or not whole:
        _, out, more = _apply_numbered_gaps(w, left, w.layers.ordered(), names)
        changed = [*changed, *(n for n in more if n not in changed)]
    if whole:
        told = w.told.setdefault("answered", {})
        told["opened"], told["pixels"] = [*sorted(whole), *told.get("opened", ())], told.get("pixels", 0) + pixels
    return ("set", out, changed)


def _gaps(w):
    """The step only opens. The thing is cut out once, on the accepted picture without what stands in front of it. A whole opening in which that
    picture shows what lies behind is opened, an area that is in doubt becomes a numbered place, and everything else stays to the byte."""
    import numpy as np
    from scipy import ndimage
    import pixel_layers

    has_rerun_opt = any((
        w.way is not None, w.compare, w.from_candidates is not None,
        w.neighbours is not None, w.goes_too is not None, w.places is not None,
        w.peeled is not None, w.behind is not None, w.say_given is not None,
        w.pixel_art is False or pixel_layers.said(w.pixel_art),      # the measure alone is no word of the caller
    ))
    painted = _painted_under(w.layers, w.name)
    done = any(r.get("step") == "layerwork" and r.get("do") == "gaps" and r.get("layer") == w.name for r in (w.layers.provenance or ()))
    if done and not has_rerun_opt and (painted is None or _painted_opened(w.layers, w.name)):
        w.told["skipped"] = "already_opened"
        w.told["notes"] = ["openings already done for this layer; pass say/way/from_candidates/places to re-run"]
        return ("set", w.layers.copy(), [])
    named = _answered(w)
    names = [la.name for la in w.layers.ordered() if la.visible and la.blend == "normal" and not w.layers.rest_patch_carrier(la)]
    if w.name not in names:
        raise Refused(f"Openings need a visible normal layer. {w.name} cannot be opened in this stack.")
    if named is not None:
        rims = {p["id"]: way for way, items in named.items() for p, *_ in items if p.get("cells")}
        got = _open_places(w, {way: [i for i in items if not i[0].get("cells")] for way, items in named.items()}, painted)
        if not rims:
            return got
        # Border cells and pale parts of pixel art: whole cells, which go to the layer behind or stay.
        pixel_layers.answer(got[1].tree, w.name, rims)
        _settle_places(got[1].tree, w.name, set(rims))
        given = _give_cells(w, got[1], {i for i, a in rims.items() if a == "drop"})
        for way, key in (("drop", "opened"), ("keep", "kept")):
            w.told["answered"][key] = [*w.told["answered"].get(key, ()), *(i for i, a in rims.items() if a == way)]
        return ("set", got[1], list(dict.fromkeys([w.name, *got[2], *given])))

    cov_above = cover(w.layers, w.name)
    clear = w if w.peeled is not None or not cov_above.any() else _uncovered(w)
    behind, known = _seen_behind(clear)
    share, colour, facts, whole_behind = _cut_out(clear, [n for n in names if n in clear.layers.names()], behind, known)
    w.told.update(clear.told)
    picture = clear.picture
    if whole_behind:                                        # the peeled picture speaks for what is hidden, the accepted one for what is seen
        shown = _uncovered(w).picture if cov_above.any() else w.picture
        picture = np.where((cov_above < 1)[..., None], shown[..., :3], colour)
    silent, asked = _sorted_openings(w, picture, behind, known, share)
    if w.peeled is None and painted is not None:
        w.told["painted_part"] = {"pixels": int(painted.sum()), "opened_px": 0}
    # What an opaque cover hides and no model painted has no picture to compare or to open.
    open_ = silent & ((cov_above < 1) | (False if painted is None else painted))
    before, out, changed = w.old.alpha.copy(), w.layers.copy(), []
    ids, _ = ndimage.label(open_, np.ones((3, 3)))
    items = []
    for i, (ys, xs) in enumerate(ndimage.find_objects(ids), 1):
        items.append(({"id": f"the opening at [{xs.start}, {ys.start}, {xs.stop}, {ys.stop}]"}, (xs.start, ys.start, xs.stop, ys.stop), ids[ys, xs] == i))
    if items:
        w.behind = behind if w.behind is None else w.behind
        pixels = (w.told.get("painted_part") or {}).get("pixels")
        _, out, changed = _open_places(w, {"drop": items, "keep": []}, painted)
        if pixels is not None:
            w.told["painted_part"] = {"pixels": pixels, "opened_px": (w.told.get("painted_part") or {}).get("opened_px", 0)}
        w.told.pop("answered", None)
        w.told["opened"] = {"places": len(items), "pixels": int(((before > 0) & (out.get(w.name).alpha == 0)).sum())}
        gone = [p["id"] for p in _may_open(out.tree, w.name) if not p.get("cells") and not _place_left(out, w.name, p)]
        if gone:
            _settle_places(out.tree, w.name, set(gone))
    if whole_behind:
        out, more = _lay_peeled(w, out, colour, share, behind, known, cov_above)
        changed = [*changed, *(n for n in more if n not in changed)]
    if (asked := asked & (out.get(w.name).alpha > 0) & (cov_above < 1 if painted is None else (cov_above < 1) | painted)).any():
        if ids := _ask_openings(out, w.name, asked, share):
            w.told["asked_openings"] = ids
            changed = changed if w.name in changed else [w.name, *changed]
    if not changed and not w.told.get("notes"):
        w.told["notes"] = [f"No opening was found in {w.name}. The set is unchanged."]
    return ("set", out, sorted(changed, key=lambda n: n != w.name))


def _give_cells(w, out, ids):
    """Give the answered cells of pixel art to the layer behind as the settling of the whole layer would, and change no other cell. Returns the changed layers."""
    import numpy as np
    import layer_cleanup
    import pixel_layers

    style = pixel_layers.measured(w.picture[..., :3], w.pixel_art) if ids else None
    if style is None:
        return []
    rows = [p for p in row(out.tree, w.name).get("rims_asked") or () if p["id"] in ids]
    at = np.zeros((out.height, out.width), bool)
    for p in rows:
        (x0, y0, x1, y1), lm = _place_local(p, at.shape, w.name)
        at[y0:y1, x0:x1] |= lm
    grid = pixel_layers.Cells(style, at.shape)
    at = grid.spread(grid.any(at))
    was, whole = _up_to(out, w.name), out.copy()
    pixel_layers.settle(whole, w.picture, {w.name}, pixel_art=w.pixel_art)
    changed = []
    for la in list(out.layers):
        if out.rest_patch_carrier(la):
            continue
        new = whole.get(la.name)
        if new.made is not None and la.made is None and new.made[at].any():
            la.made = np.zeros(at.shape, new.made.dtype)
        differs = (la.rgba[at] != new.rgba[at]).any() or la.made is not None and new.made is not None and (la.made[at] != new.made[at]).any()
        if not differs:
            continue
        layer_cleanup.writable(la).rgba[at] = new.rgba[at]
        if la.made is not None:
            la.made = la.made.astype(np.result_type(la.made, new.made if new.made is not None else la.made))
            la.made[at], la.ways = 0 if new.made is None else new.made[at], list(new.ways)
            la.completed = la.made > 0
        changed.append(la.name)
    if changed:
        _clear_rest_patches(out, w.name, at)
        if (rest := _missing_at_rest(out, w.name, at, was)) is not None:
            layer_cleanup.rest_patch(out, out.get(w.name), *rest, plain=True)
    for p in rows:
        p["answer"] = "dropped"
    w.told["given_cells"] = int(grid.any(at).sum())
    return changed


def _place_left(layers, name, place):
    """Whether the thing still has paint at a numbered place."""
    (x0, y0, x1, y1), lm = _place_local(place, (layers.height, layers.width), name)
    return bool((lm & (layers.get(name).alpha[y0:y1, x0:x1] > 0)).any())


def _lay_peeled(w, out, colour, share, behind, known, cov_above):
    """The part of the thing that the caller's `peeled` picture shows under a cover, laid under that cover. What is seen stays as it is."""
    import numpy as np

    owner = np.where(share >= .5, 1, 0)
    u_rgb, u_a = w.module.unmix_rim(colour, share >= .5, share, behind_rgb=behind if known.any() else None, owner=owner, my_idx=1)[:2]
    a_u8 = np.clip(np.rint(u_a * 255.0), 0, 255).astype(np.uint8)
    tgt = out.get(w.name)
    orig_alpha = w.old.alpha
    laid = False

    def note(at, way):
        ids = tgt.made.astype(np.int32) if tgt.made is not None else np.zeros(a_u8.shape, np.int32)
        if len(tgt.ways) < 255:
            ids[at] = len(tgt.ways) + 1
            tgt.ways = [*tgt.ways, {"way": way, "seed": w.seed}]
            tgt.made = ids.astype(np.uint8)
            tgt.completed = tgt.made > 0

    rim = (cov_above > 0) & (cov_above < 1) & (orig_alpha == 0) & (a_u8 > 0)       # under a soft front edge: toward its colour, within REST
    if rim.any():
        order = {la.name: i for i, la in enumerate(w.layers.ordered())}
        now, low = (flat(w.layers, lambda q: order[q.name] <= order[w.name] - less)[rim].astype(float) for less in (0, 1))
        for part in (now, low):
            part[:, :3] *= part[:, 3:] / 255.0
        af = a_u8[rim, None] / 255.0
        new_pre = np.hstack([u_rgb[rim] * af, af * 255.0]) + low * (1.0 - af)
        off = (1.0 - cov_above[rim])[:, None] * np.abs(new_pre - now).max(axis=1, keepdims=True)
        mixed = now + (new_pre - now) * np.minimum(1.0, REST / np.maximum(off, 1e-9))
        af_out = np.maximum(af, np.divide(mixed[:, 3:] - low[:, 3:], 255.0 - low[:, 3:], out=np.zeros_like(af), where=low[:, 3:] < 255.0))
        col = np.clip(np.rint((mixed[:, :3] - low[:, :3] * (1.0 - af_out)) / np.maximum(af_out, 1e-6)), 0, 255)
        got = np.hstack([col * af_out, af_out * 255.0]) + low * (1.0 - af_out)
        fine = ((1.0 - cov_above[rim])[:, None] * np.abs(got - now)).max(axis=1) <= 1.0
        if fine.any():
            at = tuple(i[fine] for i in np.nonzero(rim))
            tgt.rgba[at] = np.hstack([col, np.rint(af_out * 255.0)])[fine].astype(np.uint8)
            hid = cov_above[at] >= 0.5
            if hid.any():
                note(tuple(i[hid] for i in at), "gaps_peeled_edge")
            laid = True
    under = (cov_above >= 1.0) & (orig_alpha == 0) & (a_u8 > 0)
    if under.any():
        tgt.rgba[under, :3], tgt.rgba[under, 3] = u_rgb[under], a_u8[under]
        note(under, "gaps_peeled")
        laid = True
    return out, [w.name] if laid else []


def _shadow(w):
    """The kind `layershadow` on this set, held to the shadow of this one thing."""
    import numpy as np
    from pathlib import Path
    import layer_discover
    import layerset
    import registry
    from PIL import Image

    dest = Path(w.dest) / "shadow"
    dest.mkdir(parents=True, exist_ok=True)
    w.layers.save(dest / "in")
    Image.fromarray(w.picture).save(dest / "in/picture.png")
    vis = w.layers.visible_masks()
    seen = [{"name": la.name, "role": "scene" if la.role == "background" else "element", "mask": vis[la.name]} for la in w.layers.ordered()
            if la.name == w.name]
    layer_discover.save_elements(seen, dest / "in", size=(w.layers.width, w.layers.height))
    step = {"kind": "layershadow", "input": "picture.png", "layerset": "layerset.json", "elements": "elements.json", "seed": w.seed, "engine": w.finder or ("sam3" if w.render else "cpu"), "ground": "rebuild"}
    if w.mask is not None:
        Image.fromarray(np.uint8(w.mask > 0.5) * 255).save(dest / "in/proposal.png")
        step.update(proposal="proposal.png", engine="support")
    registry.run_module("layershadow").run(step, dest / "out", lambda p: dest / "in" / p, w.render)
    out = layerset.load(dest / "out/layerset.json")
    known = set(w.layers.names())
    fresh = [la.name for la in out.layers if la.name not in known]
    if not fresh:
        raise Refused(f"No shadow of {w.name} was found{'. Give the place of the shadow as `mask`.' if w.mask is None else ' in the place `mask` gives.'}")
    under = np.max([out.get(n).alpha for n in fresh], axis=0) > 0
    changed = [la.name for la in w.layers.layers if (d := (la.rgba != out.get(la.name).rgba).any(-1)).any() and not (d & ~under).any()]
    out.provenance = list(w.layers.provenance)
    if out.tree is not None:
        noted = {p["name"] for p in out.tree["parts"]}
        out.tree["parts"] += [{"name": n, "role": "shadow", "of": w.name, "box": out.get(n).bbox(), **({"on": changed[0]} if changed else {})} for n in fresh if n not in noted]
    return ("set", out, changed)


CALLS = {"apart": _apart, "eyewear": _eyewear, "creature": _figure, "clear": _clear, "give": _give, "whole": _whole, "hidden": _hidden, "under": _under,
         "gaps": _gaps, "shadow": _shadow, "give_to": _give_to_work}


def _noted(layers):
    """The set with a row for each layer. Sets from the coarse finder can come without a tree."""
    import layer_tree

    if layers is None or layers.tree is not None:
        return layers
    out = layers.copy()
    out.tree = {"schema": layer_tree.SCHEMA, "width": out.width, "height": out.height, "parts": [
        {"name": la.name, "role": la.role if la.role in layer_tree.ROLES else {"figure": "character", "background": "scene"}.get(la.role, "object")}
        for la in out.layers]}
    return out


@layer_signs.entry
def run(layers, picture, do, name, *, along=(), say=None, into=None, seed=17, before=None, piece=None, mask=None, depth=None, finder=None,
        covers=None, leave_covers=None, behind=None, behind_say=None, belongs=None, neighbours=None, include=None, exclude=None, openings=None, give_to=None,
        pick=None, emptied=None, redraw=None, behind_rgb=None,
        parent=None, parent_along=(), cover=None, about=None, range_deg=None, joint_kind=None, cover_say=None, behind_parts=None, opening_say=None, shadow=None, cutout_second_look=True,
        way=None, compare=False, from_candidates=None, goes_too=None, stands_on=None, show_target="both", matte="vitmatte_base", places=None, peeled=None, pixel_art=None, seam="auto",
        drafts=None, stop_at=None, regions=None, found=None, runner=None, render=None, dest=".", source_path=None, eyewear=None, eyewear_mode=None, lens_mask=None):
    """One piece of work on `name`. `picture` is (H, W, 3 or 4) uint8. Returns (new set, report); `Refused` says why not."""
    import importlib
    import numpy as np
    import pixel_layers

    if says := missing(do):
        raise Refused(says)
    if do == "back" and before is None:
        raise Refused("`back` needs `before`, the set as it was.")
    if picture.shape[2] == 3:
        picture = np.dstack([picture, np.full(picture.shape[:2], 255, np.uint8)])
    pixel_art = pixel_layers.handed(picture[..., :3], pixel_art)    # the source is measured here, and the measure goes along
    layers, before = _noted(layers), _noted(before)
    if before is not None:
        base = put_back(layers, before, name)
        if do == "back":
            rest = check(base, base, (), (), picture)
            return base, {"do": do, "layer": name, "new": [], "changed": [name], "rest": rest, "painted_px": 0}
        layers = base
    whole = layers                                          # what everything is held to in the end
    give_to_changed = []
    give_to_report = None
    if give_to and do != "give_to":
        import layer_own

        try:
            layers, give_to_report = layer_own.give_to_layers(layers, picture, give_to)
        except ValueError as exc:
            raise Refused(str(exc)) from exc
        give_to_changed = list(give_to_report.get("changed") or [])
    along_masks = (
        {n: (layers.get(n).alpha >= 128) for n in (name, *along) if n in layers.names()}
        if along else None
    )
    if along:
        layers = join(layers, name, along)
    if parent and parent_along:
        layers = join(layers, parent, parent_along)
    if name not in layers.names():
        parts = [p["name"] for p in (layers.tree or {}).get("parts", ()) if p.get("parent") == name]
        raise Refused(f"{name} is already divided into {', '.join(parts)}. Work on one of these, join them again with `along`, or give the earlier set as `before`." if parts else
                      f"There is no layer {name!r}. There are {', '.join(layers.names())}.")

    def deep():
        from pathlib import Path
        import layer_depth
        from PIL import Image

        if depth is not None:
            return depth
        if layers.depth is not None:
            return layers.depth_float()
        Path(dest).mkdir(parents=True, exist_ok=True)
        Image.fromarray(picture[..., :3]).save(Path(dest) / "for_depth.png")
        return layer_depth.estimate([Path(dest) / "for_depth.png"], device="cpu")[0]

    try:
        module = importlib.import_module(PLACES[do][0])
    except ImportError as exc:
        raise Refused(f"`{do}` cannot load its installed module: {exc}") from exc

    part_row = row(layers.tree, name) or {}
    effective_say = say if say is not None else (part_row.get("say") or part_row.get("word"))
    from layer_rounds import _named_cover
    try:
        layer_signs.hold(layers, [name] if do == "under" and _named_cover({"name": name}, {name: part_row}, ()) else (),
                         look=do in ("whole", "hidden", "under"))
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    w = SimpleNamespace(layers=layers, picture=picture, name=name, old=layers.get(name), along=tuple(along or ()), along_masks=along_masks, say=effective_say, say_given=say, into=into, seed=int(seed), piece=piece, mask=mask,
                        parent=parent, cover=cover, about=about, range_deg=range_deg, joint_kind=joint_kind, cover_say=cover_say,
                        behind_parts=behind_parts, opening_say=opening_say, shadow=shadow, cutout_second_look=bool(cutout_second_look),
                        depth=deep, depth_map=depth if depth is not None else layers.depth_float(), finder=finder,
                        covers=covers, leave_covers=leave_covers, behind=behind, behind_say=behind_say, belongs=belongs, neighbours=neighbours,
                        include=include, exclude=exclude, openings=openings, give_to=give_to,
                        pick=pick, emptied=emptied, redraw=redraw, behind_rgb=behind_rgb,
                        way=way, compare=bool(compare), from_candidates=from_candidates, goes_too=goes_too,
                        stands_on=stands_on, show_target=show_target, matte=matte, places=places,
                        peeled=peeled, pixel_art=pixel_art, seam=seam,
                        told={}, drafts=drafts, stop_at=stop_at, regions=regions, found=found, runner=runner, render=render, dest=dest,
                        source_path=source_path, recipe=(layers.source or {}).get("recipe"), module=module, eyewear=eyewear,
                        eyewear_mode=eyewear_mode, lens_mask=lens_mask, asked=None)
    try:
        got = CALLS[do](w)
    except Refused:
        raise
    except (ValueError, RuntimeError) as exc:               # the module's own words
        raise Refused(f"`{do}` on {name}: {exc}") from exc
    report = {"do": do, "layer": name, "say": effective_say, "seed": int(seed), **({"along": list(along)} if along else {}),
              **({"give_to": give_to_report} if give_to_report is not None else {}), **w.told,
              **({"lost_motion": layers.source["lost_motion"]} if layers.source.get("lost_motion") else {})}
    stage = report.get(do) if do in ("whole", "hidden") else (report.get("under") or {}).get("behind")
    if (stage or {}).get("status") in STOPPED:
        report.pop("give_to", None)
        report.pop("lost_motion", None)
        return whole, {**report, "new": [], "changed": [], "rest": check(whole, whole, (), (), picture), "painted_px": 0}
    import layer_cleanup

    if got[0] == "swap":
        out, new, report["mended_px"] = swap(layers, name, *got[1:])
        changed = [name]
    elif got[0] == "lay":
        out, laid, report["eased_px"] = lay(layers, name, *got[1:])
        if not laid:
            raise Refused(f"Nothing covers {name} where the generated layer has paint, so nothing was laid.")
        layer_cleanup.underlap_paint(out, names={name})
        new, changed = sorted(out.names() - layers.names()), [name, *rest_moved(layers, out, [name])]
    else:
        out = got[1]
        if do == "hidden":
            layer_cleanup.underlap_paint(out, names={name})
        changed = [*got[2], *rest_moved(layers, out, got[2])]
        new = [n for n in out.names() if n not in layers.names()]
        if out.tree is not None:                            # a module may note things anew; about the others the old notes stand
            old = {p["name"]: p for p in (layers.tree or {}).get("parts", ()) if p["name"] not in changed}
            out.tree["parts"] = [old.pop(p["name"], p) for p in out.tree["parts"]] + list(old.values())
    changed = [*changed, *(n for n in (*along, *parent_along, *give_to_changed) if n not in changed and n not in new)]
    if asked := w.asked is not None and pixel_layers.ask(out, name, w.asked & (out.get(name).alpha > 0), what="light"):
        report["asked_parts"] = asked
    # Openings and answers are whole cells already. They change nothing else, neither on the thing nor on what lies behind.
    if cells := pixel_layers.settle(out, picture, set() if do == "gaps" else {*changed, *new}, pixel_art=pixel_art):
        changed = list(dict.fromkeys([*changed, *(n for n in cells["changed"] if n in out.names() and n not in new)]))
        new = sorted({*new, *(out.names() - layers.names())} & set(out.names()))
        report["pixel_cells"] = {k: v for k, v in cells.items() if k != "changed"}
    if shown := shown_is_seen(layers, out):
        report["shown_paint"] = shown
        changed += [n for n in shown if n not in changed and n not in new]
    changed = [n for n in changed if n not in new]
    report["rest"] = check(whole, out, changed, new, picture, layers.tree)
    try:
        layer_signs.guard().compare(out)
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    changed = [n for n in changed if n in out.names() or n == name]     # a rest layer that is needed no more is gone
    if ids := [i for n in dict.fromkeys((name, *((report.get("pixel_cells") or {}).get("asked") or ()))) for i in _say_painted(out, n)]:
        report["painted_places"] = ids
    if (report.get("answered") is not None or report.get("asked_parts") or report.get("asked_openings") or report.get("painted_places") or (report.get("pixel_cells") or {}).get("asked")) and dest is not None and str(dest) != ".":
        from pathlib import Path as _Path
        import layer_steps

        sheets = layer_steps.openings_sheets(picture, out, _Path(dest), only={name, *((report.get("pixel_cells") or {}).get("asked") or ())})
        if (sheet_rel := sheets.get(name)) and report.get("answered") is not None:
            report["answered"]["openings_sheet"] = sheet_rel
            report["answered"]["sheet_id"] = layer_steps.places_sheet_id(out.tree, name)
    paint = lambda s, ns: sum(int((la.made > 0).sum()) for la in s.layers if la.name in ns and la.made is not None)  # noqa: E731
    report.update(new=new, changed=changed, painted_px=max(0, paint(out, {*changed, *new}) - paint(layers, changed)))
    out.provenance = [*layers.provenance, {"step": "layerwork", "do": do, "layer": name, "new": new, "changed": changed, "seed": int(seed),
                                           **({"painted_part": True} if do == "gaps" and (peeled is not None or "pixels" in (report.get("painted_part") or {})) else {}),
                                           **({"say": say} if say else {}), **({"along": list(along)} if along else {})}]
    return out, report


# -- what the caller gets to see -----------------------------------------------------------------------
def words(before, after, report):
    """The result in a few sentences, for a caller that sees no picture."""
    import removal_drafts

    say, name = [], report["layer"]
    how = ' as {"behind": ID}' if report["do"] == "under" else ""
    stage = (report.get("under") or {}).get("behind") if report["do"] == "under" else report.get(report["do"])
    if isinstance(stage, dict) and stage.get("status") in STOPPED:
        if stage["status"] == "choose":
            say.append(f"No draft for {name} was drawn. What was asked is kept in {stage.get('peel_state')}, which `emptied` takes." if stage.get("failed_drafts") and not stage.get("candidates") else
                       f"The drafts for {name} are on {stage.get('candidates_sheet') or 'the sheet in its folder'}. Look at them, then "
                       + (f"run the same work with `emptied={stage['peel_state']}` and `pick`{how}; that draws nothing again." if stage.get("peel_state")
                          else "draw them again with `stop_at=drafts`: these were not kept."))
        else:
            say.append(f"Stopped after the {stage['status']} of {name}, saved in {stage[stage['status']]}.")
        say.extend(f"Note: {note}" for note in stage.get("notes") or ())
        say.extend(removal_drafts.failed_notes(stage.get("failed_drafts")))
        return " ".join([*say, "The set is unchanged."])
    size = lambda s, n: int((s.get(n).alpha > 127).sum()) if n in s.names() else 0  # noqa: E731
    of = sum(size(before, n) for n in {name, *report.get("along", ())}) or 1
    if report["do"] == "back":
        say.append(f"{name} is back as it was.")
    elif report["new"]:
        def one(n):
            p, box = row(after.tree, n) or {}, after.get(n).bbox()
            moves = f", {p['motion']['kind']} {p['motion'].get('range')}" if p.get("motion") else ""
            return f"{n} ({size(after, n) / of:.0%} of its size, box {box}{moves})"
        say.append(f"{name} now is {len(report['new'])} layers, from back to front: " + ", ".join(one(n) for n in report["new"]) + "."
                   if name not in after.names() or name in report["new"] else f"New beside {name}: " + ", ".join(one(n) for n in report["new"]) + ".")
    elif len(report["changed"]) > 1:
        say.append(f"{name} went from {of} to {size(after, name)} pixels; {', '.join(n for n in report['changed'] if n != name)} changed with it.")
    if (eyewear := report.get("eyewear")) and eyewear.get("note"):
        say.append(eyewear["note"])
    if report["painted_px"]:
        say.append(f"{report['painted_px']} hidden pixels carry new paint" + (f", {report['eased_px']} of them held back under a soft edge" if report.get("eased_px") else "") + ".")
    elif not report["new"] and report["do"] in ("hidden", "whole"):
        say.append(f"{name} was painted again in the same places.")
    if under := report.get("under"):
        if under.get("paint", {}).get("not_painted"):
            say.append(f"The joint has no cover paint. {under['paint']['reason']}.")
        behind = under.get("behind") or {}
        for name_, rows in (under.get("failed_drafts") or {}).items():
            told = "; ".join(f"{r['id']} with {r['edit_model']}, seed {r['seed']}: {r['error']}" for r in rows)
            say.append(f"Not drawn for {name_}: {told}. " + ("Run the same work with `emptied` and `redraw=failed` to draw them again."
                                                            if name_ == "behind" else "Run the same work with only that ask in `drafts` to draw it again."))
        if behind.get("status") == "not painted":
            say.append(behind["reason"])
        if behind.get("candidates_sheet") and behind.get("not_looked_at"):
            why = f", because {behind['taken_because']}" if behind.get("taken_because") else ""
            say.append(f"Took the draft {behind.get('chosen_id')} by itself{why}. All drafts are on {behind['candidates_sheet']}. To take another one "
                       f"without a card, run the same work with `emptied={behind.get('peel_state')}` and `pick`{how}.")
        say.extend(f"Note: {note}." for note in behind.get("notes") or ())
        if note := (behind.get("removal") or {}).get("warning"):
            say.append(note)
        if need := (under.get("part_behind") or {}).get("needs_part_behind"):
            say.append(f"Check the paint behind {name} on {', '.join(need)}. Try a draft that removes the entire moving part.")
    if (hidden := report.get("hidden")) and hidden.get("candidates_sheet"):
        say.append(f"All drafts are on {hidden['candidates_sheet']}. To take another one without a card, run the same work with "
                   f"`emptied={hidden['peel_state']}` and `pick`.")
        say.extend(f"Note: {note}." for note in hidden.get("notes") or ())
        say.extend(removal_drafts.failed_notes(hidden.get("failed_drafts")))
    if whole := report.get("whole"):
        if cov := whole.get("covers"):
            if cov.get("unnamed"):
                say.append(f"Unnamed cover(s) over {name} found from shared order and taken off by default: {', '.join(cov['unnamed'])}. leave_covers keeps one on.")
            if cov.get("left_on"):
                say.append(f"Left on by caller: {', '.join(cov['left_on'])}.")
            if cov.get("linked"):
                say.append(f"Stays on because it belongs to {name}: {', '.join(cov['linked'])}. Name it in covers to take it off.")
            if cov.get("touching"):
                say.append(f"Stays on though it touches the edge of {name}: {', '.join(cov['touching'])}. Name it in covers if it hides a part.")
            if cov.get("sheet"):
                say.append(f"Covers review sheet: {cov['sheet']}.")
        if whole.get("candidate_id"):
            say.append(f"Used emptied candidate {whole['candidate_id']}.")
        if whole.get("candidates_sheet"):
            say.append(f"All emptied candidates are on {whole['candidates_sheet']}.")
        for note in whole.get("notes") or ():
            say.append(f"Note: {note}.")
    if answered := report.get("answered"):
        if answered.get("opened"):
            say.append(f"Opened {', '.join(answered['opened'])} on {name}, {answered['pixels']} pixels.")
        if answered.get("kept"):
            say.append(f"{', '.join(answered['kept'])} stay{'s' * (len(answered['kept']) == 1)} solid.")
        if answered.get("openings_sheet"):
            sid_tag = f" (sheet {answered['sheet_id']})" if answered.get("sheet_id") else ""
            say.append(f"Remaining places are on {answered['openings_sheet']}{sid_tag}.")
    if report["do"] == "gaps":
        if got := report.get("opened"):
            say.append(f"Opened {got['places']} place{'s' * (got['places'] != 1)} on {name} where the picture shows what lies behind it, {got['pixels']} pixels.")
        if (part := report.get("painted_part")) and part["opened_px"]:
            say.append(f"The part of {name} that a model painted under a cover was opened by the picture without that cover: {part['opened_px']} pixels.")
        if ids := report.get("asked_openings"):
            say.append(f"{ids[0]}{f' to {ids[-1]}' * (len(ids) > 1)} on {name} may be open too: the picture shows something else there than what lies behind, nothing is known behind, "
                       "or the cutout holds the thing solid. They stay shut until you answer.")
        say.extend(f"Note: {note.rstrip('.')}." for note in report.get("notes") or ())
    for owner, spot in report.get("shown_paint", {}).items():
        say.append(f"{spot['pixels']} pixels on {owner} were drawn by the model and show now that {name} no longer hides them. Look at them at {spot['at']}.")
    if report.get("mended_px"):
        say.append(f"{report['mended_px']} pixels of the pieces were set to the picture's own colour.")
    for n in {*report["changed"], *report["new"]}:
        for o in (row(after.tree, n) or {}).get("open") or ():
            if o.get("check") == "opened":                      # told when it was done
                continue
            say.append(f"Still open on {n}: {o.get('say')}" + (f" at {o['at']}." if o.get("at") else "."))
    for n, sheet in (report.get("asked_sheets") or {}).items():
        say.append(f"The numbered places on {n} are shown on {sheet}.")
    for rec in report.get("lost_motion") or ():
        desc = ", ".join(f"{a} ({rec['kinds'][a]})" if rec.get("kinds", {}).get(a) else a for a in rec.get("lost", ()))
        say.append(f"{rec['part']} moved to {rec['target']} and lost outer motion from {desc}.")
    say.append(f"With all layers in place the picture is the same, within {report['rest']['max']} of 255. All other layers are unchanged.")
    return " ".join(say)


def look(before, after, report, picture, dest):
    """One picture: the place, the layer before, each layer now (striped: painted, never seen), and the ends of its movement."""
    from pathlib import Path
    import shutil
    import tempfile
    import numpy as np
    import layer_check
    import layer_move

    name = report["layer"]
    mine = [n for n in dict.fromkeys([*report["new"], *report["changed"]]) if n in after.names()]
    boxes = [b for s, ns in ((before, [name]), (after, report["new"] or [name])) for n in ns if n in s.names() and (b := s.get(n).bbox())]
    x0, y0 = (min(b[i] for b in boxes) for i in (0, 1))
    x1, y1 = (max(b[i] for b in boxes) for i in (2, 3))
    g = max(8, int(.06 * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = max(0, x0 - g), max(0, y0 - g), min(after.width, x1 + g), min(after.height, y1 + g)

    def alone(s, n, stripes=True):
        la = s.get(n)
        px = la.rgba[y0:y1, x0:x1] / 255.0
        ink = px[px[..., 3] > .5][:, :3].mean(0) * 255 if (px[..., 3] > .5).any() else np.zeros(3)
        plate = max(layer_check.PLATES, key=lambda q: np.abs(np.array(q) - ink).sum())
        out = px[..., :3] * px[..., 3:] + np.array(plate) / 255 * (1 - px[..., 3:])
        if stripes and la.made is not None:
            yy, xx = np.mgrid[0:out.shape[0], 0:out.shape[1]]
            bar = ((xx + yy) // max(3, out.shape[1] // 90) % 4 == 0) & (la.made[y0:y1, x0:x1] > 0)
            out[bar] = (.93, .2, .55)
        return layer_check._pic(out)
    first = [("In the picture", layer_check._pic(picture[y0:y1, x0:x1, :3] / 255.0))]
    if name in before.names():
        first.append((f"{name} before", alone(before, name)))
    cells = [(f"[{after.get(n).id}] {n}" if after.get(n).id else n) + (" (striped: painted)" if (m := after.get(n).made) is not None and m.any() else "") for n in mine[:24]]
    cells = [(label, alone(after, n)) for label, n in zip(cells, mine[:24])]
    rows = [(f"{report['do']}: {name}", first)] + [("Now" if not i else "", cells[i:i + 4]) for i in range(0, len(cells), 4)]
    seam_sheet = (report.get("whole") or {}).get("seam_sheet")
    if seam_sheet and Path(seam_sheet).is_file():
        from PIL import Image as _PILImage

        with _PILImage.open(seam_sheet) as sim:
            rows.append(("Seam band before / after (200%)", [("200% zoom on band", sim.convert("RGB").copy())]))
    stack = layer_move.Stack(after)
    ends = lambda lo, hi: (45, 160) if hi - lo >= 300 else [v for v in (lo, hi) if v]  # noqa: E731
    movers = [n for n in stack.movers() if n in {name, *mine} or name in stack.chain(n)][:4]
    for n in movers:
        members = [q for q in stack.names if n in stack.chain(q)]
        if not members:
            continue
        poses = [("At rest", {}, {})] + [(f"{n} at {v:g}", {n: v}, {}) for v in ends(*stack.rows[n]["motion"]["range"])]
        c = layer_move.around(stack, members, poses)
        rows.append((f"{n} moves", [(t, layer_check._pic(layer_check._over(stack.stack(v, c, s), (255, 0, 255)))) for t, v, s in poses]))
    with tempfile.TemporaryDirectory() as tmp:
        page = layer_check._pages(rows, tmp, "look", tall=100000)[0]
        shutil.move(str(page), Path(dest) / "look.png")
    return Path(dest) / "look.png"
