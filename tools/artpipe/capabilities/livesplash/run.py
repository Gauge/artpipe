"""Package a layer stack and its local browser animation (explicit `motions` or motions from `tree.json`)."""

from __future__ import annotations

import json
from pathlib import Path

import layerset
from . import drift

TREE_FRAMES = 72
LIGHT_STEPS = 240
EASED = 15          # degrees up to which a turn may be blended with rest: it then shrinks by less than 1 %
SETTLE = 3.         # seconds in which parts with a start of their own come out of the picture at rest


BEATS = ((1, 1.), (2, .8), (3, .75), (5, .6), (8, .35), (13, .2))      # waves in one loop of a light and their strength: whole numbers close the loop, and their sum looks uneven


def lit(lights):
    """The lights for the page, each with the share it loses or gains at every step of its loop."""
    import zlib
    import numpy as np

    out = []
    for k, lamp in enumerate(lights or ()):
        draw = np.random.default_rng(zlib.crc32(f"{k} {lamp.get('name', '')} {lamp['at']}".encode()))
        u = np.arange(LIGHT_STEPS) / LIGHT_STEPS + float(lamp.get("start", 0))
        wave = sum(size * np.sin(2 * np.pi * (n * u + draw.random())) for n, size in BEATS)
        wave = wave / np.abs(wave).max()
        low, high = lamp["range"]
        out.append({"name": lamp.get("name", f"light_{k + 1}"), "at": lamp["at"], "reach": lamp["reach"], "colour": lamp.get("colour", "#ffffff"), "period": lamp["seconds"],
                    "values": [round(float(v * high if v > 0 else -v * low), 5) for v in wave]})
    return out


def out_of_rest(rows, one_loop=True):
    """How a pose of these `running` rows comes out of the picture at rest. Without a `start` it begins there anyway. A small motion is `eased`,
    blended with rest. A wide turn would shrink on that straight way, so its loop begins where it is at rest and runs `ahead` to its place."""
    def ahead(run):
        own = float(run.get("start", 0))
        return ahead(run["tied"]["run"]) - own if run.get("tied") else own
    shares = {round((ahead(run) + .5) % 1 - .5, 9) for run in rows}
    if shares <= {0}:
        return {}
    wide = any(run["kind"] in ("turn", "swing", "hinge") and max(map(abs, run["range"])) > EASED for run in rows)
    return {"ahead": shares.pop()} if wide and one_loop and len(shares) == 1 else {"eased": True}


def review(layers, motions):
    """Find possible baked-in copies and sizable detached pieces."""
    import numpy as np
    from layer_cleanup import detached_regions

    behind, copies, islands = [], [], []
    for layer in layers:
        if layer.role != "background" and layer.blend == "normal":
            if regions := detached_regions(layer.alpha):
                islands.append({"layer": layer.name, "areas": [r["area_px"] for r in regions]})
        if motions.get(layer.name) in ("wave", "drift", "breathe") and layer.blend == "normal":
            x0, y0, x1, y1 = layer.bbox()
            own = layer.rgba[y0:y1, x0:x1]
            solid = own[..., 3] >= 224
            minimum = max(32, int(solid.sum() * .25))
            for lower in behind:
                under = lower.rgba[y0:y1, x0:x1]
                overlap = solid & (under[..., 3] >= 224)
                if overlap.sum() < minimum:
                    continue
                rgb = own[overlap, :3]
                matching = rgb[(np.abs(rgb.astype(np.int16) - under[overlap, :3]).max(axis=1) <= 10)]
                if len(matching) >= minimum and np.ptp(matching, axis=0).max() >= 24:
                    copies.append({"layer": layer.name, "behind": lower.name, "pixels": len(matching)})
        if layer.blend == "normal" and layer.opacity >= .9:
            behind.append(layer)
    return {"copies": copies, "islands": islands}


def _bend_reach(chain, runs):
    """How many rows of `chain` (part first) lie at or inside its outermost running bend. 0: none bends."""
    return max((i + 1 for i, r in enumerate(chain) if r["name"] in runs and r["motion"]["kind"] == "bend"), default=0)


def _pack_bend_parts(tree, layers, exported, dest):
    """Combine consecutive normal-blend material layers before mesh filtering."""
    from PIL import Image

    sprites, hidden = {}, set()
    indices = {layer.name: i for i, layer in enumerate(layers)}
    clipping = {row["name"] for row in tree.get("parts", ()) if row.get("clip_to")}
    clipping.update(row["clip_to"] for row in tree.get("parts", ()) if row.get("clip_to"))
    for group in tree.get("bend_groups") or ():
        members = sorted(indices[m] for m in group["members"] if m in indices)
        if len(members) < 2 or members != list(range(members[0], members[-1] + 1)):
            continue
        batch = [layers[i] for i in members]
        if any(layer.name in clipping or layer.blend != "normal" or layer.opacity != 1 or
               (layer.extra.get("carry", {}).get("residual") is not None or exported[layer.name].get("seen_of"))
               for layer in batch):
            continue
        boxes = [layer.bbox() for layer in batch]
        x0, y0 = min(b[0] for b in boxes) - 2, min(b[1] for b in boxes) - 2
        x1, y1 = max(b[2] for b in boxes) + 2, max(b[3] for b in boxes) + 2
        picture = Image.new("RGBA", (x1 - x0, y1 - y0))
        for layer, (x, y, right, bottom) in zip(batch, boxes):
            picture.alpha_composite(Image.fromarray(layer.rgba[y:bottom, x:right]), (x - x0, y - y0))
        file = f"parts/bend-{group['driver']}.png"
        picture.save(dest / file)
        last = batch[-1].name
        sprites[last] = {**exported[last], "image": file, "x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}
        hidden.update(layer.name for layer in batch[:-1])
    return sprites, hidden


def _tree_scene(tree, layers, exported, play, dest: Path):
    """The browser's parts and `moves` for a tree. Every number comes from `layer_motion`.

    Each running row keeps its own loop, so a hand, a wheel and a door need no common period. The page multiplies
    the matrices from the outermost carrier inwards. Rows inside a bend are baked into the mesh of the layer.
    Flowing layers scroll a seamless repeating tile inside their own alpha outline. Shadows of moving casters
    project onto a receiving plane with `light` when given, or follow the caster's shift with uncertainty fade.
    """
    import numpy as np
    from PIL import Image
    import layer_motion
    import layer_tree

    rows = layer_tree.row_map(tree)
    grouped = layer_motion.bend_members(tree)
    bend_boxes = layer_motion.bend_boxes(grouped, exported)
    packed, packed_under = _pack_bend_parts(tree, layers, exported, dest) if grouped else ({}, set())
    runs, still = layer_motion.running(tree, [la.name for la in layers], play, faces=exported)
    if not runs:
        raise ValueError("nothing would move: give `seconds` in the tree's motion, or `play`, for example {\"*\": true}. "
                         + ("; ".join(f"{s['name']}: {s['why']}" for s in still) or "The tree has no motion on a visible layer"))
    chains = {}
    for la in layers:
        chain = layer_motion.motion_chain(tree, la.name, rows, grouped) if la.name in rows else []
        chains[la.name] = chain
        inner = [r["name"] for r in chain[:_bend_reach(chain, runs)] if r["name"] in runs and runs[r["name"]]["kind"] != "flow"]
        for name in inner[:-1]:  # baked together, so they share the outermost bend's loop
            if runs[name]["seconds"] != runs[inner[-1]]["seconds"]:
                still.append({"name": name, "why": f"runs at the pace of {inner[-1]}, whose bend carries it"})
                runs[name]["seconds"] = runs[inner[-1]]["seconds"]
    phases = [k / TREE_FRAMES for k in range(TREE_FRAMES)]

    moves = {}
    for name, item in runs.items():
        if item["kind"] == "flow":
            continue
        own = layer_motion.alone(tree, [name])
        values = [{name: layer_motion.loop_value(item, u)} for u in phases]
        moves[name] = {"period": item["seconds"], **out_of_rest([item]),
                       "matrices": [[round(float(v), 9) for v in layer_motion.matrix(own, name, v).ravel()] for v in values]}
        sides = [layer_motion.facing(own, name, v)[0] for v in values]
        if set(sides) != {"f"}:
            moves[name]["facing"] = sides

    # Shadows whose caster moves: project on plane+light when given, otherwise shift + fade (clipped to receiver).
    non_flow_runs = {n: r for n, r in runs.items() if r["kind"] != "flow"}
    layer_by_name = {la.name: la for la in layers}
    fits = layer_motion.shadow_fits(tree, layers, non_flow_runs.keys())
    shadow_moves = {}
    shadow_clips = {}
    shadows_report = []
    for la in layers:
        trow = rows.get(la.name)
        if not trow or trow.get("role") not in ("shadow", "reflection") or not trow.get("of"):
            continue
        drivers = layer_motion.caster_drivers(tree, la.name, non_flow_runs.keys())
        if not drivers:
            continue
        if len(drivers) == 1:
            sh_period = non_flow_runs[drivers[0]]["seconds"]
            frame_vals = [{drivers[0]: layer_motion.loop_value(non_flow_runs[drivers[0]], u)} for u in phases]
        else:
            sh_period = max(abs(non_flow_runs[d]["seconds"]) for d in drivers)
            frame_vals = [
                {d: layer_motion.loop_value(non_flow_runs[d], (u * sh_period) / non_flow_runs[d]["seconds"]) for d in drivers}
                for u in phases
            ]
        bx = la.bbox()
        ref_cx, ref_cy = ((bx[0] + bx[2]) * 0.5, (bx[1] + bx[3]) * 0.5) if bx else (0.0, 0.0)
        mats, opacs, modes, ons, whys = [], [], [], [], []
        max_shift = 0.0
        for vals in frame_vals:
            sh = layer_motion.shadow_motion(tree, la.name, vals, box=bx, fit=fits.get(la.name))
            M = sh["matrix"]
            mats.append([round(float(v), 9) for v in M.ravel()])
            opacs.append(round(float(sh["opacity"]), 4))
            if sh["mode"] != "rest":
                modes.append(sh["mode"])
            if sh.get("on"):
                ons.append(sh["on"])
            if sh.get("why"):
                whys.append(sh["why"])
            w_p = float(M[2, 0] * ref_cx + M[2, 1] * ref_cy + M[2, 2])
            if abs(w_p) > 1e-6:
                mx = float(M[0, 0] * ref_cx + M[0, 1] * ref_cy + M[0, 2]) / w_p
                my = float(M[1, 0] * ref_cx + M[1, 1] * ref_cy + M[1, 2]) / w_p
                max_shift = max(max_shift, float(np.hypot(mx - ref_cx, my - ref_cy)))
        dom_mode = modes[0] if modes else "left"
        min_op = min(opacs) if opacs else 1.0
        moved_any = (dom_mode != "left" or trow.get("moved_only")) and (max_shift > 1e-3 or min_op < 0.999)
        if moved_any:
            key = f"__shadow__{la.name}"
            seen = [i for i, o in enumerate(opacs) if o > 0.0]
            for i, o in enumerate(opacs):  # gone here, so it keeps the nearest seen place and the page glides on
                if o <= 0.0 and seen:
                    mats[i] = mats[min(seen, key=lambda k: min(abs(k - i), len(opacs) - abs(k - i)))]
            move_rec = {"period": sh_period, "matrices": mats, **out_of_rest([non_flow_runs[d] for d in drivers], len(drivers) == 1)}
            if min_op < 0.999:
                move_rec["opacities"] = opacs
            moves[key] = move_rec
            shadow_moves[la.name] = key
            # Clip moved shadow strictly to its receiving surface(s) (`on`, `over` or static `parent`) so it never floats off-surface.
            recv_names = []
            if trow.get("on") in layer_by_name:
                recv_names = [trow["on"]]
            elif trow.get("over"):
                recv_names = [r for r in trow["over"] if r in layer_by_name]
            elif trow.get("parent") in layer_by_name and trow["parent"] not in non_flow_runs:
                recv_names = [trow["parent"]]
            if len(recv_names) == 1 and recv_names[0] in exported:
                rp = exported[recv_names[0]]
                shadow_clips[la.name] = {"image": rp["image"], "x": rp["x"], "y": rp["y"], "width": rp["width"], "height": rp["height"]}
            elif len(recv_names) > 1:
                union_a = np.maximum.reduce([layer_by_name[rn].alpha for rn in recv_names])
                ys_c = np.flatnonzero(union_a.any(axis=1))
                if len(ys_c):
                    xs_c = np.flatnonzero(union_a[ys_c[0]:ys_c[-1] + 1].any(axis=0))
                    cx0, cy0, cx1, cy1 = int(xs_c[0]), int(ys_c[0]), int(xs_c[-1]) + 1, int(ys_c[-1]) + 1
                    clip_rgba = np.zeros((cy1 - cy0, cx1 - cx0, 4), dtype=np.uint8)
                    clip_rgba[..., 3] = union_a[cy0:cy1, cx0:cx1]
                    crel = f"parts/shclip-{la.name}.png"
                    Image.fromarray(clip_rgba, "RGBA").save(dest / crel, compress_level=6)
                    shadow_clips[la.name] = {"image": crel, "x": cx0, "y": cy0, "width": cx1 - cx0, "height": cy1 - cy0}
        else:
            dom_mode = "left"
        entry = {"layer": la.name, "of": trow["of"], "mode": dom_mode,
                 "min_opacity": round(min_op, 4), "max_shift_px": round(max_shift, 2)}
        if ons:
            entry["on"] = ons[0]
        if fit := fits.get(la.name):
            entry.update({k: fit[k] for k in ("match", "status", "error") if k in fit})
        if whys:
            entry["why"] = whys[0]
        elif dom_mode == "left":
            entry["why"] = "caster moved without measurable shadow displacement"
        shadows_report.append(entry)

    flow_report = []
    browser = []
    for la in layers:
        if la.name in packed_under or (not la.visible and exported[la.name].get("moved_only") and la.name not in shadow_moves):
            continue
        p, chain = dict(packed.get(la.name, exported[la.name])), chains[la.name]
        reach = _bend_reach(chain, runs)
        p["motion"] = None
        p["chain"] = [r["name"] for r in reversed(chain[reach:]) if r["name"] in moves]
        if carrier := p.get("seen_of"):
            p["chain"] = []
            drivers = [r["name"] for r in layer_motion.motion_chain(tree, carrier, rows, grouped)
                       if r["name"] in non_flow_runs]
            for name in drivers:
                key = f"__rest_patch__{name}"
                if key not in moves:
                    item = non_flow_runs[name]
                    moves[key] = {"period": item["seconds"], "restOnly": True, **out_of_rest([item]),
                                  "matrices": [np.eye(3).ravel().tolist()] * len(phases),
                                  "opacities": [float(not layer_motion.loop_value(item, u)) for u in phases]}
                p["chain"].append(key)
            if drivers:
                p["motion"] = "matrix"
        elif la.name in shadow_moves:
            p["motion"] = "matrix"
            p["chain"] = [shadow_moves[la.name]]
            if la.name in shadow_clips:
                p["clip"] = shadow_clips[la.name]
        elif la.name in runs and runs[la.name]["kind"] == "flow":
            fi = layer_motion.prepare_flow(la.rgba, rows[la.name])
            fx0, fy0, fx1, fy1 = fi["bbox"]
            still_rgb = np.zeros((p["height"], p["width"], 3), dtype=np.uint8)
            still_rgb[fy0 - p["y"]:fy1 - p["y"], fx0 - p["x"]:fx1 - p["x"]] = fi["base"]
            detail = fi["detail"]
            files = {}
            for key, px in (("base", still_rgb), ("more", np.clip(detail, 0, 255)), ("less", np.clip(-detail, 0, 255))):
                if key == "more" or fi["blended"]:
                    files[key] = f"parts/flow-{la.name}-{key}.png"
                    Image.fromarray(px.astype(np.uint8), "RGB").save(dest / files[key], compress_level=6)
            px0, py0 = float(p["x"]), float(p["y"])
            flow_spec = {
                **files,
                "speed": round(float(runs[la.name]["speed"]), 4),
                "tile_w": fi["tile_w"],
                "tile_h": fi["tile_h"],
                "s_min": round(float(fi["s_min"]), 3),
                "s_max": round(float(fi["s_max"]), 3),
                "t_min": round(float(fi["t_min"]), 3),
                "t_max": round(float(fi["t_max"]), 3),
                "s_scale": round(float(fi["s_scale"]), 6),
                "t_scale": round(float(fi["t_scale"]), 6),
                "straight": fi["straight"],
                "ox": round(float(fi["origin"][0]) - px0, 3),
                "oy": round(float(fi["origin"][1]) - py0, 3),
                "angle": round(float(fi["angle_rad"]), 7),
            }
            if not fi["straight"] and fi["curve"] is not None:
                c = fi["curve"]
                flow_spec["curve"] = {
                    "s": c["s"],
                    "p": [[round(pt[0] - px0, 3), round(pt[1] - py0, 3)] for pt in c["p"]],
                    "n": c["n"],
                    "t_min": c["t_min"],
                    "t_max": c["t_max"],
                }
            p["motion"] = "flow"
            p["flow"] = flow_spec
            flow_report.append({
                "layer": la.name,
                "speed_px_s": round(float(runs[la.name]["speed"]), 3),
                "tile_len_px": fi["tile_w"],
                "blended": fi["blended"],
                "overlap_px": fi["overlap_px"],
                "seam_before": fi["seam_before"],
                "seam_after": fi["seam_after"],
                "max_step_after": fi["max_step_after"],
            })
        elif reach:
            inner = [r["name"] for r in chain[:reach]]
            shared = next((g for g in tree.get("bend_groups") or () if g["driver"] in inner), None)
            own = tree if shared else layer_motion.alone(tree, inner)
            if shared:
                from base64 import b64encode

                x, y = p["x"], p["y"]
                box = bend_boxes[shared["driver"]] if la.name in grouped else (x, y, x + p["width"], y + p["height"])
                points, (cols, lines), triangles = layer_motion.bend_grid(
                    shared, box)
                uv = points - [x, y]
                p["triangles"] = triangles.tolist()
                # A page opened directly from disk cannot upload sibling images to WebGL.
                p["mesh_image"] = "data:image/png;base64," + b64encode((dest / p["image"]).read_bytes()).decode("ascii")
            else:
                cols, lines = 6, 8
                ux, uy = np.meshgrid(np.linspace(0, p["width"], cols), np.linspace(0, p["height"], lines))
                uv = np.column_stack([ux.ravel(), uy.ravel()])
            driven = [n for n in inner if n in runs and runs[n]["kind"] != "flow"]
            p.update(motion="mesh", grid=[cols, lines], uv=[round(float(v), 2) for v in uv.ravel()],
                     period=runs[driven[-1]]["seconds"], frames_xy=[], **out_of_rest([runs[n] for n in driven]))
            carry = la.extra.get("carry", {})
            rest_probe = None
            if carry.get("residual") is not None:
                x0, y0, x1, y1 = la.bbox()
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                rest_probe = [[cx, cy], [cx + 1, cy]]
                p["restMotion"] = []
            for u in phases:
                values = {n: layer_motion.loop_value(runs[n], u) for n in driven}
                if rest_probe is not None:
                    p["restMotion"].append(layer_motion.points(own, la.name, values, rest_probe).ravel().tolist())
                moved = layer_motion.points(own, la.name, values, uv + [p["x"], p["y"]])
                p["frames_xy"].append([round(float(v), 2) for v in moved.ravel()])
        elif p["chain"]:
            p["motion"] = "matrix"
        back = (rows.get(la.name, {}).get("faces") or {}).get("back")
        if back in exported:
            p["back"] = {k: exported[back][k] for k in ("image", "x", "y", "width", "height")}
        browser.append(p)
    # A side that swings into view shows no more pixels than it was drawn with.
    coarse = []
    for la in layers:
        turning = [r["name"] for r in chains[la.name] if r["name"] in non_flow_runs]
        if rows.get(la.name, {}).get("role") == "shadow" or not turning or any(non_flow_runs[n]["kind"] == "bend" for n in turning):
            continue
        most = {}
        for u in phases:
            vals = {n: layer_motion.loop_value(non_flow_runs[n], u) for n in turning}
            side = layer_motion.facing(tree, la.name, vals)
            face = (rows[la.name].get("faces") or {}).get("back") if side == "back" else la.name if side == "front" else None
            if face in exported:
                e = exported[face]
                k = max(layer_motion.squeeze(layer_motion.matrix(tree, la.name, vals), (e["x"], e["y"], e["x"] + e["width"], e["y"] + e["height"])))
                most[face] = max(most.get(face, 0.0), k)
        coarse += [{"layer": n, "stretch": round(k, 2)} for n, k in most.items() if k > 1.5]

    return browser, moves, {"tree_motions": {n: r["seconds"] for n, r in runs.items()}, "still": still,
                            "shadows": shadows_report, "flow": flow_report, "coarse": coarse}



def _carry_preview(stack, layers, browser, dest, findings):
    """Carry signed rest corrections and name data the renderer only transports."""
    from base64 import b64encode
    import numpy as np
    from PIL import Image
    import layer_fields

    fields = layer_fields.inventory(stack)
    if fields:
        findings["fields"] = fields
    parts = {p["name"]: p for p in browser}
    uses_residual = False
    for layer in layers:
        carry = layer.extra.get("carry", {})
        delta = carry.get("residual")
        if delta is None or layer.name not in parts:
            continue
        yy, xx = np.nonzero(np.any(delta != 0, axis=2))
        if not len(xx):
            continue
        uses_residual = True
        x, y, x1, y1 = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
        rect = delta[y:y1, x:x1]
        patch = {"x": x, "y": y, "width": x1-x, "height": y1-y, "fade": carry.get("fade_over", {})}
        for key, sign in (("positive", 1), ("negative", -1)):
            path = dest / "parts" / f"{layer.name}.rest-{key}.png"
            Image.fromarray(np.clip(rect.astype(np.int16) * sign, 0, 255).astype(np.uint8)).save(path)
            patch[key] = "data:image/png;base64," + b64encode(path.read_bytes()).decode("ascii")
        part = parts[layer.name]
        box = layer.bbox()
        patch["anchor"] = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        patch["limbWidth"] = box[2] - box[0]
        part["restDelta"] = patch
    if uses_residual:
        def embedded(row, key):
            if row.get(key) and not row[key].startswith("data:"):
                row[key] = "data:image/png;base64," + b64encode((dest / row[key]).read_bytes()).decode("ascii")
        # Pixel reads after drawing local file URLs can taint the canvas.
        for part in browser:
            embedded(part, "image")
            for key in ("back", "clip", "clipTo"):
                if part.get(key):
                    embedded(part[key], "image")
            for key in ("base", "more", "less"):
                embedded(part.get("flow", {}), key)
            embedded(part.get("drift", {}), "mask")
            if part.get("drift", {}).get("mask") or part.get("flow"):
                findings.setdefault("field_render_limits", []).append({
                    "layer": part["name"], "say": "rest correction uses the carrier pose; flow and drift are not measured"})

def run(step, dest, resolve, render):
    from PIL import Image

    stack = layerset.load(resolve(step["layerset"]))
    if stack.space != "srgb":
        raise ValueError("A browser splash needs an sRGB layer stack")
    if any(not layerset.valid_layer_name(layer.name) or layer.blend not in layerset.BLENDS
           for layer in stack.layers):
        raise ValueError("Use valid layer names and blend modes in the layerset")
    layers = [layer for layer in stack.ordered() if layer.visible and layer.opacity > 0 and layer.bbox()]
    motions = step.get("motions")
    tree_mode = motions is None
    parts_by_name = {}
    clip_names = set()

    if tree_mode:
        if stack.tree is None:
            raise ValueError("give motions or a layerset with tree.json")
        import layer_tree

        parts_by_name = layer_tree.row_map(stack.tree)
        # Keep hidden face layers referenced by visible parts so back-face swaps can load their PNGs.
        needed_faces = set()
        clip_names = {parts_by_name.get(la.name, {}).get("clip_to") for la in layers} - {None}
        for clip in clip_names:
            if clip not in stack.names():
                raise ValueError(f"clip_to {clip!r} has no raster")
        for la in layers:
            faces = (parts_by_name.get(la.name) or {}).get("faces") or {}
            for key in ("back", "edge"):
                if faces.get(key):
                    needed_faces.add(faces[key])
        export_layers = [la for la in stack.ordered()
                         if (la in layers or la.name in needed_faces or la.name in clip_names or stack.moved_shadow(la)) and la.bbox()]
    else:
        missing = sorted(motions.keys() - {layer.name for layer in layers if layer.role != "background"})
        if missing:
            raise ValueError(f"motions need visible non-background layers: {', '.join(missing)}")
        export_layers = layers

    size = stack.width, stack.height
    if "still" in step:
        with Image.open(resolve(step["still"])) as image:
            if image.size != size:
                raise ValueError("The comparison still must match the layer canvas size")
            still = image.convert("RGBA")
    else:
        still = Image.fromarray(stack.composite())

    dest = dest / "splash"
    # Deliver only visible layers plus any hidden face layers used by the animation.
    stack.layers = export_layers
    exported = json.loads(stack.export_parts(dest).read_text(encoding="utf-8"))["parts"]
    still.save(dest / "still.png")
    parts = {part["name"]: part for part in exported}

    moves = None
    own_start = False
    if tree_mode:
        moving = [la for la in export_layers if la in layers or la.name in clip_names or stack.moved_shadow(la)]
        tree = {**stack.tree, "parts": [
            {**row,
             **({"rest_only": True} if parts.get(row["name"], {}).get("rest_only") else {}),
             **({"moved_only": True} if parts.get(row["name"], {}).get("moved_only") else {})}
            for row in stack.tree.get("parts", ())
        ]}
        descriptors, moves, told = _tree_scene(tree, moving, parts, step.get("play"), dest)
        own_start = any((row.get("motion") or {}).get("start") for row in tree["parts"])
        by_name = {p["name"]: p for p in descriptors}
        visible = {la.name for la in layers} | {la.name for la in export_layers if stack.moved_shadow(la)}
        browser = []
        for part in descriptors:
            if part["name"] not in visible:
                continue
            clip = parts_by_name.get(part["name"], {}).get("clip_to")
            if clip is not None:
                part = {**part, "clipTo": dict(by_name[clip]) if clip in by_name else {}}
            browser.append(part)
        findings = {**review(layers, {}), "drift": [], **told}
    else:
        import layer_motion

        findings = review(layers, motions)
        findings["drift"] = []
        browser = []
        for index, layer in enumerate(layers):
            part = {**parts[layer.name], "motion": motions.get(layer.name)}
            if part.get("seen_of") in motions:
                continue
            if part.get("rest_only") and (part["motion"] or
                    layer_motion.caster_drivers(stack.tree or {}, layer.name, motions)):
                findings.setdefault("shadows", []).append(
                    {"layer": layer.name, "mode": "off", "why": part["note"]})
                continue
            if part["motion"] == "drift":
                part["drift"], finding = drift.prepare(stack, layer, layers[:index], part, dest)
                if finding:
                    findings["drift"].append(finding)
            browser.append(part)

    _carry_preview(stack, layers, browser, dest, findings)

    background = stack.background
    if isinstance(background, list):
        # Canvas fillStyle takes CSS, while compose pads missing RGBA channels with 255.
        background = "#" + bytes((background + [255] * 4)[:4]).hex()
    payload = {"width": stack.width, "height": stack.height, "background": background or "transparent",
               "parts": browser}
    if moves:
        payload["moves"] = moves
    if step.get("lights"):
        payload["lights"] = findings["lights"] = lit(step["lights"])
    if step.get("lights") or own_start:
        payload["settle"] = SETTLE
    data = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")
    page = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
    (dest / "index.html").write_text(page.replace("/* ARTPIPE_SCENE */", data), encoding="utf-8")
    (dest / "review.json").write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    return dest


def warnings(step, dest):
    info = json.loads((dest / "splash/review.json").read_text(encoding="utf-8"))
    return [f"{row['layer']} uses {'reduced interior drift with a fixed edge' if row['pixels'] else 'a fixed position'} "
            f"because {row['reason']}. Repair the backing to use the full drift."
            for row in info.get("drift", [])] + [
        f"{row['layer']} matches {row['pixels']} pixels in {row['behind']} underneath. Check for a second copy when it moves."
            for row in info["copies"]] + [
        f"{row['layer']} has {len(row['areas'])} disconnected regions. Check for scraps of other objects."
        for row in info["islands"]
    ]
