"""Exact multi-subject layered answer-key set `layer_subjects`: composition, verification, contact sheets, and CPU baselines.

Inter-object light treatment:
Every placed subject is rendered alone in headless Blender Cycles under the shared scene camera, HDRI
environment, and directional key light (`film_transparent=True`, float32 OpenEXR unpremultiplied in
linear light). Intra-object multi-bounce illumination, self-shadowing, glass/amber transmission, and
specular highlights within each object are preserved, whereas inter-object indirect bounce light and
cross-object cast shadows are intentionally omitted so each layer represents a clean, movable amodal
asset without baked neighbour spill. Light blocked by each object onto the ground/wall receiver is
captured as its own `blend='multiply'`, `role='shadow'` layer (`shadow_<name>`). All layers are stylized
independently before W3C float64 `LayerSet.composite()`, so the stack recomposes to `source.png` with
zero pixel difference (`max_abs_diff == 0`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (HERE, HERE.parent, ROOT / "tools/artpipe", ROOT / "eval/artpipe/blocks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from checks import colour  # noqa: E402
import layer_cleanup  # noqa: E402
import layerset  # noqa: E402
import subject_assets  # noqa: E402
import subject_stylize  # noqa: E402

SET = "layer_subjects"
BLOCKS = ["layers", "layerfill", "layerise", "layerfind", "layeredge", "layershadow", "layerorder"]
HIDDEN_SIZE_BUCKETS = (
    ("none_0px", 0, 0),
    ("small_1_999px", 1, 999),
    ("medium_1k_7999px", 1000, 7999),
    ("large_8k_plus_px", 8000, 10**9),
)


def hidden_bucket(px: int) -> str:
    for name, lo, hi in HIDDEN_SIZE_BUCKETS:
        if lo <= px <= hi:
            return name
    return "large_8k_plus_px"


def _independent_composite(layer_rows: list[tuple[np.ndarray, str, float]], size: tuple[int, int]) -> np.ndarray:
    """Independent float64 W3C Normal + Multiply recomposition directly from raw layer arrays."""
    w, h = size
    rgb = np.zeros((h, w, 3), dtype=np.float64)
    acc = np.zeros((h, w), dtype=np.float64)
    for rgba, blend, opacity in layer_rows:
        a = (rgba[..., 3].astype(np.float64) / 255.0) * float(opacity)
        c = rgba[..., :3].astype(np.float64)
        if blend == "multiply":
            c = (c * rgb / 255.0) * acc[..., None] + c * (1.0 - acc[..., None])
        elif blend != "normal":
            raise ValueError(f"unexpected blend {blend!r}")
        out_a = a + acc * (1.0 - a)
        num = c * a[..., None] + rgb * (acc * (1.0 - a))[..., None]
        rgb = np.where(out_a[..., None] > 0.0, num / np.maximum(out_a[..., None], 1e-12), 0.0)
        acc = out_a
    out_rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out_a8 = np.clip(np.rint(acc * 255.0), 0, 255).astype(np.uint8)
    return np.dstack([out_rgb, out_a8])


def _border_touches(alpha: np.ndarray, threshold: int = 64) -> list[str]:
    fg = alpha >= threshold
    edges = []
    if bool(fg[:, :2].any()):
        edges.append("left")
    if bool(fg[:, -2:].any()):
        edges.append("right")
    if bool(fg[:2, :].any()):
        edges.append("top")
    if bool(fg[-2:, :].any()):
        edges.append("bottom")
    return edges


def write_subject_case(spec: subject_assets.SceneSpec, npz_path: Path, set_dir: Path) -> dict:
    """Build stylized amodal `LayerSet` stack from raw Blender `.npz` passes, save files, and return manifest row."""
    set_dir = Path(set_dir)
    case_rel = Path("cases") / spec.id
    case_dir = set_dir / case_rel
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)

    w, h = spec.size
    with np.load(npz_path) as data:
        bg_rgba = subject_stylize.stylize_background(data["bg_rgb"], spec.style, spec.seed)
        shadow_tint = tuple(int(v) for v in data["shadow_tint"])

        stylized_objects = []
        stylized_shadows = []
        for idx, pl in enumerate(spec.placements):
            asset = subject_assets.SUBJECT_ASSETS[pl.subject_id]
            raw_rgba = np.dstack([data[f"obj_{idx}_fg"], data[f"obj_{idx}_alpha"]])
            obj_rgba = subject_stylize.stylize_object_layer(raw_rgba, spec.style, spec.seed + idx * 31)

            raw_sh_a = data[f"obj_{idx}_shadow_alpha"]
            sh_raw_rgba = np.zeros((h, w, 4), dtype=np.uint8)
            sh_raw_rgba[..., :3] = shadow_tint
            sh_raw_rgba[..., 3] = raw_sh_a
            sh_rgba = subject_stylize.stylize_shadow_layer(sh_raw_rgba, spec.style)

            # Collect rendered 2D amodal part masks aligned with stylized alpha > 0
            part_masks_rel = {}
            prefix = f"obj_{idx}_part__"
            for key in sorted(k for k in data.files if k.startswith(prefix)):
                pnm = key[len(prefix):]
                pmask = ((data[key] > 127) & (obj_rgba[..., 3] > 0)).astype(np.uint8) * 255
                if int((pmask > 0).sum()) >= 16:
                    (case_dir / "part_masks").mkdir(exist_ok=True)
                    prel = f"part_masks/{pl.name}__{pnm}.png"
                    Image.fromarray(pmask, "L").save(case_dir / prel, compress_level=6)
                    part_masks_rel[pnm] = prel

            stylized_objects.append((idx, pl, asset, obj_rgba, part_masks_rel))
            stylized_shadows.append((idx, pl, asset, sh_rgba))

    ls = layerset.LayerSet(
        w,
        h,
        profile="scene",
        source={
            "name": spec.id,
            "kind": "blender_isolated_layers",
            "seed": spec.seed,
            "style": spec.style,
            "group": spec.group,
            "inter_object_light": "isolated_direct_plus_env_no_interbounce_multiply_receiver_shadows",
        },
    )

    # 1. Clean background behind everything (z = 0)
    ls.add(
        "background",
        bg_rgba,
        z=0.0,
        role="background",
        blend="normal",
        group=("backdrop",),
        source={"kind": "blender_cycles", "environment": spec.environment, "seed": spec.seed},
        extra={
            "plain_name": f"{spec.environment} backdrop",
            "category": "scenery",
            "subject_id": f"env_{spec.environment}",
            "parts": [],
        },
    )

    # 2. Per-object cast shadow layers (blend='multiply', role='shadow', right above background)
    z_cur = 1.0
    shadow_count = 0
    for idx, pl, asset, sh_rgba in stylized_shadows:
        if int((sh_rgba[..., 3] > 0).sum()) >= 16:
            ls.add(
                f"shadow_{pl.name}",
                sh_rgba,
                z=z_cur,
                role="shadow",
                blend="multiply",
                group=("shadows",),
                source={"kind": "blender_shadow_receiver", "caster": pl.name, "seed": spec.seed},
                extra={
                    "plain_name": f"cast shadow of {asset.plain_name}",
                    "category": "scenery",
                    "caster": pl.name,
                    "caster_category": asset.category,
                    "caster_subject_id": asset.id,
                    "parts": [],
                },
            )
            z_cur += 1.0
            shadow_count += 1

    # Fallback faint contact shadow if sun angle placed all casters off-receiver (ensures >=1 shadow layer)
    if shadow_count == 0 and stylized_objects:
        _, pl0, asset0, obj0_rgba, _ = stylized_objects[-1]
        ys, xs = np.nonzero(obj0_rgba[..., 3] >= 64)
        if len(xs):
            cx, by = float(xs.mean()), float(ys.max())
            rx = max(18.0, (xs.max() - xs.min()) * 0.45)
            ry = max(8.0, rx * 0.22)
            yy, xx = np.mgrid[0:h, 0:w]
            d = ((xx - cx) / rx) ** 2 + ((yy - min(h - 6.0, by)) / ry) ** 2
            sa = np.clip((1.0 - d), 0.0, 1.0) ** 0.85 * 132.0
            sh_fb = np.zeros((h, w, 4), dtype=np.uint8)
            sh_fb[..., :3] = shadow_tint
            sh_fb[..., 3] = np.rint(sa).astype(np.uint8)
            sh_fb = subject_stylize.stylize_shadow_layer(sh_fb, spec.style)
            if int((sh_fb[..., 3] > 0).sum()) >= 16:
                ls.add(
                    f"shadow_{pl0.name}",
                    sh_fb,
                    z=z_cur,
                    role="shadow",
                    blend="multiply",
                    group=("shadows",),
                    source={"kind": "contact_shadow", "caster": pl0.name, "seed": spec.seed},
                    extra={
                        "plain_name": f"cast shadow of {asset0.plain_name}",
                        "category": "scenery",
                        "caster": pl0.name,
                        "caster_category": asset0.category,
                        "caster_subject_id": asset0.id,
                        "parts": [],
                    },
                )
                z_cur += 1.0
                shadow_count += 1

    # 3. Complete amodal foreground subject layers back-to-front
    for idx, pl, asset, obj_rgba, part_masks_rel in stylized_objects:
        if int((obj_rgba[..., 3] > 0).sum()) < 16:
            continue
        cutoff_edges = _border_touches(obj_rgba[..., 3])
        role = "figure" if asset.category in ("person", "animal") else "element"
        ls.add(
            pl.name,
            obj_rgba,
            z=z_cur,
            role=role,
            blend="normal",
            group=(spec.group,),
            source={"kind": "blender_isolated_amodal", "asset": asset.id, "seed": spec.seed},
            extra={
                "plain_name": asset.plain_name,
                "category": asset.category,
                "subject_id": asset.id,
                "holdout_subject": asset.holdout,
                "parts": list(asset.parts),
                "part_masks": part_masks_rel,
                "held_by": pl.held_by,
                "in_front_of": pl.in_front_of,
                "cutoff_edges": cutoff_edges,
                "licence": asset.licence,
                "source_url": asset.source_url,
            },
        )
        z_cur += 1.0

    ls.renumber()
    hidden = ls.hidden_masks(threshold=0.5)
    vis = ls.visible_masks()
    for layer in ls.layers:
        layer.completed = hidden[layer.name] if layer.blend == "normal" else np.zeros((h, w), dtype=bool)

    ls_path = ls.save(case_dir, composite=True, masks=True)
    source_rgba = ls.composite()
    Image.fromarray(source_rgba, "RGBA").save(case_dir / "source.png", optimize=False, compress_level=6)

    # Record explicit object stack metadata (both back-to-front and front-to-back order + hidden stats)
    fg_layers = [l for l in ls.ordered() if l.blend == "normal" and l.role != "background"]
    objects_meta = []
    categories_present = set()
    any_cutoff = False
    any_held_or_front = False
    total_hidden_fg_px = 0

    for rank_btf, layer in enumerate(fg_layers):
        ex = layer.extra
        cat = ex["category"]
        categories_present.add(cat)
        amodal_px = int((layer.alpha > 0).sum())
        vis_px = int((vis[layer.name] > 0.5).sum())
        hid_px = int(hidden[layer.name].sum())
        total_hidden_fg_px += hid_px
        if ex.get("cutoff_edges"):
            any_cutoff = True
        if ex.get("held_by") or ex.get("in_front_of"):
            any_held_or_front = True
        objects_meta.append({
            "name": layer.name,
            "plain_name": ex["plain_name"],
            "category": cat,
            "subject_id": ex["subject_id"],
            "holdout_subject": bool(ex["holdout_subject"]),
            "parts": ex["parts"],
            "part_masks": ex.get("part_masks", {}),
            "back_to_front_index": rank_btf,
            "front_to_back_index": len(fg_layers) - 1 - rank_btf,
            "amodal_pixels": amodal_px,
            "visible_pixels": vis_px,
            "hidden_pixels": hid_px,
            "hidden_share": round(hid_px / max(1, amodal_px), 4),
            "hidden_bucket": hidden_bucket(hid_px),
            "cutoff_edges": ex.get("cutoff_edges", []),
            "held_by": ex.get("held_by"),
            "in_front_of": ex.get("in_front_of"),
        })

    front_to_back = [o["name"] for o in reversed(objects_meta)]
    back_to_front = [o["name"] for o in objects_meta]
    objects_doc = {
        "schema": "artpipe.subject_layers/1",
        "id": spec.id,
        "group": spec.group,
        "style": spec.style,
        "size": [w, h],
        "holdout": spec.holdout,
        "front_to_back_order": front_to_back,
        "back_to_front_order": back_to_front,
        "shadow_layers": [l.name for l in ls.ordered() if l.blend == "multiply"],
        "inter_object_light": (
            "Each object is rendered alone under shared camera, HDRI, and key Sun light so intra-object "
            "self-shadowing and transmission are exact while inter-object bounce light and cross-object "
            "shadows are excluded; receiver cast shadows are separate Multiply layers."
        ),
        "objects": objects_meta,
    }
    (case_dir / "objects.json").write_text(json.dumps(objects_doc, indent=1) + "\n", encoding="utf-8")

    tags = [
        f"style_{spec.style}",
        f"group_{spec.group}",
        f"env_{spec.environment}",
        "exact_amodal_stack",
        "cast_shadow_layers",
    ]
    for cat in sorted(categories_present):
        tags.append(f"cat_{cat}")
    if "animal" in categories_present and "person" not in categories_present:
        tags.append("animal")
    if any_cutoff:
        tags.append("cutoff")
    if any_held_or_front:
        tags.append("held_or_in_front")
    if spec.group == "no_main_subject":
        tags.append("no_main_subject")
    if spec.group == "same_kind_overlap":
        tags.append("same_kind_overlap")
    tags.append("holdout" if spec.holdout else "dev")

    licences = sorted({subject_assets.SUBJECT_ASSETS[pl.subject_id].licence for pl in spec.placements})
    return {
        "id": spec.id,
        "style": spec.style,
        "subject": "scene",
        "holdout": spec.holdout,
        "image": str(case_rel / "source.png"),
        "files": {
            "layerset": str(ls_path.relative_to(set_dir)),
            "objects": str(case_rel / "objects.json"),
        },
        "props": {
            "size": [w, h],
            "mode": "RGBA",
            "profile": "scene",
            "group": spec.group,
            "environment": spec.environment,
            "layers": len(ls.layers),
            "foreground_objects": len(objects_meta),
            "shadow_layers": shadow_count,
            "front_to_back_order": front_to_back,
            "back_to_front_order": back_to_front,
            "categories": sorted(categories_present),
            "subject_ids": sorted({o["subject_id"] for o in objects_meta}),
            "hidden_foreground_pixels": total_hidden_fg_px,
            "has_cutoff": any_cutoff,
            "has_held_or_in_front": any_held_or_front,
            "objects": objects_meta,
        },
        "tags": tags,
        "vars": {
            "style": spec.style,
            "subject": "scene",
            "group": spec.group,
            "background": spec.environment,
            "object": "front" if any_held_or_front else "none",
        },
        "source": {
            "kind": "render_3d_layers",
            "builder": "eval/artpipe/blocks/layers/build_subjects.py",
            "seed": spec.seed,
            "subjects": [pl.subject_id for pl in spec.placements],
        },
        "licence": "; ".join(licences) + "; Poly Haven HDRI lighting (CC0-1.0)",
    }


# ---------------------------------------------------------------- EXACT VERIFICATION & PLANTED ERRORS

def verify_case(case_row: dict, set_dir: Path) -> dict:
    """Recompose `source.png` from its saved layer stack and check amodal, shadow, category, and part rules."""
    set_dir = Path(set_dir)
    failures: list[str] = []

    src_path = set_dir / case_row["image"]
    ls_path = set_dir / case_row["files"]["layerset"]
    obj_path = set_dir / case_row["files"]["objects"]
    for label, p in (("source", src_path), ("layerset", ls_path), ("objects", obj_path)):
        if not p.is_file():
            failures.append(f"missing {label}: {p}")
    if failures:
        return {"ok": False, "id": case_row["id"], "failures": failures, "max_abs_diff": 255}

    with Image.open(src_path) as im:
        src = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    if list(src.shape[1::-1]) != list(case_row["props"]["size"]):
        failures.append(f"source size {list(src.shape[1::-1])} != props.size {case_row['props']['size']}")
    if not np.all(src[..., 3] == 255):
        failures.append("source.png alpha is not opaque 255 everywhere")

    try:
        ls = layerset.load(ls_path)
    except Exception as exc:
        return {"ok": False, "id": case_row["id"], "failures": [f"layerset.load failed: {exc}"], "max_abs_diff": 255}

    val_err = ls.validate()
    lint_err = ls.lint()
    if val_err:
        failures.append(f"layerset.validate: {val_err}")
    if lint_err:
        failures.append(f"layerset.lint: {lint_err}")
    if ls.profile == "rig":
        failures.append("layerset profile must not be human 'rig' on multi-subject scenes")

    # 1. Exact W3C LayerSet.composite() check
    comp = ls.composite()
    diff_ls = np.abs(comp.astype(np.int32) - src.astype(np.int32))
    max_diff_ls = int(diff_ls.max())
    if max_diff_ls > 0:
        failures.append(f"LayerSet.composite() differs from source.png: max_diff={max_diff_ls}")

    # 2. Independent raw-PNG recomposition check directly from layers/NNN_*.png files on disk
    ls_doc = json.loads(ls_path.read_text(encoding="utf-8"))
    raw_rows = []
    for lrow in sorted(ls_doc["layers"], key=lambda r: float(r["z"])):
        if not lrow.get("visible", True):
            continue
        with Image.open(ls_path.parent / lrow["image"]) as lim:
            l_rgba = np.asarray(lim.convert("RGBA"), dtype=np.uint8)
        raw_rows.append((l_rgba, lrow.get("blend", "normal"), float(lrow.get("opacity", 1.0))))
    ind_comp = _independent_composite(raw_rows, (ls.width, ls.height))
    diff_ind = np.abs(ind_comp.astype(np.int32) - src.astype(np.int32))
    max_diff_ind = int(diff_ind.max())
    if max_diff_ind > 0:
        failures.append(f"independent raw-PNG recomposition mismatch: max_diff={max_diff_ind}")

    # 3. Cast-shadow Multiply layer check
    shadows = [l for l in ls.layers if l.blend == "multiply" and l.role == "shadow"]
    if not shadows:
        failures.append("no blend='multiply' cast-shadow layer in stack")

    # 4. Per-object metadata, category, and strict ban on human parts for non-humans
    fg_layers = [l for l in ls.ordered() if l.blend == "normal" and l.role != "background"]
    if len(fg_layers) < 2:
        failures.append(f"expected >= 2 foreground layers, found {len(fg_layers)}")
    for layer in fg_layers:
        ex = layer.extra or {}
        pname = str(ex.get("plain_name") or "").strip()
        cat = ex.get("category")
        sid = ex.get("subject_id")
        parts = ex.get("parts", [])
        if not pname:
            failures.append(f"layer {layer.name}: missing plain_name")
        if cat not in subject_assets.CATEGORIES:
            failures.append(f"layer {layer.name}: invalid category {cat!r}")
            continue
        if not sid:
            failures.append(f"layer {layer.name}: missing subject_id")
        if cat != "person" and layer.part is not None:
            failures.append(f"non-human layer {layer.name} ({cat}) carries human schema part={layer.part!r}")
        bad_parts = subject_assets.check_non_human_parts(cat, parts)
        if bad_parts:
            failures.append(f"non-human layer {layer.name} ({cat}) has human-only parts: {bad_parts}")
        if case_row["style"] == "pixel_art":
            uniq = set(np.unique(layer.alpha).tolist())
            if not (uniq <= {0, 255}):
                failures.append(f"pixel_art layer {layer.name} has non-binary alpha values")

    # Cross-check objects.json order against layerset z order
    obj_doc = json.loads(obj_path.read_text(encoding="utf-8"))
    if obj_doc.get("back_to_front_order") != [l.name for l in fg_layers]:
        failures.append("objects.json back_to_front_order does not match layerset z order")
    if obj_doc.get("front_to_back_order") != [l.name for l in reversed(fg_layers)]:
        failures.append("objects.json front_to_back_order does not match reversed layerset z order")

    # 5. The scored metadata: recount it from the layers instead of trusting what the builder wrote
    failures += _metadata_failures(case_row, ls, ls_path.parent, obj_doc, fg_layers)

    return {
        "ok": not failures,
        "id": case_row["id"],
        "failures": failures,
        "max_abs_diff": max(max_diff_ls, max_diff_ind),
        "mismatch_pixels": int(np.any(np.maximum(diff_ls, diff_ind) > 0, axis=-1).sum()),
    }


def _metadata_failures(case_row: dict, ls, case_dir: Path, obj_doc: dict, fg_layers: list) -> list[str]:
    """Completed masks, part masks, object rows, totals and the holdout flag that disagree with the layers."""
    out: list[str] = []
    hidden = ls.hidden_masks(threshold=0.5)
    vis = ls.visible_masks()
    rows = {o.get("name"): o for o in obj_doc.get("objects", [])}
    if set(rows) != {l.name for l in fg_layers}:
        out.append("objects.json objects are not the foreground layers")
    if case_row["props"].get("objects") != obj_doc.get("objects"):
        out.append("manifest props.objects differs from objects.json")
    for layer in ls.layers:
        want = hidden[layer.name] if layer.blend == "normal" else np.zeros_like(hidden[layer.name])
        if layer.completed is None or not np.array_equal(np.asarray(layer.completed, bool), want):
            out.append(f"layer {layer.name}: completed mask is not the hidden area")
    for layer in fg_layers:
        ex, row = layer.extra or {}, rows.get(layer.name, {})
        asset = subject_assets.SUBJECT_ASSETS.get(ex.get("subject_id"))
        if asset is None or asset.category != ex.get("category"):
            out.append(f"layer {layer.name}: subject {ex.get('subject_id')!r} is not a known {ex.get('category')}")
        elif bool(asset.holdout) != bool(ex.get("holdout_subject")) or bool(asset.holdout) != bool(case_row.get("holdout")):
            out.append(f"layer {layer.name}: holdout flag disagrees with subject {asset.id}")
        hid_px = int(hidden[layer.name].sum())
        amodal_px = int((layer.alpha > 0).sum())
        want = {
            **{k: ex.get(k) for k in ("plain_name", "category", "subject_id", "parts", "held_by", "in_front_of")},
            "part_masks": ex.get("part_masks", {}),
            "cutoff_edges": _border_touches(layer.alpha),
            "amodal_pixels": amodal_px,
            "visible_pixels": int((vis[layer.name] > 0.5).sum()),
            "hidden_pixels": hid_px,
            "hidden_share": round(hid_px / max(1, amodal_px), 4),
            "hidden_bucket": hidden_bucket(hid_px),
        }
        out += [f"objects.json {layer.name}: {k} is {row.get(k)!r}, the layers give {v!r}"
                for k, v in want.items() if row.get(k) != v]
        for pname, rel in (ex.get("part_masks") or {}).items():
            path = case_dir / rel
            if not path.is_file():
                out.append(f"layer {layer.name}: part mask {pname} is missing")
                continue
            with Image.open(path) as im:
                mask = np.asarray(im.convert("L"), dtype=np.uint8) > 0
            if mask.shape != layer.alpha.shape or not mask.any() or (mask & (layer.alpha == 0)).any():
                out.append(f"layer {layer.name}: part mask {pname} is empty or leaves the object")
    total = sum(int(hidden[l.name].sum()) for l in fg_layers)
    if case_row["props"].get("hidden_foreground_pixels") != total:
        out.append(f"props.hidden_foreground_pixels is not {total}")
    return out


def prove_planted_errors(case_row: dict, set_dir: Path) -> dict:
    """Plant 10 distinct errors into a verified `layer_subjects` case and prove `verify_case` catches every one."""
    set_dir = Path(set_dir)
    clean = verify_case(case_row, set_dir)
    if not clean["ok"]:
        raise AssertionError(f"clean case {case_row['id']} must verify before planting errors: {clean}")

    plants = (
        "composite_pixel",
        "amodal_layer_pixel",
        "background_pixel",
        "shadow_alpha_shift",
        "order_swap",
        "human_part_on_non_human",
        "spurious_completed_mask",
        "completed_mask_emptied",
        "part_mask_off_object",
        "hidden_count_wrong",
    )
    own_check = {"completed_mask_emptied": "completed mask", "part_mask_off_object": "part mask",
                 "hidden_count_wrong": "hidden_pixels"}     # caught by the check meant for it, not by chance
    results = {}
    case_rel = Path("cases") / case_row["id"]

    with tempfile.TemporaryDirectory(prefix="subjects-plant-") as td:
        td_p = Path(td)
        for kind in plants:
            if (td_p / case_rel).exists():
                shutil.rmtree(td_p / case_rel)
            shutil.copytree(set_dir / case_rel, td_p / case_rel)
            row = json.loads(json.dumps(case_row))
            ls_p = td_p / row["files"]["layerset"]
            ls_doc = json.loads(ls_p.read_text(encoding="utf-8"))

            if kind == "composite_pixel":
                sp = td_p / row["image"]
                with Image.open(sp) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
                y, x = arr.shape[0] // 2, arr.shape[1] // 2
                arr[y, x, 0] = np.uint8(254 if arr[y, x, 0] == 255 else arr[y, x, 0] + 1)
                Image.fromarray(arr, "RGBA").save(sp)

            elif kind == "amodal_layer_pixel":
                top_fg = [l for l in ls_doc["layers"] if l["blend"] == "normal" and l["role"] != "background"][-1]
                lp = ls_p.parent / top_fg["image"]
                with Image.open(lp) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
                ys, xs = np.nonzero(arr[..., 3] >= 200)
                y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
                arr[y, x, 1] = np.uint8(arr[y, x, 1] - 25 if arr[y, x, 1] > 128 else arr[y, x, 1] + 25)
                Image.fromarray(arr, "RGBA").save(lp)
                top_fg["sha256"] = layerset._digest(arr)
                ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")

            elif kind == "background_pixel":
                bg_l = next(l for l in ls_doc["layers"] if l["role"] == "background")
                bp = ls_p.parent / bg_l["image"]
                with Image.open(bp) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
                # Pick corner pixel likely visible as background
                arr[2, 2, 2] = np.uint8(arr[2, 2, 2] - 20 if arr[2, 2, 2] > 128 else arr[2, 2, 2] + 20)
                Image.fromarray(arr, "RGBA").save(bp)
                bg_l["sha256"] = layerset._digest(arr)
                ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")

            elif kind == "shadow_alpha_shift":
                sh_l = next(l for l in ls_doc["layers"] if l["blend"] == "multiply")
                shp = ls_p.parent / sh_l["image"]
                with Image.open(shp) as im:
                    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
                arr[..., 3] = np.where(arr[..., 3] > 0, np.minimum(255, arr[..., 3].astype(np.int32) + 45), 0).astype(np.uint8)
                Image.fromarray(arr, "RGBA").save(shp)
                sh_l["sha256"] = layerset._digest(arr)
                ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")

            elif kind == "order_swap":
                fgs = [l for l in ls_doc["layers"] if l["blend"] == "normal" and l["role"] != "background"]
                fgs[0]["z"], fgs[-1]["z"] = fgs[-1]["z"], fgs[0]["z"]
                ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")

            elif kind == "human_part_on_non_human":
                non_hum = [
                    l for l in ls_doc["layers"]
                    if l["blend"] == "normal" and l["role"] != "background"
                    and (l.get("extra") or {}).get("category") != "person"
                ]
                target_l = non_hum[0] if non_hum else ls_doc["layers"][-1]
                target_l.setdefault("extra", {})["category"] = "animal"
                target_l["extra"]["parts"] = ["head", "upper_arm_l", "torso"]
                ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")

            elif kind == "spurious_completed_mask":
                top_fg = [l for l in ls_doc["layers"] if l["blend"] == "normal" and l["role"] != "background"][-1]
                cp = ls_p.parent / top_fg["completed"]
                with Image.open(ls_p.parent / top_fg["image"]) as im:
                    a = np.asarray(im.convert("RGBA"), dtype=np.uint8)[..., 3]
                # Topmost foreground layer has zero layers above it, so marking visible pixels completed is invalid!
                bad_c = (a > 128).astype(np.uint8) * 255
                Image.fromarray(bad_c, "L").save(cp)

            elif kind in ("completed_mask_emptied", "part_mask_off_object", "hidden_count_wrong"):
                op = td_p / row["files"]["objects"]
                obj_doc = json.loads(op.read_text(encoding="utf-8"))
                worst = max(obj_doc["objects"], key=lambda o: o["hidden_pixels"])
                target_l = next(l for l in ls_doc["layers"] if l["name"] == worst["name"])
                blank = np.zeros((ls_doc["canvas"]["height"], ls_doc["canvas"]["width"]), np.uint8)
                if kind == "completed_mask_emptied":
                    Image.fromarray(blank, "L").save(ls_p.parent / target_l["completed"])
                elif kind == "part_mask_off_object":
                    Image.fromarray(blank + 255, "L").save(ls_p.parent / "planted_part.png")
                    target_l["extra"]["part_masks"] = worst["part_masks"] = {"planted": "planted_part.png"}
                    ls_p.write_text(json.dumps(ls_doc, indent=1) + "\n", encoding="utf-8")
                else:
                    worst["hidden_pixels"] += 500
                op.write_text(json.dumps(obj_doc, indent=1) + "\n", encoding="utf-8")
                row["props"]["objects"] = obj_doc["objects"]

            res = verify_case(row, td_p)
            results[kind] = {"caught": any(own_check.get(kind, "") in f for f in res["failures"]), "failures": res["failures"], "max_abs_diff": res["max_abs_diff"]}

    caught_n = sum(1 for v in results.values() if v["caught"])
    return {
        "ok": caught_n == len(plants),
        "case": case_row["id"],
        "planted": len(plants),
        "caught": caught_n,
        "details": results,
    }


def verify_manifest(manifest_path: Path) -> dict:
    """Verify every scene in `manifest.json`, subject-level disjoint holdout split, and planted-error catches."""
    manifest_path = Path(manifest_path)
    set_dir = manifest_path.parent
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]

    per_case = [verify_case(c, set_dir) for c in cases]
    failed = [r for r in per_case if not r["ok"]]

    # Pick a multi-object non-human scene with overlapping hidden pixels for planted-error proof
    probe = next(
        (c for c in cases if c["props"]["hidden_foreground_pixels"] > 200
         and any(o["category"] != "person" for o in c["props"]["objects"])),
        cases[0],
    )
    planted = prove_planted_errors(probe, set_dir)

    dev_subjects: set[str] = set()
    hold_subjects: set[str] = set()
    by_style: dict[str, int] = {}
    by_group: dict[str, int] = {}
    by_category_instances: dict[str, int] = {}
    cutoff_cases = 0
    held_cases = 0

    for c in cases:
        st = c["style"]
        grp = c["props"]["group"]
        by_style[st] = by_style.get(st, 0) + 1
        by_group[grp] = by_group.get(grp, 0) + 1
        if c["props"]["has_cutoff"]:
            cutoff_cases += 1
        if c["props"]["has_held_or_in_front"]:
            held_cases += 1
        sids = set(c["props"]["subject_ids"])
        if c.get("holdout"):
            hold_subjects |= sids
        else:
            dev_subjects |= sids
        for o in c["props"]["objects"]:
            cat = o["category"]
            by_category_instances[cat] = by_category_instances.get(cat, 0) + 1

    subject_leak = sorted(dev_subjects & hold_subjects)
    all_subjects = dev_subjects | hold_subjects
    holdout_cases = sum(1 for c in cases if c.get("holdout"))

    return {
        "ok": (len(failed) == 0) and planted["ok"] and (len(subject_leak) == 0) and len(cases) > 0,
        "manifest": str(manifest_path),
        "cases": len(cases),
        "passed": len(cases) - len(failed),
        "failed": failed,
        "max_abs_diff": max((r["max_abs_diff"] for r in per_case), default=0),
        "holdout_cases": holdout_cases,
        "holdout_case_share": round(holdout_cases / max(1, len(cases)), 4),
        "unique_subjects": len(all_subjects),
        "dev_subjects": len(dev_subjects),
        "holdout_subjects": len(hold_subjects),
        "holdout_subject_share": round(len(hold_subjects) / max(1, len(all_subjects)), 4),
        "subject_leak": subject_leak,
        "cutoff_cases": cutoff_cases,
        "held_or_in_front_cases": held_cases,
        "by_style": dict(sorted(by_style.items())),
        "by_group": dict(sorted(by_group.items())),
        "by_category_instances": dict(sorted(by_category_instances.items())),
        "planted_proof": planted,
    }


# ---------------------------------------------------------------- CONTACT SHEETS (OVERVIEW + 1:1 AMODAL REVEALS)

def _checkerboard(h: int, w: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    even = ((xx // cell + yy // cell) % 2) == 0
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[even] = (224, 224, 228)
    out[~even] = (172, 172, 178)
    return out


def _over_rgb(rgba: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    a = rgba[..., 3:4].astype(np.uint32)
    return ((a * rgba[..., :3].astype(np.uint32) + (255 - a) * bg_rgb.astype(np.uint32) + 127) // 255).astype(np.uint8)


def write_contact_sheets(manifest_path: Path, out_dir: Path | None = None) -> dict:
    """Write `subjects_contact_sheet.png` and `subjects_amodal_1to1.png` (unscaled 1:1 hidden-area reveals)."""
    manifest_path = Path(manifest_path)
    set_dir = manifest_path.parent
    out_dir = Path(out_dir or set_dir.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]

    font = ImageFont.load_default()
    thumb_h = 132
    thumb_w = 156
    panels_n = 4   # composite | clean bg + cast shadows | back-most occluded amodal | front occluder amodal
    cell_w = panels_n * (thumb_w + 4) + 14
    cell_h = thumb_h + 30
    grid_cols = 2
    grid_rows = math.ceil(len(cases) / grid_cols)
    sheet = Image.new("RGB", (grid_cols * cell_w + 16, grid_rows * cell_h + 44), (22, 24, 30))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (14, 12),
        f"layer_subjects contact sheet -- {len(cases)} scenes "
        f"(columns: composite | clean_bg | cast_shadows | occluded_amodal_layer)",
        fill=(238, 240, 246),
        font=font,
    )

    best_reveals = []
    for idx, c in enumerate(cases):
        gx = 10 + (idx % grid_cols) * cell_w
        gy = 38 + (idx // grid_cols) * cell_h
        hold = " [HOLDOUT]" if c.get("holdout") else ""
        cats = ",".join(c["props"]["categories"])
        label = f"{c['id']} | {c['style']} | {cats} | hid={c['props']['hidden_foreground_pixels']}px{hold}"
        draw.text((gx + 2, gy), label[:96],
                  fill=(250, 210, 132) if c.get("holdout") else (214, 224, 238), font=font)

        ls = layerset.load(set_dir / c["files"]["layerset"])
        with Image.open(set_dir / c["image"]) as im:
            src_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        bg_l = ls.get("background")
        bg_rgb = bg_l.rgba[..., :3]

        # Combine shadow Multiply factor over white so cast shadows are clearly visible on their own panel
        sh_white = np.full((ls.height, ls.width, 3), 245, dtype=np.float64)
        for sl in ls.ordered():
            if sl.blend == "multiply":
                sa = sl.alpha[..., None].astype(np.float64) / 255.0
                k = 1.0 - sa + sa * (sl.rgba[..., :3].astype(np.float64) / 255.0)
                sh_white *= k
        sh_vis = np.clip(np.rint(sh_white), 0, 255).astype(np.uint8)

        fgs = [l for l in ls.ordered() if l.blend == "normal" and l.role != "background"]
        hid_map = ls.hidden_masks()
        most_occ = max(fgs, key=lambda l: (int(hid_map[l.name].sum()), int((l.alpha > 0).sum())))
        chk = _checkerboard(ls.height, ls.width, 16)
        amodal_vis = _over_rgb(most_occ.rgba, chk)

        occ_px = int(hid_map[most_occ.name].sum())
        if occ_px > 400:
            best_reveals.append((occ_px, c, most_occ.name))

        resample = Image.Resampling.NEAREST if c["style"] == "pixel_art" else Image.Resampling.LANCZOS
        for pi, arr in enumerate((src_rgb, bg_rgb, sh_vis, amodal_vis)):
            pim = Image.fromarray(arr, "RGB")
            scale = min(thumb_w / pim.width, thumb_h / pim.height)
            nw, nh = max(1, round(pim.width * scale)), max(1, round(pim.height * scale))
            tile = Image.new("RGB", (thumb_w, thumb_h), (34, 36, 44))
            tile.paste(pim.resize((nw, nh), resample), ((thumb_w - nw) // 2, (thumb_h - nh) // 2))
            sheet.paste(tile, (gx + pi * (thumb_w + 4), gy + 15))

    sheet_path = out_dir / "subjects_contact_sheet.png"
    sheet.save(sheet_path, compress_level=6)

    # 2. Full-resolution 1:1 native pixel crops around hidden regions across diverse styles/groups
    best_reveals.sort(key=lambda t: -t[0])
    seen_styles = set()
    picks = []
    for occ_px, c, lname in best_reveals:
        key = (c["style"], c["props"]["group"])
        if c["style"] not in seen_styles or len(picks) < 12:
            if key not in {(p[1]["style"], p[1]["props"]["group"]) for p in picks}:
                picks.append((occ_px, c, lname))
                seen_styles.add(c["style"])
        if len(picks) >= 12:
            break

    crop_sz = 256
    c_w = 4 * (crop_sz + 6) + 20
    c_h = max(1, len(picks)) * (crop_sz + 28) + 42
    crops_im = Image.new("RGB", (c_w, c_h), (20, 22, 28))
    cdraw = ImageDraw.Draw(crops_im)
    cdraw.text(
        (12, 10),
        "layer_subjects 1:1 FULL-RESOLUTION occlusion reveals (256x256 native px: composite | amodal_layer | hidden_mask | clean_bg)",
        fill=(242, 244, 248),
        font=font,
    )

    for ri, (occ_px, c, lname) in enumerate(picks):
        ls = layerset.load(set_dir / c["files"]["layerset"])
        with Image.open(set_dir / c["image"]) as im:
            src_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        layer = ls.get(lname)
        hid = ls.hidden_masks()[lname]
        ys, xs = np.nonzero(hid)
        cy = int(ys.mean()) if len(ys) else ls.height // 2
        cx = int(xs.mean()) if len(xs) else ls.width // 2
        x0 = int(np.clip(cx - crop_sz // 2, 0, ls.width - crop_sz))
        y0 = int(np.clip(cy - crop_sz // 2, 0, ls.height - crop_sz))

        chk = _checkerboard(crop_sz, crop_sz, 16)
        amodal_crop = _over_rgb(layer.rgba[y0:y0 + crop_sz, x0:x0 + crop_sz], chk)
        # Highlight hidden mask in warm amber over visible alpha grey
        h_vis = np.zeros((crop_sz, crop_sz, 3), dtype=np.uint8)
        la_c = layer.alpha[y0:y0 + crop_sz, x0:x0 + crop_sz] > 0
        hi_c = hid[y0:y0 + crop_sz, x0:x0 + crop_sz]
        h_vis[la_c] = (95, 110, 130)
        h_vis[hi_c] = (245, 165, 55)
        bg_crop = ls.get("background").rgba[y0:y0 + crop_sz, x0:x0 + crop_sz, :3]

        ry = 34 + ri * (crop_sz + 28)
        ex = layer.extra or {}
        cdraw.text(
            (12, ry),
            f"{c['id']} -> {lname} ({ex.get('plain_name')} / {ex.get('category')} / {c['style']}) "
            f"hidden={occ_px}px @ [{x0}:{x0+crop_sz},{y0}:{y0+crop_sz}]",
            fill=(224, 232, 244),
            font=font,
        )
        for pi, arr in enumerate((src_rgb[y0:y0 + crop_sz, x0:x0 + crop_sz], amodal_crop, h_vis, bg_crop)):
            crops_im.paste(Image.fromarray(arr, "RGB"), (12 + pi * (crop_sz + 6), ry + 15))

    crops_path = out_dir / "subjects_amodal_1to1.png"
    crops_im.save(crops_path, compress_level=6)
    return {
        "contact_sheet": str(sheet_path),
        "amodal_crops_1to1": str(crops_path),
        "scenes_shown": len(cases),
    }


# ---------------------------------------------------------------- EXISTING CPU BASELINES (LAYERFIND, LAYERORDER, LAYERFILL)

def _cpu_discover_rows(src_rgba: np.ndarray) -> list[dict]:
    """Existing CPU element-discovery baseline: `cutout.cpu_raw_alpha(engine='flat')` + `layer_discover._saliency_rows`."""
    import cutout
    import layer_discover

    raw_a, _ = cutout.cpu_raw_alpha(src_rgba, engine="flat")
    rows: list[dict] = []
    layer_discover._saliency_rows(rows, raw_a, raw_a > 0.5)
    layer_discover._unique_names(rows)
    return rows


def _capped_cpu_workers(requested: int | None = None) -> int:
    import datetime
    import capacity

    hour = datetime.datetime.now().hour
    cap = 8 if (hour >= 23 or hour < 7) else 12
    base = cap if requested is None or requested <= 0 else requested
    return min(int(base), cap, capacity.threads(cap))


def _init_baseline_worker() -> None:
    import os

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _eval_single_case_cpu(args: tuple[str, dict, list[str], list[tuple[str, str]], bool]) -> dict:
    set_dir_str, c, order_variants, fill_cpu_runs, has_animal_arg = args
    set_dir = Path(set_dir_str)

    import layer_build
    import layer_fill
    import layer_scoring
    from layerfill import suite as fill_suite
    from layerfind import suite as find_suite
    from layerorder import suite as order_suite

    truth = layerset.load(set_dir / c["files"]["layerset"])
    with Image.open(set_dir / c["image"]) as im:
        src = np.asarray(im.convert("RGBA"), dtype=np.uint8)
    hid_masks = truth.hidden_masks()
    obj_meta = {o["name"]: o for o in c["props"]["objects"]}

    # ---- 1. layerfind CPU baseline ----
    cpu_rows = _cpu_discover_rows(src)
    if has_animal_arg:
        fm = find_suite.score(truth, cpu_rows, animal=("animal" in c.get("tags", [])))
    else:
        fm = find_suite.score(truth, cpu_rows)
    f_pass = all(
        (fm[k] >= lim if op == ">=" else fm[k] <= lim)
        for k, (op, lim) in find_suite.LIMITS.items()
        if k in fm
    )
    find_scene = {
        "id": c["id"],
        "pass": f_pass,
        "found_share": fm["found_share"],
        "mask_iou_min": fm["mask_iou_min"],
        "rows": fm["rows"],
    }
    find_cat_recs: list[tuple[str, dict]] = []
    find_hid_recs: list[tuple[str, dict]] = []
    for lname, iou in fm["targets"].items():
        om = obj_meta.get(lname, {})
        cat = om.get("category", "object")
        hb = hidden_bucket(int(hid_masks[lname].sum()))
        rec = {"iou": iou, "found_50": iou >= 0.5, "usable_85": iou >= 0.85}
        find_cat_recs.append((cat, rec))
        find_hid_recs.append((hb, rec))

    # ---- 2. layerorder CPU baselines ----
    in_rows = order_suite.input_rows(truth)
    tg = order_suite.targets(truth)
    order_out: dict[str, dict] = {}
    for ov_name in order_variants:
        if ov_name in ("colour_order", "both_order"):
            pred_order_ls, _ = layer_build.assemble(src, in_rows, depth=None, cue=ov_name.split("_")[0], strata=True)
        else:
            pred_order_ls, _ = layer_build.assemble(src, in_rows, depth=None)
        p_vis = pred_order_ls.visible_masks()
        merged_vis = {}
        pred_names = []
        for la in pred_order_ls.ordered():
            if la.name != "background":
                ename = (la.extra or {}).get("stratum_of") or la.name
                merged_vis[ename] = merged_vis.get(ename, 0) + np.asarray(p_vis[la.name])
                if ename not in pred_names:
                    pred_names.append(ename)
        om_score = order_suite.score(truth, pred_names, merged_vis)
        o_pass = all(
            (om_score[k] >= lim if op == ">=" else om_score[k] <= lim)
            for k, (op, lim) in order_suite.LIMITS.items()
        )
        o_scene = {
            "id": c["id"],
            "pass": o_pass,
            "z_order": om_score["z_order"],
            "contested_share": om_score["contested_share"],
            "contested_px": om_score["contested_px"],
        }
        o_cat_recs: list[tuple[str, dict]] = []
        o_hid_recs: list[tuple[str, dict]] = []
        pos = {n: i for i, n in enumerate(pred_names)}
        for idx_a, (na, _, aa, va) in enumerate(tg):
            om_a = obj_meta.get(na, {})
            cat = om_a.get("category", "object")
            hb = hidden_bucket(int(hid_masks[na].sum()))
            pair_good = pair_tot = 0.0
            for idx_b, (nb, _, ab, _) in enumerate(tg):
                if idx_a == idx_b:
                    continue
                shared = float(((aa > 0) & (ab > 0)).sum())
                if shared < order_suite.MIN_SHARED:
                    continue
                pair_tot += shared
                true_before = idx_a < idx_b
                pred_before = (na in pos and nb in pos and pos[na] < pos[nb])
                if true_before == pred_before:
                    pair_good += shared
            pv_a = merged_vis.get(na, np.zeros_like(va))
            vis_iou = float(np.minimum(pv_a, va).sum() / max(1e-9, np.maximum(pv_a, va).sum())) if va.sum() > 0 else 1.0
            orec = {
                "pair_order_acc": (pair_good / pair_tot) if pair_tot > 0 else None,
                "has_overlap": pair_tot > 0,
                "visible_iou": vis_iou,
            }
            o_cat_recs.append((cat, orec))
            o_hid_recs.append((hb, orec))
        order_out[ov_name] = {"scene": o_scene, "cat": o_cat_recs, "hid": o_hid_recs}

    # ---- 3. layerfill CPU baselines ----
    fill_out: dict[str, dict] = {}
    comp_rgba = truth.composite()
    for extent, method in fill_cpu_runs:
        vname = f"{extent}_{method}"
        start = layer_fill.strip_hidden(truth, keep_extent=(extent == "given"))
        pred_f, _ = layer_fill.fill_layers(start, method=method, extent=extent)
        layer_cleanup.restore_exact(pred_f, comp_rgba)
        f_res = fill_suite._result(truth, pred_f)
        f_checks = f_res["checks"]
        v_pass = all(
            (ck["value"] <= ck["limit"] if ck["op"] == "<=" else ck["value"] >= ck["limit"])
            for ck in f_checks
        )
        f_scene = {"id": c["id"], "pass": v_pass, **f_res["metrics"]}
        f_cat_recs: list[tuple[str, dict]] = []
        f_hid_recs: list[tuple[str, dict]] = []
        for t_layer in truth.ordered():
            if t_layer.blend != "normal":
                continue
            h_mask = hid_masks[t_layer.name]
            h_px = int(h_mask.sum())
            if h_px < layer_scoring.MIN_HIDDEN:
                continue
            cat = (t_layer.extra or {}).get("category", "scenery" if t_layer.role == "background" else "object")
            hb = hidden_bucket(h_px)
            p_layer = pred_f.get(t_layer.name)
            filled = h_mask & (p_layer.alpha.astype(np.int32) * 2 >= t_layer.alpha.astype(np.int32))
            cov = float(filled.sum()) / h_px
            sel = h_mask & (p_layer.alpha > 0)
            if sel.any():
                de_vals = colour.delta_e(
                    colour.srgb_to_lab(p_layer.rgba[sel, :3], scale="byte"),
                    colour.srgb_to_lab(t_layer.rgba[sel, :3], scale="byte"),
                )
                h_de = float(de_vals.mean())
            else:
                h_de = 100.0
            frec = {
                "hidden_pixels": h_px,
                "hidden_coverage": cov,
                "hidden_de": h_de,
                "pass_layer": (cov >= 0.95) and (h_de <= 8.0),
            }
            f_cat_recs.append((cat, frec))
            f_hid_recs.append((hb, frec))
        fill_out[vname] = {"scene": f_scene, "cat": f_cat_recs, "hid": f_hid_recs}

    return {
        "find_scene": find_scene,
        "find_cat": find_cat_recs,
        "find_hid": find_hid_recs,
        "order": order_out,
        "fill": fill_out,
    }


def run_cpu_baselines(manifest_path: Path, *, workers: int | None = None) -> dict:
    """Run existing CPU baselines for `layerfind`, `layerorder`, and `layerfill`; aggregate by category & hidden size."""
    from concurrent.futures import ProcessPoolExecutor
    import inspect
    import layer_build
    from layerfill import suite as fill_suite
    from layerfind import suite as find_suite

    manifest_path = Path(manifest_path)
    set_dir = manifest_path.parent
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = doc["cases"]

    has_animal_arg = "animal" in inspect.signature(find_suite.score).parameters

    find_scenes = []
    find_by_cat: dict[str, list[dict]] = {}
    find_by_hid: dict[str, list[dict]] = {}

    order_variants = ["segment_order", "colour_order", "both_order"]
    order_scenes: dict[str, list[dict]] = {v: [] for v in order_variants}
    order_by_cat: dict[str, dict[str, list[dict]]] = {v: {} for v in order_variants}
    order_by_hid: dict[str, dict[str, list[dict]]] = {v: {} for v in order_variants}

    fill_cpu_runs = list(fill_suite.CPU_RUNS)
    fill_variants = [f"{ext}_{m}" for ext, m in fill_cpu_runs]
    fill_scenes: dict[str, list[dict]] = {v: [] for v in fill_variants}
    fill_by_cat: dict[str, dict[str, list[dict]]] = {v: {} for v in fill_variants}
    fill_by_hid: dict[str, dict[str, list[dict]]] = {v: {} for v in fill_variants}

    tasks = [(str(set_dir), c, order_variants, fill_cpu_runs, has_animal_arg) for c in cases]
    n_workers = min(len(tasks), _capped_cpu_workers(workers))
    if n_workers <= 1:
        case_results = [_eval_single_case_cpu(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_baseline_worker) as pool:
            case_results = list(pool.map(_eval_single_case_cpu, tasks))

    for res in case_results:
        find_scenes.append(res["find_scene"])
        for cat, rec in res["find_cat"]:
            find_by_cat.setdefault(cat, []).append(rec)
        for hb, rec in res["find_hid"]:
            find_by_hid.setdefault(hb, []).append(rec)

        for ov_name, odata in res["order"].items():
            order_scenes[ov_name].append(odata["scene"])
            for cat, rec in odata["cat"]:
                order_by_cat[ov_name].setdefault(cat, []).append(rec)
            for hb, rec in odata["hid"]:
                order_by_hid[ov_name].setdefault(hb, []).append(rec)

        for vname, fdata in res["fill"].items():
            fill_scenes[vname].append(fdata["scene"])
            for cat, rec in fdata["cat"]:
                fill_by_cat[vname].setdefault(cat, []).append(rec)
            for hb, rec in fdata["hid"]:
                fill_by_hid[vname].setdefault(hb, []).append(rec)

    def _agg_find(groups: dict[str, list[dict]]) -> dict:
        out = {}
        for k, rows in sorted(groups.items()):
            out[k] = {
                "n": len(rows),
                "found_50_rate": round(sum(r["found_50"] for r in rows) / max(1, len(rows)), 4),
                "usable_85_rate": round(sum(r["usable_85"] for r in rows) / max(1, len(rows)), 4),
                "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4),
            }
        return out

    def _agg_order(groups: dict[str, list[dict]]) -> dict:
        out = {}
        for k, rows in sorted(groups.items()):
            ov = [r["pair_order_acc"] for r in rows if r["pair_order_acc"] is not None]
            out[k] = {
                "n": len(rows),
                "overlapping_n": len(ov),
                "mean_pair_z_order": round(float(np.mean(ov)), 4) if ov else 1.0,
                "mean_visible_iou": round(float(np.mean([r["visible_iou"] for r in rows])), 4),
            }
        return out

    def _agg_fill(groups: dict[str, list[dict]]) -> dict:
        out = {}
        for k, rows in sorted(groups.items()):
            out[k] = {
                "n": len(rows),
                "layer_pass_rate": round(sum(r["pass_layer"] for r in rows) / max(1, len(rows)), 4),
                "mean_hidden_coverage": round(float(np.mean([r["hidden_coverage"] for r in rows])), 4),
                "mean_hidden_de": round(float(np.mean([r["hidden_de"] for r in rows])), 3),
            }
        return out

    fill_summary = {}
    for vname in fill_variants:
        srows = fill_scenes[vname]
        det = [r["hidden_detail"] for r in srows if r.get("hidden_detail") is not None]
        extra_faults = {}
        for fk in ("invented_share", "surround_de", "occluder_leak", "box_edges"):
            if srows and fk in srows[0]:
                extra_faults[f"mean_{fk}"] = round(float(np.mean([r[fk] for r in srows])), 4)
        fill_summary[vname] = {
            "scenes": len(srows),
            "scene_pass_rate": round(sum(r["pass"] for r in srows) / max(1, len(srows)), 4),
            "mean_hidden_coverage_min": round(float(np.mean([r["hidden_coverage_min"] for r in srows])), 4),
            "mean_hidden_de": round(float(np.mean([r["hidden_de"] for r in srows])), 3),
            "mean_seam_de": round(float(np.mean([r["seam_de"] for r in srows])), 3),
            "max_recomposite_max": int(max((r["recomposite_max"] for r in srows), default=0)),
            "median_hidden_detail": round(float(np.median(det)), 3) if det else None,
            **extra_faults,
            "by_category": _agg_fill(fill_by_cat[vname]),
            "by_hidden_size": _agg_fill(fill_by_hid[vname]),
        }

    order_summary = {}
    for ov_name in order_variants:
        orows = order_scenes[ov_name]
        order_summary[ov_name] = {
            "scenes": len(orows),
            "scene_pass_rate": round(sum(r["pass"] for r in orows) / max(1, len(orows)), 4),
            "mean_z_order": round(float(np.mean([r["z_order"] for r in orows])), 4),
            "mean_contested_share": round(float(np.mean([r["contested_share"] for r in orows])), 4),
            "by_category": _agg_order(order_by_cat[ov_name]),
            "by_hidden_size": _agg_order(order_by_hid[ov_name]),
        }

    return {
        "cases": len(cases),
        "layerfind_cpu_flat_saliency": {
            "scenes": len(find_scenes),
            "scene_pass_rate": round(sum(r["pass"] for r in find_scenes) / max(1, len(find_scenes)), 4),
            "mean_found_share": round(float(np.mean([r["found_share"] for r in find_scenes])), 4),
            "mean_mask_iou_min": round(float(np.mean([r["mask_iou_min"] for r in find_scenes])), 4),
            "by_category": _agg_find(find_by_cat),
            "by_hidden_size": _agg_find(find_by_hid),
        },
        "layerorder_cpu_segment_order": order_summary["segment_order"],
        "layerorder_cpu": order_summary,
        "layerfill_cpu": fill_summary,
    }
