"""Runtime execution for the `segment` building block (block 4)."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

import segment
from step_measure import environment
from vid2sheet import png_sequence


def _run_tracking(step, source: Path, dest: Path, normalized: list[dict], support: dict) -> Path:
    paths = png_sequence(source) if source.is_dir() else [source]
    if not paths:
        raise ValueError(f"no PNG frames found in {source}")
    sizes = set()
    for p in paths:
        with Image.open(p) as im:
            sizes.add(im.size)
    if len(sizes) != 1:
        raise ValueError("tracking requires equal-size PNG frames")
    w, h = next(iter(sizes))

    engine = step.get("engine", segment.DEFAULT_ENGINE)
    sam2_variant = step.get("sam2_variant", "large")
    device = step.get("device", "auto")

    # Resolve frame-0 boxes: directly from part `box`, else grounded on frame 0 via the requested engine.
    boxes_by_id: dict[str, list[float]] = {}
    need_grounding = [p for p in normalized if p.get("box") is None]
    for p in normalized:
        if p.get("box") is not None:
            b = p["box"]
            if b[2] > w or b[3] > h:
                raise ValueError(f"part {p['id']!r} box {b} outside frame {[w, h]}")
            boxes_by_id[p["id"]] = b

    if need_grounding:
        ground_parts = {}
        for p in need_grounding:
            gspec: dict = {"phrases": p["phrases"], "expand_phrases": False}
            if p.get("points"):
                gspec["points"] = p["points"]
            if p.get("negative_points"):
                gspec["negative_points"] = p["negative_points"]
            if p.get("negative_boxes"):
                gspec["negative_boxes"] = p["negative_boxes"]
            if p.get("side") and p["side"] != "center":
                gspec["side"] = p["side"]
            ground_parts[p["id"]] = gspec
        with tempfile.TemporaryDirectory(dir=dest) as tmp0:
            rep0 = segment.segment_image(
                paths[0],
                tmp0,
                parts=ground_parts,
                engine=engine,
                threshold=float(step.get("threshold", segment.DEFAULT_THRESHOLD)),
                min_threshold=float(step.get("min_threshold", segment.DEFAULT_MIN_THRESHOLD)),
                sam2_variant=sam2_variant,
                dino_variant=step.get("dino_variant", "mm_large"),
                device=device,
            )
            for pr in rep0["parts"]:
                if pr["found"] and pr.get("box"):
                    boxes_by_id[pr["name"]] = [float(v) for v in pr["box"]]

    active_parts = [p for p in normalized if p["id"] in boxes_by_id]
    if not active_parts:
        missing = ", ".join(
            f"{p['id']!r} ({', '.join(repr(ph) for ph in (p.get('phrases') or [p['id']]))})"
            for p in need_grounding
        ) or ", ".join(repr(p["id"]) for p in normalized)
        min_thr = float(step.get("min_threshold", segment.DEFAULT_MIN_THRESHOLD))
        raise ValueError(
            f"no valid first-frame boxes found to track for {missing} on {paths[0].name} "
            f"(engine={engine!r}, min_threshold={min_thr}): "
            "supply a first-frame 'box': [x0, y0, x1, y1] or 'points': [[x, y], ...] in pixels on the part, "
            "adjust the query words or lower 'min_threshold', or pass a mask image or directory instead"
        )

    ordered_boxes = [boxes_by_id[p["id"]] for p in active_parts]
    py = segment.ml_python()
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(Path(segment.__file__).resolve().parent)!r})\n"
        "import segment\n"
        "segment._ensure_ml_sys_path()\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text())\n"
        "frames = segment.track_frames_in_process(cfg['paths'], cfg['boxes'], segmenter=cfg['variant'], device=cfg['device'])\n"
        "out = Path(cfg['dest'])\n"
        "(out / 'masks').mkdir(parents=True, exist_ok=True)\n"
        "meta = []\n"
        "for fi, fmasks in enumerate(frames):\n"
        "    row = {}\n"
        "    for name, im in zip(cfg['names'], fmasks):\n"
        "        leaf = f'masks/{name}-{fi:04d}.png'\n"
        "        im.save(out / leaf)\n"
        "        if fi == 0:\n"
        "            im.save(out / f'masks/{name}.png')\n"
        "        row[name] = {'mask': leaf, 'bounds': im.getbbox()}\n"
        "    meta.append(row)\n"
        "Path(sys.argv[2]).write_text(json.dumps(meta))\n"
    )
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        cfg_file = Path(scratch) / "track_in.json"
        out_file = Path(scratch) / "track_out.json"
        cfg_file.write_text(json.dumps({
            "paths": [str(p) for p in paths],
            "boxes": ordered_boxes,
            "names": [p["id"] for p in active_parts],
            "variant": sam2_variant,
            "device": "cpu" if device in ("auto", "cpu") else "cuda",
            "dest": str(dest),
        }))
        import gpu_cards
        subprocess.run([str(py), "-I", "-c", script, str(cfg_file), str(out_file)], check=True,
                       env=environment(gpu_cards.small_card_env(segment._worker_env(), device=device)))
        frames_meta = json.loads(out_file.read_text())

    label_img = np.zeros((h, w), dtype=np.uint8)
    parts_out = []
    for idx, p in enumerate(active_parts, start=1):
        m0_path = dest / f"masks/{p['id']}.png"
        m0 = np.asarray(Image.open(m0_path).convert("L"), dtype=np.uint8) >= 128
        label_img[m0] = idx
        ys, xs = np.nonzero(m0)
        area_px = int(m0.sum())
        parts_out.append({
            "name": p["id"],
            "found": bool(area_px > 0),
            "mask": f"masks/{p['id']}.png",
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None,
            "area_px": area_px,
            "area_share": round(area_px / max(1, w * h), 6),
            "layer": idx - 1,
            "confidence": 0.9,
            "method": f"track_sam2_{sam2_variant}",
        })
    Image.fromarray(label_img).save(dest / "labels.png")
    with Image.open(paths[0]) as first_im:
        first_rgb = np.asarray(first_im.convert("RGB"), dtype=np.uint8)
    segment.render_label_preview(label_img, first_rgb).save(dest / "preview.png")
    (dest / "tracks.json").write_text(json.dumps({"size": [w, h], "frames": frames_meta}, indent=2) + "\n")
    report = {
        "schema": "artpipe.segment/1",
        "image": str(source),
        "size": [w, h],
        "frames": len(paths),
        "engine": engine,
        "sam2_variant": sam2_variant,
        "parts_requested": len(normalized),
        "parts_found": sum(1 for r in parts_out if r["found"]),
        "layer_order": [r["name"] for r in parts_out if r["found"]],
        "overlaps": [],
        "parts": parts_out,
        "unnamed": [],
    }
    target = dest / "parts.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    (dest / "inputs.json").write_text(json.dumps({
        "block": "segment",
        "engine": engine,
        "sam2_variant": sam2_variant,
        "track": True,
        "support": support,
    }, indent=2) + "\n")
    return target


def run(step, dest, resolve, render):
    del render
    source = resolve(step["input"])
    parts_raw = step.get("parts")
    vocab_raw = step.get("vocabulary")
    normalized = segment.normalize_parts(parts_raw, vocab_raw)
    engine = step.get("engine", segment.DEFAULT_ENGINE)
    mask_mode = step.get("mask_mode", "hard")
    tracking = bool(step.get("track", False)) or source.is_dir()

    support = segment.check_engine_support(
        engine,
        normalized,
        has_vocabulary=vocab_raw is not None,
        tracking=tracking,
        mask_mode=mask_mode,
    )
    if not support["ok"]:
        raise ValueError(json.dumps(support, separators=(",", ":")))

    if tracking and any("member" in part for part in normalized):
        raise ValueError(segment.JOINED_STILL)
    if tracking:
        return _run_tracking(step, source, dest, normalized, support)

    entry = {
        "image": str(source),
        "out": str(dest),
        "yaw": float(step.get("yaw", 0.0)),
    }
    if parts_raw is not None:
        entry["parts"] = parts_raw
    if vocab_raw is not None:
        entry["vocabulary"] = vocab_raw
    if step.get("depth") is not None:
        entry["depth"] = str(resolve(step["depth"]))

    docs, metrics = segment.segment_batch(
        [entry],
        engine=engine,
        threshold=float(step.get("threshold", segment.DEFAULT_THRESHOLD)),
        min_threshold=float(step.get("min_threshold", segment.DEFAULT_MIN_THRESHOLD)),
        mask_threshold=float(step.get("mask_threshold", segment.DEFAULT_MASK_THRESHOLD)),
        mask_mode=mask_mode,
        overlap=step.get("overlap", "over_under"),
        clip_foreground=step.get("clip_foreground", "auto"),
        feather=int(step.get("feather", 0)),
        find_unnamed=bool(step.get("unnamed", False)),
        instances=bool(step.get("instances", False)),
        min_unnamed_share=float(step.get("min_unnamed_share", 0.01)),
        device=step.get("device", "auto"),
        priority=int(os.environ.get("ARTPIPE_GPU_PRIORITY", segment.DEFAULT_PRIORITY)),
        sam2_variant=step.get("sam2_variant", "large"),
        dino_variant=step.get("dino_variant", "mm_large"),
        return_metrics=True,
    )
    report = docs[0]
    report["runtime"] = metrics
    target = dest / "parts.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    (dest / "inputs.json").write_text(json.dumps({
        "block": "segment",
        "input": str(source),
        "engine": engine,
        "sam2_variant": step.get("sam2_variant", "large"),
        "dino_variant": step.get("dino_variant", "mm_large"),
        "mask_mode": mask_mode,
        "overlap": step.get("overlap", "over_under"),
        "clip_foreground": step.get("clip_foreground", "auto"),
        "support": support,
    }, indent=2) + "\n")
    if missing := not_found(parts_raw, report, engine):
        raise ValueError(missing)
    return target


def not_found(parts, report, engine):
    """What to try when a part that promised its own mask file was not found, else None."""
    lost = [row["name"] for row in report.get("parts", ()) if not row["mask"] and not row.get("things")]    # fully covered parts keep their empty mask
    if not isinstance(parts, dict):      # a list or vocabulary may come back shorter
        lost = []
    apart = [(row["name"], thing) for row in report.get("parts", ()) for thing in row.get("things") or () if thing["belongs"]]
    missing = [(name, thing["thing"]) for name, thing in apart if not thing["found"]]
    covered = [row["name"] for row in report.get("parts", ()) if row.get("things") and not row["mask"]]
    if not lost and not missing and not covered:
        return None
    notes = []
    if missing:
        there = [f"'{thing['thing']}'" for name, thing in apart if thing["found"]]
        named = ", ".join(f"'{thing}' of {name}" for name, thing in missing)
        notes.append(f"{engine} did not find {named}; it found {', '.join(there) or 'none of the others'}. Give that thing its own box, "
                     f'such as {{"prompt": "{missing[0][1]}", "box": [x0,y0,x1,y1]}}, or points, or say it in other words. Take it out of `things` '
                     "if the picture does not show it.")
    if gone := [name for name in covered if name not in {of for of, _ in missing}]:
        notes.append(f"Nothing is left of {', '.join(gone)}: what `without` names covers it. Name less there.")
    if lost:
        def words(name):
            spec = parts.get(name)
            said = spec if isinstance(spec, str) else (spec or {}).get("prompt") or (spec or {}).get("phrases")
            said = said[0] if isinstance(said, (list, tuple)) and said else said
            return f"{name} ('{said}')" if said and said != name else name

        other = "vlmsam" if engine == segment.DEFAULT_ENGINE else segment.DEFAULT_ENGINE
        notes.append(f"{engine} did not find {', '.join(map(words, lost))}; it found {report['parts_found']} of "
                     f"{report['parts_requested']} parts. Try other words for it, give it a box [x0,y0,x1,y1] or points, or set "
                     f"engine={other}. Remove the part if the picture does not show it. The masks found so far are in this step's folder.")
    return " ".join(notes)


def warnings(step, dest):
    """What a caller may have named that did not get into the outline."""
    try:
        report = json.loads((Path(dest) / "parts.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    said, parts = [], step.get("parts") if isinstance(step.get("parts"), dict) else {}
    for row in report.get("parts", ()):
        spec, used = parts.get(row["name"]), row.get("phrase")
        for thing in row.get("things") or ():
            if not thing["belongs"] and not thing["found"]:
                said.append(f"{row['name']}: '{thing['thing']}' was to be left out and was not found, so nothing was taken away for it.")
            elif thing.get("behind"):
                said.append(f"{row['name']}: '{thing['thing']}' covers most of {', '.join(repr(w) for w in thing['behind'])}, so it took nothing "
                            "from there. If both names found the same thing, give each its own `box`, or `within` for the part of the picture. "
                            'If it truly lies in front of it, give it "in_front": true.')
            elif thing.get("larger_than"):
                said.append(f"{row['name']}: '{thing['thing']}' overlaps {', '.join(repr(w) for w in thing['larger_than'])} but is larger, "
                            'so it took nothing from there. If it lies in front, say so: {"prompt": "' + thing["thing"] + '", "in_front": true}.')
            elif not thing["belongs"] and not thing["taken_px"]:
                said.append(f"{row['name']}: '{thing['thing']}' was found but does not touch the outline.")
        if not used or row.get("things"):
            continue
        phrases = spec if isinstance(spec, list) else spec.get("phrases") if isinstance(spec, dict) else None
        words = [spec] if isinstance(spec, str) else [spec.get("prompt")] if isinstance(spec, dict) and not phrases else phrases or []
        words = [w for w in words if isinstance(w, str)]
        rest = [w for w in words if used.lower() not in w.lower()] if len(words) > 1 else [
            w for w in words if len(used) < len(w) and any(f" {j} " in w.lower() and f" {j} " not in used.lower() for j in ("with", "and"))]
        if rest:
            things = json.dumps({row["name"]: {"things": words}}, ensure_ascii=False)
            said.append(f"{row['name']}: the outline is that of '{used}' alone. {', '.join(repr(w) for w in rest)} counted as other words "
                        f"for the same thing. If they are things of their own, name each: parts={things}"
                        if len(words) > 1 else
                        f"{row['name']}: '{words[0]}' was found only as '{used}'. If the rest is a thing of its own, name each one in `things`.")
    return said


def measure(step, path):
    del step
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    found = int(report.get("parts_found", 0))
    return {
        "has_parts": found >= 1 or int(report.get("parts_requested", 0)) == 0,
        "parts_found": found,
    }
