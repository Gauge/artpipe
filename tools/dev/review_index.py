"""Incremental, read-only inventory of Artpipe media and supporting evidence."""

from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean

import gallery
from paths import contained
import showcase

AREAS = {
    "2D": "image repair background character portrait prop texture illustration pose edit inpaint outpaint img2img upscale tile cutout loraprep materialset phototile trace layers damage inkpaint maskparts normalmap pixelize portraitset",
    "2.5D": "depth parallax diorama cardrig cutaway litscene stereorelief litsprite shadowproxy voxstack dirsprite impostor mapatlas videodepth",
    "3D": "mesh meshprep meshparts photoscan tile3d rig retarget branching camfit charfit charlook clothbake collision environment foliage fracture haircards lathe lod modular skybox splat terrain vat glbcheck glbpack multiview mechanism",
    "Animation": "atlas atlaspack animate vid2sheet video interpolate animmeta cutoutrig modsprite pairedanim secmotion sockettrack transition faceanim pixelanim flipbook dircheck animexport animqa assemble mocap motionlayer guidedvideo atlasmips",
    "VFX": "particles surfaceflow billboardfx scenewipe eventcues",
    "Audio": "audio sfx ambience isolate mixpreview sampleedit spatialsound videofoley wavcheck audiopack audioloop sfxvar uisound audioqa",
    "Voice": "voice voicefx cast dialoguebank lipsync transcriptalign",
    "Music": "music adaptive audio2midi symbolic",
    "UI": "icon accessibility fontatlas uikit screenlayout gauge pixelicon pathoverlay floatingvalues",
    "Writing": "writing copyreview subtitles",
    "Delivery": "colordeliver ktx2 presskit tpjson webimage releaseaudit lookreview provenance",
}
AREA = {k: area for area, kinds in AREAS.items() for k in kinds.split()}
AREA.update(autotile="2D", vfx3d="VFX", sfx_moss="Audio")
SOURCES = ("artpipe", "review", "battery", "validation")
CACHE = "data/artpipe/cache/review"
TYPES = {
    ext: name for name, exts in {
        "image": gallery.IMAGE_EXTS | {".svg", ".ico"},
        "audio": gallery.AUDIO_EXTS,
        "video": gallery.VIDEO_EXTS,
        "model": {".glb"},
        "midi": {".mid", ".midi"},
        "text": set(".json .jsonl .txt .md .vtt .srt .ttml .csv .po .yarn .tmj .ldtk .tmx .fnt .gd .tres .tscn .cube .xml .yaml .ink".split()),
        "file": set(".blend .zip .ktx2 .ora .ply .exr .tif .tiff .gltf .vrma".split()),
    }.items() for ext in exts
}


def uid(path):
    return hashlib.sha256(path.encode()).hexdigest()[:20]


def read_metadata(path):
    """Cache only fields used by the gallery, never whole jobs or prompt graphs."""
    data = gallery._read_json(path)
    if not isinstance(data, dict):
        return {}
    review = path.name == "review.json"
    job = data.get("job") or {}
    specs = {s["id"]: s for s in job.get("steps", []) if "id" in s}
    run = Path(data.get("manifest") or "").parent.name if review else data.get("id")
    steps = {}
    for row in (data.get("assets" if review else "steps") or []):
        sid = row.get("id")
        spec = specs.get(sid, {})
        kind = spec.get("kind") or row.get("kind") or (row.get("provenance") or {}).get("kind")
        if not kind or not sid:
            continue
        inputs = [v for v in (row.get("inputs") or {}).values() if isinstance(v, dict)]
        signature = [i.get("sha256") for i in inputs] + [spec.get("prompt"), spec.get("text")]
        steps[sid] = dict(kind=kind, seed=spec.get("seed", row.get("seed")),
                          primary=row.get("source") or (row.get("result") or {}).get("path"),
                          inputs=[i["path"] for i in inputs if i.get("path")] if kind == "flipbook" else [],
                          variant=uid(json.dumps(signature)) if any(signature) else run,
                          fps=spec.get("fps"), defects=row.get("defects") or "",
                          human=gallery.is_human_review(row.get("reviewed"), row.get("reviewer"),
                                                        human_reviewed=row.get("human_reviewed"),
                                                        reviewer_type=row.get("reviewer_type")))
    return dict(run=run or path.parent.name, steps=steps, case=data.get("case") or
                job.get("description") or job.get("name") or "", battery=job.get("name") == "battery")


def walk(folder, skip=(), gentle=lambda: None):
    """Avoid a second lstat per directory on the shared content mount."""
    gentle()
    try:
        with os.scandir(folder) as entries:
            dirs, files = [], []
            for e in entries:
                if e.name.startswith(".") or e.is_symlink():
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name not in skip and e.name not in {"scratch", "thumbs", "cache", "tmp"}:
                        dirs.append(e.name)
                elif e.is_file(follow_symlinks=False):
                    files.append(e.name)
    except OSError:
        return
    yield folder, files
    for name in sorted(dirs, reverse=True):
        yield from walk(folder / name, gentle=gentle)


def inventory(home, previous, publish=None, additions=False, gentle=lambda: None):
    """Reparse only changed manifests. Refresh filenames even in partial runs."""
    chunks = dict(previous) if additions else {}
    for source in SOURCES:
        base = home / "output" / source
        if base.resolve() != base:
            continue
        # On a warm launch, inspect new top-level runs first. The Refresh
        # button also reconciles edits and removals inside existing runs.
        skip = set()
        if additions:
            skip = {p.split("/")[2] for p in previous if p.startswith(f"output/{source}/")}
        for parent, leaves in walk(base, skip, gentle):
            key = parent.relative_to(home).as_posix()
            meta = next((parent / n for n in ("manifest.json", "review.json") if n in leaves), None)
            files = sorted(n for n in leaves if not n.startswith(".") and Path(n).suffix.lower() in TYPES
                           and n not in {"manifest.json", "review.json"} and not n.endswith(".api.json"))
            if not meta and not files:
                continue
            old = previous.get(key, {})
            try:
                stamp = meta.stat().st_mtime_ns if meta else None
                if old and old["stamp"] == stamp and old["files"] == files:
                    chunks[key] = old
                    continue
                record = read_metadata(meta) if meta else {}
            except (OSError, AttributeError, KeyError, TypeError, ValueError):
                continue
            chunks[key] = dict(files=files, stamp=stamp, meta=record)
            if publish and len(chunks) in (24, 256, 1024):
                publish(chunks)
    return chunks


def annotations(home):
    audit = home / "data/artpipe/tmp/purpose-audit.md"
    values = {}
    if audit.is_file():
        values = dict(re.findall(r"<td>([\w-]+)</td><td>[^<]+</td><td>(high|medium|low)</td>",
                                 audit.read_text(encoding="utf8")))
    scores = defaultdict(list)
    cases = {}
    ratings = home / "output/battery/ratings.csv"
    if ratings.is_file():
        with ratings.open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    score = float(row["mean"])
                    if 1 <= score <= 5:
                        scores[row["kind"]].append(score)
                        cases[row["source"]] = row
                except (KeyError, TypeError, ValueError):
                    continue
    return values, {k: round(mean(v), 2) for k, v in scores.items()}, cases


def slice_runs(home):
    runs = set()
    folder = home / "output/validation/e2e-slice"
    for path in folder.glob("*"):
        if path.suffix in {".status", ".run", ".bundle", ".recover"} and path.resolve() == path:
            runs.update(re.findall(r"output/artpipe/([\w-]+)/", path.read_text(errors="replace")))
    return runs


def guess(path, known):
    for token in reversed(re.findall("[a-z][a-z0-9]+", path.lower())):
        for name in (token, token.removesuffix("s"), token.removesuffix("fix")):
            if name in known:
                return name
            if name in gallery.WORKFLOW_KIND_HINTS:
                return gallery.WORKFLOW_KIND_HINTS[name]
    return "evidence"


def build(home, chunks, partial=False):
    values, scores, cases = ({}, {}, {}) if partial else annotations(home)
    slice_ids = set() if partial else slice_runs(home)
    known = set(AREA) | values.keys()
    steps = {}
    reviews = {}
    for folder, chunk in chunks.items():
        meta = chunk["meta"]
        for sid, step in meta.get("steps", {}).items():
            steps[folder + "/" + sid] = (meta, step)
            if folder.startswith("output/review/"):
                reviews[meta["run"], sid] = step

    files = {folder + "/" + leaf for folder, chunk in chunks.items() for leaf in chunk["files"]}
    items = {}
    groups = defaultdict(list)
    by_run = {row["run"]: row["kind"] for row in cases.values()}
    for path in sorted(files):
        p = Path(path)
        _, source, *parts = p.parts
        folder = p.parent.as_posix()
        leaf = p.name
        if source == "validation" and (leaf in {"route.json", "doctor.json", "gpu.csv", "plan.json"}
                                       or "cli" in parts):
            continue
        root = next((f.as_posix() for f in p.parents if f.as_posix() in steps), None)
        meta, step = steps.get(root, ({}, {}))
        sid = Path(root).name if root else ""
        run = meta.get("run") or (parts[0] if len(parts) > 1 else p.stem.split(".")[0])
        if source == "review" and root:
            original = "output/artpipe/" + run + "/" + sid + path[len(root):]
            if original in files and step["kind"] == steps.get("output/artpipe/" + run + "/" + sid, ({}, {}))[1].get("kind"):
                continue
        raw_kind = step.get("kind") or (by_run.get(run) if source == "battery" else None) or guess(path, known)
        section = raw_kind if raw_kind in showcase.ALIAS_OF else None
        kind = showcase.ALIAS_OF.get(raw_kind, raw_kind)
        primary = step.get("primary") or ""
        case = cases.get(path, {})
        label = {"artpipe": "Run", "validation": "Validation", "review": "Review", "battery": "Battery"}[source]
        if run in slice_ids or "e2e-slice" in parts:
            label = "E2E"
        elif case or meta.get("battery"):
            label = "Battery"
        review = reviews.get((run, sid), {})
        item = dict(id=uid(path), path=path, run=run, kind=kind, section=section, source=label,
                    title=case.get("case") or meta.get("case") or sid or p.parent.name,
                    type=TYPES[p.suffix.lower()], seed=step.get("seed"),
                    primary=path == primary or leaf == Path(primary).name or bool(case),
                    context=case.get("note") or review.get("defects", ""),
                    human=review.get("human", False))
        if leaf == "flipbook.json" or leaf in {"atlas.png", "sheet.png"} and folder + "/atlas.json" in files:
            item["animation"] = True
        if leaf in {"pixels.png", "atlas.png"} and folder + "/25d.json" in files:
            item["animation"] = True
        if leaf == "sheet.png" and folder + "/animexport.json" in files:
            item["animation"] = True
        if leaf == "atlas.json" and folder + "/atlas-00.png" in files:
            item["animation"] = True
        if item["type"] == "image" and p.parent.name == "frames":
            frames = [n for n in chunks[folder]["files"] if Path(n).suffix.lower() in gallery.IMAGE_EXTS]
            if len(frames) > 1:
                if leaf != frames[0]:
                    continue
                item.update(animation=True, sequence=len(frames))
        if item["type"] == "midi":
            options = [p.stem + ".wav", "mix.wav", "render.wav"] + chunks[folder]["files"]
            item["wav"] = next((uid(folder + "/" + n) for n in options if n.endswith(".wav")
                                and folder + "/" + n in files), None)
        items[path] = item
        groups[kind, root or folder].append(item)

    # Choose one useful preview per step. Prefer distinct inputs over repeated seeds.
    selected = defaultdict(set)
    def priority(pair):
        row = pair[1][0]
        return bool(gallery.RUN_ID_RE.match(row["run"])), row["run"]

    for (kind, root), group in sorted(groups.items(), key=priority, reverse=True):
        step = steps.get(root, ({}, {}))[1]
        def rank(item):
            media = item["type"] in {"image", "video", "audio", "model", "midi"} or item.get("animation")
            return (bool(media), item["primary"], bool(item.get("animation")), item["type"] != "file")
        best = max(group, key=rank)
        source = best["source"]
        bucket = selected[kind, source]
        variant = step.get("variant") or root
        if source in {"Battery", "E2E"} or (len(bucket) < 4 and variant not in bucket):
            best["featured"] = True
            bucket.add(variant)
        for item in group:
            if item.get("animation"):
                item.update(inputs=step.get("inputs", []), fps=step.get("fps"))
    def merged_meta(k):
        if k not in showcase.MERGED:
            return dict(area=AREA.get(k, "Delivery"), value=values.get(k), score=scores.get(k))
        members = [k, *showcase.MERGED[k][2]]
        member_scores = [scores[m] for m in members if m in scores]
        rank = {"high": 3, "medium": 2, "low": 1}
        member_vals = [values[m] for m in members if m in values]
        best_val = max(member_vals, key=lambda v: rank.get(v, 0)) if member_vals else None
        sections = [{"kind": m, "title": m} for m in showcase.MERGED[k][2]
                    if any(i.get("section") == m for i in items.values())]
        return dict(area=AREA.get(k, "Delivery"), value=best_val,
                    score=round(mean(member_scores), 2) if member_scores else None,
                    title=showcase.MERGED[k][0], sections=sections)

    kinds = {k: merged_meta(k) for k, _ in groups}
    rows = sorted(items.values(), key=lambda i: (bool(i.get("featured")), bool(gallery.RUN_ID_RE.match(i["run"])),
                                                 i["run"], i["primary"]), reverse=True)
    return kinds, rows, {uid(p): p for p in files}


def refresh(home, previous, publish=None, additions=False, gentle=lambda: None):
    cache = contained(home, CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    chunks = inventory(home, previous, publish, additions, gentle)
    temp = cache / f"inventory-{os.getpid()}.tmp"
    temp.write_text(json.dumps(chunks), encoding="utf8")
    temp.replace(cache / "inventory.json")
    return chunks
