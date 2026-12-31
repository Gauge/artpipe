"""Showcase staleness check: compare each example's run time with the kind's last code change on main.

Read-only. Usage: python3 staleness.py REPO_CHECKOUT > staleness.json
"""
import collections
import datetime as dt
import hashlib
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HOME = Path(os.environ.get("ARTPIPE_HOME", Path(__file__).resolve().parents[3]))
REPO = Path(sys.argv[1])
CAP = REPO / "tools/artpipe/capabilities"
VISUAL = ["tools/artpipe/visual.py", "tools/artpipe/refine.py", "tools/artpipe/regions.py"]
EXTRA = {
    "character": VISUAL, "portrait": VISUAL, "icon": VISUAL, "prop": VISUAL, "texture": VISUAL,
    "background": VISUAL, "illustration": VISUAL, "pose": VISUAL + ["tools/artpipe/pose_lib.py", "tools/artpipe/steer.py"],
    "edit": VISUAL, "inpaint": VISUAL, "outpaint": VISUAL, "img2img": VISUAL, "upscale": VISUAL,
    "depth": ["tools/artpipe/spatial.py"], "tile": VISUAL, "accessibility": [],
    "mesh": ["tools/artpipe/mesh_scene.py", "tools/artpipe/mesh_quality.py", "tools/artpipe/mesh_physical.py", "tools/artpipe/mesh_plate.py", "tools/artpipe/mesh_subject.py"],
    "meshprep": ["tools/artpipe/meshprep_scene.py"], "rig": ["tools/artpipe/rigging.py", "tools/artpipe/rig_scene.py"],
    "retarget": ["tools/artpipe/retarget_scene.py", "tools/artpipe/retarget_skin.py"],
    "music": ["tools/artpipe/sound.py", "tools/artpipe/acestep.py", "tools/artpipe/music_grid.py"],
    "sfx": ["tools/artpipe/sound.py"], "voice": ["tools/artpipe/qvoice.py"],
    "particles": ["tools/artpipe/sprites.py"], "atlas": ["tools/artpipe/sprites.py"], "animate": ["tools/artpipe/sprites.py"],
    "layers": ["tools/artpipe/raster_layers.py"], "video": ["tools/artpipe/video.py"], "multiview": ["tools/artpipe/multiview.py", "tools/artpipe/view_check.py", "tools/artpipe/mvadapter_worker.py"],
    "parallax": ["tools/artpipe/spatial.py"], "diorama": ["tools/artpipe/diorama.py", "tools/artpipe/diorama_scene.py"],
    "dirsprite": ["tools/artpipe/dirsprite.py", "tools/artpipe/dirsprite_scene.py", "tools/artpipe/dirsprite_passes.py", "tools/artpipe/dirsprite_studio.py"],
    "impostor": ["tools/artpipe/impostor.py", "tools/artpipe/impostor_scene.py"],
    "tile3d": ["tools/artpipe/tile3d.py"], "vfx3d": ["tools/artpipe/vfx3d.py", "tools/artpipe/vfx3d_scene.py"],
    "litsprite": ["tools/artpipe/litsprite.py", "tools/artpipe/litsprite_scene.py"],
    "voxstack": ["tools/artpipe/voxstack.py", "tools/artpipe/voxstack_scene.py"], "glbcheck": ["tools/artpipe/glbcheck.py"],
    "interpolate": ["tools/artpipe/interpolate.py", "tools/artpipe/rife_worker.py"],
    "lathe": ["tools/artpipe/lathe_scene.py"], "vat": [], "normalmap": ["tools/artpipe/normalmap.py"],
}
AREAS = {
    "characters": "character portrait portraitset pose multiview mesh meshparts charfit charlook clothbake faceanim haircards rig retarget mocap motionlayer secmotion glbpack lipsync cast cutout cutoutrig layers maskparts".split(),
    "3D environments": "environment modular terrain foliage skybox materialset phototile texture lod impostor tile3d splat photoscan diorama tile collision branching lathe fracture".split(),
    "2D images": "background illustration icon edit inpaint outpaint img2img upscale depth accessibility fontatlas loraprep surfaceflow trace uikit webimage stereorelief looklock colordeliver".split(),
    "sprites and animation": "particles atlas atlaspack animate vid2sheet video guidedvideo interpolate animmeta damage inkpaint mapatlas modsprite pairedanim secmotion_ sockettrack transition flipbook pixelize pixelanim autotile dirsprite dircheck litsprite voxstack billboardfx vfx3d animexport animqa tpjson atlasmips pixelicon parallax".split(),
    "audio": "music sfx adaptive ambience audio2midi dialoguebank isolate mixpreview sampleedit spatialsound symbolic transcriptalign videofoley voice voicefx audioloop audiopack audioqa sfxvar uisound wavcheck sfx_moss subtitles".split(),
}


def area(kind):
    for name, kinds in AREAS.items():
        if kind in kinds:
            return name
    return "other"


def files(kind):
    out = []
    if (CAP / kind).is_dir():
        out.append(f"tools/artpipe/capabilities/{kind}")
    out += [p for p in EXTRA.get(kind, []) if (REPO / p).exists()]
    if not out:
        out += [str(p.relative_to(REPO)) for p in sorted((REPO / "tools/artpipe").glob(f"{kind}*.py"))]
    return out


DOCKEYS = {"results", "doc", "review", "summary", "description", "notes", "guide", "examples", "title", "tests", "limits", "caveats", "issues", "showcase", "defects", "evidence"}


def _show(sha, path):
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def _code_change(sha, paths):
    changed = subprocess.run(["git", "-C", str(REPO), "show", "--format=", "--name-only", sha, "--", *paths,
                              ":(exclude)*.md"], capture_output=True, text=True).stdout.split()
    for name in changed:
        if not name.endswith("manifest.json"):
            return True
        before, after = _show(sha + "^", name), _show(sha, name)
        try:
            a = {k: v for k, v in json.loads(before or "{}").items() if k not in DOCKEYS}
            b = {k: v for k, v in json.loads(after or "{}").items() if k not in DOCKEYS}
        except ValueError:
            return True
        if a != b:
            return True
    return False


def last_change(paths):
    """Latest commit on main that changed behaviour (code or non-documentary manifest fields)."""
    if not paths:
        return None
    log = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H%x09%aI%x09%h%x09%s", "main", "--", *paths,
                          ":(exclude)*.md"], capture_output=True, text=True).stdout.strip().splitlines()
    best = None
    for line in log:
        full, when, sha, subject = line.split("\t", 3)
        when = dt.datetime.fromisoformat(when).astimezone(dt.timezone.utc)
        if (best is None or when > best["when"]) and _code_change(full, paths):
            best = dict(when=when, sha=sha, subject=subject)
    return best


_blob_cache = {}


def main_blob(path):
    if path not in _blob_cache:
        out = subprocess.run(["git", "-C", str(REPO), "show", f"main:{path}"], capture_output=True)
        _blob_cache[path] = out.stdout if out.returncode == 0 else None
    return _blob_cache[path]


_hist_cache = {}


def history(path):
    """sha256 -> content for every version of path on main."""
    if path not in _hist_cache:
        shas = subprocess.run(["git", "-C", str(REPO), "log", "--format=%H", "main", "--", path],
                              capture_output=True, text=True).stdout.split()
        found = {}
        for sha in shas:
            out = subprocess.run(["git", "-C", str(REPO), "show", f"{sha}:{path}"], capture_output=True)
            if out.returncode == 0:
                found[hashlib.sha256(out.stdout).hexdigest()] = out.stdout
        _hist_cache[path] = found
    return _hist_cache[path]


def strip(blob):
    try:
        return {k: v for k, v in json.loads(blob).items() if k not in DOCKEYS}
    except ValueError:
        return None


def code_files(kind):
    out = []
    for p in files(kind):
        full = REPO / p
        if full.is_dir():
            out += [str(f.relative_to(REPO)) for f in sorted(full.rglob("*")) if f.suffix in (".py", ".json") and f.is_file()]
        else:
            out.append(p)
    return out


_man_cache = {}


def changed_since(kind, run):
    """Kind code files whose content at run time differs in behaviour from main."""
    if not run:
        return None
    if run not in _man_cache:
        try:
            _man_cache[run] = json.loads((HOME / run).read_text()).get("tools", {})
        except (OSError, ValueError):
            _man_cache[run] = None
    tools = _man_cache[run]
    if tools is None:
        return None
    diff = []
    for path in code_files(kind):
        cur = main_blob(path)
        if cur is None:
            continue
        old = tools.get(path)
        if old is None:
            diff.append(path + " (new)")
            continue
        if old == hashlib.sha256(cur).hexdigest():
            continue
        if path.endswith(".json"):
            prev = history(path).get(old)
            if prev is not None and strip(prev) == strip(cur):
                continue
        diff.append(path)
    return diff


def stamp(text):
    m = re.search(r"(\d{8}T\d{6}Z)", text or "")
    return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc) if m else None


ratings = {}
for line in open(HOME / "output/validation/indreview/ratings.jsonl"):
    r = json.loads(line)
    ratings[(r["kind"], r["id"])] = r

rows = []
for f in sorted(glob.glob(str(HOME / "output/showcase/*/showcase.json"))):
    kind = Path(f).parent.name
    obj = json.load(open(f))
    change = last_change(files(kind))
    for e in obj["examples"]:
        made = stamp(e.get("run"))
        refs = [r["path"] for r in e.get("inputs", []) + e.get("outputs", [])]
        missing = [p for p in refs if not (HOME / p).exists()]
        r = ratings.get((kind, str(e["id"])), {})
        rows.append(dict(kind=kind, id=e["id"], area=area(kind), made=made.isoformat() if made else None,
                         code=change and dict(when=change["when"].isoformat(), sha=change["sha"], subject=change["subject"]),
                         code_changed=(diff := changed_since(kind, e.get("run"))),
                         code_stale=bool(diff),
                         missing=missing, result=e.get("result"), rating=r.get("rating"), defect=r.get("defect", ""),
                         style=e.get("style"), use_case=e.get("use_case")))
json.dump(rows, sys.stdout, indent=1)
