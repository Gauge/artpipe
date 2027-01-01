"""Import check: reopen an exported PSD or ORA in independent editors and compare it with the LayerSet.

Readers (whichever are installed; on PATH or as Flatpaks, user or system):
- `gimp`: GIMP 3 headless (`gimp-console -i`, Python-Fu batch). Reads the layer tree (names, folders,
  offsets, sizes, blend modes, opacity, visibility) and saves the merged visible layers as PNG.
- `krita`: Krita's command-line export re-saves the file as ORA; its stack.xml gives the tree as Krita
  understood it and its mergedimage.png the projection Krita rendered.

`verify(path, reference, workdir=...)` returns, per reader, whether it loaded, the leaf layer names in draw
order against the reference, blend changes, folder paths, offsets against each layer's alpha box, and the
projection's difference from the reference composite (premultiplied RGB, 0-255). Without any reader it
reports `no importer available` as a fact, never a failure of the export itself.

The work folder must be one a Flatpak sandbox can see: inside the home folder, not /tmp.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

READERS = ("gimp", "krita")
FLATPAKS = {"gimp": ("org.gimp.GIMP", ["--command=gimp-console"]), "krita": ("org.kde.krita", [])}
BINARIES = {"gimp": ("gimp-console", "gimp-console-3.0", "gimp-console-3"), "krita": ("krita",)}
TIMEOUT = 300
# Each reader's names for the blends a LayerSet uses.
BLENDS = {
    "gimp": {"normal": "normal", "multiply": "multiply", "add": "addition", "screen": "screen"},
    "krita": {"normal": "svg:src-over", "multiply": "svg:multiply", "add": "svg:plus", "screen": "svg:screen"},
}
# Other names a reader may use for the same blend (Krita reads a PSD Linear Dodge as its own linear_dodge).
ALIASES = {"krita": {"add": ("krita:linear_dodge",)}}
GIMP_SCRIPT = r'''
import json, gi
gi.require_version("Gimp", "3.0")
from gi.repository import Gimp, Gio
ARGS = json.loads(ARGS_JSON)
img = Gimp.file_load(Gimp.RunMode.NONINTERACTIVE, Gio.File.new_for_path(ARGS["input"]))
def walk(layers, path):
    out = []
    for l in layers:
        ok, x, y = l.get_offsets()
        out.append({"name": l.get_name(), "group": path, "x": x, "y": y, "w": l.get_width(), "h": l.get_height(),
                    "mode": l.get_mode().value_nick, "opacity": l.get_opacity() / 100.0, "visible": l.get_visible(),
                    "is_group": l.is_group()})
        if l.is_group():
            out += walk(l.get_children(), path + [l.get_name()])
    return out
tree = walk(img.get_layers(), [])
dup = img.duplicate()
dup.merge_visible_layers(Gimp.MergeType.CLIP_TO_IMAGE)
Gimp.file_save(Gimp.RunMode.NONINTERACTIVE, dup, Gio.File.new_for_path(ARGS["projection"]), None)
with open(ARGS["tree"], "w") as f:
    json.dump({"width": img.get_width(), "height": img.get_height(), "layers": tree}, f)
'''


def _flatpak(app):
    for scope in ("--user", "--system"):
        try:
            res = subprocess.run(["flatpak", "info", scope, app], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if res.returncode == 0:
            version = next((ln.split(":", 1)[1].strip() for ln in res.stdout.splitlines()
                            if ln.strip().startswith("Version:")), None)
            return scope, version
    return None


def importers():
    """{reader: {"command": [...], "via": "path"|"flatpak", "version": str|None}} for the installed readers."""
    found = {}
    for reader in READERS:
        exe = next((shutil.which(b) for b in BINARIES[reader] if shutil.which(b)), None)
        if exe:
            found[reader] = {"command": [exe], "via": "path", "version": None}
            continue
        app, extra = FLATPAKS[reader]
        if shutil.which("flatpak") and (info := _flatpak(app)):
            scope, version = info
            found[reader] = {"command": ["flatpak", "run", *extra, app],
                             "via": f"flatpak {scope.lstrip('-')}", "version": version}
    return found


def _env():
    """The caller's environment without Qt paths: OpenCV sets them on import, and Krita then loads
    OpenCV's Qt plugins and aborts."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("QT_", "QML"))}


def _run(cmd, timeout):
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_env())
    return res.returncode, (res.stdout + res.stderr)[-2000:]


def read_gimp(path, command, workdir, timeout=TIMEOUT):
    """(tree dict, projection RGBA) as GIMP loads `path`."""
    import numpy as np
    from PIL import Image

    workdir = Path(workdir)
    args = {"input": str(Path(path).resolve()), "projection": str(workdir / "gimp_projection.png"),
            "tree": str(workdir / "gimp_tree.json")}
    from owned_paths import unused
    script = workdir / "gimp_probe.py"
    unused(script, args["tree"], args["projection"])
    script.write_text(f"ARGS_JSON = {json.dumps(json.dumps(args))}\n" + GIMP_SCRIPT, encoding="utf-8")
    code, log = _run([*command, "-i", "--batch-interpreter=python-fu-eval", "-b",
                      f"exec(open({json.dumps(str(script))}).read())", "--quit"], timeout)
    if not Path(args["tree"]).is_file():
        raise RuntimeError(f"GIMP did not load the file (exit {code}): {log[-500:]}")
    tree = json.loads(Path(args["tree"]).read_text(encoding="utf-8"))
    # GIMP lists top to bottom; leaves in draw order are bottom to top.
    leaves = [dict(r, group=tuple(r["group"])) for r in tree["layers"] if not r["is_group"]][::-1]
    with Image.open(args["projection"]) as im:
        proj = np.asarray(im.convert("RGBA"))
    return {"width": tree["width"], "height": tree["height"], "leaves": leaves,
            "groups": [r["name"] for r in tree["layers"] if r["is_group"]]}, proj


def read_krita(path, command, workdir, timeout=TIMEOUT):
    """(tree dict, projection RGBA) as Krita loads `path` (re-exported to ORA)."""
    import io
    import xml.etree.ElementTree as ET
    import zipfile
    import numpy as np
    from PIL import Image

    out = Path(workdir) / "krita_reexport.ora"
    from owned_paths import unused
    unused(out)
    code, log = _run([*command, "--export", "--export-filename", str(out.resolve()), str(Path(path).resolve())],
                     timeout)
    if not out.is_file():
        raise RuntimeError(f"Krita did not load the file (exit {code}): {log[-500:]}")
    with zipfile.ZipFile(out) as z:
        root = ET.fromstring(z.read("stack.xml"))
        proj = np.asarray(Image.open(io.BytesIO(z.read("mergedimage.png"))).convert("RGBA"))
    leaves, groups = [], []

    def walk(node, path):
        for child in node:
            if child.tag == "stack":
                groups.append(child.get("name"))
                walk(child, path + (child.get("name"),))
            elif child.tag == "layer":
                leaves.append({"name": child.get("name"), "group": path, "x": int(float(child.get("x", 0))),
                               "y": int(float(child.get("y", 0))), "mode": child.get("composite-op", "svg:src-over"),
                               "opacity": float(child.get("opacity", 1)),
                               "visible": child.get("visibility", "visible") == "visible"})
    stack = root.find("stack")
    walk(stack, ())
    leaves.reverse()   # stack.xml lists top to bottom
    return {"width": int(root.get("w")), "height": int(root.get("h")), "leaves": leaves, "groups": groups}, proj


def compare(reader, reference, tree, projection, *, offsets=True, groups=None):
    """Facts comparing what a reader loaded with the reference LayerSet."""
    import numpy as np

    ref = reference.ordered()
    names = [reference.export_label(la) for la in ref]
    got = [r["name"] for r in tree["leaves"]]
    blend_names = BLENDS[reader]
    by_name = {r["name"]: r for r in tree["leaves"]}
    expected_groups = reference.folders() if groups is None else groups
    blend_changes, group_changes, offset_changes = [], [], []
    for la, name in zip(ref, names):
        r = by_name.get(name)
        if r is None:
            continue
        want = blend_names.get(la.blend, la.blend)
        if r["mode"] != want and r["mode"] not in ALIASES.get(reader, {}).get(la.blend, ()):
            blend_changes.append({"layer": la.name, "expected": want, "got": r["mode"]})
        want_group = tuple(expected_groups.get(la.name, la.group))
        if tuple(r["group"]) != want_group:
            group_changes.append({"layer": la.name, "expected": list(want_group), "got": list(r["group"])})
        box = la.bbox()
        if offsets and box and (r["x"], r["y"]) != (box[0], box[1]):
            offset_changes.append({"layer": la.name, "expected": box[:2], "got": [r["x"], r["y"]]})
    comp = reference.composite().astype(np.float64)
    size_ok = projection.shape[:2] == comp.shape[:2]
    if size_ok:
        p = projection.astype(np.float64)
        diff = np.abs(p[..., :3] * p[..., 3:4] / 255.0 - comp[..., :3] * comp[..., 3:4] / 255.0).max(axis=-1)
        proj = {"max": int(np.ceil(diff.max())), "mean": round(float(diff.mean()), 3),
                "over_8_share": round(float((diff > 8).mean()), 5)}
    else:
        proj = {"max": None, "mean": None, "size": list(projection.shape[1::-1])}
    return {"loaded": True, "canvas_matches": (tree["width"], tree["height"]) == (reference.width, reference.height),
            "layers": len(got), "expected_layers": len(names), "names_in_order": got == names,
            "missing": [n for n in names if n not in got], "extra": [n for n in got if n not in names],
            "blend_changes": blend_changes, "group_changes": group_changes, "offset_changes": offset_changes[:10],
            "projection": proj}


def verify(path, reference, *, workdir, readers=None, timeout=TIMEOUT):
    """Reopen `path` (PSD or ORA) in each available reader; return {"status", "readers": {name: facts}}."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    found = importers()
    wanted = [r for r in (readers or READERS) if r in READERS]
    out = {"file": Path(path).name, "readers": {}}
    for reader in wanted:
        info = found.get(reader)
        if info is None:
            out["readers"][reader] = {"available": False}
            continue
        sub = workdir / f"{reader}_{Path(path).suffix.lstrip('.')}"
        sub.mkdir(exist_ok=True)
        facts = {"available": True, "via": info["via"], "version": info["version"]}
        try:
            tree, proj = (read_gimp if reader == "gimp" else read_krita)(path, info["command"], sub, timeout)
            # PSD layers are stored at their alpha box; ORA layers here are full canvas at 0, 0.
            is_psd = Path(path).suffix.lower() == ".psd"
            if is_psd:
                expected_groups = reference.folders()
            else:
                import layerset
                expected_groups = {k: tuple(v) for k, v in layerset.ora_folders(reference).items()}
            facts.update(compare(reader, reference, tree, proj, offsets=is_psd, groups=expected_groups))
        except (RuntimeError, OSError, subprocess.TimeoutExpired, KeyError, ValueError) as exc:
            facts.update(loaded=False, error=str(exc)[:500])
        out["readers"][reader] = facts
    usable = [f for f in out["readers"].values() if f.get("available")]
    if not usable:
        out["status"] = "no importer available"
    elif all(f.get("loaded") and f.get("names_in_order") and not f.get("blend_changes")
             and (f["projection"].get("max") or 0) <= 8 for f in usable):
        out["status"] = "ok"
    else:
        out["status"] = "differences"
    return out
