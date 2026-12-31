"""Read curated examples independently of the (much larger) run inventory."""

import hashlib
import json
import os
from pathlib import Path
import re

from paths import code_root, contained


HIDDEN = frozenset("""
level sfxevents dirplay pixelcam lightprobes uimotion patchset pocatalog storyqa
godotcheck camerapath steptime sceneqa panlimits bake poseseq delight ninepatch
branchstage continuousbank roadmesh fastimage mapart controlprompts cardfaces
""".split())
COPY = Path(__file__).with_name("review_ui") / "summaries.json"
MERGED = {
    "image": (
        "Images from text or references",
        "Draw characters, portraits, icons, props, backgrounds, textures and illustrations with one image tool.",
        ("character", "portrait", "icon", "prop", "background", "texture", "illustration"),
    ),
    "repair": (
        "Image repair and restyling",
        "Inpaint masked regions, outpaint padded borders or restyle an image with one repair tool.",
        ("inpaint", "outpaint", "img2img"),
    ),
    "audio": (
        "Sound effects and music",
        "Synthesize short sound effects, ambience and full musical cues or stems with one audio tool.",
        ("sfx", "music"),
    ),
}
ALIAS_OF = {alias: tool for tool, (_, _, aliases) in MERGED.items() for alias in aliases}
# Display order. This conveys no assessment of the examples.
COMMON = ("image icon uikit fontatlas audio sfx music voice character prop background texture repair cutout "
          "animate particles cutoutrig atlas atlaspack flipbook vid2sheet billboardfx vfx3d").split()

# Built-in steps predate capability READMEs. Summaries follow the pages in
# docs/artpipe/kinds/.
BUILTINS = {
    "depth": ("Depth from one picture", "Estimate which parts of a picture are near or far. The result is a grayscale depth map."),
    "parallax": ("Moving background layers", "Stack transparent images from back to front. The layers move at different speeds when the camera pans."),
    "diorama": ("A scene from one backdrop", "Use depth to separate a backdrop into layers or give it a raised surface. Preview a small camera move through the scene."),
    "litsprite": ("Lighting for sprites", "Make a map of surface angles for each frame of a sprite. Use it to change the lighting without redrawing the sprite."),
    "shadowproxy": ("Shadows for flat artwork", "Give a flat sprite a simple shape that can cast a shadow. A separate ground shadow can help the sprite look planted."),
    "voxstack": ("Stacked sprite slices", "Cut a 3D model into a stack of flat images. The preview shows how the stack looks as it turns."),
    "dirsprite": ("Sprites from different angles", "Render a 3D model from several directions. Each view can include the same animation so the character can turn while moving."),
    "impostor": ("Distant objects", "Render a model from several angles and pack the views into a sheet. A game can show the closest view in place of a distant 3D model."),
}
TITLES = {"cardrig": "Moving cutouts", "cutaway": "Foreground crossings", "litscene": "Sprites in a 3D scene",
          "stereorelief": "Depth from a pair of pictures", "mapatlas": "Matching sprite sheets",
          "videodepth": "Depth in video"}


def order(kind):
    return COMMON.index(kind) if kind in COMMON else len(COMMON), kind


def descriptions(names):
    rows = {}
    for kind in sorted(set(names) - HIDDEN):
        if kind in BUILTINS:
            title, summary = BUILTINS[kind]
        else:
            path = code_root / "tools/artpipe/capabilities" / kind / "README.md"
            if not path.is_file():
                continue
            title = TITLES.get(kind, kind)
            summary = path.read_text(encoding="utf8").partition("\n\n")[2].partition("\n\n")[0].strip()
            if not summary:
                continue
        rows[kind] = (None, dict(title=title, summary=summary), [])
    return rows


def uid(value):
    return hashlib.sha256(value.encode()).hexdigest()[:20]


EXTRA = {".tsj": "text", ".xml": "text", ".yaml": "text", ".ttf": "font", ".otf": "font",
         ".vox": "file", ".bin": "file", ".hdr": "file", ".tga": "file", ".psd": "file",
         ".usdz": "file", ".webmanifest": "text", ".obj": "file", ".bmp": "image", ".avif": "image",
         ".cs": "text", ".py": "text", ".ts": "text", ".yml": "text", ".ase": "file",
         ".ogg": "audio", ".aif": "audio", ".m4a": "audio"}


def media(ref, types):
    path = Path(ref["path"])
    # The server checks containment including symlinks again at open time.
    if (not path.parts or path.is_absolute() or ".." in path.parts
            or path.parts[0] not in {"input", "output", "data", "eval", "workflows"}
            or any(p.startswith(".") for p in path.parts)
            or path.is_relative_to("data/artpipe/feedback") or path.is_relative_to("data/artpipe/cache")):
        raise ValueError("Expected a local asset path")
    ext = path.suffix.lower()
    category = types.get(ext) or EXTRA.get(ext)
    if not category and path.parts[0] in {"output", "input"}:
        category = "file"
    if not category:
        raise ValueError(f"Unsupported media {ext}")
    name = path.as_posix()
    return dict(id=uid("media/" + name), path=name, label=ref.get("label") or path.name, type=category)


def workflow(path, types, copy):
    obj = json.loads(path.read_text(encoding="utf8"))
    kind = path.parent.name
    if obj["kind"] != kind:
        raise ValueError("Showcase kind and folder differ")
    title, summary = obj["title"], obj["summary"]
    if not isinstance(title, str) or not isinstance(summary, str):
        raise ValueError("Expected title and summary")
    # Edits are display-only. A writer revising the source supersedes our edit.
    edit = copy.get(kind, {})
    if edit.get("source") == uid(summary):
        summary = edit["summary"]
    items = {}
    for example in obj["examples"]:
        try:
            eid = str(example["id"])
            key = "showcase/" + kind + "/" + eid
            inputs = [media(r, types) for r in example.get("inputs", [])]
            outputs = [media(r, types) for r in example["outputs"]]
            primary = outputs[0]
            if not eid or example["result"] not in ("works", "limitation"):
                continue
            for group in (inputs, outputs):
                wav = next((m["id"] for m in group if m["path"].lower().endswith(".wav")), None)
                for m in group:
                    if m["type"] == "midi" and wav:
                        m["wav"] = wav
            run = example.get("run")
            if isinstance(run, str) and run.endswith("/manifest.json"):
                run = Path(run).parent.name
            items[key] = dict(id=uid(key), key=key, example_id=eid, kind=kind, source="Showcase",
                              title=example["use_case"], style=example["style"], caption=example["caption"],
                              inputs=inputs, outputs=outputs, path=primary["path"], result=example["result"],
                              type="audio" if any(m["type"] == "audio" for m in outputs) else primary["type"],
                              context=example.get("note", ""), run=run, seed=example.get("seed"))
        except (AttributeError, ValueError, TypeError, IndexError, KeyError):
            continue
    if not items and obj["examples"]:
        raise ValueError("No complete examples")
    return dict(title=title, summary=summary), list(items.values())


class Shelf:
    """One writer. Publish a fresh catalog only after a complete metadata pass."""

    def __init__(self, home, types, fallback=()):
        self.defaults = descriptions(fallback)
        self.folder = contained(home, "output/showcase")
        self.types = types
        self.entries = {}
        self.copy = json.loads(COPY.read_text(encoding="utf8")) if COPY.is_file() else {}

    def code(self):
        """Saved descriptions count only while the code and texts that made them are the same."""
        return hashlib.sha256(Path(__file__).read_bytes() + json.dumps([self.copy, sorted(self.types.items())], sort_keys=True).encode()).hexdigest()

    def load(self, path):
        try:
            data = json.loads(path.read_text(encoding="utf8"))
            if data["code"] == self.code():
                self.entries = {k: (tuple(stamp) if stamp else stamp, meta, examples) for k, (stamp, meta, examples) in data["entries"].items()}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return bool(self.entries)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(dict(code=self.code(), entries=self.entries)), encoding="utf8")
        temp.replace(path)

    def update(self, gentle=lambda: None):
        entries = self.defaults.copy()
        for folder in sorted(self.folder.glob("*")):
            kind = folder.name
            if kind in HIDDEN or not re.fullmatch(r"[a-z][a-z0-9_-]*", kind) or folder.is_symlink():
                continue
            gentle()
            path = folder / "showcase.json"
            old = self.entries.get(kind)
            try:
                if path.is_symlink():
                    continue
                stat = path.stat()
                stamp = stat.st_mtime_ns, stat.st_size
                entries[kind] = old if old and stamp == old[0] else (stamp, *workflow(path, self.types, self.copy))
            except FileNotFoundError:
                continue
            except (AttributeError, KeyError, OSError, TypeError, ValueError):
                # A writer might be midway through replacing the JSON. Retry on the next pass.
                if old:
                    entries[kind] = old
        if self.entries == entries:
            return False
        self.entries = {k: entries[k] for k in sorted(entries, key=lambda k: (not entries[k][2], order(k)))}
        return True


def grouped(entries):
    """Group former-kind showcase entries as sections under each merged tool."""
    out = {}
    emitted = set()
    for raw_kind, (stamp, meta, examples) in entries.items():
        tool = ALIAS_OF.get(raw_kind, raw_kind if raw_kind in MERGED else None)
        if tool is None:
            out[raw_kind] = (stamp, meta, examples)
            continue
        if tool in emitted:
            continue
        emitted.add(tool)
        title, summary, aliases = MERGED[tool]
        sections = []
        merged_items = []
        stamps = []
        for sec in (tool, *aliases):
            if sec not in entries:
                continue
            sec_stamp, sec_meta, sec_examples = entries[sec]
            stamps.append((sec, sec_stamp))
            sections.append({"kind": sec, "title": sec_meta["title"], "summary": sec_meta["summary"]})
            for item in sec_examples:
                merged_items.append({**item, "kind": tool, "section": sec, "section_title": sec_meta["title"]})
        out[tool] = (tuple(stamps), {"title": title, "summary": summary, "sections": sections}, merged_items)
    return {k: out[k] for k in sorted(out, key=lambda k: (not out[k][2], order(k)))}
