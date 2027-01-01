"""Content-addressed, copy-on-hit snapshots. No jobs or renderer imports."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile

from paths import contained


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def files(folder):
    """Inventory a complete tree, including editable sources. Never follow links."""
    result = {}
    for path in folder.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected link: {path}")
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = sha(path)
        elif not path.is_dir():
            raise ValueError(f"Unexpected file type: {path}")
    return result


def content(path):
    return digest(files(path)) if path.is_dir() else sha(path)


def _document(path):
    """Inspect only the JSON chunk of a binary glTF. Leave format errors to the reader."""
    if path.suffix.lower() == ".glb":
        with path.open("rb") as stream:
            magic, version, total, size, kind = struct.unpack("<4sIII4s", stream.read(20))
            if (magic, version, kind) != (b"glTF", 2, b"JSON") or size + 20 > min(total, path.stat().st_size):
                return {}
            return json.loads(stream.read(size))
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _layout(doc):
    return (isinstance(doc, dict) and isinstance(doc.get("layers"), list)
            and str(doc.get("schema", "artpipe.compose")).startswith("artpipe.compose"))


def _through(path, name):
    """A document named by another one, and the files it names, from the first one's folder."""
    yield name
    inner = path.parent / name
    if inner.is_file():
        for leaf in _references(inner, _document(inner)):
            if isinstance(leaf, str) and leaf:
                yield (Path(name).parent / leaf).as_posix()


def _references(path, doc):
    """Local files read through a layer set, layout, atlas, view set, dataset, frame sequence or glTF document."""
    if not isinstance(doc, dict):
        return
    if doc.get("schema") == "artpipe.layerset/1":
        for layer in doc.get("layers", []):
            yield layer.get("image")
            yield layer.get("completed")
    elif str(doc.get("schema")).startswith("artpipe.layerelements"):
        for element in doc.get("elements", []):
            yield element.get("mask")
            yield element.get("alpha")
    elif str(doc.get("schema")).startswith("artpipe.segment"):
        for part in doc.get("parts", []):
            if isinstance(part, dict) and part.get("found"):
                yield part.get("mask")
    elif str(doc.get("schema")).startswith("artpipe.flatlit"):
        yield from doc.get("files", {}).values()
        for layer in doc.get("layers", []):
            yield from layer.get("files", {}).values()
    elif doc.get("schema") == "artpipe.frames.v1" or path.name == "frames.json" and "frames" not in doc:
        yield "frames"
        if isinstance(doc.get("views_record"), str):    # a turnaround's named views are read before its frames
            yield from _through(path, doc["views_record"])
    elif str(doc.get("schema")).startswith("artpipe.views"):
        yield doc.get("reference")
        for view in doc["views"]:
            yield view.get("file")
    elif path.name == "recipe.json" and doc.get("version") == 1 and isinstance(doc.get("assets"), list):
        for asset in doc["assets"]:
            if isinstance(asset, dict):
                yield asset.get("file")
    elif isinstance(doc.get("views"), list) and any(isinstance(view, dict) and "image" in view for view in doc["views"]):
        for view in doc["views"]:
            if isinstance(view, dict):
                yield view.get("image")
                yield view.get("mask")
    elif isinstance(doc.get("splits"), dict) and doc["splits"].get("train"):         # training reads this split alone
        index = doc["splits"]["train"]["index"]
        yield index
        if (path.parent / index).is_file():
            for line in (path.parent / index).read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    yield (Path(index).parent / json.loads(line)["file_name"]).as_posix()
    elif isinstance(doc.get("atlas"), str) and "frames" not in doc:
        yield from _through(path, doc["atlas"])
    elif path.suffix.lower() in (".glb", ".gltf"):
        from urllib.parse import unquote, urlsplit

        for key in ("buffers", "images"):
            for row in doc.get(key, []):
                uri = row.get("uri")
                if uri and not uri.startswith("data:"):
                    parts = urlsplit(uri)
                    if not parts.scheme and not parts.netloc:
                        yield unquote(parts.path)
    else:
        for layer in doc["layers"] if _layout(doc) else []:
            if isinstance(layer, dict):
                yield layer.get("image", layer.get("input"))
                yield layer.get("mask")
                yield layer.get("protect")
            else:
                yield layer
        if isinstance(doc.get("frames"), list):
            for frame in doc["frames"]:
                if isinstance(frame, dict):
                    for track in frame.values():
                        if isinstance(track, dict) and isinstance(track.get("mask"), str):
                            yield track["mask"]
        meta = doc.get("meta", doc)
        if isinstance(meta, dict) and (doc.keys() & {"meta", "frames", "uvs"} or path.name == "atlas.json"):
            if meta.get("pages"):
                for page in meta["pages"]:
                    if isinstance(page, dict):
                        yield page.get("image")
            else:
                yield meta.get("image", "atlas.png" if path.name == "atlas.json" else None)
        for texture in doc.get("textures") or []:
            if isinstance(texture, dict):
                yield texture.get("image")


def _names(path):
    suffix = path.suffix.lower()
    if path.is_dir():
        return ["frames.json"]
    if suffix in (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a"):
        return ["audio.json"]
    if suffix in (".json", ".gltf", ".glb") and path.name != "25d.json":
        try:
            return [name for name in _references(path, _document(path))
                    if isinstance(name, str) and name and "\x00" not in name]
        except (ValueError, TypeError, AttributeError, KeyError, struct.error, RecursionError):
            return []
    return []


def linked_names(path):
    return [name for name in _names(path) if not Path(name).is_absolute()]


def companions(path, local):
    """{name: digest} of the project's files that a document names, for recovery.

    A name counts from the document's folder. Only a layout can also name one from the project.
    """
    result = {}
    names = _names(path)
    layout = bool(names) and path.suffix.lower() == ".json" and _layout(_document(path))
    for name in names:
        if name in result:
            continue
        try:
            leaf = (path.parent / name).resolve()
            if layout and (Path(name).is_absolute() or not leaf.exists()):
                leaf = local(name)
            elif not leaf.is_relative_to(path.parent):
                continue
        except (OSError, RuntimeError, ValueError):
            continue
        if leaf in (path.parent, path):
            continue
        if leaf.is_file():
            result[name] = sha(leaf)
        elif name == "frames" and leaf.is_dir():
            result[name] = content(leaf)
    return result


def key(step, inputs, models, code, backend):
    return digest({"version": 1, "options": step, "inputs": inputs, "models": models,
                   "code": code, "backend": backend})


class Cache:
    def __init__(self, home):
        self.root = contained(home, "data/artpipe/cache/steps")

    def entry(self, key):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid step cache key")
        return contained(self.root, key)

    def restore(self, key, dest, primary):
        """Check the inventory and bytes before exposing any file in dest."""
        try:
            entry = self.entry(key)
            if not entry.is_dir() or {p.name for p in entry.iterdir()} != {"index.json", "payload"}:
                return None
            index = json.loads(contained(entry, "index.json").read_text(encoding="utf-8"))
            payload = contained(entry, "payload")
            if (index["key"] != key or index["primary"] != primary or primary not in index["files"]
                    or not isinstance(index["source"], str) or not index["source"]
                    or files(payload) != index["files"]):
                return None
            with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".restore-") as tmp:
                copied = shutil.copytree(payload, Path(tmp) / "step", symlinks=True)
                if files(copied) != index["files"]:
                    return None
                # On Windows an existing empty directory cannot be replaced.
                dest.rmdir()
                try:
                    copied.rename(dest)
                except OSError:
                    dest.mkdir(exist_ok=True)
                    raise
            return index["source"]
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def publish(self, key, dest, primary, source):
        """Only publish a complete private copy. First concurrent publisher wins."""
        entry = self.entry(key)
        if entry.exists():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        inventory = files(dest)
        if primary not in inventory:
            raise ValueError("Expected a file as cache primary")
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".publish-") as tmp:
            package = Path(tmp) / "step"
            payload = shutil.copytree(dest, package / "payload", symlinks=True)
            if files(payload) != inventory:
                raise ValueError("Step changed during cache publication")
            index = {"key": key, "primary": primary, "source": source, "files": inventory}
            (package / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
            try:
                package.rename(entry)
            except OSError:
                if not entry.is_dir():
                    raise
