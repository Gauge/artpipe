"""Locate this checkout and its shared runtime without invoking Git."""

import errno
import json
import os
from pathlib import Path
import re
import shutil
import sys
import unicodedata
import warnings

import no_servers


code_root = Path(__file__).resolve().parents[2]


def cli_command(*args, root=code_root, executable=None):
    """Start this checkout's CLI directly, including Windows subprocesses without a shell."""
    launcher = root / "art"
    if os.name == "nt" and (executable is None or Path(executable) == launcher):
        return [sys.executable, "-X", "utf8", str(root / "art.py"), *map(str, args)]
    return [str(launcher if executable is None else executable), *map(str, args)]


def _dev_runtime(repo, env):
    source = repo.parent / "runtime/ready/source"
    if repo.name != "repo" or not source.is_file():
        return repo
    canonical = Path(env.get("ARTPIPE_CANONICAL") or source.read_text(encoding="utf-8").strip())
    if not canonical.is_absolute() or not (canonical / "art.py").is_file() or canonical.resolve() == repo:
        raise ValueError(f"Invalid canonical Artpipe installation recorded by {source}")
    return canonical.resolve()


def main_checkout(root=code_root):
    """The checkout that owns this worktree, the checkout itself, or None for a broken pointer."""
    marker = root / ".git"
    if not marker.is_file():
        return root
    try:
        key, _, value = marker.read_text(encoding="utf-8").partition(":")
        if key != "gitdir" or not value.strip():
            raise ValueError("expected gitdir: <path>")
        # Git resolves each pointer relative to the file containing it.
        gitdir = (root / value.strip()).resolve(strict=True)
        value = (gitdir / "commondir").read_text(encoding="utf-8").strip()
        common = (gitdir / value).resolve(strict=True)
        if common.name != ".git" or not (common / "HEAD").is_file():
            raise ValueError(f"invalid Git common directory {common}")
    except (OSError, ValueError, RuntimeError) as exc:
        warnings.warn(f"Cannot resolve gitdir from {marker} ({exc}). "
                      f"Falling back to {root} for the Artpipe runtime.", RuntimeWarning)
        return None
    return common.parent


def resolve_runtime_home(root=code_root, env=None):
    root = Path(root).resolve()
    env = os.environ if env is None else env
    override = env.get("ARTPIPE_HOME")
    if override:
        return (root / Path(override).expanduser()).resolve()
    repo = main_checkout(root)
    return root if repo is None else _dev_runtime(repo, env)


runtime_home = resolve_runtime_home()
no_servers.watch(runtime_home, code_root)


def _resolve(path):
    # The CLI runs from the canonical checkout. Avoid walking every ancestor of
    # a deep worktree for each project file, especially on network filesystems.
    if os.name == "posix" and path.is_relative_to(code_root) and Path.cwd() == code_root:
        return path.relative_to(code_root).resolve()
    return path.resolve()


def publish_new(staged, target):
    """Publish a closed temporary file on the same filesystem, without replacing a winner."""
    if os.name == "nt":
        staged.rename(target)  # Windows refuses an existing destination.
        return
    try:
        os.link(staged, target)
        return
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV, errno.EACCES):
            raise

    # Linux exFAT can rename exclusively even though it cannot create hard links.
    import ctypes
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is not None:
        cwd, no_replace = -100, 1  # AT_FDCWD, RENAME_NOREPLACE
        if rename(cwd, os.fsencode(staged), cwd, os.fsencode(target), no_replace) == 0:
            return
        code = ctypes.get_errno()
        if code not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise OSError(code, os.strerror(code), target)

    # Older POSIX systems: serialize competing Artpipe publishers on this directory.
    import fcntl
    directory = os.open(target.parent, os.O_RDONLY)
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if os.path.lexists(target):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), target)
        staged.rename(target)
    finally:
        os.close(directory)


def entry_name(name, entry):
    """A single portable filename component, preserving the caller's spelling."""
    if not isinstance(name, str) or not name or name in (".", ".."):
        reason = "expected a non-empty name other than . or .."
    elif len(name) > 120:
        reason = "maximum length is 120 characters"
    elif re.search(r"[/\\:\x00-\x1f\x7f-\x9f]", name):
        reason = "no slashes, backslashes, colons or control characters"
    elif os.name == "nt" and re.search(r'[<>"|?*]', name):
        reason = 'Windows filenames cannot contain < > " | ? or *'
    elif name.endswith((".", " ")):
        reason = "cannot end in a dot or space"
    elif re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³]", name.partition(".")[0].rstrip(" ").upper()):
        reason = "reserved Windows device name"
    else:
        return name
    raise ValueError(f"{entry} {name!r}: {reason}")


def distinct_entry_names(names, entry):
    """Check names before using them as siblings in the same output directory."""
    seen = {}
    for name in names:
        key = os.path.normcase(entry_name(name, entry))
        if key in seen:
            raise ValueError(f"{entry} names {seen[key]!r} and {name!r} would use the same filename")
        seen[key] = name


def layer_char(ch):
    """Letters, numbers and the marks that belong to them in a layer identifier."""
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def layer_label(text, punctuation=""):
    return re.sub(r"\x00+", "_", "".join(c if layer_char(c) or c in "_" + punctuation else "\x00"
                                        for c in str(text))).strip("_-")


def valid_layer_name(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 63 or not name[0].isalnum():
        return False
    if not all(layer_char(c) or c in "_.-" for c in name):
        return False
    try:
        return bool(entry_name(name, "layer"))
    except ValueError:
        return False


def contained(base, name):
    """Require a canonical relative path under base, including for future writes."""
    path = base / name
    if not path.is_relative_to(base) or _resolve(path) != path:
        raise ValueError(f"Unsafe path under {base}: {name}")
    return path


def root_alias(root, name):
    """Translate an alias of the whole install, keeping the descendant spelling."""
    path = Path(name)
    if not path.is_absolute() or path.is_relative_to(root) or ".." in path.parts:
        return path
    if not _resolve(path).is_relative_to(root):
        return path
    # Find the first entrance into the installation. Leave the descendant
    # components unresolved so strict callers can still reject internal links.
    for prefix in reversed((path, *path.parents)):
        if _resolve(prefix) == root:
            return root / path.relative_to(prefix)
    return path


class Store:
    """Three reserved shared prefixes. All other user paths belong to the checkout."""
    prefixes = (Path("output/artpipe"), Path("output/review"), Path("data/artpipe/jobs/inputs"))

    def __init__(self, root, home):
        self.root, self.home = Path(root).resolve(), Path(home).resolve()

    def _spelling(self, path):
        path = Path(path)
        if path.is_absolute():
            for root in (self.root, self.home):
                normalized = root_alias(root, path)
                if normalized != path:
                    return normalized
        return path

    def local(self, value):
        path = self._spelling(Path(value).expanduser())
        for prefix in self.prefixes:
            if path.is_absolute():
                for base in (self.home, self.root):
                    if path.is_relative_to(base / prefix):
                        return contained(base / prefix, path)
            elif path.is_relative_to(prefix):
                shared = contained(self.home / prefix, path.relative_to(prefix))
                if self.home != self.root:
                    # Resolve by run or input slot, never mix two steps from different stores.
                    legacy = self.root / path
                    first = Path(*path.parts[:len(prefix.parts) + 1])
                    if (self.root / first).exists():
                        if (self.home / first).exists():
                            raise ValueError(f"Ambiguous shared and local output: {first}")
                        return contained(self.root / prefix, legacy)
                return shared
        if path.is_absolute() and not path.is_relative_to(self.root):
            raise ValueError(f"File must be under {self.root}; copy it into input/ and use that path: {value}")
        resolved = _resolve(self.root / path)
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"File must be under {self.root}; copy it into input/ and use that path: {value}")
        return resolved

    def relative(self, path):
        path = self._spelling(path)
        if any(path.is_relative_to(self.home / prefix) for prefix in self.prefixes):
            return path.relative_to(self.home).as_posix()
        return path.relative_to(self.root).as_posix()

    def openable(self, path, cwd=None):
        """Return a path that can be opened directly from where the command was called."""
        p = Path(path)
        if not p.is_absolute():
            if any(p.is_relative_to(prefix) for prefix in self.prefixes) or p.is_relative_to(Path("data/artpipe/jobs")):
                shared = self.home / p
                p = shared if (self.home != self.root and not (self.root / p).exists()) else (self.root / p)
            else:
                p = self.root / p
        p = self._spelling(p)
        base = Path(cwd or os.environ.get("ARTPIPE_CALLER_CWD") or self.root).resolve()
        if self.home == self.root and p.is_relative_to(base):
            return p.relative_to(base).as_posix()
        return str(p)


BOOTSTRAP_PLACEMENT = Path("data/artpipe/comfy/setup-placement.json")


def shared_models(home, kind):
    """Only honor the root search path installed and pinned by selfcontain."""
    config = home / "comfyui/extra_model_paths.yaml"
    if not config.is_file() or config.resolve() != config:
        return None
    import hashlib
    try:
        raw = config.read_bytes()
        local_lock = home / "data/artpipe/comfy/comfyui.lock.json"
        if local_lock.exists():
            lock_file = contained(home, local_lock)
        elif (home / BOOTSTRAP_PLACEMENT).exists():
            lock_file = contained(home, BOOTSTRAP_PLACEMENT)
        else:
            lock_file = home / "comfyui.lock.json"
        lock = json.loads(lock_file.read_text())
        if hashlib.sha256(raw).hexdigest() != lock.get("extra_model_paths_sha256"):
            return None
        paths = json.loads(raw)["artpipe"]
        if paths["base_path"] == ".." and f"models/{kind}" in paths[kind].splitlines():
            folder = home / "models" / kind
            if folder.resolve().is_relative_to(home):
                return folder
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def loader_path(home, path):
    """Preserve the stable lock name even when a second store supplies the weight."""
    local = home / path
    base = home / "comfyui/models"
    if local.is_relative_to(base) and not local.exists() and not local.is_symlink():
        parts = local.relative_to(base).parts
        if len(parts) >= 2 and ".." not in parts:
            shared = shared_models(home, parts[0])
            if shared is not None:
                return shared.joinpath(*parts[1:])
    return local


def runtime_path(path):
    """Resolve a runtime file, allowing model links only within the installation."""
    resolved = loader_path(runtime_home, path).resolve()
    if not resolved.is_relative_to(runtime_home):
        raise ValueError(f"File must be under {runtime_home}; copy it into input/ and use that path: {path}")
    return resolved


def package_path(home, name):
    """A package folder: the verified local copy the development launcher names for it, else the installed one.

    Inside the launcher's view both show the same files. Looking one up through the shared path still asks
    the slow drive about every parent folder, which costs a worker minutes of imports."""
    installed = home / "packages" / name
    copy = json.loads(os.environ.get("ARTPIPE_PACKAGE_COPIES") or "{}").get(str(installed))
    return Path(copy) if copy and Path(copy).is_dir() else installed


PACKAGE_COMMANDS = {
    "ktx": ("packages/ktx/bin/ktx", "packages/ktx/ktx"),
    "toktx": ("packages/ktx/bin/toktx",),
    "gltfpack": ("packages/gltfpack/gltfpack",),
    "vtracer": ("packages/vtracer/vtracer",),
}


def find_command(name, *, home=None):
    """Locate a command under runtime_home/packages first, then PATH."""
    base = runtime_home if home is None else Path(home).resolve()
    for rel in PACKAGE_COMMANDS.get(name, ()):
        candidate = (base / rel).resolve()
        if candidate.is_relative_to(base) and candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return shutil.which(name)


if __name__ == "__main__":
    print(runtime_home)
