"""Root-local installation of pinned tool archives and isolated workers."""

import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import unquote
from urllib.request import Request, urlopen
import zipfile

from paths import code_root

CAD_WOOD_PRESETS = ("ash", "beech", "birch", "cherry", "maple", "mdf", "oak", "osb", "pine", "spruce", "walnut")


def local(root, name):
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Expected a local path without links under {root}: {name}")
    return path


def cad_wood_assets(venv):
    """Locate the custom wood-map directories in the pinned CAD material wheel."""
    for folder in venv.glob("lib/python*/site-packages/threejs_materials/pbr_properties/_assets"):
        for slug in CAD_WOOD_PRESETS:
            path = local(venv, folder.relative_to(venv) / slug)
            if path.is_dir():
                yield path


def digest(path, algorithm="sha256"):
    with path.open("rb") as data:
        return hashlib.file_digest(data, algorithm).hexdigest()


def record_archive(root, name, row, path):
    """Register a verified tool archive in the same download ledger as models."""
    if "license" not in row or "sha256" not in row:
        return
    log = local(root, "data/artpipe/downloads.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    item = {"id": f"setup-{name}-{row['sha256'][:12]}", "source": row["url"],
            "license": row["license"], "sha256": row["sha256"], "bytes": row["bytes"],
            "path": path.relative_to(root).as_posix(), "status": "verified"}
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item) + "\n")


def download(row, dest):
    """Resume a partial transfer only when the server confirms the range."""
    algorithm = "sha512" if "sha512" in row else "sha256"
    size = row["bytes"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = local(dest.parent, dest.name + ".part")
    if dest.exists():
        if dest.stat().st_size == size and digest(dest, algorithm) == row[algorithm]:
            return 0
        raise ValueError(f"Existing file differs from {algorithm}, preserved {dest}")
    offset = 0
    if partial.exists():
        info = partial.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Invalid partial file, preserved {partial}")
        offset = info.st_size
    if shutil.disk_usage(dest.parent).free < size - offset:
        raise OSError(f"Insufficient disk space for {dest.name}")
    if offset < size:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            response = urlopen(Request(row["url"], headers=headers), timeout=120)
        except OSError:
            if "mirror" not in row:
                raise
            response = urlopen(Request(row["mirror"], headers=headers), timeout=120)
        with response:
            if response.status == 200:
                offset = 0
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise ValueError(f"Unexpected byte range for {dest.name}")
            with partial.open("ab" if offset else "wb") as out:
                while block := response.read(1024 ** 2):
                    if out.tell() + len(block) > size:
                        break
                    out.write(block)
            if block:
                # Windows cannot remove the partial while our write handle is open.
                partial.unlink()
                raise ValueError(f"Unexpected download size for {dest.name}")
    if partial.stat().st_size < size:
        raise OSError(f"Interrupted download of {dest.name}, rerun setup to resume")
    if partial.stat().st_size != size or digest(partial, algorithm) != row[algorithm]:
        partial.unlink()
        raise ValueError(f"{algorithm} mismatch for {dest.name}, discarded partial download")
    partial.replace(dest)
    return size - offset


def run(*args):
    result = subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed: {(result.stderr or result.stdout)[-1200:].strip()}")
    return result.stdout.strip()


def extract(archive, row, tmp):
    if "member" in row:
        base = tmp / "bin"
        base.mkdir()
        output = local(base, row["executable"])
        with zipfile.ZipFile(archive) as z, z.open(row["member"]) as input_file, output.open("xb") as dest:
            shutil.copyfileobj(input_file, dest)
        output.chmod(0o755)
        return base
    if zipfile.is_zipfile(archive):
        base = tmp / "archive"
        with zipfile.ZipFile(archive) as z:
            z.extractall(base)
        base = local(base, row["folder"]) if "folder" in row else base
        local(base, row["executable"]).chmod(0o755)
        return base
    base = tmp if "folder" in row else tmp / "archive"
    with tarfile.open(archive) as tar:
        tar.extractall(base, filter="data")
    return local(tmp, row["folder"]) if "folder" in row else base


def extract_cabinet(archive, folder, members):
    """Extract only the listed members through the Windows cabinet API."""
    import ctypes
    from ctypes import wintypes

    class FileInCabinet(ctypes.Structure):
        _fields_ = [("name", wintypes.LPCWSTR), ("size", wintypes.DWORD), ("error", wintypes.DWORD),
                    ("date", wintypes.WORD), ("time", wintypes.WORD), ("attributes", wintypes.WORD),
                    ("target", wintypes.WCHAR * 260)]

    targets = {member.casefold(): str(local(folder, name)) for member, name in members.items()}
    if any(len(path.encode("utf-16-le")) >= 520 for path in (*targets.values(), str(archive))):
        raise ValueError("The Visual C++ runtime needs a shorter checkout path")
    callback = ctypes.WINFUNCTYPE(wintypes.UINT, ctypes.c_void_p, wintypes.UINT,
                                  ctypes.c_size_t, ctypes.c_size_t)

    @callback
    def extract_file(_, event, file_info, __):
        if event == 0x12:  # SPFILENOTIFY_NEEDNEWCABINET
            return 2  # ERROR_FILE_NOT_FOUND
        if event != 0x11:  # SPFILENOTIFY_FILEINCABINET
            return 0
        entry = FileInCabinet.from_address(file_info)
        path = targets.get(entry.name.casefold())
        if path is None:
            return 2  # FILEOP_SKIP
        entry.target = path
        return 1  # FILEOP_DOIT

    iterate = ctypes.WinDLL("setupapi", use_last_error=True).SetupIterateCabinetW
    iterate.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, callback, ctypes.c_void_p]
    iterate.restype = wintypes.BOOL
    if not iterate(str(archive), 0, extract_file, None):
        raise ctypes.WinError(ctypes.get_last_error())


def stamp(path, fingerprint, files):
    """Attach a receipt to the staged directory before publishing it atomically."""
    receipt = {"lock": fingerprint, "files": {name: digest(local(path, name)) for name in files}}
    local(path, ".artpipe.json").write_text(json.dumps(receipt) + "\n")


def ready(path, fingerprint, *, replace_stamped=False):
    if not path.exists():
        return False
    marker = local(path, ".artpipe.json")
    if marker.is_file():
        data = json.loads(marker.read_text())
        if data["lock"] == fingerprint:
            try:
                if all(digest(local(path, name)) == value for name, value in data["files"].items()):
                    return True
            except FileNotFoundError:
                if not replace_stamped:
                    raise
        if replace_stamped and isinstance(data.get("files"), dict):
            return False
    raise ValueError(f"Unmanaged, changed or outdated installation preserved at {path}. Move it aside and rerun setup.")


def python_target(root, lock, name):
    row = lock["archives"][name]
    platform = row.get("platform") or lock.get("platform") or "linux-x86_64"
    suffix = "-gnu" if platform == "linux-x86_64" else ""
    return local(root, f"data/artpipe/comfy/python/cpython-{row['version']}-{platform}{suffix}")


class Tools:
    def __init__(self, root, lock):
        self.root = root
        self.lock = lock
        self.packages = local(root, "packages")
        self.packages.mkdir(exist_ok=True)
        self.cache = local(root, "data/artpipe/cache/setup")
        self.cache.mkdir(parents=True, exist_ok=True)
        self.transferred = 0

    def fetch(self, name, *, row=None):
        if row is None:
            row = self.lock["archives"][name]
            filename = name + "-" + row["version"]
        else:
            filename = row["url"].rsplit("/", 1)[-1]
        target = local(self.cache, filename)
        self.transferred += download(row, target)
        record_archive(self.root, name, row, target)
        return target

    def binary(self, name):
        row = self.lock["archives"][name]
        dest = local(self.packages, name)
        fingerprint = row.get("sha256") or row["sha512"]
        if not ready(dest, fingerprint):
            with tempfile.TemporaryDirectory(dir=self.packages) as tmp:
                stage = extract(self.fetch(name), row, Path(tmp))
                files = [row["executable"]]
                if name == "ffmpeg":
                    files.append(row.get("probe", "bin/ffprobe"))
                stamp(stage, fingerprint, files)
                stage.rename(dest)
        exe = dest / row["executable"]
        version = run(exe, "-version" if name == "ffmpeg" else "--version")
        if row["version"] not in version.splitlines()[0]:
            raise ValueError(f"Unexpected {name} version: {version[:120]}")
        return exe

    def msvc_runtime(self):
        name = "msvc-runtime"
        row = self.lock["archives"][name]
        dest = local(self.packages, name)
        if not ready(dest, row["sha256"]):
            # App-local deployment: consume only the x64 CRT files, without running the installer.
            archive = self.fetch(name)
            with tempfile.TemporaryDirectory(dir=self.packages) as tmp:
                tmp = Path(tmp)
                outer = tmp / "redist.cab"
                with archive.open("rb") as source:
                    source.seek(row["cabinet_offset"])
                    outer.write_bytes(source.read(row["cabinet_bytes"]))
                extract_cabinet(outer, tmp, {row["x64_cabinet"]: "x64.cab"})
                stage = tmp / "runtime"
                stage.mkdir()
                extract_cabinet(tmp / "x64.cab", stage, {dll + "_amd64": dll for dll in row["dlls"]})
                stamp(stage, row["sha256"], row["dlls"])
                stage.rename(dest)
        return dest

    def place(self, name):
        """Unpack one pinned archive whole into its folder under packages."""
        row = self.lock["archives"][name]
        dest = local(self.packages, row["into"])
        if not ready(dest, row["sha256"]):
            with tempfile.TemporaryDirectory(dir=self.packages) as tmp:
                stage = extract(self.fetch(name), row, Path(tmp))
                stamp(stage, row["sha256"], [row["executable"]])
                stage.rename(dest)
        return dest / row["executable"]

    def gapkit(self, kind):
        """Font atlas, lip sync and collision keep their pins in install_gapkit.py."""
        from install_gapkit import TOOLS
        dest = local(self.packages, "gapkit/" + TOOLS[kind][1])
        if not dest.exists():
            if kind == "fontatlas" and not (shutil.which("cmake") and shutil.which("c++")):
                raise OSError("Building the font atlas tool needs cmake, a C++ compiler and the FreeType and "
                              "libpng development files. Install them with your system's package manager, then rerun")
            run(sys.executable, "-I", "-B", "-c",
                "import sys; sys.path.insert(0, sys.argv.pop(1)); import install_gapkit; install_gapkit.main()",
                code_root / "tools/artpipe", kind)
        return dest

    def colour(self):
        """OpenColorIO for colordeliver. Its installer keeps the pin and checks an existing wheel."""
        run(sys.executable, "-I", "-B", code_root / "tools/artpipe/capabilities/colordeliver/install.py")

    def rife(self, python):
        """The interpolation worker and its pinned weights."""
        self.worker("rife", python)
        from install_rife import weights
        weights()

    def python(self, name="python"):
        row = self.lock["archives"][name]
        version = row["version"]
        directory = local(self.root, "data/artpipe/comfy/python")
        dest = python_target(self.root, self.lock, name)
        if "executable" in row:
            # The package manager's release catalogue can lag this archive pin.
            # Verify the locked archive and stage its contents directly.
            fingerprint = row["sha256"]
            executable = row["executable"]
            if not ready(dest, fingerprint):
                directory.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    stage = extract(self.fetch(name), row, Path(tmp))
                    if run(local(stage, executable), "-I", "-V") != "Python " + version:
                        raise ValueError("Expected the pinned root-local Python")
                    stamp(stage, fingerprint, [executable])
                    stage.rename(dest)
            return local(dest, executable)

        # uv verifies its embedded digest as well as our archive pin.
        mirror = local(self.cache, "python-build-standalone")
        build, filename = unquote(row["url"]).split("/")[-2:]
        archive = local(mirror, f"{build}/{filename}")
        if not dest.exists():
            self.transferred += download(row, archive)
            record_archive(self.root, name, row, archive)
            run("uv", "python", "install", "--no-bin", "--mirror", mirror.as_uri(), version)
        exe = Path(run("uv", "python", "find", "--managed-python", "--no-project", version)).resolve(strict=True)
        if not exe.is_relative_to(directory) or run(exe, "-I", "-V") != "Python " + version:
            raise ValueError("Expected the pinned root-local Python")
        return exe

    def worker(self, name, python):
        from printprep_runtime import PROBE_TIMEOUT, import_fault, venv_python

        row = self.lock["environments"][name]
        wheels = "wheels" in row
        req = local(code_root, row["wheels" if wheels else "requirements"])
        dest = local(self.packages, name)
        source = {"voice": "sox", "unirig": "unirig", "unirig-cuda": "unirig", "mvadapter": "mvadapter"}.get(name)
        pin = self.lock["archives"][source]["sha256"] if source else ""
        windows = sys.platform == "win32"
        crt = self.lock["archives"].get("msvc-runtime") if wheels and windows else None
        if crt:
            pin += crt["sha256"]
        fingerprint = digest(req) + pin
        printprep = name == "printprep"
        reuse = ready(dest, fingerprint, replace_stamped=printprep)
        if reuse and printprep:
            interpreter = venv_python(dest / row["venv"])
            fault = import_fault(str(interpreter), timeout=60)
            if fault == PROBE_TIMEOUT:
                raise RuntimeError(f"Print Prep Python ({interpreter}) {fault}. Retry setup when the host is less busy.")
            reuse = not fault
        if reuse:
            if row["venv"]:
                interpreter = venv_python(dest / row["venv"])
                base = (Path(run(interpreter, "-I", "-c", "import sys; print(sys._base_executable)"))
                        if windows else interpreter)
                if base.resolve(strict=True) != python.resolve(strict=True):
                    raise ValueError(f"Unexpected worker Python in {dest}. Move it aside and rerun setup.")
            if name == "cad" and any(cad_wood_assets(dest / row["venv"])):
                raise ValueError(f"CAD installation at {dest} contains omitted wood maps. Move it aside and rerun setup.")
            return
        with tempfile.TemporaryDirectory(dir=self.packages) as tmp:
            stage = Path(tmp) / "package"
            stage.mkdir()
            if source:
                src = extract(self.fetch(source), self.lock["archives"][source], Path(tmp))
                if name == "voice":
                    (src / "sox").rename(stage / "sox")
                    (src / "LICENSE").rename(stage / "sox/LICENSE")
                elif name == "mvadapter":
                    src.rename(stage / "source")
                else:
                    src.rename(stage / "src")
                    if (code_root / "tools/artpipe/install_unirig.py").is_file():
                        from install_unirig import prepare
                        prepare(stage / "src")
            options = ["--python", python, "--target", stage]
            if row["venv"]:
                venv = local(stage, row["venv"])
                run("uv", "venv", "--no-project", "--relocatable", "--python", python, venv)
                options = ["--python", venv_python(venv)]
            if wheels:
                lock = json.loads(req.read_text(encoding="utf-8"))
                archives = [self.fetch(f"{name}-{package}", row={**wheel, "license": lock["licenses"][package]})
                            for package, wheel in lock[self.lock["platform"]].items()]
                # Reinstall from verified wheels even if a damaged prefix shared files with uv's cache.
                cache_options = ["--no-cache"] if printprep else []
                run("uv", "pip", "install", *options, *cache_options, "--offline", "--no-index", "--no-deps", *archives)
            else:
                run("uv", "pip", "install", *options, "--require-hashes", "--only-binary", ":all:",
                    "--no-deps", "-r", req)
            if name == "cad":
                for folder in cad_wood_assets(venv):
                    shutil.rmtree(folder)
            pattern = "Lib/site-packages/*.dist-info/METADATA" if windows else "lib/python*/site-packages/*.dist-info/METADATA"
            files = list(venv.glob(pattern) if row["venv"] else stage.glob("*.dist-info/METADATA"))
            if crt:
                files.extend(copy_worker_crt(self.packages / "msvc-runtime", crt["dlls"], venv / "Lib/site-packages"))
            if printprep:
                verify_printprep(venv_python(venv))
            stamp(stage, fingerprint, [str(p.relative_to(stage)) for p in files])
            if printprep and dest.exists():
                replace_printprep(stage, dest)
            else:
                stage.rename(dest)


def replace_printprep(stage, dest):
    """Publish a verified prefix under the setup lock and restore the old one if publication fails."""
    backup = Path(tempfile.mkdtemp(prefix=".printprep-", dir=dest.parent))
    previous = backup / "previous"
    try:
        dest.rename(previous)
        stage.rename(dest)
    except BaseException:
        if previous.exists() and not dest.exists():
            previous.rename(dest)
        if not previous.exists():
            backup.rmdir()
        raise
    shutil.rmtree(backup)


def copy_worker_crt(source, names, site):
    """Give Python's native extensions a relocatable, worker-local CRT directory."""
    dlls = site / "_artpipe_crt"
    dlls.mkdir()
    for name in names:
        shutil.copyfile(local(source, name), local(dlls, name))
    startup = site / "_artpipe_crt.pth"
    startup.write_text('import os, sys; os.add_dll_directory(os.path.join(sys.prefix, "Lib", "site-packages", "_artpipe_crt"))\n',
                       encoding="ascii")
    return [startup, *(dlls / name for name in names)]


def verify_printprep(python):
    from printprep_runtime import import_fault

    if fault := import_fault(str(python), timeout=60):
        raise RuntimeError(f"Print Prep Python ({python}) {fault}.")
