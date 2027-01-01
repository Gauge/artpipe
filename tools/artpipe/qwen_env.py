"""Stage optional Qwen binaries outside the ComfyUI and voice Python installs."""
import base64
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tempfile

import comfy_env as env
from render_lock import render_lock


SOX = "sox_ng-14.9.0.1"
ARCHIVE = "0e17171b4a4963f431419c234ea81612bb4c5d2d44d934954abc0e4498d8863b"
BUILD = "ecffb710f20365166baeaee2440a132e3e634569"
KERNEL = (f"https://huggingface.co/kernels/kernels-community/flash-attn2/resolve/{BUILD}"
          "/build/torch211-cxx11-cu128-x86_64-linux")
KERNEL_SPEC = {"os": "linux", "arch": "x86_64", "torch_abi": "2.11+cu128", "min_sm": "8.0"}
METADATA = "9c74a167cf6c721f8d7a6d9a69f6b700fb4fae21857225b534eeecabea88478f"
POINTER = env.STATE / "qwen.json"


def cases():
    """One line per installed preset, including short, numeric and multilingual text."""
    return [dict(seed=seed, voice=voice, language=language, text=line, instruction=tone)
            for seed, voice, language, line, tone in (
                (121532, "Ryan", "English", "The lights will turn on at sunset.", "Calm, clear and measured."),
                (2, "Aiden", "English", "Go!", "An urgent warning."),
                (794, "Vivian", "Chinese", "山上的雪已经停了。", "Speak softly."),
                (52, "Ono_Anna", "Japanese", "次の駅で会いましょう。", "Friendly and bright."),
                (902, "Sohee", "Korean", "오늘 날씨가 어때요?", "Ask a curious question."),
                (17, "Serena", "English", "Three, two, one... lift off!", "Build excitement."),
                (423, "Uncle_Fu", "Chinese", "七点十五分，火车将从三号站台出发。", "A formal announcement."),
                (88, "Eric", "English", "Room 204, level 3.", ""),
                (105, "Dylan", "English", "When the rain stopped, we followed the narrow path "
                 "past the old bridge and back to town.", "Read a quiet story."),
            )]


def _sha(path):
    digest = hashlib.sha256()
    with env._local(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get(root, url, path, digest):
    env._local(path)
    if not path.is_file():
        from owned_paths import unlinked
        tmp = env._local(path.with_suffix(path.suffix + ".partial"))
        unlinked(tmp)
        env._run("curl", "-q", "--proto", "=https", "-fLsS", "--retry", "2", "-C", "-",
                 "-o", tmp, url, env=env.environment(root), timeout=7200)
        if _sha(tmp) != digest:
            tmp.unlink()
            raise ValueError(f"Bad digest for {url}")
        tmp.rename(path)
    elif _sha(path) != digest:
        raise ValueError(f"Modified cached file: {path}")


def _prepare(root, dest, flash):
    cache = env._local(root / "data/artpipe/cache/qwen-tools" / SOX)
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / (SOX + ".tar.gz")
    _get(root, f"https://codeberg.org/sox_ng/sox_ng/releases/download/{SOX}/{archive.name}",
         archive, ARCHIVE)
    sox = env._local(cache / "sox")
    receipt = env._local(cache / "sox.sha256")
    if not receipt.exists():
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            build = Path(folder)
            options = dict(cwd=build, env=dict(env.environment(root), CFLAGS="-O2 -std=gnu11"), timeout=7200)
            env._run("tar", "--strip-components=1", "-xzf", archive, **options)
            env._run("./configure", f"--prefix={cache}", "--disable-shared", "--enable-static",
                     "--disable-dependency-tracking", "--without-libltdl", "--without-magic",
                     "--without-png", "--without-fftw", "--without-ladspa", "--disable-openmp",
                     "--without-dolbyb", "--without-ebur128", "--disable-symlinks", **options)
            env._run("make", "-j4", **options)
            shutil.copy2(build / "src/sox_ng", sox)
            shutil.copy2(build / "COPYING", cache / "COPYING.sox")
            env._atomic(receipt, _sha(sox).encode())
    if _sha(sox) != receipt.read_text():
        raise ValueError("Modified SoX build")
    (dest / "bin").mkdir()
    shutil.copy2(sox, dest / "bin/sox")
    shutil.copy2(env._local(cache / "COPYING.sox"), dest / "COPYING.sox")
    if flash:
        if sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64"):
            raise ValueError(
                f"Prebuilt FlashAttention kernel targets {KERNEL_SPEC['os']}-{KERNEL_SPEC['arch']} "
                f"({KERNEL_SPEC['torch_abi']}, SM >= {KERNEL_SPEC['min_sm']}); rerun with --sox-only for PyTorch SDPA"
            )
        files = env._local(cache / BUILD)
        files.mkdir(exist_ok=True)
        _get(root, KERNEL + "/metadata.json", files / "metadata.json", METADATA)
        metadata = json.loads((files / "metadata.json").read_text())
        folder = dest / "flash_attn"
        folder.mkdir()
        shutil.copy2(files / "metadata.json", folder / "metadata.json")
        for name in ("__init__.py", "_ops.py", "flash_attn_interface.py", "bert_padding.py",
                     metadata["id"] + ".abi3.so"):
            digest = base64.b64decode(metadata["digest"]["files"][name]).hex()
            _get(root, KERNEL + "/" + name, files / name, digest)
            try:
                os.link(files / name, folder / name)
            except OSError:
                with (files / name).open("rb") as source, (folder / name).open("xb") as target:
                    shutil.copyfileobj(source, target)


def resolve(root, data):
    """An immutable package directory stays usable by an already running voice worker."""
    if not data:
        return None
    key = json.loads(data)["id"]
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid Qwen tool pin")
    folder = env._local(root / "packages/qwen-tools" / key)
    if not env._local(folder / "bin/sox").is_file():
        raise ValueError("Missing pinned Qwen tools")
    return folder


def _probe(folder, output, flash):
    import numpy as np
    from sound import _acting

    version = env._run(folder / "bin/sox", "--version").strip()
    if "14.9.0.1" not in version:
        raise ValueError(f"Unexpected SoX build: {version}")
    job = dict(cases()[0], device="cuda" if flash else "auto")
    audio = _acting(job, output, addons=folder)
    lines = (output / "speech.log").read_text(errors="replace").splitlines()
    report = next(json.loads(line) for line in lines if line.startswith('{"qwen_seconds":'))
    rows = report["cases"]
    passed = sum(row["ok"] and bool(row["flash_calls"]) == flash for row in rows)
    if (not np.isfinite(audio).all() or not audio.any() or passed != len(cases())
            or any("SoX could not be found" in line for line in lines)):
        raise ValueError(f"Voice smoke failed: {report}")
    return dict(report, sox=version, passed=passed, slowest=max(rows, key=lambda r: r["seconds"])["voice"])


def install(root, *, flash, apply):
    base = env._local(root / env.STATE)
    with render_lock(base / "voice.lock"), tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp) / "tools"
        folder.mkdir()
        _prepare(root, folder, flash)
        before = env._freeze(root, root / "comfyui/.venv")
        smoke = _probe(folder, Path(tmp), flash)
        result = dict(ok=True, applied=False, smoke=smoke)
        if not apply:
            return result
        print(json.dumps({"comfy": "voice", "smoke": smoke}), file=sys.stderr, flush=True)
        return _activate(root, folder, before, flash, result)


def _activate(root, folder, before, flash, result):
    # A running worker keeps its immutable package. The atomic selection
    # changes only what future workers will load, without occupying the GPU.
    with render_lock(root / env.STATE / "environment.lock"):
        state, freeze = env._clean(root, allow_drift=True)
        if freeze != before:
            raise ValueError("ComfyUI packages changed during the Qwen probe")
        backup = env._snapshot(root, state, freeze)
        key = env._digest(_sha(folder / "bin/sox") + (METADATA if flash else ""))
        dest = env._local(root / "packages/qwen-tools" / key)
        with ExitStack() as undo:
            if not dest.exists():
                env._move(undo, folder, dest)
            else:
                for path in folder.rglob("*"):
                    if path.is_file() and _sha(dest / path.relative_to(folder)) != _sha(path):
                        raise ValueError("Modified installed Qwen tools")
            env._optional_file(undo, root / POINTER, env._json({"id": key}))
            resolve(root, (root / POINTER).read_bytes())
            undo.pop_all()
    return dict(result, applied=True, snapshot=backup.name, path=dest.relative_to(root).as_posix())


def restore_selection(root, snapshot, undo):
    """Restore only the immutable package selection from a checked snapshot."""
    saved = json.loads(env._local(snapshot / "qwen.json").read_bytes())
    data = env._json(saved) if saved else None
    resolve(root, data)
    path = root / POINTER
    env._optional_file(undo, path, data)
    if (path.read_bytes() if path.exists() else None) != data:
        raise ValueError("Failed to restore Qwen tool selection")


def rollback(root, name):
    """Recover voice tools without reverting later ComfyUI or model changes."""
    base = env._local(root / env.STATE)
    with render_lock(base / "voice.lock"), render_lock(base / "environment.lock"):
        path, _, _ = env._saved(root, name)
        state, freeze = env._clean(root, allow_drift=True)
        backup = env._snapshot(root, state, freeze)
        with ExitStack() as undo:
            restore_selection(root, path, undo)
            undo.pop_all()
        return dict(ok=True, voice_only=True, verified=True, restored=path.name, snapshot=backup.name)
