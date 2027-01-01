"""Exercise the public CLI in a disposable checkout with no models or workers."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]


def art(*args, data=None, exit_code=0):
    print("python art.py", *args, flush=True)
    result = subprocess.run(
        [sys.executable, "art.py", *args],
        cwd=ROOT,
        env={
            **os.environ,
            "ARTPIPE_HOME": str(ROOT),
            "ARTPIPE_COMFY_URL": "http://127.0.0.1:31988",
            "ARTPIPE_GPU_DEVICE": "cpu",
        },
        input=json.dumps(data) if data is not None else "",
        capture_output=True,
        encoding="utf-8",
    )
    assert result.returncode == exit_code and "Traceback" not in result.stderr, result
    reply = json.loads(result.stdout)
    assert reply["ok"] == (exit_code == 0), reply
    return reply


def main():
    assert art("setup")["ask"]
    assert art("list")["kinds"]
    assert art("route", "--full")["blocks"]
    assert art("route", "image")["goal"] == "image"
    assert "image" in art("describe", "image")["step_fields"]
    job = "first-picture"
    plan = art("plan", "-", "--save", job, "--brief", data={
        "goal": "image", "seed": 17, "prompt": "A friendly robot gardener",
        "engine": "klein", "steps": 12, "sampler": "euler", "scheduler": "normal", "size": [1024, 1024],
    })
    assert plan["saved"] and (ROOT / plan["job"]).is_file(), plan
    doctor = art("doctor", "--job", job, exit_code=1)
    assert doctor["not_ok"] and doctor["missing_or_changed"], doctor
    install = art("install", "--dry-run", "--job", job)
    assert install["dry_run"] and not install["ready"] and install["downloaded_bytes"] == 0, install
    art("check")
    package = art("portable")
    with ZipFile(ROOT / package["zip"]) as archive:
        assert "art.py" in archive.namelist() and archive.testzip() is None

    with TemporaryDirectory(prefix="cli-smoke-", dir=ROOT) as folder:
        src = Path(folder) / "square-\u03b4.png"
        image = Image.new("RGBA", (16, 16))
        ImageDraw.Draw(image).rectangle((3, 3, 12, 12), fill=(80, 120, 200, 255))
        image.save(src)
        source = src.relative_to(ROOT).as_posix()
        for kind, data, output in (
            ("atlaspack", {"frames": [source]}, "sheet"),
            ("webimage", {"input": source}, "image"),
        ):
            run = art("make", kind, "-", data=data)
            status = art("status", run["manifest"], "--outputs")
            assert status["state"] == "ok", status
            path = status["outputs"]["asset"][output]["path"]
            with Image.open(ROOT / status["folder"] / "asset" / path) as result:
                result.load()
                assert result.width > 0 and result.height > 0

    if os.name == "nt":
        setup = art("setup", "--tools", "--stage", "cli", exit_code=1)
        assert setup["error"] == "Automatic installation for cli is unavailable on Windows.", setup
        character = art("character", "input/example", exit_code=1)
        assert character["error"] == "The character command is unavailable on Windows.", character


if __name__ == "__main__":
    main()
