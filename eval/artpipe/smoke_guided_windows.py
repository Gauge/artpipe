"""Run guided setup in a Windows pseudoconsole and optionally test CPU cutout."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
PORT = 31987
ADDRESS = f"http://127.0.0.1:{PORT}"


def setup(root, env):
    from winpty import PtyProcess

    process = PtyProcess.spawn([os.environ["ComSpec"], "/d", "/c", "art.cmd", "setup", "--guided"],
                               cwd=str(root), env=env, dimensions=(35, 140))
    answers = [
        ("May Artpipe download model files", "no\r"),
        ("How many GiB", "\r"),
        ("Will you use", "\r"),
        ("Continue with setup?", "\r"),
        ("Start ComfyUI now?", "\r"),
    ]
    seen = ""
    try:
        while True:
            try:
                text = process.read()
            except EOFError:
                break
            if not text:
                break
            # Keep the words in the CI log even when a console writes them a few at a time.
            print(text, end="", flush=True)
            seen += text
            while answers and answers[0][0] in seen:
                prompt, answer = answers.pop(0)
                seen = seen.split(prompt, 1)[1]
                process.write(answer)
        code = process.wait()
        if answers or code != 0:
            raise RuntimeError(f"Guided setup exited with {code}; unanswered prompts: {answers}")
    finally:
        process.close()


def cutout(root, env, art, address):
    from PIL import Image, ImageDraw

    # Guided setup left model downloads disabled. This opt-in allows the single
    # ordinary component install below.
    for args in (("setup", "--set", "downloads=yes", "--by", "user"),
                 ("install", "--component", "birefnet")):
        result = subprocess.run([*art, *args], cwd=root, env=env, timeout=480, stdout=subprocess.PIPE)
        report = json.loads(result.stdout)
        assert result.returncode == 0 and report["ok"], report

    size = (256, 256)
    colour = (22, 77, 171)
    filename = f"cutout-smoke-{uuid4().hex}.png"
    inputs = root / "comfyui/input"
    inputs.mkdir(parents=True, exist_ok=True)
    original = Image.new("RGB", size, (247, 241, 232))
    ImageDraw.Draw(original).ellipse((54, 54, 201, 201), fill=colour)
    original.save(inputs / filename)

    # API form of the three nodes wired together by the Cut out screen.
    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": filename}},
        "2": {"class_type": "ArtpipeCutOut", "inputs": {"picture": ["1", 0], "what": ""}},
        "3": {"class_type": "ArtpipeResult", "inputs": {"from_artpipe": ["2", 0]}},
    }
    request = Request(f"{address}/api/prompt", data=json.dumps({"prompt": graph}).encode(),
                      headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urlopen(request, timeout=10) as response:
        prompt = json.load(response)
    prompt_id = prompt["prompt_id"]
    while time.monotonic() - start < 480:
        with urlopen(f"{address}/api/history/{prompt_id}", timeout=10) as response:
            finished = json.load(response).get(prompt_id)
        if finished is not None:
            break
        time.sleep(1)
    else:
        raise TimeoutError(f"CPU Cut out prompt {prompt_id} did not finish in eight minutes")

    assert finished["status"]["status_str"] == "success", finished["status"]
    output = finished["outputs"].get("3", {})
    images = [item for item in output.get("images", [])
              if item["type"] == "output" and item["filename"] == "cutout.png"]
    assert len(images) == 1, output
    params = urlencode({key: images[0][key] for key in ("filename", "subfolder", "type")})
    with urlopen(f"{address}/api/view?{params}", timeout=10) as response:
        with Image.open(BytesIO(response.read())) as image:
            assert image.mode == "RGBA" and image.size == size, (image.mode, image.size)
            alpha = image.getchannel("A")
            # Ignore the boundary, where matting can legitimately use soft alpha.
            core = Image.new("L", size)
            ImageDraw.Draw(core).ellipse((70, 70, 185, 185), fill=255)
            ground = Image.new("L", size, 255)
            ImageDraw.Draw(ground).ellipse((38, 38, 217, 217), fill=0)
            foreground_bins = alpha.histogram(mask=core)
            background_bins = alpha.histogram(mask=ground)
            kept = sum(foreground_bins[250:]) / sum(foreground_bins)
            clear = sum(background_bins[:6]) / sum(background_bins)
            assert image.getpixel((128, 128))[:3] == colour, image.getpixel((128, 128))

    print(f"CPU Cut out finished in {time.monotonic() - start:.1f} s "
          f"with {kept:.1%} opaque foreground and {clear:.1%} transparent background.")
    assert kept >= 0.95 and clear >= 0.99, (kept, clear)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutout", action="store_true", help="install BiRefNet and run the Cut out screen on the CPU")
    options = parser.parse_args()
    root = ROOT / "Artpipe guided smoke"
    root.mkdir()
    tree = subprocess.check_output(["git", "archive", "--format=zip", "HEAD"], cwd=ROOT)
    with ZipFile(BytesIO(tree)) as archive:
        archive.extractall(root)
    env = {**os.environ, "ARTPIPE_HOME": str(root), "ARTPIPE_GPU_DEVICE": "cpu",
           "ARTPIPE_COMFY_URL": ADDRESS}
    env.pop("ARTPIPE_PYTHON", None)
    art = [os.environ["ComSpec"], "/d", "/c", "art.cmd"]
    command = [*art, "comfy"]
    try:
        setup(root, env)
        result = subprocess.check_output([*command, "start", "--profile", "cpu"], cwd=root, env=env)
        started = json.loads(result)
        assert started["ok"] and not started["started"], started
        links = started["screens"]
        assert list(links) == ["Generate pictures", "Change a picture", "Cut out"], links
        with urlopen(f"{ADDRESS}/api/workflow_templates", timeout=10) as response:
            templates = json.load(response)["Artpipe"]
        assert set(templates) >= {"Generate-pictures", "Change-a-picture", "Cut-out"}, templates
        for address in links.values():
            assert address.startswith(f"{ADDRESS}/?template="), address
            with urlopen(address, timeout=10) as response:
                assert response.status == 200 and "text/html" in response.headers["Content-Type"], address
        if options.cutout:
            cutout(root, env, art, ADDRESS)
    finally:
        stopped = subprocess.run([*command, "stop"], cwd=root, env=env, capture_output=True)
        if stopped.stdout:
            result = json.loads(stopped.stdout)
            if sys.exc_info()[0] is None:
                assert result["ok"], result


if __name__ == "__main__":
    main()
