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
sys.path.insert(0, str(ROOT / "tools/dev"))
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


def run_graph(address, graph):
    request = Request(f"{address}/api/prompt", data=json.dumps({"prompt": graph}).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        prompt_id = json.load(response)["prompt_id"]
    start = time.monotonic()
    while time.monotonic() - start < 480:
        with urlopen(f"{address}/api/history/{prompt_id}", timeout=10) as response:
            finished = json.load(response).get(prompt_id)
        if finished is not None:
            assert finished["status"]["status_str"] == "success", finished["status"]
            return finished["outputs"]
        time.sleep(1)
    raise TimeoutError(f"CPU Cut out prompt {prompt_id} did not finish in eight minutes")


def get_picture(address, output):
    from PIL import Image

    image, = output["images"]
    params = urlencode({key: image[key] for key in ("filename", "subfolder", "type")})
    with urlopen(f"{address}/api/view?{params}", timeout=10) as response:
        with Image.open(BytesIO(response.read())) as picture:
            return picture.copy()


def load_template(address, name):
    from comfy_templates import prompt_from_template

    with urlopen(f"{address}/api/workflow_templates/Artpipe/{name}.json", timeout=10) as response:
        template = json.load(response)
    with urlopen(f"{address}/api/object_info", timeout=120) as response:
        catalog = json.load(response)
    return prompt_from_template(template, catalog)


def use_picture(graph, filename):
    """Put a picture into the template's own loader, whichever node the template uses for it."""
    from comfy_templates import IMAGE_LOADERS

    load, = (node for node in graph.values() if node["class_type"] in IMAGE_LOADERS)
    load["inputs"]["image"] = filename


def use_known_mask(graph, detector, selection):
    """Replace the detector with a mask file and drop the nodes that need a model."""
    prediction, = (key for key, node in graph.items() if node["class_type"] == detector)
    graph[prediction] = {"class_type": "LoadImageMask", "inputs": {"image": selection, "channel": "red"}}
    for key in list(graph):
        if graph[key]["class_type"] in {"CheckpointLoaderSimple", "CLIPTextEncode", "LoadBackgroundRemovalModel"}:
            graph.pop(key)


def check_mask_polarity(address, input_dir, graphs=None):
    """Run the real save and preview nodes on the processor using a known mask."""
    from PIL import Image, ImageDraw
    from comfy_workflows import FOREGROUND, NAMED

    tag = uuid4().hex
    source = f"cutout-polarity-picture-{tag}.png"
    selection = f"cutout-polarity-mask-{tag}.png"
    color = (37, 79, 183)
    Image.new("RGB", (64, 64), color).save(input_dir / source)
    mask = Image.new("RGB", (64, 64), (0, 0, 0))
    ImageDraw.Draw(mask).rectangle((0, 0, 31, 63), fill=(255, 255, 255))
    mask.save(input_dir / selection)
    for name, detector in ((NAMED, "SAM3_Detect"), (FOREGROUND, "RemoveBackground")):
        graph = load_template(address, name) if graphs is None else graphs[name]
        use_picture(graph, source)
        use_known_mask(graph, detector, selection)
        save, = (key for key, node in graph.items() if node["class_type"] == "SaveImage")
        graph[save]["inputs"]["filename_prefix"] = f"mask-polarity/{name}"
        result = run_graph(address, graph)
        picture = get_picture(address, result[save])
        assert picture.mode == "RGBA", (name, picture.mode)
        assert picture.getpixel((16, 32)) == (*color, 255), (name, "foreground", picture.getpixel((16, 32)))
        assert picture.getpixel((48, 32))[3] == 0, (name, "background", picture.getpixel((48, 32)))
        previews = [get_picture(address, result[key]) for key, node in graph.items()
                    if node["class_type"] == "PreviewImage"]
        assert len(previews) == 2, name
        assert all(preview.getpixel((16, 32))[:3] == color for preview in previews), name
        assert {preview.getpixel((48, 32))[:3] for preview in previews} == {(255, 0, 255), (24, 24, 24)}, name
        print(f"{name} saved and previewed the foreground selected by the known mask.")


def cutout(root, env, art, address):
    from PIL import Image, ImageDraw
    from comfy_workflows import FOREGROUND

    inputs = root / "comfyui/input"
    inputs.mkdir(parents=True, exist_ok=True)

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
    original = Image.new("RGB", size, (247, 241, 232))
    ImageDraw.Draw(original).ellipse((54, 54, 201, 201), fill=colour)
    original.save(inputs / filename)

    graph = load_template(address, FOREGROUND)
    use_picture(graph, filename)
    save, = (key for key, node in graph.items() if node["class_type"] == "SaveImage")
    start = time.monotonic()
    output = run_graph(address, graph).get(save, {})
    images = [item for item in output.get("images", [])
              if item["type"] == "output" and item["filename"].startswith("transparent_")]
    assert len(images) == 1, output
    image = get_picture(address, {"images": images})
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
    parser.add_argument("--cutout", action="store_true", help="install BiRefNet and run the foreground template on the processor")
    options = parser.parse_args()
    from comfy_templates import comfy_workflows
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
        links = started["templates"]
        assert list(links) == list(comfy_workflows.TITLES.values()), links
        with urlopen(f"{ADDRESS}/api/workflow_templates", timeout=10) as response:
            templates = json.load(response)["Artpipe"]
        assert set(templates) == set(comfy_workflows.TITLES), templates
        for address in links.values():
            assert address.startswith(f"{ADDRESS}/?template="), address
            with urlopen(address, timeout=10) as response:
                assert response.status == 200 and "text/html" in response.headers["Content-Type"], address
        check_mask_polarity(ADDRESS, root / "comfyui/input")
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
