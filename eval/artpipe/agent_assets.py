"""CPU fixtures and output gates. Run with the Artpipe interpreter, outside the agent."""

import json
from pathlib import Path
import sys

# Use the evaluator's copy of these checks, never code the agent could have edited.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools/artpipe"))
from runs import Run, sha


def prepare(root, name, task):
    """Produce small, original inputs without model calls or checked-in media."""
    if sys.version_info < (3, 11):
        raise RuntimeError("Artpipe hashing requires Python 3.11+ in ARTPIPE_HOME")
    from PIL import Image, ImageDraw

    inputs = root / "input"
    inputs.mkdir(exist_ok=True)
    if name == "pixel":
        image = Image.new("RGBA", (128, 128))
        pen = ImageDraw.Draw(image)
        for x in (34, 74):
            pen.rectangle((x, 88, x + 19, 115), "#24344b")
        pen.rounded_rectangle((16, 24, 111, 95), 15, "#4dad99", "#24344b", 6)
        pen.rectangle((34, 44, 93, 71), "#24344b")
        for x in (42, 74):
            pen.ellipse((x, 51, x + 11, 62), "#fff8de")
        pen.rectangle((60, 12, 67, 23), "#24344b")
        pen.ellipse((56, 4, 71, 18), "#f9d65a")
        image.save(inputs / "robot.png")
    elif name == "parallax":
        sky = Image.new("RGBA", (128, 72), "#f9d5ac")
        ImageDraw.Draw(sky).ellipse((84, 12, 101, 29), "#fff8de")
        sky.save(inputs / "sky.png")
        for label, y, color in (("hills", 28, "#5b7595"), ("grass", 53, "#35654d")):
            layer = Image.new("RGBA", sky.size)
            ImageDraw.Draw(layer).polygon([(0, y+10), (42, y), (85, y+12), (127, y),
                                           (127, 71), (0, 71)], color)
            layer.save(inputs / (label + ".png"))
    elif name == "repair":
        image = Image.new("RGBA", (32, 24), "#24344b")
        ImageDraw.Draw(image).rectangle((6, 4, 25, 19), "#fff8de")
        image.save(inputs / "panel.png")
        (inputs / "broken.json").write_text(json.dumps(task["broken"], indent=2) + "\n")
    return {"inputs": {p.name: sha(p) for p in inputs.iterdir() if p.is_file()},
            "existing_runs": [p.name for p in (root / "output/artpipe").glob("*")]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_run(run, name, spec):
    """Check a single complete run, allowing arbitrary step names."""
    from PIL import Image

    require(run.state["state"] == "ok" and run.state.get("ok", True) is True,
            "manifest incomplete or failed")
    steps = {step["kind"]: step for step in run.steps}

    def asset(kind, companion=""):
        step_id = steps[kind]["id"]
        path = run.verified(step_id, companion)
        require(path.is_file() and path.stat().st_size, "empty output")
        return path

    def metadata(kind, companion=""):
        return json.loads(asset(kind, companion).read_text())

    def used(kind, path):
        inputs = run.done[steps[kind]["id"]]["inputs"].values()
        require(any(run.root / i["path"] == path and i["sha256"] == sha(path) for i in inputs),
                f"{kind} did not use {path.name}")

    if name == "flipbook":
        import flipbook

        sheet = asset("particles")
        with Image.open(sheet) as image:
            image.load()
            require(image.mode == "RGBA" and image.getbbox(), "empty or non-RGBA atlas")
            size = image.size
        atlas = asset("particles", "atlas.json")
        used("flipbook", atlas)
        book = metadata("flipbook")
        derived = flipbook.convert(json.loads(atlas.read_text()), origin="bottom-left",
                                   name=book["name"], actual_size=size)
        require(steps["particles"]["preset"] == "embers" and steps["particles"]["seed"] == 17
                and book == derived and book["loop"] and book["frame_size"] == [96, 96]
                and book["timeline"]["count"] == book["timeline"]["fps"] == 12
                and book["timeline"]["duration_ms"] == 1000, "wrong particle settings or timeline")
    elif name == "pixel":
        used("pixelize", run.root / spec["input"])
        palette = set(spec["palette"])
        info = metadata("pixelize", "pixelize.json")
        with Image.open(asset("pixelize")) as image, Image.open(asset("pixelize", "preview.png")) as preview:
            require(image.size == (32, 32) and image.mode == "RGBA", "wrong sprite size or mode")
            pixels = {color for _, color in image.getcolors(32 * 32)}
            colors = {"#%02x%02x%02x" % p[:3] for p in pixels if p[3]}
            require({p[3] for p in pixels} == {0, 255} and colors <= palette
                    and set(info["palette"]) == palette, "wrong alpha or palette")
            require(preview.size == (128, 128) and preview.convert("RGBA").tobytes()
                    == image.resize((128, 128), Image.Resampling.NEAREST).tobytes(), "wrong preview")
    elif name == "parallax":
        import glbcheck

        scene = asset("parallax")
        used("glbcheck", scene)
        for layer in spec["steps"][0]["layers"]:
            used("parallax", run.root / layer)
        require(steps["parallax"]["layers"] == spec["steps"][0]["layers"] and
                [row["depth"] for row in metadata("parallax", "scene.json")["layers"]] == [-6, -2, 0],
                "incorrect layer order or depth")
        report = metadata("glbcheck")
        inspected = glbcheck.inspect_glb(scene, max_triangles=6)
        require(report["ok"] and report["budget"] == inspected["budget"]
                and inspected["geometry"]["triangles"] == 6 and inspected["self_contained"]["ok"],
                "invalid GLB or budget check")
    elif name == "dialogue":
        import subtitles
        import wavcheck

        voice = steps["voice"]
        used("subtitles", asset("voice", "cues.json"))
        cues = metadata("voice", "cues.json")
        audio = wavcheck.analyze_pcm(*wavcheck.read_wav16(asset("voice")))
        require(voice.get("engine", "kokoro") == "kokoro" and voice.get("voice", "af_heart") == "af_heart"
                and audio["ok"] and audio["channels"] == 1 and audio["sample_rate"] == 48000,
                "incorrect voice or WAV check failed")
        captions = asset("subtitles")
        require([cue["text"] for cue in cues] == [spec["text"]] and cues[0]["start"] == 0
                and abs(cues[-1]["end"] - audio["seconds"]) < .01
                and captions.suffix == ".vtt" and captions.read_text() == subtitles.format_cues(cues, line_length=subtitles.LINE_LENGTH),
                "captions do not match the take")
    elif name == "repair":
        from capabilities.uikit.plan import compute_layout

        used("uikit", run.root / "input/panel.png")
        panel = metadata("uikit")
        layout = compute_layout(32, 24, [6, 4, 6, 4])
        require(all(panel[k] == v for k, v in layout.items()), "wrong nine-slice layout")
    else:
        raise ValueError("unknown task")


def verify(root, name, task, sources):
    for file, digest in sources["inputs"].items():
        path = root / "input" / file
        if not path.is_file() or path.resolve() != path or sha(path) != digest:
            return {"pass": False, "reason": "changed source " + file}
    reason = "no new manifest"
    for manifest in sorted((root / "output/artpipe").glob("*/manifest.json")):
        if manifest.parent.name in sources["existing_runs"]:
            continue
        try:
            run = Run(root, manifest.relative_to(root).as_posix())
            check_run(run, name, task["mock"])
            return {"pass": True}
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            reason = str(exc).replace(str(root), ".")[:180]
    return {"pass": False, "reason": reason}


if __name__ == "__main__":
    action, checkout, name = sys.argv[1:]
    root = Path(checkout)
    task = json.loads((HERE / "tasks" / (name + ".json")).read_text())
    if action == "prepare":
        result = prepare(root, name, task)
    else:
        result = verify(root, name, task, json.load(sys.stdin))
    print(json.dumps(result))
