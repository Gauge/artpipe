"""Validate workflow plans and their referenced files without loading a model."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/artpipe"))

from PIL import Image, ImageDraw
import chain_recipes
import contract
from main import ROUTE, validate
import vid2sheet


def image(path, mask=False):
    frame = Image.new("L" if mask else "RGBA", (64, 64), 0 if mask else "#182a47")
    ImageDraw.Draw(frame).ellipse((16, 16, 46, 46), fill=255 if mask else "#dbad73")
    frame.save(path)


def delivery(path, media, producer):
    """Create an input with the required container and a small, predictable shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    if media == "image":
        image(path, "masks" in path.parts)
    elif media in ("sequence", "directory"):
        folder = path.parent / "frames" if media == "sequence" else path
        folder.mkdir(exist_ok=True)
        for i in range(3):
            image(folder / f"{i:04d}.png")
        if media == "sequence":
            vid2sheet.write_sequence(path.parent, 3, 12, (64,64), (32,32), "center", False, "normal")
    elif media == "audio":
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            pcm = b"".join(struct.pack("<h", (i % 43 - 21) * 107) for i in range(24000))
            wav.writeframes(pcm)
    elif media == "video":
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-filter_threads", "2", "-f", "lavfi",
                        "-i", "color=c=teal:s=64x64:r=12:d=0.25", "-threads", "2", "-c:v", "mpeg4",
                        "-pix_fmt", "yuv420p", str(path)], check=True)
    elif media == "glb":
        gltf = {"asset": {"version": "2.0"}}
        if producer == "retarget":
            gltf["animations"] = [{"name": "walk"}]
        data = json.dumps(gltf).encode()
        data += b" " * (-len(data) % 4)
        path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, len(data) + 20, len(data), b"JSON") + data)
    elif media == "hdr":
        # The hand-off checks the EXR signature. Blender renders the real panorama in the trial.
        path.write_bytes(b"\x76\x2f\x31\x01\x02\0\0\0")
    elif media == "cues":
        path.write_text(json.dumps([{"start": 0, "end": 1, "text": "A sample line."}]))
    elif media == "json" and path.name == "tracks.json":
        path.parent.joinpath("masks").mkdir(exist_ok=True)
        rows = []
        for i in range(3):
            leaf = f"masks/ball-{i:04d}.png"
            image(path.parent / leaf, mask=True)
            rows.append({"ball": {"mask":leaf, "bounds":[16,16,47,47]}})
        path.write_text(json.dumps({"size": [64,64], "frames": rows}))
    else:
        # Contract-only metadata hand-offs here. The finished-media trial checks content.
        path.write_text("{}")


def check(goal, path):
    path.mkdir()
    slots = {}
    job = validate({"goal": goal}, slots=slots)
    used = {}
    edges = defaultdict(list)
    for step in job["steps"]:
        label = step["id"]
        for owner, key in contract.paths(step):
            ref = owner[key]
            if ref.startswith("@"):
                name = ref[1:].split("/", 1)[0]
                producer = used[name]
                leaf, media = contract.reference(ref, used)
                if not leaf:
                    leaf = producer["named"]["primary"]["path"] or {
                        "image": "asset.png", "audio": "asset.wav", "glb": "asset.glb",
                        "video": "video.mp4", "sequence": "frames.json",
                    }.get(media, "asset.json")
                target = path / name / leaf
                delivery(target, media, producer["kind"])
                producer["resolved"][ref] = target
                edges[label].append({"source": ref, "type": media})
            elif ref.startswith("$"):
                formats = {"image": "png", "audio": "wav"}
                media = slots[ref[1:]][0]
                leaf = "inputs/" + ref[1:] + "." + formats[media]
                delivery(path / leaf, media, None)
                owner[key] = leaf
        contract.check_inputs(step, used, lambda value: path / value)
        used[label] = {**contract.declaration(step, used), "resolved": {}}
    return {"state": "stand-in pass", "edges": dict(edges), "steps": len(job["steps"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    results = {}
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        for goal in chain_recipes.RECIPES:
            route = chain_recipes.route(goal, ROUTE.keys())
            if route["missing_kinds"]:
                results[goal] = {"state": "awaiting integration", "missing_kinds": route["missing_kinds"]}
                continue
            try:
                results[goal] = check(goal, Path(temp) / goal)
            except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
                results[goal] = {"state": "failed", "error": str(exc)}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2) + "\n")
    for goal, result in results.items():
        print(goal, result["state"], result.get("error", ""))
    return int(any(r["state"] == "failed" for r in results.values()))


if __name__ == "__main__":
    sys.exit(main())
