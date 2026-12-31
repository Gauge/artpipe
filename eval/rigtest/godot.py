"""Generate a Godot 4 interoperability test from the flat-lit export files."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess

from PIL import Image

from render import FPS, compare, ffmpeg_codec, flat_rgb, sheet
from rig import Renderer, affine, clips_for, light_at, pose
from stack import load_stack

import numpy as np


GODOT = "org.godotengine.Godot"
SECONDS = 4
FRAME_COUNT = FPS * SECONDS
SAMPLE_FRAMES = (0, 24, 48, 72)


def write_project(bundle, project, max_size):
    stack = load_stack(bundle, max_size)
    if not stack.flatlit:
        raise ValueError("The Godot test needs a flat-lit export")
    modes = clips_for(stack)
    stack.layers = [layer for layer in stack.layers if layer.role != "shadow"]
    layers = {layer.name: index for index, layer in enumerate(stack.layers)}
    width, height = stack.size
    for child in ("paint", "clips"):
        (project / child).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("godot_scene.gd"), project / "scene.gd")
    (project / "project.godot").write_text(f"""config_version=5

[application]
config/name="Flat-lit rig comparison"
run/main_scene="res://scene.tscn"

[display]
window/size/viewport_width={width}
window/size/viewport_height={height}
window/stretch/mode="viewport"
window/vsync/vsync_mode=0

[rendering]
renderer/rendering_method="gl_compatibility"
environment/defaults/default_clear_color=Color(0.09804, 0.10980, 0.12941, 1)
""", encoding="utf-8")
    (project / "scene.tscn").write_text("""[gd_scene load_steps=2 format=3]

[ext_resource type="Script" path="res://scene.gd" id="1"]

[node name="Comparison" type="Node2D"]
script = ExtResource("1")
""", encoding="utf-8")
    parent_by_index = [layers.get(layer.parent, -1) for layer in stack.layers]
    rows = []
    for index, layer in enumerate(stack.layers):
        diffuse = f"paint/{index:03d}.png"
        normal = f"paint/{index:03d}-normal.png"
        rgba = layer.image.copy()
        if layer.opacity != 1:
            rgba.putalpha(rgba.getchannel("A").point(lambda a: round(a * layer.opacity)))
        rgba.save(project / diffuse)
        Image.fromarray(np.rint(np.clip((layer.normal + 1) * 127.5, 0, 255)).astype(np.uint8)).save(project / normal)
        rows.append({"name": layer.name, "origin": layer.origin, "pivot": layer.pivot,
                     "parent": parent_by_index[index], "diffuse": diffuse, "normal": normal})

    # Size the point texture to cover the whole canvas over its movement range.
    extent = max(width, height)
    d = np.arange(-extent, extent + 1, dtype=np.float32) / min(width, height)
    atten = 0.13 / (0.13 + d[:, None] ** 2 + d[None, :] ** 2 + 0.28 ** 2)
    Image.fromarray(np.repeat(np.rint(atten[..., None] * 255).astype(np.uint8), 3, axis=-1)).save(project / "point.png")

    motion = "arm_wave" if "arm_wave" in modes else "parallax"
    clips = {"moving": ("rest", "moving"), "night": ("rest", "night"), "motion": (motion, "moving")}
    for mode, (clip, preset) in clips.items():
        frames = []
        for index in range(FRAME_COUNT):
            phase = index / FRAME_COUNT
            matrices, _ = pose(stack, clip, phase)
            world = [matrices[layer.name] @ affine((0, 0), shift=layer.pivot) for layer in stack.layers]
            transforms = []
            for i, matrix in enumerate(world):
                parent = parent_by_index[i]
                local = np.linalg.solve(world[parent], matrix) if parent >= 0 else matrix
                transforms.append(local[:2].T.flatten().tolist())
            direction, color, power, ambient, point = light_at(preset, phase, stack.ambient)
            frames.append({
                "transforms": transforms, "color": list(color), "power": power,
                "ambient": [float(channel) for channel in ambient],
                "angle": math.atan2(direction[1], -direction[0]) - math.pi / 2,
                "height": point[2] * min(stack.size) if point else float(direction[2]),
                "point": [point[0] * width, point[1] * height] if point else None,
            })
        (project / "clips" / f"{mode}.json").write_text(json.dumps({"layers": rows, "frames": frames}),
                                                      encoding="utf-8")
    return stack, clips


def capture(project, mode, size, nested):
    movie = project.parent / f"{mode}.avi"
    if movie.is_file():
        movie.unlink()
    arguments = ["flatpak", "run", f"--filesystem={project.parent}", GODOT, "--path", str(project),
                 "--rendering-method", "gl_compatibility", "--audio-driver", "Dummy", "--disable-vsync",
                 "--write-movie", str(movie), "--fixed-fps", str(FPS), "--quit-after", str(FRAME_COUNT), "--", mode]
    if nested:
        width, height = size
        arguments = ["gamescope", "--backend", "headless", "-w", str(width), "-h", str(height), "--"] + arguments
    log_path = project.parent / f"{mode}.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(arguments, check=True, stdout=log, stderr=subprocess.STDOUT)
    if not movie.is_file():
        raise RuntimeError(f"Godot did not write {movie.name}; see {log_path}")
    return movie


def compare_movie(stack, movie, out, clip, preset):
    command = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(movie), "-an", "-vf",
               "select=" + "+".join(fr"eq(n\,{i})" for i in SAMPLE_FRAMES),
               "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.check_output(command)
    expected = len(SAMPLE_FRAMES) * stack.size[0] * stack.size[1] * 3
    if len(raw) != expected:
        raise RuntimeError(f"Godot capture size does not match planned canvas: got {len(raw)} bytes, expected {expected}")
    readback = np.frombuffer(raw, dtype=np.uint8).reshape(len(SAMPLE_FRAMES), stack.size[1], stack.size[0], 3)
    rig = Renderer(stack)
    metrics, cpu_frames = [], []
    cards = []
    for frame, godot in zip(SAMPLE_FRAMES, readback):
        python_image, _ = rig.render(clip, preset, frame / FRAME_COUNT, depth_falloff=False)
        godot_image = Image.fromarray(godot).convert("RGBA")
        cpu = flat_rgb(python_image)
        cpu_frames.append(np.asarray(cpu))
        cards.extend(((f"Godot · Frame {frame}", godot_image), (f"Python · Frame {frame}", python_image)))
        metrics.append({"frame": frame, **compare(godot_image, cpu.convert("RGBA"))})
    # The comparison shares a backdrop even when the asset stack is transparent.
    sheet(cards, out / f"{movie.stem}_comparison.png", columns=2)
    codec = ffmpeg_codec()
    command = ["ffmpeg", "-v", "error", "-y", "-filter_threads", "1", "-threads", "1", "-i", str(movie), "-an",
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", codec, "-threads", "2"]
    command += ["-crf", "18"] if codec == "libx264" else ["-b:v", "4M"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie.with_suffix(".mp4"))]
    subprocess.run(command, check=True)
    godot_change = (readback[1].astype(np.float32) - readback[3]).mean(axis=-1).ravel()
    python_change = (cpu_frames[1].astype(np.float32) - cpu_frames[3]).mean(axis=-1).ravel()
    temporal_corr = None
    if min(godot_change.std(), python_change.std()) > 1e-6:
        temporal_corr = round(float(np.corrcoef(godot_change, python_change)[0, 1]), 3)
    return {"frames": metrics, "quarter_to_three_quarter_change_correlation": temporal_corr}


def run(bundle, out, max_size, modes, provisional, nested):
    project = out / "project"
    manifest = bundle / "flatlit.json"
    fingerprint = sha256(manifest.read_bytes()).hexdigest()
    stack, clips = write_project(bundle, project, max_size)
    if sha256(manifest.read_bytes()).hexdigest() != fingerprint:
        raise RuntimeError("Export changed during load; wait for the current write to finish")
    results = {"input": str(bundle.resolve()), "folder": out.name, "size": stack.size,
               "manifest_sha256": fingerprint, "provisional": provisional, "results": {},
               "limitations": "Same albedo, normals, light path and pose. Godot uses CanvasTexture shading. "
                              "This comparison omits cast-shadow plates and Python depth falloff."}
    for mode in modes:
        movie = capture(project, mode, stack.size, nested)
        clip, preset = clips[mode]
        results["results"][mode] = compare_movie(stack, movie, out, clip, preset)
        print(f"{mode}: {movie.with_suffix('.mp4')}", flush=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-size", type=int, default=512)
    parser.add_argument("--mode", choices=("moving", "night", "motion"), action="append")
    parser.add_argument("--nested", action="store_true", help="Record on the headless Gamescope display")
    parser.add_argument("--provisional", action="store_true")
    args = parser.parse_args()
    run(args.bundle, args.output.resolve(), args.max_size, args.mode or ["moving", "night", "motion"],
        args.provisional, args.nested)
