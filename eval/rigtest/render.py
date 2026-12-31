#!/usr/bin/env python3
"""Render animation and lighting probes from exported PNG/JSON files."""

import argparse
from html import escape
import json
import os
from pathlib import Path
import subprocess
import time

# Keep BLAS single-threaded for this CPU demo's small affine matrices.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from PIL import Image, ImageDraw

from rig import Renderer, STRESS_KEYS, STRESS_VALUES, clips_for, motion_kind
from psd import load_psd
from stack import load_stack, resize


FPS = 24
PRESET = {"idle": "source", "head_tilt": "sunset", "arm_wave": "moving",
          "sway": "night", "parallax": "moving", "relight": "moving", "stress": "source"}
LABELS = {"idle": "Idle breathing", "head_tilt": "Head tilt", "arm_wave": "Arm wave",
          "sway": "Hair, cloth and scene sway", "parallax": "Camera parallax pan", "relight": "Moving key light",
          "stress": "Motion stress test",
          "source": "Source lighting", "flat": "Albedo only", "moving": "Moving key", "sunset": "Sunset",
          "night": "Night with a warm point light"}


def flat_rgb(image, background=(25, 28, 33)):
    canvas = Image.new("RGB", image.size, background)
    canvas.paste(image, mask=image.getchannel("A"))
    return canvas


def sheet(frames, output, columns=3):
    width, height = frames[0][1].size
    scale = min(1, 360 / width, 330 / height)
    thumb = (round(width * scale), round(height * scale))
    gap, header = 12, 24
    columns = min(columns, len(frames))
    rows = (len(frames) + columns - 1) // columns
    cell_w, cell_h = thumb[0] + gap, thumb[1] + gap + header
    board = Image.new("RGB", (columns * cell_w + gap, rows * cell_h + gap), "#171b22")
    draw = ImageDraw.Draw(board)
    for i, (label, image) in enumerate(frames):
        x, y = gap + (i % columns) * cell_w, gap + (i // columns) * cell_h
        draw.text((x, y + 4), label, fill="#e9edf4")
        thumb_image = resize(image, thumb)
        board.paste(flat_rgb(thumb_image), (x, y + header))
    board.save(output)


def compare(image, reference):
    if reference is None:
        return None
    # Black backdrop makes alpha gaps count as errors against opaque references.
    diff = np.abs(np.asarray(flat_rgb(image, (0, 0, 0)), dtype=np.int16)
                  - np.asarray(flat_rgb(reference, (0, 0, 0)), dtype=np.int16))
    return {"mae_255": round(float(diff.mean()), 3),
            "pixels_over_8_percent": round(float(np.mean(diff.max(axis=-1) > 8) * 100), 2)}


def ffmpeg_codec():
    listing = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], check=True, capture_output=True, text=True)
    encoders = {line.split()[1] for line in listing.stdout.splitlines() if line.startswith(" V")}
    for codec in ("libx264", "libopenh264"):
        if codec in encoders:
            return codec
    raise RuntimeError("ffmpeg needs a software H.264 encoder (libx264 or libopenh264)")


def count_marked(mask):
    return int(np.count_nonzero(np.asarray(mask) > 127)) if mask is not None else None


def diagnostic_overlay(frame, checks):
    for color, mask in (("#ff37b9", checks.fill), ("#ffac42", checks.seam), ("#36dbff", checks.halo)):
        if mask is not None:
            mark = Image.new("RGBA", frame.size, color)
            frame = Image.composite(mark, frame, mask.point(lambda value: round(value * 0.68)))
    return frame


def render_clip(renderer, clip, directory, seconds, threads, depth_falloff, codec):
    width, height = renderer.stack.size
    preset = PRESET[clip]
    frame_count = round(seconds * FPS)
    stress_keys = {round(phase * frame_count): amount for phase, amount in zip(STRESS_KEYS, STRESS_VALUES)
                   if phase < 1}
    sample_frames = set(stress_keys) if clip == "stress" else {round(i * (frame_count - 1) / 5) for i in range(6)}
    frames, samples, overlays = [], [], []
    best_fill = None
    output = directory / f"{clip}.mp4"
    temporary = output.with_suffix(".partial.mp4")
    comparison_rgb = flat_rgb(renderer.render()[0]) if clip == "relight" else None
    video_width = width * 2 if comparison_rgb else width
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-y", "-filter_threads", "1",
        "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{video_width}x{height}", "-r", str(FPS), "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-an", "-c:v", codec, "-threads", str(threads),
    ]
    command += ["-preset", "fast", "-crf", "18"] if codec == "libx264" else ["-b:v", "4M"]
    command += ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for index in range(frame_count):
                sample = index in sample_frames or index == frame_count // 2
                probe_edges = clip == "stress" and sample
                frame, checks = renderer.render(clip, preset, index / frame_count, depth_falloff, sample, probe_edges)
                video_frame = flat_rgb(frame)
                if comparison_rgb:
                    pair = Image.new("RGB", (video_width, height))
                    pair.paste(comparison_rgb, (0, 0))
                    pair.paste(video_frame, (width, 0))
                    video_frame = pair
                encoder.stdin.write(video_frame.tobytes())
                if sample:
                    label = f"Frame {index} · {index / FPS:.2f} s"
                    if probe_edges:
                        amount = stress_keys.get(index, 0)
                        label += f" · {amount:+.0%} travel"
                    if index in sample_frames:
                        frames.append((label, frame))
                    samples.append({
                        "frame": index, "seconds": round(index / FPS, 3),
                        "uncovered_pixels": int(np.count_nonzero(np.asarray(frame.getchannel("A")) < 250)),
                        "fill_pixels": count_marked(checks.fill), "seam_candidates": count_marked(checks.seam),
                        "halo_candidates": count_marked(checks.halo),
                    })
                    if checks.fill is not None:
                        count = samples[-1]["fill_pixels"]
                        if not best_fill or count > best_fill[0]:
                            best_fill = (count, index, frame, checks)
                    if probe_edges and index in sample_frames:
                        overlays.append((label, diagnostic_overlay(frame, checks)))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"ffmpeg failed while writing {output.name}")
        except BaseException:
            encoder.terminate()
            encoder.stdin.close()
            encoder.wait()
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(output)
    sheet(frames, directory / f"{clip}.png")
    if overlays:
        sheet(overlays, directory / "stress_overlay.png")
    fill_preview = bool(best_fill and best_fill[0] > samples[0]["fill_pixels"])
    if fill_preview:
        _, index, frame, checks = best_fill
        sheet([(f"Frame {index}", frame), ("Diagnostic overlay", diagnostic_overlay(frame, checks))],
              directory / f"{clip}_fill.png")
    return {"clip": clip, "preset": preset, "frames": frame_count,
            "max_uncovered_pixels": max(sample["uncovered_pixels"] for sample in samples),
            "start_visible_fill_pixels": samples[0]["fill_pixels"],
            "peak_visible_fill_pixels": best_fill[0] if best_fill else None,
            "fill_preview": fill_preview, "samples": samples}


def block_evidence(stack, result, centre_limbs):
    clips = {clip["clip"]: clip for clip in result["clips"]}
    stress = clips.get("stress")
    relight = clips.get("relight")
    probe = stress or next(iter(clips.values()))

    def frame_link(clip, sample):
        return [f"{LABELS[clip['clip']]} frame {sample['frame']}", f"{clip['clip']}.mp4#t={sample['seconds']}"]

    def peak(key):
        return max(probe["samples"], key=lambda sample: sample[key] or 0)

    rest_sample = probe["samples"][0]
    stressed_sample = probe["samples"][2]
    kinds = {motion_kind(layer) for layer in stack.layers}
    articulated = sum(layer.role in {"part", "character_part", "figure"} for layer in stack.layers)
    shadows = [layer for layer in stack.layers if layer.role == "shadow"]
    assigned = sum(layer.caster is not None for layer in shadows)
    over = result["rest_vs_source"]
    order_baseline = f"Rest replay averaged {over['mae_255']}/255 RGB error against the source." if over else "The exported back-to-front order replays at rest."
    seam = peak("seam_candidates")
    halo = peak("halo_candidates")
    fill = peak("fill_pixels")
    holes = peak("uncovered_pixels")
    edge_text = (f"{halo['halo_candidates']:,} peak outlier edge pixels. The cyan marks compare translucent "
                 "edge colour with nearby opaque pixels and can include intended ink or rim light."
                 if stress else "The alpha edge overlay is available with the stress clip.")
    order_text = (f"{seam['seam_candidates']:,} peak contrasting internal overlaps. Joint stretch or real "
                  "order conflicts can both mark amber. Draw order stays fixed during motion."
                  if stress else "Draw order stays fixed during motion.")
    if fill["fill_pixels"] is None:
        fill_text = "Filled-pixel visibility could not be measured because this export supplied neither original plates nor completion masks."
    elif stack.artist_key:
        fill_text = (f"{fill['fill_pixels']:,} previously overlapped artist-drawn pixels visible at peak. "
                     "The rest-overlap mask replaces a generated completion mask for this reference.")
    else:
        fill_text = f"{rest_sample['fill_pixels']:,} filled pixels at rest and {fill['fill_pixels']:,} at peak."
    shadow_text = (f"{len(shadows)} Multiply plate(s) move with the key." if shadows
                   else "The stack uses material normals for relighting.")
    shadow_limits = (f"{assigned}/{len(shadows)} plates declare casters. The rig shifts the plates as 2D masks; receiver "
                     "geometry and penumbra stay fixed." if shadows else "The export supplied no separate cast-shadow plates.")
    delta = result["flat_vs_source_look"]["mae_255"]
    light_limits = ("Reconstruction and lighting contrast do not measure residual baked light without a reference albedo."
                    if stack.flatlit else "Legacy RGB retains baked light. The albedo-only panel shows that input.")
    coverage_limit = (f"The transparent canvas is intentional. The rest pose has {result['rest_uncovered_pixels']:,} "
                      f"pixels below 250/255 alpha, with a sampled peak of {holes['uncovered_pixels']:,}."
                      if stack.artist_key else
                      f"{holes['uncovered_pixels']:,} peak pixels below 250/255 output alpha in sampled frames. "
                      "Opaque backdrops can cover local part gaps.")
    if stack.artist_key:
        light_limits = "The rig omits named painted effect leaves during new lighting. Base paint can retain shading, and normals are derived from its raster."
        shadow_limits = "The PSD supplies painted local shadows and highlights. Its layers do not declare separate scene cast shadows."
    light_fit = stack.light_fit.get("r2")
    if light_fit is not None:
        light_limits += f" The exporter reports a Lambert fit R² of {light_fit:.3f}."
    elif stack.light_fit:
        light_limits += " The exporter reports no samples for fitting the source light."
    no_movable = kinds <= {"background", "shadow", "attached"}
    return [
        {"block": "Find", "held": f"{len(stack.layers)} visible layers with {articulated} articulated parts.",
         "limits": (f"Center pivots on {', '.join(centre_limbs)} can pull joints apart."
                    if centre_limbs else "Coverage establishes what was exported. Part recall needs an independent key.")
         + (" The stress clip holds its pose because the export contains no independently movable part."
            if no_movable else " Character limb and head probes are absent on this scene-only stack."
            if not kinds & {"head", "arm", "limb"} else ""),
         "frames": [frame_link(probe, rest_sample), frame_link(probe, stressed_sample)]},
        {"block": "Edge", "held": "Translucent edges stay in the straight-alpha stack through movement.",
         "limits": edge_text, "frames": [frame_link(probe, halo)]},
        {"block": "Order", "held": order_baseline, "limits": order_text, "frames": [frame_link(probe, seam)]},
        {"block": "Shadow", "held": shadow_text, "limits": shadow_limits,
         "frames": [frame_link(relight, relight["samples"][2])] if relight else [["Light comparison", "relight_compare.png"]]},
        {"block": "Fill", "held": fill_text,
         "limits": coverage_limit,
         "frames": [frame_link(probe, fill), frame_link(probe, holes)]},
        {"block": "Light split", "held": (f"Flat versus source-look RGB MAE is {delta}/255 in the same pose."
                                        if stack.flatlit else "Source replay and stand-in normals exercise both lighting paths."),
         "limits": light_limits,
         "frames": [["Albedo only", "flat.png"], ["Source and relight", "relight_compare.png"]]},
    ]


def report(directory, result):
    title = escape(result["title"])
    sections = []
    for clip in result["clips"]:
        key = clip["clip"]
        fill = ""
        if clip["peak_visible_fill_pixels"] is not None:
            fill = (f" Visible completed pixels at start / peak "
                    f"{clip['start_visible_fill_pixels']:,} / {clip['peak_visible_fill_pixels']:,}.")
        preview = f'<p><a href="{key}_fill.png">Visible completion overlay</a></p>' if clip["fill_preview"] else ""
        if key == "stress":
            preview += ('<details open><summary>Diagnostic overlay</summary>'
                        '<p>Magenta marks visible completion, amber marks contrasting layer joins, and cyan marks edge-colour outliers.</p>'
                        '<a href="stress_overlay.png"><img loading="lazy" src="stress_overlay.png" alt="Stress frames with diagnostic tints"></a></details>')
            fill += " Limbs test ±30° and ±42°. Heads test ±15° and ±21°. Angles are local to each joint."
        if key == "relight":
            fill += " Source lighting on the left and moving key on the right."
        sections.append(
            f'<section><h2>{LABELS[key]}</h2><p>{LABELS[clip["preset"]]} · {clip["frames"]} frames · 24 fps.'
            f' Peak uncovered pixels {clip["max_uncovered_pixels"]:,}.{fill}</p>'
            f'<video controls preload="metadata" loop playsinline src="{key}.mp4"></video>'
            f'<a href="{key}.png"><img loading="lazy" src="{key}.png" alt="{LABELS[key]} contact sheet"></a>{preview}</section>'
        )
    metrics = []
    for key, pretty in (("rest_vs_source", "Rig source look versus source.png"),
                        ("export_vs_source", "Export composite versus source.png"),
                        ("rest_vs_export", "Rig source look versus export composite")):
        metric = result[key]
        if metric:
            metrics.append(f"<li>{pretty} · mean error {metric['mae_255']}/255 · "
                           f"{metric['pixels_over_8_percent']}% of pixels with a channel error over 8.</li>")
    notes = "".join(f"<li>{escape(note)}</li>" for note in result["notes"])
    attribution = ""
    if result["credit"]:
        notice = escape(result["credit"]).replace("\n", "<br>")
        attribution = f'<section><h2>Artist credit</h2><p>{notice}</p><p>Rig preview changes include joint motion, diagnostics and lighting.</p></section>'
    block_rows = []
    for finding in result["blocks"]:
        links = " · ".join(f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'
                           for label, href in finding["frames"])
        block_rows.append(f"<tr><th scope='row'>{escape(finding['block'])}</th><td>{escape(finding['held'])}</td>"
                          f"<td>{escape(finding['limits'])}</td><td>{links}</td></tr>")
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 2D rig test</title>
<style>
* {{box-sizing:border-box}} body {{margin:0 auto;padding:2rem 1rem 4rem;max-width:1100px;background:#101318;
color:#e9edf4;font:16px/1.5 system-ui,sans-serif}} h1,h2 {{line-height:1.15}} p,li {{color:#c3cbd7}}
img,video {{width:100%;max-height:75vh;object-fit:contain}} video {{background:#080a0c}}
section {{border-top:1px solid #39434f;margin-top:2rem;padding-top:1rem}} a {{color:#9acbfd}}
.table {{overflow:auto}} table {{border-collapse:collapse;text-align:left;min-width:650px}}
th,td {{padding:.65rem;vertical-align:top;border-bottom:1px solid #39434f}} summary {{cursor:pointer}}
</style>
<h1>{title}</h1>
<p>{escape(result['mode'])} · {result['size'][0]} × {result['size'][1]} · {result['layers']} layers</p>
<p>Local development output. Input image rights remain with their respective owners.</p>
<h2>Lighting at rest</h2>
<a href="lighting.png"><img src="lighting.png" alt="Source, recomposite, albedo and relighting comparison"></a>
<p><a href="flat.png">Full-size albedo-only pass</a> · <a href="relight_compare.png">Source lighting beside the moving key</a></p>
<ul>{''.join(metrics)}{notes}</ul>
<h2>Building blocks under motion</h2>
<div class="table"><table><thead><tr><th>Block</th><th>What held up</th><th>What the probe exposed</th><th>Frame references</th></tr></thead>
<tbody>{''.join(block_rows)}</tbody></table></div>
{''.join(sections)}
{attribution}
<p><a href="metrics.json">Render metrics and input provenance</a></p>
</html>"""
    (directory / "index.html").write_text(page, encoding="utf-8")


def render_example(source, out, max_size, seconds, threads, selected=None, depth_falloff=True, bindings=None):
    if source.resolve() == out.resolve():
        raise ValueError("Output directory must differ from the input export")
    start = time.monotonic()
    codec = ffmpeg_codec()
    is_psd = source.is_file() and source.suffix.lower() == ".psd"
    if bindings and not is_psd:
        raise ValueError("Rig bindings apply to PSD input")
    stack = load_psd(source, max_size, bindings) if is_psd else load_stack(source, max_size)
    renderer = Renderer(stack)
    clips = clips_for(stack)
    if selected:
        absent = set(selected) - set(clips)
        if absent:
            raise ValueError(f"Input does not support clips {', '.join(sorted(absent))}")
        clips = list(dict.fromkeys(selected))
    out.mkdir(parents=True, exist_ok=True)
    rest, _ = renderer.render()
    plates = []
    if stack.source:
        plates.append(("Source image", stack.source))
    if stack.composite:
        plates.append(("Export composite", stack.composite))
    plates.append(("Rig source look", rest))
    stills = {}
    for preset in ("flat", "moving", "sunset", "night"):
        frame, _ = renderer.render(preset=preset, phase=0.25, depth_falloff=depth_falloff)
        plates.append((LABELS[preset], frame))
        stills[preset] = frame
    sheet(plates, out / "lighting.png")
    stills["flat"].save(out / "flat.png")
    sheet([("Source lighting", rest), ("Moving key · quarter cycle", stills["moving"])], out / "relight_compare.png")

    names = {layer.name for layer in stack.layers}
    notes = list(stack.notes)
    for layer in stack.layers:
        if layer.parent and layer.parent not in names:
            notes.append(f"Missing visible parent {layer.parent!r} for {layer.name!r}. Rendered at root.")
        if layer.caster and layer.caster not in names:
            notes.append(f"Missing shadow caster {layer.caster!r} for {layer.name!r}.")
    centre_limbs = [layer.name for layer in stack.layers
                    if motion_kind(layer) in {"arm", "head"} and layer.pivot_source in {"centre", "center"}]
    if centre_limbs:
        notes.append(f"Exported center pivots used for {', '.join(centre_limbs)}. Joint positions may drift on rotation.")
    if renderer.fill:
        notes.append("Visible completion uses supplied completion masks or RGB and alpha changes between legacy plates.")
    else:
        notes.append("No original layer plates supplied for measuring revealed completed areas.")
    if not any(layer.role == "shadow" for layer in stack.layers):
        notes.append("No cast-shadow plates supplied. Relighting uses the material normals without cast shadows.")
    mode = "Flat-lit export" if stack.flatlit else "Legacy stack with stand-in normals"
    if is_psd:
        mode = "Artist-drawn PSD reference" if stack.artist_key else "PSD stack with stand-in normals"
    if stack.credit:
        (out / "NOTICE.md").write_text(stack.credit + "\n", encoding="utf-8")
    result = {
        "input": str(source.resolve()), "image": out.name, "title": stack.title or out.name,
        "rig_bindings": str(bindings.resolve()) if bindings else None,
        "size": stack.size, "layers": len(stack.layers),
        "mode": mode, "credit": stack.credit, "artist_key": stack.artist_key,
        "depth_falloff": depth_falloff, "ffmpeg_encoder": codec, "notes": notes,
        "source_light": stack.light, "source_light_fit": stack.light_fit,
        "exported_completed_pixels": sum(layer.completed for layer in stack.layers),
        "rest_uncovered_pixels": int(np.count_nonzero(np.asarray(rest.getchannel("A")) < 250)),
        "rest_vs_source": compare(rest, stack.source), "export_vs_source": compare(stack.composite, stack.source)
        if stack.composite else None, "rest_vs_export": compare(rest, stack.composite), "clips": [],
        "flat_vs_source_look": compare(stills["flat"], rest),
    }
    for clip in clips:
        result["clips"].append(render_clip(renderer, clip, out, seconds, threads, depth_falloff, codec))
        print(out / f"{clip}.mp4", flush=True)
    result["blocks"] = block_evidence(stack, result, centre_limbs)
    result["seconds_elapsed"] = round(time.monotonic() - start, 2)
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    report(out, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Folder containing an exported stack, or a paint-layer PSD")
    parser.add_argument("--output", type=Path, required=True, help="Directory for this example")
    parser.add_argument("--max-size", type=int, default=640, help="Longest working edge, or 0 for native size")
    parser.add_argument("--seconds", type=float, default=4, help="Clip duration at 24 fps")
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=2, help="ffmpeg encoder workers")
    parser.add_argument("--clip", choices=PRESET, action="append", help="Render only the named clip, repeatable")
    parser.add_argument("--no-depth-falloff", action="store_true")
    parser.add_argument("--rig-bindings", type=Path, help="Optional PSD art-specific joint hints and parent links")
    args = parser.parse_args()
    if args.max_size < 0 or not 4 <= args.seconds <= 6:
        parser.error("--max-size must be nonnegative and --seconds must be between 4 and 6")
    render_example(args.input, args.output, args.max_size, args.seconds, args.threads, args.clip,
                   not args.no_depth_falloff, args.rig_bindings)


if __name__ == "__main__":
    main()
