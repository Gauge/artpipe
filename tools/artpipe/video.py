"""Wan video engines. One lossless ComfyUI pass, PNG frames and an MP4 copy."""

import json
import math
import shutil
import subprocess

import capacity
import film_colour
import film_encode
import film_subject
import model_profiles as profiles
from model_records import component_filename, graph_defaults, shipped
import vid2sheet
from visual import Graph, sampling


FIELDS = "engine prompt negative input width height frames fps steps cfg shift weight_dtype work_pixels retries seed"
DEFAULTS = {
    "engine": "ti2v", "negative": "", "width": 640, "height": 352, "frames": 17, "fps": 24, "retries": 1,
    **graph_defaults("wan"),
}
DTYPES = ("default", "fp8_e4m3fn")
# Wan bands and smears far below its training size. Text-to-video smaller than
# this area samples at about this area and downscales the frames. The 5B model
# knows 1280 x 704 only, the others were trained at 832 x 480 as well.
WORK_PIXELS = 1280 * 704
WORK_PIXELS_480P = 832 * 480


_WAN_COMPONENTS = {r["id"]: r["graph_components"] for r in shipped().values() if r.get("engine_family") == "wan"}
VACE_MODELS = {name: component_filename(files["denoiser"]) for name, files in _WAN_COMPONENTS.items()
               if "denoiser" in files}
ENGINES = ("ti2v", *VACE_MODELS, "a14b")


def checkpoints(step):
    engine = step.get("engine", "ti2v")
    if engine == "a14b":
        mode = "i2v" if step["kind"] == "guidedvideo" or "input" in step else "t2v"
        return [component_filename(name) for name in _WAN_COMPONENTS[engine][mode]]
    return [VACE_MODELS[engine]] if engine in VACE_MODELS else []


def weights(step, locks):
    profile = profiles.metadata("wan")
    models = checkpoints(step)
    if not models:
        return profiles.weight_rows({"wan": profile}, locks)
    profile["files"].update(denoiser=models[0], vae=component_filename(_WAN_COMPONENTS[step["engine"]]["vae"]))
    if len(models) == 2:
        # Resolve both expert pins through the same loader slot.
        extra = {"family": "wan", "files": {"denoiser": models[1]}}
        return profiles.weight_rows({"wan": profile, "low": extra}, locks)
    return profiles.weight_rows({"wan": profile}, locks)


def extra_nodes(step):
    if step["engine"] == "a14b":
        image = "input" in step or step["kind"] == "guidedvideo"
        return ["KSamplerAdvanced", "WanFirstLastFrameToVideo" if image else "EmptyHunyuanLatentVideo"]
    nodes = ["WanVaceToVideo", "TrimVideoLatent"]
    if "input" in step:
        nodes.extend(["ImageBatch", "ImageToMask", "EmptyImage"])
    return nodes


def validate(job):
    opts = {**DEFAULTS, **job}
    if opts["engine"] not in ENGINES:
        raise ValueError(f"choose engine from {ENGINES}")
    if opts["engine"] != "ti2v" and ("variant" in job or job.get("model", "wan") != "wan"):
        raise ValueError("Only TI2V supports a custom model profile")
    if opts["engine"] == "a14b" and opts["weight_dtype"] != "default":
        raise ValueError("A14B already uses scaled FP8 weights")
    for key in ("width", "height"):
        n = opts[key]
        if type(n) is not int or not 32 <= n <= 16384 or n % 32:
            raise ValueError(f"{key} must be a multiple of 32 in 32..16384")
    n = opts["frames"]
    if type(n) is not int or not 5 <= n <= 16384 or (n - 1) % 4:
        raise ValueError("Wan frames must be 4n+1 in 5..16381")
    if type(opts["steps"]) is not int or not 1 <= opts["steps"] <= 10000:
        raise ValueError("steps must be an integer in 1..10000")
    if opts["engine"] == "a14b" and opts["steps"] < 2:
        raise ValueError("A14B requires at least two steps")
    for key, low, high in (("fps", 1, 1000), ("cfg", 0, 100), ("shift", 0.01, 100)):
        n = opts[key]
        if type(n) not in (int, float) or not math.isfinite(n) or not low <= n <= high:
            raise ValueError(f"{key} must be in {low}..{high}")
    if type(opts["retries"]) is not int or not 0 <= opts["retries"] <= 4:
        raise ValueError("retries must be an integer in 0..4")
    if opts["weight_dtype"] not in DTYPES:
        raise ValueError(f"choose weight_dtype from {DTYPES}")
    n = work_pixels(opts)
    if type(n) is not int or not 0 <= n <= 16384 * 16384:
        raise ValueError("work_pixels must be a nonnegative integer (0 samples at the requested size)")


def trained_size(engine):
    """The landscape size an engine was trained at. A brief without a size is drawn and delivered at it."""
    return (1280, 704) if engine == "ti2v" else (832, 480)


def trained_fps(engine):
    """The frame rate an engine's motion was trained at."""
    return 24 if engine == "ti2v" else 16


def trained_frames(engine):
    """The ~5 s 4n+1 frame ceiling an engine's motion was trained at."""
    return 121 if engine == "ti2v" else 81


def native_frame_count(frames, fps, native):
    """The 4n+1 frame count (>= 5) that keeps a clip's played length at `native` fps."""
    return max(5, int(((frames - 1) * native / fps + 2) // 4) * 4 + 1)


def _downstream_interpolate(step_id, steps):
    carrying = {step_id}
    for other in steps:
        ref = str(other.get("input") or "")
        if ref.startswith("@") and ref[1:].partition("/")[0] in carrying:
            if other["kind"] == "interpolate":
                return other
            if other["kind"] in ("videofill", "videoupscale"):
                carrying.add(other["id"])
    return None


def motion_speed_notes(steps):
    """Informational notes when a clip's fps plays Wan's trained motion in slow motion."""
    import interpolate

    notes = []
    for step in steps or ():
        if step.get("kind") not in ("video", "guidedvideo"):
            continue
        engine = step.get("engine", "ti2v")
        native = trained_fps(engine)
        fps = step.get("fps", DEFAULTS["fps"])
        if type(fps) not in (int, float) or not 0 < fps < native:
            continue
        default_frames = DEFAULTS["frames"] if step["kind"] == "video" else 33
        frames = step.get("frames", default_frames)
        if type(frames) is not int or frames < 2:
            continue
        ratio = fps / native
        speed = "half speed (0.5x)" if abs(ratio - 0.5) < 1e-6 else f"{ratio:.2g}x speed"
        trained_s = round((frames - 1) / native, 2)
        played_s = round((frames - 1) / fps, 2)
        sid = step.get("id", step["kind"])
        max_frames = trained_frames(engine)
        if (frames - 1) * native / fps <= max_frames - 1 + 1e-9:
            kept = min(max_frames, native_frame_count(frames, fps, native))
            advice = f"For natural speed over ~{played_s:g} s in one clip, use fps: {native} and frames: {kept}."
        else:
            last = f"@{sid}/frames/{max_frames - 1:04d}.png"
            advice = (f"For natural speed beyond {max_frames} frames (~5 s at {native} fps), generate two "
                      f"{native} fps clips (up to {max_frames} frames each, the second starting from '{last}') "
                      f"and join them with videocut.")
        interp = _downstream_interpolate(sid, steps) if "id" in step else None
        if interp is not None:
            out_fps, _ = interpolate.rates(interp, fps)
            notes.append(
                f"{sid}: For information: {frames} frames at {fps:g} fps on {engine} (trained at {native} fps) "
                f"stretches ~{trained_s:g} s of motion across ~{played_s:g} s, and {interp['id']} "
                f"(interpolate to {out_fps:g} fps) only adds in-between frames, so the motion plays at {speed}; "
                f"keep this when slow motion is wanted. {advice}"
            )
        else:
            notes.append(
                f"{sid}: For information: {frames} frames at {fps:g} fps on {engine} (trained at {native} fps) "
                f"plays ~{trained_s:g} s of motion across ~{played_s:g} s at {speed}; keep this when slow motion "
                f"is wanted. {advice}"
            )
    return notes


def work_pixels(opts):
    small = opts.get("engine", "ti2v") != "ti2v"
    return opts.get("work_pixels", WORK_PIXELS_480P if small else WORK_PIXELS)


def work_size(opts, guided=False):
    """Sampling size: below work_pixels it scales up, keeping aspect, to multiples of 32.

    A film with an opening image keeps its own size unless work_pixels is given."""
    w, h = opts["width"], opts["height"]
    area = work_pixels(opts)
    if guided or ("input" in opts and "work_pixels" not in opts) or not area or w * h >= area:
        return w, h
    scale = math.sqrt(area / (w * h))
    return tuple(max(32, round(v * scale / 32) * 32) for v in (w, h))


def _experts(g, opts, high, low, pos, neg, latent, image):
    # Invert the shifted flow schedule at the Wan 2.2 expert boundary.
    boundary = 0.9 if image else 0.875
    fraction = boundary / (opts["shift"] * (1 - boundary) + boundary)
    split = max(1, min(opts["steps"] - 1, math.ceil(opts["steps"] * (1 - fraction))))
    common = dict(positive=pos, negative=neg, steps=opts["steps"], cfg=opts["cfg"],
                  noise_seed=opts["seed"], scheduler="simple", sampler_name="euler")
    samples = g("KSamplerAdvanced", model=high, latent_image=latent, add_noise="enable",
                start_at_step=0, end_at_step=split, return_with_leftover_noise="enable", **common)
    return g("KSamplerAdvanced", model=low, latent_image=samples, add_noise="disable",
             start_at_step=split, end_at_step=opts["steps"], return_with_leftover_noise="disable", **common)


def graph(job, resolve, *, guide=None):
    opts = {**DEFAULTS, **job}
    models = checkpoints(opts)
    weights = profiles.files({**job, "kind": "video"}) if not models else {
        "denoiser": models[0], "encoder": profiles.BASE["wan"]["encoder"],
        "vae": component_filename(_WAN_COMPONENTS[opts["engine"]]["vae"])}
    g = Graph()

    def load(name):
        # The tested VACE14 path stores weights in FP8 even though its source
        # checkpoint is FP16. The two A14B experts are already scaled FP8.
        dtype = "fp8_e4m3fn" if opts["engine"] == "vace14" else opts["weight_dtype"]
        model = g("UNETLoader", unet_name=name, weight_dtype=dtype)
        return g("ModelSamplingSD3", model=model, shift=opts["shift"])

    model = load(weights["denoiser"])
    clip = g("CLIPLoader", clip_name=weights["encoder"], type="wan")
    vae = g("VAELoader", vae_name=weights["vae"])
    pos = g("CLIPTextEncode", clip=clip, text=opts["prompt"])
    neg = g("CLIPTextEncode", clip=clip, text=opts["negative"])
    width, height = work_size(opts, guided=guide is not None)
    dims = dict(width=width, height=height, length=opts["frames"], batch_size=1)
    controls = guide(g, vae) if guide else {}
    if "input" in opts:
        image = g("ImageFromBatch", image=g.load(resolve(opts["input"])), batch_index=0, length=1)
        if opts["engine"] in VACE_MODELS:
            # Cover the first nearest-exact temporal mask sample. The native node
            # pads subsequent frames with neutral pixels and an active mask.
            black = g("EmptyImage", width=width, height=height, batch_size=2, color=0)
            controls = dict(control_video=g("ImageBatch", image1=image, image2=image),
                            control_masks=g("ImageToMask", image=black, channel="red"))
        else:
            controls["start_image"] = image

    if opts["engine"] == "a14b":
        if controls:
            key = g("WanFirstLastFrameToVideo", positive=pos, negative=neg, vae=vae, **dims, **controls)[0]
            pos, neg, latent = [key, 0], [key, 1], [key, 2]
        else:
            latent = g("EmptyHunyuanLatentVideo", **dims)
        samples = _experts(g, opts, model, load(models[1]), pos, neg, latent, bool(controls))
    else:
        if opts["engine"] in VACE_MODELS:
            key = g("WanVaceToVideo", positive=pos, negative=neg, vae=vae, **dims,
                    strength=opts.get("strength", 1.0), **controls)[0]
            pos, neg, latent = [key, 0], [key, 1], [key, 2]
        elif guide:
            latent = g("SetLatentNoiseMask", **controls)
        else:
            latent = g("Wan22ImageToVideoLatent", vae=vae, **dims, **controls)
        samples = sampling(g, {**opts, "sampler": "uni_pc"}, model, pos, neg, latent, "wan",
                           denoise=opts.get("denoise", 1.0))
        if opts["engine"] in VACE_MODELS:
            samples = g("TrimVideoLatent", samples=samples, trim_amount=[key, 3])
    images = g("VAEDecode", samples=samples, vae=vae)
    # The shared executor handles one file. Keep the full batch lossless before encoding.
    g("SaveAnimatedPNG", images=images, filename_prefix="artpipe/video",
      fps=opts["fps"], compress_level=1)
    return g.data


def _frames(path, folder, opts, sampled=None):
    from PIL import Image, ImageSequence

    folder.mkdir()
    count = 0
    # Upscale batches may legitimately contain only black frames during a fade.
    check_black = "prompt" in opts
    with Image.open(path) as animation:
        if animation.size != (sampled or (opts["width"], opts["height"])):
            raise ValueError(f"unexpected Wan dimensions {animation.size}")
        for source in ImageSequence.Iterator(animation):
            # Pillow merges identical adjacent PNGs and sums their integer durations.
            repeats = round(source.info.get("duration", 0) / int(1000 / opts["fps"]))
            if repeats < 1 or count + repeats > opts["frames"]:
                raise ValueError("unexpected Wan frame duration")
            frame = source.convert("RGBA")
            if check_black and frame.convert("RGB").getbbox():
                check_black = False
            if frame.size != (opts["width"], opts["height"]):
                frame = frame.resize((opts["width"], opts["height"]), Image.Resampling.LANCZOS)
            for _ in range(repeats):
                frame.save(folder / f"{count:04d}.png", compress_level=2)
                count += 1
    if count != opts["frames"]:
        raise ValueError(f"expected {opts['frames']} Wan frames, received {count}")
    if check_black:
        raise ValueError("Wan returned an entirely black clip")


def _takes(job, folder, opts, resolve, render):
    """Film into `folder`. When the subject falls apart, other seeds get a try and the take that holds best stays."""
    seed = opts.get("seed", 42)
    takes, best = [], None
    for number in range(seed, seed + 1 + opts["retries"]):
        fresh = folder.with_name("take")
        _frames(render(graph({**job, "seed": number}, resolve)), fresh, opts, work_size(opts))
        take = {"seed": number, **film_subject.look(fresh)}
        if best is None or take["ok"] or take["likeness"] > best["likeness"]:
            shutil.rmtree(folder, ignore_errors=True)
            fresh.rename(folder)
            best = take
        else:
            shutil.rmtree(fresh)
        takes.append(take)
        if take["ok"]:
            break
    (folder.parent / "subject.json").write_text(json.dumps({"seed": best["seed"], "takes": takes}, indent=1) + "\n",
                                                encoding="utf-8")


def video(job, dest, resolve, render):
    validate(job)
    opts = {**DEFAULTS, **job}
    folder = dest / "frames"
    _takes(job, folder, opts, resolve, render)
    size = [opts["width"], opts["height"]]
    vid2sheet.write_sequence(dest, opts["frames"], opts["fps"], size,
                             [n // 2 for n in size], "center", False, "normal")
    target = dest / "video.mp4"
    threads = str(capacity.threads(4))
    codec, quality = film_encode.mp4(size, fallback_quality=1)
    proc = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", threads,
        "-filter_threads", threads, "-framerate", str(opts["fps"]), "-start_number", "0",
        "-i", str(folder / "%04d.png"), "-an", "-vf", film_colour.WRITE, "-c:v", codec, *quality,
        "-movflags", "+faststart", "-threads", threads, str(target),
    ], capture_output=True)
    if proc.returncode:
        raise ValueError("ffmpeg MP4 encode failed: " + proc.stderr.decode(errors="replace")[-1000:])
    return target
