"""Prepare Wan guides and restore locked pixels after decoding."""
import json
import statistics

from PIL import Image, ImageChops, ImageOps, ImageStat

import depth_map
import video
import vid2sheet
from .plan import settle


JUMP = 6        # one frame differing this many times more from the last than usual, and in levels, is a break


def warnings(step, dest):
    jump = json.loads((dest / "wrap.json").read_text()).get("jump")
    if not jump:
        return []
    return [f"The film jumps at frame {jump['frame']}. The motion did not reach the next picture there: give a last picture "
            "that the first one can move into, more frames, or another seed."]


def guides(step, resolve):
    count = step["frames"]
    size = step["width"], step["height"]

    def load(path, mode="RGB"):
        with Image.open(path) as image:
            return ImageOps.fit(depth_map.eight_bit(image).convert(mode), size, method=Image.Resampling.LANCZOS)

    keys = {k: load(resolve(step[k])) for k in ("first", "last", "reference") if k in step}
    if "track" in step:
        files = vid2sheet.png_sequence(resolve(step["track"]))
        if len(files) != count:
            raise ValueError(f"track expects {count} PNG frames, received {len(files)}")
        frames = [load(path) for path in files]
    elif "reference" in keys:
        frames = [keys["reference"]] * count
    elif "first" in keys and "last" in keys:
        frames = [Image.blend(keys["first"], keys["last"], i / (count - 1)) for i in range(count)]
    else:
        frames = [next(iter(keys.values()))] * count
    locked = set()
    if "first" in keys or step["loop"]:
        frames[0] = keys.get("first", frames[0])
        locked.add(0)
    if "last" in keys or step["loop"]:
        frames[-1] = keys.get("last", frames[0])
        locked.add(count - 1)

    mask = load(resolve(step["mask"]), "L") if "mask" in step else Image.new("L", size, 255)
    if not mask.getbbox():
        raise ValueError("mask allows no motion after cropping")
    black = Image.new("L", size)
    return frames, [black if i in locked else mask for i in range(count)]


def vace_controls(step, frames, masks):
    # White denotes an active region. Use neutral gray there unless a control
    # track explicitly supplies pose, depth or other active pixels.
    blank = Image.new("RGB", frames[0].size, (128, 128, 128))
    if "track" in step:
        control = frames.copy()
    else:
        control = [Image.composite(blank, frame, mask) if mask.getextrema()[0] != 255 else blank
                   for frame, mask in zip(frames, masks)]
    # The native node downsamples masks with nearest-exact, sampling just
    # inside both ends. Extend each key across that sample too.
    masks = masks.copy()
    if "first" in step or step["loop"]:
        control[1], masks[1] = control[0], masks[0]
    if "last" in step or step["loop"]:
        control[-2], masks[-2] = control[-1], masks[-1]
    return control, masks


def graph(step, dest, frames, masks, reference=None):
    def guide(g, vae):
        return _controls(g, vae, step, dest, frames, masks, reference)

    return video.graph({**step, "model": "wan"}, None, guide=guide)


def _controls(g, vae, step, dest, frames, masks, reference):
    seen = {}

    def batch(images):
        fresh = list({id(image): image for image in images if id(image) not in seen}.values())
        if fresh:
            seen.update(zip(map(id, fresh), g.load_all(fresh, dest, f"guide-{len(seen):04d}")))
        return join(images)

    def join(images):
        # Split in halves to keep node depth logarithmic on long tracks.
        if len(images) > 1:
            mid = len(images) // 2
            return g("ImageBatch", image1=join(images[:mid]), image2=join(images[mid:]))
        return seen[id(images[0])]

    if step["engine"] == "a14b":
        inputs = {}
        if "first" in step or "reference" in step:
            inputs["start_image"] = batch(frames[:1])
        if "last" in step or step["loop"]:
            inputs["end_image"] = batch(frames[-1:])
        return inputs
    if step["engine"] in video.VACE_MODELS:
        control, masks = vace_controls(step, frames, masks)
        inputs = dict(control_video=batch(control),
                      control_masks=g("ImageToMask", image=batch(masks), channel="red"))
        if reference is not None:
            inputs["reference_image"] = g.load(reference)
        return inputs

    encoded = g("VAEEncode", pixels=batch(frames), vae=vae)
    # Wan maps frame zero to one latent and each next four frames to one more.
    mask = g("ImageToMask", image=batch(masks[::4]), channel="red")
    return dict(samples=encoded, mask=mask)


def run(step, dest, resolve, render):
    step = settle(step)
    frames, masks = guides(step, resolve)
    if "grain_patches" in step:
        from grain import Matcher
        grain = Matcher(step, frames[0])
    folder = dest / "frames"
    reference = resolve(step["reference"]) if "reference" in step else None
    video._frames(render(graph(step, dest, frames, masks, reference)), folder, step)
    first = None
    changes = []
    count = len(frames) - int(step["loop"])
    for i, (guide, mask) in enumerate(zip(frames, masks)):
        path = folder / f"{i:04d}.png"
        with Image.open(path) as image:
            output = Image.composite(image.convert("RGB"), guide, mask)
        if i == count:
            path.unlink()  # Only the synthetic closing key in this new run.
            break
        if "grain_patches" in step:
            output = grain.apply(output, mask)
        output.convert("RGBA").save(path)
        if first is None:
            first = output
        else:
            changes.append(mae(previous, output))
        previous = output
    gap = mae(first, previous)
    report = {"loop": step["loop"], "dropped_closing_key": step["loop"],
              "duplicate_ends": gap == 0, "wrap_mae": gap, "interior_mae": sum(changes) / len(changes)}
    if max(changes) > JUMP * max(1, statistics.median(changes)):
        report["jump"] = {"frame": changes.index(max(changes)) + 1, "mae": max(changes)}
    (dest / "wrap.json").write_text(json.dumps(report) + "\n")
    if "grain_patches" in step:
        grain.write(dest)
    size = [step["width"], step["height"]]
    return vid2sheet.write_sequence(dest, count, step["fps"], size, [x // 2 for x in size],
                                    "center", step["loop"], "normal")


def mae(a, b):
    return sum(ImageStat.Stat(ImageChops.difference(a, b)).mean) / 3


def measure(step, path):
    report = json.loads((path.parent / "wrap.json").read_text())
    return {"unique_loop_ends": not step.get("loop") or not report["duplicate_ends"]}
