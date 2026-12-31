"""A DA3 clip uses existing depth weights in ComfyUI. VDA runs in a process of its own, on the card or the processor."""
import math
import os
import time

from model_records import lock_rows

import model_profiles

DA3_MIB = 1280
CONDITIONS = {"resources": "engine=vda_small runs without ComfyUI, on the card when enough of it is free and else on the processor; engine=da3 uses ComfyUI."}


def choose(step):
    """multiview without an engine means DA3, as in jobs saved when DA3 was the default."""
    if step.get("multiview") is True and step.get("engine") is None:
        step["engine"] = "da3"
        return "engine=da3, because multiview is a DA3 setting"


def validate(step):
    if step["resolution"] % 14:
        raise ValueError("Use a resolution divisible by 14")
    if step["multiview"] and step["engine"] != "da3":
        raise ValueError("multiview is a DA3 setting: set engine=da3, or leave multiview out")
    if step["engine"] == "da3" and step["device"] != "auto":
        raise ValueError("device is a vda_small setting; ComfyUI chooses for da3")
    if step["engine"] != "da3" and (size := clip(step)[1]):
        check_shape(step["resolution"], *size)


WINDOW = 22          # new frames in each pass of 32


def short_side(resolution, width, height):
    """The model shrinks pictures longer than 16:9, so the short side can fall below the resolution."""
    ratio = max(width, height) / min(width, height)
    return round(int(resolution * 1.777 / ratio) / 14) * 14 if ratio > 1.78 else resolution


def patches(resolution, width=1777, height=1000):
    """Picture parts the model looks at per frame. No shape has more than 16:9 at the same resolution."""
    short = short_side(resolution, width, height)
    return round(short / 14) * round(short * max(width, height) / min(width, height) / 14)


def check_shape(resolution, width, height):
    if short_side(resolution, width, height) >= 14:
        return
    enough = next((r for r in range(resolution, 2521, 14) if short_side(r, width, height) >= 14), None)
    raise ValueError(f"The clip is {width}x{height}, so narrow that nothing of its short side is left at resolution {resolution}. "
                     + (f"Set resolution to {enough} or more, or pad" if enough else "Pad") + " the frames to a wider shape")


def card_mib(size, pixels=1920 * 1080):
    """Reserved on the card for 12 frames of 832x458: 1026 MiB at 720 patches, 1786 at 1323, 3024 at 2340 and 5566 at 4361.
    Thirty frames took 200 MiB more. The depth maps at frame size and a margin come on top."""
    return math.ceil((400 + 1.35 * size + 32 * 8 * pixels / 2**20) / 50) * 50


def card_seconds(size, frames):
    return 5 + .5 * size / 2340 * math.ceil(frames / WINDOW), 14 + 3 * size / 2340 * math.ceil(frames / WINDOW)


def cpu_seconds(size, frames):
    """One pass took 41 to 59 s at 2340 patches on a desktop processor, and 87 s on one thread of it since `run.lean`."""
    return tuple(5 + value * size / 2340 * math.ceil(frames / WINDOW) for value in (36, 95))


_room = [float("-inf"), None]


def card_room():
    """MiB of the card this could use now, what an idle ComfyUI gives back included, or None when the driver does not say.
    A reading counts for some seconds, so that one plan gives one answer."""
    import gpu_admission

    if time.monotonic() - _room[0] > 5:
        room = None
        if sample := gpu_admission.physical_sample():
            room = sample["free_vram_mib"] + sum(max(0, mib - gpu_admission.IDLE_SERVER_MIB)
                                                 for mib, server in gpu_admission.programs() or () if server)
        _room[:] = time.monotonic(), room
    return _room[1]


def hidden():
    """Whether the caller hid the cards or set this installation to the processor, as host_info.worker_card reads it."""
    import setup_settings

    return os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1") or setup_settings.configured_gpu_device() == "cpu"


def clip(step):
    """(number of frames, (width, height)) of the input, or (one pass, None) while it is not there yet.
    The size is read from the PNG header, because planning also works before Pillow is installed."""
    from paths import Store, code_root, runtime_home
    from vid2sheet import png_sequence

    try:
        paths = png_sequence(Store(code_root, runtime_home).local(step["input"]))
        with paths[0].open("rb") as first:
            header = first.read(24)
        size = int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")
        return (len(paths), size) if header[:16] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" and all(size) else (WINDOW, None)
    except (IndexError, KeyError, OSError, TypeError, ValueError):
        return WINDOW, None


def place(step, size=None):
    """(where it runs, MiB of the card it needs, why not on the card). Plan, doctor and the worker all ask here.

    "either" when the clip or the free memory is unknown and could turn the answer."""
    size = size or clip(step)[1]
    resolution = step.get("resolution", 518)
    if size:
        least = most = card_mib(patches(resolution, *size), size[0] * size[1])
    else:
        least, most = card_mib(patches(resolution, 1, 1), 512 * 512), card_mib(patches(resolution), 3840 * 2160)
    device = step.get("device") or "auto"
    if device != "auto":
        return device, 0 if device == "cpu" else most if size else card_mib(patches(resolution)), None
    if hidden():
        return "cpu", 0, "No graphics card is set up for this"
    room = card_room()
    if room is not None and room < least:
        return "cpu", 0, f"It needs {least} MiB of GPU memory and {room} MiB can be used now"
    if room is None or room < most:
        return "either", most if size else card_mib(patches(resolution)), None
    return "cuda", most if size else card_mib(patches(resolution)), None


def chosen(step):
    """Names the engine and the place, so that measured times of the card and the processor never mix."""
    engine = step.get("engine") or "vda_small"
    return engine if engine == "da3" else ran_as(place(step)[0])


def ran_as(where):
    return f"vda_small-{where}"


def seconds(step):
    """(low, high) of the whole step where it will run, loads included. Both places when that is open."""
    count, size = clip(step)
    if (step.get("engine") or "vda_small") == "da3":
        return 5 + .4 * count, 10 + 2 * count
    size = patches(step.get("resolution", 518), *(size or ()))
    card, processor = card_seconds(size, count), cpu_seconds(size, count)
    return {"cuda": card, "cpu": processor, "either": (card[0], processor[1])}[place(step)[0]]


def vram_mib(step):
    return DA3_MIB if (step.get("engine") or "vda_small") == "da3" else place(step)[1]


def needs(step):
    if step["engine"] == "da3":
        return {"group": "comfy/depth"}
    return {"group": "cpu" if step.get("device") == "cpu" else "cuda", "packages": ["PIL", "numpy", "cv2", "torch", "torchvision", "einops", "tqdm", "safetensors"]}


def weights(step, locks):
    if step["engine"] == "da3":
        return model_profiles.weight_rows({"depth": model_profiles.metadata("depth")}, locks)
    return lock_rows("tools/artpipe/capabilities/videodepth/video.lock.json")


def outputs(step):
    return {f"{k}/0000.png": {"type": "image", "deliver": False} for k in ("normal", "depth")}


def install_options():
    return [{"engine": "vda_small"}, {"engine": "da3"}]
