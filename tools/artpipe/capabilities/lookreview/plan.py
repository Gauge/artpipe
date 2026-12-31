"""Resolve local pins through the shared verifier without registering a generation profile."""
from math import ceil, prod

from capabilities.copyreview import plan as search
import vision_detail


def sent_pixels(size, edge):
    cap = vision_detail.LOCAL_PROFILE[0]
    count = 2 if vision_detail.needs_detail(size, cap) else 1
    return count * prod(vision_detail.send_size(size, cap, edge))


def image_pixels(names, edge, resolve):
    """Sent pixels per input, including any extra view. Unknown headers use an upper bound."""
    cap = vision_detail.LOCAL_PROFILE[0]
    upper = 2 * min(cap, edge**2) if edge else 2 * cap
    try:
        from PIL import Image
    except ImportError:
        return dict.fromkeys(names, upper)
    pixels = {}
    for name in dict.fromkeys(names):
        try:
            with Image.open(resolve(name)) as image:
                pixels[name] = sent_pixels(image.size, edge)
        except (OSError, ValueError, Image.DecompressionBombError):
            pixels[name] = upper
    return pixels


def planning_pixels(step, home=None):
    from paths import Store, code_root, resolve_runtime_home

    store = Store(code_root, home or resolve_runtime_home())

    def resolve(name):
        if name.startswith("@"):
            raise ValueError("Output dimensions are unavailable at planning time")
        return store.local(name)

    refs = step.get("references") or [step["reference"]]
    names = [*refs, *step["takes"]]
    return image_pixels(names, step.get("max_edge"), resolve)


def baseline_pixels():
    from registry import PLUGINS

    return PLUGINS["lookreview"]["engines"]["judge"]["measured_max_edge"]**2


def pair_pixels(first, second):
    # Preserve the measured allowance for each input independently.
    baseline = baseline_pixels()
    return max(first, baseline) + max(second, baseline)


def cuda_need(pixels):
    from registry import PLUGINS

    baseline = PLUGINS["lookreview"]["engines"]["judge"]["cuda_mib_est"]
    return ceil(baseline * pixels / (2 * baseline_pixels()))


def prefill_key(device, home):
    import socket
    from setup_settings import configured_gpu_device
    from step_cache import digest

    placement = configured_gpu_device(home=home) if device == "cuda" else None
    return "lookreview_prefill", "qwen3-vl-4b-instruct", digest([socket.gethostname(), device, placement]), "token"


def prefill_rate(device, home):
    import step_measure

    key = prefill_key(device, home)
    history = step_measure.history(home, [key]).get(key, ())
    slowest = max((high for _, count, _, high, *_ in history if count and high > 0), default=None)
    return 1 / slowest if slowest else (25 if device == "cuda" else 5)


def weights(step, locks):
    return [r for r in locks if r["group"] == "qwen3-vl-4b-instruct"] + search.weights(step, locks)


def verification_cached(step, home):
    from model_records import lock_rows
    from paths import loader_path
    from weight_pins import has_pin

    rows = lock_rows("tools/artpipe/capabilities/lookreview/install.lock.json")
    if "shortlist" in step:
        rows += lock_rows("tools/artpipe/capabilities/copyreview/install.lock.json")
    return all(has_pin(home, loader_path(home, row["path"]), row["sha256"]) for row in weights(step, rows))


def install_options():
    return search.install_options()


def needs(step):
    return {"group": step["device"]}


def validate(step):
    if "min_ocr" in step and "expected_text" not in step:
        raise ValueError("min_ocr requires expected_text")
    if ("references" in step) == ("reference" in step):
        raise ValueError("Supply reference or references")
    if ("shortlist" in step) != ("references" in step):
        raise ValueError("Supply references together with shortlist")
